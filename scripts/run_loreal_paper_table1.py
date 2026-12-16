#!/usr/bin/env python3
"""Run the pinned LOREAL Table 1 CoOp comparison at 96x96, offline."""

import argparse
from collections import Counter, defaultdict
import csv
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import runpy
import shlex
import shutil
import socket
from statistics import mean
import subprocess
import sys
import tempfile
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile


REPO = Path(__file__).resolve().parents[1]
REVISION = "3bfc0d7710a4b8b5a3caf3204595d34bc5c8d33b"
SOURCE_NAME = f"loreal-{REVISION}"
SOURCE_DIGEST = "8aa5fe5f05c22c59d0bcd3b3eaa47166cae6733106942b1ed3e2af1e6fccdeca"
WEIGHT_DIGEST = "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f"
RUN_NAME = "loreal-paper-table1-96"
DATASETS = {
    "fgvc_aircraft": ("images", "variants.txt", "images_variant_train.txt",
                      "images_variant_val.txt", "images_variant_test.txt"),
    "oxford_pets": ("images", "split_zhou_OxfordPets.json"),
    "oxford_flowers": ("jpg", "split_zhou_OxfordFlowers.json"),
}
PAPER = {
    "fgvc_aircraft": ((10.20, 9.30, 9.73), (13.87, 10.14, 11.72)),
    "oxford_pets": ((58.72, 57.45, 58.08), (66.92, 64.20, 65.53)),
    "oxford_flowers": ((43.97, 21.42, 28.81), (76.73, 35.04, 48.11)),
}
SEEDS = (1, 2, 3)
SHOTS, RESOLUTION, EPOCHS = 16, 96, 50
PHASES = ("stage1", "stage1_eval", "stage2", "stage2_eval", "stage3", "stage4")
TRAIN_PHASES = ("stage1", "stage2", "stage3")
METHODS = (("CoOp", "stage2", "stage2_eval"), ("CoOp+LOREAL", "stage3", "stage4"))
RESULT = re.compile(r"result \* total: ([\d,]+) \* correct: ([\d,]+) \* accuracy:")
COMPATIBILITY = (
    "Reuse the author's bundled CLIP vocabulary and a verified local ViT-B/16 weight.",
    "Allowlist the cosine scheduler and SGD in PyTorch's restricted checkpoint loader.",
    "Defer the optional WILDS import until a WILDS dataset is used.",
    "Group LOREAL text encoder calls into chunks of 256 and recompute training activations.",
    "Use no_grad for the teacher logits that the original loss already detaches.",
)


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def source_archive(path):
    if path.is_file():
        return ZipFile(path)
    # A local clone of Second may already contain the official ancestor.
    if shutil.which("git"):
        archive = subprocess.run(
            ["git", "-C", str(REPO), "archive", "--format=zip", f"--prefix={SOURCE_NAME}/", REVISION],
            env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": ""}, capture_output=True,
        )
        if archive.returncode == 0:
            return ZipFile(io.BytesIO(archive.stdout))
    raise FileNotFoundError(f"请手动下载作者提交的源码包并放到 {path}")


def prepare_source(archive_path, source_dir):
    with source_archive(archive_path) as archive:
        digest = hashlib.sha256()
        files = sorted(item.filename for item in archive.infolist() if not item.is_dir())
        for name in files:
            parts = name.split("/")
            if parts[0] != SOURCE_NAME or len(parts) < 2 or any(
                part in {"", ".", ".."} for part in parts
            ) or "\\" in name:
                raise ValueError(f"源码包路径异常 {name}")
            relative = "/".join(parts[1:])
            digest.update(relative.encode() + b"\0" + hashlib.sha256(archive.read(name)).digest())
        if digest.hexdigest() != SOURCE_DIGEST:
            raise ValueError(f"源码包内容与作者提交 {REVISION} 不一致")
        for name in files:
            archive.extract(name, source_dir.parent)

    vocab = "bpe_simple_vocab_16e6.txt.gz"
    shutil.copyfile(source_dir / "trainers" / "clip_text" / vocab, source_dir / "clip" / vocab)
    wilds = source_dir / "Dassl.pytorch/dassl/data/datasets/dg/wilds/wilds_base.py"
    wilds_import = "from wilds import get_dataset as wilds_get_dataset\n"
    code = wilds.read_text(encoding="utf-8").replace(wilds_import, "", 1)
    code = code.replace("            dataset = wilds_get_dataset(\n",
                        f"            {wilds_import}            dataset = wilds_get_dataset(\n", 1)
    wilds.write_text(code, encoding="utf-8")

    trainer = source_dir / "trainers" / "coop_loreal.py"
    code = trainer.read_text(encoding="utf-8")
    original_encode = "    def forward(self, prompts, tokenized_prompts):\n"
    chunked_encode = '''    def forward(self, prompts, tokenized_prompts):
        chunk_size = 256
        if prompts.shape[0] <= chunk_size:
            return self._encode(prompts, tokenized_prompts)

        features = []
        for prompt_chunk, token_chunk in zip(prompts.split(chunk_size), tokenized_prompts.split(chunk_size)):
            if torch.is_grad_enabled():
                encoded = checkpoint(self._encode, prompt_chunk, token_chunk, use_reentrant=False)
            else:
                encoded = self._encode(prompt_chunk, token_chunk)
            features.append(encoded)
        return torch.cat(features, dim=0)

    def _encode(self, prompts, tokenized_prompts):
'''
    code = code.replace("import torch\n", "import torch\nfrom torch.utils.checkpoint import checkpoint\n", 1)
    code = code.replace(original_encode, chunked_encode, 1)
    code = code.replace(
        "        tea_logits = self.model_teacher(image, stu1)\n",
        "        with torch.no_grad():\n            tea_logits = self.model_teacher(image, stu1)\n",
        1,
    )
    trainer.write_text(code, encoding="utf-8")


def block_training_network(event, args):
    if event in {"socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr"} or (
        event == "socket.__new__" and args[1] in (socket.AF_INET, socket.AF_INET6)
    ):
        raise RuntimeError(f"离线训练阻止了网络调用 {event}")


def train_worker(weights, options):
    sys.addaudithook(block_training_network)
    sys.path.insert(0, str(Path.cwd()))
    import torch
    from clip import clip

    def local_clip(url, *args, **kwargs):
        if url != clip._MODELS["ViT-B/16"]:
            raise ValueError(f"此批次只使用本地 ViT-B/16 权重 {weights}")
        return weights

    clip._download = local_clip
    if not options:
        import train

        train.register_custom_modules()
        if not torch.cuda.is_available():
            raise RuntimeError("当前 Python 环境无法使用 CUDA，请在 4090 的 FAF 环境运行。")
        print(f"PyTorch {torch.__version__} | {torch.cuda.get_device_name()}", flush=True)
        return

    checkpoint_types = [torch.optim.lr_scheduler.CosineAnnealingLR, torch.optim.SGD,
                        Counter, defaultdict, dict]
    sys.argv = ["train.py", *options]
    with torch.serialization.safe_globals(checkpoint_types):
        runpy.run_path("train.py", run_name="__main__")


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare_data(data_root, run_dir):
    weights = data_root / "weights" / "ViT-B-16.pt"
    if not weights.is_file() or sha256(weights) != WEIGHT_DIGEST:
        raise ValueError(f"本地 ViT-B/16 权重缺失或校验失败 {weights}")

    inputs = {}
    for dataset, (images, *metadata) in DATASETS.items():
        directory = data_root / dataset
        for name in metadata:
            path = directory / name
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f"缺少数据划分文件 {path}")
            inputs[f"{dataset}/{name}"] = sha256(path)
        if not (directory / images).is_dir() or not any((directory / images).iterdir()):
            raise FileNotFoundError(f"找不到图片 {directory / images}")

    recipe = {
        "source_commit": REVISION, "source_content_sha256": SOURCE_DIGEST,
        "data_root": str(data_root), "split_sha256": inputs, "weights_sha256": WEIGHT_DIGEST,
        "launcher_sha256": sha256(Path(__file__)), "compatibility": list(COMPATIBILITY),
        "resolution": RESOLUTION, "teacher_resolution": 224, "shots": SHOTS,
        "train_epochs": EPOCHS, "seeds": list(SEEDS), "temperature": 1.0,
    }
    recipe_path = run_dir / "recipe.json"
    if recipe_path.exists():
        recorded = json.loads(recipe_path.read_text(encoding="utf-8"))
        if recorded != recipe:
            raise ValueError(f"输入或脚本与已有批次不同。用 --run-dir 指定新目录以保留原结果 {run_dir}")
    else:
        write_json(recipe_path, recipe)

    isolated = run_dir / "data"
    for dataset, (images, *metadata) in DATASETS.items():
        directory = isolated / dataset
        directory.mkdir(parents=True, exist_ok=True)
        link = directory / images
        original = data_root / dataset / images
        if not link.is_symlink():
            link.symlink_to(original, target_is_directory=True)
        if link.resolve() != original.resolve():
            raise ValueError(f"隔离数据目录的图片路径异常 {link}")
        for name in metadata:
            path = directory / name
            if not path.is_file():
                shutil.copyfile(data_root / dataset / name, path)
            if sha256(path) != inputs[f"{dataset}/{name}"]:
                raise ValueError(f"隔离数据目录的划分文件已改变 {path}")
    return weights, isolated


def author_commands(source_dir, data_dir, run_dir):
    preview = subprocess.check_output([
        "bash", "scripts/run_coop_loreal.sh", "--dry-run", "--stage", "all",
        "--data-root", str(data_dir), "--output-root", str(run_dir),
        "--datasets", ",".join(DATASETS), "--resolutions", str(RESOLUTION),
        "--seeds", ",".join(map(str, SEEDS)), "--shots", str(SHOTS),
    ], cwd=source_dir, text=True)
    groups = {(dataset, seed): [] for seed in SEEDS for dataset in DATASETS}
    for line in preview.splitlines():
        if line.startswith("+ python train.py "):
            options = shlex.split(line)[3:]
            dataset = Path(options[options.index("--dataset-config-file") + 1]).stem
            seed = int(options[options.index("--seed") + 1])
            groups[dataset, seed].append(options)
    if any(len(commands) != len(PHASES) for commands in groups.values()):
        raise RuntimeError("作者脚本生成的阶段数量与 Table 1 计划不符。")
    return groups


def score(log):
    matches = RESULT.findall(log.read_text(encoding="utf-8")) if log.is_file() else []
    if matches:
        total, correct = (int(value.replace(",", "")) for value in matches[-1])
        if 0 <= correct <= total and total > 0:
            return 100 * correct / total
    return None


def run_command(worker, options, source_dir, log, env):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as output, subprocess.Popen(
        [*worker, *options], cwd=source_dir, env=env, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
    ) as process:
        output.write(shlex.join(["python", "train.py", *options]) + "\n")
        reported_epoch = None
        try:
            for line in process.stdout:
                output.write(line)
                epoch = re.match(r"epoch \[(\d+)/\d+\]", line)
                if epoch and epoch[1] != reported_epoch and (int(epoch[1]) - 1) % 5 == 0:
                    reported_epoch = epoch[1]
                    print(line.strip())
                elif "result * total:" in line:
                    print(line.strip())
        except KeyboardInterrupt:
            process.terminate()
            raise
        return process.wait()


def phase_output(options):
    return Path(options[options.index("--output-dir") + 1])


def phase_score(directory, phase):
    """Read the author evaluator result and check whichever weights this phase produces."""
    if phase in TRAIN_PHASES:
        learners = ("prompt_learner", "prompt_learner2") if phase == "stage3" else ("prompt_learner",)
        for learner in learners:
            if not (directory / learner / f"model.pth.tar-{EPOCHS}").is_file():
                return None
    return score(directory / "log.txt")


def run_phase(worker, options, source_dir, log, env, phase):
    destination = phase_output(options)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Only publish a phase after both its process and its expected outputs succeed.
    # Keep the config/seed path suffix used by the author's model code.
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temporary:
        staging = Path(temporary) / destination.parent.name / destination.name
        staged_options = options.copy()
        staged_options[staged_options.index("--output-dir") + 1] = str(staging)
        code = run_command(worker, staged_options, source_dir, log, env)
        measured = phase_score(staging, phase)
        if code != 0 or measured is None:
            return None
        staging.rename(destination)
        return measured


def harmonic(base, new):
    return 2 * base * new / (base + new) if base + new else 0.0


def csv_text(header, rows):
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(header)
    writer.writerows(rows)
    return output.getvalue()


def save_results(run_dir, bundle, status):
    seed_rows, comparison = [], []
    for dataset in DATASETS:
        for (method, base_phase, new_phase), targets in zip(METHODS, PAPER[dataset]):
            scores = []
            for seed in SEEDS:
                phases = status.get(f"{dataset}/seed{seed}", {})
                if base_phase in phases and new_phase in phases:
                    base, new = phases[base_phase], phases[new_phase]
                    metrics = base, new, harmonic(base, new)
                    scores.append(metrics)
                    seed_rows.append([dataset, seed, method, *(f"{item:.6f}" for item in metrics)])
            measured = [mean(column) for column in zip(*scores)] if len(scores) == len(SEEDS) else []
            comparison.append([
                dataset, method, len(scores), *targets,
                *([f"{x:.6f}" for x in measured] or [""] * 3),
                *([f"{x - y:+.6f}" for x, y in zip(measured, targets)] or [""] * 3),
                f"{harmonic(*measured[:2]):.6f}" if measured else "",
            ])

    completed = sum(len(phases) == len(PHASES) for phases in status.values())
    summary = (
        f"LOREAL Table 1 | LR-B2N | {RESOLUTION}x{RESOLUTION} | {SHOTS}-shot\n"
        f"作者提交 {REVISION}\n已完成 {completed}/{len(DATASETS) * len(SEEDS)} 组\n"
        "比较表仅对三个种子均完成的方法计算均值和差值。\n"
        "h_mean 是各种子的 H 的均值，h_from_mean 是平均 Base、New 的调和平均。\n"
    )
    bundle.parent.mkdir(parents=True, exist_ok=True)
    temporary = bundle.with_suffix(".tmp")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("summary.txt", summary)
        archive.writestr("scores.csv", csv_text(("dataset", "seed", "method", "base", "new", "h"), seed_rows))
        archive.writestr("paper_comparison.csv", csv_text((
            "dataset", "method", "seeds_completed", "paper_base", "paper_new", "paper_h",
            "base_mean", "new_mean", "h_mean", "base_delta_pp", "new_delta_pp", "h_delta_pp", "h_from_mean",
        ), comparison))
        archive.write(run_dir / "recipe.json", "recipe.json")
        for log in sorted((run_dir / "logs").rglob("*.log")):
            archive.write(log, log.relative_to(run_dir))
    temporary.replace(bundle)
    print(f"已完成 {completed}/{len(DATASETS) * len(SEEDS)} 组。结果包 {bundle}")
    return completed == len(DATASETS) * len(SEEDS)


def run_batch(run_dir, source_dir, commands, worker, env):
    status = {}
    for (dataset, seed), group in commands.items():
        phases = status[f"{dataset}/seed{seed}"] = {}
        for phase, options in zip(PHASES, group):
            path = phase_output(options)
            if not path.exists():
                continue
            value = phase_score(path, phase)
            if value is None:
                raise ValueError(f"已保存阶段缺少日志或权重 {path}。可恢复该目录，或用 --run-dir 启动新批次。")
            phases[phase] = value
    failures = []
    try:
        for index, ((dataset, seed), group) in enumerate(commands.items(), 1):
            key = f"{dataset}/seed{seed}"
            phases = status.setdefault(key, {})
            print(f"[{index}/{len(commands)}] {dataset} seed {seed}")
            for phase, options in zip(PHASES, group):
                if phase in phases:
                    continue
                log = run_dir / "logs" / key / f"{phase}.log"
                print(f"  运行 {phase}")
                value = run_phase(worker, options, source_dir, log, env, phase)
                if value is None:
                    last_lines = log.read_text(encoding="utf-8").splitlines()[-10:]
                    print("\n".join(last_lines), file=sys.stderr)
                    failures.append((key, phase))
                    break
                phases[phase] = value
    finally:
        bundle = REPO / "results" / f"{run_dir.name}-baseline.zip"
        complete = save_results(run_dir, bundle, status)

    for key, phase in failures:
        print(f"待补跑 {key}/{phase}，详见结果包中的日志。", file=sys.stderr)
    return 0 if complete else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=REPO.parent / "fgvc-data")
    parser.add_argument("--source-zip", type=Path, default=REPO / f"{SOURCE_NAME}.zip")
    parser.add_argument("--run-dir", type=Path, default=REPO / "runs" / RUN_NAME)
    parser.add_argument("--check", action="store_true", help="Check local assets and CUDA without training")
    args = parser.parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    with (run_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with tempfile.TemporaryDirectory(prefix=".author-", dir=run_dir) as temporary:
            source_dir = Path(temporary) / SOURCE_NAME
            prepare_source(args.source_zip.expanduser(), source_dir)
            weights, data_dir = prepare_data(args.data_root.expanduser().resolve(), run_dir)
            worker = [sys.executable, str(Path(__file__).resolve()), "_offline_train", str(weights)]
            subprocess.run(worker, cwd=source_dir, env=env, check=True)
            commands = author_commands(source_dir, data_dir, run_dir)
            print(f"离线检查通过。原版提交 {REVISION}，共 {len(commands)} 组。")
            if args.check:
                return 0
            return run_batch(run_dir, source_dir, commands, worker, env)


if __name__ == "__main__":
    try:
        if sys.argv[1:2] == ["_offline_train"]:
            train_worker(sys.argv[2], sys.argv[3:])
        else:
            sys.exit(main())
    except BlockingIOError:
        sys.exit("已有进程正在使用此批次目录。")
    except (OSError, ValueError, BadZipFile, subprocess.CalledProcessError) as error:
        sys.exit(f"批跑未完成。{error}")
