#!/usr/bin/env python3
"""Run the Table 1 CoOp comparison on the remaining JSON-split datasets offline."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
from statistics import mean
import subprocess
import sys
import tempfile
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

import run_loreal_paper_table1 as baseline


RESOLUTIONS = (96, 144, 192)
DEFAULT_DATASETS = ("food101", "ucf101")
# Each entry gives the dataset directory, image subdirectories, and published split.
DATASETS = {
    "food101": ("food-101", ("images",), "split_zhou_Food101.json"),
    "ucf101": ("ucf101", ("UCF-101-midframes",), "split_zhou_UCF101.json"),
    "stanford_cars": ("stanford_cars", ("cars_train", "cars_test"), "split_zhou_StanfordCars.json"),
    "sun397": ("sun397", ("SUN397",), "split_zhou_SUN397.json"),
}
PAPER = {
    "food101": {
        96: ((23.03, 30.37, 26.20), (50.92, 38.96, 44.14)),
        144: ((78.22, 79.14, 78.68), (82.25, 82.57, 82.41)),
        192: ((87.99, 87.15, 87.57), (88.25, 88.67, 88.46)),
    },
    "ucf101": {
        96: ((36.14, 30.56, 33.12), (52.33, 39.64, 45.11)),
        144: ((79.89, 52.60, 63.43), (80.46, 68.35, 73.91)),
        192: ((84.95, 59.98, 70.31), (85.04, 59.56, 70.06)),
    },
    "stanford_cars": {
        96: ((17.37, 14.19, 15.62), (27.61, 18.16, 21.91)),
        144: ((65.39, 57.04, 60.93), (67.89, 59.98, 63.69)),
        192: ((76.06, 66.50, 70.96), (78.81, 69.52, 73.87)),
    },
    "sun397": {
        96: ((35.24, 30.86, 32.90), (52.83, 36.03, 42.84)),
        144: ((73.90, 64.17, 68.69), (76.59, 67.66, 71.85)),
        192: ((80.29, 68.20, 73.75), (81.28, 71.01, 75.80)),
    },
}
METHODS = (("CoOp", "coop_base_eval", "coop_new_eval"), ("CoOp+LOREAL", "stage3", "stage4"))


def check_inputs(data_root, datasets):
    errors, digests = [], {}
    weights = data_root / "weights/ViT-B-16.pt"
    if not weights.is_file() or baseline.sha256(weights) != baseline.WEIGHT_DIGEST:
        errors.append(f"本地 ViT-B/16 权重缺失或校验失败 {weights}")
    for dataset in datasets:
        folder, image_dirs, split = DATASETS[dataset]
        root = data_root / folder
        split_file = root / split
        missing = [root / name for name in image_dirs if not (root / name).is_dir()]
        errors.extend(f"缺少图片目录 {path}" for path in missing)
        if not split_file.is_file():
            errors.append(f"缺少官方数据划分文件 {split_file}")
            continue
        if missing:
            continue
        try:
            sections = json.loads(split_file.read_bytes())
            # Stanford Cars lists cars_train/ and cars_test/ in the split itself.
            image_root = root if len(image_dirs) > 1 else root / image_dirs[0]
            for section in ("train", "val", "test"):
                records = sections[section]
                if not isinstance(records, list) or not records:
                    raise ValueError(f"{section} 划分缺少样本")
                for filename, _, _ in records:
                    relative = Path(filename)
                    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
                        raise ValueError(f"划分包含无效的图片路径 {filename}")
                    if len(image_dirs) > 1 and relative.parts[0] not in image_dirs:
                        raise ValueError(f"划分包含未登记的图片目录 {filename}")
                    if not (image_root / relative).is_file():
                        raise ValueError(f"缺少 {section} 划分中的图片 {image_root / relative}")
            digests[f"{folder}/{split}"] = baseline.sha256(split_file)
            print(f"验证通过 {dataset}", flush=True)
        except (KeyError, OSError, TypeError, ValueError) as error:
            errors.append(f"检查划分失败 {split_file}。{error}")
    if errors:
        raise ValueError("本地文件检查未通过。\n" + "\n".join(errors))
    return weights, digests


def isolate_data(data_root, run_dir, datasets, digests):
    data_dir = run_dir / "data"
    for dataset in datasets:
        folder, image_dirs, split = DATASETS[dataset]
        original, destination = data_root / folder, data_dir / folder
        destination.mkdir(parents=True, exist_ok=True)
        for name in image_dirs:
            link = destination / name
            if not link.is_symlink():
                link.symlink_to(original / name, target_is_directory=True)
            if link.resolve() != (original / name).resolve():
                raise ValueError(f"批次图片目录与本地数据不一致 {link}")
        split_file = destination / split
        if not split_file.exists():
            temporary = split_file.with_suffix(".tmp")
            temporary.write_bytes((original / split).read_bytes())
            temporary.replace(split_file)
        if baseline.sha256(split_file) != digests[f"{folder}/{split}"]:
            raise ValueError(f"批次的划分文件已改变 {split_file}")
    return data_dir


def training_plan(source_dir, data_dir, run_dir, datasets):
    preview = subprocess.check_output([
        "bash", "scripts/run_coop_loreal.sh", "--dry-run", "--stage", "all",
        "--data-root", str(data_dir), "--output-root", str(run_dir),
        "--datasets", ",".join(datasets), "--resolutions", ",".join(map(str, RESOLUTIONS)),
        "--seeds", ",".join(map(str, baseline.SEEDS)), "--shots", str(baseline.SHOTS),
    ], cwd=source_dir, text=True)
    groups = {(resolution, dataset, seed): [] for resolution in RESOLUTIONS
              for dataset in datasets for seed in baseline.SEEDS}
    for line in preview.splitlines():
        if line.startswith("+ python train.py "):
            command = shlex.split(line)[3:]
            resolution = int(command[command.index("LOREAL.TOSIZE") + 1])
            dataset = Path(command[command.index("--dataset-config-file") + 1]).stem
            seed = int(command[command.index("--seed") + 1])
            groups[resolution, dataset, seed].append(command)

    teachers, pairs = {}, {}
    for (resolution, dataset, seed), commands in groups.items():
        if len(commands) != len(baseline.PHASES):
            raise ValueError(f"作者脚本的阶段数与计划不符 {resolution} {dataset} seed {seed}")
        author = dict(zip(baseline.PHASES, commands))
        # Stage 1 shares its output path across resolutions in the author launcher.
        teachers.setdefault((dataset, seed), {"stage1": author["stage1"]})
        coop_new = author["stage1_eval"]
        coop_base = coop_new.copy()
        coop_base[coop_base.index("DATASET.SUBSAMPLE_CLASSES") + 1] = "base"
        evaluation_dir = run_dir / "coop_eval" / str(resolution) / dataset
        for subset, command in (("base", coop_base), ("new", coop_new)):
            original = baseline.phase_output(command)
            destination = evaluation_dir / subset / original.parent.name / original.name
            command[command.index("--output-dir") + 1] = str(destination)
        pairs[resolution, dataset, seed] = {
            "coop_base_eval": coop_base, "coop_new_eval": coop_new,
            "stage2": author["stage2"], "stage3": author["stage3"], "stage4": author["stage4"],
        }
    return teachers, pairs


def read_saved(phases, upstream_ready=True):
    saved = {}
    for index, (phase, command) in enumerate(phases.items()):
        destination = baseline.phase_output(command)
        if destination.exists():
            score = baseline.phase_score(destination, phase)
            if score is None or len(saved) != index or not upstream_ready:
                raise ValueError(f"已保存阶段缺少结果或上游检查点 {destination}")
            saved[phase] = score
    return saved


def run_steps(phases, saved, worker, env, source_dir, log_dir):
    for phase, command in phases.items():
        if phase in saved:
            continue
        print(f"  运行 {phase}", flush=True)
        log = log_dir / f"{phase}.log"
        score = baseline.run_phase(worker, command, source_dir, log, env, phase)
        if score is None:
            print(f"待补跑 {phase}。详见 {log}", file=sys.stderr)
            break
        saved[phase] = score


def save_results(run_dir, bundle, datasets, saved, teacher_hashes, completed):
    seed_rows, comparison = [], []
    for resolution in RESOLUTIONS:
        for dataset in datasets:
            for (method, base_phase, new_phase), paper in zip(METHODS, PAPER[dataset][resolution]):
                scores = []
                for seed in baseline.SEEDS:
                    phases = saved[resolution, dataset, seed]
                    if base_phase in phases and new_phase in phases:
                        base, new = phases[base_phase], phases[new_phase]
                        metrics = base, new, baseline.harmonic(base, new)
                        scores.append(metrics)
                        seed_rows.append((resolution, dataset, seed, method, *(f"{value:.6f}" for value in metrics)))
                measured = tuple(map(mean, zip(*scores))) if len(scores) == len(baseline.SEEDS) else ()
                deltas = tuple(value - target for value, target in zip(measured, paper))
                values = [f"{value:.6f}" for value in (*measured, *deltas)] if measured else [""] * 6
                comparison.append((resolution, dataset, method, len(scores), *paper, *values))

    bundle.parent.mkdir(parents=True, exist_ok=True)
    temporary = bundle.with_suffix(".tmp")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("summary.txt", (
            f"LOREAL Table 1 | 已完成 {completed}/{len(saved)} 组新增配对\n"
            "CoOp 在 224×224 训练，每个数据集和种子的教师在三档尺寸间复用。\n"
            "CoOp+LOREAL 在目标尺寸训练学生并蒸馏。H 按种子计算后取均值。\n"
        ))
        archive.writestr("scores.csv", baseline.csv_text(("resolution", "dataset", "seed", "method", "base", "new", "h"), seed_rows))
        archive.writestr("paper_comparison.csv", baseline.csv_text((
            "resolution", "dataset", "method", "seeds_completed", "paper_base", "paper_new", "paper_h",
            "base_mean", "new_mean", "h_mean", "base_delta_pp", "new_delta_pp", "h_delta_pp",
        ), comparison))
        archive.writestr("teacher_sha256.json", json.dumps(teacher_hashes, indent=2) + "\n")
        archive.write(run_dir / "recipe.json", "recipe.json")
        for log in sorted((run_dir / "logs").rglob("*.log")):
            archive.write(log, log.relative_to(run_dir))
    temporary.replace(bundle)
    print(f"已完成 {completed}/{len(saved)} 组新增配对。结果包 {bundle}", flush=True)


def run_batch(plan, teachers, worker, env, source_dir, run_dir, bundle, datasets):
    teacher_results = {key: read_saved(phases) for key, phases in teachers.items()}
    saved = {key: read_saved(phases, upstream_ready=bool(teacher_results[key[1:]]))
             for key, phases in plan.items()}
    try:
        for index, ((dataset, seed), steps) in enumerate(teachers.items(), 1):
            print(f"[教师 {index}/{len(teachers)}] {dataset} seed {seed}", flush=True)
            logs = run_dir / "logs" / "224" / dataset / f"seed{seed}"
            run_steps(steps, teacher_results[dataset, seed], worker, env, source_dir, logs)
        for index, ((resolution, dataset, seed), steps) in enumerate(plan.items(), 1):
            if not teacher_results[dataset, seed]:
                continue
            print(f"[配对 {index}/{len(plan)}] {resolution}×{resolution} {dataset} seed {seed}", flush=True)
            logs = run_dir / "logs" / str(resolution) / dataset / f"seed{seed}"
            run_steps(steps, saved[resolution, dataset, seed], worker, env, source_dir, logs)
    finally:
        hashes = {}
        for (dataset, seed), phases in teachers.items():
            if teacher_results[dataset, seed]:
                directory = baseline.phase_output(phases["stage1"])
                hashes[f"{dataset}/seed{seed}"] = baseline.sha256(directory / f"prompt_learner/model.pth.tar-{baseline.EPOCHS}")
        completed = sum(len(saved[key]) == len(phases) for key, phases in plan.items())
        save_results(run_dir, bundle, datasets, saved, hashes, completed)
    return 0 if completed == len(plan) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DEFAULT_DATASETS)
    parser.add_argument("--data-root", type=Path, default=baseline.REPO.parent / "fgvc-data")
    parser.add_argument("--source-zip", type=Path, default=baseline.REPO / f"{baseline.SOURCE_NAME}.zip")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--check", action="store_true", help="Check local assets and CUDA without training")
    args = parser.parse_args()
    datasets = tuple(dataset for dataset in DATASETS if dataset in args.datasets)
    data_root = args.data_root.expanduser().resolve()
    weights, digests = check_inputs(data_root, datasets)
    name = "loreal-paper-table1-" + "-".join(datasets)
    default_run = baseline.REPO / "runs" / name
    run_dir = (args.run_dir or default_run).expanduser().resolve()
    result_dir = baseline.REPO / "results" if run_dir == default_run.resolve() else run_dir
    bundle = result_dir / f"{name}.zip"
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    with tempfile.TemporaryDirectory(prefix="loreal-table1-") as temporary:
        source_dir = Path(temporary) / baseline.SOURCE_NAME
        baseline.prepare_source(args.source_zip.expanduser(), source_dir)
        worker = [sys.executable, str(Path(baseline.__file__).resolve()), "_offline_train", str(weights)]
        subprocess.run(worker, cwd=source_dir, env=env, check=True)
        if args.check:
            print(f"预检通过。可离线运行 {len(datasets) * len(RESOLUTIONS) * len(baseline.SEEDS)} 组配对。")
            return 0

        run_dir.mkdir(parents=True, exist_ok=True)
        with (run_dir / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            recipe = {
                "source_commit": baseline.REVISION, "source_content_sha256": baseline.SOURCE_DIGEST,
                "data_root": str(data_root), "split_sha256": digests, "weights_sha256": baseline.WEIGHT_DIGEST,
                "launcher_sha256": baseline.sha256(Path(__file__)),
                "source_preparation_sha256": baseline.sha256(Path(baseline.__file__)),
                "compatibility": list(baseline.COMPATIBILITY), "datasets": list(datasets),
                "resolutions": list(RESOLUTIONS), "teacher_resolution": 224, "seeds": list(baseline.SEEDS),
                "shots": baseline.SHOTS, "train_epochs": baseline.EPOCHS, "temperature": 1.0,
            }
            recipe_path = run_dir / "recipe.json"
            if recipe_path.exists():
                if json.loads(recipe_path.read_text(encoding="utf-8")) != recipe:
                    raise ValueError(f"批次的脚本或输入已改变。可用 --run-dir 指定新目录 {run_dir}")
            else:
                baseline.write_json(recipe_path, recipe)
            data_dir = isolate_data(data_root, run_dir, datasets, digests)
            teachers, plan = training_plan(source_dir, data_dir, run_dir, datasets)
            return run_batch(plan, teachers, worker, env, source_dir, run_dir, bundle, datasets)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BlockingIOError:
        sys.exit("已有进程正在使用此批次目录。")
    except KeyboardInterrupt:
        sys.exit("已停止批跑。可用相同命令续跑。")
    except (OSError, ValueError, BadZipFile, subprocess.CalledProcessError) as error:
        sys.exit(f"配对实验未完成。{error}")
