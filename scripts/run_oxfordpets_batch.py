"""离线批跑 OxfordPets，复用已完成的实验并生成一个结果包。"""

import argparse
import csv
import fcntl
import io
import os
import re
import subprocess
import sys
from collections import deque
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from export_oxfordpets_results import EVAL_LOGS, REPO_DIR, RESULT_PATTERN, SUMMARY_PATH


RESOLUTIONS = (96, 144, 192)
SEEDS = (1, 2, 3)
EPOCHS = 50
CONFIG = "vit_b16_ep50.yaml"
ATTRIBUTES = ("color", "shape", "size", "structure", "outline")
RECIPE = {
    "DATASET_CONFIG_FILE": "configs/datasets/oxford_pets.yaml",
    "BASE_CONFIG_FILE": f"configs/trainers/CoOp/{CONFIG}",
    "LOREAL_CONFIG_FILE": f"configs/trainers/CoOp_LOREAL/{CONFIG}",
    "SHOTS": "16",
    "LOREAL_DIM": "32",
    "LOREAL_COEF1": "1.0",
    "LOREAL_COEF2": "2.0",
    "LOREAL_ALIGN_MIX_MAX": "1.0",
    "LOREAL_ALIGN_MIX_START": "0.0",
    "LOREAL_COEF_BPD": "0.1",
    "LOREAL_COEF_MARGIN": "0.0",
    "LOREAL_N_ATT": "2",
}
METHODS = ("CoOp 224->LR", "CoOp LR->LR", "LOREAL", "Equal fusion")
LOG_NAMES = (
    "stage1_standard_teacher.log",
    "baseline_hr_train_lr_new_eval.log",
    *(name for _, name in EVAL_LOGS),
)
MODEL_STAGES = (
    "stage1_students_pretraining_first",
    "stage2_students_pretraining_second",
    "stage3_students_sd",
)


@dataclass
class Trial:
    run_dir: Path
    summary: Path
    counts: dict
    fusion_report: Path | None = None

    def has_checkpoints(self, resolution, seed):
        output = self.run_dir / "output/CoOp_LOREAL/base2new/train_base/oxford_pets"
        for index, stage in enumerate(MODEL_STAGES):
            folder = output / f"CoOp_LOREAL_{stage}"
            if index:
                folder /= str(resolution)
            folder = folder / CONFIG / f"seed{seed}"
            learners = ("prompt_learner", "prompt_learner2") if index == 2 else ("prompt_learner",)
            if not all((folder / learner / f"model.pth.tar-{EPOCHS}").is_file() for learner in learners):
                return False
        return True


def matching_results(summary, resolution, seed):
    text = summary.read_text(encoding="utf-8", errors="replace")
    header, _, footer = text.partition("\nKey low-resolution results\n")
    if "\nOutputs: " not in footer:
        return None
    settings = dict(line.split("=", 1) for line in header.splitlines() if "=" in line)
    settings.setdefault("loreal_coef_margin", "0.0")
    expected = {key.lower(): value for key, value in RECIPE.items()}
    expected.update(
        dataset="oxford_pets", resolution=str(resolution), seed=str(seed),
        loreal_attr_texts=",".join(ATTRIBUTES),
    )
    for key, value in expected.items():
        actual = settings.get(key)
        if actual == value:
            continue
        try:
            if float(actual) == float(value):
                continue
        except (TypeError, ValueError):
            pass
        return None

    counts = []
    for index, name in enumerate(LOG_NAMES):
        log_path = summary.parent / name
        if not log_path.is_file():
            return None
        log = log_path.read_text(encoding="utf-8", errors="replace")
        args, _, recorded = log.partition("** Config **\n************\n")
        config = set(recorded.split("\nCollecting env info ...", 1)[0].splitlines())
        split = "new" if index % 2 else "base"
        osize = 224 if index == 0 or split == "new" else resolution
        required = {
            f"  MAX_EPOCH: {EPOCHS}", "    NAME: ViT-B/16", f"SEED: {seed}",
            f"  OSIZE: {osize}", f"  TOSIZE: {resolution}", f"  NUM_SHOTS: {RECIPE['SHOTS']}",
            f"  SUBSAMPLE_CLASSES: {split}",
        }
        matches = RESULT_PATTERN.findall(log)
        if not matches or not required <= config:
            return None
        if split == "new" and f"load_epoch: {EPOCHS}" not in args.splitlines():
            return None
        total, correct = (int(value.replace(",", "")) for value in matches[-1][:2])
        if not total or not 0 <= correct <= total:
            return None
        counts.append((correct, total))
    if any(counts[index][1] != counts[index % 2][1] for index in range(2, len(counts))):
        return None
    return {method: tuple(counts[2 * i:2 * i + 2]) for i, method in enumerate(METHODS[:3])}


def load_fusion(trial):
    report = REPO_DIR / "results" / f"oxfordpets-equal-fusion-{trial.run_dir.name}.txt"
    if not report.is_file():
        return False
    text = report.read_text(encoding="utf-8", errors="replace")
    source = re.search(r"^Baseline: (.+)$", text, re.MULTILINE)
    if not source or Path(source[1]).name != trial.run_dir.name:
        return False
    if "\nFusion: 0.5 * CoOp logits + 0.5 * LOREAL logits\n" not in text:
        return False

    fused = []
    for index, split in enumerate(("Base", "New")):
        block = re.search(rf"^\[{split}\] samples=([\d,]+)\n([^\[]*)", text, re.MULTILINE)
        if not block:
            return False
        total = int(block[1].replace(",", ""))
        for label, method in zip(("CoOp", "LOREAL"), METHODS[1:3]):
            row = re.search(rf"^  {label} +correct=([\d,]+).*logged_correct=([\d,]+)$", block[2], re.MULTILINE)
            correct, expected_total = trial.counts[method][index]
            if not row or total != expected_total:
                return False
            if any(int(value.replace(",", "")) != correct for value in row.groups()):
                return False
        row = re.search(r"^  Fusion +correct=([\d,]+)", block[2], re.MULTILINE)
        if not row:
            return False
        correct = int(row[1].replace(",", ""))
        if not 0 <= correct <= total:
            return False
        fused.append((correct, total))
    trial.counts[METHODS[3]] = tuple(fused)
    trial.fusion_report = report
    return True


def find_trial(resolution, seed):
    runs = [
        *REPO_DIR.glob("runs/loreal-offline-*"),
        *REPO_DIR.glob("runs/history/loreal-offline-*"),
    ]
    path = SUMMARY_PATH.replace("res*", f"res{resolution}").replace("seed*", f"seed{seed}")
    summaries = [(run_dir, run_dir / path) for run_dir in runs if (run_dir / path).is_file()]
    summaries.sort(key=lambda pair: pair[1].stat().st_mtime_ns, reverse=True)

    with_checkpoints = latest = None
    for run_dir, summary in summaries:
        counts = matching_results(summary, resolution, seed)
        if counts is None:
            continue
        trial = Trial(run_dir, summary, counts)
        if load_fusion(trial):
            return trial
        if with_checkpoints is None and trial.has_checkpoints(resolution, seed):
            with_checkpoints = trial
        if latest is None:
            latest = trial
    return with_checkpoints or latest


def run_command(command, env):
    tail = deque(maxlen=24)
    with subprocess.Popen(
        command, cwd=REPO_DIR, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    ) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            tail.append(line)
    if process.returncode:
        raise RuntimeError(f"子进程退出码 {process.returncode}\n{''.join(tail).rstrip()}")


def batch_env(resolution, seed):
    env = os.environ.copy()
    for key in ("LOREAL_OFFLINE_ACTIVE", "LOREAL_BASELINE_RUN_DIR"):
        env.pop(key, None)
    env.update(RECIPE)
    env.update(
        RES=str(resolution), SEED=str(seed), CONFIG=CONFIG, LOAD_EPOCH=str(EPOCHS),
        FORCE="False", RESET_LOREAL="0", PYTHONUNBUFFERED="1", PYTHONNOUSERSITE="1",
        PYTHON=env.get("PYTHON") or sys.executable,
    )
    for index, attribute in enumerate(ATTRIBUTES, start=1):
        env[f"LOREAL_ATT{index}_TEXT"] = attribute
    return env


def rates(counts):
    base, new = (100 * correct / total for correct, total in counts)
    return base, new, 2 * base * new / (base + new) if base + new else 0.0


def write_bundle(destination, trials, failures):
    summary = [
        "OxfordPets 离线批跑", f"ViT-B/16，{RECIPE['SHOTS']} shots，{EPOCHS} epochs",
        f"已完成 {sum(trial.fusion_report is not None for trial in trials.values())}"
        f"/{len(RESOLUTIONS) * len(SEEDS)} 组（基线和融合齐全）",
        "每列以百分数表示，按种子取均值 ± 样本标准差。H 先在每个种子内计算。",
        "CoOp 224->LR 从 224×224 训练并在目标分辨率测试。CoOp LR->LR 在目标分辨率训练和测试。",
        "Equal fusion 使用 0.5 × CoOp LR->LR logits + 0.5 × LOREAL logits。",
    ]
    table = io.StringIO(newline="")
    writer = csv.writer(table)
    writer.writerow((
        "resolution", "seed", "method", "base_correct", "base_total", "new_correct", "new_total",
        "base_pct", "new_pct", "h_pct", "run",
    ))
    with TemporaryDirectory(dir=destination.parent, prefix=".oxfordpets-batch-") as directory:
        temporary = Path(directory) / destination.name
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            for resolution in RESOLUTIONS:
                summary.extend(("", f"{resolution}×{resolution}"))
                for method in METHODS:
                    scores = [
                        rates(trial.counts[method]) for (res, _), trial in trials.items()
                        if res == resolution and method in trial.counts
                    ]
                    if not scores:
                        continue
                    columns = [
                        f"{mean(column):.2f} ± {stdev(column):.2f}" if len(column) > 1
                        else f"{column[0]:.2f}" for column in zip(*scores)
                    ]
                    base, new, h = columns
                    summary.append(f"  {method:<13} n={len(scores)}  Base={base}  New={new}  H={h}")
                deltas = [
                    rates(trial.counts[METHODS[3]])[2] - rates(trial.counts[METHODS[2]])[2]
                    for (res, _), trial in trials.items() if res == resolution and trial.fusion_report
                ]
                if deltas:
                    summary.append(f"  等权融合相对 LOREAL 的配对 H 差值均值 {mean(deltas):+.2f} 个百分点")
            for (resolution, seed), trial in sorted(trials.items()):
                folder = f"res{resolution}/seed{seed}"
                for path in (trial.summary, *(trial.summary.parent / name for name in LOG_NAMES)):
                    archive.write(path, f"{folder}/{path.name}")
                if trial.fusion_report:
                    archive.write(trial.fusion_report, f"{folder}/equal-fusion.txt")
                for method, counts in trial.counts.items():
                    writer.writerow((
                        resolution, seed, method, *counts[0], *counts[1],
                        *(f"{value:.6f}" for value in rates(counts)), trial.run_dir.name,
                    ))
            for (resolution, seed), error in failures.items():
                summary.extend(("", f"待完成 {resolution}×{resolution} seed {seed}", error))
            archive.writestr("batch_summary.txt", "\n".join(summary) + "\n")
            archive.writestr("scores.csv", table.getvalue().encode("utf-8-sig"))
        temporary.replace(destination)


def run_batch(data_root, destination):
    trials = {}
    failures = {}
    jobs = list(product(RESOLUTIONS, SEEDS))
    missing = [
        path for path in (
            data_root / "oxford_pets/images",
            data_root / "oxford_pets/split_zhou_OxfordPets.json",
            data_root / "weights/ViT-B-16.pt",
        ) if not path.exists()
    ]
    for number, (resolution, seed) in enumerate(jobs, start=1):
        key = (resolution, seed)
        print(f"[{number}/{len(jobs)}] {resolution}×{resolution} seed {seed}", flush=True)
        phase = "查找已完成的实验"
        try:
            trial = find_trial(resolution, seed)
            if trial:
                trials[key] = trial
                if trial.fusion_report:
                    print(f"复用已有成绩 {trial.run_dir.name}", flush=True)
                    continue
            phase = "检查本地数据和权重"
            if missing:
                raise FileNotFoundError("缺少本地文件\n" + "\n".join(map(str, missing)))
            env = batch_env(resolution, seed)
            if not trial or not trial.has_checkpoints(resolution, seed):
                phase = "训练和评估基线"
                run_command(["bash", "scripts/run_oxfordpets_offline.sh", str(data_root)], env)
                trial = find_trial(resolution, seed)
                if not trial or not trial.has_checkpoints(resolution, seed):
                    raise RuntimeError("找不到本次训练的完整日志和检查点")
                trials[key] = trial
            else:
                print(f"复用已有检查点 {trial.run_dir.name}", flush=True)
            phase = "评估等权融合"
            run_command([
                env["PYTHON"], "scripts/compare_oxfordpets_predictions.py",
                str(trial.run_dir), "--data-root", str(data_root),
            ], env)
            if not load_fusion(trial):
                raise RuntimeError("融合报告中的基线正确数需要与原日志一致")
        except (OSError, RuntimeError, ValueError) as error:
            failures[key] = f"{phase}\n{error}"
            print(f"该组待完成，详细信息将写入结果包。{phase}", file=sys.stderr, flush=True)
        except KeyboardInterrupt:
            for pending in jobs[number - 1:]:
                failures[pending] = "批跑已中断。"
            break

    write_bundle(destination, trials, failures)
    print(f"批跑结果包 {destination}", flush=True)
    if failures:
        print(f"还有 {len(failures)} 组待完成，详见包内 batch_summary.txt。", flush=True)
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=REPO_DIR.parent / "fgvc-data")
    args = parser.parse_args()
    results = REPO_DIR / "results"
    results.mkdir(exist_ok=True)
    with (results / ".oxfordpets-batch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, "已有 OxfordPets 批跑正在执行。\n")
        return run_batch(args.data_root.expanduser().resolve(), results / "oxfordpets-batch.zip")


if __name__ == "__main__":
    sys.exit(main())
