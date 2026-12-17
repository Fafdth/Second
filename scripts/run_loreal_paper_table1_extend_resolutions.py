#!/usr/bin/env python3
"""Fill the 96x96 and 192x192 CoOp and CoOp+LOREAL results for the extension datasets."""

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
import run_loreal_paper_table1_extend as extension


NAME = "loreal-paper-table1-extension-resolutions"
RESOLUTIONS = (96, 192)
PAPER = {
    96: {
        "caltech101": ((70.95, 65.16, 67.93), (83.21, 72.60, 77.54)),
        "dtd": ((47.45, 36.47, 41.24), (62.85, 47.45, 54.07)),
        "eurosat": ((54.36, 52.05, 53.18), (79.71, 67.41, 73.05)),
    },
    144: extension.TARGETS,
    192: {
        "caltech101": ((98.19, 91.48, 94.72), (98.32, 91.70, 94.89)),
        "dtd": ((78.01, 47.83, 59.30), (79.94, 50.75, 62.09)),
        "eurosat": ((87.19, 62.13, 72.56), (89.71, 68.26, 77.53)),
    },
}
METHODS = (("CoOp", "coop_base_eval", "coop_new_eval"), ("CoOp+LOREAL", "stage3", "stage4"))
PHASES = ("coop_base_eval", "coop_new_eval", "stage2", "stage3", "stage4")


def reference_inputs(reference):
    path = reference / "recipe.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data_root = Path(data["data_root"])
    weights, splits = extension.check_inputs(data_root)
    expected = {
        "source_commit": baseline.REVISION, "split_sha256": splits, "weights_sha256": baseline.WEIGHT_DIGEST,
        "resolution": 144, "teacher_resolution": 224, "seeds": list(baseline.SEEDS),
        "shots": baseline.SHOTS, "train_epochs": baseline.EPOCHS, "temperature": 1.0,
    }
    if any(data.get(key) != value for key, value in expected.items()):
        raise ValueError(f"144 档批次与当前配置或数据不一致 {path}")
    data_dir = reference / "data"
    for folder, images, split in extension.DATASETS.values():
        snapshot = data_dir / folder
        if (snapshot / images).resolve() != (data_root / folder / images).resolve():
            raise ValueError(f"144 档图片目录与当前数据不一致 {snapshot / images}")
        if baseline.sha256(snapshot / split) != splits[f"{folder}/{split}"]:
            raise ValueError(f"144 档的划分文件已改变 {snapshot / split}")
    return weights, data_dir, baseline.sha256(path)


def read_reference(source_dir, data_dir, reference):
    stages = extension.training_plan(source_dir, data_dir, reference)
    teachers, hashes, scores, logs = {}, {}, {}, {}
    for (dataset, seed), phases in stages.items():
        key = f"{dataset}/seed{seed}"
        directory = baseline.phase_output(phases["stage1"])
        teachers[dataset, seed] = directory
        hashes[key] = baseline.sha256(directory / f"prompt_learner/model.pth.tar-{baseline.EPOCHS}")
        values = {}
        for phase in extension.PHASES:
            log = reference / "logs" / key / f"{phase}.log"
            value = baseline.score(log)
            if value is None:
                raise ValueError(f"144 档缺少完整日志 {log}")
            values[phase] = value
            logs[f"logs/144/{key}/{phase}.log"] = log
        for method, base, new in extension.METHODS:
            scores[144, dataset, seed, method] = values[base], values[new]
    return teachers, hashes, scores, logs


def training_plan(source_dir, data_dir, run_dir, teachers):
    plan = {}
    for resolution in RESOLUTIONS:
        output = run_dir / str(resolution)
        preview = subprocess.check_output([
            "bash", "scripts/run_coop_loreal.sh", "--dry-run", "--stage", "all",
            "--data-root", str(data_dir), "--output-root", str(output),
            "--datasets", ",".join(extension.DATASETS), "--resolutions", str(resolution),
            "--seeds", ",".join(map(str, baseline.SEEDS)), "--shots", str(baseline.SHOTS),
        ], cwd=source_dir, text=True)
        groups = {key: [] for key in teachers}
        for line in preview.splitlines():
            if line.startswith("+ python train.py "):
                command = shlex.split(line)[3:]
                dataset = Path(command[command.index("--dataset-config-file") + 1]).stem
                seed = int(command[command.index("--seed") + 1])
                groups[dataset, seed].append(command)
        for (dataset, seed), commands in groups.items():
            if len(commands) != len(baseline.PHASES):
                raise ValueError(f"作者脚本生成的阶段数与计划不符 {resolution} {dataset} seed {seed}")
            author = dict(zip(baseline.PHASES, commands))
            teacher = str(teachers[dataset, seed])
            coop_new = author["stage1_eval"]
            coop_new[coop_new.index("--model-dir") + 1] = teacher
            coop_base = coop_new.copy()
            coop_base[coop_base.index("DATASET.SUBSAMPLE_CLASSES") + 1] = "base"
            coop_base[coop_base.index("--output-dir") + 1] = str(output / "coop_base_eval" / dataset / f"seed{seed}")
            phases = {"coop_base_eval": coop_base, "coop_new_eval": coop_new}
            for phase in ("stage2", "stage3", "stage4"):
                command = author[phase]
                if phase in ("stage3", "stage4"):
                    command[command.index("LOREAL.STAGE1_DIR") + 1] = teacher
                phases[phase] = command
            plan[resolution, dataset, seed] = phases
    return plan


def save_results(run_dir, scores, logs, completed, total):
    seed_rows, comparison = [], []
    for resolution, targets in PAPER.items():
        for dataset, methods in targets.items():
            for (method, _, _), paper in zip(METHODS, methods):
                rows = []
                for seed in baseline.SEEDS:
                    key = resolution, dataset, seed, method
                    if key in scores:
                        base, new = scores[key]
                        metrics = base, new, baseline.harmonic(base, new)
                        rows.append(metrics)
                        seed_rows.append((*key, *(f"{value:.6f}" for value in metrics)))
                measured = tuple(map(mean, zip(*rows))) if len(rows) == len(baseline.SEEDS) else ()
                deltas = tuple(value - target for value, target in zip(measured, paper))
                values = [f"{value:.6f}" for value in (*measured, *deltas)] if measured else [""] * 6
                comparison.append((resolution, dataset, method, len(rows), *paper, *values))

    bundle = baseline.REPO / "results" / f"{run_dir.name}.zip"
    bundle.parent.mkdir(parents=True, exist_ok=True)
    temporary = bundle.with_suffix(".tmp")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("summary.txt", (
            f"LOREAL Table 1 | 已完成 {completed}/{total} 组新增配对\n"
            "合并 144×144 批次和新增的 96×96、192×192 配对结果。\n"
            "CoOp 复用 224×224 的检查点。CoOp+LOREAL 在目标尺寸训练学生并蒸馏。\n"
            "H 按种子计算后取均值。\n"
        ))
        archive.writestr("scores.csv", baseline.csv_text(("resolution", "dataset", "seed", "method", "base", "new", "h"), seed_rows))
        archive.writestr("paper_comparison.csv", baseline.csv_text((
            "resolution", "dataset", "method", "seeds_completed", "paper_base", "paper_new", "paper_h",
            "base_mean", "new_mean", "h_mean", "base_delta_pp", "new_delta_pp", "h_delta_pp",
        ), comparison))
        archive.write(run_dir / "recipe.json", "recipe.json")
        for name, path in sorted(logs.items()):
            if path.is_file():
                archive.write(path, name)
    temporary.replace(bundle)
    print(f"已完成 {completed}/{total} 组新增配对。结果包 {bundle}")


def run_batch(plan, scores, logs, worker, env, source_dir, run_dir):
    saved = {key: {} for key in plan}
    for (resolution, dataset, seed), phases in plan.items():
        measured = saved[resolution, dataset, seed]
        for phase, command in phases.items():
            name = f"logs/{resolution}/{dataset}/seed{seed}/{phase}.log"
            logs[name] = run_dir / name
            destination = baseline.phase_output(command)
            if destination.exists():
                score = baseline.phase_score(destination, phase)
                if score is None or len(measured) != PHASES.index(phase):
                    raise ValueError(f"已保存阶段缺少结果或上游检查点 {destination}")
                measured[phase] = score
    try:
        for index, (key, phases) in enumerate(plan.items(), 1):
            resolution, dataset, seed = key
            measured = saved[key]
            for phase, command in phases.items():
                if phase in measured:
                    continue
                print(f"[{index}/{len(plan)}] {resolution}×{resolution} {dataset} seed {seed} {phase}")
                log = logs[f"logs/{resolution}/{dataset}/seed{seed}/{phase}.log"]
                score = baseline.run_phase(worker, command, source_dir, log, env, phase)
                if score is None:
                    print(f"待补跑 {resolution}/{dataset}/seed{seed}/{phase}。详见 {log}", file=sys.stderr)
                    break
                measured[phase] = score
    finally:
        for key, measured in saved.items():
            for method, base, new in METHODS:
                if base in measured and new in measured:
                    scores[*key, method] = measured[base], measured[new]
        count = sum(len(phases) == len(PHASES) for phases in saved.values())
        save_results(run_dir, scores, logs, count, len(plan))
    return 0 if count == len(plan) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=baseline.REPO / "runs" / extension.NAME)
    parser.add_argument("--source-zip", type=Path, default=baseline.REPO / f"{baseline.SOURCE_NAME}.zip")
    parser.add_argument("--run-dir", type=Path, default=baseline.REPO / "runs" / NAME)
    args = parser.parse_args()
    reference = args.reference.expanduser().resolve()
    run_dir = args.run_dir.expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    with (run_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        weights, data_dir, reference_hash = reference_inputs(reference)
        with tempfile.TemporaryDirectory(prefix=".author-", dir=run_dir) as temporary:
            source_dir = Path(temporary) / baseline.SOURCE_NAME
            baseline.prepare_source(args.source_zip.expanduser(), source_dir)
            teachers, hashes, scores, logs = read_reference(source_dir, data_dir, reference)
            plan = training_plan(source_dir, data_dir, run_dir, teachers)
            recipe = {
                "source_commit": baseline.REVISION, "reference_dir": str(reference),
                "reference_recipe_sha256": reference_hash, "teacher_sha256": hashes,
                "launcher_sha256": baseline.sha256(Path(__file__)),
                "resolutions": list(RESOLUTIONS), "seeds": list(baseline.SEEDS),
                "shots": baseline.SHOTS, "train_epochs": baseline.EPOCHS, "temperature": 1.0,
            }
            recipe_path = run_dir / "recipe.json"
            if recipe_path.exists() and json.loads(recipe_path.read_text(encoding="utf-8")) != recipe:
                raise ValueError(f"批次的脚本或输入已改变。可用 --run-dir 指定新目录 {run_dir}")
            if not recipe_path.exists():
                baseline.write_json(recipe_path, recipe)
            worker = [sys.executable, str(Path(baseline.__file__).resolve()), "_offline_train", str(weights)]
            subprocess.run(worker, cwd=source_dir, env=env, check=True)
            return run_batch(plan, scores, logs, worker, env, source_dir, run_dir)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyError, OSError, ValueError, BadZipFile, subprocess.CalledProcessError) as error:
        sys.exit(f"配对实验未完成。{error}")
