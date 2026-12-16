#!/usr/bin/env python3
"""Run CoOp+LOREAL at 144x144 and 192x192 using the audited CoOp teachers."""

import argparse
import csv
import fcntl
import io
import json
import os
from pathlib import Path
import shlex
from statistics import mean
import subprocess
import sys
import tempfile
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

import run_loreal_paper_coop_hr_eval as hr
import run_loreal_paper_table1 as baseline


NAME = "loreal-paper-table1-loreal"
PHASES = ("stage2", "stage3", "stage4")
PAPER_LOREAL = {
    96: {dataset: methods[1] for dataset, methods in baseline.PAPER.items()},
    144: {"fgvc_aircraft": (31.75, 27.17, 29.28), "oxford_pets": (92.77, 93.96, 93.36),
          "oxford_flowers": (94.40, 68.73, 79.55)},
    192: {"fgvc_aircraft": (36.61, 25.91, 30.34), "oxford_pets": (95.84, 96.42, 96.13),
          "oxford_flowers": (97.15, 65.62, 78.33)},
}


def existing_scores(source_dir, data_dir, reference, reference_hash, coop_bundle):
    source_commands = baseline.author_commands(source_dir, data_dir, reference)
    teachers = {key: baseline.phase_output(commands[0]) for key, commands in source_commands.items()}
    teacher_hashes = {
        f"{dataset}/seed{seed}": baseline.sha256(path / "prompt_learner" / f"model.pth.tar-{baseline.EPOCHS}")
        for (dataset, seed), path in teachers.items()
    }
    scores = {}
    with ZipFile(coop_bundle) as archive:
        coop_recipe = json.loads(archive.read("recipe.json"))
        if (coop_recipe.get("reference_recipe_sha256") != reference_hash
                or coop_recipe.get("checkpoint_sha256") != teacher_hashes):
            raise ValueError(f"CoOp 结果包与本次使用的教师检查点不一致 {coop_bundle}")
        with io.TextIOWrapper(archive.open("scores.csv"), encoding="utf-8") as score_file:
            for row in csv.DictReader(score_file):
                key = int(row["resolution"]), row["dataset"], int(row["seed"]), "CoOp"
                pair = float(row["base"]), float(row["new"])
                if key in scores or not all(0 <= accuracy <= 100 for accuracy in pair):
                    raise ValueError(f"CoOp 结果包有重复或无效分数 {key}")
                scores[key] = pair
    expected = {(resolution, dataset, seed, "CoOp") for resolution in hr.PAPER
                for dataset, seed in teachers}
    if set(scores) != expected:
        raise ValueError(f"CoOp 结果包需要包含三个分辨率的完整结果 {coop_bundle}")

    earlier_logs = {}
    for dataset, seed in teachers:
        key = f"{dataset}/seed{seed}"
        paths = [reference / "logs" / key / f"{phase}.log" for phase in PHASES[1:]]
        base, new = (baseline.score(path) for path in paths)
        if base is None or new is None:
            raise ValueError(f"源批次缺少 CoOp+LOREAL 的 96×96 日志 {reference / 'logs' / key}")
        scores[96, dataset, seed, "CoOp+LOREAL"] = base, new
        earlier_logs.update({f"logs/96/{key}/{path.name}": path for path in paths})
    return teachers, teacher_hashes, scores, earlier_logs


def training_plan(source_dir, data_dir, run_dir, teachers):
    plan = {}
    for resolution in hr.RESOLUTIONS:
        preview = subprocess.check_output([
            "bash", "scripts/run_coop_loreal.sh", "--dry-run", "--stage", "all",
            "--data-root", str(data_dir), "--output-root", str(run_dir / str(resolution)),
            "--datasets", ",".join(baseline.DATASETS), "--resolutions", str(resolution),
            "--seeds", ",".join(map(str, baseline.SEEDS)), "--shots", str(baseline.SHOTS),
        ], cwd=source_dir, text=True)
        groups = {key: {} for key in teachers}
        for line in preview.splitlines():
            if not line.startswith("+ python train.py "):
                continue
            options = shlex.split(line)[3:]
            stage = options[options.index("LOREAL.STAGE") + 1]
            if stage != "2" and "LOREAL.STAGE1_DIR" not in options:
                continue
            dataset = Path(options[options.index("--dataset-config-file") + 1]).stem
            seed = int(options[options.index("--seed") + 1])
            if stage in ("3", "4"):
                options[options.index("LOREAL.STAGE1_DIR") + 1] = str(teachers[dataset, seed])
            groups[dataset, seed][f"stage{stage}"] = options
        for (dataset, seed), phases in groups.items():
            if tuple(phases) != PHASES:
                raise ValueError(f"作者脚本生成的阶段与计划不符 {resolution} {dataset} seed {seed}")
            plan[resolution, dataset, seed] = phases
    return plan


def save_results(run_dir, scores, logs, completed, total):
    per_seed, comparison = [], []
    for resolution, coop in hr.PAPER.items():
        for dataset in baseline.DATASETS:
            for method, paper in (("CoOp", coop[dataset]), ("CoOp+LOREAL", PAPER_LOREAL[resolution][dataset])):
                rows = []
                for seed in baseline.SEEDS:
                    key = resolution, dataset, seed, method
                    if key in scores:
                        base, new = scores[key]
                        metrics = base, new, baseline.harmonic(base, new)
                        rows.append(metrics)
                        per_seed.append((*key, *(f"{value:.6f}" for value in metrics)))
                measured = list(map(mean, zip(*rows))) if len(rows) == len(baseline.SEEDS) else []
                values = [f"{value:.6f}" for value in measured] or [""] * 3
                deltas = [f"{value-target:+.6f}" for value, target in zip(measured, paper)] or [""] * 3
                h_from_mean = f"{baseline.harmonic(*measured[:2]):.6f}" if measured else ""
                comparison.append((resolution, dataset, method, len(rows), *paper, *values, *deltas, h_from_mean))

    summary = (
        f"LOREAL Table 1 | 已完成 {completed}/{total} 组新增 CoOp+LOREAL\n"
        "CoOp 使用已完成的 224×224 训练检查点评估结果。CoOp+LOREAL 复用 96×96 批次的结果，"
        "在 144×144 和 192×192 各自训练低分辨率学生及蒸馏模型。\n"
        "h_mean 是各种子的 H 的均值，h_from_mean 是平均 Base、New 的调和平均。\n"
    )
    bundle = baseline.REPO / "results" / f"{run_dir.name}.zip"
    bundle.parent.mkdir(parents=True, exist_ok=True)
    temporary = bundle.with_suffix(".tmp")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("summary.txt", summary)
        archive.writestr("scores.csv", baseline.csv_text(("resolution", "dataset", "seed", "method", "base", "new", "h"), per_seed))
        archive.writestr("paper_comparison.csv", baseline.csv_text((
            "resolution", "dataset", "method", "seeds_completed", "paper_base", "paper_new", "paper_h",
            "base_mean", "new_mean", "h_mean", "base_delta_pp", "new_delta_pp", "h_delta_pp", "h_from_mean",
        ), comparison))
        archive.write(run_dir / "recipe.json", "recipe.json")
        for name, path in sorted(logs.items()):
            if path.is_file():
                archive.write(path, name)
    temporary.replace(bundle)
    print(f"已完成 {completed}/{total} 组新增 CoOp+LOREAL。结果包 {bundle}")


def run_training(plan, scores, logs, worker, env, source_dir, run_dir):
    saved = {}
    for (resolution, dataset, seed), phases in plan.items():
        key = f"{resolution}/{dataset}/seed{seed}"
        completed = saved[key] = {}
        for phase, options in phases.items():
            name = f"logs/{key}/{phase}.log"
            logs[name] = run_dir / name
            destination = baseline.phase_output(options)
            if destination.exists():
                value = baseline.phase_score(destination, phase)
                if value is None or len(completed) != PHASES.index(phase):
                    raise ValueError(f"已保存的阶段缺少结果或上游检查点 {destination}")
                completed[phase] = value
        if len(completed) == len(PHASES):
            scores[resolution, dataset, seed, "CoOp+LOREAL"] = completed["stage3"], completed["stage4"]

    try:
        for index, ((resolution, dataset, seed), phases) in enumerate(plan.items(), 1):
            key = f"{resolution}/{dataset}/seed{seed}"
            completed = saved[key]
            if len(completed) == len(PHASES):
                continue
            for phase, options in phases.items():
                if phase in completed:
                    continue
                print(f"[{index}/{len(plan)}] {resolution}×{resolution} {dataset} seed {seed} {phase}")
                log = logs[f"logs/{key}/{phase}.log"]
                value = baseline.run_phase(worker, options, source_dir, log, env, phase)
                if value is None:
                    print(f"待补跑 {key}/{phase}。详见 {log}", file=sys.stderr)
                    break
                completed[phase] = value
            if len(completed) == len(PHASES):
                scores[resolution, dataset, seed, "CoOp+LOREAL"] = completed["stage3"], completed["stage4"]
    finally:
        count = sum(len(phases) == len(PHASES) for phases in saved.values())
        save_results(run_dir, scores, logs, count, len(plan))
    return 0 if count == len(plan) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=baseline.REPO / "runs" / baseline.RUN_NAME)
    parser.add_argument("--coop-results", type=Path, default=baseline.REPO / "results" / f"{hr.NAME}.zip")
    parser.add_argument("--source-zip", type=Path, default=baseline.REPO / f"{baseline.SOURCE_NAME}.zip")
    parser.add_argument("--run-dir", type=Path, default=baseline.REPO / "runs" / NAME)
    args = parser.parse_args()
    reference = args.reference.expanduser().resolve()
    coop_bundle = args.coop_results.expanduser().resolve()
    run_dir = args.run_dir.expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    with (run_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        weights, data_dir, reference_hash = hr.reference_inputs(reference, run_dir)
        with tempfile.TemporaryDirectory(prefix=".author-", dir=run_dir) as temporary:
            source_dir = Path(temporary) / baseline.SOURCE_NAME
            baseline.prepare_source(args.source_zip.expanduser(), source_dir)
            teachers, teacher_hashes, scores, logs = existing_scores(
                source_dir, data_dir, reference, reference_hash, coop_bundle,
            )
            plan = training_plan(source_dir, data_dir, run_dir, teachers)
            recipe = {
                "source_commit": baseline.REVISION, "reference_dir": str(reference),
                "reference_recipe_sha256": reference_hash, "coop_results_sha256": baseline.sha256(coop_bundle),
                "teacher_sha256": teacher_hashes, "launcher_sha256": baseline.sha256(Path(__file__)),
                "baseline_launcher_sha256": baseline.sha256(Path(baseline.__file__)),
                "resolutions": list(hr.RESOLUTIONS), "seeds": list(baseline.SEEDS),
                "shots": baseline.SHOTS, "train_epochs": baseline.EPOCHS, "temperature": 1.0,
            }
            recipe_path = run_dir / "recipe.json"
            if recipe_path.exists() and json.loads(recipe_path.read_text(encoding="utf-8")) != recipe:
                raise ValueError(f"批次的脚本或输入已改变。可用 --run-dir 指定新目录 {run_dir}")
            if not recipe_path.exists():
                baseline.write_json(recipe_path, recipe)
            worker = [sys.executable, str(Path(baseline.__file__).resolve()), "_offline_train", str(weights)]
            subprocess.run(worker, cwd=source_dir, env=env, check=True)
            return run_training(plan, scores, logs, worker, env, source_dir, run_dir)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyError, OSError, ValueError, BadZipFile, subprocess.CalledProcessError) as error:
        sys.exit(f"批跑未完成。{error}")
