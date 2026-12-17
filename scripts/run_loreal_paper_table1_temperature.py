#!/usr/bin/env python3
"""Compare published CoOp+LOREAL at tau=1 and tau=4 on 144x144 inputs."""

import argparse
import fcntl
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import tempfile
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

import run_loreal_paper_table1 as baseline
import run_loreal_paper_table1_bridge as bridge


NAME = "loreal-paper-table1-144-temperature"
TEMPERATURE = 4.0
METRICS = ("base", "new", "h")
PAIRED_COLUMNS = tuple(f"{prefix}_{metric}" for prefix in ("tau1", "tau4", "tau4_minus_tau1_pp")
                       for metric in METRICS)


def temperature_plan(source_dir, data_dir, reference, previous, run_dir, recipe):
    plan, original, source_logs, inputs = bridge.make_plan(
        source_dir, data_dir, reference, previous, run_dir, recipe,
    )
    logs = {name.replace("logs/published/", "logs/tau1/", 1): log
            for name, log in source_logs.items() if name.startswith("logs/published/")}
    for key, phases in plan.items():
        for phase, command in phases.items():
            # The bridge plan adds an override for its historical training step.
            # Drop that override to use the pinned author's default auxiliary loss.
            index = command.index("LOREAL.COEF_BPD")
            del command[index:index + 2]
            command[command.index("LOREAL.TEMP") + 1] = str(TEMPERATURE)
            name = f"logs/tau4/{key}/{phase}.log"
            logs[name] = run_dir / name
    return plan, original, logs, inputs


def save_results(run_dir, original, updated, logs):
    paired, comparison = [], []
    for dataset in baseline.DATASETS:
        rows = []
        paper = bridge.table1.PAPER_LOREAL[bridge.RESOLUTION][dataset]
        for seed in baseline.SEEDS:
            key = f"{dataset}/seed{seed}"
            if key in updated:
                control = bridge.metrics(*original[key])
                trial = bridge.metrics(*updated[key])
                values = (*control, *trial, *(new - old for new, old in zip(trial, control)))
                rows.append(values)
                paired.append((dataset, seed, *(f"{value:.6f}" for value in values)))
        means = tuple(map(mean, zip(*rows))) if len(rows) == len(baseline.SEEDS) else ()
        paper_deltas = tuple(new - old for new, old in zip(means[3:6], paper))
        summary = [f"{value:.6f}" for value in (*means, *paper_deltas)] if means else [""] * 12
        comparison.append((dataset, len(rows), *paper, *summary))

    description = (
        f"LOREAL {bridge.RESOLUTION}×{bridge.RESOLUTION} | 已完成 {len(updated)}/{len(original)} 组温度对照\n"
        "训练和评估复用前一批同种子的教师、低分辨率学生与 few-shot 样本。\n"
        "tau1 来自公开主版本已完成的评估。tau4 使用同一版本和参数，温度设为 4.0。\n"
        "H 按种子计算后取均值。paper_comparison.csv 的原文数值来自表 1 对应数据集。\n"
    )
    bundle = baseline.REPO / "results" / f"{run_dir.name}.zip"
    bundle.parent.mkdir(parents=True, exist_ok=True)
    temporary = bundle.with_suffix(".tmp")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("summary.txt", description)
        archive.writestr("scores.csv", baseline.csv_text(("dataset", "seed", *PAIRED_COLUMNS), paired))
        archive.writestr("paper_comparison.csv", baseline.csv_text((
            "dataset", "seeds_completed", "paper_base", "paper_new", "paper_h", *PAIRED_COLUMNS,
            *(f"tau4_vs_paper_{metric}_pp" for metric in METRICS),
        ), comparison))
        archive.write(run_dir / "recipe.json", "recipe.json")
        for name, path in sorted(logs.items()):
            if path.is_file():
                archive.write(path, name)
    temporary.replace(bundle)
    print(f"已完成 {len(updated)}/{len(original)} 组温度对照。结果包 {bundle}")


def run_batch(plan, original, logs, worker, env, source_dir, run_dir):
    saved, updated = {}, {}
    for key, phases in plan.items():
        measured = saved[key] = {}
        for phase, command in phases.items():
            path = baseline.phase_output(command)
            if path.exists():
                value = baseline.phase_score(path, phase)
                if value is None or len(measured) != bridge.PHASES.index(phase):
                    raise ValueError(f"已保存阶段缺少结果或上游检查点 {path}")
                measured[phase] = value
        if len(measured) == len(bridge.PHASES):
            updated[key] = tuple(measured[phase] for phase in bridge.PHASES)

    try:
        for index, (key, phases) in enumerate(plan.items(), 1):
            measured = saved[key]
            for phase, command in phases.items():
                if phase in measured:
                    continue
                print(f"[{index}/{len(plan)}] τ={TEMPERATURE:g} {key} {phase}")
                log = logs[f"logs/tau4/{key}/{phase}.log"]
                value = baseline.run_phase(worker, command, source_dir, log, env, phase)
                if value is None:
                    print(f"待补跑 {key}/{phase}。详见 {log}", file=sys.stderr)
                    break
                measured[phase] = value
            if len(measured) == len(bridge.PHASES):
                updated[key] = tuple(measured[phase] for phase in bridge.PHASES)
    finally:
        save_results(run_dir, original, updated, logs)
    return 0 if len(updated) == len(plan) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=baseline.REPO / "runs" / baseline.RUN_NAME)
    parser.add_argument("--previous", type=Path, default=baseline.REPO / "runs" / bridge.table1.NAME)
    parser.add_argument("--source-zip", type=Path, default=baseline.REPO / f"{baseline.SOURCE_NAME}.zip")
    parser.add_argument("--run-dir", type=Path, default=baseline.REPO / "runs" / NAME)
    args = parser.parse_args()
    reference = args.reference.expanduser().resolve()
    previous = args.previous.expanduser().resolve()
    run_dir = args.run_dir.expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    with (run_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        weights, data_dir, published, previous_hash = bridge.source_inputs(reference, previous)
        with tempfile.TemporaryDirectory(prefix=".author-", dir=run_dir) as temporary:
            source_dir = Path(temporary) / baseline.SOURCE_NAME
            baseline.prepare_source(args.source_zip.expanduser(), source_dir)
            plan, original, logs, inputs = temperature_plan(
                source_dir, data_dir, reference, previous, run_dir, published,
            )
            recipe = {
                "source_commit": baseline.REVISION, "launcher_sha256": baseline.sha256(Path(__file__)),
                "trainer_sha256": baseline.sha256(source_dir / "trainers/coop_loreal.py"),
                "comparison_recipe_sha256": previous_hash, "teacher_student_and_fewshot": inputs,
                "resolution": bridge.RESOLUTION, "seeds": list(baseline.SEEDS), "train_epochs": baseline.EPOCHS,
                "shots": baseline.SHOTS, "control_temperature": 1.0, "trial_temperature": TEMPERATURE,
                "auxiliary_bridge_weight": 0.1,
            }
            recipe_path = run_dir / "recipe.json"
            if recipe_path.exists() and json.loads(recipe_path.read_text(encoding="utf-8")) != recipe:
                raise ValueError(f"批次的脚本或输入已改变。可用 --run-dir 指定新目录 {run_dir}")
            if not recipe_path.exists():
                baseline.write_json(recipe_path, recipe)
            worker = [sys.executable, str(Path(baseline.__file__).resolve()), "_offline_train", str(weights)]
            subprocess.run(worker, cwd=source_dir, env=env, check=True)
            return run_batch(plan, original, logs, worker, env, source_dir, run_dir)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyError, OSError, ValueError, BadZipFile, subprocess.CalledProcessError) as error:
        sys.exit(f"温度对照未完成。{error}")
