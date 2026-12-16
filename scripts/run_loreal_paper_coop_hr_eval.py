#!/usr/bin/env python3
"""Evaluate the same 224x224-trained CoOp prompts at 144x144 and 192x192 offline."""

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


NAME = "loreal-paper-coop-hr-eval"
RESOLUTIONS = (144, 192)
SPLITS = ("base", "new")
PAPER = {
    96: {dataset: settings[0] for dataset, settings in baseline.PAPER.items()},
    144: {"fgvc_aircraft": (26.17, 22.02, 23.92), "oxford_pets": (91.44, 93.06, 92.24),
          "oxford_flowers": (89.36, 56.74, 69.41)},
    192: {"fgvc_aircraft": (34.99, 24.30, 28.68), "oxford_pets": (94.42, 96.14, 95.27),
          "oxford_flowers": (97.72, 64.54, 77.74)},
}


def reference_inputs(reference, run_dir):
    recipe_file = reference / "recipe.json"
    recipe = json.loads(recipe_file.read_text(encoding="utf-8"))
    expected = {
        "source_commit": baseline.REVISION, "source_content_sha256": baseline.SOURCE_DIGEST,
        "teacher_resolution": 224, "resolution": 96, "shots": baseline.SHOTS,
        "train_epochs": baseline.EPOCHS, "seeds": list(baseline.SEEDS),
        "weights_sha256": baseline.WEIGHT_DIGEST,
    }
    if any(recipe.get(key) != value for key, value in expected.items()):
        raise ValueError(f"源批次配置与 96×96 基线不符 {recipe_file}")

    weights = Path(recipe["data_root"]) / "weights" / "ViT-B-16.pt"
    if not weights.is_file() or baseline.sha256(weights) != baseline.WEIGHT_DIGEST:
        raise ValueError(f"本地 ViT-B/16 权重缺失或校验失败 {weights}")

    # Use the same splits and images with a separate few-shot cache for evaluation.
    data_dir = run_dir / "data"
    for dataset, (images, *metadata) in baseline.DATASETS.items():
        original = reference / "data" / dataset
        destination = data_dir / dataset
        destination.mkdir(parents=True, exist_ok=True)
        image_dir = original / images
        link = destination / images
        if not image_dir.is_dir():
            raise FileNotFoundError(f"源批次图片目录缺失 {image_dir}")
        if not link.is_symlink():
            link.symlink_to(image_dir, target_is_directory=True)
        if link.resolve() != image_dir.resolve():
            raise ValueError(f"评估图片路径与源批次不符 {link}")
        for name in metadata:
            target = destination / name
            source = original / name
            digest = recipe["split_sha256"][f"{dataset}/{name}"]
            if baseline.sha256(source) != digest:
                raise ValueError(f"源批次划分文件校验失败 {source}")
            if not target.exists():
                temporary = target.with_suffix(".tmp")
                temporary.write_bytes(source.read_bytes())
                temporary.replace(target)
            if baseline.sha256(target) != digest:
                raise ValueError(f"评估批次划分文件校验失败 {target}")
    return weights, data_dir, baseline.sha256(recipe_file)


def evaluation_plan(source_dir, data_dir, reference, run_dir):
    commands = baseline.author_commands(source_dir, data_dir, reference)
    plan, earlier_scores, earlier_logs, checkpoints = {}, {}, {}, {}
    for (dataset, seed), group in commands.items():
        key = f"{dataset}/seed{seed}"
        checkpoint_dir = baseline.phase_output(group[0])
        checkpoint = checkpoint_dir / "prompt_learner" / f"model.pth.tar-{baseline.EPOCHS}"
        checkpoints[key] = baseline.sha256(checkpoint)
        for split, phase in zip(SPLITS, ("stage1", "stage1_eval")):
            log = reference / "logs" / key / f"{phase}.log"
            value = baseline.score(log)
            if value is None:
                raise ValueError(f"源批次缺少 96×96 评估结果 {log}")
            earlier_scores[96, dataset, seed, split] = value
            earlier_logs[f"logs/96/{key}/{split}.log"] = log

        for resolution in RESOLUTIONS:
            for split in SPLITS:
                options = group[1].copy()
                replacements = {
                    "--output-dir": str(run_dir / "output" / str(resolution) / key / split),
                    "INPUT.SIZE": str(resolution), "LOREAL.TOSIZE": str(resolution),
                    "DATASET.SUBSAMPLE_CLASSES": split,
                }
                for flag, value in replacements.items():
                    options[options.index(flag) + 1] = value
                plan[resolution, dataset, seed, split] = options
    return plan, earlier_scores, earlier_logs, checkpoints


def save_results(run_dir, scores, logs, completed, total):
    per_seed, comparison = [], []
    for resolution, targets in PAPER.items():
        for dataset, paper in targets.items():
            rows = []
            for seed in baseline.SEEDS:
                base = scores.get((resolution, dataset, seed, "base"))
                new = scores.get((resolution, dataset, seed, "new"))
                if base is not None and new is not None:
                    metrics = base, new, baseline.harmonic(base, new)
                    rows.append(metrics)
                    per_seed.append((resolution, dataset, seed, *(f"{value:.6f}" for value in metrics)))
            measured = tuple(map(mean, zip(*rows))) if len(rows) == len(baseline.SEEDS) else ()
            values = [f"{value:.6f}" for value in measured] or [""] * 3
            deltas = [f"{value - target:+.6f}" for value, target in zip(measured, paper)] or [""] * 3
            from_mean = f"{baseline.harmonic(*measured[:2]):.6f}" if measured else ""
            comparison.append((resolution, dataset, len(rows), *paper, *values, *deltas, from_mean))

    summary = (
        f"224×224 训练的 CoOp | Table 1 评估口径核查\n已完成 {completed}/{total} 项新增评估\n"
        "96×96 分数读自已完成的基线日志。144×144、192×192 复用同一批 224×224 训练的检查点。\n"
        "h_mean 是各种子的 H 的均值，h_from_mean 是平均 Base、New 的调和平均。\n"
    )
    bundle = baseline.REPO / "results" / f"{run_dir.name}.zip"
    bundle.parent.mkdir(parents=True, exist_ok=True)
    temporary = bundle.with_suffix(".tmp")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("summary.txt", summary)
        archive.writestr("scores.csv", baseline.csv_text(("resolution", "dataset", "seed", "base", "new", "h"), per_seed))
        archive.writestr("paper_comparison.csv", baseline.csv_text((
            "resolution", "dataset", "seeds_completed", "paper_base", "paper_new", "paper_h",
            "base_mean", "new_mean", "h_mean", "base_delta_pp", "new_delta_pp", "h_delta_pp", "h_from_mean",
        ), comparison))
        archive.write(run_dir / "recipe.json", "recipe.json")
        for name, path in sorted(logs.items()):
            if path.is_file():
                archive.write(path, name)
    temporary.replace(bundle)
    print(f"已完成 {completed}/{total} 项新增评估。结果包 {bundle}")


def run_evaluations(plan, scores, logs, worker, env, source_dir, run_dir):
    completed = 0
    try:
        for index, (key, options) in enumerate(plan.items(), 1):
            resolution, dataset, seed, split = key
            path = f"logs/{resolution}/{dataset}/seed{seed}/{split}.log"
            log = run_dir / path
            logs[path] = log
            destination = baseline.phase_output(options)
            if destination.exists():
                measured = baseline.phase_score(destination, "stage1_eval")
                if measured is None:
                    raise ValueError(f"已保存的评估缺少结果 {destination}")
            else:
                print(f"[{index}/{len(plan)}] {resolution}×{resolution} {dataset} seed {seed} {split}")
                measured = baseline.run_phase(worker, options, source_dir, log, env, "stage1_eval")
            if measured is None:
                print(f"待补跑 {resolution}×{resolution} {dataset} seed {seed} {split}。详见 {log}", file=sys.stderr)
                continue
            scores[key] = measured
            completed += 1
    finally:
        save_results(run_dir, scores, logs, completed, len(plan))
    return 0 if completed == len(plan) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=baseline.REPO / "runs" / baseline.RUN_NAME)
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
        weights, data_dir, reference_hash = reference_inputs(reference, run_dir)
        with tempfile.TemporaryDirectory(prefix=".author-", dir=run_dir) as temporary:
            source_dir = Path(temporary) / baseline.SOURCE_NAME
            baseline.prepare_source(args.source_zip.expanduser(), source_dir)
            plan, scores, logs, checkpoints = evaluation_plan(source_dir, data_dir, reference, run_dir)
            recipe = {
                "source_commit": baseline.REVISION, "reference_dir": str(reference),
                "reference_recipe_sha256": reference_hash, "checkpoint_sha256": checkpoints,
                "launcher_sha256": baseline.sha256(Path(__file__)), "teacher_resolution": 224,
                "eval_resolutions": list(RESOLUTIONS), "seeds": list(baseline.SEEDS),
            }
            recipe_path = run_dir / "recipe.json"
            if recipe_path.exists() and json.loads(recipe_path.read_text(encoding="utf-8")) != recipe:
                raise ValueError(f"评估批次的脚本或输入已改变。可用 --run-dir 指定新目录 {run_dir}")
            if not recipe_path.exists():
                baseline.write_json(recipe_path, recipe)
            worker = [sys.executable, str(Path(baseline.__file__).resolve()), "_offline_train", str(weights)]
            subprocess.run(worker, cwd=source_dir, env=env, check=True)
            return run_evaluations(plan, scores, logs, worker, env, source_dir, run_dir)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, BadZipFile, subprocess.CalledProcessError) as error:
        sys.exit(f"评估未完成。{error}")
