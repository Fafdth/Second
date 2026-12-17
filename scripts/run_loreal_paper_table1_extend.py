#!/usr/bin/env python3
"""Extend the pinned Table 1 CoOp comparison to Caltech101, DTD and EuroSAT."""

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


NAME = "loreal-paper-table1-144-extension"
RESOLUTION = 144
DATASETS = {
    "caltech101": ("caltech-101", "101_ObjectCategories", "split_zhou_Caltech101.json"),
    "dtd": ("dtd", "images", "split_zhou_DescribableTextures.json"),
    "eurosat": ("eurosat", "2750", "split_zhou_EuroSAT.json"),
}
TARGETS = {
    "caltech101": ((94.13, 89.25, 91.63), (97.32, 91.66, 94.41)),
    "dtd": ((72.80, 46.86, 57.02), (76.39, 52.12, 61.96)),
    "eurosat": ((77.29, 60.67, 67.98), (81.24, 64.97, 72.20)),
}
METHODS = (("CoOp", "stage1", "stage1_eval"), ("CoOp+LOREAL", "stage3", "stage4"))
PHASES = ("stage1", "stage1_eval", "stage2", "stage3", "stage4")


def check_inputs(data_root):
    errors, digests = [], {}
    weights = data_root / "weights/ViT-B-16.pt"
    if not weights.is_file() or baseline.sha256(weights) != baseline.WEIGHT_DIGEST:
        errors.append(f"本地 ViT-B/16 权重缺失或校验失败 {weights}")
    for folder, images, split in DATASETS.values():
        image_dir = data_root / folder / images
        split_file = data_root / folder / split
        if not image_dir.is_dir():
            errors.append(f"缺少图片目录 {image_dir}")
        if not split_file.is_file():
            errors.append(f"缺少官方数据划分文件 {split_file}")
        if not image_dir.is_dir() or not split_file.is_file():
            continue
        try:
            content = split_file.read_bytes()
            sections = json.loads(content)
            missing = []
            for split_name in ("train", "val", "test"):
                records = sections[split_name]
                if not records:
                    raise ValueError(f"{split_name} 划分为空")
                for filename, _, _ in records:
                    relative = Path(filename)
                    if relative.is_absolute() or ".." in relative.parts:
                        raise ValueError(f"划分包含无效的相对路径 {filename}")
                    if not (image_dir / relative).is_file():
                        missing.append(relative)
            if missing:
                errors.append(f"{image_dir} 缺少 {len(missing)} 条划分引用的图片，首个为 {missing[0]}")
            else:
                digests[f"{folder}/{split}"] = baseline.sha256(split_file)
                print(f"验证通过 {folder}")
        except (OSError, KeyError, TypeError, ValueError) as error:
            errors.append(f"无法读取划分 {split_file}。{error}")
    if errors:
        raise ValueError("本地文件检查未通过。\n" + "\n".join(errors))
    return weights, digests


def isolate_data(data_root, run_dir, digests):
    data_dir = run_dir / "data"
    for folder, images, split in DATASETS.values():
        original, destination = data_root / folder, data_dir / folder
        destination.mkdir(parents=True, exist_ok=True)
        link = destination / images
        if not link.is_symlink():
            link.symlink_to(original / images, target_is_directory=True)
        if link.resolve() != (original / images).resolve():
            raise ValueError(f"批次图片目录与本地数据不一致 {link}")
        split_file = destination / split
        if not split_file.exists():
            temporary = split_file.with_suffix(".tmp")
            temporary.write_bytes((original / split).read_bytes())
            temporary.replace(split_file)
        if baseline.sha256(split_file) != digests[f"{folder}/{split}"]:
            raise ValueError(f"批次的划分文件已改变 {split_file}")
    return data_dir


def training_plan(source_dir, data_dir, run_dir):
    preview = subprocess.check_output([
        "bash", "scripts/run_coop_loreal.sh", "--dry-run", "--stage", "all",
        "--data-root", str(data_dir), "--output-root", str(run_dir),
        "--datasets", ",".join(DATASETS), "--resolutions", str(RESOLUTION),
        "--seeds", ",".join(map(str, baseline.SEEDS)), "--shots", str(baseline.SHOTS),
    ], cwd=source_dir, text=True)
    groups = {(dataset, seed): [] for seed in baseline.SEEDS for dataset in DATASETS}
    for line in preview.splitlines():
        if not line.startswith("+ python train.py "):
            continue
        command = shlex.split(line)[3:]
        dataset = Path(command[command.index("--dataset-config-file") + 1]).stem
        seed = int(command[command.index("--seed") + 1])
        groups[dataset, seed].append(command)
    for key, commands in groups.items():
        if len(commands) != len(baseline.PHASES):
            raise ValueError(f"作者脚本生成的阶段数与计划不符 {key}")
    return {key: {phase: command for phase, command in zip(baseline.PHASES, commands) if phase in PHASES}
            for key, commands in groups.items()}


def save_results(run_dir, saved):
    scores, comparison = [], []
    for dataset in DATASETS:
        for (method, base_phase, new_phase), paper in zip(METHODS, TARGETS[dataset]):
            runs = []
            for seed in baseline.SEEDS:
                phases = saved[dataset, seed]
                if base_phase in phases and new_phase in phases:
                    base, new = phases[base_phase], phases[new_phase]
                    rates = (base, new, baseline.harmonic(base, new))
                    runs.append(rates)
                    scores.append((dataset, seed, method, *(f"{value:.6f}" for value in rates)))
            average = tuple(map(mean, zip(*runs))) if len(runs) == len(baseline.SEEDS) else ()
            deltas = tuple(value - target for value, target in zip(average, paper))
            values = [f"{value:.6f}" for value in (*average, *deltas)] if average else [""] * 6
            comparison.append((dataset, method, len(runs), *paper, *values))

    count = sum(len(phases) == len(PHASES) for phases in saved.values())
    bundle = baseline.REPO / "results" / f"{run_dir.name}.zip"
    bundle.parent.mkdir(parents=True, exist_ok=True)
    temporary = bundle.with_suffix(".tmp")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("summary.txt", (
            f"LOREAL Table 1 | {RESOLUTION}×{RESOLUTION} | 已完成 {count}/{len(saved)} 组新增配对\n"
            "CoOp 在 224×224 训练。CoOp+LOREAL 在目标分辨率训练学生并蒸馏。\n"
            "两种方法均按目标尺寸评估 Base 和 New。H 按种子计算后取均值。\n"
        ))
        archive.writestr("scores.csv", baseline.csv_text(("dataset", "seed", "method", "base", "new", "h"), scores))
        archive.writestr("paper_comparison.csv", baseline.csv_text((
            "dataset", "method", "seeds_completed", "paper_base", "paper_new", "paper_h",
            "base_mean", "new_mean", "h_mean", "base_delta_pp", "new_delta_pp", "h_delta_pp",
        ), comparison))
        archive.write(run_dir / "recipe.json", "recipe.json")
        for log in sorted((run_dir / "logs").rglob("*.log")):
            archive.write(log, log.relative_to(run_dir))
    temporary.replace(bundle)
    print(f"已完成 {count}/{len(saved)} 组新增配对。结果包 {bundle}")
    return count == len(saved)


def run_batch(plan, worker, env, source_dir, run_dir):
    saved = {key: {} for key in plan}
    for key, phases in plan.items():
        measured = saved[key]
        for phase, command in phases.items():
            destination = baseline.phase_output(command)
            if destination.exists():
                score = baseline.phase_score(destination, phase)
                if score is None or len(measured) != PHASES.index(phase):
                    raise ValueError(f"已保存阶段缺少结果或上游检查点 {destination}")
                measured[phase] = score
    try:
        for index, ((dataset, seed), phases) in enumerate(plan.items(), 1):
            measured = saved[dataset, seed]
            for phase, command in phases.items():
                if phase in measured:
                    continue
                print(f"[{index}/{len(plan)}] {dataset} seed {seed} {phase}")
                log = run_dir / "logs" / dataset / f"seed{seed}" / f"{phase}.log"
                score = baseline.run_phase(worker, command, source_dir, log, env, phase)
                if score is None:
                    print(f"待补跑 {dataset}/seed{seed}/{phase}。详见 {log}", file=sys.stderr)
                    break
                measured[phase] = score
    finally:
        complete = save_results(run_dir, saved)
    return 0 if complete else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=baseline.REPO.parent / "fgvc-data")
    parser.add_argument("--source-zip", type=Path, default=baseline.REPO / f"{baseline.SOURCE_NAME}.zip")
    parser.add_argument("--run-dir", type=Path, default=baseline.REPO / "runs" / NAME)
    parser.add_argument("--check", action="store_true", help="Check the local datasets, splits and CLIP weights")
    args = parser.parse_args()
    data_root = args.data_root.expanduser().resolve()
    weights, digests = check_inputs(data_root)
    if args.check:
        print("预检通过。三个新增数据集和本地权重均可用。")
        return 0

    run_dir = args.run_dir.expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    with (run_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        recipe = {
            "source_commit": baseline.REVISION, "data_root": str(data_root), "split_sha256": digests,
            "weights_sha256": baseline.WEIGHT_DIGEST, "launcher_sha256": baseline.sha256(Path(__file__)),
            "source_preparation_sha256": baseline.sha256(Path(baseline.__file__)),
            "resolution": RESOLUTION, "teacher_resolution": 224, "seeds": list(baseline.SEEDS),
            "shots": baseline.SHOTS, "train_epochs": baseline.EPOCHS, "temperature": 1.0,
        }
        recipe_path = run_dir / "recipe.json"
        if recipe_path.exists() and json.loads(recipe_path.read_text(encoding="utf-8")) != recipe:
            raise ValueError(f"批次的脚本或输入已改变。可用 --run-dir 指定新目录 {run_dir}")
        if not recipe_path.exists():
            baseline.write_json(recipe_path, recipe)
        data_dir = isolate_data(data_root, run_dir, digests)
        with tempfile.TemporaryDirectory(prefix=".author-", dir=run_dir) as temporary:
            source_dir = Path(temporary) / baseline.SOURCE_NAME
            baseline.prepare_source(args.source_zip.expanduser(), source_dir)
            plan = training_plan(source_dir, data_dir, run_dir)
            worker = [sys.executable, str(Path(baseline.__file__).resolve()), "_offline_train", str(weights)]
            subprocess.run(worker, cwd=source_dir, env=env, check=True)
            return run_batch(plan, worker, env, source_dir, run_dir)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, BadZipFile, subprocess.CalledProcessError) as error:
        sys.exit(f"配对实验未完成。{error}")
