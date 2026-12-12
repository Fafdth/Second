"""复用 OxfordPets 批跑检查点，离线比较等权和置信度融合。"""

import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
import re
import sys
import traceback
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

import torch

from compare_oxfordpets_predictions import (
    LOG_FILES, REPO_DIR, check_alignment, log_directory, replay_eval, train,
)
from datasets.oxford_pets import OxfordPets
from run_oxfordpets_batch import RECIPE, RESOLUTIONS, SEEDS, rates


COOP = "CoOp LR->LR"
LOREAL = "LOREAL"
EQUAL = "Equal fusion"
CALIBRATED = "Calibrated equal fusion"
CONFIDENCE = "Confidence fusion"
BASELINES = (COOP, LOREAL, EQUAL)
METHODS = (*BASELINES, CALIBRATED, CONFIDENCE)
PROTOCOL = "oxfordpets-heldout-base-confidence-v1"


@dataclass
class SourceRun:
    name: str
    counts: dict


def read_sources(bundle):
    with ZipFile(bundle) as archive:
        raw = archive.read("scores.csv")
    sources = {}
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        method = row["method"]
        if method not in BASELINES:
            continue
        key = (int(row["resolution"]), int(row["seed"]))
        name = row["run"]
        if not re.fullmatch(r"loreal-offline-[A-Za-z0-9]+", name):
            raise ValueError(f"无效的原始运行名 {name}")
        source = sources.setdefault(key, SourceRun(name, {}))
        if name != source.name or method in source.counts:
            raise ValueError(f"原始批跑中 {key} 的 {method} 重复或来自不同运行")
        source.counts[method] = tuple(
            (int(row[f"{split}_correct"]), int(row[f"{split}_total"]))
            for split in ("base", "new")
        )
    missing = [
        key for key in product(RESOLUTIONS, SEEDS)
        if key not in sources or set(sources[key].counts) != set(BASELINES)
    ]
    if missing:
        raise ValueError(f"原始批跑结果缺少这些（分辨率、种子）组合 {missing}")
    return sources, hashlib.sha256(raw).hexdigest()


def read_calibration_items(split):
    train_items, validation_items, test_items = OxfordPets.read_split(
        str(split), str(split.parent / "images"),
    )
    _, items = OxfordPets.subsample_classes(train_items, validation_items, subsample="base")
    paths = {Path(item.impath).resolve() for item in items}
    if not paths or len(paths) != len(items):
        raise ValueError("基类验证集为空或有重复图片")
    if any(Path(item.impath).resolve() in paths for item in (*train_items, *test_items)):
        raise ValueError("基类验证集包含训练或测试图片")
    return items


def paired_scores(coop, loreal):
    paths = tuple(coop.labels)
    labels = torch.tensor([coop.labels[path] for path in paths], dtype=torch.long)
    scores = tuple(torch.stack([model.scores[path] for path in paths]) for model in (coop, loreal))
    if not all(torch.isfinite(logits).all().item() for logits in scores):
        raise ValueError("模型输出包含非有限值")
    return labels, scores


def fit_temperature(logits, labels):
    # A fixed grid includes T=1. All candidates use the same held-out samples.
    grid = torch.logspace(-1.0, 1.0, 81, dtype=torch.float64)
    log_probs = (logits.double().unsqueeze(0) / grid[:, None, None]).log_softmax(dim=-1)
    targets = labels[None, :, None].expand(len(grid), -1, -1)
    losses = (-log_probs.gather(2, targets).mean(dim=(1, 2))).tolist()
    center = len(grid) // 2
    best = min(range(len(grid)), key=lambda i: (losses[i], abs(i - center)))
    return {
        "temperature": grid[best].item(), "nll_before": losses[center], "nll_after": losses[best],
    }


def evaluate_fusion(coop, loreal, temperatures):
    labels, (coop_logits, loreal_logits) = paired_scores(coop, loreal)
    coop_cal = coop_logits / temperatures[COOP]["temperature"]
    loreal_cal = loreal_logits / temperatures[LOREAL]["temperature"]
    coop_conf = coop_cal.softmax(dim=1).amax(dim=1, keepdim=True)
    loreal_conf = loreal_cal.softmax(dim=1).amax(dim=1, keepdim=True)
    coop_weight = coop_conf / (coop_conf + loreal_conf)
    predictions = {
        COOP: coop_logits.argmax(dim=1),
        LOREAL: loreal_logits.argmax(dim=1),
        EQUAL: (0.5 * (coop_logits + loreal_logits)).argmax(dim=1),
        CALIBRATED: (0.5 * (coop_cal + loreal_cal)).argmax(dim=1),
        CONFIDENCE: (coop_weight * coop_cal + (1 - coop_weight) * loreal_cal).argmax(dim=1),
    }
    correct = {method: result == labels for method, result in predictions.items()}
    disagree = predictions[COOP] != predictions[LOREAL]
    adaptive = correct[CONFIDENCE]
    details = {
        "disagreements": int(disagree.sum()),
        "avg_coop_weight_when_disagree": coop_weight[disagree].mean().item() if disagree.any() else None,
        "confidence_vs": {
            method: {
                "wrong_to_right": int((adaptive & ~correct[method]).sum()),
                "right_to_wrong": int((~adaptive & correct[method]).sum()),
            }
            for method in (LOREAL, EQUAL, CALIBRATED)
        },
    }
    counts = {method: (int(values.sum()), len(labels)) for method, values in correct.items()}
    return counts, details


def evaluate_run(resolution, seed, source, data_root, items):
    run_dirs = (REPO_DIR / "runs/history" / source.name, REPO_DIR / "runs" / source.name)
    run_dir = next((p for p in run_dirs if (p / "output").is_dir()), None)
    if run_dir is None:
        raise FileNotFoundError(f"找不到原始检查点目录 {source.name}/output")
    logs = log_directory(run_dir)
    temperatures = {}
    counts = {method: [] for method in METHODS}
    details = {}
    with TemporaryDirectory(prefix="oxfordpets-confidence-") as scratch:
        for index, (split, log_names) in enumerate(LOG_FILES.items()):
            print(f"  评估 {split}", flush=True)
            coop, loreal = (
                replay_eval(
                    run_dir, logs / name, data_root, Path(scratch), keep_scores=True,
                    calibration_items=items if split == "Base" else None,
                ) for name in log_names
            )
            check_alignment(split, coop, loreal)
            expected = (seed, resolution, int(RECIPE["SHOTS"]), split.lower())
            if coop.key[:4] != expected:
                raise ValueError(f"检查点设置 {coop.key[:4]} 与本组 {expected} 不一致")
            if split == "Base":
                check_alignment("Base validation", coop.calibration, loreal.calibration)
                calibration_labels, calibration_scores = paired_scores(coop.calibration, loreal.calibration)
                temperatures = {
                    method: fit_temperature(logits, calibration_labels)
                    for method, logits in zip((COOP, LOREAL), calibration_scores)
                }
            split_counts, details[split] = evaluate_fusion(coop, loreal, temperatures)
            for method in BASELINES:
                if split_counts[method] != source.counts[method][index]:
                    raise ValueError(
                        f"{split} {method} 回放正确数/总数 {split_counts[method]} "
                        f"与原批跑 {source.counts[method][index]} 不一致"
                    )
            for method, value in split_counts.items():
                counts[method].append(value)
    return {
        "resolution": resolution, "seed": seed, "run": source.name,
        "validation_samples": len(items), "calibration": temperatures,
        "counts": counts, "test_diagnostics": details,
    }


def cached_results(destination, signature):
    if not destination.is_file():
        return {}
    try:
        with ZipFile(destination) as archive:
            payload = json.loads(archive.read("details.json"))
        if payload["source"] == signature:
            return {(record["resolution"], record["seed"]): record for record in payload["completed"]}
    except (OSError, BadZipFile, KeyError, ValueError) as error:
        print(f"读取上一次结果包失败 {error}", file=sys.stderr)
    return {}


def write_bundle(destination, signature, jobs, results, failures):
    summary = [
        "OxfordPets 置信度融合离线批跑", f"已完成 {len(results)}/{len(jobs)} 组",
        "每组只用原始 OxfordPets val 划分中的基类图片，分别以负对数似然校准两个模型的温度。",
        "Calibrated equal fusion 使用校准后 logits 的平均。Confidence fusion 按两个最大类别概率的比例加权。",
        "Base、New、H 为百分数，汇总采用种子均值 ± 样本标准差。",
    ]
    table = io.StringIO(newline="")
    writer = csv.writer(table)
    writer.writerow((
        "resolution", "seed", "method", "base_correct", "base_total", "new_correct", "new_total",
        "base_pct", "new_pct", "h_pct", "run",
    ))
    for (res, seed), record in sorted(results.items()):
        for method in METHODS:
            pair = record["counts"][method]
            writer.writerow((
                res, seed, method, *pair[0], *pair[1],
                *(f"{value:.6f}" for value in rates(pair)), record["run"],
            ))
    for resolution in RESOLUTIONS:
        group = [record["counts"] for key, record in results.items() if key[0] == resolution]
        if not group:
            continue
        summary.extend(("", f"{resolution}×{resolution}  n={len(group)}"))
        for method in METHODS:
            columns = zip(*(rates(counts[method]) for counts in group))
            base, new, h = (
                f"{mean(column):.2f} ± {stdev(column):.2f}" if len(column) > 1 else f"{column[0]:.2f}"
                for column in columns
            )
            summary.append(f"  {method:<25} Base={base}  New={new}  H={h}")
        for control in (LOREAL, EQUAL, CALIBRATED):
            pairs = ((rates(counts[CONFIDENCE]), rates(counts[control])) for counts in group)
            deltas = [tuple(a - b for a, b in zip(adaptive, fixed)) for adaptive, fixed in pairs]
            base, new, h = (mean(column) for column in zip(*deltas))
            wins = sum(row[2] > 0 for row in deltas)
            summary.append(
                f"  置信度融合相对 {control} 的配对差值（百分点）"
                f" Base={base:+.2f}  New={new:+.2f}  H={h:+.2f}  H 提升 {wins}/{len(group)} 个种子"
            )
    for res, seed in jobs:
        if (res, seed) not in results:
            summary.extend(("", f"待完成 {res}×{res} seed {seed}", failures.get((res, seed), "尚未评估")))
    payload = {"source": signature, "completed": list(results.values())}
    with TemporaryDirectory(dir=destination.parent, prefix=".oxfordpets-confidence-") as directory:
        temporary = Path(directory) / destination.name
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("confidence_summary.txt", "\n".join(summary) + "\n")
            archive.writestr("scores.csv", table.getvalue().encode("utf-8-sig"))
            archive.writestr("details.json", json.dumps(payload, ensure_ascii=False, indent=2))
        temporary.replace(destination)


def run_batch(data_root, sources, signature, items, destination):
    jobs = list(product(RESOLUTIONS, SEEDS))
    results = cached_results(destination, signature)
    failures = {}
    train.register_custom_modules()
    for number, (res, seed) in enumerate(jobs, start=1):
        key = (res, seed)
        print(f"[{number}/{len(jobs)}] {res}×{res} seed {seed}  {sources[key].name}", flush=True)
        if key in results:
            print("复用已完成的融合评估", flush=True)
            continue
        try:
            results[key] = evaluate_run(res, seed, sources[key], data_root, items)
        except KeyboardInterrupt:
            failures[key] = "批跑已中断。"
            break
        except (OSError, RuntimeError, ValueError, KeyError, AssertionError):
            failures[key] = traceback.format_exc(limit=7)
            print(f"该组待完成，详情会写入结果包。{failures[key].splitlines()[-1]}", file=sys.stderr)
        write_bundle(destination, signature, jobs, results, failures)
    write_bundle(destination, signature, jobs, results, failures)
    print(f"结果包 {destination}\n已完成 {len(results)}/{len(jobs)} 组", flush=True)
    return int(len(results) != len(jobs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    results = REPO_DIR / "results"
    parser.add_argument("--baseline-bundle", type=Path, default=results / "oxfordpets-batch.zip")
    parser.add_argument("--data-root", type=Path, default=REPO_DIR.parent / "fgvc-data")
    args = parser.parse_args()
    data_root = args.data_root.expanduser().resolve()
    split = data_root / "oxford_pets/split_zhou_OxfordPets.json"
    weights_dir = data_root / "weights"
    os.environ["CLIP_MODEL_DIR"] = str(weights_dir)
    try:
        sources, digest = read_sources(args.baseline_bundle.expanduser())
        split_digest = hashlib.sha256(split.read_bytes()).hexdigest()
        if not (weights_dir / "ViT-B-16.pt").is_file():
            raise FileNotFoundError(weights_dir / "ViT-B-16.pt")
        items = read_calibration_items(split)
    except (OSError, BadZipFile, ValueError, KeyError, AssertionError) as error:
        parser.exit(2, f"本地数据检查失败 {error}\n")
    print(f"基类校准图片 {len(items)} 张，原始结果包 {args.baseline_bundle}", flush=True)
    signature = {"protocol": PROTOCOL, "scores_sha256": digest, "split_sha256": split_digest}
    results.mkdir(exist_ok=True)
    with (results / ".oxfordpets-confidence.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, "置信度融合批跑正在执行。\n")
        return run_batch(data_root, sources, signature, items, results / "oxfordpets-confidence.zip")


if __name__ == "__main__":
    sys.exit(main())
