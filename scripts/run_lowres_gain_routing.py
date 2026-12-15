"""用 Base 验证集学习 LOREAL 调用收益，批量评估匹配预算与固定阈值。"""

import argparse
import csv
import fcntl
import hashlib
import io
import json
import math
import os
import sys
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import torch
from torch.nn import functional as F

from compare_oxfordpets_predictions import base_validation_loader, restore_replay_trainer, train
import run_lowres_budget_routing as budget
import run_lowres_fusion_paired as paired
import run_lowres_routing_benchmark as benchmark


PROTOCOL = "lowres-96-expected-gain-routing-v1"
COOP, FULL = budget.ANCHORS
BUDGET = 25
PROBE_SIZE = 64
RIDGE = 0.1
ROUTERS = ("margin", "entropy", "gain", "gain_64")
QUOTA_RANDOM = "quota25/random"
METHODS = (COOP, FULL, QUOTA_RANDOM, *(f"quota25/{rule}" for rule in ROUTERS),
           *(f"threshold/{rule}{suffix}" for rule in ROUTERS for suffix in ("", "_random")))
CONTRASTS = (
    *((f"quota25/{rule}", QUOTA_RANDOM) for rule in ROUTERS),
    ("quota25/gain", "quota25/margin"),
    ("quota25/gain_64", "quota25/margin"),
    ("quota25/gain_64", "quota25/gain"),
    *((f"threshold/{rule}", f"threshold/{rule}_random") for rule in ROUTERS),
)


def read_paired(path):
    with ZipFile(path) as archive:
        raw = archive.read("details.json")
    data = json.loads(raw)
    rows = data["completed"]
    recorded = {(row["dataset"], row["seed"]): row for row in rows}
    expected = {(dataset, seed) for dataset in paired.DATASETS for seed in paired.SEEDS}
    if (data["protocol"] != paired.PROTOCOL or data["weight"] != paired.WEIGHT
            or len(rows) != len(expected) or set(recorded) != expected):
        raise ValueError("配对结果须包含两个数据集各三个种子和固定融合权重")
    return data["signatures"], recorded, hashlib.sha256(raw).hexdigest()


def coop_features(logits, probe, temperature):
    if not torch.isfinite(logits).all() or not torch.isfinite(probe).all():
        raise ValueError("CoOp 分数包含非有限值")
    log_p = (logits / temperature).log_softmax(dim=1)
    log_q = (probe / temperature).log_softmax(dim=1)
    p, q = log_p.exp(), log_q.exp()
    first, second = logits.topk(2, dim=1).values.unbind(dim=1)
    entropy = -(p * log_p).sum(dim=1) / math.log(logits.shape[1])
    log_mean = torch.logaddexp(log_p, log_q) - math.log(2)
    js = 0.5 * (p * (log_p - log_mean) + q * (log_q - log_mean)).sum(dim=1)
    flip = logits.argmax(dim=1) != probe.argmax(dim=1)
    return torch.stack((first - second, p.amax(dim=1), entropy, js, flip.float()), dim=1).double()


@torch.inference_mode()
def score_images(coop, loreal, images, order, labels, temperatures, batch_size):
    logits, probe, fused = [], [], []
    for batch in images.split(batch_size):
        batch = batch.to(coop.device)
        scores = coop.model_inference(batch).float()
        smaller = F.interpolate(batch.float(), size=(PROBE_SIZE, PROBE_SIZE),
                                mode="bicubic", align_corners=False, antialias=True)
        logits.append(scores.cpu())
        probe.append(coop.model_inference(smaller).float().cpu())
        full_scores = loreal.model_inference(batch)
        if not torch.isfinite(full_scores).all():
            raise ValueError("LOREAL 分数包含非有限值")
        fused.append(benchmark.fused_predictions(scores, full_scores, temperatures).cpu())
    c, p, f = (torch.cat(scores)[order] for scores in (logits, probe, fused))
    targets = torch.tensor(labels)
    return coop_features(c, p, temperatures[0]), c.argmax(dim=1).eq(targets), f.eq(targets)


def fit_gain(features, gain):
    center = features.mean(dim=0)
    scale = features.std(dim=0, unbiased=False).clamp_min(1e-6)
    design = (features - center) / scale
    count, width = design.shape
    penalty = RIDGE * torch.eye(width, dtype=design.dtype)
    weights = torch.linalg.solve(design.T @ design / count + penalty, design.T @ gain / count)
    return {"center": center, "scale": scale, "weights": weights, "offset": gain.mean()}


def priority_scores(features, fitted):
    scores = {"margin": -features[:, 0], "entropy": features[:, 2]}
    for rule, model in fitted.items():
        values = features[:, :len(model["center"])]
        scores[rule] = ((values - model["center"]) / model["scale"]) @ model["weights"] + model["offset"]
    return scores


def train_gate(features, coop, fused):
    gain = fused.double() - coop.double()
    fitted = {"gain": fit_gain(features[:, :3], gain), "gain_64": fit_gain(features, gain)}
    values = priority_scores(features, fitted)
    quota = len(gain) * BUDGET // 100
    # Equal scores at the cutoff are skipped, so the validation count never exceeds the target.
    thresholds = {rule: float(scores.sort(descending=True).values[quota]) for rule, scores in values.items()}
    diagnostics = {
        "images": len(gain), "recovered": int((gain > 0).sum()), "lost": int((gain < 0).sum()),
        "thresholds": thresholds,
        "threshold_calls": {rule: int((scores > thresholds[rule]).sum()) for rule, scores in values.items()},
        "model": {rule: {name: value.tolist() for name, value in model.items()} for rule, model in fitted.items()},
    }
    return fitted, thresholds, diagnostics


def evaluate_policies(features, coop, fused, fitted, thresholds):
    total = len(coop)
    quota = total * BUDGET // 100
    baseline = coop.int()
    gain = fused.int() - baseline
    correct = {COOP: baseline.tolist(), FULL: fused.int().tolist(),
               QUOTA_RANDOM: (baseline + (quota / total) * gain.double()).tolist()}
    selected_counts = {COOP: 0, FULL: total, QUOTA_RANDOM: quota}
    for rule, scores in priority_scores(features, fitted).items():
        # Images arrive sorted by path, so stable sorting reproduces the tie policy of the earlier budget test.
        chosen = scores.argsort(descending=True, stable=True)[:quota]
        routed = baseline.clone()
        routed[chosen] += gain[chosen]
        correct[f"quota25/{rule}"] = routed.tolist()
        selected_counts[f"quota25/{rule}"] = quota

        eligible = scores > thresholds[rule]
        calls = int(eligible.sum())
        method = f"threshold/{rule}"
        correct[method] = (baseline + eligible * gain).tolist()
        correct[f"{method}_random"] = (baseline + (calls / total) * gain.double()).tolist()
        selected_counts[method] = selected_counts[f"{method}_random"] = calls
    return correct, selected_counts


def evaluate_seed(dataset, seed, signature, reference, validation, data_root, scratch, batch_size):
    coop_run, coop_logs = budget.coop_source(dataset, seed, signature, scratch)
    full_run, full_logs, teacher_run = benchmark.loreal_source(dataset, seed, signature, scratch)
    stages = {"STAGE1_DIR": teacher_run, "STAGE2_DIR": coop_run}
    temperatures = reference["temperature"]["full"]
    if len(temperatures) != 2 or any(not math.isfinite(value) or value <= 0 for value in temperatures):
        raise ValueError("缺少有效的融合温度")
    shots = signature["recipe"]["shots"]
    predictions, calls = {}, {}
    for split, coop_log, full_log in zip(paired.SPLITS, coop_logs, full_logs):
        coop, _, coop_total = restore_replay_trainer(coop_run, coop_log, data_root, scratch)
        loreal, _, full_total = restore_replay_trainer(full_run, full_log, data_root, scratch, stage_runs=stages)
        coop_loader = benchmark.test_loader(coop, seed, split, shots, "CoOp")
        loreal_loader = benchmark.test_loader(loreal, seed, split, shots, "CoOp_LOREAL")
        if coop.device != loreal.device or coop.dm.lab2cname != loreal.dm.lab2cname:
            raise ValueError("CoOp 与 LOREAL 的类别顺序或设备不同")
        coop.model.eval()
        loreal.model.eval()
        if split == "base":
            val_images, val_order, val_labels, _ = benchmark.prepared_images(
                base_validation_loader(coop, validation), base_validation_loader(loreal, validation), data_root,
            )
            features, c, f = score_images(coop, loreal, val_images, val_order, val_labels, temperatures, batch_size)
            fitted, thresholds, calibration = train_gate(features, c, f)
            del val_images
        images, order, labels, digest = benchmark.prepared_images(coop_loader, loreal_loader, data_root)
        previous = reference["predictions"][split]
        if (len(labels) != coop_total or len(labels) != full_total or images.shape[1:] != (3, 96, 96)
                or digest != previous["image_order_sha256"] or labels != previous["labels"]):
            raise ValueError("测试样本、标签或尺寸与配对复评不一致")
        features, c, f = score_images(coop, loreal, images, order, labels, temperatures, batch_size)
        correct, calls[split] = evaluate_policies(features, c, f, fitted, thresholds)
        predictions[split] = {"image_order_sha256": digest, "labels": labels, "correct": correct}
        del images, coop, loreal
    return {"dataset": dataset, "seed": seed, "predictions": predictions,
            "calls": calls, "validation": calibration}


def write_bundle(destination, signature, records, failures, *, final=False):
    total = len(paired.DATASETS) * len(paired.SEEDS)
    summary = [
        "96×96 LOREAL 调用收益路由", f"已完成 {len(records)}/{total} 组。",
        "目标为调用后改对 +1、改错 −1、正确性未变 0。岭回归与阈值仅使用各自种子的 Base 验证集。",
        "margin 和 entropy 是 CoOp 置信度对照。gain 三项输入为间隔、最大类别概率和归一化熵。"
        "gain_64 另用 96/64 预测分布的 JS 散度与首选类别是否变化。",
        "quota25 在每个测试划分排序并匹配 25% 调用数。threshold 逐图使用固定阈值，实际调用率见表。",
        "本批复评两条分支并计算路由后的正确性。随机对照按同调用率计算逐图期望。"
        "本批记录策略调用数，推理耗时另行实测。",
        "H 逐种子计算再平均。95% 区间在这三份训练权重下按图像配对重采样。",
    ]
    table = io.StringIO(newline="")
    writer = csv.writer(table)
    writer.writerow(("dataset", "seed", "method", "base_calls", "new_calls", "base_call_pct", "new_call_pct",
                     "base_pct", "new_pct", "h_pct"))
    contrasts = {}
    for dataset in paired.DATASETS:
        rows = [records[dataset, seed] for seed in paired.SEEDS if (dataset, seed) in records]
        summary.append(f"\n{dataset}  {len(rows)}/{len(paired.SEEDS)} 个种子")
        for method in METHODS:
            if not rows:
                break
            rates, call_rates = [], []
            for row in rows:
                counts = [row["calls"][split][method] for split in paired.SPLITS]
                sizes = [len(row["predictions"][split]["labels"]) for split in paired.SPLITS]
                usage = [100 * count / size for count, size in zip(counts, sizes)]
                accuracy = paired.seed_rates(row, method)
                rates.append(accuracy)
                call_rates.append(usage)
                writer.writerow((dataset, row["seed"], method, *counts,
                                 *(f"{item:.6f}" for item in (*usage, *accuracy))))
            base_call, new_call = map(mean, zip(*call_rates))
            base, new, h = map(mean, zip(*rates))
            summary.append(f"  {method:<25} H={h:.2f}  Base={base:.2f}  New={new:.2f}  "
                           f"调用率 Base={base_call:.2f}% New={new_call:.2f}%")
        if final and len(rows) == len(paired.SEEDS):
            contrasts[dataset] = paired.paired_h(rows, METHODS, CONTRASTS)
            for item in contrasts[dataset]:
                lo, hi = item["ci95_h_pp"]
                summary.append(f"  {item['method']} 相对 {item['control']} ΔH={item['delta_h_pp']:+.2f} pp"
                               f"（95% 区间 {lo:+.2f} 至 {hi:+.2f} pp）")
    summary.extend(f"\n待完成 {key}  {error}" for key, error in failures.items())
    details = {"source": signature, "completed": list(records.values()), "contrasts": contrasts, "failures": failures}
    with TemporaryDirectory(dir=destination.parent, prefix=".gain-routing-") as work:
        temporary = Path(work) / destination.name
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("batch_summary.txt", "\n".join(summary) + "\n")
            archive.writestr("scores.csv", table.getvalue().encode("utf-8-sig"))
            archive.writestr("details.json", json.dumps(details, separators=(",", ":"), allow_nan=False))
        temporary.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    results = paired.REPO_DIR / "results"
    parser.add_argument("--data-root", type=Path, default=paired.REPO_DIR.parent / "fgvc-data")
    parser.add_argument("--paired-bundle", type=Path, default=results / "lowres-96-fusion-paired.zip")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size 必须为正整数")
    data_root = args.data_root.expanduser().resolve()
    destination = results / "lowres-96-gain-routing.zip"
    source = args.paired_bundle.expanduser().resolve()
    if destination.resolve() == source:
        parser.error("请为输入和输出结果包使用不同的路径")
    results.mkdir(exist_ok=True)
    os.environ["CLIP_MODEL_DIR"] = str(data_root / "weights")
    with (results / ".lowres-gain-routing.lock").open("a") as lock, TemporaryDirectory(prefix="gain-routing-") as work:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, "调用收益路由正在执行。\n")
        try:
            archive_signatures, reference, digest = read_paired(source)
            clip_url = paired.aircraft.clip._MODELS["ViT-B/16"]
            paired.aircraft.clip._download(clip_url)
        except paired.EXPECTED_ERRORS as error:
            parser.exit(2, f"配对结果包或本地 CLIP 权重核对失败。{error}\n")
        device = torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU"
        signature = {"protocol": PROTOCOL, "paired_sha256": digest, "device": device, "torch": str(torch.__version__),
                     "batch_size": args.batch_size, "probe_size": PROBE_SIZE, "ridge": RIDGE, "budget_percent": BUDGET}
        records, failures = budget.read_cached(destination, signature), {}
        train.register_custom_modules()
        for dataset in paired.DATASETS:
            if all((dataset, seed) in records for seed in paired.SEEDS):
                print(f"{dataset} 复用已完成的三组评估", flush=True)
                continue
            scratch = Path(work) / dataset
            scratch.mkdir()
            archived = archive_signatures[dataset]
            try:
                if dataset == "fgvc_aircraft":
                    validation = paired.aircraft.prepare_aircraft(data_root)
                    recipe = paired.aircraft.experiment_signature(data_root, clip_url)
                else:
                    recipe, validation = paired.pets.setup_inputs(data_root)
                if recipe != archived["recipe"]:
                    raise ValueError("本地配方或数据划分与配对复评不一致")
            except paired.EXPECTED_ERRORS as error:
                failures[dataset] = str(error)
                print(f"{dataset} 检查未通过。{error}", file=sys.stderr)
                continue
            for seed in paired.SEEDS:
                key = (dataset, seed)
                if key in records:
                    continue
                print(f"{dataset} seed {seed}", flush=True)
                try:
                    records[key] = evaluate_seed(dataset, seed, archived, reference[key], validation,
                                                 data_root, scratch, args.batch_size)
                except KeyboardInterrupt:
                    write_bundle(destination, signature, records, failures)
                    print(f"已保存进度 {destination}")
                    return 130
                except paired.EXPECTED_ERRORS as error:
                    failures[f"{dataset} seed {seed}"] = str(error)
                    print(f"该组待完成。{error}", file=sys.stderr)
                write_bundle(destination, signature, records, failures)
        write_bundle(destination, signature, records, failures, final=True)
    total = len(paired.DATASETS) * len(paired.SEEDS)
    print(f"结果包 {destination}\n已完成 {len(records)}/{total} 组调用收益评估", flush=True)
    return int(len(records) != total)


if __name__ == "__main__":
    raise SystemExit(main())
