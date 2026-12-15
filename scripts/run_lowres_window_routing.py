"""实测 LOREAL 固定阈值与窗口路由，可用同一组权重验证输入分辨率迁移。"""

import argparse
import csv
import fcntl
import hashlib
import io
import json
import math
import os
import sys
from itertools import product
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import torch

from compare_oxfordpets_predictions import restore_replay_trainer, train
from dassl.data.transforms import build_transform
import run_lowres_budget_routing as budget
import run_lowres_fusion_paired as paired
import run_lowres_gain_routing as gains
import run_lowres_routing_benchmark as bench


PROTOCOL = "lowres-96-window-margin-routing-v1"
TRANSFER_PROTOCOL = "lowres-window-margin-resolution-transfer-v1"
TRAIN_RESOLUTION = 96
TRANSFER_RESOLUTIONS = (64, TRAIN_RESOLUTION, 144)
COOP, FULL, GLOBAL = bench.METHODS
FIXED = "fixed_threshold"
WINDOWS = {"window32": 32, "window128": 128}
FIXED_WINDOW = WINDOWS["window128"]
TIMED = (COOP, FULL, GLOBAL, FIXED, *WINDOWS)
RANDOM = {method: f"{method}/random" for method in (FIXED, *WINDOWS)}
METHODS = (*TIMED, *RANDOM.values())
CONTRASTS = (
    ("window32", GLOBAL), ("window128", GLOBAL), ("window128", FULL),
    ("window128", "window32"), *((method, name) for method, name in RANDOM.items()),
)


def read_inputs(paired_path, gain_path):
    signatures, reference, digest = gains.read_paired(paired_path)
    with ZipFile(gain_path) as archive:
        raw = archive.read("details.json")
    experiment = json.loads(raw)
    source = experiment["source"]
    rows = experiment["completed"]
    previous = {(row["dataset"], row["seed"]): row for row in rows}
    if (source["protocol"] != gains.PROTOCOL or source["paired_sha256"] != digest
            or source["budget_percent"] != bench.BUDGET
            or len(rows) != len(reference) or set(previous) != set(reference)):
        raise ValueError("调用收益结果包的配方、来源或种子与配对结果不一致")
    return signatures, reference, previous, digest, hashlib.sha256(raw).hexdigest()


def read_completed(path, signature):
    if path.is_file():
        try:
            with ZipFile(path) as archive:
                previous = json.loads(archive.read("details.json"))
            if previous["source"] == signature:
                return {(row.get("input_resolution", TRAIN_RESOLUTION), row["dataset"], row["seed"]): row
                        for row in previous["completed"]}
        except paired.EXPECTED_ERRORS as error:
            print(f"读取已有实测失败 {error}", file=sys.stderr)
    return {}


def reuse_96(path, signature, reference, previous):
    recovered = {}
    for key, row in read_completed(path, signature).items():
        resolution, dataset, seed = key
        if resolution != TRAIN_RESOLUTION or (dataset, seed) not in reference:
            continue
        originals = reference[dataset, seed]["predictions"]
        cutoff = -float(previous[dataset, seed]["validation"]["thresholds"]["margin"])
        try:
            aligned = all(
                row["predictions"][split]["image_order_sha256"] == originals[split]["image_order_sha256"]
                and row["predictions"][split]["labels"] == originals[split]["labels"]
                and set(row["predictions"][split]["correct"]) == set(METHODS)
                and set(row["timings"][split]) == set(METHODS)
                for split in paired.SPLITS
            )
            if aligned and row["cutoff"] == cutoff:
                recovered[key] = {**row, "input_resolution": resolution, "reused_96": True}
        except paired.EXPECTED_ERRORS as error:
            print(f"{dataset} seed {seed} 的 96×96 实测将重跑。{error}", file=sys.stderr)
    return recovered


def stream_windows(coop, loreal, images, temperatures, batch_size, window_size, cutoff):
    for window in images.split(window_size):
        inputs = window.to(coop.device)
        logits = torch.cat([coop.model_inference(batch).float() for batch in inputs.split(batch_size)])
        first, second = logits.topk(2, dim=1).values.unbind(dim=1)
        gaps = first - second
        if cutoff is None:
            quota = len(inputs) * bench.BUDGET // 100
            selected = gaps.argsort(stable=True)[:quota]
        else:
            selected = (gaps < cutoff).nonzero(as_tuple=True)[0]
        selected_count = len(selected)
        prediction = logits.argmax(dim=1)
        if selected_count:
            for indices in selected.split(batch_size):
                scores = loreal.model_inference(inputs[indices])
                prediction[indices] = bench.fused_predictions(logits[indices], scores, temperatures)
        yield prediction, selected_count


def infer(method, coop, loreal, images, order, temperatures, batch_size, cutoff):
    if method in bench.METHODS:
        prediction, calls = bench.infer(method, coop, loreal, images, order, temperatures, batch_size)
        return prediction, (calls,)
    window = WINDOWS.get(method, FIXED_WINDOW)
    threshold = cutoff if method == FIXED else None
    predictions, calls = zip(*stream_windows(coop, loreal, images, temperatures, batch_size, window, threshold))
    return torch.cat(predictions), calls


def random_expectation(coop, full, order, calls, window_size):
    total = len(order)
    lengths = [min(window_size, total - start) for start in range(0, total, window_size)]
    if len(lengths) != len(calls) or any(not 0 <= k <= n for k, n in zip(calls, lengths)):
        raise ValueError("窗口随机对照的实际调用数无效")
    probabilities = torch.tensor([k / n for k, n in zip(calls, lengths)], dtype=torch.float64)
    mix = probabilities.repeat_interleave(torch.tensor(lengths))[order]
    return (coop + mix * (full - coop)).tolist()


@torch.inference_mode()
def time_methods(coop, loreal, images, order, labels, temperatures, batch_size, repeats, cutoff):
    device = coop.device
    on_device = order.to(device)
    warm_images = images[:max(FIXED_WINDOW, bench.WARMUP_BATCHES * batch_size)]
    warm_order = on_device[on_device < len(warm_images)]
    for method in TIMED:
        infer(method, coop, loreal, warm_images, warm_order, temperatures, batch_size, cutoff)

    times = {method: [] for method in TIMED}
    correctness = {}
    call_counts = {method: [] for method in TIMED}
    targets = torch.tensor(labels)
    total = len(images)
    quota = total * bench.BUDGET // 100
    expected = {COOP: 0, FULL: total, GLOBAL: quota, **dict.fromkeys(WINDOWS, quota)}
    for repeat in range(repeats):
        start_at = repeat % len(TIMED)
        for method in TIMED[start_at:] + TIMED[:start_at]:
            bench.synchronize(device)
            start = perf_counter()
            predictions, calls = infer(method, coop, loreal, images, on_device, temperatures, batch_size, cutoff)
            bench.synchronize(device)
            times[method].append(perf_counter() - start)
            if method in expected and sum(calls) != expected[method]:
                raise RuntimeError(f"{method} 实际调用数 {sum(calls)} 与预算 {expected[method]} 不符")
            call_counts[method].append(calls)
            correctness[method] = predictions.cpu()[order].eq(targets).int()
    correct = {method: values.tolist() for method, values in correctness.items()}
    metrics = {
        method: {"loreal_calls": sum(repeats_calls[-1]), "calls_per_window": repeats_calls[-1],
                 "loreal_calls_by_repeat": [sum(calls) for calls in repeats_calls],
                 "seconds": times[method], "median_seconds": median(times[method])}
        for method, repeats_calls in call_counts.items()
    }
    for method, name in RANDOM.items():
        size = WINDOWS.get(method, FIXED_WINDOW)
        calls = call_counts[method][-1]
        correct[name] = random_expectation(correctness[COOP], correctness[FULL], order, calls, size)
        metrics[name] = {"loreal_calls": sum(calls)}
    return correct, metrics


def input_loader(trainer, seed, split, shots, name, resolution):
    loader = bench.test_loader(trainer, seed, split, shots, name)
    if resolution != TRAIN_RESOLUTION:
        # Keep the trainer and its checkpoint paths at 96. Only reconstruct the test view from the source image.
        transform_cfg = trainer.cfg.clone()
        transform_cfg.defrost()
        transform_cfg.LOREAL.TOSIZE = resolution
        loader.dataset.niform = build_transform(transform_cfg, is_train=False)[-1]
    return loader


def evaluate_split(sources, stage_runs, data_root, scratch, seed, shots, split, reference, previous,
                   temperatures, cutoff, batch_size, repeats, *, resolution=TRAIN_RESOLUTION):
    coop, _, coop_total = restore_replay_trainer(*sources[0], data_root, scratch)
    loreal, _, full_total = restore_replay_trainer(*sources[1], data_root, scratch, stage_runs=stage_runs)
    if coop.device != loreal.device or coop.dm.lab2cname != loreal.dm.lab2cname:
        raise ValueError("CoOp 与 LOREAL 的类别顺序或设备不同")
    coop.model.eval()
    loreal.model.eval()
    images, order, labels, digest = bench.prepared_images(
        input_loader(coop, seed, split, shots, "CoOp", resolution),
        input_loader(loreal, seed, split, shots, "CoOp_LOREAL", resolution),
        data_root,
    )
    if (len(labels) != coop_total or len(labels) != full_total or images.shape[1:] != (3, resolution, resolution)
            or any(digest != ref["image_order_sha256"] or labels != ref["labels"] for ref in (reference, previous))):
        raise ValueError("测试图片、标签或尺寸与既有结果不一致")
    print(f"{split}  {len(labels)} 张，{repeats} 次计时/方法", flush=True)
    correct, timings = time_methods(coop, loreal, images, order, labels, temperatures, batch_size, repeats, cutoff)
    for method in TIMED:
        metric = timings[method]
        print(f"  {method:<16} {metric['median_seconds']:.3f} s  LOREAL {metric['loreal_calls']}/{len(labels)}",
              flush=True)
    return {"labels": labels, "image_order_sha256": digest, "correct": correct}, timings


def evaluate_seed(dataset, seed, signature, reference, previous, data_root, scratch, batch_size, repeats,
                  *, resolution=TRAIN_RESOLUTION):
    cutoff = -float(previous["validation"]["thresholds"]["margin"])
    temperatures = reference["temperature"]["full"]
    if not math.isfinite(cutoff) or len(temperatures) != 2 or any(not math.isfinite(t) or t <= 0 for t in temperatures):
        raise ValueError("固定分数差阈值或融合温度无效")
    coop_run, coop_logs = budget.coop_source(dataset, seed, signature, scratch)
    full_run, full_logs, teacher = bench.loreal_source(dataset, seed, signature, scratch)
    stage_runs = {"STAGE1_DIR": teacher, "STAGE2_DIR": coop_run}
    predictions, timings = {}, {}
    for split, coop_log, full_log in zip(paired.SPLITS, coop_logs, full_logs):
        predictions[split], timings[split] = evaluate_split(
            ((coop_run, coop_log), (full_run, full_log)), stage_runs, data_root, scratch, seed,
            signature["recipe"]["shots"], split, reference["predictions"][split], previous["predictions"][split],
            temperatures, cutoff, batch_size, repeats, resolution=resolution,
        )
    return {"dataset": dataset, "seed": seed, "cutoff": cutoff, "predictions": predictions, "timings": timings}


def write_bundle(destination, signature, records, failures, *, final=False):
    transfer = signature["protocol"] == TRANSFER_PROTOCOL
    resolutions = signature.get("input_resolutions", [TRAIN_RESOLUTION])
    total = len(resolutions) * len(paired.DATASETS) * len(paired.SEEDS)
    title = "64×64、96×96 和 144×144 输入分辨率迁移实测" if transfer else "96×96 分数差窗口路由实测"
    summary = [
        title, f"已完成 {len(records)}/{total} 组。",
        f"设备 {signature['device']}，批大小 {signature['batch_size']}，每方法 {signature['repeats']} 次取中位数。",
        "margin_25 在整个划分内排序。window32、window128 按原始数据加载顺序，每窗口选分数差最小的 25%（向下取整）。",
        "fixed_threshold 沿用 Base 验证集的分数差阈值，每 128 张打包推理。随机对照按该窗口的实际调用数计算逐图期望。",
        "计时含张量传输、模型前向、路由和融合，预处理与权重加载在计时之外。表内为批量推理时间。",
        "H 逐种子计算再平均。95% 区间在三个种子下按同一批图像配对重采样。",
    ]
    if transfer:
        summary.extend((
            "全部分辨率直接用原图生成对应测试输入。沿用 96×96 训练的模型、融合温度和验证集固定阈值。",
            f"96×96 复用符合本次计时配置的历史结果 {sum(row.get('reused_96', False) for row in records.values())} 组。",
        ))
    table = io.StringIO(newline="")
    writer = csv.writer(table)
    columns = ("dataset", "seed", "method", "base_pct", "new_pct", "h_pct",
               "base_calls", "new_calls", "base_call_pct", "new_call_pct", "base_seconds", "new_seconds")
    writer.writerow(("input_resolution", *columns) if transfer else columns)
    contrasts = {}
    for resolution, dataset in product(resolutions, paired.DATASETS):
        rows = [records[resolution, dataset, seed] for seed in paired.SEEDS if (resolution, dataset, seed) in records]
        caption = f"{dataset}  {resolution}×{resolution}" if transfer else dataset
        summary.append(f"\n{caption}  {len(rows)}/{len(paired.SEEDS)} 个种子")
        if not rows:
            continue
        full_seconds = mean(sum(row["timings"][split][FULL]["median_seconds"] for split in paired.SPLITS) for row in rows)
        for method in METHODS:
            rates, usage, elapsed = [], [], []
            for row in rows:
                split_metrics = [row["timings"][split][method] for split in paired.SPLITS]
                calls = [metric["loreal_calls"] for metric in split_metrics]
                percentages = [100 * k / len(row["predictions"][s]["labels"]) for k, s in zip(calls, paired.SPLITS)]
                accuracy = paired.seed_rates(row, method)
                seconds = [metric["median_seconds"] for metric in split_metrics] if method in TIMED else []
                rates.append(accuracy)
                usage.append(percentages)
                time_cells = [f"{s:.6f}" for s in seconds] if seconds else ["", ""]
                cells = (dataset, row["seed"], method, *(f"{a:.6f}" for a in accuracy), *calls,
                         *(f"{u:.6f}" for u in percentages), *time_cells)
                writer.writerow((resolution, *cells) if transfer else cells)
                if seconds:
                    elapsed.append(sum(seconds))
            base_call, new_call = map(mean, zip(*usage))
            base, new, h = map(mean, zip(*rates))
            line = (f"  {method:<24} H={h:.2f} Base={base:.2f} New={new:.2f}  "
                    f"调用率 Base={base_call:.2f}% New={new_call:.2f}%")
            if elapsed:
                seconds = mean(elapsed)
                line += f"  Base+New {seconds:.3f} s，速度是全量融合的 {full_seconds / seconds:.2f} 倍"
            summary.append(line)
        if final and len(rows) == len(paired.SEEDS):
            key = f"{dataset}/{resolution}" if transfer else dataset
            comparisons = (*CONTRASTS, ("window32", FULL)) if transfer else CONTRASTS
            contrasts[key] = paired.paired_h(rows, METHODS, comparisons)
            for item in contrasts[key]:
                lo, hi = item["ci95_h_pp"]
                summary.append(f"  {item['method']} 相对 {item['control']} ΔH={item['delta_h_pp']:+.2f} pp"
                               f"（95% 区间 {lo:+.2f} 至 {hi:+.2f} pp）")
    summary.extend(f"\n待完成 {key}  {error}" for key, error in failures.items())
    details = {"source": signature, "completed": list(records.values()), "contrasts": contrasts, "failures": failures}
    with TemporaryDirectory(dir=destination.parent, prefix=".window-routing-") as work:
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
    parser.add_argument("--gain-bundle", type=Path, default=results / "lowres-96-gain-routing.zip")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--resolution-transfer", action="store_true", help="测试同一套 96 权重在 64、96、144 输入上的表现")
    args = parser.parse_args()
    if min(args.batch_size, args.repeats) < 1:
        parser.error("--batch-size 和 --repeats 必须为正整数")
    data_root = args.data_root.expanduser().resolve()
    resolution_96 = results / "lowres-96-window-routing.zip"
    resolutions = TRANSFER_RESOLUTIONS if args.resolution_transfer else (TRAIN_RESOLUTION,)
    destination = results / "lowres-64-96-144-window-routing.zip" if args.resolution_transfer else resolution_96
    sources = tuple(path.expanduser().resolve() for path in (args.paired_bundle, args.gain_bundle))
    if destination.resolve() in sources:
        parser.error("请为输入和输出结果包使用不同的路径")
    results.mkdir(exist_ok=True)
    os.environ["CLIP_MODEL_DIR"] = str(data_root / "weights")
    with (results / ".lowres-window-routing.lock").open("a") as lock, TemporaryDirectory(prefix="window-routing-") as work:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, "窗口路由实测正在执行。\n")
        try:
            signatures, reference, previous, paired_digest, gain_digest = read_inputs(*sources)
            clip_url = paired.aircraft.clip._MODELS["ViT-B/16"]
            paired.aircraft.clip._download(clip_url)
        except paired.EXPECTED_ERRORS as error:
            parser.exit(2, f"输入包或本地 CLIP 权重核对失败。{error}\n")
        use_cuda = torch.cuda.is_available()
        signature = {
            "protocol": PROTOCOL, "paired_sha256": paired_digest, "gain_sha256": gain_digest,
            "device": torch.cuda.get_device_name() if use_cuda else "CPU", "torch": str(torch.__version__),
            "cuda": torch.version.cuda if use_cuda else None, "batch_size": args.batch_size, "repeats": args.repeats,
            "budget_percent": bench.BUDGET, "window_sizes": WINDOWS, "fixed_window_size": FIXED_WINDOW,
        }
        recovered = {}
        if args.resolution_transfer:
            recovered = reuse_96(resolution_96, signature, reference, previous)
            signature.update(protocol=TRANSFER_PROTOCOL, train_resolution=TRAIN_RESOLUTION,
                             input_resolutions=list(resolutions))
            print(f"96×96 已复用 {len(recovered)}/{len(reference)} 组，缺少的组会实测", flush=True)
        records = {**recovered, **read_completed(destination, signature)}
        failures = {}
        train.register_custom_modules()
        for dataset in paired.DATASETS:
            jobs = [(resolution, seed) for resolution, seed in product(resolutions, paired.SEEDS)
                    if (resolution, dataset, seed) not in records]
            if not jobs:
                print(f"{dataset} 复用已完成的实测", flush=True)
                continue
            scratch = Path(work) / dataset
            scratch.mkdir()
            archived = signatures[dataset]
            try:
                if dataset == "fgvc_aircraft":
                    paired.aircraft.prepare_aircraft(data_root)
                    recipe = paired.aircraft.experiment_signature(data_root, clip_url)
                else:
                    recipe, _ = paired.pets.setup_inputs(data_root)
                if recipe != archived["recipe"]:
                    raise ValueError("本地配方或数据划分与配对复评不一致")
            except paired.EXPECTED_ERRORS as error:
                failures[dataset] = str(error)
                print(f"{dataset} 检查未通过。{error}", file=sys.stderr)
                continue
            for resolution, seed in jobs:
                label = f"{dataset} {resolution}×{resolution} seed {seed}"
                print(label, flush=True)
                try:
                    key = (dataset, seed)
                    row = evaluate_seed(dataset, seed, archived, reference[key], previous[key],
                                        data_root, scratch, args.batch_size, args.repeats, resolution=resolution)
                    if args.resolution_transfer:
                        row["input_resolution"] = resolution
                    records[resolution, dataset, seed] = row
                except KeyboardInterrupt:
                    write_bundle(destination, signature, records, failures)
                    print(f"已保存进度 {destination}")
                    return 130
                except paired.EXPECTED_ERRORS as error:
                    failures[label] = str(error)
                    print(f"该组待完成。{error}", file=sys.stderr)
                write_bundle(destination, signature, records, failures)
        write_bundle(destination, signature, records, failures, final=True)
    total = len(resolutions) * len(paired.DATASETS) * len(paired.SEEDS)
    outcome = "跨分辨率窗口路由评估" if args.resolution_transfer else "窗口路由实测"
    print(f"结果包 {destination}\n已完成 {len(records)}/{total} 组{outcome}", flush=True)
    return int(len(records) != total)


if __name__ == "__main__":
    raise SystemExit(main())
