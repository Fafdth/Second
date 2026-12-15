"""实测 96×96 CoOp、全量融合与 25% 间隔路由的准确率和批量推理耗时。"""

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
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import torch

from compare_oxfordpets_predictions import restore_replay_trainer, train
import run_lowres_budget_routing as budget
import run_lowres_fusion_paired as paired


PROTOCOL = "lowres-96-margin-routing-benchmark-v1"
COOP, FULL = budget.ANCHORS
ROUTED = budget.PRIMARY
METHODS = (COOP, FULL, ROUTED)
CONTRASTS = ((ROUTED, COOP), (ROUTED, FULL))
BUDGET = 25
WARMUP_BATCHES = 2


def read_references(paired_path, budget_path):
    with ZipFile(paired_path) as archive:
        raw = archive.read("details.json")
    with ZipFile(budget_path) as archive:
        simulated_raw = archive.read("details.json")
    reference = json.loads(raw)
    simulation = json.loads(simulated_raw)
    digest = hashlib.sha256(raw).hexdigest()
    if (reference["protocol"] != paired.PROTOCOL or reference["weight"] != paired.WEIGHT
            or simulation["source"]["protocol"] != budget.PROTOCOL
            or simulation["source"]["reference_sha256"] != digest
            or BUDGET not in simulation["source"]["budgets"]):
        raise ValueError("两个输入结果包的融合配方或路由来源不一致")
    expected = {(dataset, seed) for dataset in paired.DATASETS for seed in paired.SEEDS}
    tables = []
    for source in (reference, simulation):
        rows = source["completed"]
        by_seed = {(row["dataset"], row["seed"]): row for row in rows}
        if len(rows) != len(expected) or set(by_seed) != expected:
            raise ValueError("输入结果包须包含两个数据集各三个种子的结果")
        tables.append(by_seed)
    return reference["signatures"], *tables, digest, hashlib.sha256(simulated_raw).hexdigest()


def loreal_source(dataset, seed, signature, scratch):
    aircraft = dataset == "fgvc_aircraft"
    mode = "semantic" if aircraft else "full"
    run = budget.checkpoint_run(dataset, seed, signature, stage=2, mode=mode)
    teacher = budget.checkpoint_run(dataset, seed, signature, stage=0)
    if budget.checkpoint_run(dataset, seed, signature, stage=2, learner="prompt_learner2", mode=mode) != run:
        raise ValueError("LOREAL 的两个检查点来自不同的运行目录")
    log_dir = paired.aircraft.seed_logs(run, seed) if aircraft else paired.pets.logs_for(run, seed)
    names = paired.pets.LOREAL_LOGS
    logs = tuple(log_dir / name for name in names)
    if all(log.is_file() for log in logs):
        return run, logs, teacher
    bundle_name = "fgvc-aircraft-96-loreal-prompt-init.zip" if aircraft else "oxfordpets-96-hld-validation.zip"
    bundle = paired.REPO_DIR / "results" / bundle_name
    if bundle.is_file():
        with ZipFile(bundle) as archive:
            raw = archive.read("details.json")
            if aircraft:
                payload = json.loads(raw)
                recorded = any(row["mode"] == mode and row["seed"] == seed
                               and row["run"] == str(run.relative_to(paired.RUNS)) for row in payload["completed"])
                if not recorded or payload["source"]["baseline"] != signature["recipe"]:
                    raise ValueError("Aircraft 备份日志与配对复评记录不一致")
            elif hashlib.sha256(raw).hexdigest() != signature["reference_sha256"]:
                raise ValueError("OxfordPets 备份日志与配对复评记录不一致")
            return run, paired.archive_logs(archive, mode, seed, names, scratch), teacher
    raise FileNotFoundError(f"缺少 LOREAL 日志 {log_dir}，也可恢复 {bundle}")


def test_loader(trainer, seed, split, shots, name):
    cfg = trainer.cfg
    actual = (cfg.SEED, cfg.LOREAL.TOSIZE, cfg.DATASET.NUM_SHOTS, cfg.DATASET.SUBSAMPLE_CLASSES, cfg.TRAINER.NAME)
    if actual != (seed, 96, shots, split, name):
        raise ValueError(f"{name} 的种子、分辨率、shot 数或划分与配对复评不一致")
    if cfg.TEST.SPLIT == "val" and trainer.val_loader is not None:
        return trainer.val_loader
    return trainer.test_loader


def prepared_images(coop_loader, loreal_loader, data_root):
    coop, loreal = coop_loader.dataset, loreal_loader.dataset
    if (len(coop) != len(loreal) or repr(coop.niform) != repr(loreal.niform)
            or {item.impath: item.label for item in coop.data_source}
            != {item.impath: item.label for item in loreal.data_source}):
        raise ValueError("CoOp 与 LOREAL 的低分辨率预处理或测试样本不一致")
    images, paths, labels = [], [], []
    for batch in coop_loader:
        images.append(batch["niimg"])
        paths.extend(batch["impath"])
        labels.extend(batch["label"].tolist())
    if not paths or len(set(paths)) != len(paths) or len(paths) != len(coop):
        raise ValueError("测试图片为空、重复或与加载记录不一致")
    order = sorted(range(len(paths)), key=paths.__getitem__)
    relative = [os.path.relpath(paths[index], data_root) for index in order]
    digest = hashlib.sha256(json.dumps(relative).encode()).hexdigest()
    return torch.cat(images), torch.tensor(order), [labels[index] for index in order], digest


def fused_predictions(coop_logits, loreal_logits, temperatures):
    tc, tl = temperatures
    return paired.mix_predictions(coop_logits / tc, loreal_logits.float() / tl, paired.WEIGHT)


def infer(method, coop, loreal, images, order, temperatures, batch_size):
    outputs, calls = [], 0
    for images_batch in images.split(batch_size):
        inputs = images_batch.to(coop.device)
        logits = coop.model_inference(inputs).float()
        if method == FULL:
            outputs.append(fused_predictions(logits, loreal.model_inference(inputs), temperatures))
            calls += len(inputs)
        else:
            outputs.append(logits if method == ROUTED else logits.argmax(dim=1))
    scores = torch.cat(outputs)
    if method != ROUTED:
        return scores, calls

    first, second = scores[order].topk(2, dim=1).values.unbind(dim=1)
    count = len(images) * BUDGET // 100
    chosen = order[(first - second).argsort(stable=True)[:count]]
    predictions = scores.argmax(dim=1)
    if count:
        selected_images = images.index_select(0, chosen.cpu())
        for index, images_batch in zip(chosen.split(batch_size), selected_images.split(batch_size)):
            logits = loreal.model_inference(images_batch.to(coop.device))
            predictions[index] = fused_predictions(scores[index], logits, temperatures)
            calls += len(images_batch)
    return predictions, calls


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def benchmark(coop, loreal, images, order, labels, temperatures, batch_size, repeats):
    device = coop.device
    on_device = order.to(device)
    warm_images = images[:WARMUP_BATCHES * batch_size]
    warm_order = on_device[on_device < len(warm_images)]
    for method in METHODS:
        infer(method, coop, loreal, warm_images, warm_order, temperatures, batch_size)

    seconds = {method: [] for method in METHODS}
    correctness, call_counts = {}, {}
    labels = torch.tensor(labels)
    expected_calls = {COOP: 0, FULL: len(images), ROUTED: len(images) * BUDGET // 100}
    for repeat in range(repeats):
        start_index = repeat % len(METHODS)
        for method in METHODS[start_index:] + METHODS[:start_index]:
            synchronize(device)
            start = perf_counter()
            predictions, calls = infer(method, coop, loreal, images, on_device, temperatures, batch_size)
            synchronize(device)
            seconds[method].append(perf_counter() - start)
            if calls != expected_calls[method]:
                raise RuntimeError(f"{method} 实际调用 {calls} 张，预期 {expected_calls[method]} 张")
            correctness[method] = predictions.cpu()[order].eq(labels).int().tolist()
            call_counts[method] = calls
    metrics = {method: {"loreal_calls": call_counts[method], "seconds": seconds[method],
                        "median_seconds": median(seconds[method])} for method in METHODS}
    return metrics, correctness


def evaluate_split(source, full_source, stage_runs, data_root, scratch, archived, simulated,
                   seed, split, shots, temperatures, batch_size, repeats):
    coop, _, coop_total = restore_replay_trainer(*source, data_root, scratch)
    loreal, _, loreal_total = restore_replay_trainer(*full_source, data_root, scratch, stage_runs=stage_runs)
    coop.model.eval()
    loreal.model.eval()
    if coop.device != loreal.device or coop.dm.lab2cname != loreal.dm.lab2cname:
        raise ValueError("CoOp 与 LOREAL 的设备或类别顺序不一致")
    images, order, labels, digest = prepared_images(
        test_loader(coop, seed, split, shots, "CoOp"),
        test_loader(loreal, seed, split, shots, "CoOp_LOREAL"), data_root,
    )
    if len(images) != coop_total or len(images) != loreal_total or images.shape[1:] != (3, 96, 96):
        raise ValueError("测试图像数量或尺寸与既有实验不一致")
    for previous in (archived, simulated):
        if digest != previous["image_order_sha256"] or labels != previous["labels"]:
            raise ValueError("测试样本或逐图标签与输入结果包不一致")
    for method in METHODS:
        previous_bits = simulated["correct"][method]
        if len(previous_bits) != len(labels) or any(bit not in (0, 1) for bit in previous_bits):
            raise ValueError(f"{method} 的离线正确性记录不完整")
    print(f"{split}  {len(images)} 张，{repeats} 次计时/方法", flush=True)
    metrics, correct = benchmark(coop, loreal, images, order, labels, temperatures, batch_size, repeats)
    for method, metric in metrics.items():
        metric["correctness_mismatches"] = sum(
            actual != expected for actual, expected in zip(correct[method], simulated["correct"][method])
        )
        print(f"  {method:<13} {metric['median_seconds']:.3f} s  LOREAL {metric['loreal_calls']}/{len(images)} 张",
              flush=True)
    return {"image_order_sha256": digest, "labels": labels, "correct": correct}, metrics


def evaluate_seed(dataset, seed, signature, reference, simulation, data_root, scratch, batch_size, repeats):
    coop_run, coop_logs = budget.coop_source(dataset, seed, signature, scratch)
    full_run, full_logs, teacher_run = loreal_source(dataset, seed, signature, scratch)
    temperatures = reference["temperature"]["full"]
    if len(temperatures) != 2 or any(not math.isfinite(value) or value <= 0 for value in temperatures):
        raise ValueError("缺少有效的 Base 验证集温度")
    stage_runs = {"STAGE1_DIR": teacher_run, "STAGE2_DIR": coop_run}
    predictions, timings = {}, {}
    for split, coop_log, full_log in zip(paired.SPLITS, coop_logs, full_logs):
        predictions[split], timings[split] = evaluate_split(
            (coop_run, coop_log), (full_run, full_log), stage_runs, data_root, scratch,
            reference["predictions"][split], simulation["predictions"][split],
            seed, split, signature["recipe"]["shots"], temperatures, batch_size, repeats,
        )
    return {"dataset": dataset, "seed": seed, "predictions": predictions, "timings": timings}


def write_bundle(destination, signature, records, failures):
    summary = [
        "低分辨率 96×96 实际批量推理", f"已完成 {len(records)}/{len(paired.DATASETS) * len(paired.SEEDS)} 组。",
        f"设备 {signature['device']}，批大小 {signature['batch_size']}，每个方法 {signature['repeats']} 次取中位数。",
        "计时涵盖已预处理张量的传输、模型前向、排序、融合和取预测。预处理、加载权重、预热和评分均在计时之外。",
        "Base 和 New 独立排序，各调用 floor(0.25×图片数) 张。融合沿用 Base 验证集温度及 0.25 的 LOREAL 权重。",
        "H 先逐种子计算再平均。95% 区间在这三份训练权重下对同一批测试图像配对重采样。",
    ]
    table = io.StringIO(newline="")
    writer = csv.writer(table)
    writer.writerow(("dataset", "seed", "method", "base_pct", "new_pct", "h_pct",
                     "base_loreal_calls", "new_loreal_calls", "base_seconds", "new_seconds",
                     "images_per_second", "base_correctness_mismatches", "new_correctness_mismatches"))
    contrasts = {}
    for dataset in paired.DATASETS:
        rows = [records[dataset, seed] for seed in paired.SEEDS if (dataset, seed) in records]
        summary.append(f"\n{dataset}  {len(rows)}/{len(paired.SEEDS)} 个种子")
        average_times = {}
        for method in METHODS:
            elapsed, differences = [], 0
            for row in rows:
                splits = [row["timings"][split][method] for split in paired.SPLITS]
                seconds = [part["median_seconds"] for part in splits]
                total = sum(len(row["predictions"][split]["labels"]) for split in paired.SPLITS)
                mismatches = [part["correctness_mismatches"] for part in splits]
                elapsed.append(sum(seconds))
                differences += sum(mismatches)
                writer.writerow((dataset, row["seed"], method,
                                 *(f"{value:.6f}" for value in paired.seed_rates(row, method)),
                                 *(part["loreal_calls"] for part in splits), *(f"{sec:.6f}" for sec in seconds),
                                 f"{total / sum(seconds):.3f}", *mismatches))
            if rows:
                base, new, h = map(mean, zip(*(paired.seed_rates(row, method) for row in rows)))
                average_times[method] = mean(elapsed)
                summary.append(f"  {method:<13} Base={base:.2f}  New={new:.2f}  H={h:.2f}  "
                               f"Base+New {average_times[method]:.3f} s  离线正确性差异 {differences} 张")
        if len(rows) == len(paired.SEEDS):
            speedup = average_times[FULL] / average_times[ROUTED]
            summary.append(f"  路由相对全量融合的批量推理提速 {speedup:.2f} 倍（按三个种子的平均耗时计算）")
            contrasts[dataset] = paired.paired_h(rows, METHODS, CONTRASTS)
            for item in contrasts[dataset]:
                lo, hi = item["ci95_h_pp"]
                summary.append(f"  {item['method']} 相对 {item['control']} ΔH={item['delta_h_pp']:+.2f} pp"
                               f"（95% 区间 {lo:+.2f} 至 {hi:+.2f} pp）")
    summary.extend(f"\n待完成 {key}  {error}" for key, error in failures.items())
    details = {"source": signature, "completed": list(records.values()), "contrasts": contrasts, "failures": failures}
    with TemporaryDirectory(dir=destination.parent, prefix=".routing-benchmark-") as work:
        temporary = Path(work) / destination.name
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("batch_summary.txt", "\n".join(summary) + "\n")
            archive.writestr("scores.csv", table.getvalue().encode("utf-8-sig"))
            archive.writestr("details.json", json.dumps(details, separators=(",", ":")))
        temporary.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    results = paired.REPO_DIR / "results"
    parser.add_argument("--data-root", type=Path, default=paired.REPO_DIR.parent / "fgvc-data")
    parser.add_argument("--paired-bundle", type=Path, default=results / "lowres-96-fusion-paired.zip")
    parser.add_argument("--budget-bundle", type=Path, default=results / "lowres-96-budget-routing.zip")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.batch_size, args.repeats) < 1:
        parser.error("--batch-size 和 --repeats 必须为正整数")
    data_root = args.data_root.expanduser().resolve()
    destination = results / "lowres-96-routing-benchmark.zip"
    sources = [path.expanduser().resolve() for path in (args.paired_bundle, args.budget_bundle)]
    if destination.resolve() in sources:
        parser.error("请为输入和输出结果包使用不同的路径")
    results.mkdir(exist_ok=True)
    os.environ["CLIP_MODEL_DIR"] = str(data_root / "weights")
    with (results / ".lowres-routing-benchmark.lock").open("a") as lock, TemporaryDirectory(prefix="routing-benchmark-") as work:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, "推理实测正在执行。\n")
        try:
            archive_signatures, reference, simulated, paired_digest, budget_digest = read_references(*sources)
            clip_url = paired.aircraft.clip._MODELS["ViT-B/16"]
            paired.aircraft.clip._download(clip_url)
        except paired.EXPECTED_ERRORS as error:
            parser.exit(2, f"输入包或本地 CLIP 权重核对失败。{error}\n")

        use_cuda = torch.cuda.is_available()
        signature = {
            "protocol": PROTOCOL, "paired_sha256": paired_digest, "budget_sha256": budget_digest,
            "device": torch.cuda.get_device_name() if use_cuda else "CPU", "torch": str(torch.__version__),
            "cuda": torch.version.cuda if use_cuda else None, "weight": paired.WEIGHT,
            "batch_size": args.batch_size, "repeats": args.repeats, "budget_percent": BUDGET,
            "warmup_batches": WARMUP_BATCHES,
        }
        records, failures = budget.read_cached(destination, signature), {}
        train.register_custom_modules()
        for dataset in paired.DATASETS:
            if all((dataset, seed) in records for seed in paired.SEEDS):
                print(f"{dataset} 复用已完成的三组实测", flush=True)
                continue
            scratch = Path(work) / dataset
            scratch.mkdir()
            archived = archive_signatures[dataset]
            try:
                if dataset == "fgvc_aircraft":
                    paired.aircraft.prepare_aircraft(data_root)
                    recipe = paired.aircraft.experiment_signature(data_root, clip_url)
                else:
                    recipe, _ = paired.pets.setup_inputs(data_root)
                if recipe != archived["recipe"]:
                    raise ValueError("本地数据划分或推理配置与配对复评不一致")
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
                    records[key] = evaluate_seed(dataset, seed, archived, reference[key], simulated[key],
                                                 data_root, scratch, args.batch_size, args.repeats)
                except KeyboardInterrupt:
                    write_bundle(destination, signature, records, failures)
                    print(f"已保存进度 {destination}")
                    return 130
                except paired.EXPECTED_ERRORS as error:
                    failures[f"{dataset} seed {seed}"] = str(error)
                    print(f"该组待完成。{error}", file=sys.stderr)
                write_bundle(destination, signature, records, failures)
        write_bundle(destination, signature, records, failures)
    total = len(paired.DATASETS) * len(paired.SEEDS)
    print(f"结果包 {destination}\n已完成 {len(records)}/{total} 组推理实测", flush=True)
    return int(len(records) != total)


if __name__ == "__main__":
    raise SystemExit(main())
