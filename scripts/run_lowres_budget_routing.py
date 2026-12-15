"""离线模拟按 CoOp 分数间隔分配 LOREAL 推理预算。"""

import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
import sys
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from compare_oxfordpets_predictions import replay_eval, train
import run_lowres_fusion_paired as paired


PROTOCOL = "lowres-96-margin-routing-budget-v1"
BUDGETS = (10, 25, 50)
PRIMARY = "margin_25"
ANCHORS = ("CoOp", "full mix_025")
METHODS = (*ANCHORS, *(f"{rule}_{budget}" for budget in BUDGETS for rule in ("margin", "random")))
CONTRASTS = ((PRIMARY, "CoOp"), (PRIMARY, "random_25"), (PRIMARY, "full mix_025"))


def checkpoint_run(dataset, seed, signature, stage, learner="prompt_learner", mode=None):
    epoch = signature["recipe"]["epochs"]
    tail = Path("output/CoOp_LOREAL/base2new/train_base") / dataset / f"CoOp_LOREAL_{paired.MODEL_STAGES[stage]}"
    if stage:
        tail /= "96"
    tail /= Path(paired.CONFIG) / f"seed{seed}" / learner / f"model.pth.tar-{epoch}"
    paths = signature["checkpoint_sha256"]
    matches = [
        file for file in map(Path, paths)
        if len(file.parts) > len(tail.parts) and file.parts[-len(tail.parts):] == tail.parts
        and (mode is None or file.parts[-len(tail.parts) - 1] == mode)
    ]
    if len(matches) != 1:
        raise ValueError(f"{dataset} seed {seed} 缺少唯一的 Stage {stage + 1} {learner} 检查点记录")
    file = matches[0]
    if file.is_absolute() or ".." in file.parts:
        raise ValueError(f"检查点路径无效 {file}")
    path = paired.RUNS / file
    if hashlib.sha256(path.read_bytes()).hexdigest() != paths[str(file)]:
        raise ValueError(f"检查点与配对复评不一致 {path}")
    return paired.RUNS.joinpath(*file.parts[:-len(tail.parts)])


def coop_source(dataset, seed, signature, scratch):
    run = checkpoint_run(dataset, seed, signature, stage=1)
    log_dir = paired.aircraft.seed_logs(run, seed) if dataset == "fgvc_aircraft" else paired.pets.logs_for(run, seed)
    logs = tuple(log_dir / name for name in paired.COOP_LOGS)
    if all(log.is_file() for log in logs):
        return run, logs
    if dataset == "oxford_pets":
        bundle = paired.REPO_DIR / "results/oxfordpets-96-hld-validation.zip"
        if bundle.is_file():
            with ZipFile(bundle) as archive:
                if hashlib.sha256(archive.read("details.json")).hexdigest() != signature["reference_sha256"]:
                    raise ValueError("OxfordPets 备份日志与配对复评记录不一致")
                return run, paired.archive_logs(archive, "full", seed, paired.COOP_LOGS, scratch)
    raise FileNotFoundError(f"缺少语义 CoOp 日志 {log_dir}")


def budget_predictions(margins, coop, fusion):
    total = len(margins)
    margins = np.asarray(margins)
    coop = np.asarray(coop)
    fusion = np.asarray(fusion)
    if not total or margins.shape != (total,) or coop.shape != (total,) or fusion.shape != (total,):
        raise ValueError("路由分数和逐图预测数量不一致")
    if not np.isfinite(margins).all() or not np.isin(coop, (0, 1)).all() or not np.isin(fusion, (0, 1)).all():
        raise ValueError("存在无效的分数间隔或预测记录")
    coop = coop.astype(np.int8, copy=False)
    fusion = fusion.astype(np.int8, copy=False)
    order = np.argsort(margins, kind="stable")
    correct, diagnostics = {"CoOp": coop.tolist(), "full mix_025": fusion.tolist()}, {}
    for budget in BUDGETS:
        count = total * budget // 100
        selected = order[:count]
        routed = coop.copy()
        routed[selected] = fusion[selected]
        # Per-image expectation for uniform random routing with the identical call count.
        random = coop + (count / total) * (fusion - coop)
        correct[f"margin_{budget}"] = routed.tolist()
        correct[f"random_{budget}"] = random.tolist()
        diagnostics[str(budget)] = {
            "calls": count, "total": total,
            "recovered": int(((coop[selected] == 0) & (fusion[selected] == 1)).sum()),
            "lost": int(((coop[selected] == 1) & (fusion[selected] == 0)).sum()),
        }
    return correct, diagnostics


def evaluate_seed(dataset, seed, source, reference, recipe, data_root, scratch):
    run, logs = source
    predictions, diagnostics = {}, {}
    for index, split in enumerate(paired.SPLITS):
        evaluation = replay_eval(run, logs[index], data_root, scratch, keep_scores=True)
        if evaluation.key[:4] != (seed, 96, recipe["shots"], split):
            raise ValueError("语义 CoOp 的种子、分辨率或划分不一致")
        paths = sorted(evaluation.labels)
        relative = [os.path.relpath(path, data_root) for path in paths]
        digest = hashlib.sha256(json.dumps(relative).encode()).hexdigest()
        labels = [evaluation.labels[path] for path in paths]
        previous = reference["predictions"][split]
        if digest != previous["image_order_sha256"] or labels != previous["labels"]:
            raise ValueError("当前测试集与配对复评的逐图顺序或标签不一致")
        logits = torch.stack([evaluation.scores[path] for path in paths])
        first, second = logits.topk(2, dim=1).values.unbind(dim=1)
        correct, diagnostic = budget_predictions(
            first - second, previous["correct"]["CoOp"], previous["correct"]["full mix_025"],
        )
        diagnostics[split] = {
            "budgets": diagnostic,
            "coop_correctness_mismatches": sum(
                int(path in evaluation.correct) != previous["correct"]["CoOp"][i] for i, path in enumerate(paths)
            ),
        }
        predictions[split] = {"image_order_sha256": digest, "labels": labels, "correct": correct}
    return {"dataset": dataset, "seed": seed, "predictions": predictions, "diagnostics": diagnostics}


def write_bundle(destination, signature, records, failures):
    total = len(paired.DATASETS) * len(paired.SEEDS)
    summary = [
        "96×96 CoOp 间隔路由预算试验", f"已完成 {len(records)}/{total} 组预算评估。",
        "只复评语义 CoOp 的分数。按前两名分数差由小到大挑选在给定预算内调用 LOREAL 的样本。",
        "改判采用已记录的固定 0.25 融合逐图结果。随机对照用相同调用数的逐图期望正确率计算 Base、New 和 H。",
        "调用数是离线模拟的预算，Base 和 New 分别分配。H 逐种子计算再平均，95% 区间按图片配对重采样。",
    ]
    table = io.StringIO(newline="")
    writer = csv.writer(table)
    writer.writerow(("dataset", "seed", "method", "base_loreal_calls", "new_loreal_calls", "base_pct", "new_pct", "h_pct"))
    comparisons = {}
    for dataset in paired.DATASETS:
        rows = [records[dataset, seed] for seed in paired.SEEDS if (dataset, seed) in records]
        summary.append(f"\n{dataset}  {len(rows)}/{len(paired.SEEDS)} 个种子")
        for row in rows:
            mismatches = sum(d["coop_correctness_mismatches"] for d in row["diagnostics"].values())
            if mismatches:
                summary.append(f"  seed {row['seed']} CoOp 复评与已有逐图正确性有 {mismatches} 张差异。")
            for method in METHODS:
                rates = paired.seed_rates(row, method)
                if method == "CoOp":
                    calls = [0, 0]
                elif method == "full mix_025":
                    calls = [len(row["predictions"][split]["labels"]) for split in paired.SPLITS]
                else:
                    budget = method.rsplit("_", 1)[1]
                    calls = [row["diagnostics"][split]["budgets"][budget]["calls"] for split in paired.SPLITS]
                writer.writerow((dataset, row["seed"], method, *calls, *(f"{value:.6f}" for value in rates)))
        if len(rows) != len(paired.SEEDS):
            continue
        for method in METHODS:
            base, new, h = map(mean, zip(*(paired.seed_rates(row, method) for row in rows)))
            summary.append(f"  {method:<16} Base={base:.2f}  New={new:.2f}  H={h:.2f}")
        comparisons[dataset] = paired.paired_h(rows, METHODS, CONTRASTS)
        for item in comparisons[dataset]:
            lo, hi = item["ci95_h_pp"]
            summary.append(f"  {item['method']} 相对 {item['control']} ΔH={item['delta_h_pp']:+.2f} pp"
                           f"（95% 区间 {lo:+.2f} 至 {hi:+.2f} pp）")
    summary.extend(f"\n待完成 {key}  {error}" for key, error in failures.items())
    payload = {"source": signature, "completed": list(records.values()), "contrasts": comparisons}
    with TemporaryDirectory(dir=destination.parent, prefix=".lowres-budget-") as work:
        temporary = Path(work) / destination.name
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("batch_summary.txt", "\n".join(summary) + "\n")
            archive.writestr("scores.csv", table.getvalue().encode("utf-8-sig"))
            archive.writestr("details.json", json.dumps(payload, separators=(",", ":")))
        temporary.replace(destination)


def read_cached(destination, signature):
    if destination.is_file():
        try:
            with ZipFile(destination) as archive:
                previous = json.loads(archive.read("details.json"))
            if previous["source"] == signature:
                return {(row["dataset"], row["seed"]): row for row in previous["completed"]}
        except paired.EXPECTED_ERRORS as error:
            print(f"读取已有评估失败 {error}", file=sys.stderr)
    return {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    results = paired.REPO_DIR / "results"
    parser.add_argument("--data-root", type=Path, default=paired.REPO_DIR.parent / "fgvc-data")
    parser.add_argument("--paired-bundle", type=Path, default=results / "lowres-96-fusion-paired.zip")
    args = parser.parse_args()
    data_root = args.data_root.expanduser().resolve()
    destination = results / "lowres-96-budget-routing.zip"
    reference_path = args.paired_bundle.expanduser()
    if reference_path.resolve() == destination.resolve():
        parser.exit(2, "请为输入与输出结果包使用不同的路径。\n")
    results.mkdir(exist_ok=True)
    os.environ["CLIP_MODEL_DIR"] = str(data_root / "weights")
    with (results / ".lowres-budget-routing.lock").open("a") as lock, TemporaryDirectory(prefix="lowres-budget-") as work:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, "预算评估正在执行。\n")
        try:
            clip_url = paired.aircraft.clip._MODELS["ViT-B/16"]
            paired.aircraft.clip._download(clip_url)
            with ZipFile(reference_path) as archive:
                raw = archive.read("details.json")
            reference = json.loads(raw)
            rows = reference["completed"]
            targets = {(row["dataset"], row["seed"]): row for row in rows}
            expected = {(dataset, seed) for dataset in paired.DATASETS for seed in paired.SEEDS}
            if (reference["protocol"] != paired.PROTOCOL or reference["weight"] != paired.WEIGHT
                    or len(rows) != len(expected) or set(targets) != expected):
                raise ValueError("配对复评的协议、权重或种子不一致")
        except paired.EXPECTED_ERRORS as error:
            parser.exit(2, f"配对结果包或本地权重核对失败 {error}\n")

        signature = {"protocol": PROTOCOL, "reference_sha256": hashlib.sha256(raw).hexdigest(), "budgets": list(BUDGETS)}
        records, failures = read_cached(destination, signature), {}
        train.register_custom_modules()
        for dataset in paired.DATASETS:
            if all((dataset, seed) in records for seed in paired.SEEDS):
                print(f"{dataset} 复用已完成的三组预算评估", flush=True)
                continue
            scratch = Path(work) / dataset
            scratch.mkdir()
            try:
                if dataset == "fgvc_aircraft":
                    paired.aircraft.prepare_aircraft(data_root)
                    recipe = paired.aircraft.experiment_signature(data_root, clip_url)
                else:
                    recipe, _ = paired.pets.setup_inputs(data_root)
                archived = reference["signatures"][dataset]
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
                    source = coop_source(dataset, seed, archived, scratch)
                    records[key] = evaluate_seed(dataset, seed, source, targets[key], recipe, data_root, scratch)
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
    print(f"结果包 {destination}\n已完成 {len(records)}/{total} 组预算评估", flush=True)
    return int(len(records) != total)


if __name__ == "__main__":
    sys.exit(main())
