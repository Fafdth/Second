"""离线交叉测试 FGVC-Aircraft 96×96 CoOp 的种子和提示初始化。"""

import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
import sys
import tarfile
import traceback
from itertools import product
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

from export_oxfordpets_results import EVAL_LOGS, RESULT_PATTERN
from run_fgvc_aircraft_batch import (
    COOP, DATASET, DATASET_CONFIG, REPO_DIR, RESOLUTION, SEEDS, clip,
    experiment_signature, prepare_aircraft, seed_logs,
)
from run_oxfordpets_batch import batch_env, rates, run_command
from run_oxfordpets_confidence import cached_results
from trainers.coop import FIXED_CONTEXT_SEED, SEMANTIC_CONTEXT


COOP_LOGS = tuple(name for _, name in EVAL_LOGS[:2])
PROTOCOL = "fgvc-aircraft-96-coop-crossed-seeds-v1"
PROMPT_PROTOCOL = "fgvc-aircraft-96-coop-prompt-init-v1"
PROMPT_MODES = ("fixed_random", "semantic")
CONTEXT_TOKENS = 16


def cell_logs(run_dir, sample_seed, train_seed):
    return seed_logs(run_dir / f"sample_seed{sample_seed}", train_seed)


def read_cell(log_dir, sample_seed, train_seed, signature, mode=None):
    counts = []
    recipe = signature["baseline"]
    cache = f"shot_{recipe['shots']}-seed_{sample_seed}.pkl"
    for index, name in enumerate(COOP_LOGS):
        path = log_dir / name
        if not path.is_file():
            return None
        log = path.read_text(encoding="utf-8", errors="replace")
        args, _, config = log.partition("** Config **\n************\n")
        settings = set(config.split("\nCollecting env info ...", 1)[0].splitlines())
        expected = {
            "  NAME: FGVCAircraft", "  NAME: CoOp", "    NAME: ViT-B/16", f"SEED: {train_seed}",
            f"  FEW_SHOT_SEED: {sample_seed}", f"  TOSIZE: {RESOLUTION}",
            f"  MAX_EPOCH: {recipe['epochs']}", f"  NUM_SHOTS: {recipe['shots']}",
            f"  SUBSAMPLE_CLASSES: {('base', 'new')[index]}",
        }
        if mode is not None:
            expected.update((f"    CTX_INIT_MODE: {mode}", f"    N_CTX: {CONTEXT_TOKENS}"))
        matches = RESULT_PATTERN.findall(log)
        loaded_cache = any(
            line.startswith("Loading preprocessed few-shot data from ") and line.endswith(f"/{cache}")
            for line in log.splitlines()
        )
        if not matches or not expected <= settings or not loaded_cache:
            return None
        if index == 1 and f"load_epoch: {recipe['epochs']}" not in args.splitlines():
            return None
        total, correct = (int(value.replace(",", "")) for value in matches[-1][:2])
        if total <= 0 or not 0 <= correct <= total:
            return None
        counts.append((correct, total))
    return counts


def run_cell(data_root, run_dir, signature, sample, train_seed, reference, mode=None):
    logs = cell_logs(run_dir, sample, train_seed)
    counts = read_cell(logs, sample, train_seed, signature, mode)
    if counts is None:
        env = batch_env(RESOLUTION, train_seed)
        env.update(
            DATA_ROOT=str(data_root), DATASET=DATASET, DATASET_CONFIG_FILE=DATASET_CONFIG,
            OUTPUT_ROOT=str(run_dir / f"sample_seed{sample}"), LR_COOP_ONLY="1",
            LOREAL_ONLY="0", FGVC_FEW_SHOT_SEED=str(sample), COOP_CTX_INIT_MODE=mode or "default",
        )
        run_command(["bash", "scripts/run_lr_base_new.sh"], env)
        counts = read_cell(logs, sample, train_seed, signature, mode)
        if counts is None:
            raise ValueError(f"找不到与本组设置匹配的测试日志 {logs}")
    else:
        print("复用已完成的训练和评估", flush=True)
    if any(pair[1] != prior[1] for pair, prior in zip(counts, reference["counts"])):
        raise ValueError("测试样本数与原始 CoOp 不一致")
    return {
        "sample_seed": sample, "training_seed": train_seed, "counts": counts,
        "source": "crossed", "run": str((run_dir / f"sample_seed{sample}").relative_to(REPO_DIR / "runs")),
    }


def write_bundle(destination, run_dir, signature, records, failures):
    jobs = tuple(product(SEEDS, repeat=2))
    recipe = signature["baseline"]
    summary = [
        "FGVC-Aircraft 96×96 低分辨率 CoOp 种子交叉实验",
        f"已完成 {len(records)}/{len(jobs)} 组，复用 {len(SEEDS)} 组对角线成绩。",
        f"ViT-B/16，{recipe['shots']}-shot，{recipe['epochs']} 轮。",
        "行表示采样种子，列表示训练种子。每个采样种子对应一份原始样本缓存。",
        "均值只在对应行或列完整时计算。表中数值以百分数表示。",
    ]
    scores = {key: rates(record["counts"]) for key, record in records.items()}
    for metric, label in ((2, "H"), (1, "New")):
        values = {key: score[metric] for key, score in scores.items()}
        summary.extend(("", label, "采样/训练 " + " ".join(f"{s:>7}" for s in SEEDS) + "    行均值"))
        for sample in SEEDS:
            row = [values.get((sample, train_seed)) for train_seed in SEEDS]
            cells = [f"{v:7.2f}" if v is not None else "      —" for v in row]
            row_mean = f"{mean(row):8.2f}" if None not in row else "       —"
            summary.append(f"{sample:>9} " + " ".join(cells) + "  " + row_mean)
        columns = [[values.get((s, t)) for s in SEEDS] for t in SEEDS]
        column_means = [f"{mean(col):7.2f}" if None not in col else "      —" for col in columns]
        summary.append("列均值     " + " ".join(column_means))

    for key in jobs:
        if key not in records:
            summary.extend(("", f"待完成 采样 {key[0]} × 训练 {key[1]}", failures.get(key, "尚未运行")))
    table = io.StringIO(newline="")
    writer = csv.writer(table)
    writer.writerow((
        "resolution", "sample_seed", "training_seed", "base_correct", "base_total", "new_correct", "new_total",
        "base_pct", "new_pct", "h_pct", "source", "run",
    ))
    for (sample, train_seed), record in sorted(records.items()):
        pair = record["counts"]
        writer.writerow((
            RESOLUTION, sample, train_seed, *pair[0], *pair[1],
            *(f"{value:.6f}" for value in scores[(sample, train_seed)]), record["source"], record["run"],
        ))
    payload = {"source": signature, "completed": list(records.values())}
    with TemporaryDirectory(dir=destination.parent, prefix=f".{destination.stem}-") as work:
        temporary = Path(work) / destination.name
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("batch_summary.txt", "\n".join(summary) + "\n")
            archive.writestr("scores.csv", table.getvalue().encode("utf-8-sig"))
            archive.writestr("details.json", json.dumps(payload, indent=2))
            for sample, train_seed in jobs:
                if sample == train_seed:
                    continue
                for name in COOP_LOGS:
                    path = cell_logs(run_dir, sample, train_seed) / name
                    if path.is_file():
                        archive.write(path, f"logs/sample_seed{sample}/train_seed{train_seed}/{name}")
        temporary.replace(destination)


def run_grid(data_root, run_dir, signature, diagonal, destination):
    records = diagonal.copy()
    failures = {}
    jobs = [(sample, train_seed) for sample, train_seed in product(SEEDS, repeat=2) if sample != train_seed]
    print(f"复用上一轮 {len(diagonal)} 组对角线结果", flush=True)
    for number, (sample, train_seed) in enumerate(jobs, start=1):
        key = (sample, train_seed)
        print(f"[{number}/{len(jobs)}] 采样种子 {sample}，训练种子 {train_seed}", flush=True)
        try:
            records[key] = run_cell(data_root, run_dir, signature, sample, train_seed, diagonal[(sample, sample)])
        except KeyboardInterrupt:
            failures[key] = "批跑已中断，重跑同一条命令可继续。"
            break
        except (OSError, RuntimeError, ValueError, KeyError, AssertionError):
            failures[key] = traceback.format_exc(limit=7)
            print(f"该组待完成。{failures[key].splitlines()[-1]}", file=sys.stderr)
        write_bundle(destination, run_dir, signature, records, failures)
    write_bundle(destination, run_dir, signature, records, failures)
    print(f"结果包 {destination}\n已完成 {len(records)}/{len(SEEDS) ** 2} 组", flush=True)
    return int(len(records) != len(SEEDS) ** 2)


def few_shot_cache_hashes(data_root, shots):
    cache_dir = data_root / DATASET / "split_fewshot"
    return {
        str(seed): hashlib.sha256((cache_dir / f"shot_{shots}-seed_{seed}.pkl").read_bytes()).hexdigest()
        for seed in SEEDS
    }


def prepare_grid(data_root, baseline_bundle, prior_signature):
    baseline = cached_results(baseline_bundle, prior_signature)
    diagonal = {}
    for seed in SEEDS:
        reference = baseline.get((RESOLUTION, seed))
        if reference is None:
            raise ValueError(f"缺少与当前设置对应的原始 CoOp 结果，seed {seed}，结果包 {baseline_bundle}")
        diagonal[(seed, seed)] = {
            "sample_seed": seed, "training_seed": seed, "counts": reference["counts"][COOP],
            "source": "baseline", "run": reference["run"],
        }
    digest = hashlib.sha256(json.dumps(list(diagonal.values()), sort_keys=True).encode()).hexdigest()
    signature = {
        "protocol": PROTOCOL, "baseline": prior_signature, "diagonal_sha256": digest,
        "few_shot_cache_sha256": few_shot_cache_hashes(data_root, prior_signature["shots"]),
    }
    return signature, diagonal


def prepare_prompt_grid(data_root, baseline_bundle, prior_signature):
    with ZipFile(baseline_bundle) as archive:
        raw_details = archive.read("details.json")
    payload = json.loads(raw_details)
    source = payload["source"]
    caches = few_shot_cache_hashes(data_root, prior_signature["shots"])
    if (source["protocol"] != PROTOCOL or source["baseline"] != prior_signature
            or source["few_shot_cache_sha256"] != caches):
        raise ValueError(f"原种子网格与当前数据、配置或采样缓存不匹配 {baseline_bundle}")

    reference = {}
    expected = set(product(SEEDS, repeat=2))
    for record in payload["completed"]:
        key = (record["sample_seed"], record["training_seed"])
        counts = record["counts"]
        if key not in expected or key in reference or not isinstance(record["run"], str) or len(counts) != 2 or any(
            len(pair) != 2 or not all(type(value) is int for value in pair)
            or not 0 <= pair[0] <= pair[1] or pair[1] == 0 for pair in counts
        ):
            raise ValueError(f"原种子网格有无效或重复的成绩 {key}")
        reference[key] = record
    if set(reference) != expected:
        raise ValueError(f"请使用已完成全部 {len(expected)} 组的原种子网格结果包 {baseline_bundle}")
    signature = {
        "protocol": PROMPT_PROTOCOL, "baseline": prior_signature, "few_shot_cache_sha256": caches,
        "reference_sha256": hashlib.sha256(raw_details).hexdigest(),
        "context_tokens": CONTEXT_TOKENS, "fixed_context_seed": FIXED_CONTEXT_SEED,
        "semantic_context": SEMANTIC_CONTEXT,
    }
    return signature, reference


def write_prompt_bundle(destination, run_dir, signature, records, failures):
    jobs = tuple(product(PROMPT_MODES, SEEDS, SEEDS))
    done = sum(job in records for job in jobs)
    recipe = signature["baseline"]
    summary = [
        "FGVC-Aircraft 96×96 CoOp 提示初始化对照",
        f"已完成 {done}/{len(jobs)} 组新增训练，复用 {len(SEEDS) ** 2} 组原始 CoOp 成绩。",
        f"ViT-B/16，{recipe['shots']}-shot，{recipe['epochs']} 轮，{CONTEXT_TOKENS} 个可训练提示 token。",
        f"fixed_random 使用独立的种子 {FIXED_CONTEXT_SEED}，semantic 用 CLIP 的“{SEMANTIC_CONTEXT}”"
        "词向量替换前几个位置，其余位置沿用 fixed_random。",
        "同一训练种子下，对各采样种子的成绩取平均。样本齐全时才显示均值。",
        "Base、New、H 以百分数表示，Δ 表示相对同一组原始 CoOp 的百分点变化。",
        "",
        "初始化          训练种子    Base     New       H   ΔBase    ΔNew      ΔH",
    ]
    table = io.StringIO(newline="")
    writer = csv.writer(table)
    writer.writerow((
        "mode", "resolution", "sample_seed", "training_seed", "base_correct", "base_total", "new_correct",
        "new_total", "base_pct", "new_pct", "h_pct", "delta_base_pp", "delta_new_pp", "delta_h_pp", "run",
    ))
    completed = []
    for mode, train_seed in product(("default", *PROMPT_MODES), SEEDS):
        rows = []
        for sample in SEEDS:
            job = (mode, sample, train_seed)
            if job not in records:
                continue
            record = records[job]
            pair = record["counts"]
            scores = rates(pair)
            reference = rates(records[("default", sample, train_seed)]["counts"])
            deltas = tuple(value - original for value, original in zip(scores, reference))
            rows.append((*scores, *deltas))
            writer.writerow((mode, RESOLUTION, sample, train_seed, *pair[0], *pair[1],
                             *(f"{value:.6f}" for value in rows[-1]), record["run"]))
            completed.append({**record, "mode": mode})
        label = f"{mode:<18}{train_seed:>2}  "
        if len(rows) == len(SEEDS):
            base, new, h, d_base, d_new, d_h = map(mean, zip(*rows))
            summary.append(f"{label}{base:8.2f}{new:8.2f}{h:8.2f}{d_base:+8.2f}{d_new:+8.2f}{d_h:+8.2f}")
        else:
            summary.append(f"{label}已完成 {len(rows)}/{len(SEEDS)} 组")
    for mode, sample, train_seed in jobs:
        key = (mode, sample, train_seed)
        if key not in records:
            summary.extend(("", f"待完成 {mode}，采样 {sample} × 训练 {train_seed}",
                            failures.get(key, "尚未运行")))
    with TemporaryDirectory(dir=destination.parent, prefix=f".{destination.stem}-") as work:
        temporary = Path(work) / destination.name
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("batch_summary.txt", "\n".join(summary) + "\n")
            archive.writestr("scores.csv", table.getvalue().encode("utf-8-sig"))
            archive.writestr("details.json", json.dumps({"source": signature, "completed": completed}, indent=2))
            for mode, sample, train_seed in jobs:
                for name in COOP_LOGS:
                    path = cell_logs(run_dir / mode, sample, train_seed) / name
                    if path.is_file():
                        archive.write(path, f"logs/{mode}/sample_seed{sample}/train_seed{train_seed}/{name}")
        temporary.replace(destination)


def run_prompt_grid(data_root, run_dir, signature, reference, destination):
    records = {("default", *key): record for key, record in reference.items()}
    failures = {}
    jobs = tuple(product(PROMPT_MODES, SEEDS, SEEDS))
    for number, key in enumerate(jobs, start=1):
        mode, sample, train_seed = key
        print(f"[{number}/{len(jobs)}] {mode}，采样种子 {sample}，训练种子 {train_seed}", flush=True)
        try:
            records[key] = run_cell(data_root, run_dir / mode, signature, sample, train_seed,
                                    reference[(sample, train_seed)], mode)
        except KeyboardInterrupt:
            failures[key] = "批跑已中断，重跑同一条命令可继续。"
            break
        except (OSError, RuntimeError, ValueError, KeyError, AssertionError):
            failures[key] = traceback.format_exc(limit=7)
            print(f"该组待完成。{failures[key].splitlines()[-1]}", file=sys.stderr)
        write_prompt_bundle(destination, run_dir, signature, records, failures)
    write_prompt_bundle(destination, run_dir, signature, records, failures)
    done = len(records) - len(reference)
    print(f"结果包 {destination}\n已完成 {done}/{len(jobs)} 组新增训练", flush=True)
    return int(done != len(jobs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    results = REPO_DIR / "results"
    parser.add_argument("--data-root", type=Path, default=REPO_DIR.parent / "fgvc-data")
    parser.add_argument("--baseline-bundle", type=Path, help="指定已有的对照结果包")
    parser.add_argument("--prompt-init", action="store_true", help="复用原种子网格，批跑两种提示初始化")
    args = parser.parse_args()
    grid_bundle = results / "fgvc-aircraft-96-coop-seed-grid.zip"
    if args.prompt_init:
        prepare, run, slug = prepare_prompt_grid, run_prompt_grid, "prompt-init"
        default_baseline = grid_bundle
        destination = results / "fgvc-aircraft-96-coop-prompt-init.zip"
    else:
        prepare, run, slug = prepare_grid, run_grid, "seed-grid"
        default_baseline = results / "fgvc-aircraft-96-batch.zip"
        destination = grid_bundle
    baseline_bundle = (args.baseline_bundle or default_baseline).expanduser()
    if baseline_bundle.resolve() == destination.resolve():
        parser.exit(2, "请为对照结果包和本轮结果包使用不同的路径。\n")
    data_root = args.data_root.expanduser().resolve()
    results.mkdir(exist_ok=True)
    os.environ["CLIP_MODEL_DIR"] = str(data_root / "weights")
    with (results / ".fgvc-aircraft-96-batch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, "FGVC-Aircraft 批跑正在执行。\n")
        try:
            clip_url = clip._MODELS["ViT-B/16"]
            clip._download(clip_url)
            prepare_aircraft(data_root)
            prior_signature = experiment_signature(data_root, clip_url)
            signature, reference = prepare(data_root, baseline_bundle, prior_signature)
        except (OSError, RuntimeError, ValueError, TypeError, KeyError, AssertionError, BadZipFile, tarfile.TarError) as error:
            parser.exit(2, f"离线数据或基线检查失败 {error}\n")
        fingerprint = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:10]
        run_dir = REPO_DIR / "runs" / f"fgvc-aircraft-res{RESOLUTION}-coop-{slug}-{fingerprint}"
        return run(data_root, run_dir, signature, reference, destination)


if __name__ == "__main__":
    sys.exit(main())
