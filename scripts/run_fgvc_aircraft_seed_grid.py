"""离线交叉测试 FGVC-Aircraft 96×96 CoOp 的采样种子和训练种子。"""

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


COOP_LOGS = tuple(name for _, name in EVAL_LOGS[:2])
PROTOCOL = "fgvc-aircraft-96-coop-crossed-seeds-v1"


def cell_logs(run_dir, sample_seed, train_seed):
    return seed_logs(run_dir / f"sample_seed{sample_seed}", train_seed)


def read_cell(log_dir, sample_seed, train_seed, signature):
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
            logs = cell_logs(run_dir, sample, train_seed)
            counts = read_cell(logs, sample, train_seed, signature)
            if counts is None:
                env = batch_env(RESOLUTION, train_seed)
                env.update(
                    DATA_ROOT=str(data_root), DATASET=DATASET, DATASET_CONFIG_FILE=DATASET_CONFIG,
                    OUTPUT_ROOT=str(run_dir / f"sample_seed{sample}"), LR_COOP_ONLY="1",
                    LOREAL_ONLY="0", FGVC_FEW_SHOT_SEED=str(sample),
                )
                run_command(["bash", "scripts/run_lr_base_new.sh"], env)
                counts = read_cell(logs, sample, train_seed, signature)
                if counts is None:
                    raise ValueError(f"找不到种子和设置匹配的测试日志 {logs}")
            else:
                print("复用已完成的训练和评估", flush=True)
            reference = diagonal[(sample, sample)]["counts"]
            if any(pair[1] != prior[1] for pair, prior in zip(counts, reference)):
                raise ValueError("测试样本数与原始 CoOp 不一致")
            records[key] = {
                "sample_seed": sample, "training_seed": train_seed, "counts": counts,
                "source": "crossed", "run": f"{run_dir.name}/sample_seed{sample}",
            }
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


def prepare_grid(data_root, baseline_bundle, prior_signature):
    baseline = cached_results(baseline_bundle, prior_signature)
    diagonal = {}
    caches = {}
    for seed in SEEDS:
        reference = baseline.get((RESOLUTION, seed))
        if reference is None:
            raise ValueError(f"缺少与当前设置对应的原始 CoOp 结果，seed {seed}，结果包 {baseline_bundle}")
        diagonal[(seed, seed)] = {
            "sample_seed": seed, "training_seed": seed, "counts": reference["counts"][COOP],
            "source": "baseline", "run": reference["run"],
        }
        cache = data_root / DATASET / "split_fewshot" / f"shot_{prior_signature['shots']}-seed_{seed}.pkl"
        caches[str(seed)] = hashlib.sha256(cache.read_bytes()).hexdigest()
    digest = hashlib.sha256(json.dumps(list(diagonal.values()), sort_keys=True).encode()).hexdigest()
    signature = {
        "protocol": PROTOCOL, "baseline": prior_signature, "diagonal_sha256": digest,
        "few_shot_cache_sha256": caches,
    }
    return signature, diagonal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    results = REPO_DIR / "results"
    parser.add_argument("--data-root", type=Path, default=REPO_DIR.parent / "fgvc-data")
    parser.add_argument("--baseline-bundle", type=Path, default=results / "fgvc-aircraft-96-batch.zip")
    args = parser.parse_args()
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
            signature, diagonal = prepare_grid(data_root, args.baseline_bundle.expanduser(), prior_signature)
        except (OSError, RuntimeError, ValueError, KeyError, AssertionError, BadZipFile, tarfile.TarError) as error:
            parser.exit(2, f"离线数据或基线检查失败 {error}\n")
        fingerprint = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:10]
        run_dir = REPO_DIR / "runs" / f"fgvc-aircraft-res{RESOLUTION}-coop-seed-grid-{fingerprint}"
        destination = results / "fgvc-aircraft-96-coop-seed-grid.zip"
        return run_grid(data_root, run_dir, signature, diagonal, destination)


if __name__ == "__main__":
    sys.exit(main())
