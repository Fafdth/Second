"""离线批跑 FGVC-Aircraft 96×96 的三个种子和融合对照。"""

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
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from compare_oxfordpets_predictions import LOG_FILES, REPO_DIR, check_alignment, replay_eval, train
from clip import clip
from datasets.fgvc_aircraft import FGVCAircraft
from datasets.oxford_pets import OxfordPets
from export_oxfordpets_results import RESULT_PATTERN
from run_oxfordpets_batch import ATTRIBUTES, EPOCHS, LOG_NAMES, RECIPE, SEEDS, batch_env, rates, run_command
from run_oxfordpets_confidence import (
    CALIBRATED, CONFIDENCE, COOP, EQUAL, LOREAL, METHODS as FUSION_METHODS,
    cached_results, evaluate_fusion, fit_temperatures, paired_scores,
)


DATASET = "fgvc_aircraft"
DATASET_CONFIG = "configs/datasets/fgvc_aircraft.yaml"
ARCHIVE_ROOT = "fgvc-aircraft-2013b"
RESOLUTION = 96
STANDARD_COOP = "CoOp 224->LR"
METHODS = (STANDARD_COOP, *FUSION_METHODS)
SPLIT_FILES = ("variants.txt", *(f"images_variant_{split}.txt" for split in ("train", "val", "test")))
SUMMARY = "lr_base_new_summary.txt"
PROTOCOL = "fgvc-aircraft-2013b-96-base-to-new-v1"


def read_validation(data_root):
    data_dir = data_root / DATASET
    if not (data_dir / "images").is_dir():
        raise FileNotFoundError(f"缺少图片目录 {data_dir / 'images'}")
    for name in SPLIT_FILES:
        if not (data_dir / name).is_file():
            raise FileNotFoundError(f"缺少数据文件 {data_dir / name}")

    cfg = train.get_cfg_default()
    cfg.DATASET.ROOT = str(data_root)
    dataset = FGVCAircraft(cfg)
    labels = {name: label for label, name in dataset.lab2cname.items()}
    official_val = dataset.read_data(labels, "images_variant_val.txt")
    _, items = OxfordPets.subsample_classes(dataset.train_x, official_val, subsample="base")
    paths = {Path(item.impath).resolve() for item in items}
    if not paths or len(paths) != len(items):
        raise ValueError("飞机数据的基类验证集为空或含重复图片")
    if any(Path(item.impath).resolve() in paths for item in (*dataset.train_x, *dataset.test)):
        raise ValueError("飞机数据的基类验证集与训练集或测试集重叠")
    return items


def prepare_aircraft(data_root):
    destination = data_root / DATASET
    if not destination.exists():
        archive_path = data_root / f"{ARCHIVE_ROOT}.tar.gz"
        if not archive_path.is_file():
            raise FileNotFoundError(f"请把 FGVC-Aircraft 数据包放到 {archive_path}")
        print(f"离线解压 {archive_path}", flush=True)
        with TemporaryDirectory(dir=data_root, prefix=".fgvc-aircraft-") as work:
            staging = Path(work)
            with tarfile.open(archive_path, "r:gz") as archive:
                members = (
                    member for member in archive
                    if Path(member.name).parts[:2] == (ARCHIVE_ROOT, "data")
                )
                archive.extractall(staging, members=members, filter="data")
            extracted = staging / ARCHIVE_ROOT / "data"
            if not extracted.is_dir():
                raise ValueError(f"压缩包缺少 {ARCHIVE_ROOT}/data")
            dataset = extracted.rename(staging / DATASET)
            read_validation(staging)
            dataset.rename(destination)
        print(f"飞机数据已解压到 {destination}", flush=True)
    return read_validation(data_root)


def experiment_signature(data_root, clip_url):
    config_files = (DATASET_CONFIG, RECIPE["BASE_CONFIG_FILE"], RECIPE["LOREAL_CONFIG_FILE"])
    return {
        "protocol": PROTOCOL, "dataset": DATASET, "resolution": RESOLUTION,
        "shots": int(RECIPE["SHOTS"]), "epochs": EPOCHS,
        "clip_sha256": clip_url.split("/")[-2],
        "splits": {name: hashlib.sha256((data_root / DATASET / name).read_bytes()).hexdigest()
                   for name in SPLIT_FILES},
        "configs": {name: hashlib.sha256((REPO_DIR / name).read_bytes()).hexdigest()
                    for name in config_files},
        "training_options": {**RECIPE, "DATASET_CONFIG_FILE": DATASET_CONFIG, "attributes": list(ATTRIBUTES)},
    }


def seed_logs(run_dir, seed):
    return run_dir / "logs/CoOp_LOREAL" / DATASET / f"res{RESOLUTION}" / f"seed{seed}"


def read_baselines(log_dir, seed):
    summary = log_dir / SUMMARY
    if not summary.is_file():
        return None
    header = summary.read_text(encoding="utf-8", errors="replace")
    required = {f"dataset={DATASET}", f"seed={seed}", f"resolution={RESOLUTION}", f"shots={RECIPE['SHOTS']}"}
    if "\nOutputs: " not in header or not required <= set(header.splitlines()):
        return None

    counts = []
    for name in LOG_NAMES:
        path = log_dir / name
        if not path.is_file():
            return None
        matches = RESULT_PATTERN.findall(path.read_text(encoding="utf-8", errors="replace"))
        if not matches:
            return None
        total, correct = (int(value.replace(",", "")) for value in matches[-1][:2])
        if total <= 0 or not 0 <= correct <= total:
            return None
        counts.append((correct, total))
    if any(total != counts[i % 2][1] for i, (_, total) in enumerate(counts)):
        return None
    return {method: counts[2 * i:2 * i + 2] for i, method in enumerate((STANDARD_COOP, COOP, LOREAL))}


def evaluate_seed(run_dir, data_root, seed, validation, recorded):
    log_dir = seed_logs(run_dir, seed)
    counts = {method: [] for method in FUSION_METHODS}
    temperatures = None
    diagnostics = {}
    with TemporaryDirectory(prefix="fgvc-aircraft-replay-") as work:
        for index, (split, log_names) in enumerate(LOG_FILES.items()):
            print(f"  回放 {split} 检查点和融合", flush=True)
            coop, loreal = (
                replay_eval(
                    run_dir, log_dir / name, data_root, Path(work), keep_scores=True,
                    calibration_items=validation if split == "Base" else None,
                ) for name in log_names
            )
            check_alignment(split, coop, loreal)
            expected = (seed, RESOLUTION, int(RECIPE["SHOTS"]), split.lower())
            if coop.key[:4] != expected:
                raise ValueError(f"{split} 检查点设置 {coop.key[:4]} 与本组 {expected} 不一致")
            if split == "Base":
                check_alignment("FGVC-Aircraft 基类验证集", coop.calibration, loreal.calibration)
                labels, scores = paired_scores(coop.calibration, loreal.calibration)
                temperatures = fit_temperatures(scores, labels)
            test_counts, diagnostics[split] = evaluate_fusion(coop, loreal, temperatures)
            replay_deltas = {}
            for method, pair in test_counts.items():
                if method in (COOP, LOREAL):
                    original = recorded[method][index]
                    if pair[1] != original[1]:
                        raise ValueError(f"{split} {method} 回放样本数与原日志不一致")
                    replay_deltas[method] = pair[0] - original[0]
                counts[method].append(pair)
            diagnostics[split]["correct_count_delta_from_original_log"] = replay_deltas
    return {
        "resolution": RESOLUTION, "seed": seed, "run": run_dir.name,
        "counts": {STANDARD_COOP: recorded[STANDARD_COOP], **counts},
        "validation_samples": len(validation), "calibration": temperatures,
        "test_diagnostics": diagnostics, "original_stage_counts": recorded,
    }


def write_bundle(destination, run_dir, signature, records, failures):
    summary = [
        "FGVC-Aircraft 96×96 训练和融合批跑", f"已完成 {len(records)}/{len(SEEDS)} 组",
        f"ViT-B/16，{signature['shots']}-shot，{signature['epochs']} 轮。",
        "CoOp 224->LR 在 224×224 训练并在 96×96 测试。CoOp LR->LR 全程使用 96×96。",
        "每个种子通过官方 train 划分训练，用官方 val 划分的基类图片校准温度，在官方 test 划分给分。",
        "三种融合均使用低分辨率 CoOp 和 LOREAL 的同一批测试预测。",
        "Base、New、H 为百分数，H 按种子计算后取均值。± 为种子间的样本标准差。",
    ]
    table = io.StringIO(newline="")
    writer = csv.writer(table)
    writer.writerow((
        "resolution", "seed", "method", "base_correct", "base_total", "new_correct", "new_total",
        "base_pct", "new_pct", "h_pct", "run",
    ))
    if records:
        summary.extend(("", f"每个种子的基类校准图片数 {next(iter(records.values()))['validation_samples']}"))
        for method in METHODS:
            values = [rates(record["counts"][method]) for record in records.values()]
            base, new, h = (
                f"{mean(column):.2f} ± {stdev(column):.2f}" if len(column) > 1 else f"{column[0]:.2f}"
                for column in zip(*values)
            )
            summary.append(f"  {method:<24} Base={base}  New={new}  H={h}")
        for method in (EQUAL, CALIBRATED, CONFIDENCE):
            deltas = [
                tuple(a - b for a, b in zip(rates(rec["counts"][method]), rates(rec["counts"][LOREAL])))
                for rec in records.values()
            ]
            base, new, h = (mean(column) for column in zip(*deltas))
            summary.append(f"  {method} 相对 LOREAL（百分点） Base={base:+.2f}  New={new:+.2f}  H={h:+.2f}")
    for (_, seed), record in sorted(records.items()):
        for method, pair in record["counts"].items():
            writer.writerow((
                RESOLUTION, seed, method, *pair[0], *pair[1],
                *(f"{value:.6f}" for value in rates(pair)), record["run"],
            ))
        for split, details in record["test_diagnostics"].items():
            for method, delta in details["correct_count_delta_from_original_log"].items():
                if delta:
                    summary.append(f"  seed {seed} {split} {method} 回放与日志的正确数差值 {delta:+d}，表中采用回放分数。")
    for seed in SEEDS:
        if (RESOLUTION, seed) not in records:
            summary.extend(("", f"待完成 seed {seed}", failures.get(seed, "尚未运行")))
    payload = {"source": signature, "completed": list(records.values())}
    with TemporaryDirectory(dir=destination.parent, prefix=f".{destination.stem}-") as work:
        temporary = Path(work) / destination.name
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("batch_summary.txt", "\n".join(summary) + "\n")
            archive.writestr("scores.csv", table.getvalue().encode("utf-8-sig"))
            archive.writestr("details.json", json.dumps(payload, ensure_ascii=False, indent=2))
            for seed in SEEDS:
                for name in (SUMMARY, *LOG_NAMES):
                    path = seed_logs(run_dir, seed) / name
                    if path.is_file():
                        archive.write(path, f"logs/seed{seed}/{name}")
        temporary.replace(destination)


def run_batch(data_root, run_dir, validation, signature, destination):
    records = cached_results(destination, signature)
    failures = {}
    train.register_custom_modules()
    for number, seed in enumerate(SEEDS, start=1):
        print(f"[{number}/{len(SEEDS)}] FGVC-Aircraft 96×96 seed {seed}", flush=True)
        key = (RESOLUTION, seed)
        if key in records:
            print("复用已完成的成绩", flush=True)
            continue
        try:
            logs = seed_logs(run_dir, seed)
            recorded = read_baselines(logs, seed)
            if recorded is None:
                env = batch_env(RESOLUTION, seed)
                env.update(
                    DATA_ROOT=str(data_root), DATASET=DATASET, DATASET_CONFIG_FILE=DATASET_CONFIG,
                    OUTPUT_ROOT=str(run_dir),
                )
                run_command(["bash", "scripts/run_lr_base_new.sh"], env)
                recorded = read_baselines(logs, seed)
                if recorded is None:
                    raise ValueError(f"缺少这一组的完整阶段日志 {logs}")
            else:
                print("复用已完成的训练和阶段评估", flush=True)
            records[key] = evaluate_seed(run_dir, data_root, seed, validation, recorded)
        except KeyboardInterrupt:
            failures[seed] = "批跑已中断，重跑同一条命令可继续。"
            break
        except (OSError, RuntimeError, ValueError, KeyError, AssertionError):
            failures[seed] = traceback.format_exc(limit=7)
            print(f"该组待完成，详情会写入结果包。{failures[seed].splitlines()[-1]}", file=sys.stderr)
        write_bundle(destination, run_dir, signature, records, failures)
    write_bundle(destination, run_dir, signature, records, failures)
    print(f"结果包 {destination}\n已完成 {len(records)}/{len(SEEDS)} 组", flush=True)
    return int(len(records) != len(SEEDS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=REPO_DIR.parent / "fgvc-data")
    args = parser.parse_args()
    data_root = args.data_root.expanduser().resolve()
    results = REPO_DIR / "results"
    results.mkdir(exist_ok=True)
    os.environ["CLIP_MODEL_DIR"] = str(data_root / "weights")
    with (results / ".fgvc-aircraft-96-batch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, "FGVC-Aircraft 批跑正在执行。\n")
        try:
            clip_url = clip._MODELS["ViT-B/16"]
            weight = clip._download(clip_url)
            print(f"本地 CLIP 权重已核对 {weight}", flush=True)
            validation = prepare_aircraft(data_root)
            signature = experiment_signature(data_root, clip_url)
        except (OSError, RuntimeError, ValueError, KeyError, AssertionError, tarfile.TarError) as error:
            parser.exit(2, f"本地数据检查失败 {error}\n")
        fingerprint = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:10]
        run_dir = REPO_DIR / "runs" / f"fgvc-aircraft-res{RESOLUTION}-{fingerprint}"
        print(f"基类校准图片 {len(validation)} 张，运行目录 {run_dir}", flush=True)
        return run_batch(data_root, run_dir, validation, signature, results / "fgvc-aircraft-96-batch.zip")


if __name__ == "__main__":
    sys.exit(main())
