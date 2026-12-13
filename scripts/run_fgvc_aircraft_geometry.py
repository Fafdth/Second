"""复用 FGVC-Aircraft 的 CoOp 检查点，离线比较两种裁剪方式。"""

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
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

from export_oxfordpets_results import RESULT_PATTERN
from run_fgvc_aircraft_batch import (
    COOP, DATASET, DATASET_CONFIG, LOREAL, REPO_DIR, RESOLUTION, SEEDS, SUMMARY,
    clip, experiment_signature, prepare_aircraft, seed_logs,
)
from run_oxfordpets_batch import batch_env, rates, run_command
from run_oxfordpets_confidence import cached_results


SHARED = "LOREAL shared geometry"
METHODS = (COOP, LOREAL, SHARED)
LOREAL_LOGS = ("loreal_lr_base_stage3.log", "loreal_lr_new_stage4.log")
PROTOCOL = "fgvc-aircraft-96-shared-geometry-v1"


def load_reference(path, signature):
    with ZipFile(path) as archive:
        raw = archive.read("details.json")
    payload = json.loads(raw)
    if payload["source"] != signature:
        raise ValueError("上一轮结果包的划分、配置或权重与当前实验不一致")
    baseline_hash = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:10]
    baseline_run = REPO_DIR / "runs" / f"fgvc-aircraft-res{RESOLUTION}-{baseline_hash}"
    reference = {}
    for record in payload["completed"]:
        seed = record["seed"]
        if seed in reference or record["run"] != baseline_run.name or record["resolution"] != RESOLUTION:
            raise ValueError(f"上一轮 seed {seed} 的运行记录不一致")
        reference[seed] = {method: record["counts"][method] for method in (COOP, LOREAL)}
    if not baseline_run.is_dir():
        raise FileNotFoundError(f"找不到上一轮的检查点目录 {baseline_run}")
    return baseline_run, reference, hashlib.sha256(raw).hexdigest()


def read_shared_counts(log_dir, seed, signature):
    summary = log_dir / SUMMARY
    if not summary.is_file():
        return None
    header = summary.read_text(encoding="utf-8", errors="replace")
    if "\nOutputs: " not in header or "loreal_shared_geometry=True" not in header.splitlines():
        return None
    counts = []
    for index, name in enumerate(LOREAL_LOGS):
        path = log_dir / name
        if not path.is_file():
            return None
        log = path.read_text(encoding="utf-8", errors="replace")
        _, _, config = log.partition("** Config **\n************\n")
        settings = set(config.split("\nCollecting env info ...", 1)[0].splitlines())
        expected = {
            "  NAME: FGVCAircraft", "    NAME: ViT-B/16", f"  MAX_EPOCH: {signature['epochs']}",
            f"  NUM_SHOTS: {signature['shots']}", f"  TOSIZE: {RESOLUTION}", f"SEED: {seed}",
            f"  SUBSAMPLE_CLASSES: {('base', 'new')[index]}",
        }
        if index == 0:
            expected.add("  SHARED_GEOMETRY: True")
        matches = RESULT_PATTERN.findall(log)
        if not matches or not expected <= settings:
            return None
        total, correct = (int(value.replace(",", "")) for value in matches[-1][:2])
        if total <= 0 or not 0 <= correct <= total:
            return None
        counts.append((correct, total))
    return counts


def write_bundle(destination, run_dir, signature, records, failures):
    summary = [
        "FGVC-Aircraft 96×96 共享裁剪与翻转对照", f"已完成 {len(records)}/{len(SEEDS)} 组",
        f"ViT-B/16，{signature['shots']}-shot，{signature['epochs']} 轮。",
        "原始 LOREAL 的两路分别随机裁剪和翻转。共享组对两路使用同一组裁剪坐标和翻转决定。",
        "每个种子复用原有的两份 CoOp 权重，只重训第三阶段，在同一官方测试划分评估。",
        "Base、New、H 为百分数，H 先在每个种子内计算。± 为种子间的样本标准差。",
    ]
    table = io.StringIO(newline="")
    writer = csv.writer(table)
    writer.writerow((
        "resolution", "seed", "method", "base_correct", "base_total", "new_correct", "new_total",
        "base_pct", "new_pct", "h_pct", "run",
    ))
    if records:
        summary.append("")
        for method in METHODS:
            columns = zip(*(rates(record["counts"][method]) for record in records.values()))
            base, new, h = (
                f"{mean(column):.2f} ± {stdev(column):.2f}" if len(column) > 1 else f"{column[0]:.2f}"
                for column in columns
            )
            summary.append(f"  {method:<24} Base={base}  New={new}  H={h}")
        for control in (LOREAL, COOP):
            differences = [
                tuple(a - b for a, b in zip(rates(record["counts"][SHARED]), rates(record["counts"][control])))
                for _, record in sorted(records.items())
            ]
            base, new, h = (mean(column) for column in zip(*differences))
            wins = sum(row[2] > 0 for row in differences)
            summary.append(
                f"  共享裁剪相对 {control}（百分点） Base={base:+.2f} New={new:+.2f} H={h:+.2f}，"
                f"H 提升 {wins}/{len(records)} 个种子"
            )

    for (_, seed), record in sorted(records.items()):
        for method, pair in record["counts"].items():
            source = record["run"] if method == SHARED else signature["baseline_run"]
            writer.writerow((
                RESOLUTION, seed, method, *pair[0], *pair[1],
                *(f"{value:.6f}" for value in rates(pair)), source,
            ))
    for seed in SEEDS:
        if (RESOLUTION, seed) not in records:
            summary.extend(("", f"待完成 seed {seed}", failures.get(seed, "尚未运行")))

    with TemporaryDirectory(dir=destination.parent, prefix=f".{destination.stem}-") as work:
        temporary = Path(work) / destination.name
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("batch_summary.txt", "\n".join(summary) + "\n")
            archive.writestr("scores.csv", table.getvalue().encode("utf-8-sig"))
            archive.writestr("details.json", json.dumps({"source": signature, "completed": list(records.values())}, indent=2))
            for seed in SEEDS:
                for name in (SUMMARY, *LOREAL_LOGS):
                    path = seed_logs(run_dir, seed) / name
                    if path.is_file():
                        archive.write(path, f"logs/seed{seed}/{name}")
        temporary.replace(destination)


def run_batch(data_root, run_dir, baseline_run, reference, signature, destination):
    records = cached_results(destination, signature)
    failures = {}
    for number, seed in enumerate(SEEDS, start=1):
        print(f"[{number}/{len(SEEDS)}] FGVC-Aircraft 共享裁剪 seed {seed}", flush=True)
        key = (RESOLUTION, seed)
        if key in records:
            print("复用已完成的成绩", flush=True)
            continue
        try:
            if seed not in reference:
                raise ValueError(f"上一轮结果包缺少 seed {seed}")
            logs = seed_logs(run_dir, seed)
            shared = read_shared_counts(logs, seed, signature)
            if shared is None:
                env = batch_env(RESOLUTION, seed)
                env.update(
                    DATA_ROOT=str(data_root), DATASET=DATASET, DATASET_CONFIG_FILE=DATASET_CONFIG,
                    OUTPUT_ROOT=str(run_dir), LOREAL_BASELINE_RUN_DIR=str(baseline_run),
                    LOREAL_ONLY="1", LOREAL_SHARED_GEOMETRY="True",
                )
                run_command(["bash", "scripts/run_lr_base_new.sh"], env)
                shared = read_shared_counts(logs, seed, signature)
                if shared is None:
                    raise ValueError(f"缺少有效的共享裁剪训练和评估日志 {logs}")
            for method in (LOREAL, COOP):
                if [total for _, total in shared] != [total for _, total in reference[seed][method]]:
                    raise ValueError(f"seed {seed} 与上一轮 {method} 的测试样本数不一致")
            records[key] = {
                "resolution": RESOLUTION, "seed": seed, "run": run_dir.name,
                "counts": {**reference[seed], SHARED: shared},
            }
        except KeyboardInterrupt:
            failures[seed] = "批跑已中断，重跑同一条命令可继续。"
            break
        except (OSError, RuntimeError, ValueError, KeyError, AssertionError):
            failures[seed] = traceback.format_exc(limit=7)
            print(f"待完成 seed {seed}，详情会写入结果包。{failures[seed].splitlines()[-1]}", file=sys.stderr)
        write_bundle(destination, run_dir, signature, records, failures)
    write_bundle(destination, run_dir, signature, records, failures)
    print(f"结果包 {destination}\n已完成 {len(records)}/{len(SEEDS)} 组", flush=True)
    return int(len(records) != len(SEEDS))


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
            weight = clip._download(clip_url)
            prepare_aircraft(data_root)
            previous_signature = experiment_signature(data_root, clip_url)
            baseline_run, reference, digest = load_reference(args.baseline_bundle.expanduser(), previous_signature)
        except (OSError, RuntimeError, ValueError, KeyError, AssertionError, BadZipFile, tarfile.TarError) as error:
            parser.exit(2, f"离线数据或基线检查失败 {error}\n")
        signature = {
            **previous_signature, "protocol": PROTOCOL,
            "baseline_run": baseline_run.name, "baseline_details_sha256": digest,
        }
        fingerprint = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:10]
        run_dir = REPO_DIR / "runs" / f"fgvc-aircraft-res{RESOLUTION}-shared-geometry-{fingerprint}"
        destination = results / "fgvc-aircraft-96-shared-geometry.zip"
        print(f"本地 CLIP 权重 {weight}\nCoOp 检查点目录 {baseline_run}\n本轮输出目录 {run_dir}", flush=True)
        return run_batch(data_root, run_dir, baseline_run, reference, signature, destination)


if __name__ == "__main__":
    sys.exit(main())
