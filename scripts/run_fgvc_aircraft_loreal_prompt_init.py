"""离线验证 CoOp 提示初始化对 FGVC-Aircraft 96×96 LOREAL 的影响。"""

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

from export_oxfordpets_results import RESULT_PATTERN
from run_fgvc_aircraft_batch import (
    COOP, DATASET, DATASET_CONFIG, LOREAL, REPO_DIR, RESOLUTION, SEEDS, clip,
    experiment_signature, prepare_aircraft, read_baselines, seed_logs,
)
from run_fgvc_aircraft_geometry import LOREAL_LOGS, load_reference
from run_fgvc_aircraft_seed_grid import CONTEXT_TOKENS, PROMPT_MODES, PROMPT_PROTOCOL, few_shot_cache_hashes
from run_oxfordpets_batch import CONFIG, MODEL_STAGES, batch_env, rates, run_command


PROTOCOL = "fgvc-aircraft-96-loreal-prompt-init-v1"
MODES = ("default", *PROMPT_MODES)
RUNS = REPO_DIR / "runs"


def fingerprint(signature):
    return hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:10]


def stage_dir(run_dir, seed, index):
    root = run_dir / "output/CoOp_LOREAL/base2new/train_base" / DATASET / f"CoOp_LOREAL_{MODEL_STAGES[index]}"
    if index != 0:
        root /= str(RESOLUTION)
    return root / CONFIG / f"seed{seed}"


def checkpoint_hash(directory, epoch):
    path = directory / "prompt_learner" / f"model.pth.tar-{epoch}"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_original(baseline_bundle, signature):
    if baseline_bundle.is_file():
        return load_reference(baseline_bundle, signature)

    run = RUNS / f"fgvc-aircraft-res{RESOLUTION}-{fingerprint(signature)}"
    reference = {}
    for seed in SEEDS:
        logs = seed_logs(run, seed)
        record = read_baselines(logs, seed)
        if record is None:
            raise FileNotFoundError(f"需要原始 LOREAL 结果包 {baseline_bundle} 或完整日志 {logs}")
        reference[seed] = {method: [list(pair) for pair in record[method]] for method in (LOREAL, COOP)}
    digest = hashlib.sha256(json.dumps(reference, sort_keys=True).encode()).hexdigest()
    return run, reference, digest


def prepare_sources(data_root, baseline_bundle, prompt_bundle, baseline):
    baseline_run, reference, baseline_digest = read_original(baseline_bundle, baseline)
    if set(reference) != set(SEEDS):
        raise ValueError(f"原始 LOREAL 对照需要完整的种子 {SEEDS}")

    with ZipFile(prompt_bundle) as archive:
        raw_prompt = archive.read("details.json")
    payload = json.loads(raw_prompt)
    prompt = payload["source"]
    caches = few_shot_cache_hashes(data_root, baseline["shots"])
    if (prompt["protocol"] != PROMPT_PROTOCOL or prompt["baseline"] != baseline
            or prompt["few_shot_cache_sha256"] != caches or prompt["context_tokens"] != CONTEXT_TOKENS):
        raise ValueError(f"提示初始化结果包与当前划分、配置或采样缓存不一致 {prompt_bundle}")

    prompt_run = f"fgvc-aircraft-res{RESOLUTION}-coop-prompt-init-{fingerprint(prompt)}"
    rows = [row for row in payload["completed"] if row["sample_seed"] == row["training_seed"]]
    inputs = {(row["mode"], row["training_seed"]): row for row in rows}
    if len(rows) != len(inputs) or set(inputs) != set(product(MODES, SEEDS)):
        raise ValueError(f"提示初始化结果包缺少完整的同种子配对 {prompt_bundle}")

    teacher_hashes = {}
    student_hashes = {mode: {} for mode in PROMPT_MODES}
    epoch = baseline["epochs"]
    for seed in SEEDS:
        teacher_hashes[str(seed)] = checkpoint_hash(stage_dir(baseline_run, seed, 0), epoch)
        original = inputs["default", seed]
        if original["run"] != baseline_run.name or original["counts"] != reference[seed][COOP]:
            raise ValueError(f"种子 {seed} 的原始 CoOp 记录不一致")
        totals = [total for _, total in reference[seed][LOREAL]]
        for mode in PROMPT_MODES:
            record = inputs[mode, seed]
            expected = f"{prompt_run}/{mode}/sample_seed{seed}"
            if record["run"] != expected or [total for _, total in record["counts"]] != totals:
                raise ValueError(f"{mode} 种子 {seed} 的检查点目录或测试样本数不匹配")
            directory = stage_dir(RUNS / expected, seed, 1)
            student_hashes[mode][str(seed)] = checkpoint_hash(directory, epoch)

    signature = {
        "protocol": PROTOCOL, "baseline": baseline, "few_shot_cache_sha256": caches,
        "baseline_run": baseline_run.name, "baseline_reference_sha256": baseline_digest,
        "prompt_details_sha256": hashlib.sha256(raw_prompt).hexdigest(),
        "teacher_checkpoint_sha256": teacher_hashes, "student_checkpoint_sha256": student_hashes,
    }
    return signature, baseline_run, reference, inputs


def read_counts(run_dir, teacher_run, student_run, seed, recipe):
    counts = []
    log_dir = seed_logs(run_dir, seed)
    cache = f"shot_{recipe['shots']}-seed_{seed}.pkl"
    for index, name in enumerate(LOREAL_LOGS):
        path = log_dir / name
        if not path.is_file():
            return None
        log = path.read_text(encoding="utf-8", errors="replace")
        args, _, config = log.partition("** Config **\n************\n")
        settings = set(config.split("\nCollecting env info ...", 1)[0].splitlines())
        expected = {
            "  NAME: FGVCAircraft", "  NAME: CoOp_LOREAL", "    NAME: ViT-B/16", f"SEED: {seed}",
            f"  TOSIZE: {RESOLUTION}", f"  OSIZE: {(RESOLUTION, 224)[index]}", f"  STAGE: {index + 3}",
            f"  MAX_EPOCH: {recipe['epochs']}", f"  NUM_SHOTS: {recipe['shots']}",
            f"  SUBSAMPLE_CLASSES: {('base', 'new')[index]}", "  SHARED_GEOMETRY: False",
            f"  STAGE1_DIR: {stage_dir(teacher_run, seed, 0)}", f"  STAGE2_DIR: {stage_dir(student_run, seed, 1)}",
        }
        matches = RESULT_PATTERN.findall(log)
        loaded_cache = any(
            line.startswith("Loading preprocessed few-shot data from ") and line.endswith(f"/{cache}")
            for line in log.splitlines()
        )
        if not matches or not expected <= settings or not loaded_cache:
            return None
        if index == 1 and not {
            f"load_epoch: {recipe['epochs']}", f"model_dir: {stage_dir(run_dir, seed, 2)}",
        } <= set(args.splitlines()):
            return None
        total, correct = (int(value.replace(",", "")) for value in matches[-1][:2])
        if total <= 0 or not 0 <= correct <= total:
            return None
        counts.append((correct, total))
    return counts


def write_bundle(destination, run_dir, signature, records, failures):
    jobs = tuple(product(PROMPT_MODES, SEEDS))
    done = len(records) - len(SEEDS)
    recipe = signature["baseline"]
    summary = [
        "FGVC-Aircraft 96×96 LOREAL 提示初始化对照",
        f"已完成 {done}/{len(jobs)} 组新增 LOREAL 训练，复用 {len(SEEDS)} 组原始成绩。",
        f"ViT-B/16，{recipe['shots']}-shot，{recipe['epochs']} 轮。采样和训练均使用同一个 seed。",
        "两种新增设置沿用各自种子的 224×224 CoOp 教师，分别加载固定随机和语义初值训练出的 96×96 CoOp 权重。",
        "Base、New、H 为百分数，ΔH 为相对同种子原始 LOREAL 的百分点变化。",
        "",
        "低分辨率 CoOp 初值   seed    Base     New       H      ΔH   CoOp H",
    ]
    table = io.StringIO(newline="")
    writer = csv.writer(table)
    writer.writerow((
        "mode", "resolution", "seed", "base_correct", "base_total", "new_correct", "new_total",
        "base_pct", "new_pct", "h_pct", "delta_base_pp", "delta_new_pp", "delta_h_pp", "input_coop_h_pct", "run",
    ))
    for mode in MODES:
        rows = []
        for seed in SEEDS:
            if (mode, seed) not in records:
                continue
            record = records[mode, seed]
            scores = rates(record["counts"])
            base, new, h = scores
            original = rates(records["default", seed]["counts"])
            deltas = tuple(a - b for a, b in zip(scores, original))
            delta_h = deltas[2]
            coop_h = rates(record["input_coop_counts"])[2]
            rows.append((*scores, *deltas, coop_h))
            summary.append(f"{mode:<22}{seed:>3}{base:8.2f}{new:8.2f}{h:8.2f}{delta_h:+8.2f}{coop_h:8.2f}")
            writer.writerow((
                mode, RESOLUTION, seed, *record["counts"][0], *record["counts"][1],
                *(f"{value:.6f}" for value in rows[-1]), record["run"],
            ))
        if len(rows) == len(SEEDS):
            base, new, h, _, _, delta_h, coop_h = map(mean, zip(*rows))
            summary.append(f"{mode:<20} 均值 {base:8.2f}{new:8.2f}{h:8.2f}{delta_h:+8.2f}{coop_h:8.2f}")
    for mode, seed in jobs:
        if (mode, seed) not in records:
            summary.extend(("", f"待完成 {mode} seed {seed}", failures.get((mode, seed), "尚未运行")))

    with TemporaryDirectory(dir=destination.parent, prefix=f".{destination.stem}-") as work:
        temporary = Path(work) / destination.name
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("batch_summary.txt", "\n".join(summary) + "\n")
            archive.writestr("scores.csv", table.getvalue().encode("utf-8-sig"))
            archive.writestr("details.json", json.dumps({"source": signature, "completed": list(records.values())}, indent=2))
            for mode, seed in jobs:
                for name in LOREAL_LOGS:
                    path = seed_logs(run_dir / mode, seed) / name
                    if path.is_file():
                        archive.write(path, f"logs/{mode}/seed{seed}/{name}")
        temporary.replace(destination)


def run_batch(data_root, run_dir, signature, baseline_run, reference, inputs, destination):
    records = {("default", seed): {
        "mode": "default", "seed": seed, "run": baseline_run.name,
        "counts": reference[seed][LOREAL], "input_coop_counts": inputs["default", seed]["counts"],
    } for seed in SEEDS}
    failures = {}
    jobs = tuple(product(PROMPT_MODES, SEEDS))
    recipe = signature["baseline"]
    for number, key in enumerate(jobs, start=1):
        mode, seed = key
        print(f"[{number}/{len(jobs)}] LOREAL，{mode}，seed {seed}", flush=True)
        try:
            target = run_dir / mode
            student_run = RUNS / inputs[key]["run"]
            counts = read_counts(target, baseline_run, student_run, seed, recipe)
            if counts is None:
                env = batch_env(RESOLUTION, seed)
                env.update(
                    DATA_ROOT=str(data_root), DATASET=DATASET, DATASET_CONFIG_FILE=DATASET_CONFIG,
                    OUTPUT_ROOT=str(target), LOREAL_ONLY="1", LR_COOP_ONLY="0", LOREAL_SHARED_GEOMETRY="False",
                    LOREAL_BASELINE_RUN_DIR=str(baseline_run), LOREAL_STAGE2_RUN_DIR=str(student_run),
                )
                run_command(["bash", "scripts/run_lr_base_new.sh"], env)
                counts = read_counts(target, baseline_run, student_run, seed, recipe)
                if counts is None:
                    raise ValueError(f"缺少与本组检查点和设置匹配的 LOREAL 日志 {seed_logs(target, seed)}")
            else:
                print("复用已完成的训练和评估", flush=True)
            if [total for _, total in counts] != [total for _, total in reference[seed][LOREAL]]:
                raise ValueError("测试样本数与原始 LOREAL 不一致")
            records[key] = {
                "mode": mode, "seed": seed, "run": str(target.relative_to(RUNS)), "counts": counts,
                "input_coop_counts": inputs[key]["counts"], "input_coop_run": inputs[key]["run"],
            }
        except KeyboardInterrupt:
            failures[key] = "批跑已中断，重跑同一条命令可继续。"
            break
        except (OSError, RuntimeError, ValueError, AssertionError):
            failures[key] = traceback.format_exc(limit=7)
            print(f"该组待完成。{failures[key].splitlines()[-1]}", file=sys.stderr)
        write_bundle(destination, run_dir, signature, records, failures)
    write_bundle(destination, run_dir, signature, records, failures)
    done = len(records) - len(SEEDS)
    print(f"结果包 {destination}\n已完成 {done}/{len(jobs)} 组新增 LOREAL 训练", flush=True)
    return int(done != len(jobs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    results = REPO_DIR / "results"
    parser.add_argument("--data-root", type=Path, default=REPO_DIR.parent / "fgvc-data")
    parser.add_argument("--baseline-bundle", type=Path, default=results / "fgvc-aircraft-96-batch.zip")
    parser.add_argument("--prompt-bundle", type=Path, default=results / "fgvc-aircraft-96-coop-prompt-init.zip")
    args = parser.parse_args()
    data_root = args.data_root.expanduser().resolve()
    baseline_bundle, prompt_bundle = args.baseline_bundle.expanduser(), args.prompt_bundle.expanduser()
    destination = results / "fgvc-aircraft-96-loreal-prompt-init.zip"
    if destination.resolve() in (baseline_bundle.resolve(), prompt_bundle.resolve()):
        parser.exit(2, "请为对照结果包和本轮结果包使用不同的路径。\n")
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
            baseline = experiment_signature(data_root, clip_url)
            signature, baseline_run, reference, inputs = prepare_sources(data_root, baseline_bundle, prompt_bundle, baseline)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, BadZipFile, tarfile.TarError) as error:
            parser.exit(2, f"离线数据或检查点核对失败 {error}\n")
        run_dir = RUNS / f"fgvc-aircraft-res{RESOLUTION}-loreal-prompt-init-{fingerprint(signature)}"
        print(f"已核对本地数据及两阶段 CoOp 检查点\n本轮输出目录 {run_dir}", flush=True)
        return run_batch(data_root, run_dir, signature, baseline_run, reference, inputs, destination)


if __name__ == "__main__":
    sys.exit(main())
