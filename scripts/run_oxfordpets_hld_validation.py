"""用 OxfordPets 96×96 复验去掉 HLD 后的全类别融合。"""

import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
import sys
import traceback
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from compare_oxfordpets_predictions import LOG_FILES, check_alignment, replay_eval, train
from clip import clip
from datasets.oxford_pets import OxfordPets
from export_oxfordpets_results import REPO_DIR, RESULT_PATTERN
from run_fgvc_aircraft_rerank import WEIGHTS, calibrate, check_reference, mix_predictions
from run_oxfordpets_batch import (
    ATTRIBUTES, CONFIG, EPOCHS, LOG_NAMES, MODEL_STAGES, RECIPE, SEEDS, Trial, batch_env,
    matching_results, rates, run_command,
)
from run_oxfordpets_confidence import COOP, LOREAL, cached_results, paired_scores, read_calibration_items
from trainers.coop import FIXED_CONTEXT_SEED, SEMANTIC_CONTEXT


RESOLUTION = 96
FIXED_WEIGHT = 0.25
HLD_WEIGHTS = {"full": 1.0, "no_hld": 0.0}
METHODS = ("semantic CoOp", *(f"{mode} {kind}" for mode in HLD_WEIGHTS for kind in ("LOREAL", "mix_025", "mix_val")))
PROTOCOL = "oxfordpets-96-hld-validation-v1"
LOREAL_LOGS = tuple(files[1] for files in LOG_FILES.values())


def setup_inputs(data_root):
    dataset = data_root / "oxford_pets"
    if not (dataset / "images").is_dir():
        raise FileNotFoundError(f"缺少本地图片目录 {dataset / 'images'}")
    split = dataset / "split_zhou_OxfordPets.json"
    validation = read_calibration_items(split)
    clip_url = clip._MODELS["ViT-B/16"]
    os.environ["CLIP_MODEL_DIR"] = str(data_root / "weights")
    clip._download(clip_url)

    cfg = train.get_cfg_default()
    cfg.DATASET.ROOT = str(data_root)
    cfg.DATASET.NUM_SHOTS = int(RECIPE["SHOTS"])
    caches = {}
    for seed in SEEDS:
        path = dataset / "split_fewshot" / f"shot_{cfg.DATASET.NUM_SHOTS}-seed_{seed}.pkl"
        if not path.is_file():
            cfg.SEED = seed
            train.set_random_seed(seed)
            OxfordPets(cfg)
        caches[str(seed)] = hashlib.sha256(path.read_bytes()).hexdigest()
    configs = (RECIPE["DATASET_CONFIG_FILE"], RECIPE["BASE_CONFIG_FILE"], RECIPE["LOREAL_CONFIG_FILE"])
    config_hashes = {name: hashlib.sha256((REPO_DIR / name).read_bytes()).hexdigest() for name in configs}
    signature = {
        "protocol": PROTOCOL, "resolution": RESOLUTION, "epochs": EPOCHS, "shots": cfg.DATASET.NUM_SHOTS,
        "clip_sha256": clip_url.split("/")[-2], "split_sha256": hashlib.sha256(split.read_bytes()).hexdigest(),
        "few_shot_cache_sha256": caches, "configs": config_hashes,
        "training_options": {**RECIPE, "attributes": list(ATTRIBUTES)}, "hld_weights": HLD_WEIGHTS,
        "fixed_weight": FIXED_WEIGHT, "weight_grid": list(WEIGHTS),
        "context": {"mode": "semantic", "prefix": SEMANTIC_CONTEXT, "fixed_seed": FIXED_CONTEXT_SEED},
    }
    return signature, validation


def logs_for(run_dir, seed):
    return run_dir / "logs/CoOp_LOREAL/oxford_pets" / f"res{RESOLUTION}" / f"seed{seed}"


def loreal_counts(run_dir, source_run, seed, recipe, hld):
    counts = []
    source = source_run / "output/CoOp_LOREAL/base2new/train_base/oxford_pets"
    stage1 = source / f"CoOp_LOREAL_{MODEL_STAGES[0]}" / CONFIG / f"seed{seed}"
    stage2 = source / f"CoOp_LOREAL_{MODEL_STAGES[1]}" / str(RESOLUTION) / CONFIG / f"seed{seed}"
    stage3 = (run_dir / "output/CoOp_LOREAL/base2new/train_base/oxford_pets"
              / f"CoOp_LOREAL_{MODEL_STAGES[2]}" / str(RESOLUTION) / CONFIG / f"seed{seed}")
    epoch = recipe["epochs"]
    if not all((stage3 / learner / f"model.pth.tar-{epoch}").is_file() for learner in ("prompt_learner", "prompt_learner2")):
        return None
    for index, name in enumerate(LOREAL_LOGS):
        path = logs_for(run_dir, seed) / name
        if not path.is_file():
            return None
        log = path.read_text(encoding="utf-8", errors="replace")
        args, _, config = log.partition("** Config **\n************\n")
        expected = {
            "  NAME: OxfordPets", "  NAME: CoOp_LOREAL", f"SEED: {seed}", f"  TOSIZE: {RESOLUTION}",
            f"  NUM_SHOTS: {recipe['shots']}", f"  MAX_EPOCH: {epoch}", f"  STAGE: {index + 3}",
            f"  SUBSAMPLE_CLASSES: {('base', 'new')[index]}", f"  COEF1: {hld}",
            f"  COEF2: {float(RECIPE['LOREAL_COEF2'])}", f"  COEF_BPD: {float(RECIPE['LOREAL_COEF_BPD'])}",
            "  COEF_MARGIN: 0.0", "  SHARED_GEOMETRY: False", f"  STAGE1_DIR: {stage1}", f"  STAGE2_DIR: {stage2}",
        }
        matches = RESULT_PATTERN.findall(log)
        if not matches or not expected <= set(config.split("\nCollecting env info ...", 1)[0].splitlines()):
            return None
        if index == 1 and not {f"load_epoch: {epoch}", f"model_dir: {stage3}"} <= set(args.splitlines()):
            return None
        total, correct = (int(value.replace(",", "")) for value in matches[-1][:2])
        if total <= 0 or not 0 <= correct <= total:
            return None
        counts.append((correct, total))
    return tuple(counts)


def full_counts(full_run, seed, recipe):
    log_root = logs_for(full_run, seed)
    summary = log_root / "lr_base_new_summary.txt"
    if not summary.is_file():
        return None
    counts = matching_results(summary, RESOLUTION, seed)
    if counts is None or not Trial(full_run, summary, counts).has_checkpoints(RESOLUTION, seed):
        return None
    for files in LOG_FILES.values():
        text = (log_root / files[0]).read_text(encoding="utf-8", errors="replace")
        if "    CTX_INIT_MODE: semantic" not in text.splitlines():
            return None
    if counts[LOREAL] != loreal_counts(full_run, full_run, seed, recipe, HLD_WEIGHTS["full"]):
        return None
    return counts


def train_seed(data_root, run_dir, seed, recipe):
    full, ablated = run_dir / "full", run_dir / "no_hld"
    env = batch_env(RESOLUTION, seed)
    env.update(DATA_ROOT=str(data_root), DATASET="oxford_pets", LR_COOP_ONLY="0", LOREAL_SHARED_GEOMETRY="False")
    complete = full_counts(full, seed, recipe)
    if complete is None:
        run_command(["bash", "scripts/run_lr_base_new.sh"], {
            **env, "OUTPUT_ROOT": str(full), "COOP_CTX_INIT_MODE": "semantic", "LOREAL_ONLY": "0",
            "LOREAL_COEF1": str(HLD_WEIGHTS["full"]),
        })
        complete = full_counts(full, seed, recipe)
        if complete is None:
            raise ValueError(f"缺少完整 LOREAL 或语义 CoOp 的日志和检查点 {logs_for(full, seed)}")
    else:
        print("复用语义 CoOp 和完整 LOREAL 检查点", flush=True)
    without_hld = loreal_counts(ablated, full, seed, recipe, HLD_WEIGHTS["no_hld"])
    if without_hld is None:
        run_command(["bash", "scripts/run_lr_base_new.sh"], {
            **env, "OUTPUT_ROOT": str(ablated), "LOREAL_ONLY": "1", "LOREAL_BASELINE_RUN_DIR": str(full),
            "LOREAL_STAGE2_RUN_DIR": str(full), "LOREAL_COEF1": str(HLD_WEIGHTS["no_hld"]),
        })
        without_hld = loreal_counts(ablated, full, seed, recipe, HLD_WEIGHTS["no_hld"])
        if without_hld is None:
            raise ValueError(f"缺少去掉 HLD 的训练和评估日志 {logs_for(ablated, seed)}")
    else:
        print("复用去掉 HLD 的 LOREAL 检查点", flush=True)
    return {"semantic CoOp": complete[COOP], "full": complete[LOREAL], "no_hld": without_hld}


def evaluate_seed(data_root, run_dir, validation, recorded, seed, recipe):
    counts = {method: [] for method in METHODS}
    calibration, diagnostic = {}, {}
    full = run_dir / "full"
    with TemporaryDirectory(prefix="oxfordpets-hld-replay-") as work:
        scratch = Path(work)
        for index, (name, (coop_log, loreal_log)) in enumerate(LOG_FILES.items()):
            split = name.lower()
            val_items = validation if index == 0 else None
            coop = replay_eval(full, logs_for(full, seed) / coop_log, data_root, scratch,
                               keep_scores=True, calibration_items=val_items)
            check_reference(coop, recorded["semantic CoOp"][index], seed, split, recipe)
            counts["semantic CoOp"].append((len(coop.correct), len(coop.labels)))
            diagnostic[split] = {}
            for mode in HLD_WEIGHTS:
                target = run_dir / mode
                loreal = replay_eval(target, logs_for(target, seed) / loreal_log, data_root, scratch,
                                     keep_scores=True, calibration_items=val_items,
                                     stage_runs={"STAGE1_DIR": full, "STAGE2_DIR": full})
                check_reference(loreal, recorded[mode][index], seed, split, recipe)
                check_alignment(split, coop, loreal)
                if index == 0:
                    check_alignment("OxfordPets 基类验证集", coop.calibration, loreal.calibration)
                    y_val, scores = paired_scores(coop.calibration, loreal.calibration)
                    fit = calibrate(scores, y_val)
                    calibration[mode] = {
                        "temperature": fit["temperature"], "validation_total": fit["validation_total"],
                        "coop_validation_correct": fit["coop_validation_correct"], **fit["settings"]["global_mix"],
                    }
                fit = calibration[mode]
                labels, scores = paired_scores(coop, loreal)
                c, a = (logits / temp for logits, temp in zip(scores, fit["temperature"]))
                coop_correct = scores[0].argmax(dim=1) == labels
                counts[f"{mode} LOREAL"].append((len(loreal.correct), len(labels)))
                results = {"replay_correct_delta": [len(coop.correct) - coop.logged_correct, len(loreal.correct) - loreal.logged_correct]}
                for kind, weight in (("mix_025", FIXED_WEIGHT), ("mix_val", fit["weight"])):
                    correct = mix_predictions(c, a, weight) == labels
                    counts[f"{mode} {kind}"].append((int(correct.sum()), len(labels)))
                    results[kind] = {"recovered": int((~coop_correct & correct).sum()), "lost": int((coop_correct & ~correct).sum())}
                diagnostic[split][mode] = results
    return {"resolution": RESOLUTION, "seed": seed, "counts": counts, "validation": calibration, "test_diagnostics": diagnostic}


def write_bundle(destination, run_dir, signature, records, failures):
    summary = [
        "OxfordPets 96×96 去掉 HLD 的跨数据集验证", f"已完成 {len(records)}/{len(SEEDS)} 个种子。",
        f"ViT-B/16，{signature['shots']}-shot，{signature['epochs']} 轮。每个种子的两种 LOREAL 共用一对 CoOp 检查点。",
        "mix_025 沿用 FGVC-Aircraft 的 LOREAL 权重 0.25。mix_val 从同一固定网格在 OxfordPets 基类验证集选权重。",
        "两种融合的温度都只用 OxfordPets 基类验证集拟合。表中 H 先逐种子计算再取平均。",
    ]
    table = io.StringIO(newline="")
    writer = csv.writer(table)
    writer.writerow(("seed", "method", "base_correct", "base_total", "new_correct", "new_total",
                     "base_pct", "new_pct", "h_pct", "delta_h_vs_coop_pp"))
    if records:
        summary.append("")
        for method in METHODS:
            base, new, h = map(mean, zip(*(rates(r["counts"][method]) for r in records.values())))
            summary.append(f"  {method:<21} Base={base:.2f}  New={new:.2f}  H={h:.2f}")
    for (_, seed), record in sorted(records.items()):
        scores = {method: rates(pair) for method, pair in record["counts"].items()}
        summary.append(f"\nseed {seed}  基类验证所选 LOREAL 权重 " + "，".join(
            f"{mode}={record['validation'][mode]['weight']}" for mode in HLD_WEIGHTS))
        for method in METHODS:
            base, new, h = scores[method]
            pair = record["counts"][method]
            writer.writerow((seed, method, *pair[0], *pair[1], *(f"{v:.6f}" for v in (base, new, h, h - scores["semantic CoOp"][2]))))
        for kind in ("mix_025", "mix_val"):
            delta = scores[f"no_hld {kind}"][2] - scores[f"full {kind}"][2]
            summary.append(f"  {kind} 去掉 HLD 相对完整配方 ΔH={delta:+.2f} 个百分点")
    for seed in SEEDS:
        if (RESOLUTION, seed) not in records:
            summary.extend(("", f"待完成 seed {seed}", failures.get(seed, "尚未运行")))

    with TemporaryDirectory(dir=destination.parent, prefix=f".{destination.stem}-") as work:
        temporary = Path(work) / destination.name
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("batch_summary.txt", "\n".join(summary) + "\n")
            archive.writestr("scores.csv", table.getvalue().encode("utf-8-sig"))
            archive.writestr("details.json", json.dumps({"source": signature, "completed": list(records.values())}, indent=2))
            for mode in HLD_WEIGHTS:
                for seed in SEEDS:
                    for name in (LOG_NAMES if mode == "full" else LOREAL_LOGS):
                        path = logs_for(run_dir / mode, seed) / name
                        if path.is_file():
                            archive.write(path, f"logs/{mode}/seed{seed}/{name}")
        temporary.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=REPO_DIR.parent / "fgvc-data")
    args = parser.parse_args()
    data_root = args.data_root.expanduser().resolve()
    results = REPO_DIR / "results"
    results.mkdir(exist_ok=True)
    destination = results / "oxfordpets-96-hld-validation.zip"
    with (results / ".oxfordpets-batch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, "已有 OxfordPets 批跑正在执行。\n")
        try:
            signature, validation = setup_inputs(data_root)
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            parser.exit(2, f"离线数据或权重检查失败 {error}\n")
        fingerprint = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:10]
        run_dir = REPO_DIR / "runs" / f"oxfordpets-res{RESOLUTION}-hld-validation-{fingerprint}"
        train.register_custom_modules()
        records = cached_results(destination, signature)
        failures = {}
        for index, seed in enumerate(SEEDS, start=1):
            key = (RESOLUTION, seed)
            print(f"[{index}/{len(SEEDS)}] OxfordPets 96×96 seed {seed}", flush=True)
            if key in records:
                print("复用已完成的训练和评估", flush=True)
                continue
            try:
                recorded = train_seed(data_root, run_dir, seed, signature)
                records[key] = evaluate_seed(data_root, run_dir, validation, recorded, seed, signature)
            except KeyboardInterrupt:
                failures[seed] = "批跑已中断，重跑同一条命令可继续。"
                break
            except (OSError, RuntimeError, ValueError, KeyError, AssertionError):
                failures[seed] = traceback.format_exc(limit=7)
                print(f"该组待完成。{failures[seed].splitlines()[-1]}", file=sys.stderr)
            write_bundle(destination, run_dir, signature, records, failures)
        write_bundle(destination, run_dir, signature, records, failures)
        print(f"结果包 {destination}\n已完成 {len(records)}/{len(SEEDS)} 个种子", flush=True)
        return int(len(records) != len(SEEDS))


if __name__ == "__main__":
    sys.exit(main())
