"""离线评估 FGVC-Aircraft 的 CoOp 前三名重排和校准融合。"""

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
from statistics import mean
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

import torch

from compare_oxfordpets_predictions import check_alignment, replay_eval, train
from run_fgvc_aircraft_batch import REPO_DIR, RESOLUTION, SEEDS, clip, experiment_signature, prepare_aircraft, seed_logs
from run_fgvc_aircraft_loreal_prompt_init import LOREAL_LOGS, RUNS, fingerprint, prepare_ablation, stage_dir
from run_fgvc_aircraft_seed_grid import COOP_LOGS
from run_oxfordpets_batch import rates
from run_oxfordpets_confidence import cached_results, fit_temperature, paired_scores


PROTOCOL = "fgvc-aircraft-96-coop-top3-reranking-v1"
ADVISORS = ("no_hld", "no_lld")
RULES = ("global_mix", "top3_rerank")
METHODS = ("CoOp", *(f"{mode} {rule}" for mode in ADVISORS for rule in ("LOREAL", *RULES)))
WEIGHTS = (0.0, 0.125, 0.25, 0.5, 0.75, 1.0)
TOP_K = 3


def ablation_log(mode, seed, index):
    return f"logs/{mode}/seed{seed}/{LOREAL_LOGS[index]}"


def prepare_replay(data_root, bundle, previous_bundle, baseline):
    expected, teacher, controls, inputs = prepare_ablation(data_root, previous_bundle, baseline)
    with ZipFile(bundle) as archive:
        raw = archive.read("details.json")
        payload = json.loads(raw)
        if payload["source"] != expected:
            raise ValueError(f"损失消融结果包与上轮权重或当前配置不一致 {bundle}")
        rows = [row for row in payload["completed"] if row["mode"] in ADVISORS]
        records = {(row["mode"], row["seed"]): row for row in rows}
        if len(rows) != len(records) or set(records) != {(m, s) for m in ADVISORS for s in SEEDS}:
            raise ValueError(f"损失消融结果包缺少 no_hld 或 no_lld 的三种子记录 {bundle}")
        students = {seed: RUNS / inputs[ADVISORS[0], seed]["run"] for seed in SEEDS}
        run_prefix = f"fgvc-aircraft-res{RESOLUTION}-loreal-loss-ablation-{fingerprint(expected)}"
        hashes = {}
        for (mode, seed), row in records.items():
            coop = inputs[mode, seed]
            if (row["run"] != f"{run_prefix}/{mode}" or row["input_coop_run"] != coop["run"]
                    or row["input_coop_counts"] != coop["counts"]
                    or [n for _, n in row["counts"]] != [n for _, n in controls["full", seed]["counts"]]):
                raise ValueError(f"{mode} 种子 {seed} 的权重路径或测试划分不匹配")
            directory = stage_dir(RUNS / row["run"], seed, 2)
            for index, learner in enumerate(("prompt_learner", "prompt_learner2")):
                archive.getinfo(ablation_log(mode, seed, index))
                model = directory / learner / f"model.pth.tar-{baseline['epochs']}"
                hashes[str(model.relative_to(RUNS))] = hashlib.sha256(model.read_bytes()).hexdigest()
        for seed, student in students.items():
            for name in COOP_LOGS:
                path = seed_logs(student, seed) / name
                if not path.is_file():
                    raise FileNotFoundError(f"缺少语义 CoOp 运行日志 {path}")

    signature = {
        "protocol": PROTOCOL, "baseline": baseline, "loss_details_sha256": hashlib.sha256(raw).hexdigest(),
        "checkpoints": hashes, "top_k": TOP_K, "weight_grid": list(WEIGHTS),
    }
    return signature, teacher, students, records


def shortlist(logits):
    return logits.argsort(dim=1, descending=True, stable=True)[:, :TOP_K]


def mix_predictions(coop, loreal, weight, candidates=None):
    blended = (1 - weight) * coop + weight * loreal
    if candidates is None:
        return blended.argmax(dim=1)
    best = blended.gather(1, candidates).argmax(dim=1, keepdim=True)
    return candidates.gather(1, best).squeeze(1)


def calibrate(scores, labels):
    temperatures = [fit_temperature(logits, labels)["temperature"] for logits in scores]
    coop, loreal = (logits / temp for logits, temp in zip(scores, temperatures))
    candidates = shortlist(coop)
    settings = {}
    for rule, allowed in zip(RULES, (None, candidates)):
        counts = [int((mix_predictions(coop, loreal, weight, allowed) == labels).sum()) for weight in WEIGHTS]
        best = max(range(len(WEIGHTS)), key=counts.__getitem__)
        settings[rule] = {"weight": WEIGHTS[best], "validation_correct": counts[best]}
    return {
        "temperature": temperatures, "settings": settings, "validation_total": len(labels),
        "coop_validation_correct": int((coop.argmax(dim=1) == labels).sum()),
    }


def check_reference(evaluation, expected, seed, split, recipe):
    if (evaluation.key[:4] != (seed, RESOLUTION, recipe["shots"], split)
            or (evaluation.logged_correct, len(evaluation.labels)) != tuple(expected)):
        raise ValueError(f"种子 {seed} 的 {split} 评估划分或原始成绩不一致")


def evaluate_seed(data_root, validation, bundle, teacher, student, sources, seed, recipe):
    counts = {method: [] for method in METHODS}
    calibration, diagnostics = {}, {}
    stage_runs = {"STAGE1_DIR": teacher, "STAGE2_DIR": student}
    with ZipFile(bundle) as archive, TemporaryDirectory(prefix="fgvc-aircraft-rerank-") as work:
        scratch = Path(work)
        for index, split in enumerate(("base", "new")):
            calibration_items = validation if index == 0 else None
            coop = replay_eval(student, seed_logs(student, seed) / COOP_LOGS[index], data_root, scratch,
                               keep_scores=True, calibration_items=calibration_items)
            check_reference(coop, sources[ADVISORS[0], seed]["input_coop_counts"][index], seed, split, recipe)
            counts["CoOp"].append((len(coop.correct), len(coop.labels)))
            diagnostics[split] = {}
            for mode in ADVISORS:
                source = sources[mode, seed]
                log = scratch / f"{mode}_{LOREAL_LOGS[index]}"
                log.write_bytes(archive.read(ablation_log(mode, seed, index)))
                loreal = replay_eval(RUNS / source["run"], log, data_root, scratch, keep_scores=True,
                                     calibration_items=calibration_items, stage_runs=stage_runs)
                check_reference(loreal, source["counts"][index], seed, split, recipe)
                check_alignment(split, coop, loreal)
                if index == 0:
                    check_alignment("FGVC-Aircraft 基类验证集", coop.calibration, loreal.calibration)
                    y_val, valid_scores = paired_scores(coop.calibration, loreal.calibration)
                    calibration[mode] = calibrate(valid_scores, y_val)
                fitted = calibration[mode]
                labels, scores = paired_scores(coop, loreal)
                coop_logits, loreal_logits = (logits / temp for logits, temp in zip(scores, fitted["temperature"]))
                candidates = shortlist(coop_logits)
                coop_correct, loreal_correct = (logits.argmax(dim=1) == labels for logits in scores)
                counts[f"{mode} LOREAL"].append((int(loreal_correct.sum()), len(labels)))
                diagnostic = {
                    "both_correct": int((coop_correct & loreal_correct).sum()),
                    "coop_only": int((coop_correct & ~loreal_correct).sum()),
                    "loreal_only": int((~coop_correct & loreal_correct).sum()),
                    "coop_errors_in_top3": int((~coop_correct & candidates.eq(labels[:, None]).any(dim=1)).sum()),
                    "replay_correct_delta": [len(coop.correct) - coop.logged_correct, len(loreal.correct) - loreal.logged_correct],
                }
                for rule, allowed in zip(RULES, (None, candidates)):
                    weight = fitted["settings"][rule]["weight"]
                    correct = mix_predictions(coop_logits, loreal_logits, weight, allowed) == labels
                    counts[f"{mode} {rule}"].append((int(correct.sum()), len(labels)))
                    diagnostic[rule] = {
                        "recovered": int((~coop_correct & correct).sum()),
                        "lost": int((coop_correct & ~correct).sum()),
                    }
                diagnostics[split][mode] = diagnostic
    return {
        "resolution": RESOLUTION, "seed": seed, "counts": counts,
        "validation": calibration, "test_diagnostics": diagnostics,
    }


def write_bundle(destination, signature, records, failures):
    summary = [
        "FGVC-Aircraft 96×96 语义 CoOp 候选重排", f"已完成 {len(records)}/{len(SEEDS)} 个种子。",
        "复用语义 CoOp、no_hld 和 no_lld 检查点。基类官方验证集校准温度和选择融合权重。",
        "global_mix 在全部类别中融合。top3_rerank 在同一张图的 CoOp 前三名内重排。",
        "两种规则使用相同权重网格和验证准则，验证准确率持平时沿用较小的 LOREAL 权重。",
        "H 在每个种子内按 Base 和 New 的调和平均计算。",
    ]
    table = io.StringIO(newline="")
    csv_writer = csv.writer(table)
    csv_writer.writerow((
        "seed", "method", "base_correct", "base_total", "new_correct", "new_total",
        "base_pct", "new_pct", "h_pct", "delta_h_vs_coop_pp",
    ))
    if records:
        summary.append("")
        for method in METHODS:
            base, new, h = map(mean, zip(*(rates(r["counts"][method]) for r in records.values())))
            summary.append(f"  {method:<23} Base={base:.2f}  New={new:.2f}  H={h:.2f}")
    for (_, seed), record in sorted(records.items()):
        coop_h = rates(record["counts"]["CoOp"])[2]
        for method, pair in record["counts"].items():
            base, new, h = rates(pair)
            csv_writer.writerow((seed, method, *pair[0], *pair[1], *(f"{x:.6f}" for x in (base, new, h, h - coop_h))))
        summary.extend(("", f"seed {seed}"))
        for mode in ADVISORS:
            fit = record["validation"][mode]["settings"]
            summary.append(f"  {mode} 验证所选权重  全类别={fit['global_mix']['weight']}  前三名={fit['top3_rerank']['weight']}")
            for split in ("base", "new"):
                stats = record["test_diagnostics"][split][mode]
                changes = stats["top3_rerank"]
                summary.append(f"    {split} 重排纠正 {changes['recovered']} 张，改错 {changes['lost']} 张，"
                               f"CoOp 错例中真类别仍在前三名 {stats['coop_errors_in_top3']} 张。")
    for seed in SEEDS:
        if (RESOLUTION, seed) not in records:
            summary.extend(("", f"待完成 seed {seed}", failures.get(seed, "尚未运行")))
    with TemporaryDirectory(dir=destination.parent, prefix=f".{destination.stem}-") as work:
        temporary = Path(work) / destination.name
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("batch_summary.txt", "\n".join(summary) + "\n")
            archive.writestr("scores.csv", table.getvalue().encode("utf-8-sig"))
            archive.writestr("details.json", json.dumps({"source": signature, "completed": list(records.values())}, indent=2))
        temporary.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    results = REPO_DIR / "results"
    parser.add_argument("--data-root", type=Path, default=REPO_DIR.parent / "fgvc-data")
    parser.add_argument("--ablation-bundle", type=Path, default=results / "fgvc-aircraft-96-loreal-loss-ablation.zip")
    parser.add_argument("--loreal-bundle", type=Path, default=results / "fgvc-aircraft-96-loreal-prompt-init.zip")
    args = parser.parse_args()
    data_root = args.data_root.expanduser().resolve()
    bundle, previous = args.ablation_bundle.expanduser(), args.loreal_bundle.expanduser()
    destination = results / "fgvc-aircraft-96-candidate-rerank.zip"
    if any(destination.resolve() == path.resolve() for path in (bundle, previous)):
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
            validation = prepare_aircraft(data_root)
            recipe = experiment_signature(data_root, clip_url)
            signature, teacher, students, sources = prepare_replay(data_root, bundle, previous, recipe)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, BadZipFile, tarfile.TarError) as error:
            parser.exit(2, f"离线数据或检查点核对失败 {error}\n")
        train.register_custom_modules()
        records = cached_results(destination, signature)
        failures = {}
        for number, seed in enumerate(SEEDS, start=1):
            key = (RESOLUTION, seed)
            print(f"[{number}/{len(SEEDS)}] 复评 CoOp、no_hld 和 no_lld，seed {seed}", flush=True)
            if key in records:
                print("复用已完成的评估", flush=True)
                continue
            try:
                records[key] = evaluate_seed(data_root, validation, bundle, teacher, students[seed], sources, seed, recipe)
            except KeyboardInterrupt:
                failures[seed] = "批跑已中断，重跑同一条命令可继续。"
                break
            except (OSError, RuntimeError, ValueError, KeyError, AssertionError):
                failures[seed] = traceback.format_exc(limit=7)
                print(f"该组待完成。{failures[seed].splitlines()[-1]}", file=sys.stderr)
            write_bundle(destination, signature, records, failures)
        write_bundle(destination, signature, records, failures)
        print(f"结果包 {destination}\n已完成 {len(records)}/{len(SEEDS)} 个种子", flush=True)
        return int(len(records) != len(SEEDS))


if __name__ == "__main__":
    sys.exit(main())
