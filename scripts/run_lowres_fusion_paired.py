"""用已有检查点评估两套数据的固定权重融合，并计算配对 H 区间。"""

import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

import numpy as np

from compare_oxfordpets_predictions import check_alignment, replay_eval, train
import run_fgvc_aircraft_batch as aircraft
import run_oxfordpets_hld_validation as pets
from run_fgvc_aircraft_loreal_prompt_init import fingerprint, prepare_ablation
from run_fgvc_aircraft_rerank import check_reference, mix_predictions
from run_fgvc_aircraft_seed_grid import COOP_LOGS
from run_oxfordpets_batch import CONFIG, MODEL_STAGES, REPO_DIR, SEEDS, rates
from run_oxfordpets_confidence import fit_temperature, paired_scores


PROTOCOL = "lowres-96-fixed-fusion-paired-v1"
DATASETS = ("fgvc_aircraft", "oxford_pets")
SPLITS = ("base", "new")
BRANCHES = ("full", "no_hld")
METHODS = ("CoOp", "full LOREAL", "no_hld LOREAL", "full mix_025", "no_hld mix_025")
CONTRASTS = (("full mix_025", "CoOp"), ("no_hld mix_025", "CoOp"), ("no_hld mix_025", "full mix_025"))
WEIGHT = 0.25
REPLICATES = 2000
BOOTSTRAP_SEED = 916
RUNS = REPO_DIR / "runs"
EXPECTED_ERRORS = (OSError, RuntimeError, ValueError, KeyError, TypeError, AssertionError, BadZipFile, tarfile.TarError)


@dataclass(frozen=True)
class Source:
    run: Path
    logs: tuple[Path, Path]
    counts: list


def archive_logs(archive, mode, seed, names, scratch):
    paths = tuple(scratch / f"{mode}-seed{seed}-{name}" for name in names)
    for path, name in zip(paths, names):
        path.write_bytes(archive.read(f"logs/{mode}/seed{seed}/{name}"))
    return paths


def read_aircraft(data_root, prompt_bundle, loss_bundle, scratch, clip_url):
    validation = aircraft.prepare_aircraft(data_root)
    recipe = aircraft.experiment_signature(data_root, clip_url)
    expected, teacher, full, inputs = prepare_ablation(data_root, prompt_bundle, recipe)
    prefix = f"fgvc-aircraft-res96-loreal-loss-ablation-{fingerprint(expected)}"
    with ZipFile(prompt_bundle) as prompts, ZipFile(loss_bundle) as losses:
        raw = losses.read("details.json")
        payload = json.loads(raw)
        if payload["source"] != expected:
            raise ValueError("FGVC-Aircraft 损失消融结果与原配方、样本划分或检查点不匹配")
        rows = [row for row in payload["completed"] if row["mode"] in BRANCHES]
        records = {(row["mode"], row["seed"]): row for row in rows}
        if len(rows) != len(records) or set(records) != {(mode, seed) for mode in BRANCHES for seed in SEEDS}:
            raise ValueError("FGVC-Aircraft 损失消融结果缺少完整的两组配对")
        jobs = {}
        for seed in SEEDS:
            reference = full["full", seed]
            ablated = records["no_hld", seed]
            coop = inputs["no_hld", seed]
            if (records["full", seed] != reference or ablated["run"] != f"{prefix}/no_hld"
                    or ablated["input_coop_run"] != coop["run"] or ablated["input_coop_counts"] != coop["counts"]):
                raise ValueError(f"FGVC-Aircraft 种子 {seed} 的语义 CoOp 来源不一致")
            coop_run = RUNS / coop["run"]
            jobs[seed] = (teacher, {
                "CoOp": Source(coop_run, tuple(aircraft.seed_logs(coop_run, seed) / name for name in COOP_LOGS), coop["counts"]),
                "full": Source(RUNS / reference["run"], archive_logs(prompts, "semantic", seed, pets.LOREAL_LOGS, scratch), reference["counts"]),
                "no_hld": Source(RUNS / ablated["run"], archive_logs(losses, "no_hld", seed, pets.LOREAL_LOGS, scratch), ablated["counts"]),
            })
    return validation, recipe, hashlib.sha256(raw).hexdigest(), jobs


def original_oxford_counts(row, method, mode, branch):
    return [
        (correct - row["test_diagnostics"][split][mode]["replay_correct_delta"][branch], total)
        for split, (correct, total) in zip(SPLITS, row["counts"][method])
    ]


def read_oxford(data_root, bundle, scratch):
    recipe, validation = pets.setup_inputs(data_root)
    root = RUNS / f"oxfordpets-res96-hld-validation-{fingerprint(recipe)}"
    full_run = root / "full"
    with ZipFile(bundle) as archive:
        raw = archive.read("details.json")
        payload = json.loads(raw)
        rows = payload["completed"]
        if payload["source"] != recipe or len(rows) != len(SEEDS) or {row["seed"] for row in rows} != set(SEEDS):
            raise ValueError("OxfordPets 结果缺少完整的配对或与当前本地数据不一致")
        jobs = {}
        for row in rows:
            seed = row["seed"]
            sources = {"CoOp": Source(full_run, archive_logs(archive, "full", seed, COOP_LOGS, scratch),
                                      original_oxford_counts(row, "semantic CoOp", "full", 0))}
            for mode in BRANCHES:
                counts = original_oxford_counts(row, f"{mode} LOREAL", mode, 1)
                sources[mode] = Source(root / mode, archive_logs(archive, mode, seed, pets.LOREAL_LOGS, scratch), counts)
            jobs[seed] = (full_run, sources)
    return validation, recipe, hashlib.sha256(raw).hexdigest(), jobs


def dataset_signature(dataset, recipe, details_digest, jobs):
    checkpoints = {}
    for seed, (teacher, sources) in jobs.items():
        stages = ((0, teacher), (1, sources["CoOp"].run), (2, sources["full"].run), (2, sources["no_hld"].run))
        for index, run in stages:
            path = run / "output/CoOp_LOREAL/base2new/train_base" / dataset / f"CoOp_LOREAL_{MODEL_STAGES[index]}"
            if index:
                path /= "96"
            directory = path / CONFIG / f"seed{seed}"
            for learner in (("prompt_learner", "prompt_learner2") if index == 2 else ("prompt_learner",)):
                model = directory / learner / f"model.pth.tar-{recipe['epochs']}"
                checkpoints[str(model.relative_to(RUNS))] = hashlib.sha256(model.read_bytes()).hexdigest()
        for source in sources.values():
            for log in source.logs:
                if not log.is_file():
                    raise FileNotFoundError(f"缺少对应的评估日志 {log}")
    return {"recipe": recipe, "reference_sha256": details_digest, "checkpoint_sha256": checkpoints}


def evaluate_seed(dataset, data_root, validation, recipe, seed, job, scratch):
    teacher, sources = job
    stage_runs = {"STAGE1_DIR": teacher, "STAGE2_DIR": sources["CoOp"].run}
    temperature, predictions = {}, {}
    for index, split in enumerate(SPLITS):
        val = validation if index == 0 else None
        anchor = sources["CoOp"]
        coop = replay_eval(anchor.run, anchor.logs[index], data_root, scratch, keep_scores=True, calibration_items=val)
        check_reference(coop, anchor.counts[index], seed, split, recipe)
        # paired_scores orders every-branch tensors by the same CoOp image order.
        paths = list(coop.labels)
        pred = {"CoOp": [int(path in coop.correct) for path in paths]}
        for mode in BRANCHES:
            source = sources[mode]
            loreal = replay_eval(source.run, source.logs[index], data_root, scratch, keep_scores=True,
                                 calibration_items=val, stage_runs=stage_runs)
            check_reference(loreal, source.counts[index], seed, split, recipe)
            check_alignment(split, coop, loreal)
            if index == 0:
                check_alignment("基类验证集", coop.calibration, loreal.calibration)
                y_val, val_scores = paired_scores(coop.calibration, loreal.calibration)
                temperature[mode] = [fit_temperature(scores, y_val)["temperature"] for scores in val_scores]
            labels, scores = paired_scores(coop, loreal)
            c, a = (logits / temp for logits, temp in zip(scores, temperature[mode]))
            pred[f"{mode} LOREAL"] = [int(path in loreal.correct) for path in paths]
            pred[f"{mode} mix_025"] = (mix_predictions(c, a, WEIGHT) == labels).int().tolist()
        # Sort across seeds before resampling. The exported hashes omit machine-specific roots.
        order = sorted(range(len(paths)), key=paths.__getitem__)
        relative_paths = [os.path.relpath(paths[i], data_root) for i in order]
        predictions[split] = {
            "image_order_sha256": hashlib.sha256(json.dumps(relative_paths).encode()).hexdigest(),
            "labels": [coop.labels[paths[i]] for i in order],
            "correct": {method: [values[i] for i in order] for method, values in pred.items()},
        }
    return {"dataset": dataset, "seed": seed, "temperature": temperature, "predictions": predictions}


def sample_acc(predictions, split, rng, methods=METHODS):
    labels = np.asarray(predictions[0][split]["labels"])
    shapes = {(row[split]["image_order_sha256"], tuple(row[split]["labels"])) for row in predictions}
    if len(shapes) != 1 or not len(labels):
        raise ValueError(f"{split} 跨种子的测试图片或标签不一致")
    hits = np.asarray([[row[split]["correct"][method] for method in methods] for row in predictions])
    sample_dtype = np.float64 if np.issubdtype(hits.dtype, np.floating) else np.int8
    hits = hits.astype(sample_dtype, copy=False)
    hits = hits.transpose(2, 0, 1)
    total_dtype = np.float64 if sample_dtype == np.float64 else np.int64
    correct = np.zeros((REPLICATES, len(predictions), len(methods)), dtype=total_dtype)
    for label in np.unique(labels):
        group = hits[labels == label]
        # Draw once per image and reuse that draw for every seed and method.
        indices = rng.integers(len(group), size=(REPLICATES, len(group)))
        correct += group[indices].sum(axis=1)
    return 100.0 * correct / len(labels)


def paired_h(records, methods=METHODS, contrasts=CONTRASTS):
    predictions = [row["predictions"] for row in records]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    base, new = (sample_acc(predictions, split, rng, methods) for split in SPLITS)
    h = np.divide(2 * base * new, base + new, out=np.zeros_like(base), where=(base + new) > 0).mean(axis=1)
    result = []
    for method, control in contrasts:
        distribution = h[:, methods.index(method)] - h[:, methods.index(control)]
        point = mean(seed_rates(row, method)[2] - seed_rates(row, control)[2] for row in records)
        result.append({"method": method, "control": control, "delta_h_pp": point,
                       "ci95_h_pp": np.percentile(distribution, (2.5, 97.5)).tolist()})
    return result


def seed_rates(record, method):
    return rates([(sum(record["predictions"][split]["correct"][method]), len(record["predictions"][split]["labels"]))
                  for split in SPLITS])


def write_bundle(destination, signatures, records, failures):
    summary = [
        "低分辨率 96×96 固定权重融合配对复评", f"已完成 {len(records)}/{len(DATASETS) * len(SEEDS)} 组。",
        "融合沿用 0.75×语义 CoOp + 0.25×LOREAL，两个分支分别在官方基类验证集拟合温度。",
        f"H 先逐种子计算再平均。{REPLICATES} 次按类别分层的图像重采样在全部方法和种子间共享抽样，"
        "区间反映这三份训练权重下的测试图像抽样不确定性。",
    ]
    table = io.StringIO(newline="")
    scores = csv.writer(table)
    scores.writerow(("dataset", "seed", "method", "base_pct", "new_pct", "h_pct"))
    contrasts = {}
    for dataset in DATASETS:
        rows = [records[dataset, seed] for seed in SEEDS if (dataset, seed) in records]
        summary.append(f"\n{dataset}  {len(rows)}/{len(SEEDS)} 个种子")
        for row in rows:
            for method in METHODS:
                scores.writerow((dataset, row["seed"], method, *(f"{value:.6f}" for value in seed_rates(row, method))))
        if len(rows) != len(SEEDS):
            continue
        for method in METHODS:
            base, new, h = map(mean, zip(*(seed_rates(row, method) for row in rows)))
            summary.append(f"  {method:<17} Base={base:.2f}  New={new:.2f}  H={h:.2f}")
        contrasts[dataset] = paired_h(rows)
        for comparison in contrasts[dataset]:
            low, high = comparison["ci95_h_pp"]
            summary.append(f"  {comparison['method']} 相对 {comparison['control']} ΔH={comparison['delta_h_pp']:+.2f} pp"
                           f"（95% 区间 {low:+.2f} 至 {high:+.2f} pp）")
    for task, error in failures.items():
        summary.extend(("", f"待完成 {task}", error))

    payload = {
        "protocol": PROTOCOL, "signatures": signatures, "weight": WEIGHT, "bootstrap_replicates": REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED, "completed": list(records.values()), "contrasts": contrasts,
    }
    with TemporaryDirectory(dir=destination.parent, prefix=f".{destination.stem}-") as work:
        temporary = Path(work) / destination.name
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("batch_summary.txt", "\n".join(summary) + "\n")
            archive.writestr("scores.csv", table.getvalue().encode("utf-8-sig"))
            archive.writestr("details.json", json.dumps(payload, separators=(",", ":")))
        temporary.replace(destination)


def read_cached(destination):
    if destination.is_file():
        try:
            with ZipFile(destination) as archive:
                payload = json.loads(archive.read("details.json"))
            if payload["protocol"] == PROTOCOL and payload["weight"] == WEIGHT:
                return payload["signatures"], {(row["dataset"], row["seed"]): row for row in payload["completed"]}
        except (OSError, BadZipFile, KeyError, ValueError) as error:
            print(f"读取已有复评结果包失败 {error}", file=sys.stderr)
    return {}, {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    results = REPO_DIR / "results"
    parser.add_argument("--data-root", type=Path, default=REPO_DIR.parent / "fgvc-data")
    parser.add_argument("--aircraft-prompt-bundle", type=Path, default=results / "fgvc-aircraft-96-loreal-prompt-init.zip")
    parser.add_argument("--aircraft-loss-bundle", type=Path, default=results / "fgvc-aircraft-96-loreal-loss-ablation.zip")
    parser.add_argument("--oxfordpets-bundle", type=Path, default=results / "oxfordpets-96-hld-validation.zip")
    args = parser.parse_args()
    data_root = args.data_root.expanduser().resolve()
    destination = results / "lowres-96-fusion-paired.zip"
    bundles = tuple(path.expanduser() for path in (args.aircraft_prompt_bundle, args.aircraft_loss_bundle, args.oxfordpets_bundle))
    if destination.resolve() in {path.resolve() for path in bundles}:
        parser.exit(2, "请为输入与输出结果包使用不同的路径。\n")
    results.mkdir(exist_ok=True)
    os.environ["CLIP_MODEL_DIR"] = str(data_root / "weights")
    with (results / ".lowres-fusion-paired.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            clip_url = aircraft.clip._MODELS["ViT-B/16"]
            aircraft.clip._download(clip_url)
        except BlockingIOError:
            parser.exit(2, "配对复评正在执行。\n")
        except (OSError, RuntimeError) as error:
            parser.exit(2, f"本地 CLIP 权重检查失败 {error}\n")

        train.register_custom_modules()
        old_signatures, old = read_cached(destination)
        records, signatures, failures = {}, {}, {}
        with TemporaryDirectory(prefix="lowres-fusion-paired-") as work:
            prepared = {}
            for dataset in DATASETS:
                scratch = Path(work) / dataset
                scratch.mkdir()
                try:
                    if dataset == "fgvc_aircraft":
                        validation, recipe, digest, jobs = read_aircraft(data_root, *bundles[:2], scratch, clip_url)
                    else:
                        validation, recipe, digest, jobs = read_oxford(data_root, bundles[2], scratch)
                    signature = dataset_signature(dataset, recipe, digest, jobs)
                except EXPECTED_ERRORS as error:
                    failures[dataset] = str(error)
                    print(f"{dataset} 检查未通过。{error}", file=sys.stderr)
                    continue
                signatures[dataset] = signature
                prepared[dataset] = (validation, recipe, jobs, scratch)
                if signature == old_signatures.get(dataset):
                    records.update({key: row for key, row in old.items() if key[0] == dataset and key[1] in SEEDS})

            for dataset, (validation, recipe, jobs, scratch) in prepared.items():
                for seed in SEEDS:
                    key = (dataset, seed)
                    print(f"{dataset} seed {seed}", flush=True)
                    if key in records:
                        print("复用已有复评", flush=True)
                        continue
                    try:
                        row = evaluate_seed(dataset, data_root, validation, recipe, seed, jobs[seed], scratch)
                        for (included, _), previous in records.items():
                            if included != dataset:
                                continue
                            for split in SPLITS:
                                current = row["predictions"][split]
                                prior = previous["predictions"][split]
                                if any(current[k] != prior[k] for k in ("image_order_sha256", "labels")):
                                    raise ValueError(f"{split} 跨种子的测试图片或标签不一致")
                        records[key] = row
                    except KeyboardInterrupt:
                        write_bundle(destination, signatures, records, failures)
                        print(f"已保存进度 {destination}")
                        return 130
                    except EXPECTED_ERRORS as error:
                        failures[f"{dataset} seed {seed}"] = str(error)
                        print(f"该组待完成。{error}", file=sys.stderr)
                    write_bundle(destination, signatures, records, failures)
        write_bundle(destination, signatures, records, failures)
        total = len(DATASETS) * len(SEEDS)
        print(f"结果包 {destination}\n已完成 {len(records)}/{total} 组配对复评", flush=True)
        return int(len(records) != total)


if __name__ == "__main__":
    sys.exit(main())
