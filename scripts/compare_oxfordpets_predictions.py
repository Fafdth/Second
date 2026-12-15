"""Compare predictions and evaluate score fusion on existing OxfordPets runs."""

import argparse
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional

import torch
import yaml
from torch.nn import functional as F
from tqdm import tqdm
from yacs.config import CfgNode

REPO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_DIR))

import train
from dassl.data.data_manager import build_data_loader
from dassl.data.transforms import build_transform
from scripts.export_oxfordpets_results import SUMMARY_PATH


LOG_FILES = {
    "Base": ("baseline_lr_base_stage2.log", "loreal_lr_base_stage3.log"),
    "New": ("baseline_lr_new_eval.log", "loreal_lr_new_stage4.log"),
}


@dataclass
class Evaluation:
    key: tuple
    labels: dict
    correct: set
    logged_correct: Optional[int]
    scores: dict
    stable: set = field(default_factory=set)
    calibration: Optional["Evaluation"] = None


def log_directory(run_dir):
    summaries = list(run_dir.glob(SUMMARY_PATH))
    if len(summaries) != 1:
        raise ValueError(f"Expected one OxfordPets summary in {run_dir}, found {len(summaries)}")
    return summaries[0].parent


def local_output_path(run_dir, logged_path):
    _, marker, suffix = logged_path.rpartition("/output/")
    relative = Path(suffix)
    if not marker or not suffix or relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Expected a checkpoint directory under the original run output: {logged_path}")
    return run_dir / "output" / relative


@torch.no_grad()
def restore_replay_trainer(run_dir, log_path, data_root, scratch, *, stage_runs=None, probe_resolution=None):
    log = log_path.read_text(encoding="utf-8", errors="replace")
    arguments, _, recorded = log.partition("** Config **\n************\n")
    config_text, end, _ = recorded.partition("\nCollecting env info ...")
    if not end:
        raise ValueError(f"No recorded configuration in {log_path}")
    recorded_counts = re.findall(r"total: ([\d,]+) \* correct: ([\d,]+)", log)
    if not recorded_counts:
        raise ValueError(f"No completed evaluation in {log_path}")
    logged_total, logged_correct = (
        int(value.replace(",", "")) for value in recorded_counts[-1]
    )

    args = dict(line.split(": ", 1) for line in arguments.splitlines() if ": " in line)
    cfg = train.get_cfg_default()
    cfg.merge_from_other_cfg(CfgNode(yaml.safe_load(config_text)))
    if probe_resolution is not None and not 16 <= probe_resolution < cfg.LOREAL.TOSIZE:
        raise ValueError(f"Probe resolution must be at least 16 and smaller than {cfg.LOREAL.TOSIZE}")

    logged_model_dir = args["model_dir"] or cfg.OUTPUT_DIR
    model_dir = local_output_path(run_dir, logged_model_dir)
    epoch = int(args["load_epoch"]) if args["model_dir"] else cfg.OPTIM.MAX_EPOCH
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Missing model directory: {model_dir}")
    for key in ("STAGE1_DIR", "STAGE2_DIR"):
        if cfg.LOREAL[key]:
            source_run = stage_runs.get(key, run_dir) if stage_runs is not None else run_dir
            cfg.LOREAL[key] = str(local_output_path(source_run, cfg.LOREAL[key]))
    cfg.DATASET.ROOT = str(data_root)
    cfg.OUTPUT_DIR = str(scratch)
    cfg.LOREAL.COEF_MARGIN = 0.0
    cfg.freeze()

    if cfg.SEED >= 0:
        train.set_random_seed(cfg.SEED)
    if torch.cuda.is_available() and cfg.USE_CUDA:
        torch.backends.cudnn.benchmark = True
    trainer = train.build_trainer(cfg)
    trainer.load_model(str(model_dir), epoch=epoch)
    trainer.set_model_mode("eval")
    return trainer, logged_correct, logged_total


def base_validation_loader(trainer, items):
    cfg = trainer.cfg
    dataset = trainer.dm.dataset
    paths = {Path(item.impath).resolve() for item in items}
    if not paths or len(paths) != len(items):
        raise ValueError("Calibration contains no images or has duplicate paths")
    if any(Path(item.impath).resolve() in paths for subset in (dataset.train_x, dataset.val, dataset.test)
           for item in subset):
        raise ValueError("Calibration overlaps the loaded train or test data")
    class_names = trainer.dm.lab2cname
    if cfg.DATASET.SUBSAMPLE_CLASSES != "base" or any(class_names.get(item.label) != item.classname for item in items):
        raise ValueError("Calibration classes differ from the base checkpoint")
    return build_data_loader(
        cfg, sampler_type=cfg.DATALOADER.TEST.SAMPLER, data_source=items,
        batch_size=cfg.DATALOADER.TEST.BATCH_SIZE, tfm=build_transform(cfg, is_train=False), is_train=False,
    )


@torch.no_grad()
def replay_eval(
    run_dir, log_path, data_root, scratch, keep_scores=False, probe_resolution=None,
    *, calibration_items=None, stage_runs=None,
):
    trainer, logged_correct, logged_total = restore_replay_trainer(
        run_dir, log_path, data_root, scratch, stage_runs=stage_runs, probe_resolution=probe_resolution,
    )
    cfg = trainer.cfg
    loader = trainer.test_loader
    if cfg.TEST.SPLIT == "val" and trainer.val_loader is not None:
        loader = trainer.val_loader

    key = (
        cfg.SEED, cfg.LOREAL.TOSIZE, cfg.DATASET.NUM_SHOTS, cfg.DATASET.SUBSAMPLE_CLASSES,
        tuple(sorted(trainer.dm.lab2cname.items())),
    )
    evaluation = score_loader(trainer, loader, key, log_path.name, keep_scores, probe_resolution)
    if logged_total != len(evaluation.labels):
        raise ValueError(f"Evaluation set size differs from the recorded run in {log_path}")
    evaluation.logged_correct = logged_correct

    if calibration_items is not None:
        calibration_loader = base_validation_loader(trainer, calibration_items)
        evaluation.calibration = score_loader(
            trainer, calibration_loader, key, f"calibration {log_path.name}", keep_scores=True,
        )
    return evaluation


def score_loader(trainer, loader, key, name, keep_scores, probe_resolution=None):
    labels = {}
    correct = set()
    scores = {}
    stable = set()
    for batch in tqdm(loader, desc=name):
        _, images, targets = trainer.parse_batch_sas(batch)
        logits = trainer.model_inference(images)
        predictions = logits.argmax(dim=1).tolist()
        paths = batch["impath"]
        if keep_scores:
            scores.update(zip(paths, logits.float().cpu()))
        if probe_resolution is not None:
            smaller = F.interpolate(
                images.float(), size=(probe_resolution, probe_resolution),
                mode="bicubic", align_corners=False, antialias=True,
            )
            probe_predictions = trainer.model_inference(smaller).argmax(dim=1).tolist()
            stable.update(
                path for path, first, second in zip(paths, predictions, probe_predictions)
                if first == second
            )
        for path, target, prediction in zip(paths, targets.tolist(), predictions):
            labels[path] = target
            if prediction == target:
                correct.add(path)
    if len(labels) != len(loader.dataset):
        raise ValueError(f"Unexpected evaluation sample count for {name}")
    return Evaluation(key, labels, correct, None, scores, stable)


def check_alignment(name, reference, *others):
    for other in others:
        if other.key != reference.key or other.labels != reference.labels:
            raise ValueError(f"{name} models must use the same split, images and class order")


def fuse_logits(name, coop, original, use_stability=False, limit_to_top2=False):
    check_alignment(name, coop, original)
    correct = set()
    for path, label in original.labels.items():
        coop_weight = 1 + (use_stability and path in coop.stable)
        loreal_weight = 1 + (use_stability and path in original.stable)
        logits = (
            coop_weight * coop.scores[path] + loreal_weight * original.scores[path]
        ) / (coop_weight + loreal_weight)
        prediction = logits.argmax().item()
        if limit_to_top2:
            top_two = original.scores[path].argsort(descending=True, stable=True)[:2]
            if prediction not in top_two:
                prediction = top_two[0].item()
        if prediction == label:
            correct.add(path)
    return Evaluation(original.key, original.labels, correct, None, {})


def compare_split(name, coop, original, candidates):
    check_alignment(name, coop, original, *(result for _, result in candidates))
    total = len(coop.labels)

    lines = [f"[{name}] samples={total:,}"]
    for label, evaluation in [("CoOp", coop), ("LOREAL", original), *candidates]:
        n_correct = len(evaluation.correct)
        accuracy = 100 * n_correct / total
        row = f"  {label:<8} correct={n_correct:,}  accuracy={accuracy:.2f}%"
        if evaluation.logged_correct is not None:
            row += f"  logged_correct={evaluation.logged_correct:,}"
        lines.append(row)
    for candidate_name, candidate in candidates:
        recovered = candidate.correct - original.correct
        regressed = original.correct - candidate.correct
        lines.extend((
            f"  LOREAL -> {candidate_name}: wrong_to_right={len(recovered):,}  right_to_wrong={len(regressed):,}",
            f"  Among CoOp-correct samples ({len(coop.correct):,}):",
            f"    original_correct={len(coop.correct & original.correct):,}"
            f"  {candidate_name.lower()}_correct={len(coop.correct & candidate.correct):,}",
            f"    wrong_to_right={len(coop.correct & recovered):,}  right_to_wrong={len(coop.correct & regressed):,}",
        ))
    return lines


def stability_diagnostics(coop, original, equal, candidate):
    disagree = {
        path for path in coop.labels
        if coop.scores[path].argmax().item() != original.scores[path].argmax().item()
    }
    favor_coop = disagree & (coop.stable - original.stable)
    favor_loreal = disagree & (original.stable - coop.stable)
    return [
        f"  CoOp / LOREAL disagreements={len(disagree):,}",
        f"    CoOp only stable={len(favor_coop):,}  LOREAL only stable={len(favor_loreal):,}",
        f"    Among CoOp-only stable: CoOp correct={len(favor_coop & coop.correct):,}"
        f"  LOREAL correct={len(favor_coop & original.correct):,}",
        f"    Among LOREAL-only stable: CoOp correct={len(favor_loreal & coop.correct):,}"
        f"  LOREAL correct={len(favor_loreal & original.correct):,}",
        f"  Fusion -> Consistency: wrong_to_right={len(candidate.correct - equal.correct):,}"
        f"  right_to_wrong={len(equal.correct - candidate.correct):,}",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline_run", type=Path, help="原版 LOREAL 的运行目录")
    parser.add_argument(
        "margin_run", type=Path, nargs="?",
        help="间隔约束运行目录，省略时评估原版 LOREAL 与低分辨率 CoOp 的等权融合",
    )
    parser.add_argument("--data-root", type=Path, default=REPO_DIR.parent / "fgvc-data")
    parser.add_argument("--probe-resolution", type=int, help="用更低分辨率检查预测一致性并加权")
    parser.add_argument(
        "--loreal-top2", action="store_true",
        help="评估只允许等权融合改判为原版 LOREAL 前两名类别的规则",
    )
    args = parser.parse_args()
    if (args.probe_resolution is not None or args.loreal_top2) and args.margin_run is not None:
        parser.error("--probe-resolution and --loreal-top2 require a single baseline run")
    baseline_run = args.baseline_run.expanduser().resolve()
    margin_run = args.margin_run.expanduser().resolve() if args.margin_run else None
    data_root = args.data_root.expanduser().resolve()
    split = data_root / "oxford_pets" / "split_zhou_OxfordPets.json"
    if not split.is_file():
        parser.error(f"Missing local OxfordPets split: {split}")
    os.environ["CLIP_MODEL_DIR"] = str(data_root / "weights")

    baseline_logs = log_directory(baseline_run)
    report = ["OxfordPets paired prediction comparison", f"Baseline: {baseline_run}"]
    fusion = margin_run is None
    if fusion:
        report.append("Fusion: 0.5 * CoOp logits + 0.5 * LOREAL logits")
        filename = f"oxfordpets-equal-fusion-{baseline_run.name}.txt"
    else:
        margin_logs = log_directory(margin_run)
        report.append(f"Margin: {margin_run}")
        filename = f"oxfordpets-predictions-{margin_run.name}.txt"

    probe = args.probe_resolution
    if probe is not None:
        report.extend((
            f"Probe resolution: {probe}x{probe}",
            "Consistency: weight 2 for each model whose top-1 is stable, weight 1 otherwise",
        ))
        filename = f"oxfordpets-consistency-{probe}-{baseline_run.name}.txt"
    if args.loreal_top2:
        report.append("Top2: accept the equal fusion prediction within LOREAL's top two, else use LOREAL's first choice")
        filename = f"oxfordpets-top2-{baseline_run.name}.txt"

    rates = {}
    train.register_custom_modules()
    with TemporaryDirectory(prefix="oxfordpets-prediction-") as work:
        scratch = Path(work)
        for name, (coop_log, loreal_log) in LOG_FILES.items():
            coop = replay_eval(
                baseline_run, baseline_logs / coop_log, data_root, scratch,
                keep_scores=fusion, probe_resolution=probe,
            )
            original = replay_eval(
                baseline_run, baseline_logs / loreal_log, data_root, scratch,
                keep_scores=fusion, probe_resolution=probe,
            )
            extra_lines = []
            if fusion:
                equal = fuse_logits(name, coop, original)
                candidates = [("Fusion", equal)]
                if probe is not None:
                    adaptive = fuse_logits(name, coop, original, use_stability=True)
                    candidates.append(("Consistency", adaptive))
                    extra_lines = stability_diagnostics(coop, original, equal, adaptive)
                if args.loreal_top2:
                    top2 = fuse_logits(name, coop, original, limit_to_top2=True)
                    candidates.append(("Top2", top2))
                    extra_lines.append(
                        f"  Fusion -> Top2: wrong_to_right={len(top2.correct - equal.correct):,}"
                        f"  right_to_wrong={len(equal.correct - top2.correct):,}"
                    )
            else:
                candidate = replay_eval(margin_run, margin_logs / loreal_log, data_root, scratch)
                candidates = [("Margin", candidate)]
            report.extend(["", *compare_split(name, coop, original, candidates)])
            report.extend(extra_lines)
            rates[name] = {
                label: 100 * len(result.correct) / len(result.labels)
                for label, result in [("CoOp", coop), ("LOREAL", original), *candidates]
            }

    report.extend(["", "Base / New / H"])
    for label, base in rates["Base"].items():
        new = rates["New"][label]
        h = 2 * base * new / (base + new) if base + new else 0.0
        report.append(f"  {label:<8} Base={base:.2f}%  New={new:.2f}%  H={h:.2f}%")
    destination = REPO_DIR / "results" / filename
    destination.parent.mkdir(exist_ok=True)
    destination.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"诊断结果 {destination}")


if __name__ == "__main__":
    main()
