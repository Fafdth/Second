"""Compare predictions or evaluate equal-logit fusion on existing OxfordPets runs."""

import argparse
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional

import torch
import yaml
from tqdm import tqdm
from yacs.config import CfgNode

REPO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_DIR))

import train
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
def replay_eval(run_dir, log_path, data_root, scratch, keep_scores=False):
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

    logged_model_dir = args["model_dir"] or cfg.OUTPUT_DIR
    model_dir = local_output_path(run_dir, logged_model_dir)
    epoch = int(args["load_epoch"]) if args["model_dir"] else cfg.OPTIM.MAX_EPOCH
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Missing model directory: {model_dir}")
    for key in ("STAGE1_DIR", "STAGE2_DIR"):
        if cfg.LOREAL[key]:
            cfg.LOREAL[key] = str(local_output_path(run_dir, cfg.LOREAL[key]))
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
    loader = trainer.test_loader
    if cfg.TEST.SPLIT == "val" and trainer.val_loader is not None:
        loader = trainer.val_loader

    labels = {}
    correct = set()
    scores = {}
    for batch in tqdm(loader, desc=log_path.name):
        _, images, targets = trainer.parse_batch_sas(batch)
        logits = trainer.model_inference(images)
        predictions = logits.argmax(dim=1).tolist()
        paths = batch["impath"]
        if keep_scores:
            scores.update(zip(paths, logits.float().cpu()))
        for path, target, prediction in zip(paths, targets.tolist(), predictions):
            labels[path] = target
            if prediction == target:
                correct.add(path)
    if len(labels) != len(loader.dataset):
        raise ValueError(f"Unexpected evaluation sample count for {log_path}")

    if logged_total != len(labels):
        raise ValueError(f"Evaluation set size differs from the recorded run in {log_path}")
    key = (
        cfg.SEED, cfg.LOREAL.TOSIZE, cfg.DATASET.NUM_SHOTS, cfg.DATASET.SUBSAMPLE_CLASSES,
        tuple(sorted(trainer.dm.lab2cname.items())),
    )
    return Evaluation(key, labels, correct, logged_correct, scores)


def check_alignment(name, reference, *others):
    for other in others:
        if other.key != reference.key or other.labels != reference.labels:
            raise ValueError(f"{name} models must use the same split, images and class order")


def equal_logit_fusion(name, coop, original):
    check_alignment(name, coop, original)
    correct = set()
    for path, label in original.labels.items():
        logits = (coop.scores[path] + original.scores[path]) * 0.5
        if logits.argmax().item() == label:
            correct.add(path)
    return Evaluation(original.key, original.labels, correct, None, {})


def compare_split(name, coop, original, candidate, candidate_name="Margin"):
    check_alignment(name, coop, original, candidate)
    recovered = candidate.correct - original.correct
    regressed = original.correct - candidate.correct
    total = len(coop.labels)

    lines = [f"[{name}] samples={total:,}"]
    for label, evaluation in (
        ("CoOp", coop),
        ("LOREAL", original),
        (candidate_name, candidate),
    ):
        n_correct = len(evaluation.correct)
        accuracy = 100 * n_correct / total
        row = f"  {label:<8} correct={n_correct:,}  accuracy={accuracy:.2f}%"
        if evaluation.logged_correct is not None:
            row += f"  logged_correct={evaluation.logged_correct:,}"
        lines.append(row)
    lines.extend((
        f"  LOREAL -> {candidate_name}: wrong_to_right={len(recovered):,}  right_to_wrong={len(regressed):,}",
        f"  Among CoOp-correct samples ({len(coop.correct):,}):",
        f"    original_correct={len(coop.correct & original.correct):,}"
        f"  {candidate_name.lower()}_correct={len(coop.correct & candidate.correct):,}",
        f"    wrong_to_right={len(coop.correct & recovered):,}  right_to_wrong={len(coop.correct & regressed):,}",
    ))
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline_run", type=Path, help="原版 LOREAL 的运行目录")
    parser.add_argument(
        "margin_run", type=Path, nargs="?",
        help="间隔约束运行目录，省略时评估原版 LOREAL 与低分辨率 CoOp 的等权融合",
    )
    parser.add_argument("--data-root", type=Path, default=REPO_DIR.parent / "fgvc-data")
    args = parser.parse_args()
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
        candidate_name = "Fusion"
        report.append("Fusion: 0.5 * CoOp logits + 0.5 * LOREAL logits")
        filename = f"oxfordpets-equal-fusion-{baseline_run.name}.txt"
    else:
        candidate_name = "Margin"
        margin_logs = log_directory(margin_run)
        report.append(f"Margin: {margin_run}")
        filename = f"oxfordpets-predictions-{margin_run.name}.txt"

    rates = {}
    train.register_custom_modules()
    with TemporaryDirectory(prefix="oxfordpets-prediction-") as work:
        scratch = Path(work)
        for name, (coop_log, loreal_log) in LOG_FILES.items():
            coop = replay_eval(baseline_run, baseline_logs / coop_log, data_root, scratch, keep_scores=fusion)
            original = replay_eval(baseline_run, baseline_logs / loreal_log, data_root, scratch, keep_scores=fusion)
            if fusion:
                candidate = equal_logit_fusion(name, coop, original)
            else:
                candidate = replay_eval(margin_run, margin_logs / loreal_log, data_root, scratch)
            report.extend(["", *compare_split(name, coop, original, candidate, candidate_name)])
            rates[name] = [
                100 * len(result.correct) / len(result.labels)
                for result in (coop, original, candidate)
            ]

    report.extend(["", "Base / New / H"])
    for label, base, new in zip(("CoOp", "LOREAL", candidate_name), rates["Base"], rates["New"]):
        h = 2 * base * new / (base + new) if base + new else 0.0
        report.append(f"  {label:<8} Base={base:.2f}%  New={new:.2f}%  H={h:.2f}%")
    destination = REPO_DIR / "results" / filename
    destination.parent.mkdir(exist_ok=True)
    destination.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"诊断结果 {destination}")


if __name__ == "__main__":
    main()
