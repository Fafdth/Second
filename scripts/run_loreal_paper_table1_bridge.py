#!/usr/bin/env python3
"""Compare the author's earlier cross-resolution training step at 144x144."""

import argparse
import fcntl
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import tempfile
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

import run_loreal_paper_table1 as baseline
import run_loreal_paper_table1_loreal as table1


NAME = "loreal-paper-table1-144-bridge"
RESOLUTION = 144
HISTORICAL_REVISION = "b12d98bbce7a5917f358acaa76738d5580fcfae4"
PHASES = ("stage3", "stage4")

# Training step from the historical revision. The teacher target is detached
# there, so this copy computes it without building a backward graph.
HISTORICAL_STEP = '''    def forward_backward(self, batch):
        image, niimage, label = self.parse_batch_train(batch)
        stu2 = self.model.only_image_outputs(niimage)
        stu1 = self.model_teacher.only_image_outputs(image)

        with torch.no_grad():
            tea_logits = self.model_teacher(image, stu2)
        output = self.model(niimage, stu1)

        loss_ce = F.cross_entropy(output, label)
        loss_hld = self.cfg.TRAINER.PROMPTKD.KD_WEIGHT * F.kl_div(
            F.log_softmax(output / self.temperature, dim=1),
            F.softmax(tea_logits.detach() / self.temperature, dim=1),
            reduction="batchmean",
        ) * (self.temperature * self.temperature)
        contexts_hr = self.model_teacher.prompt_learner.attribute_contexts(stu1)
        contexts_lr = self.model.prompt_learner.attribute_contexts(stu2)
        loss_lld = self.low_level_distillation(contexts_hr, contexts_lr)
        loss = loss_ce + self.cfg.LOREAL.COEF1 * loss_hld + self.cfg.LOREAL.COEF2 * loss_lld

        self.model_backward_and_update(loss)
        loss_summary = {
            "loss": loss.item(),
            "loss_ce": loss_ce.item(),
            "loss_hld": loss_hld.item(),
            "loss_lld": loss_lld.item(),
            "acc": compute_accuracy(output, label)[0].item(),
        }
        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()
        return loss_summary

'''


def apply_training_step(source_dir):
    path = source_dir / "trainers/coop_loreal.py"
    source = path.read_text(encoding="utf-8")
    start = source.index("    def forward_backward(self, batch):")
    end = source.index("    def federated_avg(", start)
    path.write_text(source[:start] + HISTORICAL_STEP + "\n" + source[end:], encoding="utf-8")
    return baseline.sha256(path)


def source_inputs(reference, previous):
    source_recipe = reference / "recipe.json"
    recipe = json.loads(source_recipe.read_text(encoding="utf-8"))
    previous_recipe = previous / "recipe.json"
    published = json.loads(previous_recipe.read_text(encoding="utf-8"))
    expected = {"source_commit": baseline.REVISION, "reference_recipe_sha256": baseline.sha256(source_recipe),
                "seeds": list(baseline.SEEDS), "shots": baseline.SHOTS, "train_epochs": baseline.EPOCHS,
                "temperature": 1.0}
    if any(published.get(key) != value for key, value in expected.items()):
        raise ValueError(f"前一批的配置与本次对照不符 {previous_recipe}")
    weights = Path(recipe["data_root"]) / "weights/ViT-B-16.pt"
    if baseline.sha256(weights) != baseline.WEIGHT_DIGEST:
        raise ValueError(f"本地 ViT-B/16 权重校验失败 {weights}")
    data_dir = previous / "data"
    for dataset, (images, *metadata) in baseline.DATASETS.items():
        directory = data_dir / dataset
        if not (directory / images).is_dir():
            raise FileNotFoundError(f"源批次图片目录缺失 {directory / images}")
        for name in metadata:
            path = directory / name
            if baseline.sha256(path) != recipe["split_sha256"][f"{dataset}/{name}"]:
                raise ValueError(f"源批次划分文件校验失败 {path}")
    return weights, data_dir, published, baseline.sha256(previous_recipe)


def make_plan(source_dir, data_dir, reference, previous, run_dir, published):
    initial = baseline.author_commands(source_dir, data_dir, reference)
    teachers = {key: baseline.phase_output(group[0]) for key, group in initial.items()}
    previous_plan = table1.training_plan(source_dir, data_dir, previous, teachers)
    next_plan = table1.training_plan(source_dir, data_dir, run_dir, teachers)
    plan, scores, logs, inputs = {}, {}, {}, {}
    for (dataset, seed), teacher in teachers.items():
        key = f"{dataset}/seed{seed}"
        lookup = (RESOLUTION, dataset, seed)
        student = baseline.phase_output(previous_plan[lookup]["stage2"])
        checkpoint = f"prompt_learner/model.pth.tar-{baseline.EPOCHS}"
        teacher_hash = baseline.sha256(teacher / checkpoint)
        if teacher_hash != published["teacher_sha256"][key]:
            raise ValueError(f"教师检查点与前一批不一致 {teacher}")
        cache = data_dir / dataset / "split_fewshot" / f"shot_{baseline.SHOTS}-seed_{seed}.pkl"
        inputs[key] = {
            "teacher_sha256": teacher_hash, "student_sha256": baseline.sha256(student / checkpoint),
            "fewshot_sha256": baseline.sha256(cache),
        }
        options, original_scores = {}, []
        for phase in PHASES:
            log = previous / "logs" / str(RESOLUTION) / key / f"{phase}.log"
            measured = baseline.score(log)
            if measured is None:
                raise ValueError(f"前一批缺少完整评估日志 {log}")
            logs[f"logs/published/{key}/{phase}.log"] = log
            original_scores.append(measured)
            command = next_plan[lookup][phase].copy()
            command[command.index("LOREAL.STAGE2_DIR") + 1] = str(student)
            command += ["LOREAL.COEF_BPD", "0.0"]
            options[phase] = command
            logs[f"logs/historical/{key}/{phase}.log"] = run_dir / "logs/historical" / key / f"{phase}.log"
        plan[key] = options
        scores[key] = tuple(original_scores)
    return plan, scores, logs, inputs


def metrics(base, new):
    return base, new, baseline.harmonic(base, new)


def save_results(run_dir, published, historical, logs):
    paired, comparison = [], []
    for dataset in baseline.DATASETS:
        rows = []
        paper = table1.PAPER_LOREAL[RESOLUTION][dataset]
        for seed in baseline.SEEDS:
            key = f"{dataset}/seed{seed}"
            if key in historical:
                old, replay = metrics(*published[key]), metrics(*historical[key])
                deltas = tuple(a - b for a, b in zip(replay, old))
                paired.append((dataset, seed, *old, *replay, *deltas))
                rows.append((*old, *replay, *deltas))
        means = tuple(map(mean, zip(*rows))) if len(rows) == len(baseline.SEEDS) else ()
        paper_deltas = tuple(x - y for x, y in zip(means[3:6], paper))
        comparison.append((dataset, len(rows), *paper, *(means or ("",) * 9), *(paper_deltas or ("",) * 3)))
    columns = tuple(f"{arm}_{metric}" for arm in ("published", "historical", "delta_pp")
                    for metric in ("base", "new", "h"))
    summary = (
        f"LOREAL {RESOLUTION}×{RESOLUTION} | 已完成 {len(historical)}/{len(published)} 组历史实现对照\n"
        f"训练循环来自作者提交 {HISTORICAL_REVISION}\n"
        "同种子复用前一批教师、低分辨率学生和 few-shot 样本。H 按种子计算后取均值。\n"
    )
    bundle = baseline.REPO / "results" / f"{run_dir.name}.zip"
    bundle.parent.mkdir(parents=True, exist_ok=True)
    temporary = bundle.with_suffix(".tmp")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("summary.txt", summary)
        archive.writestr("scores.csv", baseline.csv_text(("dataset", "seed", *columns), paired))
        archive.writestr("paper_comparison.csv", baseline.csv_text((
            "dataset", "seeds_completed", "paper_base", "paper_new", "paper_h", *columns,
            "historical_vs_paper_base_pp", "historical_vs_paper_new_pp", "historical_vs_paper_h_pp",
        ), comparison))
        archive.write(run_dir / "recipe.json", "recipe.json")
        for name, log in sorted(logs.items()):
            if log.is_file():
                archive.write(log, name)
    temporary.replace(bundle)
    print(f"已完成 {len(historical)}/{len(published)} 组历史实现对照。结果包 {bundle}")


def run_plan(plan, published, logs, worker, env, source_dir, run_dir):
    historical, saved = {}, {}
    for key, phases in plan.items():
        scores = saved[key] = {}
        for phase, command in phases.items():
            destination = baseline.phase_output(command)
            if destination.exists():
                value = baseline.phase_score(destination, phase)
                if value is None or len(scores) != PHASES.index(phase):
                    raise ValueError(f"已保存阶段缺少结果或上游检查点 {destination}")
                scores[phase] = value
        if len(scores) == len(PHASES):
            historical[key] = tuple(scores[phase] for phase in PHASES)

    try:
        for index, (key, phases) in enumerate(plan.items(), 1):
            scores = saved[key]
            for phase, command in phases.items():
                if phase in scores:
                    continue
                print(f"[{index}/{len(plan)}] {key} {phase}")
                log = logs[f"logs/historical/{key}/{phase}.log"]
                value = baseline.run_phase(worker, command, source_dir, log, env, phase)
                if value is None:
                    print(f"待补跑 {key}/{phase}。详见 {log}", file=sys.stderr)
                    break
                scores[phase] = value
            if len(scores) == len(PHASES):
                historical[key] = tuple(scores[phase] for phase in PHASES)
    finally:
        save_results(run_dir, published, historical, logs)
    return 0 if len(historical) == len(plan) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=baseline.REPO / "runs" / baseline.RUN_NAME)
    parser.add_argument("--previous", type=Path, default=baseline.REPO / "runs" / table1.NAME)
    parser.add_argument("--source-zip", type=Path, default=baseline.REPO / f"{baseline.SOURCE_NAME}.zip")
    parser.add_argument("--run-dir", type=Path, default=baseline.REPO / "runs" / NAME)
    args = parser.parse_args()
    reference = args.reference.expanduser().resolve()
    previous = args.previous.expanduser().resolve()
    run_dir = args.run_dir.expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    with (run_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        weights, data_dir, published, previous_hash = source_inputs(reference, previous)
        with tempfile.TemporaryDirectory(prefix=".author-", dir=run_dir) as temporary:
            source_dir = Path(temporary) / baseline.SOURCE_NAME
            baseline.prepare_source(args.source_zip.expanduser(), source_dir)
            trainer_hash = apply_training_step(source_dir)
            plan, scores, logs, inputs = make_plan(source_dir, data_dir, reference, previous, run_dir, published)
            recipe = {
                "source_commit": baseline.REVISION, "training_step_commit": HISTORICAL_REVISION,
                "patched_trainer_sha256": trainer_hash, "launcher_sha256": baseline.sha256(Path(__file__)),
                "comparison_recipe_sha256": previous_hash, "teacher_student_and_fewshot": inputs,
                "resolution": RESOLUTION, "seeds": list(baseline.SEEDS), "train_epochs": baseline.EPOCHS,
                "shots": baseline.SHOTS, "temperature": 1.0, "auxiliary_bridge_weight": 0.0,
            }
            recipe_path = run_dir / "recipe.json"
            if recipe_path.exists() and json.loads(recipe_path.read_text(encoding="utf-8")) != recipe:
                raise ValueError(f"批次的脚本或输入已改变。可用 --run-dir 指定新目录 {run_dir}")
            if not recipe_path.exists():
                baseline.write_json(recipe_path, recipe)
            worker = [sys.executable, str(Path(baseline.__file__).resolve()), "_offline_train", str(weights)]
            subprocess.run(worker, cwd=source_dir, env=env, check=True)
            return run_plan(plan, scores, logs, worker, env, source_dir, run_dir)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyError, OSError, ValueError, BadZipFile, subprocess.CalledProcessError) as error:
        sys.exit(f"对照批跑未完成。{error}")
