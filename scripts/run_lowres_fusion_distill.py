"""复用固定融合教师，批跑两数据集的三种 CoOp 提示词续训。"""

import argparse
import copy
import csv
import fcntl
import hashlib
import io
import json
import math
import os
import sys
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import torch
from torch.nn import functional as F

from compare_oxfordpets_predictions import restore_replay_trainer, train
from dassl.data.data_manager import build_data_loader
from dassl.data.transforms import build_transform
import run_lowres_fusion_paired as paired


PROTOCOL = "lowres-96-single-coop-distillation-v1"
BASELINES = ("CoOp", "full mix_025")
STUDENTS = ("ce_continue", "uniform_kd", "margin_kd")
METHODS = BASELINES + STUDENTS
CONTRASTS = (
    ("ce_continue", "CoOp"), ("uniform_kd", "CoOp"), ("margin_kd", "CoOp"),
    ("margin_kd", "uniform_kd"), ("margin_kd", "full mix_025"),
)
STEPS = 50
LR = 0.002
MOMENTUM = 0.9
KD_WEIGHT = 1.0


def encode_text(prompt, encoder):
    text = encoder(prompt(), prompt.tokenized_prompts)
    return text / text.norm(dim=-1, keepdim=True)


@torch.no_grad()
def encode_images(image, model):
    features = model.image_encoder(image.type(model.dtype))
    return features / features.norm(dim=-1, keepdim=True)


def logits_for(features, scale, text):
    return (scale * features) @ text.t()


def target_margin(logits, labels):
    positive = logits.gather(1, labels[:, None]).squeeze(1)
    other = logits.scatter(1, labels[:, None], float("-inf")).amax(dim=1)
    return positive - other


@torch.no_grad()
def support_cache(anchor, teacher, validation, temperatures):
    dataset = anchor.dm.dataset
    items = dataset.train_x
    held_out = {Path(item.impath).resolve() for item in (*validation, *dataset.val, *dataset.test)}
    if not items or any(Path(item.impath).resolve() in held_out for item in items):
        raise ValueError("基类训练样本为空，或与验证、测试划分重叠")
    if teacher.dm.lab2cname != anchor.dm.lab2cname:
        raise ValueError("两条教师分支的基类顺序不一致")
    if len(temperatures) != 2 or not all(math.isfinite(t) and t > 0 for t in temperatures):
        raise ValueError("固定融合的两个温度无效")

    cfg = anchor.cfg
    loader = build_data_loader(
        cfg, sampler_type="SequentialSampler", data_source=items, batch_size=cfg.DATALOADER.TEST.BATCH_SIZE,
        tfm=build_transform(cfg, is_train=False), is_train=False,
    )
    text = encode_text(anchor.model.prompt_learner, anchor.model.text_encoder)
    scale = anchor.model.logit_scale.exp()
    features, labels, targets, selected = [], [], [], []
    for batch in loader:
        _, image, y = anchor.parse_batch_sas(batch)
        visual = encode_images(image, anchor.model)
        coop = logits_for(visual, scale, text).float() / temperatures[0]
        loreal = teacher.model_inference(image).float() / temperatures[1]
        fusion = (1 - paired.WEIGHT) * coop + paired.WEIGHT * loreal
        mask = (fusion.argmax(dim=1) == y) & (target_margin(fusion, y) > target_margin(coop, y))
        features.append(visual.float())
        labels.append(y)
        targets.append(fusion.softmax(dim=1))
        selected.append(mask)
    return tuple(torch.cat(values) for values in (features, labels, targets, selected))


def fit_contexts(anchor, cache, temperature):
    features, labels, targets, selected = cache
    prompt = copy.deepcopy(anchor.model.prompt_learner).float()
    encoder = copy.deepcopy(anchor.model.text_encoder).float().requires_grad_(False)
    encoder.dtype = torch.float32
    if prompt.ctx.ndim != 2:
        raise ValueError("基类到新类的续训需要共享的 CoOp 提示词")
    initial = prompt.ctx.detach().clone()
    scale = anchor.model.logit_scale.detach().float().exp()
    uniform = torch.ones_like(labels, dtype=torch.float32) / len(labels)
    gate = selected.float() / selected.sum().clamp_min(1)
    weights = (torch.zeros_like(uniform), uniform, gate)
    contexts, losses = {}, {}
    for mode, weight in zip(STUDENTS, weights):
        with torch.no_grad():
            prompt.ctx.copy_(initial)
        optimizer = torch.optim.SGD([prompt.ctx], lr=LR, momentum=MOMENTUM)
        for _ in range(STEPS):
            optimizer.zero_grad(set_to_none=True)
            logits = logits_for(features, scale, encode_text(prompt, encoder))
            ce = F.cross_entropy(logits, labels)
            kl = F.kl_div((logits / temperature).log_softmax(dim=1), targets, reduction="none").sum(dim=1)
            loss = ce + KD_WEIGHT * temperature ** 2 * (kl * weight).sum()
            if not torch.isfinite(loss):
                raise ValueError(f"{mode} 续训得到非有限损失")
            loss.backward()
            optimizer.step()
        contexts[mode] = prompt.ctx.detach().cpu().clone()
        losses[mode] = float(loss.detach())
    return contexts, {"support_total": len(labels), "selected": int(selected.sum()), "last_loss": losses}


def load_source(source, index, data_root, scratch, seed, recipe, stage_runs=None):
    trainer, correct, total = restore_replay_trainer(
        source.run, source.logs[index], data_root, scratch, stage_runs=stage_runs,
    )
    cfg = trainer.cfg
    if (cfg.SEED, cfg.LOREAL.TOSIZE, cfg.DATASET.NUM_SHOTS, cfg.DATASET.SUBSAMPLE_CLASSES) != (
        seed, 96, recipe["shots"], paired.SPLITS[index],
    ) or (correct, total) != tuple(source.counts[index]):
        raise ValueError("续训检查点与原实验的种子、分辨率、样本划分或记录成绩不一致")
    return trainer


@torch.no_grad()
def evaluate_contexts(anchor, contexts, reference, data_root):
    loader = anchor.val_loader if anchor.cfg.TEST.SPLIT == "val" else anchor.test_loader
    if loader is None:
        loader = anchor.test_loader
    paths, labels, features = [], [], []
    for batch in loader:
        _, image, y = anchor.parse_batch_sas(batch)
        paths.extend(batch["impath"])
        labels.append(y)
        features.append(encode_images(image, anchor.model))
    order = sorted(range(len(paths)), key=paths.__getitem__)
    digest = hashlib.sha256(json.dumps([os.path.relpath(paths[i], data_root) for i in order]).encode()).hexdigest()
    y = torch.cat(labels)[order]
    if digest != reference["image_order_sha256"] or y.tolist() != reference["labels"]:
        raise ValueError("当前测试图片与配对复评结果不一致")
    visual = torch.cat(features)[order]
    model = anchor.model
    scale = model.logit_scale.exp()
    correct = {mode: reference["correct"][mode] for mode in BASELINES}
    for mode, context in contexts.items():
        model.prompt_learner.ctx.copy_(context)
        text = encode_text(model.prompt_learner, model.text_encoder)
        correct[mode] = (logits_for(visual, scale, text).argmax(dim=1) == y).int().tolist()
    return {"image_order_sha256": digest, "labels": y.tolist(), "correct": correct}


def run_seed(dataset, seed, data_root, validation, recipe, job, reference, scratch, run_dir):
    teacher_run, sources = job
    coop = sources["CoOp"]
    stage_runs = {"STAGE1_DIR": teacher_run, "STAGE2_DIR": coop.run}
    anchor = load_source(coop, 0, data_root, scratch, seed, recipe)
    teacher = load_source(sources["full"], 0, data_root, scratch, seed, recipe, stage_runs)
    temperatures = reference["temperature"]["full"]
    cache = support_cache(anchor, teacher, validation, temperatures)
    del teacher
    contexts, training = fit_contexts(anchor, cache, temperatures[0])
    predictions = {"base": evaluate_contexts(anchor, contexts, reference["predictions"]["base"], data_root)}
    del anchor, cache
    unseen = load_source(coop, 1, data_root, scratch, seed, recipe)
    predictions["new"] = evaluate_contexts(unseen, contexts, reference["predictions"]["new"], data_root)
    out = run_dir / dataset / f"seed{seed}-contexts.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(".tmp")
    torch.save(contexts, temporary)
    temporary.replace(out)
    return {"dataset": dataset, "seed": seed, "training": training, "predictions": predictions}


def write_bundle(destination, signature, records, failures):
    total = len(paired.DATASETS) * len(paired.SEEDS)
    summary = [
        "96×96 固定融合到单分支 CoOp 的蒸馏试验", f"已完成 {len(records)}/{total} 组单分支蒸馏。",
        f"三种学生均从同一语义 CoOp 出发，在基类少样本支持集做 {STEPS} 步全批量 SGD，只更新共享提示词。",
        "ce_continue 使用交叉熵。uniform_kd 加入全样本融合蒸馏。margin_kd 在融合判对且正确类间隔增加的样本上蒸馏。",
        "两种蒸馏都对参与样本取平均。固定融合及 CoOp 成绩来自同批配对复评。",
        "H 先逐种子计算后平均。区间来自按类别分层、跨方法及种子共享图像抽样的配对 bootstrap。",
    ]
    table = io.StringIO(newline="")
    writer = csv.writer(table)
    writer.writerow(("dataset", "seed", "method", "base_pct", "new_pct", "h_pct"))
    comparisons = {}
    for dataset in paired.DATASETS:
        rows = [records[dataset, seed] for seed in paired.SEEDS if (dataset, seed) in records]
        summary.append(f"\n{dataset}  {len(rows)}/{len(paired.SEEDS)} 个种子")
        for row in rows:
            training = row["training"]
            summary.append(f"  seed {row['seed']} 间隔筛选保留 {training['selected']}/{training['support_total']} 张训练图")
            for mode in METHODS:
                scores = paired.seed_rates(row, mode)
                writer.writerow((dataset, row["seed"], mode, *(f"{value:.6f}" for value in scores)))
        if len(rows) == len(paired.SEEDS):
            for mode in METHODS:
                base, new, h = map(mean, zip(*(paired.seed_rates(row, mode) for row in rows)))
                summary.append(f"  {mode:<16} Base={base:.2f}  New={new:.2f}  H={h:.2f}")
            comparisons[dataset] = paired.paired_h(rows, METHODS, CONTRASTS)
            for item in comparisons[dataset]:
                lo, hi = item["ci95_h_pp"]
                summary.append(f"  {item['method']} 相对 {item['control']} ΔH={item['delta_h_pp']:+.2f} pp"
                               f"（95% 区间 {lo:+.2f} 至 {hi:+.2f} pp）")
    summary.extend(f"\n待完成 {key}  {reason}" for key, reason in failures.items())
    payload = {"source": signature, "completed": list(records.values()), "contrasts": comparisons}
    with TemporaryDirectory(dir=destination.parent, prefix=".lowres-distill-") as work:
        temporary = Path(work) / destination.name
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("batch_summary.txt", "\n".join(summary) + "\n")
            archive.writestr("scores.csv", table.getvalue().encode("utf-8-sig"))
            archive.writestr("details.json", json.dumps(payload, separators=(",", ":")))
        temporary.replace(destination)


def load_records(destination, signature):
    if destination.is_file():
        try:
            with ZipFile(destination) as archive:
                data = json.loads(archive.read("details.json"))
            if data["source"] == signature:
                return {(row["dataset"], row["seed"]): row for row in data["completed"]}
        except paired.EXPECTED_ERRORS as error:
            print(f"读取已有蒸馏结果失败 {error}", file=sys.stderr)
    return {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    results = paired.REPO_DIR / "results"
    parser.add_argument("--data-root", type=Path, default=paired.REPO_DIR.parent / "fgvc-data")
    parser.add_argument("--paired-bundle", type=Path, default=results / "lowres-96-fusion-paired.zip")
    parser.add_argument("--aircraft-prompt-bundle", type=Path, default=results / "fgvc-aircraft-96-loreal-prompt-init.zip")
    parser.add_argument("--aircraft-loss-bundle", type=Path, default=results / "fgvc-aircraft-96-loreal-loss-ablation.zip")
    parser.add_argument("--oxfordpets-bundle", type=Path, default=results / "oxfordpets-96-hld-validation.zip")
    args = parser.parse_args()
    data_root = args.data_root.expanduser().resolve()
    bundles = tuple(path.expanduser() for path in (args.aircraft_prompt_bundle, args.aircraft_loss_bundle, args.oxfordpets_bundle))
    reference_path = args.paired_bundle.expanduser()
    destination = results / "lowres-96-single-coop-distillation.zip"
    if any(path.resolve() == destination.resolve() for path in (reference_path, *bundles)):
        parser.exit(2, "请为输入与输出结果包使用不同的路径。\n")
    results.mkdir(exist_ok=True)
    os.environ["CLIP_MODEL_DIR"] = str(data_root / "weights")
    with (results / ".lowres-fusion-distill.lock").open("a") as lock, TemporaryDirectory(prefix="lowres-fusion-distill-") as work:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, "单分支蒸馏正在执行。\n")
        try:
            clip_url = paired.aircraft.clip._MODELS["ViT-B/16"]
            paired.aircraft.clip._download(clip_url)
            with ZipFile(reference_path) as archive:
                raw = archive.read("details.json")
            reference = json.loads(raw)
            control = {(row["dataset"], row["seed"]): row for row in reference["completed"]}
            if (reference["protocol"] != paired.PROTOCOL or reference["weight"] != paired.WEIGHT
                    or set(control) != {(dataset, seed) for dataset in paired.DATASETS for seed in paired.SEEDS}):
                raise ValueError("配对复评结果包的协议、融合权重或六组成绩不完整")
            prepared = {}
            for dataset in paired.DATASETS:
                scratch = Path(work) / dataset
                scratch.mkdir()
                if dataset == "fgvc_aircraft":
                    validation, recipe, digest, jobs = paired.read_aircraft(data_root, *bundles[:2], scratch, clip_url)
                else:
                    validation, recipe, digest, jobs = paired.read_oxford(data_root, bundles[2], scratch)
                if paired.dataset_signature(dataset, recipe, digest, jobs) != reference["signatures"][dataset]:
                    raise ValueError(f"{dataset} 的检查点或配方与配对复评不一致")
                prepared[dataset] = (validation, recipe, jobs, scratch)
        except paired.EXPECTED_ERRORS as error:
            parser.exit(2, f"离线数据、结果包或检查点核对失败 {error}\n")

        signature = {"protocol": PROTOCOL, "reference_sha256": hashlib.sha256(raw).hexdigest(),
                     "steps": STEPS, "lr": LR, "momentum": MOMENTUM, "kd_weight": KD_WEIGHT}
        run_dir = paired.RUNS / f"lowres-res96-fusion-distill-{paired.fingerprint(signature)}"
        train.register_custom_modules()
        records, failures = load_records(destination, signature), {}
        for dataset, (validation, recipe, jobs, scratch) in prepared.items():
            for seed in paired.SEEDS:
                key = (dataset, seed)
                print(f"{dataset} seed {seed}", flush=True)
                if key in records:
                    print("复用已完成的蒸馏和评估", flush=True)
                    continue
                try:
                    records[key] = run_seed(dataset, seed, data_root, validation, recipe, jobs[seed], control[key], scratch, run_dir)
                except KeyboardInterrupt:
                    write_bundle(destination, signature, records, failures)
                    print(f"已保存进度 {destination}")
                    return 130
                except paired.EXPECTED_ERRORS as error:
                    failures[f"{dataset} seed {seed}"] = str(error)
                    print(f"该组待完成。{error}", file=sys.stderr)
                write_bundle(destination, signature, records, failures)
        write_bundle(destination, signature, records, failures)
    total = len(paired.DATASETS) * len(paired.SEEDS)
    print(f"结果包 {destination}\n已完成 {len(records)}/{total} 组单分支蒸馏", flush=True)
    return int(len(records) != total)


if __name__ == "__main__":
    sys.exit(main())
