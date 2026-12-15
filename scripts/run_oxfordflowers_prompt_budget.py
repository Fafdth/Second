"""用本地 Oxford Flowers 102 独立验证候选类别文本预算。"""

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from compare_oxfordpets_predictions import base_validation_loader, check_alignment, restore_replay_trainer, score_loader, train
from clip import clip
from datasets.oxford_pets import OxfordPets
import run_lowres_fusion_paired as paired
import run_lowres_window_routing as window
import run_oxfordpets_batch as batch


DATASET = "oxford_flowers"
DATASET_CONFIG = "configs/datasets/oxford_flowers.yaml"
SPLIT_FILE = "split_zhou_OxfordFlowers.json"
ARCHIVE_FILE = "102flowers.tgz"
LOGS = (paired.COOP_LOGS, paired.pets.LOREAL_LOGS)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unpack_images(folder, wanted):
    images = folder / "jpg"
    missing = {name for name in wanted if not (images / name).is_file()}
    if not missing:
        return
    archive_path = folder / ARCHIVE_FILE
    if not archive_path.is_file():
        raise FileNotFoundError(f"缺少 {len(missing)} 张图片。请把 102flowers.tgz 放到 {folder}")
    print(f"从本地数据包解压 {len(missing)} 张图片", flush=True)
    with TemporaryDirectory(dir=folder, prefix=".flowers-") as work, tarfile.open(archive_path, "r:gz") as archive:
        staging = Path(work)
        for member in archive:
            parts = Path(member.name).parts
            if len(parts) == 2 and parts[0] == "jpg" and parts[1] in missing and member.isfile():
                with archive.extractfile(member) as source, (staging / parts[1]).open("wb") as target:
                    shutil.copyfileobj(source, target)
        bad = [name for name in missing if not (staging / name).is_file() or not (staging / name).stat().st_size]
        if bad:
            raise ValueError(f"数据包缺少 {len(bad)} 张划分所需的图片，例如 {min(bad)}")
        images.mkdir(exist_ok=True)
        for name in missing:
            (staging / name).replace(images / name)


def prepare_data(data_root):
    folder = data_root / DATASET
    split_path = folder / SPLIT_FILE
    if not split_path.is_file():
        raise FileNotFoundError(f"请放入 CoOp 划分文件 {split_path}")
    raw = json.loads(split_path.read_text(encoding="utf-8"))
    names = [name for split in ("train", "val", "test") for name, _, _ in raw[split]]
    if (not all(raw[split] for split in ("train", "val", "test"))
            or any(Path(name).name != name or not name.lower().endswith(".jpg") for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("Flowers 数据划分为空、含无效图片名或存在重叠")
    unpack_images(folder, names)
    training, validation, tests = OxfordPets.read_split(str(split_path), str(folder / "jpg"))
    _, validation = OxfordPets.subsample_classes(training, validation, subsample="base")
    references = {}
    for split in paired.SPLITS:
        _, items = OxfordPets.subsample_classes(training, tests, subsample=split)
        sorted_items = sorted(items, key=lambda item: item.impath)
        paths = [os.path.relpath(item.impath, data_root) for item in sorted_items]
        if not paths:
            raise ValueError(f"Flowers {split} 测试集为空")
        references[split] = {"labels": [item.label for item in sorted_items],
                             "image_order_sha256": hashlib.sha256(json.dumps(paths).encode()).hexdigest()}
    return validation, references, sha256(split_path)


def training_recipe(split_digest, clip_url):
    recipe = {**batch.RECIPE, "DATASET_CONFIG_FILE": DATASET_CONFIG, "COOP_CTX_INIT_MODE": "semantic",
              "LOREAL_SHARED_GEOMETRY": "False"}
    configs = (DATASET_CONFIG, recipe["BASE_CONFIG_FILE"], recipe["LOREAL_CONFIG_FILE"], "scripts/run_lr_base_new.sh")
    return {"dataset": DATASET, "options": recipe, "epochs": batch.EPOCHS, "attributes": list(batch.ATTRIBUTES),
            "resolution": window.TRAIN_RESOLUTION, "split_sha256": split_digest, "clip_sha256": clip_url.split("/")[-2],
            "config_sha256": {name: sha256(paired.REPO_DIR / name) for name in configs}}


def seed_artifacts(run_dir, seed):
    root = run_dir / "output/CoOp_LOREAL/base2new/train_base" / DATASET
    checkpoints = []
    for idx, stage in enumerate(batch.MODEL_STAGES):
        path = root / f"CoOp_LOREAL_{stage}"
        if idx:
            path /= str(window.TRAIN_RESOLUTION)
        path /= Path(batch.CONFIG) / f"seed{seed}"
        learners = ("prompt_learner", "prompt_learner2") if idx == 2 else ("prompt_learner",)
        checkpoints.extend(path / learner / f"model.pth.tar-{batch.EPOCHS}" for learner in learners)
    log_dir = run_dir / "logs/CoOp_LOREAL" / DATASET / f"res{window.TRAIN_RESOLUTION}" / f"seed{seed}"
    logs = tuple(tuple(log_dir / name for name in names) for names in LOGS)
    if not all(path.is_file() for path in checkpoints):
        return None
    for paths in logs:
        if not all(path.is_file() and re.search(r"accuracy: [0-9.]+%", path.read_text(encoding="utf-8", errors="replace"))
                   for path in paths):
            return None
    fingerprints = {str(path.relative_to(run_dir)): sha256(path) for path in (*checkpoints, *logs[0], *logs[1])}
    return logs, paired.fingerprint(fingerprints)


def train_or_reuse(data_root, run_dir, seed, recipe):
    artifacts = seed_artifacts(run_dir, seed)
    if artifacts is not None:
        print("复用已经完成的 Flowers CoOp 和 LOREAL 检查点", flush=True)
        return artifacts
    env = batch.batch_env(window.TRAIN_RESOLUTION, seed)
    env.update(recipe["options"], DATA_ROOT=str(data_root), DATASET=DATASET, OUTPUT_ROOT=str(run_dir),
               PYTHON=sys.executable, LR_COOP_ONLY="0", LOREAL_ONLY="0")
    batch.run_command(["bash", "scripts/run_lr_base_new.sh"], env)
    artifacts = seed_artifacts(run_dir, seed)
    if artifacts is None:
        raise ValueError(f"Flowers seed {seed} 缺少完整的训练检查点或评估日志")
    return artifacts


@torch.inference_mode()
def calibrate(coop, loreal, validation):
    outputs = [
        score_loader(trainer, base_validation_loader(trainer, validation), None,
                     "Flowers Base validation", keep_scores=True)
        for trainer in (coop, loreal)
    ]
    check_alignment("Flowers Base validation", *outputs)
    targets, scores = paired.paired_scores(*outputs)
    return [paired.fit_temperature(logits, targets)["temperature"] for logits in scores]


def evaluate(run_dir, seed, resolution, logs, data_root, scratch, validation, references, temperatures,
             batch_size, repeats):
    predictions, timings = {}, {}
    for split, coop_log, loreal_log in zip(paired.SPLITS, *logs):
        coop, _, coop_total = restore_replay_trainer(run_dir, coop_log, data_root, scratch)
        loreal, _, loreal_total = restore_replay_trainer(run_dir, loreal_log, data_root, scratch)
        if coop.device != loreal.device or coop.dm.lab2cname != loreal.dm.lab2cname:
            raise ValueError("Flowers CoOp 与 LOREAL 的类别顺序或设备不一致")
        coop.model.eval()
        loreal.model.eval()
        if temperatures is None:
            temperatures = calibrate(coop, loreal, validation)
        shots = int(batch.RECIPE["SHOTS"])
        images, order, labels, digest = window.bench.prepared_images(
            window.input_loader(coop, seed, split, shots, "CoOp", resolution),
            window.input_loader(loreal, seed, split, shots, "CoOp_LOREAL", resolution),
            data_root,
        )
        expected = references[split]
        if (len(labels) != coop_total or len(labels) != loreal_total or images.shape[1:] != (3, resolution, resolution)
                or labels != expected["labels"] or digest != expected["image_order_sha256"]):
            raise ValueError(f"Flowers {split} 的测试图片、标签或输入尺寸与计划不一致")
        print(f"Flowers {resolution}×{resolution} seed {seed} {split}  {len(labels)} 张", flush=True)
        correct, timings[split] = window.time_methods(coop, loreal, images, order, labels, temperatures, batch_size,
                                                      repeats, 0.0, candidate_budget=True, sweep=True)
        predictions[split] = {"labels": labels, "image_order_sha256": digest, "correct": correct}
        del images, coop, loreal
    return {"dataset": DATASET, "seed": seed, "input_resolution": resolution, "temperatures": temperatures,
            "predictions": predictions, "timings": timings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=paired.REPO_DIR.parent / "fgvc-data")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.batch_size, args.repeats) < 1:
        parser.error("--batch-size 和 --repeats 必须为正整数")
    data_root = args.data_root.expanduser().resolve()
    results = paired.REPO_DIR / "results"
    results.mkdir(exist_ok=True)
    destination = results / "oxfordflowers-96-144-prompt-budget.zip"
    os.environ["CLIP_MODEL_DIR"] = str(data_root / "weights")
    with (results / ".oxfordflowers-prompt-budget.lock").open("a") as lock, TemporaryDirectory(prefix="flowers-budget-") as work:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, "Flowers 实验正在执行。\n")
        try:
            clip_url = clip._MODELS["ViT-B/16"]
            clip._download(clip_url)
            validation, references, split_digest = prepare_data(data_root)
            recipe = training_recipe(split_digest, clip_url)
        except paired.EXPECTED_ERRORS as error:
            parser.exit(2, f"本地 Flowers 数据、配方或 CLIP 权重检查失败。{error}\n")
        run_dir = paired.RUNS / f"oxfordflowers-res96-{paired.fingerprint(recipe)}"
        use_cuda = torch.cuda.is_available()
        signature = {
            "protocol": window.SWEEP_PROTOCOL, "datasets": [DATASET], "train_resolution": window.TRAIN_RESOLUTION,
            "input_resolutions": list(window.CANDIDATE_RESOLUTIONS), "prompt_budgets_percent": [12.5, 25, 50],
            "random_class_seed": window.RANDOM_CLASS_SEED, "validation_images": len(validation),
            "device": torch.cuda.get_device_name() if use_cuda else "CPU", "torch": str(torch.__version__),
            "cuda": torch.version.cuda if use_cuda else None, "batch_size": args.batch_size, "repeats": args.repeats,
            "training": recipe, "run": run_dir.name,
        }
        records, failures = window.read_completed(destination, signature), {}
        train.register_custom_modules()
        for seed in paired.SEEDS:
            print(f"Oxford Flowers 102 seed {seed}", flush=True)
            try:
                logs, checkpoint_digest = train_or_reuse(data_root, run_dir, seed, recipe)
                keys = [(resolution, DATASET, seed) for resolution in window.CANDIDATE_RESOLUTIONS]
                for key in keys:
                    if key in records and records[key].get("checkpoints_and_logs") != checkpoint_digest:
                        records.pop(key)
                temperatures = next((records[key]["temperatures"] for key in keys if key in records), None)
                for resolution in window.CANDIDATE_RESOLUTIONS:
                    key = (resolution, DATASET, seed)
                    if key in records:
                        continue
                    row = evaluate(run_dir, seed, resolution, logs, data_root, Path(work), validation, references,
                                   temperatures, args.batch_size, args.repeats)
                    temperatures = row["temperatures"]
                    records[key] = {**row, "checkpoints_and_logs": checkpoint_digest}
                    window.write_bundle(destination, signature, records, failures)
            except KeyboardInterrupt:
                window.write_bundle(destination, signature, records, failures)
                print(f"已保存进度 {destination}")
                return 130
            except paired.EXPECTED_ERRORS as error:
                failures[f"seed {seed}"] = str(error)
                print(f"该组待完成。{error}", file=sys.stderr)
        window.write_bundle(destination, signature, records, failures, final=True)
    total = len(window.CANDIDATE_RESOLUTIONS) * len(paired.SEEDS)
    print(f"结果包 {destination}\n已完成 {len(records)}/{total} 组 Flowers 独立验证", flush=True)
    return int(bool(failures) or len(records) != total)


if __name__ == "__main__":
    raise SystemExit(main())
