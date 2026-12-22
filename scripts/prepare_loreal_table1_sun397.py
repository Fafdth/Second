#!/usr/bin/env python3
"""Locate the original split images in a locally extracted SUN397 dataset."""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys

from prepare_loreal_table1_food_ucf import make_input_dir
from run_loreal_paper_table1_remaining import DATASETS, baseline


DATA_ROOT = baseline.REPO.parent / "fgvc-data"
OUTPUT = baseline.REPO / "runs" / "loreal-paper-table1-stanford_cars-sun397" / "input-data"


def read_split(path):
    split = json.loads(path.read_bytes())
    required = set()
    for section in ("train", "val", "test"):
        if not isinstance(split[section], list) or not split[section]:
            raise ValueError(f"{section} 划分缺少样本 {path}")
        for name, _, _ in split[section]:
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts or not relative.name:
                raise ValueError(f"划分中的图片路径无效 {name}")
            required.add(relative)
    return required


def locate_images(dataset_root, image_dir, required):
    canonical = dataset_root / image_dir
    located = {relative: (canonical / relative).resolve() for relative in required
               if (canonical / relative).is_file()}
    pending = required - located.keys()
    if not pending:
        return located

    print(f"标准路径已找到 {len(located)}/{len(required)} 张，正在扫描 {dataset_root}", flush=True)
    names = {relative.stem.casefold() for relative in pending}
    candidates = defaultdict(set)
    image_count = 0
    for directory, _, files in os.walk(dataset_root):
        path = Path(directory)
        for name in files:
            file = Path(name)
            if file.suffix.casefold() not in (".jpg", ".jpeg"):
                continue
            image_count += 1
            if file.stem.casefold() in names and (path / file).is_file():
                candidates[file.stem.casefold()].add((path / file).resolve())

    split_name_counts = Counter(relative.stem.casefold() for relative in required)
    missing, ambiguous = [], []
    for relative in sorted(pending):
        stem = relative.stem.casefold()
        options = candidates[stem]
        exact = {path for path in options if path.parts[-len(relative.parts):] == relative.parts}
        # SUN397 names can identify a flattened image when they are unique in both lists.
        matches = exact or (options if split_name_counts[stem] == 1 else set())
        if len(matches) == 1:
            located[relative] = next(iter(matches))
        elif options:
            ambiguous.append(relative)
        else:
            missing.append(relative)

    print(f"已扫描 {image_count} 张 JPEG，原划分已定位 {len(located)}/{len(required)} 张", flush=True)
    if missing or ambiguous:
        errors = []
        if missing:
            errors.append(f"原划分图片未定位 {len(missing)} 张。示例 {', '.join(map(str, missing[:4]))}")
        if ambiguous:
            errors.append(f"图片存在多个候选或原编号重名 {len(ambiguous)} 张。示例 {', '.join(map(str, ambiguous[:4]))}")
        raise ValueError("\n".join(errors))
    return located


def image_links(destination, images):
    relative, path = next(iter(images.items()))
    if path.parts[-len(relative.parts):] == relative.parts:
        root = path.parents[len(relative.parts) - 1]
        if all(root / relative == path for relative, path in images.items()):
            return {destination: root}
    return {destination / relative: path for relative, path in images.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    data_root = args.data_root.expanduser().resolve()
    output = args.output.expanduser().absolute()
    folder, (image_dir,), split_name = DATASETS["sun397"]
    dataset_root = data_root / folder
    split = dataset_root / split_name
    print(f"正在核对 SUN397 固定划分 {split}", flush=True)
    images = locate_images(dataset_root, image_dir, read_split(split))
    links = image_links(Path(folder) / image_dir, images)
    links.update({
        Path(folder) / split_name: split.resolve(),
        Path("stanford_cars"): (data_root / "stanford_cars").resolve(),
        Path("weights/ViT-B-16.pt"): (data_root / "weights/ViT-B-16.pt").resolve(),
    })
    for relative, target in links.items():
        if not target.exists():
            raise ValueError(f"缺少本地输入 {relative} {target}")
    make_input_dir(output, links)
    print(f"SUN397 原划分的 {len(images)} 张图均已找到。两套数据入口 {output}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        sys.exit(f"SUN397 整理未完成。{error}")
