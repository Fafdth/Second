#!/usr/bin/env python3
"""Align local Food101 and UCF101 images to the published Table 1 splits."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import tempfile

import run_loreal_paper_table1_remaining as batch


REPO = batch.baseline.REPO
OUTPUT = REPO / "runs" / "loreal-paper-table1-food101-ucf101" / "input-data"


def class_key(name):
    return "".join(character for character in name.casefold() if character.isalnum())


def split_images(split_file):
    split = json.loads(split_file.read_bytes())
    classes = defaultdict(set)
    for section in ("train", "val", "test"):
        records = split[section]
        if not isinstance(records, list) or not records:
            raise ValueError(f"{section} 划分缺少样本")
        for filename, _, _ in records:
            relative = Path(filename)
            if relative.is_absolute() or len(relative.parts) != 2 or ".." in relative.parts:
                raise ValueError(f"划分中的图片路径应为类别目录和文件名 {filename}")
            category, name = relative.parts
            classes[category].add(name)
    return classes


def find_image_links(root, image_dir, classes):
    class_names = {class_key(name): name for name in classes}
    if len(class_names) != len(classes):
        raise ValueError("划分中的类别目录去除空格和下划线后重名")

    candidates = defaultdict(dict)
    scanned = set()
    for current, directories, filenames in os.walk(root, followlinks=True):
        path = Path(current)
        real_path = path.resolve()
        if real_path in scanned:
            directories.clear()
        else:
            scanned.add(real_path)
        category = class_names.get(class_key(path.name))
        if category is not None:
            candidates[category][real_path] = classes[category].intersection(filenames)

    links, missing, ambiguous = {}, [], []
    for category, names in classes.items():
        category_dir = Path(image_dir) / category
        canonical = root / category_dir
        located = {}
        for name in sorted(names):
            expected = canonical / name
            if expected.is_file():
                located[name] = expected.resolve()
                continue
            matches = {
                (path / name).resolve() for path, filenames in candidates[category].items()
                if name in filenames and (path / name).is_file()
            }
            if len(matches) == 1:
                located[name] = matches.pop()
            elif matches:
                ambiguous.append((expected, sorted(matches)))
            else:
                missing.append(expected)
        directories = {image.parent for image in located.values()}
        if len(directories) == 1 and all(name == image.name for name, image in located.items()):
            links[category_dir] = directories.pop()
        else:
            links.update({category_dir / name: image for name, image in located.items()})
    return links, missing, ambiguous


def make_input_dir(output, links):
    if output.exists() or output.is_symlink():
        for relative, target in links.items():
            link = output / relative
            if not link.is_symlink() or link.resolve() != target:
                raise ValueError(f"已有输入目录的链接与当前图片不同 {link}。可指定新的 --output 目录。")
        return

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".organize-", dir=output.parent) as temporary:
        staging = Path(temporary) / "input-data"
        for relative, target in links.items():
            link = staging / relative
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(target, target_is_directory=target.is_dir())
        staging.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=REPO.parent / "fgvc-data")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    data_root = args.data_root.expanduser().resolve()
    output = args.output.expanduser().absolute()
    weight_path = Path("weights/ViT-B-16.pt")
    links = {weight_path: (data_root / weight_path).resolve()}
    errors = []
    if not links[weight_path].is_file():
        errors.append(f"缺少本地权重 {links[weight_path]}")
    for dataset in ("food101", "ucf101"):
        folder, (image_dir,), split_name = batch.DATASETS[dataset]
        dataset_root = data_root / folder
        split_file = dataset_root / split_name
        try:
            classes = split_images(split_file)
            print(f"正在扫描 {dataset_root}", flush=True)
            image_links, missing, ambiguous = find_image_links(dataset_root, image_dir, classes)
            total = sum(map(len, classes.values()))
            print(f"{dataset} 已定位 {total - len(missing) - len(ambiguous)}/{total} 张", flush=True)
            if missing:
                examples = "\n".join(f"  {path}" for path in missing[:4])
                errors.append(f"{dataset} 有 {len(missing)} 张原划分图片未定位，前四个路径如下。\n{examples}")
            if ambiguous:
                expected, matches = ambiguous[0]
                examples = "\n".join(f"  {path}" for path in matches[:4])
                errors.append(f"{dataset} 有 {len(ambiguous)} 张图片存在多个候选。示例 {expected}\n{examples}")
            links.update({Path(folder) / path: target for path, target in image_links.items()})
            links[Path(folder) / split_name] = split_file.resolve()
        except (KeyError, OSError, TypeError, ValueError) as error:
            errors.append(f"无法整理 {dataset}。{error}")
    if errors:
        raise ValueError("\n".join(errors))

    make_input_dir(output, links)
    print(f"两套数据的原划分图片均已定位。输入目录 {output}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as error:
        sys.exit(f"数据整理未完成。\n{error}")
