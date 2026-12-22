#!/usr/bin/env python3
"""Locate the original split images and restore missing ones from a local SUN397 archive."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tarfile
import tempfile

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


def restore_image(archive, member, destination, root):
    if not destination.resolve().is_relative_to(root):
        raise ValueError(f"图片路径超出了 SUN397 目录 {destination}")
    if destination.is_file():
        return destination.resolve()
    if destination.exists() or destination.is_symlink():
        raise ValueError(f"已有路径无法写入图片 {destination}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".sun397-image-", dir=destination.parent) as temporary:
        staged = Path(temporary) / "image.part"
        with archive.extractfile(member) as source, staged.open("wb") as output:
            shutil.copyfileobj(source, output, length=1024 * 1024)
            if output.tell() != member.size:
                raise ValueError(f"压缩包中的图片内容不完整 {member.name}")
        if not destination.is_file():
            if destination.exists() or destination.is_symlink():
                raise ValueError(f"已有路径无法写入图片 {destination}")
            staged.rename(destination)
    return destination.resolve()


def restore_from_archive(archive_path, recovery_dir, missing):
    by_name = defaultdict(list)
    for relative in missing:
        by_name[relative.name].append(relative)
    recovery_dir = recovery_dir.resolve()
    print(f"正在检查补图目录 {recovery_dir}", flush=True)
    recovery_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".sun397-write-check-", dir=recovery_dir) as temporary:
        (Path(temporary) / "check").write_bytes(b"SUN397\n")

    restored = {}
    size = archive_path.stat().st_size
    print(f"正在顺序读取 {archive_path}（{size:,} 字节），待补 {len(missing)} 张图片", flush=True)
    with gzip.open(archive_path, "rb") as stream, tarfile.open(fileobj=stream, mode="r|", bufsize=1024 * 1024) as archive:
        for index, member in enumerate(archive, 1):
            if index % 10000 == 0:
                print(f"已检查 {index} 个压缩包条目，已补 {len(restored)}/{len(missing)} 张", flush=True)
            path = PurePosixPath(member.name)
            if not member.isfile() or path.is_absolute() or ".." in path.parts:
                continue
            matches = [relative for relative in by_name.get(path.name, ())
                       if path.parts[-len(relative.parts):] == relative.parts]
            if len(matches) != 1 or matches[0] in restored:
                continue
            relative = matches[0]
            restored[relative] = restore_image(archive, member, recovery_dir / relative, recovery_dir)
            if len(restored) % 250 == 0 or len(restored) == len(missing):
                print(f"已从压缩包补出 {len(restored)}/{len(missing)} 张图片", flush=True)
            if len(restored) == len(missing):
                break
    print(f"压缩包补图完成，已补 {len(restored)}/{len(missing)} 张", flush=True)
    return restored


def locate_images(dataset_root, image_dir, required, recovery_dir=None):
    canonical = dataset_root / image_dir
    roots = (recovery_dir, canonical) if recovery_dir and recovery_dir != canonical else (canonical,)
    located = {}
    for relative in required:
        for root in roots:
            candidate = root / relative
            if candidate.is_file():
                located[relative] = candidate.resolve()
                break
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
    archive_path = dataset_root / f"{image_dir}.tar.gz"
    if missing and archive_path.is_file():
        restored = restore_from_archive(archive_path, roots[0], missing)
        located.update(restored)
        missing = [relative for relative in missing if relative not in restored]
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
    parser.add_argument("--recovery-dir", type=Path, help="Write recovered images to a separate directory")
    args = parser.parse_args()
    data_root = args.data_root.expanduser().resolve()
    output = args.output.expanduser().absolute()
    folder, (image_dir,), split_name = DATASETS["sun397"]
    dataset_root = data_root / folder
    split = dataset_root / split_name
    recovery_dir = args.recovery_dir.expanduser().resolve() if args.recovery_dir else None
    print(f"正在核对 SUN397 固定划分 {split}", flush=True)
    images = locate_images(dataset_root, image_dir, read_split(split), recovery_dir)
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
    except (EOFError, KeyError, OSError, RuntimeError, TypeError, ValueError, tarfile.TarError) as error:
        sys.exit(f"SUN397 整理未完成。{error}")
