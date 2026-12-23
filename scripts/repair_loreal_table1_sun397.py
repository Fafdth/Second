#!/usr/bin/env python3
"""Decode the prepared SUN397 split and replace damaged links with archive originals."""

import argparse
import fcntl
import json
from pathlib import Path
import sys
import tarfile
import tempfile

from PIL import Image

from prepare_loreal_table1_sun397 import DATA_ROOT, read_split, restore_from_archive
from run_loreal_paper_table1_remaining import DATASETS, baseline


RUN_DIR = baseline.REPO / "runs" / "loreal-paper-table1-stanford_cars-sun397"
ARCHIVE = DATA_ROOT / "sun397" / "SUN397.tar.gz"


def image_problem(path):
    try:
        with Image.open(path) as image:
            image.convert("RGB").close()
    except (Image.DecompressionBombError, OSError, SyntaxError, ValueError) as error:
        return str(error)
    return None


def find_damaged(image_dir, required):
    damaged = []
    total = len(required)
    print(f"正在逐张解码 SUN397 固定划分的 {total:,} 张图", flush=True)
    for index, relative in enumerate(sorted(required), 1):
        problem = image_problem(image_dir / relative)
        if problem is not None:
            damaged.append(relative)
            if len(damaged) <= 5:
                print(f"解码失败 {relative}。{problem}", flush=True)
        if index % 2000 == 0 or index == total:
            print(f"已检查 {index:,}/{total:,} 张，发现坏图 {len(damaged):,} 张", flush=True)
    return damaged


def replace_link(link, target):
    with tempfile.TemporaryDirectory(prefix=".sun397-link-", dir=link.parent) as temporary:
        staged = Path(temporary) / "image-link"
        staged.symlink_to(target)
        staged.replace(link)


def repair_images(image_dir, archive_path, repair_dir, damaged):
    for relative in damaged:
        link = image_dir / relative
        if not link.is_symlink() or link.parent.resolve() != link.parent:
            raise ValueError(f"需要修复的路径应是独立的输入链接 {link}")
    repair_dir.mkdir(parents=True, exist_ok=True)
    ready, pending = {}, []
    for relative in damaged:
        cached = repair_dir / relative
        if cached.is_file() and image_problem(cached) is None:
            ready[relative] = cached.resolve()
        else:
            pending.append(relative)

    if pending:
        with tempfile.TemporaryDirectory(prefix=".sun397-repair-", dir=repair_dir) as temporary:
            recovered = restore_from_archive(archive_path, Path(temporary), pending)
            for relative, staged in recovered.items():
                problem = image_problem(staged)
                if problem is not None:
                    print(f"压缩包中的原图也无法解码 {relative}。{problem}", flush=True)
                    continue
                destination = repair_dir / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                staged.replace(destination)
                ready[relative] = destination.resolve()

    for relative, target in ready.items():
        replace_link(image_dir / relative, target)
    print(f"坏图修复完成 {len(ready)}/{len(damaged)} 张", flush=True)
    unresolved = [relative for relative in damaged if relative not in ready]
    if unresolved:
        examples = ", ".join(map(str, unresolved[:5]))
        raise ValueError(f"仍有 {len(unresolved)} 张图片需要可解码的原文件。示例 {examples}")


def repair_batch(run_dir, archive_path):
    recipe = json.loads((run_dir / "recipe.json").read_bytes())
    data_root = Path(recipe["data_root"]).resolve()
    folder, (images,), split = DATASETS["sun397"]
    split_path = data_root / folder / split
    if baseline.sha256(split_path) != recipe["split_sha256"][f"{folder}/{split}"]:
        raise ValueError(f"SUN397 划分与已保存的批次不一致 {split_path}")
    image_dir = data_root / folder / images
    required = read_split(split_path)
    damaged = find_damaged(image_dir, required)
    if damaged:
        repair_images(image_dir, archive_path, data_root.parent / "sun397-repaired", damaged)
    print(f"SUN397 原划分的 {len(required):,} 张图均可解码。批次输入目录 {data_root}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    with (run_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        repair_batch(run_dir, args.archive.expanduser().resolve())


if __name__ == "__main__":
    try:
        main()
    except BlockingIOError:
        sys.exit("已有进程正在使用此批次目录。")
    except (EOFError, KeyError, OSError, RuntimeError, TypeError, ValueError, tarfile.TarError) as error:
        sys.exit(f"SUN397 坏图检查未完成。{error}")
