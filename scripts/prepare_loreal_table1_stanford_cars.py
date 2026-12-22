#!/usr/bin/env python3
"""Restore the original Stanford Cars split filenames from the flat local ZIP.

The adjacent reference table joins the original cars_annos.mat and the
train/test annotations by the official split, class, and bounding box.
The photographs are verified against jhpohovey/StanfordCars-Dataset at
c7421951b5a2292c8951ef69394231be7fc32474 using the repository's Git blob IDs.
"""

import argparse
from collections import Counter
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
from typing import NamedTuple
from zipfile import BadZipFile, ZipFile


DATA_ROOT = Path(__file__).resolve().parents[2] / "fgvc-data"
REFERENCE = Path(__file__).resolve().with_name("stanford_cars_original_files.csv")
PARTITION_SIZES = {"cars_train": 8144, "cars_test": 8041}


class Image(NamedTuple):
    member: str
    label: int
    size: int
    blob: str


def read_index(path):
    images = {}
    members = set()
    with path.open(encoding="utf-8-sig", newline="") as table:
        for row in csv.DictReader(table):
            relative, member = row["relative_path"], row["archive_file"]
            label, size = int(row["label"]), int(row["bytes"])
            blob = row["git_blob"]
            if (
                not re.fullmatch(r"cars_(train|test)/[0-9]{5}\.jpg", relative)
                or not re.fullmatch(r"data/[0-9]{6}\.jpg", member)
                or not re.fullmatch(r"[0-9a-f]{40}", blob)
                or not 0 <= label < 196 or size <= 0
                or Path(relative) in images or member in members
            ):
                raise ValueError(f"对照表中的图片记录无效 {relative} {member}")
            images[Path(relative)] = Image(member, label, size, blob)
            members.add(member)
    if Counter(path.parts[0] for path in images) != PARTITION_SIZES:
        raise ValueError(f"图片对照表不完整 {path}")
    return images


def check_split(path, images):
    split = json.loads(path.read_bytes())
    seen = set()
    for section, partition in (("train", "cars_train"), ("val", "cars_train"), ("test", "cars_test")):
        records = split[section]
        if not isinstance(records, list) or not records:
            raise ValueError(f"划分中缺少 {section} 样本 {path}")
        for filename, label, _ in records:
            relative = Path(filename)
            if relative in seen or relative not in images or relative.parts[0] != partition:
                raise ValueError(f"划分中的图片路径异常 {section} {filename}")
            if images[relative].label != label:
                raise ValueError(f"划分标签与原始标注不符 {section} {filename}")
            seen.add(relative)
    print(f"已核对原划分中的 {len(seen)} 条图片记录", flush=True)


def verify_image(data, image, source):
    fingerprint = hashlib.sha1(f"blob {len(data)}\0".encode("ascii"))
    fingerprint.update(data)
    if len(data) != image.size or fingerprint.hexdigest() != image.blob:
        raise ValueError(f"图片内容与原始快照不符 {source}")


def archive_entries(archive, images):
    names = Counter(archive.namelist())
    entries = []
    for relative, image in images.items():
        if names[image.member] != 1:
            raise ValueError(f"ZIP 中的图片缺失或重名 {image.member}")
        info = archive.getinfo(image.member)
        if info.file_size != image.size:
            raise ValueError(f"ZIP 中的图片大小与原始快照不符 {image.member}")
        entries.append((relative, image, info))
    # Read in ZIP order to avoid seeking across the image archive for every file.
    return sorted(entries, key=lambda entry: entry[2].header_offset)


def prepare_images(directory, archive_path, images):
    print(f"正在读取 {archive_path}", flush=True)
    with ZipFile(archive_path) as archive:
        entries = archive_entries(archive, images)
        with tempfile.TemporaryDirectory(prefix=".cars-prepare-", dir=directory) as temporary:
            staging = Path(temporary)
            pending = []
            for number, (relative, image, info) in enumerate(entries, 1):
                destination = directory / relative
                if destination.exists() or destination.is_symlink():
                    verify_image(destination.read_bytes(), image, destination)
                else:
                    data = archive.read(info)
                    verify_image(data, image, info.filename)
                    staged_path = staging / relative
                    staged_path.parent.mkdir(exist_ok=True)
                    staged_path.write_bytes(data)
                    pending.append(relative)
                if number % 2000 == 0 or number == len(entries):
                    print(f"已核对原图 {number}/{len(entries)} 张", flush=True)
            for relative in pending:
                destination = directory / relative
                destination.parent.mkdir(exist_ok=True)
                if destination.exists() or destination.is_symlink():
                    verify_image(destination.read_bytes(), images[relative], destination)
                else:
                    (staging / relative).rename(destination)
    return len(pending)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    args = parser.parse_args()
    directory = args.data_root.expanduser().resolve() / "stanford_cars"
    images = read_index(REFERENCE)
    with (directory / ".prepare-loreal-cars.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_split(directory / "split_zhou_StanfordCars.json", images)
        written = prepare_images(directory, directory / "stanford_cars.zip", images)
    print(f"StanfordCars 原图核对完成，新解压 {written} 张。")


if __name__ == "__main__":
    try:
        main()
    except BlockingIOError:
        sys.exit("已有进程正在整理 StanfordCars 图片。")
    except (BadZipFile, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        sys.exit(f"StanfordCars 整理未完成。{error}")
