#!/usr/bin/env bash
set -euo pipefail

if [[ "${LOREAL_OFFLINE_ACTIVE:-}" == "1" ]]; then
  printf '离线入口被重复调用。请检查 scripts/run_lr_base_new.sh 是否被替换。\n' >&2
  exit 2
fi
export LOREAL_OFFLINE_ACTIVE=1

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
resume_dir=""
if [[ "${1:-}" == "--resume" || "${1:-}" == "--reuse-baselines" ]]; then
  source_dir="$(cd -- "${2:?请指定已有的实验目录}" && pwd)"
  if [[ ! -d "$source_dir/output" ]]; then
    printf '找不到已有的训练输出 %s/output\n' "$source_dir" >&2
    exit 2
  fi
  if [[ "$1" == "--reuse-baselines" ]]; then
    export LOREAL_BASELINE_RUN_DIR="$source_dir"
    export FORCE=False RESET_LOREAL=0
  else
    resume_dir="$source_dir"
  fi
  shift 2
fi
data_root="$(cd -- "${1:-$repo_dir/../fgvc-data}" && pwd)"
PYTHON="${PYTHON:-$(command -v python3)}"
export DATA_ROOT="$data_root"
export CLIP_MODEL_DIR="$data_root/weights"
export PYTHON PYTHONUNBUFFERED=1
cd "$repo_dir"

"$PYTHON" - <<'PY'
import os
from pathlib import Path

import train
from clip import clip
from datasets.oxford_pets import OxfordPets

pets_dir = Path(os.environ["DATA_ROOT"]) / "oxford_pets"
train_data, val_data, test_data = OxfordPets.read_split(
    str(pets_dir / "split_zhou_OxfordPets.json"),
    str(pets_dir / "images"),
)
if not all((train_data, val_data, test_data)):
    raise ValueError("OxfordPets requires nonempty train, val, and test splits")
print(f"OxfordPets images verified: {len(train_data)} train, {len(val_data)} val, {len(test_data)} test")

checkpoint = clip._download(clip._MODELS["ViT-B/16"])
print(f"Local CLIP checkpoint verified: {checkpoint}")
PY

run_history="$repo_dir/runs/history"
mkdir -p "$run_history"
OUTPUT_ROOT="$(mktemp -d "$run_history/loreal-offline-XXXXXX")"
if [[ -n "$resume_dir" ]]; then
  cp -a -- "$resume_dir/output" "$OUTPUT_ROOT/"
  export FORCE=False RESET_LOREAL=0
  printf '已从 %s 复制训练检查点\n' "$resume_dir"
fi
export OUTPUT_ROOT
printf '本次离线实验的输出目录为 %s\n' "$OUTPUT_ROOT"

DATASET=oxford_pets bash "$repo_dir/scripts/run_lr_base_new.sh"
"$PYTHON" "$repo_dir/scripts/export_oxfordpets_results.py" "$OUTPUT_ROOT"
