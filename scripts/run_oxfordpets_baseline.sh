#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
data_root="${DATA_ROOT:-$repo_dir/../fgvc-data}"
pets_dir="$data_root/oxford_pets"

if [[ ! -d "$pets_dir/images" || ! -s "$pets_dir/split_zhou_OxfordPets.json" ]]; then
  printf 'OxfordPets 需要 %s/images/ 和 %s/split_zhou_OxfordPets.json\n' "$pets_dir" "$pets_dir" >&2
  printf '下载步骤见 %s/docs/SECOND_RUN.md\n' "$repo_dir" >&2
  exit 2
fi

DATA_ROOT="$(cd -- "$data_root" && pwd)"
OUTPUT_ROOT="${OUTPUT_ROOT:-$repo_dir/runs/loreal-baseline}"
PYTHON="${PYTHON:-$(command -v python3)}"
export DATA_ROOT OUTPUT_ROOT PYTHON

DATASET=oxford_pets RES="${RES:-96}" SHOTS="${SHOTS:-16}" SEED="${SEED:-1}" \
  exec bash "$repo_dir/scripts/run_lr_base_new.sh"
