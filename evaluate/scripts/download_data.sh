#!/bin/bash
# Download the evaluation data and the third-party evaluation code into <data_root> and third_party/.
# usage: bash evaluate/scripts/download_data.sh <data_root> [benchmark ...]
#   benchmarks: mmmu refcoco diode nyuv2_normals geneval (default: all)
# Run from the repository root. Needs wget, git, unzip and the Python environment of evaluate/requirements.txt.
set -euo pipefail
DATA=${1:?usage: download_data.sh <data_root> [benchmark ...]}; shift || true
WHAT=${*:-mmmu refcoco diode nyuv2_normals geneval}
mkdir -p "$DATA" third_party

BAGEL_COMMIT=a2fa77dd8caeefc41e6607ae0ec17408d3f4ee9f      # ByteDance-Seed/Bagel
MARIGOLD_COMMIT=2bfbdeae5d10a50b71f1ba20c865d46e480f6010   # prs-eth/Marigold
BAGEL_RAW=https://raw.githubusercontent.com/ByteDance-Seed/Bagel/$BAGEL_COMMIT
MARIGOLD_DATA=https://share.phys.ethz.ch/~pf/bingkedata/marigold

fetch() {
  local dst=$1 url=$2
  if [[ ! -s "$dst" ]]; then
    wget --tries=5 --timeout=60 --retry-connrefused -c -O "$dst.part" "$url"
    test -s "$dst.part"
    mv "$dst.part" "$dst"
  fi
}

marigold() {
  if [ ! -d third_party/Marigold ]; then
    git clone https://github.com/prs-eth/Marigold.git third_party/Marigold
    git -C third_party/Marigold checkout -q "$MARIGOLD_COMMIT"
  fi
  if [[ $(git -C third_party/Marigold rev-parse HEAD) != "$MARIGOLD_COMMIT" ]]; then
    echo "Marigold revision mismatch. Expected $MARIGOLD_COMMIT in third_party/Marigold" >&2
    exit 1
  fi
}

for b in $WHAT; do
  case $b in
  mmmu)
    # cache validation parquet files from MMMU/MMMU at the pinned revision; answers from BAGEL
    mkdir -p "$DATA/mmmu"
    fetch "$DATA/mmmu/answer_dict_val.json" $BAGEL_RAW/eval/vlm/eval/mmmu/answer_dict_val.json
    python - "$DATA/mmmu" <<'MMMU'
import sys
from huggingface_hub import snapshot_download
from evaluate.benchmarks.mmmu import MMMU_REPO, MMMU_REVISION
snapshot_download(MMMU_REPO, repo_type="dataset", revision=MMMU_REVISION,
                  allow_patterns=["*/validation-*.parquet"], local_dir=sys.argv[1], max_workers=2)
from evaluate.mmmu_scorer.data_utils import CAT_SHORT2LONG
from pathlib import Path
for subject in CAT_SHORT2LONG.values():
    if not list((Path(sys.argv[1]) / subject).glob("validation-*.parquet")):
        raise FileNotFoundError(subject)
MMMU
    ;;
  refcoco)
    python evaluate/scripts/prepare_refcoco.py --data_root "$DATA" ;;
  diode)
    marigold
    mkdir -p "$DATA/marigold_depth/diode" "$DATA/diode_val"
    fetch "$DATA/marigold_depth/diode/diode_val.tar" $MARIGOLD_DATA/evaluation_dataset/diode/diode_val.tar
    tar xf "$DATA/marigold_depth/diode/diode_val.tar" -C "$DATA/diode_val" ;;   # images for generation; the metric reads the tar
  nyuv2_normals)
    marigold
    mkdir -p "$DATA/marigold_normals"
    fetch "$DATA/marigold_normals/evaluation_dataset.zip" $MARIGOLD_DATA/marigold_normals/evaluation_dataset.zip   # 22.5 GB, all normals test sets
    unzip -q -o "$DATA/marigold_normals/evaluation_dataset.zip" 'nyuv2/*' -d "$DATA/marigold_normals" ;;
  geneval)
    mkdir -p "$DATA/geneval/detector"
    fetch "$DATA/geneval/evaluation_metadata_long.jsonl" $BAGEL_RAW/eval/gen/geneval/prompts/evaluation_metadata_long.jsonl
    fetch "$DATA/geneval/detector/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.pth" \
      https://download.openmmlab.com/mmdetection/v2.0/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco_20220504_001756-743b7d99.pth ;;
  *) echo "unknown benchmark $b"; exit 1 ;;
  esac
  echo "done: $b"
done
