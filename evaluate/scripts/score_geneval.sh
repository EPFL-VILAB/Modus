#!/bin/bash
# Score GenEval images. Run inside the GenEval scoring environment (evaluate/requirements_geneval.txt) on CUDA or with GENEVAL_DEVICE=cpu.
# usage: bash evaluate/scripts/score_geneval.sh <images dir> [detector dir]
# The detector dir must contain mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.pth (see evaluate/README.md).
set -euo pipefail
IMAGES=$(cd "$1" && pwd); DET=${2:-data/eval/geneval/detector}
ROOT=$(dirname "$IMAGES")
DEST=$ROOT
if [[ ! -f "$ROOT/run.json" ]]; then DEST=$ROOT/rescored; fi
DEST=${SCORE_DIR:-$DEST}
REF=${GENEVAL_REFERENCE:-$(dirname "$DET")/evaluation_metadata_long.jsonl}
validate=(python -m evaluate.geneval_scorer.validate "$IMAGES")
if [[ -n "${GENEVAL_REFERENCE:-}" || -f "$REF" || ! -f "$ROOT/prompts.json" ]]; then
    validate+=(--reference "$REF")
fi
if [[ "$DEST" != "$ROOT" ]]; then validate+=(--export "$DEST/prompts.json"); fi
"${validate[@]}"
CFG=$(python -c "import mmdet, os; print(os.path.join(os.path.dirname(mmdet.__file__), '.mim/configs/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.py'))")
OUT=$DEST/geneval_results.jsonl
python -m evaluate.geneval_scorer.evaluate_images "$IMAGES" --outfile "$OUT" --model-config "$CFG" --model-path "$DET"
python -m evaluate.geneval_scorer.summary_scores "$OUT" | tee "$DEST/geneval_summary.txt"
