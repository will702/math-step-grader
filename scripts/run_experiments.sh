#!/usr/bin/env bash
# Run every experiment config sequentially, then evaluate each best checkpoint on the test sets.
# Usage: scripts/run_experiments.sh [config ...]   (default: all)  |  SMOKE=1 for a quick dry run
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIGS=("$@")
if [ ${#CONFIGS[@]} -eq 0 ]; then
  CONFIGS=(baseline_crnn e1_swin_tfdec e1_convnext_tfdec
           e2_none e2_thresh_deskew e2_elastic_light e2_all
           e3_scratch_224 e3_scratch_384 e3_pretrained_224 e3_pretrained_384)
fi
TEST_SETS=(data/hme100k/test/labels.jsonl data/crohme/test/labels.jsonl
           data/synth/lines/test/labels.jsonl data/custom_lines/labels.jsonl)
EXTRA=()
[ "${SMOKE:-0}" = "1" ] && EXTRA+=(--smoke)

for cfg in "${CONFIGS[@]}"; do
  name="$(basename "$cfg" .yaml)"
  echo "=== train $name ==="
  uv run python -m mathgrader.train --config "configs/$name.yaml" "${EXTRA[@]}"
  run="runs/$name"; [ "${SMOKE:-0}" = "1" ] && run="runs/smoke_$name"
  for ts in "${TEST_SETS[@]}"; do
    if [ -f "$ts" ]; then
      echo "=== evaluate $name on $ts ==="
      uv run python -m mathgrader.evaluate --ckpt "$run/best.pt" --data "$ts" --beam 5
    fi
  done
done
echo "Done. Summaries: outputs/*/summary.json (see notebooks/analysis.ipynb)"
