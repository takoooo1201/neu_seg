#!/usr/bin/env bash
# End-to-end boundary/contact-supervision experiment (balanced boundary loss).
#
# Trains the contact-boundary model on the 100-brain identity-safe dataset,
# selects postprocessing thresholds (including the boundary-gating threshold)
# on the validation ROI only, then evaluates the chosen setting on the full
# validation and test volumes. A no-gating ablation is run so the contribution
# of boundary-gated agglomeration can be isolated.
#
# The boundary head now uses a density-balanced BCE (losses.balanced_bce) so the
# rare contact voxels are no longer washed out (the previous plain pos_weight BCE
# collapsed to val_boundary_f1 == 0 at every epoch). Re-running this script is
# the retraining entry point; any existing run/report directories are archived
# first so the prior result is preserved for comparison.
#
# Usage:
#   bash scripts/run_boundary_experiment.sh
#
# Compute note: training budget matches the baseline (50 epochs at 1600
# patches/epoch); full-volume evaluation processes all 10 brains per split.
# Adjust EPOCHS / grids below if you want a quicker pass.
set -euo pipefail

PYTHON="${PYTHON:-/home/usr1201/miniconda3/envs/neuron-seg/bin/python}"
CONFIG="configs/100brain_boundary.yaml"
RUN_DIR="runs/100brain_boundary"
REPORTS="reports/100brain-boundary"

# Archive any previous run so retraining never silently overwrites results.
STAMP="$(date +%Y%m%d-%H%M%S)"
for DIR in "${RUN_DIR}" "${REPORTS}"; do
  if [ -e "${DIR}" ]; then
    echo "==> Archiving previous ${DIR} -> ${DIR}-archive-${STAMP}"
    mv "${DIR}" "${DIR}-archive-${STAMP}"
  fi
done
mkdir -p "${RUN_DIR}" "${REPORTS}"

echo "==> [1/6] Train contact-boundary model"
/usr/bin/time -v "${PYTHON}" -u scripts/train.py \
  --config "${CONFIG}" \
  2>&1 | tee "${RUN_DIR}/console.log"

echo "==> [2/6] Plot training curves"
"${PYTHON}" -u scripts/plot_training.py \
  --history "${RUN_DIR}/history.csv" \
  --output "${REPORTS}/training.png"

echo "==> [3/6] Tune thresholds on validation ROI (incl. boundary gating)"
"${PYTHON}" -u scripts/tune_postprocessing.py \
  --config "${RUN_DIR}/config.yaml" \
  --checkpoint "${RUN_DIR}/best.pt" \
  --all-cases \
  --boundary-gating on \
  --aji-weight 0.5 \
  --foreground-thresholds 0.45,0.5,0.55,0.6 \
  --affinity-thresholds 0.3,0.35,0.4,0.45 \
  --min-instance-sizes 1500,2000,3000 \
  --boundary-thresholds 0.3,0.4,0.5,0.6,0.7 \
  --output-dir "${REPORTS}/val-roi-tuning"

# Pull the best threshold combination selected on the validation ROI.
read -r FG AFF MIN BND < <("${PYTHON}" - "${REPORTS}/val-roi-tuning/best_thresholds.json" <<'PY'
import json, sys
best = json.load(open(sys.argv[1]))
print(
    best["foreground_threshold"],
    best["affinity_threshold"],
    int(best["min_instance_size"]),
    best["boundary_threshold"],
)
PY
)
echo "    selected: fg=${FG} affinity=${AFF} min_size=${MIN} boundary=${BND}"

echo "==> [4/6] Full-volume validation (boundary gating ON)"
"${PYTHON}" -u scripts/evaluate.py \
  --config "${RUN_DIR}/config.yaml" \
  --checkpoint "${RUN_DIR}/best.pt" \
  --split val --all-cases --full-volume \
  --foreground-threshold "${FG}" \
  --affinity-threshold "${AFF}" \
  --min-instance-size "${MIN}" \
  --boundary-gating on --boundary-threshold "${BND}" \
  --no-save-probability \
  --output-dir "${REPORTS}/full-val"

echo "==> [5/6] Full-volume test (boundary gating ON)"
"${PYTHON}" -u scripts/evaluate.py \
  --config "${RUN_DIR}/config.yaml" \
  --checkpoint "${RUN_DIR}/best.pt" \
  --split test --all-cases --full-volume \
  --foreground-threshold "${FG}" \
  --affinity-threshold "${AFF}" \
  --min-instance-size "${MIN}" \
  --boundary-gating on --boundary-threshold "${BND}" \
  --no-save-probability \
  --output-dir "${REPORTS}/full-test"

echo "==> [6/6] Ablation: full-volume val/test with boundary gating OFF"
"${PYTHON}" -u scripts/evaluate.py \
  --config "${RUN_DIR}/config.yaml" \
  --checkpoint "${RUN_DIR}/best.pt" \
  --split val --all-cases --full-volume \
  --foreground-threshold "${FG}" \
  --affinity-threshold "${AFF}" \
  --min-instance-size "${MIN}" \
  --boundary-gating off \
  --no-save-probability \
  --output-dir "${REPORTS}/full-val-nogate"

"${PYTHON}" -u scripts/evaluate.py \
  --config "${RUN_DIR}/config.yaml" \
  --checkpoint "${RUN_DIR}/best.pt" \
  --split test --all-cases --full-volume \
  --foreground-threshold "${FG}" \
  --affinity-threshold "${AFF}" \
  --min-instance-size "${MIN}" \
  --boundary-gating off \
  --no-save-probability \
  --output-dir "${REPORTS}/full-test-nogate"

echo "==> Done. Summaries:"
echo "    gating ON  val : ${REPORTS}/full-val/summary.json"
echo "    gating ON  test: ${REPORTS}/full-test/summary.json"
echo "    gating OFF val : ${REPORTS}/full-val-nogate/summary.json"
echo "    gating OFF test: ${REPORTS}/full-test-nogate/summary.json"
