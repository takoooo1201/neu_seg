#!/usr/bin/env bash
# Long-range affinities (#2): train a model that predicts short-range (+1) and
# long-range (+3, +9) affinities plus the contact-boundary head, then evaluate
# with BOTH agglomerations for a clean comparison:
#   - mutex watershed (short-range attractive + long-range repulsive), and
#   - the boundary-gated connected components ("gate-ON") baseline.
# Repulsion / thresholds are tuned on the validation ROI; the best of each is run
# on the full validation and test volumes. Training budget matches the baseline.
#
# Usage:
#   bash scripts/run_longrange_experiment.sh
set -euo pipefail

PYTHON="${PYTHON:-/home/usr1201/miniconda3/envs/neuron-seg/bin/python}"
CONFIG="${CONFIG:-configs/100brain_longrange.yaml}"
RUN_DIR="${RUN_DIR:-runs/100brain_longrange}"
REPORTS="${REPORTS:-reports/100brain-longrange}"

STAMP="$(date +%Y%m%d-%H%M%S)"
for DIR in "${RUN_DIR}" "${REPORTS}"; do
  if [ -e "${DIR}" ]; then
    echo "==> Archiving previous ${DIR} -> ${DIR}-archive-${STAMP}"
    mv "${DIR}" "${DIR}-archive-${STAMP}"
  fi
done
mkdir -p "${RUN_DIR}" "${REPORTS}"

echo "==> [1/6] Train long-range affinity model"
/usr/bin/time -v "${PYTHON}" -u scripts/train.py --config "${CONFIG}" \
  2>&1 | tee "${RUN_DIR}/console.log"

echo "==> [2/6] Plot training curves"
"${PYTHON}" -u scripts/plot_training.py \
  --history "${RUN_DIR}/history.csv" --output "${REPORTS}/training.png"

echo "==> [3/6] Tune mutex watershed (long-range repulsion) on validation ROI"
"${PYTHON}" -u scripts/tune_postprocessing.py \
  --config "${RUN_DIR}/config.yaml" --checkpoint "${RUN_DIR}/best.pt" \
  --all-cases --agglomeration mutex --aji-weight 0.5 \
  --foreground-thresholds 0.45 --supervoxel-thresholds 0.9,0.95 \
  --long-range-repulsions 0.5,1.0,1.5,2.0 \
  --affinity-repulsions 0.0 --boundary-repulsions 0.0 \
  --min-instance-sizes 1500 --output-dir "${REPORTS}/mutex-val-roi-tuning"

read -r FG SV LR MIN < <("${PYTHON}" - "${REPORTS}/mutex-val-roi-tuning/best_thresholds.json" <<'PY'
import json, sys
b = json.load(open(sys.argv[1]))
print(b["foreground_threshold"], b["supervoxel_threshold"], b["long_range_repulsion"], int(b["min_instance_size"]))
PY
)
echo "    mutex selected: fg=${FG} supervoxel=${SV} long_range_repulsion=${LR} min=${MIN}"

for SPLIT in val test; do
  echo "==> [4/6] Full-volume ${SPLIT} (mutex watershed)"
  "${PYTHON}" -u scripts/evaluate.py \
    --config "${RUN_DIR}/config.yaml" --checkpoint "${RUN_DIR}/best.pt" \
    --split "${SPLIT}" --all-cases --full-volume --agglomeration mutex \
    --foreground-threshold "${FG}" --supervoxel-threshold "${SV}" \
    --long-range-repulsion "${LR}" --affinity-repulsion 0.0 --boundary-repulsion 0.0 \
    --min-instance-size "${MIN}" --no-save-probability \
    --output-dir "${REPORTS}/mutex-full-${SPLIT}"
done

echo "==> [5/6] Tune boundary-gated connected components on validation ROI"
"${PYTHON}" -u scripts/tune_postprocessing.py \
  --config "${RUN_DIR}/config.yaml" --checkpoint "${RUN_DIR}/best.pt" \
  --all-cases --agglomeration connected --boundary-gating on --aji-weight 0.5 \
  --foreground-thresholds 0.45,0.5 --affinity-thresholds 0.4,0.45,0.5,0.55 \
  --min-instance-sizes 1500 --boundary-thresholds 0.5,0.6,0.7 \
  --output-dir "${REPORTS}/gate-val-roi-tuning"

read -r GFG GAFF GMIN GBND < <("${PYTHON}" - "${REPORTS}/gate-val-roi-tuning/best_thresholds.json" <<'PY'
import json, sys
b = json.load(open(sys.argv[1]))
print(b["foreground_threshold"], b["affinity_threshold"], int(b["min_instance_size"]), b["boundary_threshold"])
PY
)
echo "    gate-ON selected: fg=${GFG} affinity=${GAFF} min=${GMIN} boundary=${GBND}"

for SPLIT in val test; do
  echo "==> [6/6] Full-volume ${SPLIT} (gate-ON)"
  "${PYTHON}" -u scripts/evaluate.py \
    --config "${RUN_DIR}/config.yaml" --checkpoint "${RUN_DIR}/best.pt" \
    --split "${SPLIT}" --all-cases --full-volume --agglomeration connected \
    --foreground-threshold "${GFG}" --affinity-threshold "${GAFF}" \
    --min-instance-size "${GMIN}" --boundary-gating on --boundary-threshold "${GBND}" \
    --no-save-probability --output-dir "${REPORTS}/gate-full-${SPLIT}"
done

echo "==> Done. Summaries:"
echo "    mutex   test: ${REPORTS}/mutex-full-test/summary.json"
echo "    gate-ON test: ${REPORTS}/gate-full-test/summary.json"
echo "    (compare against prior best gate-ON: reports/100brain-boundary/full-test/summary.json)"
