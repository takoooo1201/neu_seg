#!/usr/bin/env bash
# Test mutex-watershed agglomeration on the existing contact-boundary checkpoint.
#
# Same model/weights as the gate-ON result; only the postprocessing changes:
# foreground voxels are oversegmented into supervoxels, then a region-adjacency
# graph (mean affinity = attractive, affinity_repulsion*(1-affinity) +
# boundary_repulsion*boundary = repulsive) is partitioned by mutex watershed.
# Repulsion params are tuned on the validation ROI, then the best setting is run
# on the full validation and test volumes for a clean mutex-vs-gate-ON comparison.
#
# Usage:
#   bash scripts/run_mutex_experiment.sh
set -euo pipefail

PYTHON="${PYTHON:-/home/usr1201/miniconda3/envs/neuron-seg/bin/python}"
RUN_DIR="runs/100brain_boundary"
REPORTS="reports/100brain-boundary-mutex"
mkdir -p "${REPORTS}"

echo "==> [1/3] Tune mutex params on validation ROI"
"${PYTHON}" -u scripts/tune_postprocessing.py \
  --config "${RUN_DIR}/config.yaml" \
  --checkpoint "${RUN_DIR}/best.pt" \
  --all-cases \
  --agglomeration mutex \
  --aji-weight 0.5 \
  --foreground-thresholds 0.45 \
  --supervoxel-thresholds 0.85,0.9,0.95 \
  --affinity-repulsions 1.0,1.5,2.0 \
  --boundary-repulsions 0.0,0.5,1.0 \
  --min-instance-sizes 1500 \
  --output-dir "${REPORTS}/val-roi-tuning"

read -r FG SV AR BR MIN < <("${PYTHON}" - "${REPORTS}/val-roi-tuning/best_thresholds.json" <<'PY'
import json, sys
best = json.load(open(sys.argv[1]))
print(
    best["foreground_threshold"],
    best["supervoxel_threshold"],
    best["affinity_repulsion"],
    best["boundary_repulsion"],
    int(best["min_instance_size"]),
)
PY
)
echo "    selected: fg=${FG} supervoxel=${SV} aff_rep=${AR} bnd_rep=${BR} min=${MIN}"

for SPLIT in val test; do
  echo "==> [2/3] Full-volume ${SPLIT} (mutex watershed)"
  "${PYTHON}" -u scripts/evaluate.py \
    --config "${RUN_DIR}/config.yaml" \
    --checkpoint "${RUN_DIR}/best.pt" \
    --split "${SPLIT}" --all-cases --full-volume \
    --agglomeration mutex \
    --foreground-threshold "${FG}" \
    --supervoxel-threshold "${SV}" \
    --affinity-repulsion "${AR}" \
    --boundary-repulsion "${BR}" \
    --min-instance-size "${MIN}" \
    --no-save-probability \
    --output-dir "${REPORTS}/full-${SPLIT}"
done

echo "==> [3/3] Done. Summaries:"
echo "    mutex val : ${REPORTS}/full-val/summary.json"
echo "    mutex test: ${REPORTS}/full-test/summary.json"
echo "    (compare against gate-ON: reports/100brain-boundary/full-{val,test}/summary.json)"
