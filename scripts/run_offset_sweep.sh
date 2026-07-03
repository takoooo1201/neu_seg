#!/usr/bin/env bash
# Sequentially train + evaluate the shorter-offset affinity variants, to test the
# section-19 hypothesis that a +9 offset is too long for sparse thin neurons.
# Each variant reuses run_longrange_experiment.sh (train -> mutex tune/eval +
# gate-ON tune/eval). Sequential because there is a single GPU: time-sharing it
# between concurrent trainings would only slow both down.
#
# Variants (compare against the existing +1/+3/+9 = reports/100brain-longrange):
#   lr135: +1, +3, +5   (shorter long-range)
#   lr123: +1, +2, +3   (dense short-range control)
#
# Usage:
#   bash scripts/run_offset_sweep.sh
set -euo pipefail

run_variant() {
  local name="$1"
  echo "############################################################"
  echo "# offset variant: ${name}"
  echo "############################################################"
  CONFIG="configs/100brain_${name}.yaml" \
  RUN_DIR="runs/100brain_${name}" \
  REPORTS="reports/100brain-${name}" \
    bash scripts/run_longrange_experiment.sh
}

run_variant lr135
run_variant lr123

echo "OFFSET SWEEP DONE"
