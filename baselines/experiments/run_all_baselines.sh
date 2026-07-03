#!/bin/bash
# Run all baseline experiments
# Usage: bash baselines/experiments/run_all_baselines.sh

set -e
ROOT=$(dirname $(dirname $(dirname $(readlink -f $0))))
cd $ROOT

DEVICE=${1:-cuda}
echo "Device: $DEVICE"

models=(
  "baselines/configs/patchtst.yml"
  "baselines/configs/fremlp.yml"
  "baselines/configs/timesnet.yml"
  "baselines/configs/fits.yml"
  "baselines/configs/ae.yml"
  "baselines/configs/usad.yml"
  "baselines/configs/omnianomaly.yml"
  "baselines/configs/anomalytransformer.yml"
)

for cfg in "${models[@]}"; do
  name=$(grep "name:" "$cfg" | head -1 | sed 's/.*name: *"\(.*\)"/\1/')
  echo ""
  echo "============================================================"
  echo "  Running: $name"
  echo "  Config:  $cfg"
  echo "============================================================"
  python run_baseline.py --config "$cfg" --device "$DEVICE"
  echo "  Done: $name"
done

echo ""
echo "All baselines complete."
