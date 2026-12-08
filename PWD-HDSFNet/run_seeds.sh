#!/usr/bin/env bash
# Train one configuration with seeds 0, 42 and 63.
# usage: run_seeds.sh <data.yaml> <config.yaml> [channels]
set -e
PY=${PY:-python}
DATA=${1:?usage: run_seeds.sh <data.yaml> <config.yaml> [channels]}
CFG=${2:?}
CH=${3:-6}
NAME=$(basename "$CFG" .yaml)
for S in 0 42 63; do
  "$PY" train.py "$DATA" "$CFG" "${NAME}_s${S}" --epochs 500 --channels "$CH" --seed "$S"
done
