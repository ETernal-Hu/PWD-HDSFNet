#!/usr/bin/env bash
# Train one configuration with seeds 0, 42 and 63.
# usage: run_seeds.sh <config.yaml> <variant>
set -e
PY=${PY:-python}
CFG=${1:?usage: run_seeds.sh <config.yaml> <variant>}
VAR=${2:?}
NAME=$(basename "$CFG" .yaml)
for S in 0 42 63; do
  "$PY" train.py "$VAR" "$CFG" "${NAME}_s${S}" 500 6 "$S"
done
