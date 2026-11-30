#!/usr/bin/env bash
# Phase 1: all baselines on the test split of every dataset (+ IRCoT on dev, whose
# per-step signal logs are used to calibrate Gate v1 in Phase 2). Resumable.
set -u
cd "$(dirname "$0")/.."
source .venv/bin/activate
N=${N:-100}
DATASETS=${DATASETS:-"hotpotqa 2wikimqa musique popqa"}
for ds in $DATASETS; do
  python scripts/run.py --dataset "$ds" --method ircot --split dev
done
for ds in $DATASETS; do
  for m in nor oner ircot flare selfrag; do
    python scripts/run.py --dataset "$ds" --method "$m" --split test --n "$N"
  done
done
echo "PHASE1 DONE"
