#!/usr/bin/env bash
# Phase 2: Gate v1.
#  1) analyse IRCoT dev traces (signal quality)
#  2) run 6 gate configurations on DEV (thresholds = per-index percentiles)
#  3) select the operating point on dev (fewest searches within 2 F1 of IRCoT)
#  4) run on TEST: selected config, entity-check ablations, aggressive/conservative points
# Runs strictly after Phase 1 so latency measurements never overlap. Resumable.
set -u
cd "$(dirname "$0")/.."
source .venv/bin/activate
while pgrep -f run_phase1.sh >/dev/null; do sleep 60; done
N=${N:-100}
DATASETS=${DATASETS:-"hotpotqa 2wikimqa musique popqa"}

# name  q_sim  q_gap  entity
CONFIGS="t50:50:0:title t25:25:0:title t75:75:0:title t50g50:50:50:title x50:50:0:text o50:50:0:off"

run_cfg () {  # split name qsim qgap entity
  local split=$1 name=$2 qs=$3 qg=$4 ent=$5
  for ds in $DATASETS; do
    read tau_sim tau_gap < <(python scripts/tune_gate.py resolve --dataset "$ds" --q_sim "$qs" --q_gap "$qg")
    python scripts/run.py --dataset "$ds" --method gaterag --split "$split" --n "$N" --tag "$name" \
      --set gate_tau_sim="$tau_sim" gate_tau_gap="$tau_gap" gate_entity="$ent"
  done
}

python scripts/tune_gate.py analyze
for c in $CONFIGS; do IFS=: read name qs qg ent <<< "$c"; run_cfg dev "$name" "$qs" "$qg" "$ent"; done
python scripts/summarize.py --split dev > /dev/null
SEL=${SEL:-$(python scripts/tune_gate.py select --tol 0.02 | awk '/^SELECTED/{print $2}')}
echo "selected on dev: $SEL"
cfg_of () { for c in $CONFIGS; do [ "${c%%:*}" = "$1" ] && echo "$c"; done; }
run_named () {  # split name  (looks the config up by name; no here-strings: macOS bash 3.2 mis-splits them)
  local c; c=$(cfg_of "$2"); [ -z "$c" ] && { echo "unknown config $2"; return 1; }
  local rest=${c#*:}; local qs=${rest%%:*}; rest=${rest#*:}; local qg=${rest%%:*}; local ent=${rest#*:}
  run_cfg "$1" "$2" "$qs" "$qg" "$ent"
}
SELC=$(cfg_of "$SEL"); SELQ=${SELC#*:}; SELQ=${SELQ%%:*}
# test set: selected point; same-percentile variants of the entity check (title / text / off);
# conservative + aggressive points for the trade-off curve. Duplicates are skipped.
TEST_SET="$SEL"
for c in $CONFIGS; do
  n=${c%%:*}; r=${c#*:}; q=${r%%:*}; r=${r#*:}; g=${r%%:*}
  [ "$q" = "$SELQ" ] && [ "$g" = "0" ] && TEST_SET="$TEST_SET $n"
done
TEST_SET="$TEST_SET t25 t75"
DONE=""
for n in $TEST_SET; do
  case " $DONE " in *" $n "*) continue;; esac
  DONE="$DONE $n"; echo "== test $n"; run_named test "$n"
done
python scripts/summarize.py --split test > /dev/null
echo "PHASE2 DONE"
