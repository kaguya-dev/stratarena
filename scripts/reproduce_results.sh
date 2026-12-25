#!/usr/bin/env bash
# Reproduce every result reported in the README.
#
#   scripts/reproduce_results.sh
#
# The two agents experiments replay their LLM answers from results/llm-cache/, so no model,
# key or network is needed. Time-limited code strategies depend on CPU speed: run on an
# otherwise idle machine to reproduce them exactly. The action-RPG replays its matches from
# results/actionrpg/, so the game is not needed.
#
# Results go to results/runs/; `stratarena summary` prints the tables.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/runs

run() { uv run stratarena run --config "configs/$1.yaml" --seed "$2" --out "$OUT/$1" --quiet; }

for seed in 42 7 123; do run binpacking "$seed"; run binpacking-triplets "$seed"; done
for seed in 42 1 2 3; do run gridbots "$seed"; run gridbots-sparring "$seed"; done
run binpacking-agents 42
run binpacking-agents-subagent 42
run actionrpg 2026

for group in "$OUT"/*/; do
  echo "## $(basename "$group")"
  uv run stratarena summary "$group"
  echo
done

echo "## actionrpg, whole missions"
for run in "$OUT"/actionrpg/*/; do
  uv run python scripts/check_actionrpg.py "$run" --stream 3.5
  uv run python scripts/check_actionrpg.py "$run" --stream 3.5 --n 3 \
    --only champion+memory slow-hand scripted-expert --matches results/actionrpg/missions-normal.jsonl
  for react in 0 0.45; do
    uv run python scripts/check_actionrpg.py "$run" --stream 3.5 --n 3 --react "$react" \
      --only champion+memory --matches results/actionrpg/missions-reaction.jsonl
  done
done
