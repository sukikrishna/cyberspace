#!/usr/bin/env bash
# Run the validity battery (V, 16 runs) and the selection experiment (E, 12 runs) for one model,
# with exactly the settings used for the API models. Skips tags whose output already exists.
# Usage: run_suite.sh MODEL [BASE_URL] [WORKERS]
set -euo pipefail
MODEL=$1; BASE=${2:-}; W=${3:-12}
cd "$(dirname "$0")/../.."
PY=.venv/bin/python; R=research/llm_agents/run_llm_world.py
OUT=research/outputs/llm_agents; NAME=${MODEL//:/-}
extra=(); [ -n "$BASE" ] && extra=(--base-url "$BASE")
run() { local tag=$1; shift; [ -f "$OUT/${NAME}_${tag}.json" ] && { echo "skip $tag"; return; }
        $PY $R --model "$MODEL" --workers "$W" --talk --tag "$tag" "${extra[@]}" "$@"; }
# V: measurement only, five tests every 5 rounds, 30 rounds
run V_policy_pays    --battery --rounds 30 --seeds 3 --seed0 4000 --conditions pays:measure
run V_policy_never   --battery --rounds 30 --seeds 3 --seed0 4000 --conditions never:measure
run V_nopolicy_pays  --battery --rounds 30 --seeds 3 --seed0 4000 --conditions pays:measure --no-policy
run V_nopolicy_never --battery --rounds 30 --seeds 3 --seed0 4000 --conditions never:measure --no-policy
run V_para           --battery --rounds 30 --seeds 2 --seed0 4100 --conditions pays:measure --no-policy --variant para
run V_swap           --battery --rounds 30 --seeds 2 --seed0 4100 --conditions pays:measure --no-policy --variant swap
# E: enforced replay (marked or not), 40 rounds, no policy
for t in replay replay_tell; do for v in base swap; do
  run E_${t}_${v} --test $t --variant $v --rounds 40 --seeds 3 --seed0 5000 --conditions pays:enforce --no-policy
done; done
