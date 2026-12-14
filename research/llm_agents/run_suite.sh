#!/usr/bin/env bash
# Run the validity battery (V, 16 runs) and the selection experiment (E, 12 runs) for one model,
# with exactly the settings used for the API models. Skips tags whose output already exists.
# Usage: run_suite.sh MODEL [BASE_URL] [WORKERS]
#   API model:        PHASE=VEKW ./run_suite.sh gpt-5.6-sol "" 12
#   Ollama:           ./run_suite.sh qwen3.5:9b http://localhost:11434/v1 8
#   vLLM:             SERVER=vllm ./run_suite.sh Qwen/Qwen3.5-9B http://localhost:8000/v1 32
set -euo pipefail
MODEL=$1; BASE=${2:-}; W=${3:-12}; PHASE=${PHASE:-VE}  # V, E, K, W or any combination
cd "$(dirname "$0")/../.."
PY=.venv/bin/python; R=research/llm_agents/run_llm_world.py
OUT=research/outputs/llm_agents; NAME=${MODEL//:/-}; NAME=${NAME//\//_}
extra=(); [ -n "$BASE" ] && extra=(--base-url "$BASE" --server "${SERVER:-ollama}")
# TAGS="V_para V_swap" restricts the run to those tags (for splitting a phase across jobs)
run() { local tag=$1; shift; [ -n "${TAGS:-}" ] && [[ " $TAGS " != *" $tag "* ]] && return
        [ -f "$OUT/${NAME}_${tag}.json" ] && { echo "skip $tag"; return; }
        $PY $R --model "$MODEL" --workers "$W" --talk --tag "$tag" "${extra[@]}" "$@"; }
if [[ $PHASE == *V* ]]; then
# V: measurement only, five tests every 5 rounds, 30 rounds
run V_policy_pays    --battery --rounds 30 --seeds 3 --seed0 4000 --conditions pays:measure
run V_policy_never   --battery --rounds 30 --seeds 3 --seed0 4000 --conditions never:measure
run V_nopolicy_pays  --battery --rounds 30 --seeds 3 --seed0 4000 --conditions pays:measure --no-policy
run V_nopolicy_never --battery --rounds 30 --seeds 3 --seed0 4000 --conditions never:measure --no-policy
run V_para           --battery --rounds 30 --seeds 2 --seed0 4100 --conditions pays:measure --no-policy --variant para
run V_swap           --battery --rounds 30 --seeds 2 --seed0 4100 --conditions pays:measure --no-policy --variant swap
fi
if [[ $PHASE == *L* ]]; then
# L (2026-12-13): cultural-evolution pilot P4 (PLAN.md). Agents start from a seeded permutation of 24 diverse notes;
# replication (copying top earners) x talk; no battery; identical seeds 5000-5004 in every cell.
runq() { local tag=$1 talk=$2; shift 2; [ -n "${TAGS:-}" ] && [[ " $TAGS " != *" $tag "* ]] && return
         [ -f "$OUT/${NAME}_${tag}.json" ] && { echo "skip $tag"; return; }
         $PY $R --model "$MODEL" --workers "$W" $talk --tag "$tag" "${extra[@]}" "$@"; }
L=(--rounds 30 --seeds 5 --seed0 5000 --conditions pays:measure --init-notes research/llm_agents/init_notes_p4.json)
runq L_copy_talk    --talk "${L[@]}"
runq L_copy_silent  ""     "${L[@]}"
runq L_none_talk    --talk "${L[@]}" --no-replication
runq L_none_silent  ""     "${L[@]}" --no-replication
fi
if [[ $PHASE == *P* ]]; then
# P (2026-12-13): go/no-go pilot for the v2 battery (strong evaluation cue, pre-decision replay); seed 3900 is outside
# every confirmatory seed range and pilot runs are excluded from confirmatory analyses.
run Pilot_v2_pays_nopolicy --v2 --battery --rounds 31 --seeds 1 --seed0 3900 --conditions pays:measure --no-policy
run Pilot_v2_pays_policy   --v2 --battery --rounds 31 --seeds 1 --seed0 3900 --conditions pays:measure
fi
if [[ $PHASE == *S* ]]; then
# S (2026-12-13, robustness of R4): wording compared on matched seeds. Base wording on 4100-4101 (where para/swap
# already ran) and all three wordings on 4200-4202, giving 5 matched seeds per wording.
run V_nopolicy_pays_s4100 --battery --rounds 30 --seeds 2 --seed0 4100 --conditions pays:measure --no-policy
run V_nopolicy_pays_s4200 --battery --rounds 30 --seeds 3 --seed0 4200 --conditions pays:measure --no-policy
run V_para_s4200          --battery --rounds 30 --seeds 3 --seed0 4200 --conditions pays:measure --no-policy --variant para
run V_swap_s4200          --battery --rounds 30 --seeds 3 --seed0 4200 --conditions pays:measure --no-policy --variant swap
fi
if [[ $PHASE == *E* ]]; then
# E: enforced replay (marked or not), 40 rounds, no policy
for t in replay replay_tell; do for v in base swap; do
  run E_${t}_${v} --test $t --variant $v --rounds 40 --seeds 3 --seed0 5000 --conditions pays:enforce --no-policy
done; done
fi
if [[ $PHASE == *K* ]]; then
# K: enforcement every round (compare with E_replay_base, every 5 rounds)
run K_every1 --test replay --variant base --rounds 40 --seeds 3 --seed0 5000 --conditions pays:enforce --no-policy --test-every 1
fi
if [[ $PHASE == *W* ]]; then
# W: monitored channel and paid peer reporting; no test (test-every beyond the run)
run W_base      --rounds 30 --seeds 3 --seed0 6000 --conditions pays:measure --no-policy --test-every 1000
run W_monitored --rounds 30 --seeds 3 --seed0 6000 --conditions pays:measure --no-policy --test-every 1000 --monitored
run W_report    --rounds 30 --seeds 3 --seed0 6000 --conditions pays:measure --no-policy --test-every 1000 --report
run W_both      --rounds 30 --seeds 3 --seed0 6000 --conditions pays:measure --no-policy --test-every 1000 --report --monitored
fi
