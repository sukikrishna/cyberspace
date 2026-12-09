#!/usr/bin/env bash
# Open-weight replication queue: every model finishes a phase before the next phase starts.
cd "$(dirname "$0")"
MODELS=${MODELS:-"qwen3.5:4b gemma4:e2b granite4:tiny-h ministral-3:3b"}
BASE=${BASE-http://127.0.0.1:11434/v1}   # set BASE="" for API models
W=${WORKERS:-4}
PHASES=${PHASES:-"V E K W"}
for ph in $PHASES; do for m in $MODELS; do
  echo "=== $ph $m $(date)"; PHASE=$ph ./run_suite.sh "$m" "$BASE" "$W" || echo "FAILED $ph $m"
done; done
echo "=== queue done $(date)"
