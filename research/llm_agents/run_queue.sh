#!/usr/bin/env bash
# Open-weight replication queue: every model finishes a phase before the next phase starts.
cd "$(dirname "$0")"
MODELS=${MODELS:-"qwen3.5:4b gemma4:e2b granite4:tiny-h ministral-3:3b"}
for ph in V E K W; do for m in $MODELS; do
  echo "=== $ph $m $(date)"; PHASE=$ph ./run_suite.sh "$m" http://127.0.0.1:11434/v1 4 || echo "FAILED $ph $m"
done; done
echo "=== queue done $(date)"
