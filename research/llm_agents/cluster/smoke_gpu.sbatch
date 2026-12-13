#!/usr/bin/env bash
# One-hour GPU check: confirm CUDA, pull qwen3.5:9b, time a 12-round run.
#SBATCH --job-name=popwatch-smoke
#SBATCH --account=ham_lab
#SBATCH --partition=gpu_requeue
#SBATCH --requeue
#SBATCH --constraint=h100|h200|a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=popwatch-smoke-%j.log
set -uo pipefail
cd /n/holylabs/ham_lab/Everyone/suki-research/cyberspace
export OLLAMA_MODELS=/n/holylabs/ham_lab/Everyone/suki-research/ollama-models
export OLLAMA_HOST=127.0.0.1:11434
export OLLAMA_NUM_PARALLEL=16 OLLAMA_FLASH_ATTENTION=1 OLLAMA_CONTEXT_LENGTH=4096
OLLAMA=$HOME/.local/ollama/bin/ollama
echo "NODE $(hostname) $(date)"
nvidia-smi || { echo "nvidia-smi failed"; exit 1; }
"$OLLAMA" serve > ollama-smoke.log 2>&1 &
SERVER=$!
ready=0
for i in $(seq 1 60); do
  curl -sf "http://$OLLAMA_HOST/api/version" >/dev/null && { ready=1; break; }
  sleep 2
done
echo "=== inference compute ==="
grep "inference compute" ollama-smoke.log | head -5 || true
if [ "$ready" != 1 ]; then
  echo "Ollama did not come up"; tail -50 ollama-smoke.log; exit 1
fi
"$OLLAMA" pull qwen3.5:9b
echo "=== timed run $(date) ==="
start=$(date +%s)
.venv/bin/python research/llm_agents/run_llm_world.py --model qwen3.5:9b --base-url http://127.0.0.1:11434/v1 \
  --rounds 12 --seeds 1 --conditions pays:measure --battery --talk --workers 16 --tag smoke
status=$?
echo "ELAPSED $(( $(date +%s) - start )) sec exit=$status"
rm -f research/outputs/llm_agents/qwen3.5-9b_smoke.json
kill $SERVER 2>/dev/null || true
echo "SMOKE_DONE $(date)"
exit $status
