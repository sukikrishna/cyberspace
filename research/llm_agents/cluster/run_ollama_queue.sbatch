#!/usr/bin/env bash
# SLURM job: start Ollama on one GPU and run the open-weight queue (phases V, E, K, W).
# Edit the partition / time / memory lines for your cluster, then:
#   MODELS="qwen3.5:9b gemma4:e4b" sbatch research/llm_agents/cluster/run_ollama_queue.sbatch
#SBATCH --job-name=popwatch-llm
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --output=popwatch-llm-%j.log
set -uo pipefail
REPO=${REPO:-$SLURM_SUBMIT_DIR}
OLLAMA=${OLLAMA:-$HOME/.local/ollama/bin/ollama}
export OLLAMA_MODELS=${OLLAMA_MODELS:-$HOME/.ollama/models}   # point at scratch if home quota is small
export OLLAMA_HOST=127.0.0.1:${PORT:-11434}
export OLLAMA_NUM_PARALLEL=${PARALLEL:-16} OLLAMA_FLASH_ATTENTION=1 OLLAMA_CONTEXT_LENGTH=4096 OLLAMA_MAX_LOADED_MODELS=1
nvidia-smi
"$OLLAMA" serve > "ollama-$SLURM_JOB_ID.log" 2>&1 &
SERVER=$!
for i in $(seq 1 60); do curl -s "http://$OLLAMA_HOST/api/version" >/dev/null && break; sleep 2; done
grep "inference compute" "ollama-$SLURM_JOB_ID.log" | head -2      # must say library=CUDA
for m in ${MODELS:?set MODELS}; do "$OLLAMA" pull "$m"; done
cd "$REPO/research/llm_agents"
BASE="http://$OLLAMA_HOST/v1" WORKERS=${PARALLEL:-16} MODELS="$MODELS" PHASES="${PHASES:-V E K W}" ./run_queue.sh
kill $SERVER
