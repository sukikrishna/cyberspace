#!/usr/bin/env bash
# SLURM job: start Ollama on one GPU and run the open-weight queue (phases V, E, K, W).
# Edit the partition / time / memory lines for your cluster, then:
#   MODELS="qwen3.5:9b gemma4:e4b" sbatch research/llm_agents/cluster/run_ollama_queue.sbatch
#SBATCH --job-name=popwatch-llm
#SBATCH --account=ham_lab
#SBATCH --partition=gpu,gpu_requeue
#SBATCH --requeue
#SBATCH --constraint=h100|h200|a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --output=popwatch-llm-%A_%a.log
#SBATCH --open-mode=append
set -uo pipefail
# Job array: TASKFILE lines are "MODEL PHASES TAGS CTX" (TAGS: comma-separated, or - for the whole phase)
if [ -n "${TASKFILE:-}" ]; then
  read -r MODELS PHASES TAGS CTX < <(grep -v '^#' "$TASKFILE" | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
  [ "$TAGS" = - ] && TAGS= || TAGS=${TAGS//,/ }
  export TAGS
fi
REPO=${REPO:-$SLURM_SUBMIT_DIR}
OLLAMA=${OLLAMA:-$HOME/.local/ollama/bin/ollama}
# Home is nearly full; weights live on lab project storage (not the purgeable scratch disk).
export OLLAMA_MODELS=${OLLAMA_MODELS:-/n/holylabs/ham_lab/Everyone/suki-research/ollama-models}
# unique port per job: several jobs may share a node
export OLLAMA_HOST=127.0.0.1:${PORT:-$((20000 + SLURM_JOB_ID % 20000))}
export OLLAMA_NUM_PARALLEL=${PARALLEL:-16} OLLAMA_FLASH_ATTENTION=1 OLLAMA_CONTEXT_LENGTH=${CTX:-4096} OLLAMA_MAX_LOADED_MODELS=1
echo "=== start $(date) on $(hostname), restart ${SLURM_RESTART_COUNT:-0}, MODELS=$MODELS PHASES=${PHASES:-V E K W} TAGS=${TAGS:-all}"
nvidia-smi
# per-request slot/server lines are dropped (they reached hundreds of MB per run)
"$OLLAMA" serve 2>&1 | grep --line-buffered -v -E '^(slot|srv) ' > "ollama-$SLURM_JOB_ID.log" &
for i in $(seq 1 60); do curl -s "http://$OLLAMA_HOST/api/version" >/dev/null && break; sleep 2; done
grep "inference compute" "ollama-$SLURM_JOB_ID.log" | head -2      # must say library=CUDA
for m in ${MODELS:?set MODELS}; do  # pull only if missing (array tasks share the model store)
  [ -f "$OLLAMA_MODELS/manifests/registry.ollama.ai/library/${m%%:*}/${m##*:}" ] || "$OLLAMA" pull "$m" 2>&1 | tail -1
done
cd "$REPO/research/llm_agents"
BASE="http://$OLLAMA_HOST/v1" WORKERS=${PARALLEL:-16} MODELS="$MODELS" PHASES="${PHASES:-V E K W}" ./run_queue.sh
pkill -u "$USER" -f "ollama serve" -P $$ 2>/dev/null; kill $(jobs -p) 2>/dev/null
