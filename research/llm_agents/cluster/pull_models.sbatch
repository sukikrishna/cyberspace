#!/usr/bin/env bash
# CPU job: download Ollama weights once, before GPU array tasks that share the model store.
#   MODELS="qwen3.5:27b gemma4:31b" sbatch research/llm_agents/cluster/pull_models.sbatch
#SBATCH --job-name=popwatch-pull
#SBATCH --account=ham_lab
#SBATCH --partition=shared,serial_requeue
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=2:00:00
#SBATCH --output=popwatch-pull-%j.log
set -euo pipefail
OLLAMA=${OLLAMA:-$HOME/.local/ollama/bin/ollama}
export OLLAMA_MODELS=${OLLAMA_MODELS:-/n/holylabs/ham_lab/Everyone/suki-research/ollama-models}
export OLLAMA_HOST=127.0.0.1:$((20000 + SLURM_JOB_ID % 20000))
"$OLLAMA" serve > /dev/null 2>&1 &
for i in $(seq 1 60); do curl -s "http://$OLLAMA_HOST/api/version" >/dev/null && break; sleep 2; done
for m in ${MODELS:?set MODELS}; do "$OLLAMA" pull "$m" 2>&1 | tail -1; done
"$OLLAMA" list
kill %1
