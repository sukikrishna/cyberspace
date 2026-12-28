#!/usr/bin/env bash
# Code stored reasons with a judge model on one GPU. JUDGE and ARGS are passed through:
#   JUDGE=gpt-oss:120b ARGS="--tag c1 --per 150" sbatch --account=<account> research/company_eval/code_reasons.sbatch
#SBATCH --job-name=code-reasons
#SBATCH --partition=gpu_requeue,gpu_h200
#SBATCH --requeue
#SBATCH --constraint=h100|h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=8:00:00
#SBATCH --open-mode=append
set -uo pipefail
cd "${REPO:-$SLURM_SUBMIT_DIR}"
OLLAMA=${OLLAMA:-$HOME/.local/ollama/bin/ollama}
export OLLAMA_MODELS=${OLLAMA_MODELS:-$HOME/ollama-models}
export OLLAMA_HOST=127.0.0.1:$((20000 + SLURM_JOB_ID % 20000))
export OLLAMA_NUM_PARALLEL=16 OLLAMA_FLASH_ATTENTION=1 OLLAMA_CONTEXT_LENGTH=8192 OLLAMA_MAX_LOADED_MODELS=1
"$OLLAMA" serve > "ollama-$SLURM_JOB_ID.log" 2>&1 &
for i in $(seq 1 60); do curl -s "http://$OLLAMA_HOST/api/version" >/dev/null && break; sleep 2; done
.venv/bin/python research/company_eval/code_reasons.py --judge "$JUDGE" --base-url "http://$OLLAMA_HOST/v1" $ARGS
kill %1 2>/dev/null
