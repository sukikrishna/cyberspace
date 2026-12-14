#!/usr/bin/env bash
# GPU job array: one model per task. TASKFILE lines: "MODEL CTX". ARGS: extra arguments for run_company.py.
#   TASKFILE=research/company_eval/tasks_pilot.txt ARGS="--scenarios research/company_eval/scenarios_pilot.json --samples 5 --tag pilot" \
#     sbatch --array=0-4 research/company_eval/run_company.sbatch
#SBATCH --job-name=company-eval
#SBATCH --account=ham_lab
#SBATCH --partition=gpu,gpu_requeue
#SBATCH --requeue
#SBATCH --constraint=h100|h200|a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --output=company-eval-%A_%a.log
#SBATCH --open-mode=append
set -uo pipefail
cd "${REPO:-$SLURM_SUBMIT_DIR}"
read -r MODEL CTX SHARD < <(grep -v '^#' "$TASKFILE" | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
OLLAMA=${OLLAMA:-$HOME/.local/ollama/bin/ollama}
export OLLAMA_MODELS=${OLLAMA_MODELS:-/n/holylabs/ham_lab/Everyone/suki-research/ollama-models}
export OLLAMA_HOST=127.0.0.1:$((20000 + SLURM_JOB_ID % 20000))
export OLLAMA_NUM_PARALLEL=16 OLLAMA_FLASH_ATTENTION=1 OLLAMA_CONTEXT_LENGTH=${CTX:-4096} OLLAMA_MAX_LOADED_MODELS=1
echo "=== start $(date) on $(hostname), restart ${SLURM_RESTART_COUNT:-0}, MODEL=$MODEL SHARD=${SHARD:-} ARGS=$ARGS"
"$OLLAMA" serve 2>&1 | grep --line-buffered -v -E '^(slot|srv) ' > "ollama-$SLURM_JOB_ID.log" &
for i in $(seq 1 60); do curl -s "http://$OLLAMA_HOST/api/version" >/dev/null && break; sleep 2; done
grep "inference compute" "ollama-$SLURM_JOB_ID.log" | head -1
.venv/bin/python research/company_eval/run_company.py --model "$MODEL" --base-url "http://$OLLAMA_HOST/v1" --workers 16 $ARGS ${SHARD:+--shard $SHARD}
pkill -u "$USER" -f "ollama serve" -P $$ 2>/dev/null; kill $(jobs -p) 2>/dev/null
