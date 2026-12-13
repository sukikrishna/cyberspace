#!/usr/bin/env bash
# CPU job: rebuild LLM-agent tables/figures (bootstraps take minutes; keep off login nodes).
#SBATCH --job-name=popwatch-analyze
#SBATCH --account=ham_lab
#SBATCH --partition=serial_requeue,shared
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=1:00:00
#SBATCH --output=popwatch-analyze-%j.log
set -uo pipefail
cd "${REPO:-$SLURM_SUBMIT_DIR}"
for s in research/llm_agents/analyze_validity.py research/llm_agents/analyze_kw.py research/llm_agents/analyze_robustness.py paper/icml/make_llm_results.py; do
  echo "===== $s $(date)"; .venv/bin/python "$s" || echo "FAILED $s"
done
echo "===== done $(date)"
