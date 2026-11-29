#!/bin/bash
# =============================================================================
# Monitoring study, plan v2: evaluate the LLM risk-assessor pilot (mon/llm_pilot_eval.py). CPU only.
#   sbatch --account=$DT_ACCOUNT jobs/mon/llm_pilot_eval.sh [run-name] [out|out_smoke]
# =============================================================================
#SBATCH --job-name=mon-llm-eval
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
echo "== job ${SLURM_JOB_ID:-local} on $(hostname) at $(date) =="
module load StdEnv/2023 gcc arrow/25.0.0 python/3.11
source .venv/bin/activate
python -W ignore -m mon.llm_pilot_eval --work-dir "$SCRATCH/mon-work" --run "${1:-mon_llm_pilot_v1}" --out-subdir "${2:-out}" --llm-config "${MON_LLM_CONFIG:-config/mon/llm_risk.yaml}"
echo "== finished at $(date) =="
