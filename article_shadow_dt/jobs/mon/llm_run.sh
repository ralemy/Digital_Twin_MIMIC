#!/bin/bash
# =============================================================================
# Monitoring study, plan v2: LLM risk-assessor pilot on one GPU (mon/llm_risk.py run).
# Local Ollama only (per-job port, jobs/ollama_lib.sh); Med42-70B from $SCRATCH/ollama-local/models.
# Resumable: resubmitting skips answers already written.
#
#   sbatch --account=$DT_ACCOUNT jobs/mon/llm_run.sh <arm> <shard> [limit]
# Plan v3 arms: sbatch --export=ALL,MON_LLM_CONFIG=config/mon/llm_risk_v3.yaml ...
# limit > 0 is a smoke run (that many prompts, written to llm/out_smoke/).
# =============================================================================
#SBATCH --job-name=mon-llm
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128000M
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
ARM=${1:?arm}; SHARD=${2:?shard}; LIMIT=${3:-0}
echo "== job ${SLURM_JOB_ID:-local} on $(hostname) at $(date): arm $ARM shard $SHARD limit $LIMIT =="
module load StdEnv/2023 gcc arrow/25.0.0 python/3.11
source .venv/bin/activate
export PATH="$HOME/ollama-local/bin:$PATH" OLLAMA_MODELS="$SCRATCH/ollama-local/models" DT_LOG_DIR="$PWD/logs"
source jobs/ollama_lib.sh
# Server settings: 8 request slots, flash attention (as llm_risk.yaml); the lean config only supplies defaults.
start_ollama config/config_alliance_lean.yaml "mon-$ARM-$SHARD" 8 1
python -m mon.llm_risk run --work-dir "$SCRATCH/mon-work" --llm-config "${MON_LLM_CONFIG:-config/mon/llm_risk.yaml}" --arm "$ARM" --shard "$SHARD" --limit "$LIMIT"
echo "== finished at $(date) =="
