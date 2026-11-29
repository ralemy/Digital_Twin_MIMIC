#!/bin/bash
# =============================================================================
# Monitoring study, phase 1: every non-LLM result (mon/run_nonllm.py): forecasters, residual detectors, comparators, evaluation.
# CPU only. Needs cache/{cohort,hourly,outcomes}.parquet (jobs/mon/extract.sh, jobs/mon/outcomes.sh).
# Peak memory should be checked with seff afterwards and the request trimmed.
#
# Patient-level caches go to the private work directory ($SCRATCH/mon-work, mode 700).
# Aggregate results: $SCRATCH/mon-work/results/<run>/results.{json,md}. Optional argument: run name.
#
# Submit from the repository base:
#   sbatch --account=$DT_ACCOUNT jobs/mon/run_nonllm.sh [run-name]
# Uses its own .venv (see docs/summary.md); it does not use
# jobs/setup_bash.sh, which would rewrite the dissertation's ~/.bashrc settings.
# =============================================================================
#SBATCH --job-name=mon-nonllm
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
MIMIC_DIR="${DT_MIMIC_DIR:-$HOME/physionet.org/files/mimiciv/3.1}"

echo "== job ${SLURM_JOB_ID:-local} on $(hostname) at $(date) =="
module load StdEnv/2023 gcc arrow/25.0.0 python/3.11
source .venv/bin/activate

python -W ignore -m mon.run_nonllm --work-dir "$SCRATCH/mon-work" --run "${1:-mon_nonllm_v1}" --threads "${SLURM_CPUS_PER_TASK:-4}"

echo "== finished at $(date) =="
