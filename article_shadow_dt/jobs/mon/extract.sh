#!/bin/bash
# =============================================================================
# Monitoring study, phase 1: hourly extraction (mon/extract.py). Scans chartevents once.
# CPU only. Resumable: raw_*.parquet steps that exist are reused.
# Peak memory should be checked with seff afterwards and the request trimmed.
#
# Patient-level caches go to the private work directory ($SCRATCH/mon-work, mode 700).
# Aggregate summary: $SCRATCH/mon-work/extract/summary.json.
#
# Submit from the repository base:
#   sbatch --account=$DT_ACCOUNT jobs/mon/extract.sh
# Uses its own .venv (see docs/summary.md); it does not use
# jobs/setup_bash.sh, which would rewrite the dissertation's ~/.bashrc settings.
# =============================================================================
#SBATCH --job-name=mon-extract
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
MIMIC_DIR="${DT_MIMIC_DIR:-$HOME/physionet.org/files/mimiciv/3.1}"

echo "== job ${SLURM_JOB_ID:-local} on $(hostname) at $(date) =="
module load StdEnv/2023 gcc arrow/25.0.0 python/3.11
source .venv/bin/activate

python -W ignore -m mon.extract \
    --mimic-dir "$MIMIC_DIR" \
    --work-dir "$SCRATCH/mon-work" \
    --threads "${SLURM_CPUS_PER_TASK:-4}" \
    --memory-gb 36

echo "== finished at $(date) =="
