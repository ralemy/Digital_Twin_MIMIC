#!/bin/bash
# =============================================================================
# Monitoring study, phase 0: cohort and event counts (mon/phase0_counts.py).
# CPU only. Reads MIMIC-IV icustays, patients, admissions, inputevents,
# procedureevents and diagnoses_icd; does NOT scan chartevents.
#
# Patient-level caches go to the private work directory ($SCRATCH/mon-work, mode 700).
# Aggregate reports go to $SCRATCH/mon-work/phase0/phase0_counts.{json,md}.
#
# Submit from the repository base:
#   sbatch --account=$DT_ACCOUNT jobs/mon/phase0_counts.sh
# Uses its own .venv (see docs/summary.md); it does not use
# jobs/setup_bash.sh, which would rewrite the dissertation's ~/.bashrc settings.
# =============================================================================
#SBATCH --job-name=mon-phase0-counts
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
MIMIC_DIR="${DT_MIMIC_DIR:-$HOME/physionet.org/files/mimiciv/3.1}"

echo "== job ${SLURM_JOB_ID:-local} on $(hostname) at $(date) =="
module load StdEnv/2023 gcc arrow/25.0.0 python/3.11
source .venv/bin/activate

python -W ignore -m mon.phase0_counts \
    --mimic-dir "$MIMIC_DIR" \
    --work-dir "$SCRATCH/mon-work" \
    --threads "${SLURM_CPUS_PER_TASK:-4}" \
    --memory-gb 16

echo "== finished at $(date) =="
