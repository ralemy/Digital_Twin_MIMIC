#!/bin/bash
# =============================================================================
# Monitoring study, phase 4b: re-run the HiRID extraction (full cohort), add the circulatory-failure
# outcome (mon/hirid_circ.py), then the event-rate diagnostics (mon/hirid_diagnose.py). Aggregate output only:
# $SCRATCH/mon-work-hirid/hirid/{summary,diagnose}.json. CPU only; no model scored.
#   sbatch --account=$DT_ACCOUNT jobs/mon/hirid_diagnose.sh
# =============================================================================
#SBATCH --job-name=mon-hirid-diagnose
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:-$PWD}"
echo "== job ${SLURM_JOB_ID:-local} on $(hostname) at $(date) =="
module load StdEnv/2023 gcc arrow/25.0.0 python/3.11
source .venv/bin/activate
python -W ignore -m mon.hirid_extract --work-dir "$SCRATCH/mon-work-hirid" --threads "${SLURM_CPUS_PER_TASK:-4}" --memory-gb 48
python -W ignore -m mon.hirid_circ --work-dir "$SCRATCH/mon-work-hirid" --threads "${SLURM_CPUS_PER_TASK:-4}" --memory-gb 48
python -W ignore -m mon.hirid_diagnose --work-dir "$SCRATCH/mon-work-hirid" --threads "${SLURM_CPUS_PER_TASK:-4}"
echo "== finished at $(date) =="
