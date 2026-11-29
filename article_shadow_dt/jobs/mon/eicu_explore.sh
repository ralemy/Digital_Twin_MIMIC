#!/bin/bash
# =============================================================================
# Monitoring study, phase 4 preparation: survey eICU-CRD 2.0 dictionaries (mon/eicu_explore.py).
# Aggregate counts only (labels, drug names, units), to $SCRATCH/mon-work/eicu/explore.json. CPU only.
#   sbatch --account=$DT_ACCOUNT jobs/mon/eicu_explore.sh
# =============================================================================
#SBATCH --job-name=mon-eicu-explore
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
echo "== job ${SLURM_JOB_ID:-local} on $(hostname) at $(date) =="
module load StdEnv/2023 gcc arrow/25.0.0 python/3.11
source .venv/bin/activate
python -m mon.eicu_explore --threads "${SLURM_CPUS_PER_TASK:-4}"
echo "== finished at $(date) =="
