#!/bin/bash
# =============================================================================
# Monitoring study: residual-detector diagnostic after mon_nonllm_v1 (mon/diagnose_residuals.py;
# plan section 6.3, deviation D1). Calib and tune splits only; the test split is not read.
# Reuses <work>/preds from mon_nonllm_v1 (nothing is retrained). CPU only.
#
# Step 1 checks the script end to end on a synthetic cohort in $SLURM_TMPDIR; step 2 runs on MIMIC-IV.
# Aggregate results: $SCRATCH/mon-work/results/<run>/diagnostic.{json,md}. Optional argument: run name.
#
# Submit from the repository base:
#   sbatch --account=$DT_ACCOUNT jobs/mon/diagnose_residuals.sh [run-name]
# =============================================================================
#SBATCH --job-name=mon-diag
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

echo "== job ${SLURM_JOB_ID:-local} on $(hostname) at $(date) =="
module load StdEnv/2023 gcc arrow/25.0.0 python/3.11
source .venv/bin/activate

SYN="${SLURM_TMPDIR:-$(mktemp -d)}/syn"
echo "== step 1: synthetic check =="
python -m mon.synthetic --work-dir "$SYN" --n 600
python -W ignore -m mon.run_nonllm --work-dir "$SYN" --run smoke --threads 2 --gbm-trees 50 \
    --max-train-rows 50000 --bootstrap 100
python -W ignore -m mon.diagnose_residuals --work-dir "$SYN" --run diag_smoke --ref-run smoke --workers 4
test -s "$SYN/results/diag_smoke/diagnostic.md"

echo "== step 2: MIMIC-IV =="
python -W ignore -m mon.diagnose_residuals --work-dir "$SCRATCH/mon-work" --run "${1:-mon_diag_scaling_v1}" \
    --workers "${SLURM_CPUS_PER_TASK:-4}"

echo "== finished at $(date) =="
