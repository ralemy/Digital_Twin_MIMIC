#!/bin/bash
# =============================================================================
# Monitoring study: do forecast residuals add to a supervised EWS? (mon/incremental_ews.py; deviation D1, step 2)
# Calib and tune splits only, cross-fitted; the test split is not read. CPU only.
# Step 1 checks the script on a synthetic cohort in $SLURM_TMPDIR; step 2 runs on MIMIC-IV.
# Aggregate results: $SCRATCH/mon-work/results/<run>/incremental.{json,md}. Optional argument: run name.
#
#   sbatch --account=$DT_ACCOUNT jobs/mon/incremental_ews.sh [run-name]
# =============================================================================
#SBATCH --job-name=mon-incr
#SBATCH --cpus-per-task=8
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
python -W ignore -m mon.run_nonllm --work-dir "$SYN" --run smoke --threads 4 --gbm-trees 50 \
    --max-train-rows 50000 --bootstrap 100 --forecasters gbm_stable
python -W ignore -m mon.incremental_ews --work-dir "$SYN" --run incr_smoke --ref-run smoke --trees 50 --bootstrap 20
test -s "$SYN/results/incr_smoke/incremental.md"

echo "== step 2: MIMIC-IV =="
python -W ignore -m mon.incremental_ews --work-dir "$SCRATCH/mon-work" --run "${1:-mon_incr_v1}" \
    --threads "${SLURM_CPUS_PER_TASK:-4}"

echo "== finished at $(date) =="
