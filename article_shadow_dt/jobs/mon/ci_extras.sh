#!/bin/bash
# =============================================================================
# Confidence intervals for the manuscript (mon/ci_extras.py): overall MIMIC paired differences,
# absolute AUROC/AUPRC CIs, and the eICU/subgroup comparisons at 2,000 resamples. Nothing refitted.
# Step 1 runs end to end on synthetic cohorts; step 2 uses the frozen models and v1 scores.
#   sbatch --account=$DT_ACCOUNT jobs/mon/ci_extras.sh
# =============================================================================
#SBATCH --job-name=mon-ci
#SBATCH --cpus-per-task=6
#SBATCH --mem=80G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
echo "== job ${SLURM_JOB_ID:-local} on $(hostname) at $(date) =="
module load StdEnv/2023 gcc arrow/25.0.0 python/3.11
source .venv/bin/activate

T="${SLURM_TMPDIR:-$(mktemp -d)}"
echo "== step 1: synthetic check =="
python -m mon.synthetic --work-dir "$T/mimic" --n 600
python -W ignore -m mon.run_nonllm --work-dir "$T/mimic" --run smoke --threads 2 --gbm-trees 50 --max-train-rows 50000 --bootstrap 50
python -W ignore -m mon.rescore_ties --work-dir "$T/mimic" --run ties_smoke --v1-run smoke --threads 2 --max-train-rows 50000 --bootstrap 50   # saves the frozen EWS
python -m mon.synthetic --work-dir "$T/ext" --n 400
python -W ignore -m mon.ci_extras --mimic-work-dir "$T/mimic" --eicu-work-dir "$T/ext" --v1-run smoke --run ci_smoke --allow-unfrozen --bootstrap 30
head -30 "$T/mimic/results/ci_smoke/results.md"
[ "${1:-}" = synthetic ] && exit 0

echo "== step 2: MIMIC test + eICU =="
python -W ignore -m mon.ci_extras --threads "${SLURM_CPUS_PER_TASK:-4}"
echo "== finished at $(date) =="
