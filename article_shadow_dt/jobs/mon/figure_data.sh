#!/bin/bash
# =============================================================================
# Aggregate curve data for manuscript figures (mon/figure_data.py): ROC/PR, alert-budget curves,
# lead times, EWS calibration bins, per-hospital AUROC; MIMIC test and eICU.
# Step 1 runs end to end on synthetic cohorts; step 2 uses the frozen models and v1 scores.
#   sbatch --account=$DT_ACCOUNT jobs/mon/figure_data.sh
# =============================================================================
#SBATCH --job-name=mon-figdata
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=03:00:00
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
python -W ignore -m mon.rescore_ties --work-dir "$T/mimic" --run ties_smoke --v1-run smoke --threads 2 --max-train-rows 50000 --bootstrap 50
python -m mon.synthetic --work-dir "$T/ext" --n 400
python -W ignore -m mon.figure_data --mimic-work-dir "$T/mimic" --eicu-work-dir "$T/ext" --out-dir "$T/fig" --v1-run smoke --allow-unfrozen --min-hospital-events 1
ls "$T/fig"/*; cat "$T/fig"/*/check.json
[ "${1:-}" = synthetic ] && exit 0

echo "== step 2: MIMIC test + eICU =="
python -W ignore -m mon.figure_data --threads "${SLURM_CPUS_PER_TASK:-4}"
echo "== finished at $(date) =="
