#!/bin/bash
# =============================================================================
# Monitoring study, phase 4: external validation on eICU-CRD 2.0 (mon/eicu_validate.py).
# Step 1 runs the script end to end on synthetic cohorts (no eICU data). Step 2 scores eICU with the
# frozen MIMIC models; it refuses to run unless HEAD carries the tag mon-freeze-ext-v1.
#   sbatch --account=$DT_ACCOUNT jobs/mon/eicu_validate.sh            # both steps
#   sbatch --account=$DT_ACCOUNT jobs/mon/eicu_validate.sh synthetic  # step 1 only
# =============================================================================
#SBATCH --job-name=mon-eicu-validate
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=04:00:00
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
python -W ignore -m mon.eicu_validate --work-dir "$T/ext" --mimic-work-dir "$T/mimic" --v1-run smoke --d2-run ties_smoke \
    --run val_smoke --allow-unfrozen --bootstrap 100 --bootstrap-auc 20 --min-hospital-events 1
head -20 "$T/ext/results/val_smoke/results.md"
[ "${1:-}" = synthetic ] && exit 0

echo "== step 2: eICU-CRD =="
python -W ignore -m mon.eicu_validate --threads "${SLURM_CPUS_PER_TASK:-4}" --run "${2:-mon_eicu_v1}"
echo "== finished at $(date) =="
