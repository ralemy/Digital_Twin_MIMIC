#!/bin/bash
# =============================================================================
# Manuscript extras (mon/manuscript_extras.py): pre-specified temporal check, outcome
# variants, secondary outcomes, Table 1, EWS feature importance, subgroups (MIMIC test, eICU).
# Step 1 runs end to end on synthetic cohorts; step 2 uses the frozen models and v1 scores.
#   sbatch --account=$DT_ACCOUNT jobs/mon/manuscript_extras.sh
# =============================================================================
#SBATCH --job-name=mon-extras
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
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
python -W ignore -m mon.manuscript_extras --mimic-work-dir "$T/mimic" --eicu-work-dir "$T/ext" --v1-run smoke --d2-run ties_smoke --run extras_smoke --allow-unfrozen --bootstrap-auc 20 --shap-rows 2000
head -40 "$T/mimic/results/extras_smoke/results.md"
[ "${1:-}" = synthetic ] && exit 0

echo "== step 2: MIMIC test + eICU =="
python -W ignore -m mon.manuscript_extras --threads "${SLURM_CPUS_PER_TASK:-4}"
echo "== finished at $(date) =="
