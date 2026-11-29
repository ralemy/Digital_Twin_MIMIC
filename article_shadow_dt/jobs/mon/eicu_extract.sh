#!/bin/bash
# =============================================================================
# Monitoring study, phase 4: eICU-CRD 2.0 extraction into the MIMIC schema (mon/eicu_extract.py).
# Step 1: a 3,000-stay random subset into $SCRATCH/mon-work-eicu-test (checks the whole path).
# Step 2: the full cohort into $SCRATCH/mon-work-eicu. CPU only; aggregate summary in <work>/eicu/summary.json.
# No model is scored here (that waits for the mon-freeze-ext-v1 tag).
#   sbatch --account=$DT_ACCOUNT jobs/mon/eicu_extract.sh
# =============================================================================
#SBATCH --job-name=mon-eicu-extract
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
echo "== job ${SLURM_JOB_ID:-local} on $(hostname) at $(date) =="
module load StdEnv/2023 gcc arrow/25.0.0 python/3.11
source .venv/bin/activate

echo "== step 1: 3,000-stay subset =="
rm -rf "$SCRATCH/mon-work-eicu-test"
python -W ignore -m mon.eicu_extract --work-dir "$SCRATCH/mon-work-eicu-test" --limit 3000 \
    --threads "${SLURM_CPUS_PER_TASK:-4}" --memory-gb 40
python -c "import json; s = json.load(open('$SCRATCH/mon-work-eicu-test/eicu/summary.json')); print(json.dumps({k: s[k] for k in ('stays', 'events', 'vasopressor_units', 'interval_counts')}, indent=1))"

echo "== step 2: full cohort =="
python -W ignore -m mon.eicu_extract --work-dir "$SCRATCH/mon-work-eicu" --threads "${SLURM_CPUS_PER_TASK:-4}" --memory-gb 40
echo "== finished at $(date) =="
