#!/bin/bash
# =============================================================================
# Monitoring study, phase 4b: HiRID 1.1.1 extraction into the MIMIC schema (mon/hirid_extract.py).
# Reads the unpacked raw-stage parquet in $SCRATCH/mon-work/hirid/raw (jobs/mon/hirid_explore.sh).
# Step 1: a 2,000-stay random subset into $SCRATCH/mon-work-hirid-test (checks the whole path).
# Step 2: the full cohort into $SCRATCH/mon-work-hirid. CPU only; aggregate summary in <work>/hirid/summary.json.
# No model is scored here (that waits for the mon-freeze-ext-v2 tag).
#   sbatch --account=$DT_ACCOUNT jobs/mon/hirid_extract.sh
# =============================================================================
#SBATCH --job-name=mon-hirid-extract
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:-$PWD}"
echo "== job ${SLURM_JOB_ID:-local} on $(hostname) at $(date) =="
module load StdEnv/2023 gcc arrow/25.0.0 python/3.11
source .venv/bin/activate

echo "== step 1: 2,000-stay subset =="
rm -rf "$SCRATCH/mon-work-hirid-test"
python -W ignore -m mon.hirid_extract --work-dir "$SCRATCH/mon-work-hirid-test" --limit 2000 \
    --threads "${SLURM_CPUS_PER_TASK:-4}" --memory-gb 48
python -c "import json; s = json.load(open('$SCRATCH/mon-work-hirid-test/hirid/summary.json')); print(json.dumps({k: s[k] for k in ('stays', 'events', 'interval_counts', 'seconds')}, indent=1))"

echo "== step 2: full cohort =="
python -W ignore -m mon.hirid_extract --work-dir "$SCRATCH/mon-work-hirid" --threads "${SLURM_CPUS_PER_TASK:-4}" --memory-gb 48
echo "== finished at $(date) =="
