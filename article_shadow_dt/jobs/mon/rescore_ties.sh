#!/bin/bash
# =============================================================================
# Monitoring study, plan v3 part 3 (deviation D2): re-score the v1 results with tie-breaking for
# integer scores, and freeze the supervised EWS for external validation (mon/rescore_ties.py).
# Reads the test split (approved by the study team, 2026-11-12). CPU only.
#
# Step 1 checks the script end to end on a synthetic cohort in $SLURM_TMPDIR; step 2 runs on MIMIC-IV.
# Aggregate results: $SCRATCH/mon-work/results/<run>/results.{json,md}. Optional argument: run name.
#
#   sbatch --account=$DT_ACCOUNT jobs/mon/rescore_ties.sh [run-name]
# =============================================================================
#SBATCH --job-name=mon-ties
#SBATCH --cpus-per-task=12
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
python -W ignore -m mon.rescore_ties --work-dir "$SYN" --run ties_smoke --v1-run smoke --threads 2 \
    --max-train-rows 50000 --bootstrap 100
python - "$SYN/results/ties_smoke/results.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
bad = [k for k, d in r["detectors"].items() if not d["v1_reproduced"]]
assert not bad, f"v1 not reproduced for {bad}"
print("synthetic check passed:", len(r["detectors"]), "detectors reproduce v1")
PY

echo "== step 2: MIMIC-IV =="
python -W ignore -m mon.rescore_ties --work-dir "$SCRATCH/mon-work" --run "${1:-mon_v1_tiebreak}" \
    --threads "${SLURM_CPUS_PER_TASK:-4}"

echo "== finished at $(date) =="
