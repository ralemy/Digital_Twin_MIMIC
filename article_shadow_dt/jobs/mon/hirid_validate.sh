#!/bin/bash
# =============================================================================
# Monitoring study, phase 4b: external validation on HiRID 1.1.1 (mon/hirid_validate.py).
# Step 1 runs the script end to end on synthetic cohorts (no HiRID data). Step 2 scores HiRID with the
# frozen MIMIC models (primary, H1 no-RRT, H2 circulatory failure); it refuses to run unless
# mon-freeze-ext-v2 is an ancestor of HEAD and mon/ + config/ match it.
#   sbatch --account=$DT_ACCOUNT jobs/mon/hirid_validate.sh            # both steps
#   sbatch --account=$DT_ACCOUNT --cpus-per-task=4 --mem=16G --time=01:00:00 jobs/mon/hirid_validate.sh synthetic
# =============================================================================
#SBATCH --job-name=mon-hirid-validate
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
umask 077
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
python -W ignore -m mon.hirid_validate --work-dir "$T/ext" --mimic-work-dir "$T/mimic" --v1-run smoke --d2-run ties_smoke \
    --run val_smoke --allow-unfrozen --bootstrap 100 --bootstrap-auc 20
grep "^## " "$T/ext/results/val_smoke/results.md"
if git rev-parse -q --verify "refs/tags/mon-freeze-ext-v2" >/dev/null; then
  echo "== freeze tag mon-freeze-ext-v2 present: the refusal check applies only before tagging =="
else
  echo "== refusal check (must fail without the tag) =="
  msg=$(python -m mon.hirid_validate --work-dir "$T/ext" --mimic-work-dir "$T/mimic" --run refuse 2>&1 || true)
  if grep -q "refusing to score HiRID" <<<"$msg"; then
    echo "refusal OK: $(grep refusing <<<"$msg")"
  else
    echo "REFUSAL CHECK FAILED"; exit 1
  fi
fi
[ "${1:-}" = synthetic ] && exit 0

echo "== step 2: HiRID =="
python -W ignore -m mon.hirid_validate --threads "${SLURM_CPUS_PER_TASK:-4}" --run "${2:-mon_hirid_v1}"
echo "== finished at $(date) =="
