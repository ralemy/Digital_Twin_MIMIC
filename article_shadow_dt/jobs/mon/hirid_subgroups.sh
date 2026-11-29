#!/bin/bash
# =============================================================================
# HiRID post-hoc subgroups (mon/hirid_figures.py --part subgroups): sex, age, admission proxy.
# Step 1 runs end to end on synthetic cohorts; step 2 uses the frozen models on HiRID.
#   sbatch --account=$DT_ACCOUNT jobs/mon/hirid_figures.sh
# =============================================================================
#SBATCH --job-name=mon-hirid-sub
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=02:00:00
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
python -W ignore -m mon.rescore_ties --work-dir "$T/mimic" --run ties_smoke --v1-run smoke --threads 2 --max-train-rows 50000 --bootstrap 50   # saves the model files
python -m mon.synthetic --work-dir "$T/ext" --n 400
python -W ignore -m mon.hirid_figures --work-dir "$T/ext" --mimic-work-dir "$T/mimic" --out-dir "$T/fig" --v1-run smoke --run smoke --allow-unfrozen --part subgroups --bootstrap-auc 20
cat "$T/ext/results/smoke/subgroups_hirid.md"
[ "${1:-}" = synthetic ] && exit 0

echo "== step 2: HiRID =="
python -W ignore -m mon.hirid_figures --part subgroups --threads "${SLURM_CPUS_PER_TASK:-4}"
cat "$SCRATCH/mon-work-hirid/results/mon_hirid_v1/subgroups_hirid.md"
echo "== finished at $(date) =="
