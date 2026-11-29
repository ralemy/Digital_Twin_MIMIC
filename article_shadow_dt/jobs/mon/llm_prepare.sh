#!/bin/bash
# =============================================================================
# Monitoring study, plan v2: prompts for the LLM risk-assessor pilot (mon/llm_risk.py prepare). CPU only.
# Step 1 runs prepare -> mock run -> pilot evaluation on a synthetic cohort in $SLURM_TMPDIR.
# Step 2 builds the real pilot prompts in $SCRATCH/mon-work/llm (private; contains patient data).
#
#   sbatch --account=$DT_ACCOUNT jobs/mon/llm_prepare.sh
# =============================================================================
#SBATCH --job-name=mon-llm-prep
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
echo "== job ${SLURM_JOB_ID:-local} on $(hostname) at $(date) =="
module load StdEnv/2023 gcc arrow/25.0.0 python/3.11
source .venv/bin/activate

SYN="${SLURM_TMPDIR:-$(mktemp -d)}/syn"
echo "== step 1: synthetic end-to-end check (mock LLM) =="
python -m mon.synthetic --work-dir "$SYN" --n 600
python -m mon.llm_risk prepare --work-dir "$SYN" --n-patients 40 --radiology none
for arm in R2 R3; do for s in 0 1; do
    python -m mon.llm_risk run --work-dir "$SYN" --arm $arm --shard $s --backend mock --batch 50
done; done
python -W ignore -m mon.llm_pilot_eval --work-dir "$SYN" --run pilot_smoke --threads 4 --max-train-rows 50000 --bootstrap 50
test -s "$SYN/results/pilot_smoke/pilot.md"
cat "$SYN/results/pilot_smoke/pilot.md" | head -12

echo "== step 2: MIMIC-IV pilot prompts =="
python -m mon.llm_risk prepare --work-dir "$SCRATCH/mon-work"
echo "== finished at $(date) =="
