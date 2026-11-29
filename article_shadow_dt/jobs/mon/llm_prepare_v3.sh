#!/bin/bash
# =============================================================================
# Monitoring study, plan v3 part 4 (exploratory LLM iteration): prompts for arms R2L and R2E
# (config/mon/llm_risk_v3.yaml). R2E needs the frozen EWS from jobs/mon/rescore_ties.sh, so submit
# this with --dependency=afterok:<that job>. CPU only.
#
# Step 1 runs the whole v3 path on a synthetic cohort with the mock LLM (incl. logprob scoring);
# step 2 writes the MIMIC-IV prompts to $SCRATCH/mon-work/llm/prompts_{R2L,R2E}.parquet (private).
#
#   sbatch --account=$DT_ACCOUNT --dependency=afterok:<ties job> jobs/mon/llm_prepare_v3.sh
# =============================================================================
#SBATCH --job-name=mon-llm-prep3
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
echo "== job ${SLURM_JOB_ID:-local} on $(hostname) at $(date) =="
module load StdEnv/2023 gcc arrow/25.0.0 python/3.11
source .venv/bin/activate
C=config/mon/llm_risk_v3.yaml

SYN="${SLURM_TMPDIR:-$(mktemp -d)}/syn"
echo "== step 1: synthetic end-to-end check (mock LLM) =="
python -m mon.synthetic --work-dir "$SYN" --n 600
python -W ignore -m mon.run_nonllm --work-dir "$SYN" --run smoke --threads 2 --gbm-trees 50 \
    --max-train-rows 50000 --bootstrap 50
python -W ignore -m mon.rescore_ties --work-dir "$SYN" --run ties_smoke --v1-run smoke --threads 2 \
    --max-train-rows 50000 --bootstrap 50
python -m mon.llm_risk prepare --work-dir "$SYN" --n-patients 40 --radiology none     # v2 arms (R2 is reused)
python -m mon.llm_risk prepare --work-dir "$SYN" --llm-config $C --n-patients 40 --radiology none
python -c "import pandas as pd, sys; p = pd.read_parquet('$SYN/llm/prompts_R2E.parquet').prompt; sys.exit(0 if p.str.contains('early-warning model').mean() > 0.9 else 1)"
for s in 0 1; do
    python -m mon.llm_risk run --work-dir "$SYN" --arm R2 --shard $s --backend mock --batch 50
    for arm in R2L R2E; do
        python -m mon.llm_risk run --work-dir "$SYN" --llm-config $C --arm $arm --shard $s --backend mock --batch 50
    done
done
python -W ignore -m mon.llm_pilot_eval --work-dir "$SYN" --llm-config $C --run pilot3_smoke --threads 4 \
    --max-train-rows 50000 --bootstrap 50
test -s "$SYN/results/pilot3_smoke/pilot.md"
head -14 "$SYN/results/pilot3_smoke/pilot.md"

echo "== step 2: MIMIC-IV prompts =="
python -m mon.llm_risk prepare --work-dir "$SCRATCH/mon-work" --llm-config $C
echo "== finished at $(date) =="
