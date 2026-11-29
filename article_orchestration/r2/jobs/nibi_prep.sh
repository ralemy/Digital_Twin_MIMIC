#!/bin/bash
#SBATCH --job-name=r2_prep
#SBATCH --account=def-CHANGEME
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=%x-%j.out
# R2 on Nibi: export the inputs (with checks), run the tests, and a tiny dry run of all four models.
# Usage: sbatch article_orchestration/r2/jobs/nibi_prep.sh [five|nineteen]   (from the repo root)
#        SKIP_EXPORT=1 sbatch ...  reruns only the tests and the dry run
set -euo pipefail
PANEL=${1:-five}
REPO=${DT_REPO:-$HOME/Digital_Twin_MIMIC}
export R2_DATA=$SCRATCH/kuo1_r2/inputs R2_OUT=$SCRATCH/kuo1_r2/work
cd $REPO
module load StdEnv/2023 python/3.11
echo "== commit $(git rev-parse --short HEAD); node $(hostname)"
touch $SCRATCH/kuo1_r2/.prep_start
source $REPO/.venv/bin/activate
if [ "${SKIP_EXPORT:-0}" = 1 ]; then echo "== export skipped (SKIP_EXPORT=1)"; else python article_orchestration/r2/export_inputs.py $PANEL; fi
deactivate
source $SCRATCH/kuo1_r2/venv/bin/activate
python article_orchestration/r2/tests/test_r2.py L1 $SCRATCH/output/tri_lean_exp3.4/trillium/work/results_tuned/naive_raw.npz
python article_orchestration/r2/r2run.py dryrun --reps L1 --models nbeats,patchtst,tide,tft --workers 4 --threads 1 --n-train 50 --steps 20
sha256sum $R2_DATA/*.npz
echo "files under $SCRATCH/output newer than the start: $(find $SCRATCH/output -newer $SCRATCH/kuo1_r2/.prep_start | wc -l)"
