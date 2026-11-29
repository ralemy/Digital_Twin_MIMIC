#!/bin/bash
#SBATCH --job-name=r2_score
#SBATCH --account=def-CHANGEME
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=%x-%j.out
# R2 scoring on Nibi (aggregates to $SCRATCH/kuo1_r2/out unless R2_SCORE_OUT is set).
# Usage: sbatch article_orchestration/r2/jobs/nibi_score.sh [five|nineteen]   (from the repo root)
set -uo pipefail
DT_REPO=${DT_REPO:-$HOME/Digital_Twin_MIMIC}
cd $DT_REPO
module load StdEnv/2023 python/3.11
source $DT_REPO/.venv/bin/activate
touch $SCRATCH/kuo1_r2/.score_start
python article_orchestration/r2/score.py ${1:-five}
rc=$?
OUTDIR=${R2_SCORE_OUT:-$SCRATCH/kuo1_r2/out}
{
  echo; echo "## Pre-transfer check"; echo; echo '```'
  cd $OUTDIR && grep -nE '\b[0-9]{8}\b' kuo1_R2_*.json kuo1_R2_tables*.md 2>&1 || echo "no 8-digit integers (no stay_ids)"
  ls -la $OUTDIR
  echo "files under $SCRATCH/output newer than the start: $(find $SCRATCH/output -newer $SCRATCH/kuo1_r2/.score_start | wc -l)"
  echo '```'
} > $OUTDIR/pretransfer.txt
cat $OUTDIR/pretransfer.txt
exit $rc
