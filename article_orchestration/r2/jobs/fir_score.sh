#!/bin/bash
#SBATCH --job-name=r2_score_fir
#SBATCH --account=def-CHANGEME
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=%x-%j.out
# R2 scoring on Fir (used while Nibi was down). Same code as nibi_score.sh; inputs are copies under
# $SCRATCH/kuo1_fir: the seven archive run folders (output/), experiment code at bc02034 (exp1/src; 864e8e1 here), the
# helper module (kuo_analyses/), the R2 forecasts (kuo1_r2/results) and a venv with the exp1 package versions.
# Usage (from the clone $SCRATCH/kuo1_fir/repo): sbatch article_orchestration/r2/jobs/fir_score.sh [five|nineteen]
set -uo pipefail
F=$SCRATCH/kuo1_fir
cd $F/repo
module load StdEnv/2023 python/3.11.5
source $F/venv/bin/activate
export KUO1_ARCHIVE=$F/output EXP1_DIR=$F/exp1 KUO_ANALYSES_DIR=$F/kuo_analyses KUO1_HERE=$F/kuo1_analyses R2_BASE=$F/kuo1_r2
umask 077
touch $F/.score_start
python article_orchestration/r2/score.py ${1:-five}
rc=$?
OUTDIR=$R2_BASE/out
{
  echo; echo "## Pre-transfer check"; echo; echo '```'
  cd $OUTDIR && grep -nE '\b[0-9]{8}\b' kuo1_R2_*.json kuo1_R2_tables*.md 2>&1 || echo "no 8-digit integers (no stay_ids)"
  ls -la $OUTDIR
  echo "files under the archive copy newer than the start: $(find $KUO1_ARCHIVE -newer $F/.score_start | wc -l)"
  echo '```'
} > $OUTDIR/pretransfer.txt
cat $OUTDIR/pretransfer.txt
exit $rc
