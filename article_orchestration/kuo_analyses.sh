#!/bin/bash
#SBATCH --job-name=kuo_analyses
#SBATCH --account=def-CHANGEME
#SBATCH --time=0:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=%x-%j.out
# Article 2, Kuo review: Analyses A and B (article2/nibi_analysis_plan.md). CPU only.
set -u
K=$SCRATCH/kuo_analyses
DT_REPO=${DT_REPO:-$HOME/Digital_Twin_MIMIC}
cd $K
module load StdEnv/2023 gcc arrow/25.0.0 python/3.11
source $DT_REPO/.venv/bin/activate
touch $K/.start_stamp
python kuo_analyses.py all 2>&1
rc=$?
echo "exit code: $rc"
{
  echo; echo "## Pre-transfer check (§6.5)"; echo; echo '```'
  cd $K/out
  grep -nE '\b[0-9]{8}\b' *.json *.md || echo "no 8-digit integers (no stay_ids) in json/md"
  ls -la
  echo '```'; echo
  n=$(find $SCRATCH/output -newer $K/.start_stamp | wc -l)
  echo "Files under $SCRATCH/output modified during the run: $n"
} >> $K/out/kuo_run_report.md
exit $rc
