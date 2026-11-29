#!/bin/bash
#SBATCH --job-name=kuo1_analyses
#SBATCH --account=def-CHANGEME
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=%x-%j.out
# Article 1, Kuo review: analyses C1-C7 (nibi_analysis_plan.md). CPU only.
# Usage: sbatch kuo1_analyses.sh [check|C1..C7|R1report|all]
set -u
K=${KUO1_HERE:-$SCRATCH/kuo1_analyses}
DT_REPO=${DT_REPO:-$HOME/Digital_Twin_MIMIC}
cd $K
module load StdEnv/2023 python/3.11
source $DT_REPO/.venv/bin/activate
touch $K/.start_stamp
# R1 job record (aggregate: job ids, states, elapsed, GPU-hours = elapsed x 1 GPU)
python - <<'PY'
import json, os, re, subprocess
from pathlib import Path
R = Path(os.environ.get("KUO1_R1_DIR", os.path.expandvars("$SCRATCH/kuo1_r1")))
jobs = []
for f in sorted((R / "logs").glob("kuo1_r1-*.out")):
    jid = f.stem.split("-")[-1]
    head = f.read_text(errors="replace").splitlines()[0]
    mode = re.search(r"\((\w+)\)", head)
    row = subprocess.run(["sacct", "-j", jid, "-X", "-n", "-P", "--format=State,ElapsedRaw,AllocTRES"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    st, el, tres = (row[0].split("|") + ["", "", ""])[:3] if row else ("", "0", "")
    jobs.append({"job_id": jid, "mode": mode.group(1) if mode else None, "state": st, "elapsed_s": int(el or 0),
                 "gpu_hours": round(int(el or 0) / 3600, 3), "alloc_tres": tres})
(R / "r1_jobs.json").write_text(json.dumps({"jobs": jobs, "total_gpu_hours": round(sum(j["gpu_hours"] for j in jobs), 3)}, indent=1))
print("r1_jobs.json:", json.dumps(jobs))
PY
python $DT_REPO/article_orchestration/kuo1_analyses.py ${1:-all} 2>&1
rc=$?
echo "exit code: $rc"
{
  echo; echo "## Pre-transfer check"; echo; echo '```'
  cd $K/out
  grep -nE '\b[0-9]{8}\b' *.json *.md *.log || echo "no 8-digit integers (no stay_ids)"
  ls -la
  echo "files under $SCRATCH/output newer than the start stamp: $(find $SCRATCH/output -newer $K/.start_stamp | wc -l)"
  echo '```'
} >> $K/out/kuo1_run_report.md
exit $rc
