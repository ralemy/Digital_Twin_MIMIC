"""Smoke test of the monitoring pipeline on synthetic data (no real data, CPU, about 1 minute).

    python -m mon.smoke_test [--work-dir DIR]

It checks that:
- the whole non-LLM path runs;
- every detector is evaluated on the same patients;
- bootstrap CIs contain their point estimates;
- the detectors find the planted deterioration: the stable-course residual
  detector at lead 6 and the supervised model beat chance on hourly AUROC.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=None)
    a = ap.parse_args()
    work = Path(a.work_dir or tempfile.mkdtemp(prefix="mon_smoke_"))
    py = sys.executable
    subprocess.run([py, "-m", "mon.synthetic", "--work-dir", str(work), "--n", "600"], check=True)
    subprocess.run([py, "-W", "ignore", "-m", "mon.run_nonllm", "--work-dir", str(work), "--run", "smoke",
                    "--threads", "2", "--gbm-trees", "50", "--max-train-rows", "50000", "--bootstrap", "300"],
                   check=True)
    r = json.loads((work / "results" / "smoke" / "results.json").read_text())
    pb = str(r["config"]["evaluation"]["primary_budget"])
    fails = []
    ns = {d["budgets"][pb]["test"]["patients"] for d in r["detectors"].values()}
    if len(ns) != 1:
        fails.append(f"detectors evaluated on different patient sets: {ns}")
    for k, d in r["detectors"].items():
        s, ci = d["budgets"][pb]["test"]["sensitivity"], d["bootstrap_primary"]["sensitivity"]
        if not (ci[0] - 1e-9 <= s <= ci[1] + 1e-9):
            fails.append(f"{k}: sensitivity {s} outside its CI {ci}")
    for k, floor in (("resid_gbm_stable_l6", 0.65), ("supervised_ews", 0.8), ("news2", 0.6)):
        auc = r["detectors"][k]["discrimination_test"].get("hourly_auroc_event_6h")
        if auc is None or auc < floor:
            fails.append(f"{k}: hourly AUROC {auc} < {floor}")
    print(f"smoke test: {len(r['detectors'])} detectors, results in {work / 'results' / 'smoke'}")
    if fails:
        print("FAILED:\n  " + "\n  ".join(fails))
        sys.exit(1)
    print("PASSED")


if __name__ == "__main__":
    main()
