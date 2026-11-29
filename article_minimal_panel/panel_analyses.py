#!/usr/bin/env python
"""Analyses of the minimal-panel article (five versus nineteen input variables).

  availability  eligibility of the two panels over all eligible stays, vital-sign hourly coverage and
                lactate availability (stays with any lactate in the first 48 h, share of hours)
  testsets      characteristics of the test sets of the six replications (Table 1)
  paired        five versus nineteen inputs on the same 450 test patients (Table 2, Figure 1A)
  cost          seconds per batch of 32 and GPU-hours of each run, from its Slurm logs (Section 3.3)
  all           availability, testsets and paired, in that order

Writes aggregates only (JSON) to $PANEL_OUT (default $SCRATCH/panel_analyses/out): no stay
identifiers, no per-patient values. Reads the run archive read-only.

The comparison, scoring and bootstrap helpers are those of article_orchestration/ (kuo1_analyses.py,
kuo_analyses.py), so every number is computed exactly as in the companion analyses; the availability
analysis reuses the experiment's own cohort code (src/extract_cohort.py).

Locations (environment variables): KUO1_ARCHIVE (run archive; default $SCRATCH/output), EXP1_DIR
(experiment code; default this repository), PANEL_OUT (output folder). The availability analysis also
needs MIMIC-IV, the item mapping and the raw panel caches of a five-variable and a nineteen-variable run,
as the experiment's step 2 uses them (paths from the configs given on the command line).

Usage:
    python article_minimal_panel/panel_analyses.py availability \\
        --lean-config config/config_alliance_lean.yaml --full-config config/config_alliance_full_v3_s43.yaml
    python article_minimal_panel/panel_analyses.py testsets
    python article_minimal_panel/panel_analyses.py paired
    python article_minimal_panel/panel_analyses.py cost --logs five:<L1 logs> ... nineteen:<F1 logs> ...
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "article_orchestration"))
sys.path.insert(1, str(REPO / "src"))
import kuo1_analyses as k1  # noqa: E402
import kuo_analyses as ka  # noqa: E402

OUT = Path(os.environ.get("PANEL_OUT", os.path.expandvars("$SCRATCH/panel_analyses/out")))
FIVE = k1.FIVE
CORE_IDX = list(range(len(FIVE)))           # the core five are the first five variables of both panels
PAIRED_CONDITIONS = ["naive", "gbm", "lstm", "single_model_llm", "full_pipeline"]
FIVE_INPUT_COMPARATORS = ["single_model_llm", "gbm", "recent_mean", "lstm"]


def write(name: str, body: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    body = {"analysis": name, "experiment_code": "864e8e1 (this repository)", **body}
    (OUT / f"panel_{name}.json").write_text(json.dumps(k1.strip(body), indent=1, default=float))
    print("wrote", OUT / f"panel_{name}.json")


# ---------------------------------------------------------------- availability
def availability(lean_config: str, full_config: str) -> dict:
    """Coverage over every eligible stay (not the 3,000-stay samples), with the experiment's own code."""
    from common import load_config, get_duckdb_connection
    import extract_cohort as ec

    out = {}
    for panel, path in (("five", lean_config), ("nineteen", full_config)):
        cfg = copy.deepcopy(load_config(path))
        cfg["cohort"]["max_patients"] = None          # keep every stay that passes the coverage rule
        mapping = json.loads((Path(cfg["paths"]["cache_dir"]) / "item_mapping.json").read_text())
        con = get_duckdb_connection(cfg)
        eligible = ec.build_eligible_stays(con, cfg)
        eligible.attrs["n_vars"] = len(cfg["variables"])
        ec.cache_panel_raw(con, cfg, eligible, mapping)  # reuses the cached raw panel when present
        con.close()
        cohort, panel_long = ec.resample_and_filter(cfg, eligible, mapping)
        total_h = ec._window_hours(cfg)
        n_all, n_ok = int(eligible["stay_id"].nunique()), int(cohort["stay_id"].nunique())
        res = {"stays_age_first_stay_length": n_all, "eligible": n_ok, "eligible_pct": 100 * n_ok / n_all}
        if panel == "five":
            hours = panel_long.groupby("variable")["stay_id"].size() / (n_ok * total_h)
            res["share_of_hours_observed"] = {v: float(hours.get(v, 0.0)) for v in FIVE}
            lac = panel_long[panel_long["variable"] == "lactate"]
            res["stays_with_any_lactate_48h"] = int(lac["stay_id"].nunique())
            res["stays_with_any_lactate_48h_pct"] = 100 * lac["stay_id"].nunique() / n_ok
        out[panel] = res
    write("availability", out)
    return out


# ---------------------------------------------------------------- test sets (Table 1)
def testsets() -> dict:
    out = {}
    for panel in ("five", "nineteen"):
        ages, los, n, det, obs_cells, lac_hours = [], [], 0, 0, [], []
        per = {}
        for s in k1.samples(panel):
            cohort = pd.read_parquet(k1.O / k1.RUNDIR[s.run] / "work/cohort.parquet")
            test = cohort[cohort["split"] == "test"]
            d = k1.fc(s, "naive")
            yt = d["y_true"]                         # patients x hours x variables; NaN = not observed
            lac = yt[..., FIVE.index("lactate")]
            det_n = int(k1.det_mask(s).sum())
            per[s.label] = {"test_patients": int(len(test)), "vasopressor_start": det_n,
                            "observed_horizon_cells": float(np.mean(~np.isnan(yt))),
                            "lactate_observed_share_of_hours": float(np.mean(~np.isnan(lac)))}
            ages.append(test["age_at_admission"].to_numpy()); los.append(test["los_hours"].to_numpy())
            n += len(test); det += det_n
        a, l = np.concatenate(ages), np.concatenate(los)
        out[panel] = {"per_replication": per, "test_patients": n, "vasopressor_start": det,
                      "vasopressor_start_pct": 100 * det / n,
                      "age_mean": float(a.mean()), "age_sd": float(a.std(ddof=1)),
                      "los_hours_median": float(np.median(l)),
                      "los_hours_iqr": [float(np.percentile(l, 25)), float(np.percentile(l, 75))]}
    write("testsets", out)
    return out


# ---------------------------------------------------------------- paired comparison (Table 2, Figure 1A)
def paired() -> dict:
    five = k1.Sample("FC", "s42", "tri_lean_exp3.4", "five")
    five.results = k1.O / k1.FULLCOHORT_RUN / "work/results_tuned"
    nine = k1.Sample("FIR", "s42", "tri_lean_exp3.4", "nineteen")
    nine.results = k1.O / k1.FIR_RUN / "work/results_tuned"

    def core(sample, cond):
        d = k1.fc(sample, cond)
        return d, d["y_true"][..., CORE_IDX], d["y_pred"][..., CORE_IDX]

    out = {"five_minus_nineteen": {}, "mae_core": {}, "five_input_pipeline_minus": {}}
    for cond in PAIRED_CONDITIONS:
        d5, t5, p5 = core(five, cond)
        d19, t19, p19 = core(nine, cond)
        k1.check(f"paired {cond}: same patients", np.array_equal(d5["stay_ids"], d19["stay_ids"]))
        k1.check(f"paired {cond}: same observations", ka.nan_equal(t5, t19), fatal=False)
        s5, s19 = ka.per_patient(t5, p5)[0], ka.per_patient(t19, p19)[0]
        keep = ~np.isnan(s5 - s19)
        out["five_minus_nineteen"][cond] = {"five_mean": float(np.nanmean(s5)), "nineteen_mean": float(np.nanmean(s19)),
                                            **k1.summary((s5 - s19)[keep], s19[keep])}
        if cond == "full_pipeline":
            out["mae_core"] = {v: {"five": float(np.nanmean(np.abs(t5[..., j] - p5[..., j]))),
                                   "nineteen": float(np.nanmean(np.abs(t19[..., j] - p19[..., j])))}
                               for j, v in enumerate(FIVE)}
    base = ka.per_patient(*core(five, "full_pipeline")[1:])[0]
    for cond in FIVE_INPUT_COMPARATORS:
        if not k1.has(five, cond):
            k1.check(f"five-input comparator {cond} present in {k1.FULLCOHORT_RUN}", False, fatal=False)
            continue
        other = ka.per_patient(*core(five, cond)[1:])[0]
        keep = ~np.isnan(base - other)
        out["five_input_pipeline_minus"][cond] = k1.summary((base - other)[keep], other[keep])

    cohort = pd.read_parquet(k1.O / k1.FIR_RUN / "work/cohort.parquet")
    test = cohort[cohort["split"] == "test"]
    out["population"] = {"test_patients": int(len(test)), "age_mean": float(test["age_at_admission"].mean()),
                         "age_sd": float(test["age_at_admission"].std(ddof=1)),
                         "vasopressor_start_pct": 100 * float(k1.det_mask(nine).mean())}
    write("paired", out)
    return out


# ---------------------------------------------------------------- computing cost (Section 3.3, Figure 1B)
BATCH_RE = re.compile(r"Condition '([^']+)': batch (\d+)/(\d+) done \((\d+)s/batch")
JOB_RE = re.compile(r"-(\d+)\.out$")


def cost(log_dirs: list[str]) -> dict:
    """Seconds per batch of 32 and GPU-hours of each run, from the run's Slurm .out files.

    Each argument is "<panel>:<run log folder>" (for jobs/run_all.sh, $DT_LOGS_ROOT/<run>/). Seconds per
    batch: the last "batch i/n done (Ns/batch ...)" line of each LLM condition in each job (pipeline.py logs
    the running mean of the batches that job computed). GPU-hours: elapsed time x allocated GPUs of every
    job whose .out file is in the folder, from Slurm accounting (sacct); jobs older than the cluster's
    accounting retention are reported as missing."""
    out = {}
    for item in log_dirs:
        panel, _, folder = item.partition(":")
        folder = Path(folder)
        per_cond, jobs = {}, []
        for f in sorted(folder.rglob("*.out")):
            last = {}
            for line in f.read_text(errors="replace").splitlines():
                m = BATCH_RE.search(line)
                if m:
                    last[m.group(1)] = int(m.group(4))
            for c, s in last.items():
                per_cond.setdefault(c, []).append(s)
            jm = JOB_RE.search(f.name)
            if jm:
                jobs.append(jm.group(1))
        gpu_h, missing = 0.0, []
        for jid in sorted(set(jobs)):
            try:
                row = subprocess.run(["sacct", "-j", jid, "-X", "-n", "-P", "--format=ElapsedRaw,AllocTRES"],
                                     capture_output=True, text=True, timeout=60).stdout.strip().splitlines()
            except (OSError, subprocess.SubprocessError):
                row = []
            if not row:
                missing.append(jid)
                continue
            el, _, tres = row[0].partition("|")
            g = re.search(r"gres/gpu(?::[^=,]+)?=(\d+)", tres)
            gpu_h += int(el or 0) * (int(g.group(1)) if g else 0) / 3600
        out.setdefault(panel, {})[folder.name] = {
            "seconds_per_batch": {c: {"median": float(np.median(v)), "min": min(v), "max": max(v), "jobs": len(v)}
                                  for c, v in sorted(per_cond.items())},
            "jobs": len(set(jobs)), "gpu_hours": round(gpu_h, 1), "jobs_without_accounting": len(missing)}
    write("cost", out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["availability", "testsets", "paired", "cost", "all"])
    ap.add_argument("--lean-config", default=str(REPO / "config/config_alliance_lean.yaml"))
    ap.add_argument("--full-config", default=str(REPO / "config/config_alliance_full_v3_s43.yaml"))
    ap.add_argument("--logs", nargs="+", default=[], metavar="PANEL:FOLDER",
                    help="cost: run log folders, e.g. five:$DT_LOGS_ROOT/L1 nineteen:$DT_LOGS_ROOT/F1")
    a = ap.parse_args()
    if a.what == "cost":
        if not a.logs:
            ap.error("cost needs --logs five:<folder> ... nineteen:<folder> ...")
        cost(a.logs)
        return
    if a.what in ("availability", "all"):
        availability(a.lean_config, a.full_config)
    if a.what in ("testsets", "all"):
        testsets()
    if a.what in ("paired", "all"):
        paired()


if __name__ == "__main__":
    main()
