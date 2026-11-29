"""HiRID 1.1.1 figure data and Table 1 (2026-11-29). Post-freeze, analysis only.

Re-expresses the reported HiRID validation (mon/hirid_validate.py, run mon_hirid_v1) as the same
aggregate curve files that mon/figure_data.py writes for MIMIC and eICU, plus a Table 1 column built
with mon.manuscript_extras.table1. No refitting, no new tuning; thresholds are rate-matched (label-free)
as in the eICU figure data. HiRID is a single hospital, so there is no per-hospital file.

Outputs (aggregate only; counts 1-10 shown as "<11"):
- <figure out-dir>/hirid/{roc,pr,budget_curve,lead_time,calibration}.csv + check.json
- <hirid work>/results/<run>/table1_hirid.{json,md}
check.json lists the point estimates next to the values in results.json of the validation run.
--part subgroups (post hoc, added 2026-11-29 at the study team's request): detectors by sex, age band and admission proxy
(non-surgical vs surgical APACHE group), as the eICU subgroups in mon/manuscript_extras.py (rate-matched
thresholds set on all HiRID stays, applied within subgroups; no unit family, one ICU)
-> <hirid work>/results/<run>/subgroups_hirid.{json,md}.
Refuses to run unless mon/ and config/ match mon-freeze-ext-v2 (this file excepted) and are clean.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from mon import comparators, evaluate, residuals
from mon.eicu_sensitivity import frozen_scores
from mon.eicu_validate import jitter
from mon.figure_data import BUDGETS, DETS, INTEGER, RESID, calibration, curves, lead_bins, write
from mon.manuscript_extras import fill_missing, metrics, run_subgroups, sup, table1

log = logging.getLogger("mon.hirid_figures")
FREEZE_TAG = "mon-freeze-ext-v2"
SELF = "mon/hirid_figures.py"


def check_frozen():
    run = lambda *c: subprocess.run(list(c), capture_output=True, text=True)
    if FREEZE_TAG not in run("git", "tag", "-l", FREEZE_TAG).stdout.split():
        raise SystemExit(f"refusing: tag {FREEZE_TAG} does not exist")
    diff = [f for f in run("git", "diff", "--name-only", FREEZE_TAG, "--", "mon", "config").stdout.split() if f != SELF]
    dirty = run("git", "status", "--porcelain", "mon", "config").stdout.strip()
    if diff or dirty:
        raise SystemExit(f"refusing: mon/ and config/ must match {FREEZE_TAG} and be clean (changed: {diff}; "
                         f"uncommitted: {bool(dirty)})")


def subgroup_part(D, out, cohort, meta, cfg, a, resd, pb) -> None:
    """Post-hoc subgroups, as eICU in mon/manuscript_extras.py: thresholds rate-matched on all HiRID stays."""
    Dj = {det: (D[det].assign(score=jitter(D[det].score, 9)) if det in INTEGER else D[det]) for det in DETS}
    thr = {det: evaluate.threshold_for_budget(Dj[det], "score", pb, cfg) for det in DETS}
    groups = run_subgroups(D, Dj, {}, thr, out, cohort, "first_careunit", meta, cfg, a.bootstrap_auc)
    sg = {"run": a.run, "generated": time.strftime("%Y-%m-%d %H:%M"), "freeze_tag": FREEZE_TAG,
          "note": "post hoc (added 2026-11-29); admission=emergency/urgent is the non-surgical APACHE group proxy; "
                  "no unit family (one ICU)",
          "hirid_primary_check": metrics(D, Dj, {}, thr, out, cfg),
          "hirid_subgroups": {k: v for k, v in groups.items() if not k.startswith("unit=")}}
    (resd / "subgroups_hirid.json").write_text(json.dumps(sg, indent=1, default=str))
    L = [f"# HiRID subgroups (post-hoc): {a.run}", "", f"Generated {sg['generated']}; {sg['note']}. Rate-matched thresholds "
         f"at {pb}/pt-day set on all HiRID stays, applied within subgroups. Aggregate only; counts below 11 as <11.", "",
         "| group | patients | events | detector | hourly AUROC | sens | alerts/pt-day | PPV | EWS−NEWS2 hourly AUROC [95% CI] |",
         "|---|---|---|---|---|---|---|---|---|"]
    for g, r in {"all HiRID": sg["hirid_primary_check"], **sg["hirid_subgroups"]}.items():
        if "detectors" not in r:
            L.append(f"| {g} | {r['patients']} | {r['events_in_analysis']} | — | {r.get('note', '')} | | | | |")
            continue
        dd = r.get("ews_minus_news2_hourly_auroc")
        diff = f"{dd['mean']} {dd['ci95']}" if dd else ""
        for i, (det, x) in enumerate(r["detectors"].items()):
            d2 = x.get("d2", {})
            L.append(f"| {g if i == 0 else ''} | {r['patients'] if i == 0 else ''} | {r['events_in_analysis'] if i == 0 else ''} | "
                     f"{det} | {x.get('hourly_auroc', '')} | {d2.get('sensitivity', '')} | {d2.get('alerts_per_patient_day', '')} | "
                     f"{d2.get('ppv', '')} | {diff if i == 0 else ''} |")
    (resd / "subgroups_hirid.md").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    scr = os.environ.get("SCRATCH", ".")
    ap.add_argument("--work-dir", default=os.path.join(scr, "mon-work-hirid"))
    ap.add_argument("--mimic-work-dir", default=os.path.join(scr, "mon-work"))
    ap.add_argument("--out-dir", default=os.path.join(scr, "mon-work", "results", "figure_data_v1"))
    ap.add_argument("--config", default="config/mon/monitor.yaml")
    ap.add_argument("--run", default="mon_hirid_v1")
    ap.add_argument("--v1-run", default="mon_nonllm_v1")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--part", choices=("figures", "subgroups"), default="figures")
    ap.add_argument("--bootstrap-auc", type=int, default=200)
    ap.add_argument("--allow-unfrozen", action="store_true", help="synthetic tests only")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not a.allow_unfrozen:
        check_frozen()
    t0 = time.time()
    cfg = yaml.safe_load(open(a.config))
    W, pb = cfg["evaluation"]["event_window_h"], cfg["evaluation"]["primary_budget"]
    work, mw = Path(a.work_dir), Path(a.mimic_work_dir)
    resd = work / "results" / a.run
    resd.mkdir(parents=True, exist_ok=True)
    os.chmod(resd, 0o700)
    v1 = json.loads((mw / "results" / a.v1_run / "results.json").read_text())

    cohort = pd.read_parquet(work / "cache" / "cohort.parquet")
    for c, v in (("hospitalid", 0), ("weight_kg", np.nan)):
        if c not in cohort:
            cohort[c] = v
    hourly = pd.read_parquet(work / "cache" / "hourly.parquet")
    out = pd.read_parquet(work / "cache" / "outcomes.parquet")
    fill_missing(cohort, out)

    # ---- Table 1 (same fields as MIMIC/eICU; HiRID notes and circulatory failure added)
    if a.part == "figures":
        t1 = table1(cohort, out, "first_careunit", False)
        t1["notes"] = {"emergency_or_urgent_admission": "non-surgical APACHE group (surgical group = ELECTIVE proxy)",
                       "esrd": "not identifiable in HiRID (no diagnoses); 0 by construction",
                       "comfort_care_before_end": "no comfort-care field in HiRID; 0 by construction",
                       "icu_death_any_time": "ICU discharge status 'dead', placed at end of stay"}
        if "t_circ_new" in out:
            t1["circulatory_failure_on_at_hour_24"] = sup(out.circ_on24.sum()) if "circ_on24" in out else None
            t1["circulatory_failure_new_after_24h"] = sup(out.t_circ_new.notna().sum())
        (resd / "table1_hirid.json").write_text(json.dumps(t1, indent=1, default=str))
        (resd / "table1_hirid.md").write_text("# Table 1: HiRID 1.1.1 (aggregate; counts 1-10 as <11)\n\n```json\n"
                                             + json.dumps(t1, indent=1, default=str) + "\n```\n")
        log.info("table 1 written")

    # ---- frozen scores (identical to mon/hirid_validate.py)
    O, P, scores, meta = frozen_scores(mw, cfg, a.threads, hourly, cohort)
    cal = json.loads((mw / "results" / a.v1_run / "calibration_gbm_stable.json").read_text())
    sc = residuals.capped_lead_scores(O, P, cal, cfg, 6).sort_values(["stay_id", "T"]).reset_index(drop=True)
    sc["score"] = residuals.cusum(sc, v1["chosen_cusum_k"][RESID]["k"])
    scores[RESID] = sc[["stay_id", "T", "score"]]
    del O, P, sc
    comp = comparators.comparator_scores(hourly, cfg)
    for c in INTEGER:
        scores[c] = comp[["stay_id", "T", c]].rename(columns={c: "score"})
    D = {det: evaluate.at_risk(scores[det], out, cfg) for det in DETS}
    if a.part == "subgroups":
        subgroup_part(D, out, cohort, meta, cfg, a, resd, pb)
        log.info("subgroups written (%.0f s)", time.time() - t0)
        return
    roc, pr, auc = curves(D, W)
    budget, pps, check = [], {}, {"hourly_auroc": auc, "sensitivity_at_primary_budget": {}}
    for det in DETS:
        dj = D[det].assign(score=jitter(D[det].score, 9)) if det in INTEGER else D[det]
        for b in BUDGETS:
            thr = evaluate.threshold_for_budget(dj, "score", b, cfg)
            pp = evaluate.per_patient(dj, "score", thr, out, cfg)
            sm = evaluate.summarize(pp)
            budget.append({"detector": det, "budget": b, "threshold_set_on": "HiRID (rate-matched, label-free)",
                           **{k: sm[k] for k in ("alerts_per_patient_day", "sensitivity", "ppv")}})
            if b == pb:
                pps[det] = pp
                check["sensitivity_at_primary_budget"][det] = sm["sensitivity"]
        log.info("hirid %s done", det)
    rp = resd / "results.json"
    if rp.exists():
        prim = json.loads(rp.read_text())["analyses"]["primary"]["detectors"]
        check["reported_in_validation_run"] = {det: {"hourly_auroc": x["discrimination"].get("hourly_auroc_event_6h"),
                                                     "rate_matched_sensitivity": x["rate_matched"]["sensitivity"]}
                                               for det, x in prim.items()}
    write(Path(a.out_dir), "hirid", roc, pr, budget, lead_bins(pps, pb), calibration(D["supervised_ews"], meta, W), check)
    log.info("written (%.0f s)", time.time() - t0)


if __name__ == "__main__":
    main()
