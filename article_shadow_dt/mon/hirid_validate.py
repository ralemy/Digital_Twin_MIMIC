"""Phase 4b: external validation on HiRID 1.1.1 of the frozen MIMIC detectors (plan decision log, 2026-11-29).

Same detectors, models and threshold policies as mon/eicu_validate.py (nothing refitted; scores from
mon.eicu_sensitivity.frozen_scores, metrics from mon.eicu_sensitivity.analyse):
- primary: the composite outcome; rate-matched thresholds (alert counts only) and frozen MIMIC tune
  thresholds (v1 for continuous scores, D2 for integer scores);
- H1: the composite without RRT (ESRD cannot be identified in HiRID);
- H2: circulatory failure (Hyland et al. 2020; t_circ_new from mon/hirid_circ.py), secondary.

Refuses to run unless the tag mon-freeze-ext-v2 exists, is an ancestor of HEAD, and mon/ and config/
match the tag with a clean working tree (override only for synthetic tests with --allow-unfrozen).
Output (aggregate only): <hirid work>/results/<run>/results.{json,md}.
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
from mon.eicu_sensitivity import INTEGER, RESID, analyse, frozen_scores, jitter
from mon.outcomes import AT_RISK_START_H

log = logging.getLogger("mon.hirid_validate")
FREEZE_TAG = "mon-freeze-ext-v2"
POST_FREEZE_OK = ()          # analysis scripts allowed to change after the tag (none yet)


def check_frozen():
    run = lambda *c: subprocess.run(list(c), capture_output=True, text=True)
    if FREEZE_TAG not in run("git", "tag", "-l", FREEZE_TAG).stdout.split():
        raise SystemExit(f"refusing to score HiRID: tag {FREEZE_TAG} does not exist")
    if run("git", "merge-base", "--is-ancestor", FREEZE_TAG, "HEAD").returncode != 0:
        raise SystemExit(f"refusing to score HiRID: {FREEZE_TAG} is not an ancestor of HEAD")
    diff = [f for f in run("git", "diff", "--name-only", FREEZE_TAG, "--", "mon", "config").stdout.split()
            if f not in POST_FREEZE_OK]
    dirty = run("git", "status", "--porcelain", "mon", "config").stdout.strip()
    if diff or dirty:
        raise SystemExit(f"refusing to score HiRID: mon/ and config/ must match {FREEZE_TAG} and be clean "
                         f"(changed: {diff}; uncommitted: {bool(dirty)})")


def recompose(out: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    o = out.copy()
    t = o[cols].astype(float)
    o["composite_t"] = t.min(axis=1)
    first = np.array(cols)[np.argmin(t.fillna(np.inf).to_numpy(), axis=1)]
    o["composite_first"] = pd.Series(first, index=o.index).where(o.composite_t.notna())
    o["censor_h"] = np.minimum(o.end_h, o.composite_t.fillna(np.inf))
    o["first_hour_event"] = o.composite_t.le(AT_RISK_START_H)
    return o


def main():
    ap = argparse.ArgumentParser()
    scr = os.environ.get("SCRATCH", ".")
    ap.add_argument("--work-dir", default=os.path.join(scr, "mon-work-hirid"))
    ap.add_argument("--mimic-work-dir", default=os.path.join(scr, "mon-work"))
    ap.add_argument("--config", default="config/mon/monitor.yaml")
    ap.add_argument("--run", default="mon_hirid_v1")
    ap.add_argument("--v1-run", default="mon_nonllm_v1")
    ap.add_argument("--d2-run", default="mon_v1_tiebreak")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--bootstrap-auc", type=int, default=200)
    ap.add_argument("--allow-unfrozen", action="store_true", help="synthetic tests only")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not a.allow_unfrozen:
        check_frozen()
    t0 = time.time()
    cfg = yaml.safe_load(open(a.config))
    cfg["evaluation"]["bootstrap"]["resamples"] = a.bootstrap
    work, mw = Path(a.work_dir), Path(a.mimic_work_dir)
    resd = work / "results" / a.run
    resd.mkdir(parents=True, exist_ok=True)
    os.chmod(resd, 0o700)
    v1 = json.loads((mw / "results" / a.v1_run / "results.json").read_text())
    d2 = json.loads((mw / "results" / a.d2_run / "results.json").read_text())

    cohort = pd.read_parquet(work / "cache" / "cohort.parquet")
    for c, v in (("hospitalid", 0), ("weight_kg", np.nan)):
        if c not in cohort:
            cohort[c] = v
    hourly = pd.read_parquet(work / "cache" / "hourly.parquet")
    out = pd.read_parquet(work / "cache" / "outcomes.parquet")
    comp = ["t_vaso_new", "t_vaso_esc_0.1", "t_vent_new", "t_rrt_new", "t_death"]
    if a.allow_unfrozen and "t_vaso_new" not in out:            # synthetic outcomes carry only composite_t
        rng = np.random.default_rng(1)
        pick = rng.choice(comp, len(out))
        for c in comp:
            out[c] = out.composite_t.where(pick == c)
        out["t_circ_new"] = (out.composite_t + 1.0).where(rng.random(len(out)) < 0.7)
    missing = [c for c in comp + ["t_circ_new"] if c not in out]
    if missing:
        raise SystemExit(f"outcomes lack {missing}: run mon/hirid_extract.py then mon/hirid_circ.py")

    O, P, scores, meta = frozen_scores(mw, cfg, a.threads, hourly, cohort)
    missing_feats = [f for f in meta["features"] if f not in O]
    cal = json.loads((mw / "results" / a.v1_run / "calibration_gbm_stable.json").read_text())
    sc = residuals.capped_lead_scores(O, P, cal, cfg, 6).sort_values(["stay_id", "T"]).reset_index(drop=True)
    sc["score"] = residuals.cusum(sc, v1["chosen_cusum_k"][RESID]["k"])
    scores[RESID] = sc[["stay_id", "T", "score"]]
    del O, P, sc
    cs = comparators.comparator_scores(hourly, cfg)
    for c in INTEGER:
        scores[c] = cs[["stay_id", "T", c]].rename(columns={c: "score"})
    log.info("scores ready (%.0f s)", time.time() - t0)

    pb = cfg["evaluation"]["primary_budget"]
    res = {"run": a.run, "generated": time.strftime("%Y-%m-%d %H:%M"), "freeze_tag": FREEZE_TAG,
           "missing_ews_features": missing_feats, "analyses": {}, "frozen_thresholds": {}}
    res["analyses"]["primary"] = analyse("primary", scores, out, meta, cfg, a.bootstrap, a.bootstrap_auc)
    # Transport of the frozen MIMIC tune thresholds (alert burden and sensitivity), primary outcome
    for det, s in scores.items():
        d = evaluate.at_risk(s, out, cfg)
        dj = d.assign(score=jitter(d.score, 9)) if det in INTEGER else d
        r = {}
        for b in cfg["evaluation"]["budgets_per_patient_day"]:
            if det in INTEGER:
                thr = d2["detectors"][det]["d2"]["threshold"] if b == pb else None
            else:
                thr = v1["detectors"][det]["budgets"][str(b)]["threshold"]
            if thr is not None:
                r[str(b)] = evaluate.summarize(evaluate.per_patient(dj, "score", thr, out, cfg))
        res["frozen_thresholds"][det] = r
    res["analyses"]["H1_no_rrt"] = analyse("H1", scores, recompose(out, [c for c in comp if c != "t_rrt_new"]),
                                           meta, cfg, a.bootstrap, a.bootstrap_auc)
    res["analyses"]["H2_circulatory_failure"] = analyse("H2", scores, recompose(out, ["t_circ_new"]),
                                                        meta, cfg, a.bootstrap, a.bootstrap_auc)
    (resd / "results.json").write_text(json.dumps(res, indent=1, default=str))

    L = [f"# External validation on HiRID 1.1.1: {a.run}", "",
         f"Generated {res['generated']}; models frozen at {FREEZE_TAG}, no refitting. Rate-matched thresholds "
         f"re-set within each analysis at {pb}/pt-day. Aggregate metrics only.", ""]
    for an, r in res["analyses"].items():
        L += [f"## {an}: {r['stays']} stays, {r['events_in_analysis']} events", "",
              "| detector | rate-matched sensitivity (95% CI) | minus NEWS2 (95% CI) | PPV | patient AUROC | hourly AUROC | hourly AUPRC |",
              "|---|---|---|---|---|---|---|"]
        for det, x in r["detectors"].items():
            b, dsc = x["bootstrap_rate_matched"], x["discrimination"]
            L.append(f"| {det} | {x['rate_matched']['sensitivity']} {b.get('sensitivity')} | {b.get('sensitivity_minus_news2')} | "
                     f"{x['rate_matched']['ppv']} | {dsc.get('patient_auroc_max_score')} | {dsc.get('hourly_auroc_event_6h')} | "
                     f"{dsc.get('hourly_auprc_event_6h')} |")
        L += ["", "Paired differences against NEWS2:", "", "```json", json.dumps(r["vs_news2"], indent=1), "```", "",
              f"EWS calibration: `{json.dumps(r['ews_calibration'])}`", ""]
    L += [f"## Frozen MIMIC thresholds, primary outcome (at {pb}/pt-day)", "",
          "| detector | alerts/pt-day | sensitivity | PPV |", "|---|---|---|---|"]
    for det, r in res["frozen_thresholds"].items():
        x = r.get(str(pb), {})
        L.append(f"| {det} | {x.get('alerts_per_patient_day')} | {x.get('sensitivity')} | {x.get('ppv')} |")
    L += ["", f"Missing EWS features in HiRID: {missing_feats or 'none'}", ""]
    (resd / "results.md").write_text("\n".join(L))
    log.info("written to %s (%.0f s)", resd, time.time() - t0)


if __name__ == "__main__":
    main()
