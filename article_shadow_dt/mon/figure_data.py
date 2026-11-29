"""Aggregate curve data for manuscript figures (requested by the study team, 2026-11-13).

Already-reported analyses, re-expressed as curves; no new model and no new tuning.
- MIMIC-IV test: v1 residual scores from <work>/scores, comparators, and the frozen EWS (the
  saved model reproduces v1). Alert thresholds are chosen on tune and applied to test, with D2
  tie-breaking for integer scores (as in mon/rescore_ties.py).
- eICU-CRD 2.0: frozen MIMIC models (as in mon/eicu_validate.py); rate-matched thresholds.

Outputs (CSV, aggregate only) in <out-dir>/<dataset>/:
- roc.csv: TPR on a fixed FPR grid (step 0.005), hourly decision times, event within 6 h.
- pr.csv: interpolated precision on a fixed recall grid (step 0.01).
- budget_curve.csv: sensitivity, alerts per patient-day and PPV at budgets 0.1–3 per patient-day.
- lead_time.csv: lead time of the first true alert (6-h window; 24-h look-back) at the primary
  budget, as 1-h / 2-h bin counts per detector (bins under 11 patients suppressed).
- calibration.csv: EWS isotonic-mapped risk vs observed 6-h event rate in 20 quantile bins.
- per_hospital_auroc.csv (eICU): hourly AUROC of EWS and NEWS2 per hospital with >= 20 events,
  without hospital identifiers, sorted by EWS AUROC.
- check.json: point estimates that must match the reported results (reproduction check).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve

from mon import comparators, evaluate, residuals
from mon.eicu_sensitivity import check_frozen, frozen_scores
from mon.eicu_validate import jitter
from mon.origins import build_origin_table
from mon.rescore_ties import tie_break

log = logging.getLogger("mon.figure_data")
RESID = "resid_gbm_stable_l6"
INTEGER = ("news2", "mews", "thresholds", "trends")
DETS = ("supervised_ews", "news2", "mews", "thresholds", "trends", RESID)
BUDGETS = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
MIN_CELL = 11


def labels(d, W):
    return (d.composite_t.notna() & (d.composite_t - d["T"] <= W)).to_numpy()


def curves(D: dict, W: float) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    fgrid, rgrid = np.round(np.arange(0, 1.0001, 0.005), 3), np.round(np.arange(0, 1.0001, 0.01), 2)
    roc, pr, auc = [], [], {}
    for det, d in D.items():
        y, s = labels(d, W), d.score.fillna(d.score.min()).to_numpy()
        fpr, tpr, _ = roc_curve(y, s)
        roc.append(pd.DataFrame({"detector": det, "fpr": fgrid, "tpr": np.round(np.interp(fgrid, fpr, tpr), 4)}))
        p, r, _ = precision_recall_curve(y, s)
        # interpolated precision: best precision at recall >= r
        order = np.argsort(r)
        r_s, p_s = r[order], np.maximum.accumulate(p[order][::-1])[::-1]
        pi = [p_s[r_s >= g].max() if (r_s >= g).any() else np.nan for g in rgrid]
        pr.append(pd.DataFrame({"detector": det, "recall": rgrid, "precision": np.round(pi, 4),
                                "prevalence": round(float(y.mean()), 5)}))
        auc[det] = round(float(roc_auc_score(y, s)), 4)
    return pd.concat(roc), pd.concat(pr), auc


def lead_bins(pps: dict, pb: float) -> pd.DataFrame:
    rows = []
    for det, pp in pps.items():
        ev = pp[pp.event]
        for col, edges in (("lead_window", np.arange(0, 7, 1)), ("lead_24", np.arange(0, 26, 2))):
            v = ev[col].dropna()
            cnt, _ = np.histogram(v, bins=edges)
            for lo, hi, c in zip(edges[:-1], edges[1:], cnt):
                rows.append({"detector": det, "budget": pb, "measure": col, "bin_lo_h": lo, "bin_hi_h": hi,
                             "patients": int(c) if c >= MIN_CELL else None, "suppressed": bool(c < MIN_CELL),
                             "events_total": int(len(ev))})
    return pd.DataFrame(rows)


def calibration(d: pd.DataFrame, meta: dict, W: float) -> pd.DataFrame:
    y = labels(d, W).astype(int)
    p = np.clip(np.interp(d.score, meta["isotonic_x"], meta["isotonic_y"]), 0, 1)
    q = pd.qcut(pd.Series(p).rank(method="first"), 20, labels=False)
    g = pd.DataFrame({"bin": q, "p": p, "y": y}).groupby("bin")
    c = g.agg(rows=("y", "size"), events=("y", "sum"), mean_predicted=("p", "mean"), observed=("y", "mean")).reset_index()
    n, k = c.rows, c.observed
    z = 1.96
    centre = (k + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(k * (1 - k) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    c["observed_lo"], c["observed_hi"] = (centre - half).round(5), (centre + half).round(5)
    c["mean_predicted"], c["observed"] = c.mean_predicted.round(5), c.observed.round(5)
    c.loc[c.events < MIN_CELL, ["events", "observed", "observed_lo", "observed_hi"]] = np.nan
    return c


def write(outd: Path, name: str, roc, pr, budget, lead, cal, check, extra=None):
    d = outd / name
    d.mkdir(parents=True, exist_ok=True)
    os.chmod(d, 0o700)
    roc.to_csv(d / "roc.csv", index=False)
    pr.to_csv(d / "pr.csv", index=False)
    pd.DataFrame(budget).to_csv(d / "budget_curve.csv", index=False)
    lead.to_csv(d / "lead_time.csv", index=False)
    cal.to_csv(d / "calibration.csv", index=False)
    if extra is not None:
        extra.to_csv(d / "per_hospital_auroc.csv", index=False)
    (d / "check.json").write_text(json.dumps(check, indent=1))


def mimic(mw: Path, cfg: dict, a) -> None:
    W, pb = cfg["evaluation"]["event_window_h"], cfg["evaluation"]["primary_budget"]
    import xgboost as xgb
    cohort = pd.read_parquet(mw / "cache" / "cohort.parquet")
    hourly = pd.read_parquet(mw / "cache" / "hourly.parquet")
    out = pd.read_parquet(mw / "cache" / "outcomes.parquet")
    split = out.set_index("stay_id").split
    scores = {s: {RESID: pd.read_parquet(mw / "scores" / f"{RESID}_{s}.parquet", columns=["stay_id", "T", "score"])}
              for s in ("tune", "test")}
    comp = comparators.comparator_scores(hourly, cfg)
    comp["split"] = comp.stay_id.map(split)
    O = build_origin_table(hourly, cohort, cfg)
    O["split"] = O.stay_id.map(split)
    meta = json.loads((mw / "models" / "supervised_ews_meta.json").read_text())
    m = xgb.XGBClassifier()
    m.load_model(str(mw / "models" / "supervised_ews.json"))
    for s in ("tune", "test"):
        for c in INTEGER:
            scores[s][c] = comp[comp.split == s][["stay_id", "T", c]].rename(columns={c: "score"})
        S = O[O.split == s]
        scores[s]["supervised_ews"] = pd.DataFrame({"stay_id": S.stay_id.to_numpy(), "T": S.t.to_numpy(),
                                                    "score": m.predict_proba(S.reindex(columns=meta["features"]).to_numpy(np.float32))[:, 1]})
    del O, comp
    Dt = {det: evaluate.at_risk(scores["tune"][det], out, cfg) for det in DETS}
    De = {det: evaluate.at_risk(scores["test"][det], out, cfg) for det in DETS}
    roc, pr, auc = curves(De, W)
    budget, pps, check = [], {}, {"hourly_auroc_test": auc, "sensitivity_at_primary_budget": {}}
    for det in DETS:
        jt, je, _, _ = tie_break(Dt[det].score, De[det].score, 1000)
        dt, de = Dt[det].assign(score=jt), De[det].assign(score=je)
        for b in BUDGETS:
            thr = evaluate.threshold_for_budget(dt, "score", b, cfg)
            pp = evaluate.per_patient(de, "score", thr, out, cfg)
            sm = evaluate.summarize(pp)
            budget.append({"detector": det, "budget": b, "threshold_set_on": "tune",
                           **{k: sm[k] for k in ("alerts_per_patient_day", "sensitivity", "ppv")}})
            if b == pb:
                pps[det] = pp
                check["sensitivity_at_primary_budget"][det] = sm["sensitivity"]
        log.info("mimic %s done", det)
    write(Path(a.out_dir), "mimic_test", roc, pr, budget, lead_bins(pps, pb), calibration(De["supervised_ews"], meta, W), check)


def eicu(ew: Path, mw: Path, cfg: dict, a) -> None:
    W, pb = cfg["evaluation"]["event_window_h"], cfg["evaluation"]["primary_budget"]
    v1 = json.loads((mw / "results" / a.v1_run / "results.json").read_text())
    cohort = pd.read_parquet(ew / "cache" / "cohort.parquet")
    if "hospitalid" not in cohort:
        cohort["hospitalid"] = 0
    hourly = pd.read_parquet(ew / "cache" / "hourly.parquet")
    out = pd.read_parquet(ew / "cache" / "outcomes.parquet")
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
    roc, pr, auc = curves(D, W)
    budget, pps, check = [], {}, {"hourly_auroc": auc, "sensitivity_at_primary_budget": {}}
    for det in DETS:
        dj = D[det].assign(score=jitter(D[det].score, 9)) if det in INTEGER else D[det]
        for b in BUDGETS:
            thr = evaluate.threshold_for_budget(dj, "score", b, cfg)
            pp = evaluate.per_patient(dj, "score", thr, out, cfg)
            sm = evaluate.summarize(pp)
            budget.append({"detector": det, "budget": b, "threshold_set_on": "eICU (rate-matched, label-free)",
                           **{k: sm[k] for k in ("alerts_per_patient_day", "sensitivity", "ppv")}})
            if b == pb:
                pps[det] = pp
                check["sensitivity_at_primary_budget"][det] = sm["sensitivity"]
        log.info("eicu %s done", det)
    hosp = cohort.set_index("stay_id").hospitalid
    per = {}
    for det in ("supervised_ews", "news2"):
        d = D[det].assign(h=D[det].stay_id.map(hosp).to_numpy(), y=labels(D[det], W))
        for hid, g in d.groupby("h"):
            ev = g[g.composite_t.notna()].stay_id.nunique()
            if ev >= a.min_hospital_events and 0 < g.y.sum() < len(g):
                per.setdefault(hid, {"stays": int(g.stay_id.nunique()), "events": int(ev)})[f"{det}_hourly_auroc"] = \
                    round(float(roc_auc_score(g.y, g.score.fillna(g.score.min()))), 4)
    rows = [r for r in per.values() if "supervised_ews_hourly_auroc" in r and "news2_hourly_auroc" in r]
    ph = pd.DataFrame(rows).sort_values("supervised_ews_hourly_auroc").reset_index(drop=True)
    check["per_hospital"] = {"hospitals": len(ph), "share_ews_above_news2":
                             round(float((ph.supervised_ews_hourly_auroc > ph.news2_hourly_auroc).mean()), 3) if len(ph) else None}
    write(Path(a.out_dir), "eicu", roc, pr, budget, lead_bins(pps, pb), calibration(D["supervised_ews"], meta, W), check, ph)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mimic-work-dir", default=os.path.join(os.environ.get("SCRATCH", "."), "mon-work"))
    ap.add_argument("--eicu-work-dir", default=os.path.join(os.environ.get("SCRATCH", "."), "mon-work-eicu"))
    ap.add_argument("--out-dir", default=os.path.join(os.environ.get("SCRATCH", "."), "mon-work", "results", "figure_data_v1"))
    ap.add_argument("--config", default="config/mon/monitor.yaml")
    ap.add_argument("--v1-run", default="mon_nonllm_v1")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--min-hospital-events", type=int, default=20)
    ap.add_argument("--allow-unfrozen", action="store_true", help="synthetic tests only")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not a.allow_unfrozen:
        check_frozen()
    t0 = time.time()
    cfg = yaml.safe_load(open(a.config))
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    os.chmod(a.out_dir, 0o700)
    mimic(Path(a.mimic_work_dir), cfg, a)
    eicu(Path(a.eicu_work_dir), Path(a.mimic_work_dir), cfg, a)
    log.info("written to %s (%.0f s)", a.out_dir, time.time() - t0)


if __name__ == "__main__":
    main()
