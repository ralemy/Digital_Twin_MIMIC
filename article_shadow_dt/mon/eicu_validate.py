"""Phase 4: external validation on eICU-CRD 2.0 of the frozen MIMIC detectors (plan v3, part 2).

Nothing is refitted. From the MIMIC work directory it loads:
- the supervised EWS and its isotonic calibration (mon/rescore_ties.py);
- the gbm_stable forecaster, its conformal calibration and the tune-chosen CUSUM k for the
  best residual monitor (resid_gbm_stable_l6, mon_nonllm_v1);
- the MIMIC tune thresholds for every budget (v1 for continuous scores, D2 for integer scores).
NEWS2, MEWS and the rule detectors are computed from the eICU hourly table.

Two threshold policies are reported:
- **frozen**: MIMIC tune thresholds applied unchanged (transportability, including alert burden);
- **rate-matched (primary for comparisons)**: each detector's threshold set on eICU so it fires
  at the budget's alert rate. This uses alert counts only, never outcomes, so it is not tuning on
  the outcome. Integer scores get the same seeded tie-breaking as D2.
Also: hourly and patient AUROC/AUPRC, paired patient bootstraps against NEWS2, EWS calibration
(calibration-in-the-large, slope, Brier), and per-hospital AUROC spread.

The run refuses to start unless HEAD carries the tag mon-freeze-ext-v1 and mon/ and config/
are clean (override only for synthetic tests with --allow-unfrozen).
Output (aggregate only): <eicu work>/results/<run>/results.{json,md}.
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from mon import comparators, evaluate, residuals
from mon.forecasters import GBM
from mon.incremental_ews import boot_diff
from mon.origins import build_origin_table

log = logging.getLogger("mon.eicu_validate")
FREEZE_TAG = "mon-freeze-ext-v1"
RESID = "resid_gbm_stable_l6"
INTEGER = ("news2", "mews", "thresholds", "trends")


def check_frozen():
    tags = subprocess.run(["git", "tag", "--points-at", "HEAD"], capture_output=True, text=True).stdout.split()
    dirty = subprocess.run(["git", "status", "--porcelain", "mon", "config"], capture_output=True, text=True).stdout
    if FREEZE_TAG not in tags or dirty.strip():
        raise SystemExit(f"refusing to score eICU: HEAD must carry {FREEZE_TAG} with mon/ and config/ clean")


def jitter(s: pd.Series, seed: int) -> pd.Series:
    return s + np.random.default_rng(seed).uniform(0, 0.5, len(s))        # integer scores: gap 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=os.path.join(os.environ.get("SCRATCH", "."), "mon-work-eicu"))
    ap.add_argument("--mimic-work-dir", default=os.path.join(os.environ.get("SCRATCH", "."), "mon-work"))
    ap.add_argument("--config", default="config/mon/monitor.yaml")
    ap.add_argument("--run", default="mon_eicu_v1")
    ap.add_argument("--v1-run", default="mon_nonllm_v1")
    ap.add_argument("--d2-run", default="mon_v1_tiebreak")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--bootstrap-auc", type=int, default=200)
    ap.add_argument("--min-hospital-events", type=int, default=20)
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
    if "hospitalid" not in cohort:
        cohort["hospitalid"] = 0                     # synthetic tests
    hourly = pd.read_parquet(work / "cache" / "hourly.parquet")
    out = pd.read_parquet(work / "cache" / "outcomes.parquet")
    O = build_origin_table(hourly, cohort, cfg)
    log.info("origin table: %d rows", len(O))

    import xgboost as xgb
    meta = json.loads((mw / "models" / "supervised_ews_meta.json").read_text())
    m = xgb.XGBClassifier()
    m.load_model(str(mw / "models" / "supervised_ews.json"))
    missing_feats = [f for f in meta["features"] if f not in O]
    X = O.reindex(columns=meta["features"]).to_numpy(np.float32)
    scores = {"supervised_ews": pd.DataFrame({"stay_id": O.stay_id.to_numpy(), "T": O.t.to_numpy(),
                                              "score": m.predict_proba(X)[:, 1]})}
    del X
    f = GBM(threads=a.threads).load(mw / "models" / "gbm_stable_forecaster", cfg)
    P = f.predict(O.reindex(columns=list(dict.fromkeys(list(O.columns) + f.features))), cfg)
    cal = json.loads((mw / "results" / a.v1_run / "calibration_gbm_stable.json").read_text())
    sc = residuals.capped_lead_scores(O, P, cal, cfg, 6).sort_values(["stay_id", "T"]).reset_index(drop=True)
    k = v1["chosen_cusum_k"][RESID]["k"]
    sc["score"] = residuals.cusum(sc, k)
    scores[RESID] = sc[["stay_id", "T", "score"]]
    del P, sc
    comp = comparators.comparator_scores(hourly, cfg)
    for c in INTEGER:
        scores[c] = comp[["stay_id", "T", c]].rename(columns={c: "score"})
    del O

    budgets = cfg["evaluation"]["budgets_per_patient_day"]
    pb = cfg["evaluation"]["primary_budget"]
    hosp = cohort.set_index("stay_id").hospitalid
    res = {"run": a.run, "generated": time.strftime("%Y-%m-%d %H:%M"), "freeze_tag": FREEZE_TAG,
           "missing_ews_features": missing_feats, "detectors": {}, "vs_news2": {}}
    D, pp_rate = {}, {}
    for det, s in scores.items():
        d = evaluate.at_risk(s, out, cfg)
        D[det] = d
        r = {"discrimination": evaluate.discrimination(d, "score", cfg), "frozen": {}, "rate_matched": {}}
        dj = d.assign(score=jitter(d.score, 9)) if det in INTEGER else d
        for b in budgets:
            # frozen MIMIC tune thresholds: D2 (tie-broken) for integer scores, stored at the primary budget only
            if det in INTEGER:
                thr = d2["detectors"][det]["d2"]["threshold"] if b == pb else None
            else:
                thr = v1["detectors"][det]["budgets"][str(b)]["threshold"]
            if thr is not None:
                r["frozen"][str(b)] = evaluate.summarize(evaluate.per_patient(dj, "score", thr, out, cfg))
            t2 = evaluate.threshold_for_budget(dj, "score", b, cfg)
            pp = evaluate.per_patient(dj, "score", t2, out, cfg)
            r["rate_matched"][str(b)] = evaluate.summarize(pp)
            if b == pb:
                pp_rate[det] = pp
        res["detectors"][det] = r
        log.info("%s: %s; rate-matched sens %s", det, r["discrimination"], r["rate_matched"][str(pb)]["sensitivity"])
    common = sorted(set.intersection(*[set(p.index) for p in pp_rate.values()]))
    boot = evaluate.bootstrap({k: p.loc[common] for k, p in pp_rate.items()}, cfg, ref="news2")
    for det, b in boot.items():
        res["detectors"][det]["bootstrap_rate_matched"] = b

    # Paired AUROC/AUPRC differences against NEWS2, on the same at-risk rows
    base = D["news2"][["stay_id", "T", "composite_t", "censor_h", "first_hour_event", "score"]].rename(columns={"score": "news2"})
    for det in ("supervised_ews", RESID, "mews"):
        j = base.merge(D[det][["stay_id", "T", "score"]].rename(columns={"score": det}), on=["stay_id", "T"], how="inner")
        j[det] = j[det].fillna(j[det].min())
        res["vs_news2"][det] = {"rows": int(len(j)), **boot_diff(j, "news2", det, cfg, a.bootstrap_auc)}

    # EWS calibration (isotonic-mapped probability vs observed event within 6 h)
    W = cfg["evaluation"]["event_window_h"]
    e = D["supervised_ews"]
    y = (e.composite_t.notna() & (e.composite_t - e["T"] <= W)).to_numpy().astype(int)
    pcal = np.clip(np.interp(e.score, meta["isotonic_x"], meta["isotonic_y"]), 1e-5, 1 - 1e-5)
    lg = np.log(pcal / (1 - pcal)).reshape(-1, 1)
    slope = LogisticRegression(C=1e6, max_iter=1000).fit(lg, y)
    res["ews_calibration"] = {"observed_rate": round(float(y.mean()), 5), "mean_predicted": round(float(pcal.mean()), 5),
                              "calibration_slope": round(float(slope.coef_[0][0]), 3),
                              "brier": round(float(np.mean((pcal - y) ** 2)), 5),
                              "mimic_calib_prevalence": meta.get("calib_prevalence")}

    # Per-hospital spread of hourly AUROC (hospitals with enough events)
    ph = {}
    for det in ("supervised_ews", "news2", RESID):
        d = D[det].assign(h=lambda x: x.stay_id.map(hosp))
        lab = d.composite_t.notna() & (d.composite_t - d["T"] <= W)
        vals = {}
        for hid, g in d.groupby("h"):
            ev = g[g.composite_t.notna()].stay_id.nunique()
            yl = lab.loc[g.index]
            if ev >= a.min_hospital_events and 0 < yl.sum() < len(yl):
                vals[hid] = roc_auc_score(yl, g.score.fillna(g.score.min()))
        ph[det] = vals
    hs = sorted(set.intersection(*[set(v) for v in ph.values()])) if ph else []
    res["per_hospital"] = {"hospitals": len(hs), "min_events": a.min_hospital_events}
    for det, v in ph.items():
        x = np.array([v[h] for h in hs])
        if len(x):
            res["per_hospital"][det] = [round(float(q), 3) for q in np.quantile(x, [0.25, 0.5, 0.75])]
    if hs:
        res["per_hospital"]["share_ews_above_news2"] = round(float(np.mean([ph["supervised_ews"][h] > ph["news2"][h] for h in hs])), 3)

    ev = out[out.composite_t.notna() & ~out.first_hour_event]
    res["cohort"] = {"stays": int(len(out)), "hospitals": int(cohort.hospitalid.nunique()),
                     "events_in_analysis": int(len(ev)),
                     "first_component": {k2: int(v) for k2, v in ev.composite_first.value_counts().items() if v >= 11}}
    (resd / "results.json").write_text(json.dumps(res, indent=1, default=str))
    L = [f"# External validation on eICU-CRD 2.0: {a.run}", "",
         f"Generated {res['generated']} at tag {FREEZE_TAG}. Frozen MIMIC models, no refitting. Aggregate metrics only.",
         f"{res['cohort']['stays']} stays, {res['cohort']['hospitals']} hospitals, "
         f"{res['cohort']['events_in_analysis']} events in the analysis.", "",
         f"| detector | rate-matched sensitivity at {pb}/pt-day (95% CI) | PPV | frozen-threshold alerts/pt-day | "
         "frozen sensitivity | patient AUROC | hourly AUROC | hourly AUPRC |", "|---|---|---|---|---|---|---|---|"]
    for det, r in res["detectors"].items():
        rm, fz, dsc = r["rate_matched"][str(pb)], r["frozen"].get(str(pb), {}), r["discrimination"]
        L.append(f"| {det} | {rm['sensitivity']} {r['bootstrap_rate_matched']['sensitivity']} | {rm['ppv']} | "
                 f"{fz.get('alerts_per_patient_day')} | {fz.get('sensitivity')} | {dsc.get('patient_auroc_max_score')} | "
                 f"{dsc.get('hourly_auroc_event_6h')} | {dsc.get('hourly_auprc_event_6h')} |")
    L += ["", "## Paired differences against NEWS2", "", "```json", json.dumps(res["vs_news2"], indent=1), "```",
          "", "## Sensitivity at matched alert rate vs NEWS2 (bootstrap)", "", "```json",
          json.dumps({d: r["bootstrap_rate_matched"].get("sensitivity_minus_news2") for d, r in res["detectors"].items()}, indent=1),
          "```", "", "## EWS calibration", "", "```json", json.dumps(res["ews_calibration"], indent=1), "```",
          "", "## Per-hospital hourly AUROC (IQR)", "", "```json", json.dumps(res["per_hospital"], indent=1), "```",
          "", f"Missing EWS features in eICU: {missing_feats or 'none'}", ""]
    (resd / "results.md").write_text("\n".join(L))
    log.info("written to %s (%.0f s)", resd, time.time() - t0)


if __name__ == "__main__":
    main()
