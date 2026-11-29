"""Analyses still needed for the manuscript (approved by the study team, 2026-11-13).

Pre-specified in docs/summary.md but not yet reported (MIMIC-IV test split):
- temporal check: results by anchor_year_group (section 4.3);
- escalation threshold variants 0.05 and 0.2, and the comfort-care exclusion (phase 0 gate);
- secondary outcomes (section 5.2): vasopressor start only; hourly SOFA rise >= 2 within 24 h
  (SOFA approximated from the hourly table, see sofa_hourly); "improving" is descriptive only.
Descriptive and model-level:
- Table 1 for the MIMIC splits and eICU;
- EWS feature importance (gain, and mean |SHAP| on a train sample).
New, approved explicitly:
- subgroups (sex, age band, unit type, admission type) on the MIMIC test split and on eICU.

Nothing is refitted or re-tuned. MIMIC thresholds are the v1 tune thresholds (raw scores) and
the D2 thresholds (tie-broken integer scores, U(0, 0.5) noise with seed 8 as in
mon/rescore_ties.py) at the primary budget. For outcome variants the at-risk rows change, so D2
noise is drawn over all test score rows (seed 8) instead. eICU uses the rate-matched thresholds at
the primary budget, set on all eICU stays (alert counts only), as in mon/eicu_validate.py, and
applies them within each subgroup. Aggregate output only; counts below 11 are suppressed.
Output: <mimic work>/results/<run>/results.{json,md}.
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
from sklearn.metrics import roc_auc_score

from mon import comparators, evaluate, residuals
from mon.comparators import _band, _locf
from mon.eicu_sensitivity import check_frozen, frozen_scores
from mon.eicu_validate import jitter
from mon.incremental_ews import boot_diff
from mon.origins import _group_start, build_origin_table

log = logging.getLogger("mon.manuscript_extras")
RESID = "resid_gbm_stable_l6"
INTEGER = ("news2", "mews", "thresholds", "trends")
DETS = ("supervised_ews", "news2", "mews", "thresholds", "trends", RESID)
AT_RISK_START_H = 25
MIN_CELL = 11
AGE_BANDS = [(18, 44), (45, 64), (65, 79), (80, 200)]


def sup(n):
    n = int(n)
    return n if n >= MIN_CELL else "<11"


def q3(s):
    s = pd.Series(s).dropna()
    return [round(float(s.quantile(x)), 1) for x in (0.25, 0.5, 0.75)] if len(s) else None


def fill_missing(cohort: pd.DataFrame, out: pd.DataFrame) -> None:
    """Synthetic cohorts carry only a few outcome fields; real caches have all of these."""
    for c in ("composite_t_esc005", "composite_t_esc02", "vaso_only_t"):
        if c not in out:
            out[c] = out.composite_t
    for c, v in (("t_death", np.nan), ("esrd", False), ("vaso_on24", False), ("vent_on24", False),
                 ("rrt_on24", False), ("comfort_before_end", False)):
        if c not in out:
            out[c] = v
    if "anchor_year_group" not in out:
        out["anchor_year_group"] = out.stay_id.map(cohort.set_index("stay_id").get("anchor_year_group", pd.Series(dtype=object))).fillna("all")
    if "first_careunit" not in cohort:
        cohort["first_careunit"] = np.where(cohort.stay_id % 2 == 0, "MICU", "SICU")


# ---------------------------------------------------------------- outcomes
def with_outcome(out: pd.DataFrame, t: pd.Series) -> pd.DataFrame:
    o = out.copy()
    o["composite_t"] = t.to_numpy()
    o["censor_h"] = np.minimum(o.end_h, o.composite_t.fillna(np.inf))
    o["first_hour_event"] = o.composite_t.le(AT_RISK_START_H)
    return o


def sofa_hourly(hourly: pd.DataFrame) -> pd.DataFrame:
    """Approximate hourly SOFA (0-24) from the hourly table, LOCF 24 h for labs/blood gas, 12 h for GCS.
    Respiratory: PaO2/FiO2 (FiO2 21% when no oxygen support is charted); 3-4 points only on invasive
    ventilation. Cardiovascular: MAP < 70 = 1; any NE-equivalent dose = 3 (<= 0.1) or 4 (> 0.1).
    Renal: creatinine only (no urine criterion). Missing components score 0. Score at T = h + 1."""
    h = hourly.sort_values(["stay_id", "h"]).reset_index(drop=True)
    st = _group_start(h.stay_id.to_numpy())
    po2, fio2 = _locf(h, "po2", st, 24), _locf(h, "fio2", st, 24)
    o2 = np.nan_to_num(_locf(h, "o2_support", st, 12)) >= 1
    vent = h.proc_invasive_vent.fillna(0).to_numpy() > 0
    fio2 = np.where(np.isnan(fio2) & ~o2 & ~vent, 21.0, fio2)
    pf = po2 / (fio2 / 100.0)
    resp = _band(pf, [99.99, 199.99, 299.99, 399.99], [4, 3, 2, 1, 0])
    resp = np.where(vent, resp, np.minimum(resp, 2))
    coag = _band(_locf(h, "platelet", st, 24), [19.99, 49.99, 99.99, 149.99], [4, 3, 2, 1, 0])
    liver = _band(_locf(h, "bilirubin_total", st, 24), [1.19, 1.99, 5.99, 11.99], [0, 1, 2, 3, 4])
    renal = _band(_locf(h, "creatinine", st, 24), [1.19, 1.99, 3.49, 4.99], [0, 1, 2, 3, 4])
    gcs = sum(_locf(h, c, st, 12) for c in ("gcs_eye", "gcs_verbal", "gcs_motor"))
    cns = _band(gcs, [5, 9, 12, 14], [4, 3, 2, 1, 0])
    ne = h.ne_eq_dose.fillna(0).to_numpy()
    mapv = _locf(h, "map", st, 4)
    cardio = np.where(ne > 0.1, 4, np.where(ne > 0, 3, np.where(mapv < 70, 1, 0)))
    return pd.DataFrame({"stay_id": h.stay_id, "T": h.h + 1, "sofa": resp + coag + liver + renal + cns + cardio})


def sofa_event_time(sofa: pd.DataFrame) -> pd.Series:
    """First T > 24 with SOFA(T) - min SOFA over the previous 24 h >= 2."""
    s = sofa.sort_values(["stay_id", "T"])
    prior = s.groupby("stay_id").sofa.transform(lambda x: x.shift(1).rolling(24, min_periods=1).min())
    ev = s[(s["T"] > 24) & (s.sofa - prior >= 2)]
    return ev.groupby("stay_id")["T"].min()


# ---------------------------------------------------------------- evaluation
def metrics(D: dict, Dj: dict | None, thr_v1: dict, thr_d2: dict, out: pd.DataFrame, cfg: dict) -> dict:
    """Per detector: v1 and D2 operating points, hourly AUROC (raw scores)."""
    W = cfg["evaluation"]["event_window_h"]
    res = {}
    ev = out[out.composite_t.notna() & ~out.first_hour_event]
    for det in DETS:
        d = D[det]
        if not len(d):
            continue
        r = {}
        y = (d.composite_t.notna() & (d.composite_t - d["T"] <= W)).to_numpy()
        if MIN_CELL <= d[d.composite_t.notna()].stay_id.nunique() and 0 < y.sum() < len(y):
            r["hourly_auroc"] = round(float(roc_auc_score(y, d.score.fillna(d.score.min()))), 4)
        for name, thr, dd in (("v1", thr_v1.get(det), d), ("d2", thr_d2.get(det), (Dj or D)[det])):
            if thr is None:
                continue
            s = evaluate.summarize(evaluate.per_patient(dd, "score", thr, out, cfg))
            r[name] = {k: s[k] for k in ("alerts_per_patient_day", "sensitivity", "ppv")}
        res[det] = r
    return {"patients": sup(len(out)), "events_in_analysis": sup(len(ev)), "detectors": res}


def ews_vs_news2(D: dict, cfg: dict, B: int) -> dict | None:
    base = D["news2"][["stay_id", "T", "composite_t", "censor_h", "first_hour_event", "score"]].rename(columns={"score": "news2"})
    j = base.merge(D["supervised_ews"][["stay_id", "T", "score"]].rename(columns={"score": "ews"}), on=["stay_id", "T"])
    if j[j.composite_t.notna()].stay_id.nunique() < 20:
        return None
    j["ews"] = j.ews.fillna(j.ews.min())
    return boot_diff(j, "news2", "ews", cfg, B)["hourly_auroc"]


def calib_large(d: pd.DataFrame, meta: dict, W: float) -> dict:
    y = (d.composite_t.notna() & (d.composite_t - d["T"] <= W)).to_numpy()
    p = np.interp(d.score, meta["isotonic_x"], meta["isotonic_y"])
    return {"observed_rate": round(float(y.mean()), 5), "mean_predicted": round(float(p.mean()), 5)}


def subset(D: dict, stays) -> dict:
    s = set(stays)
    return {k: v[v.stay_id.isin(s)] for k, v in D.items()}


def subgroups(cohort: pd.DataFrame, unit_col: str) -> dict[str, dict[str, list]]:
    c = cohort.set_index("stay_id")
    g = {"sex": {f"sex={k}": c.index[c.gender == k].tolist() for k in ("F", "M")},
         "age": {f"age={lo}-{hi if hi < 200 else '+'}": c.index[c.age.between(lo, hi)].tolist() for lo, hi in AGE_BANDS},
         "admission": {f"admission={'emergency/urgent' if e else 'elective/other'}":
                       c.index[c.admission_type.astype(str).str.contains("EMER|URGENT") == e].tolist() for e in (True, False)}}
    units = c[unit_col].fillna("unknown").astype(str)
    g["unit"] = {f"unit={u}": c.index[units == u].tolist() for u in units.value_counts().index}
    return g


def run_subgroups(D, Dj, thr_v1, thr_d2, out, cohort, unit_col, meta, cfg, B) -> dict:
    W = cfg["evaluation"]["event_window_h"]
    res = {}
    for fam, groups in subgroups(cohort, unit_col).items():
        for name, stays in groups.items():
            o = out[out.stay_id.isin(stays)]
            ev = (o.composite_t.notna() & ~o.first_hour_event).sum()
            if len(o) < MIN_CELL or ev < MIN_CELL:
                res[name] = {"patients": sup(len(o)), "events_in_analysis": sup(ev), "note": "too few events; not analysed"}
                continue
            Ds = subset(D, o.stay_id)
            r = metrics(Ds, subset(Dj, o.stay_id) if Dj else None, thr_v1, thr_d2, o, cfg)
            r["ews_minus_news2_hourly_auroc"] = ews_vs_news2(Ds, cfg, B)
            r["ews_calibration_in_the_large"] = calib_large(Ds["supervised_ews"], meta, W)
            res[name] = r
            log.info("subgroup %s done", name)
    return res


# ---------------------------------------------------------------- descriptive
def table1(cohort: pd.DataFrame, out: pd.DataFrame, unit_col: str, hospital: bool) -> dict:
    c = cohort.set_index("stay_id").loc[out.stay_id]
    o = out.set_index("stay_id")
    ev = o.composite_t.notna() & ~o.first_hour_event
    t = {"patients": sup(len(c)),
         "age_median_iqr": q3(c.age),
         "age_bands": {f"{lo}-{hi if hi < 200 else '+'}": sup(c.age.between(lo, hi).sum()) for lo, hi in AGE_BANDS},
         "female": sup((c.gender == "F").sum()),
         "female_share": round(float((c.gender == "F").mean()), 3),
         "emergency_or_urgent_admission": sup(c.admission_type.astype(str).str.contains("EMER|URGENT").sum()),
         "weight_kg_median_iqr": q3(c.weight_kg),
         "icu_los_h_median_iqr": q3(c.los_h),
         "units": {str(k): sup(v) for k, v in c[unit_col].fillna("unknown").value_counts().items()},
         "on_at_hour_24": {k: sup(o[k].sum()) for k in ("vaso_on24", "vent_on24", "rrt_on24")},
         "esrd": sup(o.esrd.sum()),
         "comfort_care_before_end": sup(o.comfort_before_end.sum()),
         "icu_death_any_time": sup(o.t_death.notna().sum()),
         "composite_event_in_analysis": sup(ev.sum()),
         "composite_event_share": round(float(ev.mean()), 4),
         "first_hour_events_excluded": sup(o.first_hour_event.sum()),
         "first_component": {str(k): sup(v) for k, v in o[ev].composite_first.value_counts().items()},
         "time_to_event_h_median_iqr": q3(o.composite_t[ev]),
         "monitored_patient_days": round(float((o.censor_h - 24).clip(lower=0).sum() / 24), 1)}
    if "hospital_expire_flag" in c:
        t["hospital_death"] = sup(c.hospital_expire_flag.fillna(0).astype(int).sum())
    if hospital:
        t["hospitals"] = int(c.hospitalid.nunique())
    return t


def importance(m, feats: list, X: np.ndarray) -> dict:
    import xgboost as xgb
    b = m.get_booster()
    gain = b.get_score(importance_type="gain")
    g = pd.Series({feats[int(k[1:])] if k.startswith("f") and k[1:].isdigit() else k: v for k, v in gain.items()})
    g = (g / g.sum()).sort_values(ascending=False)
    sh = b.predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]
    s = pd.Series(np.abs(sh).mean(0), index=feats).sort_values(ascending=False)
    var = s.groupby([f.split("__")[0] for f in s.index]).sum().sort_values(ascending=False)
    return {"gain_share_top30": {k: round(float(v), 4) for k, v in g.head(30).items()},
            "mean_abs_shap_top30": {k: round(float(v), 4) for k, v in s.head(30).items()},
            "mean_abs_shap_by_variable": {k: round(float(v), 4) for k, v in var.items()},
            "shap_rows": int(len(X)), "n_features": len(feats)}


# ---------------------------------------------------------------- main parts
def mimic_part(mw: Path, cfg: dict, a, res: dict) -> None:
    import xgboost as xgb
    W = cfg["evaluation"]["event_window_h"]
    pb = str(cfg["evaluation"]["primary_budget"])
    v1 = json.loads((mw / "results" / a.v1_run / "results.json").read_text())
    d2 = json.loads((mw / "results" / a.d2_run / "results.json").read_text())
    thr_v1 = {det: v1["detectors"][det]["budgets"][pb]["threshold"] for det in DETS}
    thr_d2 = {det: d2["detectors"][det]["d2"]["threshold"] for det in DETS}
    tied = {det for det in DETS if d2["detectors"][det].get("tie_broken")}
    cohort = pd.read_parquet(mw / "cache" / "cohort.parquet")
    hourly = pd.read_parquet(mw / "cache" / "hourly.parquet")
    out = pd.read_parquet(mw / "cache" / "outcomes.parquet")
    fill_missing(cohort, out)
    res["table1_mimic"] = {s: table1(cohort, out[out.split == s], "first_careunit", False)
                           for s in ("train", "calib", "tune", "test")}
    res["table1_mimic"]["all"] = table1(cohort, out, "first_careunit", False)

    meta = json.loads((mw / "models" / "supervised_ews_meta.json").read_text())
    m = xgb.XGBClassifier()
    m.load_model(str(mw / "models" / "supervised_ews.json"))
    split = out.set_index("stay_id").split
    O = build_origin_table(hourly, cohort, cfg)
    O["split"] = O.stay_id.map(split).to_numpy()
    tr = O[(O.split == "train") & (O.t >= AT_RISK_START_H)]
    tr = tr.sample(min(a.shap_rows, len(tr)), random_state=0)
    res["ews_importance"] = importance(m, meta["features"], tr.reindex(columns=meta["features"]).to_numpy(np.float32))
    del tr
    S = O[O.split == "test"]
    test = {"supervised_ews": pd.DataFrame({"stay_id": S.stay_id.to_numpy(), "T": S.t.to_numpy(),
                                            "score": m.predict_proba(S.reindex(columns=meta["features"]).to_numpy(np.float32))[:, 1]})}
    del O, S
    test[RESID] = pd.read_parquet(mw / "scores" / f"{RESID}_test.parquet", columns=["stay_id", "T", "score"])
    comp = comparators.comparator_scores(hourly, cfg)
    comp = comp[comp.stay_id.map(split).eq("test").to_numpy()]
    for c in INTEGER:
        test[c] = comp[["stay_id", "T", c]].rename(columns={c: "score"})
    sofa = sofa_hourly(hourly[hourly.stay_id.isin(out[out.split == "test"].stay_id)])
    del hourly, comp
    ot = out[out.split == "test"].reset_index(drop=True)

    def jit(D, rows_all=False):
        J = {}
        for det, d in D.items():
            if det in tied:
                vals = np.unique(d.score.dropna())
                gap = float(np.diff(vals).min()) if len(vals) > 1 else 1.0
                J[det] = d.assign(score=d.score + np.random.default_rng(8).uniform(0, gap * 0.5, len(d)))
            else:
                J[det] = d
        return J

    # primary outcome (exact D2 noise on the at-risk rows, as in rescore_ties)
    D = {det: evaluate.at_risk(test[det], ot, cfg) for det in DETS}
    Dj = jit(D)
    prim = metrics(D, Dj, thr_v1, thr_d2, ot, cfg)
    res["mimic_primary_check"] = prim
    log.info("primary check: %s", {k: v.get("d2", {}).get("sensitivity") for k, v in prim["detectors"].items()})

    # temporal check
    res["mimic_by_anchor_year_group"] = {}
    for g, o in ot.groupby("anchor_year_group"):
        Ds = subset(D, o.stay_id)
        r = metrics(Ds, subset(Dj, o.stay_id), thr_v1, thr_d2, o, cfg)
        r["ews_minus_news2_hourly_auroc"] = ews_vs_news2(Ds, cfg, a.bootstrap_auc)
        res["mimic_by_anchor_year_group"][str(g)] = r

    # comfort-care exclusion (same outcome; exact D2 noise)
    o = ot[~ot.comfort_before_end.astype(bool)]
    Ds = subset(D, o.stay_id)
    res["mimic_variants"] = {"comfort_care_excluded": {**metrics(Ds, subset(Dj, o.stay_id), thr_v1, thr_d2, o, cfg),
                                                       "ews_minus_news2_hourly_auroc": ews_vs_news2(Ds, cfg, a.bootstrap_auc)}}
    # outcome variants (at-risk rows change; D2 noise drawn over all test rows)
    testj = jit(test)
    sofa_t = sofa_event_time(sofa)
    variants = {"escalation_0.05": ot.composite_t_esc005, "escalation_0.2": ot.composite_t_esc02,
                "secondary_vasopressor_start_only": ot.vaso_only_t,
                "secondary_sofa_rise_2_in_24h": ot.stay_id.map(sofa_t)}
    for name, t in variants.items():
        ov = with_outcome(ot, t)
        Dv = {det: evaluate.at_risk(test[det], ov, cfg) for det in DETS}
        Dvj = {det: evaluate.at_risk(testj[det], ov, cfg) for det in DETS}
        r = metrics(Dv, Dvj, thr_v1, thr_d2, ov, cfg)
        r["ews_minus_news2_hourly_auroc"] = ews_vs_news2(Dv, cfg, a.bootstrap_auc)
        res["mimic_variants"][name] = r
        log.info("variant %s done", name)
    ev = ot.composite_t.notna()
    res["mimic_improving_descriptive"] = {
        "test_patients": sup(len(ot)),
        "no_composite_event_and_alive_at_icu_end": sup((~ev & ot.t_death.isna()).sum()),
        "note": "weaning is not derived; 'improving' is reported as ICU discharge alive without a composite event"}

    # subgroups (MIMIC test; v1 and D2 thresholds)
    res["mimic_subgroups"] = run_subgroups(D, Dj, thr_v1, thr_d2, ot, cohort[cohort.stay_id.isin(ot.stay_id)],
                                           "first_careunit", meta, cfg, a.bootstrap_auc)


def eicu_part(ew: Path, mw: Path, cfg: dict, a, res: dict) -> None:
    pb = cfg["evaluation"]["primary_budget"]
    v1 = json.loads((mw / "results" / a.v1_run / "results.json").read_text())
    cohort = pd.read_parquet(ew / "cache" / "cohort.parquet")
    if "hospitalid" not in cohort:
        cohort["hospitalid"] = 0
    hourly = pd.read_parquet(ew / "cache" / "hourly.parquet")
    out = pd.read_parquet(ew / "cache" / "outcomes.parquet")
    fill_missing(cohort, out)
    res["table1_eicu"] = table1(cohort, out, "first_careunit", True)
    O, P, scores, meta = frozen_scores(mw, cfg, a.threads, hourly, cohort)
    cal = json.loads((mw / "results" / a.v1_run / "calibration_gbm_stable.json").read_text())
    sc = residuals.capped_lead_scores(O, P, cal, cfg, 6).sort_values(["stay_id", "T"]).reset_index(drop=True)
    sc["score"] = residuals.cusum(sc, v1["chosen_cusum_k"][RESID]["k"])
    scores[RESID] = sc[["stay_id", "T", "score"]]
    del O, P, sc
    comp = comparators.comparator_scores(hourly, cfg)
    for c in INTEGER:
        scores[c] = comp[["stay_id", "T", c]].rename(columns={c: "score"})
    del hourly, comp
    D = {det: evaluate.at_risk(scores[det], out, cfg) for det in DETS}
    Dj = {det: (D[det].assign(score=jitter(D[det].score, 9)) if det in INTEGER else D[det]) for det in DETS}
    thr = {det: evaluate.threshold_for_budget(Dj[det], "score", pb, cfg) for det in DETS}
    prim = metrics(D, Dj, {}, thr, out, cfg)
    res["eicu_primary_check"] = prim
    res["eicu_subgroups"] = run_subgroups(D, Dj, {}, thr, out, cohort, "first_careunit", meta, cfg, a.bootstrap_auc)


def to_md(res: dict) -> str:
    L = [f"# Manuscript extras: {res['run']}", "", f"Generated {res['generated']}. Aggregate only; counts below 11 shown as <11.",
         "Operating points at 0.5 alerts per patient-day: MIMIC `v1` = tune threshold on raw scores, `d2` = tie-broken "
         "(the primary comparison); eICU `d2` = rate-matched on all eICU stays, applied within subgroups.", ""]

    def tab(title, block):
        L.extend([f"## {title}", ""])
        L.append("| group | patients | events | detector | hourly AUROC | sens (d2) | alerts/pt-day (d2) | PPV (d2) | sens (v1) | EWS−NEWS2 hourly AUROC [95% CI] |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for g, r in block.items():
            if "detectors" not in r:
                L.append(f"| {g} | {r['patients']} | {r['events_in_analysis']} | — | {r.get('note', '')} | | | | | |")
                continue
            dd = r.get("ews_minus_news2_hourly_auroc")
            diff = f"{dd['mean']} {dd['ci95']}" if dd else ""
            for i, (det, x) in enumerate(r["detectors"].items()):
                d2, v1 = x.get("d2", {}), x.get("v1", {})
                L.append(f"| {g if i == 0 else ''} | {r['patients'] if i == 0 else ''} | {r['events_in_analysis'] if i == 0 else ''} | "
                         f"{det} | {x.get('hourly_auroc', '')} | {d2.get('sensitivity', '')} | {d2.get('alerts_per_patient_day', '')} | "
                         f"{d2.get('ppv', '')} | {v1.get('sensitivity', '')} | {diff if i == 0 else ''} |")
        L.append("")

    tab("MIMIC test, primary (reproduction check)", {"all test": res["mimic_primary_check"]})
    tab("MIMIC test by anchor_year_group (temporal check)", res["mimic_by_anchor_year_group"])
    tab("MIMIC test, outcome variants and comfort-care exclusion", res["mimic_variants"])
    tab("MIMIC test subgroups", res["mimic_subgroups"])
    if "eicu_subgroups" in res:
        tab("eICU, primary (reproduction check)", {"all eICU": res["eicu_primary_check"]})
        tab("eICU subgroups", res["eicu_subgroups"])
    L += ["## Table 1", "", "```json", json.dumps({k: v for k, v in res.items() if k.startswith("table1")}, indent=1), "```", "",
          "## EWS feature importance", "", "```json", json.dumps(res["ews_importance"], indent=1), "```", "",
          "## Improving (descriptive)", "", "```json", json.dumps(res["mimic_improving_descriptive"], indent=1), "```", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mimic-work-dir", default=os.path.join(os.environ.get("SCRATCH", "."), "mon-work"))
    ap.add_argument("--eicu-work-dir", default=os.path.join(os.environ.get("SCRATCH", "."), "mon-work-eicu"))
    ap.add_argument("--config", default="config/mon/monitor.yaml")
    ap.add_argument("--run", default="manuscript_extras_v1")
    ap.add_argument("--v1-run", default="mon_nonllm_v1")
    ap.add_argument("--d2-run", default="mon_v1_tiebreak")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--bootstrap-auc", type=int, default=200)
    ap.add_argument("--shap-rows", type=int, default=50000)
    ap.add_argument("--allow-unfrozen", action="store_true", help="synthetic tests only")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not a.allow_unfrozen:
        check_frozen()
    t0 = time.time()
    cfg = yaml.safe_load(open(a.config))
    mw = Path(a.mimic_work_dir)
    resd = mw / "results" / a.run
    resd.mkdir(parents=True, exist_ok=True)
    os.chmod(resd, 0o700)
    res = {"run": a.run, "generated": time.strftime("%Y-%m-%d %H:%M")}
    mimic_part(mw, cfg, a, res)
    (resd / "results.json").write_text(json.dumps(res, indent=1, default=str))
    eicu_part(Path(a.eicu_work_dir), mw, cfg, a, res)
    (resd / "results.json").write_text(json.dumps(res, indent=1, default=str))
    (resd / "results.md").write_text(to_md(res))
    log.info("written to %s (%.0f s)", resd, time.time() - t0)


if __name__ == "__main__":
    main()
