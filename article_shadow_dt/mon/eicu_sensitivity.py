"""Phase 4 sensitivity analyses on eICU-CRD 2.0 (frozen MIMIC models; requested by the study team, 2026-11-12).

S1 (outcome without escalation): the composite without vasopressor escalation, i.e. the first of
   new vasopressor, new invasive ventilation, new RRT (not ESRD) or ICU death. Escalation needs
   doses, which eICU often charts only as ml/hr (standard premix concentrations assumed), so it is
   the least reliable eICU component. censor_h and first_hour_event are recomputed; stays stay at
   risk past an escalation that is no longer an event.
S2 (dose-charting hospitals): primary outcome, restricted to hospitals that chart vasopressor doses
   completely. A hospital qualifies if at least MIN_ROWS active (rate > 0) vasopressor rows are
   charted in its cohort stays and at least MIN_SHARE of them get a dose without an assumed
   concentration (a dose unit, or ml/hr with the concentration in the drug name). Hospitals with no
   vasopressor infusion charting are excluded; their vasopressor events cannot be seen. The rule
   and both cut-offs are fixed here before any S2 result is computed.

Nothing is refitted. Each analysis re-sets the rate-matched thresholds in its own population
(alert counts only, never outcomes), as in mon/eicu_validate.py. Reported per analysis: hourly and
patient AUROC/AUPRC, rate-matched sensitivity at the primary budget with a patient bootstrap
against NEWS2, paired hourly AUROC/AUPRC differences against NEWS2, and EWS calibration.

The model files, mon/ (except this file) and config/ must be unchanged since mon-freeze-ext-v1.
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

from mon import comparators, evaluate, residuals
from mon.eicu_extract import first_match
from mon.forecasters import GBM
from mon.incremental_ews import boot_diff
from mon.origins import build_origin_table

log = logging.getLogger("mon.eicu_sensitivity")
FREEZE_TAG = "mon-freeze-ext-v1"
RESID = "resid_gbm_stable_l6"
INTEGER = ("news2", "mews", "thresholds", "trends")
AT_RISK_START_H = 25
MIN_ROWS = 50        # S2: active vasopressor charting times per hospital
MIN_SHARE = 0.8      # S2: share of those rows with a dose that needs no assumed concentration


def check_frozen():
    tags = subprocess.run(["git", "tag", "-l", FREEZE_TAG], capture_output=True, text=True).stdout.split()
    diff = subprocess.run(["git", "diff", "--name-only", FREEZE_TAG, "--", "mon", "config"],
                          capture_output=True, text=True).stdout.split()
    diff = [f for f in diff if f not in ("mon/eicu_sensitivity.py", "mon/figure_data.py", "mon/manuscript_extras.py",
                                    "mon/ci_extras.py")]   # post-freeze analysis scripts
    if FREEZE_TAG not in tags or diff:
        raise SystemExit(f"refusing to score eICU: mon/ and config/ must match {FREEZE_TAG} (changed: {diff})")


def jitter(s: pd.Series, seed: int) -> pd.Series:
    return s + np.random.default_rng(seed).uniform(0, 0.5, len(s))


def frozen_scores(mw, cfg, threads, hourly, cohort):
    """Frozen detector scores on the eICU origins (identical to mon/eicu_validate.py)."""
    import xgboost as xgb
    O = build_origin_table(hourly, cohort, cfg)
    meta = json.loads((mw / "models" / "supervised_ews_meta.json").read_text())
    m = xgb.XGBClassifier()
    m.load_model(str(mw / "models" / "supervised_ews.json"))
    X = O.reindex(columns=meta["features"]).to_numpy(np.float32)
    scores = {"supervised_ews": pd.DataFrame({"stay_id": O.stay_id.to_numpy(), "T": O.t.to_numpy(),
                                              "score": m.predict_proba(X)[:, 1]})}
    del X
    f = GBM(threads=threads).load(mw / "models" / "gbm_stable_forecaster", cfg)
    P = f.predict(O.reindex(columns=list(dict.fromkeys(list(O.columns) + f.features))), cfg)
    return O, P, scores, meta


def outcome_no_escalation(out: pd.DataFrame) -> pd.DataFrame:
    o = out.copy()
    comp = ["t_vaso_new", "t_vent_new", "t_rrt_new", "t_death"]
    for c in comp:                                   # synthetic outcomes carry only composite_t
        if c not in o:
            o[c] = o.composite_t.where(o.composite_first.eq(c)) if c == "t_vaso_new" else np.nan
    o["composite_t"] = o[comp].min(axis=1)
    o["censor_h"] = np.minimum(o.end_h, o.composite_t.fillna(np.inf))
    o["first_hour_event"] = o.composite_t.le(AT_RISK_START_H)
    return o


def dose_charting_hospitals(work: Path, cohort: pd.DataFrame, items: dict, synthetic: bool) -> tuple[set, dict]:
    p = work / "cache" / "raw_infusion.parquet"
    if synthetic and not p.exists():
        inf = pd.DataFrame({"stay_id": cohort.stay_id, "t_h": 30.0,
                            "drugname": "Norepinephrine (mcg/kg/min)", "rate": 0.1, "rate_txt": "0.1",
                            "patientweight": 80.0})
    else:
        inf = pd.read_parquet(p)
    # Row-level dose status, as in mon/eicu_extract.vaso_rows (which returns only intervals). One
    # charting time per (stay, drug, t_h), since an infusion is often charted twice (dose row + ml/hr row);
    # it counts as dosed if any of its rows has a dose unit or an ml/hr rate with the concentration in the name.
    d = inf.assign(drug=first_match(inf.drugname, items["vasopressors"])).dropna(subset=["drug"])
    d = d[d.rate > 0].copy()
    unit = d.drugname.str.extract(r"\(([^()]*)\)\s*$", expand=False).fillna("").str.strip().str.lower()
    conc_in_name = d.drugname.str.contains(r"\d+(?:\.\d+)?\s*(?:mg|mcg|units?)\b.*?\d+(?:\.\d+)?\s*ml", case=False, regex=True)
    dose_units = ["mcg/kg/min", "mcg/min", "mcg/hr", "mg/hr", "units/min", "units/hr"]
    d["dosed"] = unit.isin(dose_units) | (unit.eq("ml/hr") & conc_in_name)
    d = d.groupby(["stay_id", "drug", "t_h"]).dosed.any().reset_index()
    d["hospitalid"] = d.stay_id.map(cohort.set_index("stay_id").hospitalid)
    h = d.groupby("hospitalid").agg(rows=("dosed", "size"), share=("dosed", "mean"))
    keep = set(h[(h.rows >= MIN_ROWS) & (h.share >= MIN_SHARE)].index)
    info = {"rule": f">= {MIN_ROWS} active vasopressor charting times and >= {MIN_SHARE} of them dosed without assumed concentration",
            "hospitals_total": int(cohort.hospitalid.nunique()),
            "hospitals_with_vasopressor_rows": int(len(h)),
            "hospitals_with_enough_rows": int((h.rows >= MIN_ROWS).sum()),
            "hospitals_kept": len(keep),
            "share_dosed_quartiles_among_enough_rows":
                [round(float(q), 3) for q in h[h.rows >= MIN_ROWS].share.quantile([0.25, 0.5, 0.75])]
                if (h.rows >= MIN_ROWS).any() else None}
    return keep, info


def analyse(name, scores, out, meta, cfg, nboot, nboot_auc):
    pb = cfg["evaluation"]["primary_budget"]
    W = cfg["evaluation"]["event_window_h"]
    ev = out[out.composite_t.notna() & ~out.first_hour_event]
    r = {"stays": int(len(out)), "events_in_analysis": int(len(ev)), "detectors": {}, "vs_news2": {}}
    D, pp_rate = {}, {}
    for det, s in scores.items():
        d = evaluate.at_risk(s[s.stay_id.isin(out.stay_id)], out, cfg)
        D[det] = d
        dj = d.assign(score=jitter(d.score, 9)) if det in INTEGER else d
        thr = evaluate.threshold_for_budget(dj, "score", pb, cfg)
        pp = evaluate.per_patient(dj, "score", thr, out, cfg)
        pp_rate[det] = pp
        r["detectors"][det] = {"discrimination": evaluate.discrimination(d, "score", cfg),
                               "rate_matched": evaluate.summarize(pp)}
        log.info("%s %s: %s", name, det, r["detectors"][det]["discrimination"])
    common = sorted(set.intersection(*[set(p.index) for p in pp_rate.values()]))
    boot = evaluate.bootstrap({k: p.loc[common] for k, p in pp_rate.items()}, cfg, ref="news2")
    for det, b in boot.items():
        r["detectors"][det]["bootstrap_rate_matched"] = b
    base = D["news2"][["stay_id", "T", "composite_t", "censor_h", "first_hour_event", "score"]].rename(columns={"score": "news2"})
    for det in ("supervised_ews", RESID, "mews"):
        j = base.merge(D[det][["stay_id", "T", "score"]].rename(columns={"score": det}), on=["stay_id", "T"], how="inner")
        j[det] = j[det].fillna(j[det].min())
        r["vs_news2"][det] = {"rows": int(len(j)), **boot_diff(j, "news2", det, cfg, nboot_auc)}
    e = D["supervised_ews"]
    y = (e.composite_t.notna() & (e.composite_t - e["T"] <= W)).to_numpy().astype(int)
    pcal = np.clip(np.interp(e.score, meta["isotonic_x"], meta["isotonic_y"]), 1e-5, 1 - 1e-5)
    lg = np.log(pcal / (1 - pcal)).reshape(-1, 1)
    slope = LogisticRegression(C=1e6, max_iter=1000).fit(lg, y)
    r["ews_calibration"] = {"observed_rate": round(float(y.mean()), 5), "mean_predicted": round(float(pcal.mean()), 5),
                            "calibration_slope": round(float(slope.coef_[0][0]), 3)}
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=os.path.join(os.environ.get("SCRATCH", "."), "mon-work-eicu"))
    ap.add_argument("--mimic-work-dir", default=os.path.join(os.environ.get("SCRATCH", "."), "mon-work"))
    ap.add_argument("--config", default="config/mon/monitor.yaml")
    ap.add_argument("--items", default="config/mon/items_eicu.yaml")
    ap.add_argument("--run", default="mon_eicu_sens_v1")
    ap.add_argument("--v1-run", default="mon_nonllm_v1")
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
    items = yaml.safe_load(open(a.items))
    work, mw = Path(a.work_dir), Path(a.mimic_work_dir)
    resd = work / "results" / a.run
    resd.mkdir(parents=True, exist_ok=True)
    os.chmod(resd, 0o700)
    v1 = json.loads((mw / "results" / a.v1_run / "results.json").read_text())

    cohort = pd.read_parquet(work / "cache" / "cohort.parquet")
    if "hospitalid" not in cohort:
        cohort["hospitalid"] = 0
    if "weight_kg" not in cohort:
        cohort["weight_kg"] = np.nan
    hourly = pd.read_parquet(work / "cache" / "hourly.parquet")
    out = pd.read_parquet(work / "cache" / "outcomes.parquet")

    O, P, scores, meta = frozen_scores(mw, cfg, a.threads, hourly, cohort)
    cal = json.loads((mw / "results" / a.v1_run / "calibration_gbm_stable.json").read_text())
    sc = residuals.capped_lead_scores(O, P, cal, cfg, 6).sort_values(["stay_id", "T"]).reset_index(drop=True)
    sc["score"] = residuals.cusum(sc, v1["chosen_cusum_k"][RESID]["k"])
    scores[RESID] = sc[["stay_id", "T", "score"]]
    del O, P, sc
    comp = comparators.comparator_scores(hourly, cfg)
    for c in INTEGER:
        scores[c] = comp[["stay_id", "T", c]].rename(columns={c: "score"})
    log.info("scores ready (%.0f s)", time.time() - t0)

    res = {"run": a.run, "generated": time.strftime("%Y-%m-%d %H:%M"), "freeze_tag": FREEZE_TAG, "analyses": {}}
    res["analyses"]["primary_all"] = analyse("primary", scores, out, meta, cfg, a.bootstrap, a.bootstrap_auc)
    res["analyses"]["S1_no_escalation"] = analyse("S1", scores, outcome_no_escalation(out), meta, cfg, a.bootstrap, a.bootstrap_auc)
    keep, info = dose_charting_hospitals(work, cohort, items, a.allow_unfrozen)
    res["S2_hospital_selection"] = info
    sub = out[out.stay_id.map(cohort.set_index("stay_id").hospitalid).isin(keep)]
    if len(sub):
        res["analyses"]["S2_dose_charting_hospitals"] = analyse("S2", scores, sub, meta, cfg, a.bootstrap, a.bootstrap_auc)
    (resd / "results.json").write_text(json.dumps(res, indent=1, default=str))

    pb = cfg["evaluation"]["primary_budget"]
    L = [f"# eICU sensitivity analyses: {a.run}", "", f"Generated {res['generated']}; models frozen at {FREEZE_TAG}. "
         f"Rate-matched thresholds re-set within each population at {pb}/pt-day. Aggregate metrics only.", "",
         f"S2 hospital selection: `{json.dumps(info)}`", ""]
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
    (resd / "results.md").write_text("\n".join(L))
    log.info("written to %s (%.0f s)", resd, time.time() - t0)


if __name__ == "__main__":
    main()
