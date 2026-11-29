"""Confidence intervals still missing for the manuscript (approved by the study team).

Adds uncertainty to estimates that are already reported; nothing is refitted, re-tuned or re-thresholded.
1. MIMIC-IV test split, overall: paired patient-bootstrap differences (hourly AUROC, hourly AUPRC,
   patient AUROC of the maximum score) for EWS - NEWS2, residual - NEWS2, MEWS - NEWS2 and EWS - MEWS.
2. Absolute CIs for hourly AUROC, hourly AUPRC and patient AUROC of every detector, MIMIC test and eICU.
3. The eICU comparisons (primary, S1, S2) and the EWS - NEWS2 comparisons by subgroup, year group and
   outcome variant, re-run with the configured 2,000 resamples (they were reported with 200).

Method: identical to mon.incremental_ews.boot_diff (patient multinomial weights, seed 42, one draw per
resample, frames built the same way), but each weighted AUROC/AUPRC is computed from a single
precomputed ranking (`Ranked`) instead of a fresh sklearn call, so 2,000 resamples on 4 million eICU
rows are feasible. Before any 2,000-resample result is written, the run checks:
  a. Ranked == sklearn roc_auc_score / average_precision_score (with the same weights) on real resamples;
  b. unit-weight point estimates == the reported discrimination values (MIMIC v1, eICU v1);
  c. with 200 resamples, the CIs reproduce the reported 200-resample CIs (eICU vs NEWS2 primary/S1/S2,
     MIMIC EWS - NEWS2 by year group).
Any failed check stops the run (exit 1). Aggregate output only; counts below 11 suppressed.
Output: <mimic work>/results/<run>/results.{json,md}.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

from mon import comparators, evaluate, residuals
from mon.eicu_sensitivity import check_frozen, dose_charting_hospitals, frozen_scores, outcome_no_escalation
from mon.manuscript_extras import (AT_RISK_START_H, DETS, INTEGER, MIN_CELL, RESID, fill_missing, sofa_event_time,
                                   sofa_hourly, subgroups, subset, sup, with_outcome)
from mon.origins import build_origin_table

log = logging.getLogger("mon.ci_extras")
PAIRS = [("news2", "supervised_ews"), ("news2", RESID), ("news2", "mews"), ("mews", "supervised_ews")]
METRICS = ("hourly_auroc", "hourly_auprc", "patient_auroc")
FAILED: list[str] = []


def check(name: str, ok: bool, info: str = "") -> None:
    log.info("%s %s %s", "PASS" if ok else "FAIL", name, info)
    if not ok:
        FAILED.append(name)


# ---------------------------------------------------------------- weighted AUROC / AP from one ranking
class Ranked:
    """Weighted AUROC (ties count half) and average precision (sklearn definition) for fixed labels and
    scores under any non-negative row weights, from one descending sort."""

    def __init__(self, y: np.ndarray, s: np.ndarray):
        order = np.argsort(-s, kind="mergesort")
        ss = s[order]
        self.order = order
        self.g = np.r_[0, np.cumsum(ss[1:] != ss[:-1])]
        self.G = int(self.g[-1]) + 1
        self.y = y[order].astype(np.float64)

    def __call__(self, w: np.ndarray) -> tuple[float, float]:
        ws = w[self.order]
        pos = np.bincount(self.g, ws * self.y, self.G)
        neg = np.bincount(self.g, ws * (1 - self.y), self.G)
        P, N = pos.sum(), neg.sum()
        cn = np.cumsum(neg)
        auc = float((pos * (N - cn) + 0.5 * pos * neg).sum() / (P * N))
        tp = np.cumsum(pos)
        den = tp + cn
        prec = np.divide(tp, den, out=np.zeros_like(tp), where=den > 0)
        return auc, float((pos * prec).sum() / P)


def labels(d: pd.DataFrame, W: float) -> np.ndarray:
    return (d.composite_t.notna() & (d.composite_t - d["T"] <= W)).to_numpy()


def boot(d: pd.DataFrame, cols: list[str], W: float, B: int, seed: int = 42, verify: int = 0) -> dict:
    """Bootstrap of hourly AUROC/AUPRC and patient AUROC for each score column of d (rows = at-risk hours).
    Returns per column the unit-weight point estimate and the B x 3 resample matrix."""
    stays, inv = np.unique(d.stay_id.to_numpy(), return_inverse=True)
    lab = labels(d, W)
    pmax = d.groupby("stay_id")[cols].max().loc[stays]
    pev = d.groupby("stay_id").composite_t.first().notna().loc[stays].to_numpy()
    R = {c: Ranked(lab, d[c].to_numpy(np.float64)) for c in cols}
    RP = {c: Ranked(pev, pmax[c].to_numpy(np.float64)) for c in cols}
    n = len(stays)
    one_r, one_p = np.ones(len(d)), np.ones(n)
    out = {c: {"point": (*R[c](one_r), RP[c](one_p)[0]), "rs": np.empty((B, 3))} for c in cols}
    rng = np.random.default_rng(seed)
    for i in range(B):
        w = rng.multinomial(n, np.full(n, 1 / n)).astype(np.float64)
        rw = w[inv]
        for c in cols:
            a, p = R[c](rw)
            out[c]["rs"][i] = (a, p, RP[c](w)[0])
        if i < verify:                                    # check a: against sklearn on this resample
            m, pm = rw > 0, w > 0
            for c in cols:
                ref = (roc_auc_score(lab[m], d[c].to_numpy()[m], sample_weight=rw[m]),
                       average_precision_score(lab[m], d[c].to_numpy()[m], sample_weight=rw[m]),
                       roc_auc_score(pev[pm], pmax[c].to_numpy()[pm], sample_weight=w[pm]))
                err = float(np.max(np.abs(np.array(ref) - out[c]["rs"][i])))
                check(f"Ranked == sklearn ({c}, resample {i})", err < 1e-9, f"max abs diff {err:.1e}")
    return out


def ci(v: np.ndarray) -> list[float] | None:
    if not len(v):
        return None
    return [round(float(np.quantile(v, 0.025)), 4), round(float(np.quantile(v, 0.975)), 4)]


def diff(bt: dict, a: str, b: str) -> dict:
    dd = bt[b]["rs"] - bt[a]["rs"]
    return {m: {"point": round(bt[b]["point"][k] - bt[a]["point"][k], 4), "mean": round(float(dd[:, k].mean()), 4),
                "ci95": ci(dd[:, k])} for k, m in enumerate(METRICS)}


def absolute(bt: dict, c: str) -> dict:
    return {m: {"point": round(bt[c]["point"][k], 4), "ci95": ci(bt[c]["rs"][:, k])} for k, m in enumerate(METRICS)}


def pair_frame(D: dict, a: str, b: str) -> pd.DataFrame:
    """As mon.eicu_validate / eicu_sensitivity / manuscript_extras.ews_vs_news2: a's at-risk rows, inner join b."""
    base = D[a][["stay_id", "T", "composite_t", "censor_h", "first_hour_event", "score"]].rename(columns={"score": a})
    j = base.merge(D[b][["stay_id", "T", "score"]].rename(columns={"score": b}), on=["stay_id", "T"], how="inner")
    j[b] = j[b].fillna(j[b].min())
    return j


def own_frame(D: dict, det: str) -> pd.DataFrame:
    """As evaluate.discrimination: the detector's own at-risk rows, missing scores at the minimum."""
    d = D[det][["stay_id", "T", "composite_t", "score"]].copy()
    d[det] = d.score.fillna(d.score.min())
    return d


def compare(D: dict, a: str, b: str, W: float, B: int, verify: int = 0) -> dict:
    j = pair_frame(D, a, b)
    return {"rows": int(len(j)), **diff(boot(j, [a, b], W, B, verify=verify), a, b)}


def full_set(D: dict, W: float, B: int, verify: int) -> dict:
    res = {"absolute": {}, "paired": {}}
    for det in DETS:
        if len(D[det]):
            res["absolute"][det] = absolute(boot(own_frame(D, det), [det], W, B, verify=verify), det)
            log.info("absolute %s: %s", det, res["absolute"][det])
    for a, b in PAIRS:
        res["paired"][f"{b}_minus_{a}"] = compare(D, a, b, W, B, verify)
        log.info("paired %s - %s: %s", b, a, res["paired"][f"{b}_minus_{a}"])
    return res


def ews_news2(D: dict, out: pd.DataFrame, W: float, B: int) -> dict:
    ev = (out.composite_t.notna() & ~out.first_hour_event).sum()
    if len(out) < MIN_CELL or ev < MIN_CELL or D["news2"][D["news2"].composite_t.notna()].stay_id.nunique() < 20:
        return {"patients": sup(len(out)), "events_in_analysis": sup(ev), "note": "too few events; not analysed"}
    return {"patients": sup(len(out)), "events_in_analysis": sup(ev), **compare(D, "news2", "supervised_ews", W, B)}


# ---------------------------------------------------------------- checks b and c
def check_points(name: str, got: dict, reported: dict) -> None:
    keys = {"hourly_auroc": "hourly_auroc_event_6h", "hourly_auprc": "hourly_auprc_event_6h",
            "patient_auroc": "patient_auroc_max_score"}
    for det, r in got["absolute"].items():
        rep = reported.get(det) or {}
        for m, k in keys.items():
            if k in rep:
                check(f"{name} point {det} {m}", abs(r[m]["point"] - rep[k]) <= 1e-4, f"{r[m]['point']} vs {rep[k]}")


def check_ci200(name: str, got: dict, reported: dict) -> None:
    for m in METRICS:
        if m in reported:
            ok = all(abs(x - y) <= 1e-4 for x, y in zip(got[m]["ci95"], reported[m]["ci95"]))
            check(f"{name} {m} 200-resample CI reproduced", ok, f"{got[m]['ci95']} vs {reported[m]['ci95']}")


# ---------------------------------------------------------------- data (as manuscript_extras)
def mimic_scores(mw: Path, cfg: dict):
    import xgboost as xgb
    cohort = pd.read_parquet(mw / "cache" / "cohort.parquet")
    hourly = pd.read_parquet(mw / "cache" / "hourly.parquet")
    out = pd.read_parquet(mw / "cache" / "outcomes.parquet")
    fill_missing(cohort, out)
    meta = json.loads((mw / "models" / "supervised_ews_meta.json").read_text())
    m = xgb.XGBClassifier()
    m.load_model(str(mw / "models" / "supervised_ews.json"))
    split = out.set_index("stay_id").split
    O = build_origin_table(hourly, cohort, cfg)
    S = O[O.stay_id.map(split).eq("test").to_numpy()]
    del O
    test = {"supervised_ews": pd.DataFrame({"stay_id": S.stay_id.to_numpy(), "T": S.t.to_numpy(),
                                            "score": m.predict_proba(S.reindex(columns=meta["features"]).to_numpy(np.float32))[:, 1]})}
    del S
    test[RESID] = pd.read_parquet(mw / "scores" / f"{RESID}_test.parquet", columns=["stay_id", "T", "score"])
    comp = comparators.comparator_scores(hourly, cfg)
    comp = comp[comp.stay_id.map(split).eq("test").to_numpy()]
    for c in INTEGER:
        test[c] = comp[["stay_id", "T", c]].rename(columns={c: "score"})
    sofa = sofa_hourly(hourly[hourly.stay_id.isin(out[out.split == "test"].stay_id)])
    ot = out[out.split == "test"].reset_index(drop=True)
    return test, ot, cohort, sofa


def eicu_scores(ew: Path, mw: Path, cfg: dict, v1: dict, v1_run: str, threads: int):
    cohort = pd.read_parquet(ew / "cache" / "cohort.parquet")
    if "hospitalid" not in cohort:
        cohort["hospitalid"] = 0
    if "weight_kg" not in cohort:
        cohort["weight_kg"] = np.nan
    hourly = pd.read_parquet(ew / "cache" / "hourly.parquet")
    out = pd.read_parquet(ew / "cache" / "outcomes.parquet")
    fill_missing(cohort, out)
    O, P, scores, _ = frozen_scores(mw, cfg, threads, hourly, cohort)
    cal = json.loads((mw / "results" / v1_run / "calibration_gbm_stable.json").read_text())
    sc = residuals.capped_lead_scores(O, P, cal, cfg, 6).sort_values(["stay_id", "T"]).reset_index(drop=True)
    sc["score"] = residuals.cusum(sc, v1["chosen_cusum_k"][RESID]["k"])
    scores[RESID] = sc[["stay_id", "T", "score"]]
    del O, P, sc
    comp = comparators.comparator_scores(hourly, cfg)
    for c in INTEGER:
        scores[c] = comp[["stay_id", "T", c]].rename(columns={c: "score"})
    return scores, out, cohort


def load(p: Path) -> dict | None:
    return json.loads(p.read_text()) if p.exists() else None


# ---------------------------------------------------------------- main
def run(a) -> dict:
    cfg = yaml.safe_load(open(a.config))
    W = cfg["evaluation"]["event_window_h"]
    B = a.bootstrap or cfg["evaluation"]["bootstrap"]["resamples"]
    mw, ew = Path(a.mimic_work_dir), Path(a.eicu_work_dir)
    v1 = json.loads((mw / "results" / a.v1_run / "results.json").read_text())
    extras = load(mw / "results" / a.extras_run / "results.json")
    ev1 = load(ew / "results" / a.eicu_run / "results.json")
    esens = load(ew / "results" / a.eicu_sens_run / "results.json")
    res = {"run": a.run, "resamples": B, "seed": 42, "checks": {}, "mimic": {}, "eicu": {}}
    t0 = time.time()

    # ---------------- MIMIC test
    test, ot, cohort, sofa = mimic_scores(mw, cfg)
    D = {det: evaluate.at_risk(test[det], ot, cfg) for det in DETS}
    log.info("MIMIC scores ready (%.0f s)", time.time() - t0)
    # checks (b) and (c) before any long run
    pts = {det: absolute(boot(own_frame(D, det), [det], W, 0), det) for det in DETS if len(D[det])}
    check_points("MIMIC", {"absolute": pts}, {det: v1["detectors"][det]["discrimination_test"] for det in DETS})
    if extras:
        for g, o in ot.groupby("anchor_year_group"):
            rep = extras["mimic_by_anchor_year_group"].get(str(g), {}).get("ews_minus_news2_hourly_auroc")
            if rep:
                got = compare(subset(D, o.stay_id), "news2", "supervised_ews", W, 200)
                check_ci200(f"MIMIC year {g}", got, {"hourly_auroc": rep})
    if FAILED:
        return res
    res["mimic"]["overall"] = full_set(D, W, B, verify=2)
    res["mimic"]["by_anchor_year_group"] = {str(g): ews_news2(subset(D, o.stay_id), o, W, B) for g, o in ot.groupby("anchor_year_group")}
    o = ot[~ot.comfort_before_end.astype(bool)]
    res["mimic"]["comfort_care_excluded"] = ews_news2(subset(D, o.stay_id), o, W, B)
    sofa_t = sofa_event_time(sofa)
    for name, t in {"escalation_0.05": ot.composite_t_esc005, "escalation_0.2": ot.composite_t_esc02,
                    "secondary_vasopressor_start_only": ot.vaso_only_t,
                    "secondary_sofa_rise_2_in_24h": ot.stay_id.map(sofa_t)}.items():
        ov = with_outcome(ot, t)
        res["mimic"][name] = ews_news2({det: evaluate.at_risk(test[det], ov, cfg) for det in DETS}, ov, W, B)
        log.info("MIMIC variant %s done", name)
    res["mimic"]["subgroups"] = {}
    for fam, groups in subgroups(cohort[cohort.stay_id.isin(ot.stay_id)], "first_careunit").items():
        for name, stays in groups.items():
            o = ot[ot.stay_id.isin(stays)]
            res["mimic"]["subgroups"][name] = ews_news2(subset(D, o.stay_id), o, W, B)
    log.info("MIMIC done (%.0f s)", time.time() - t0)
    del test, D, sofa

    # ---------------- eICU
    scores, out, ecoh = eicu_scores(ew, mw, cfg, v1, a.v1_run, a.threads)
    De = {det: evaluate.at_risk(scores[det], out, cfg) for det in DETS}
    log.info("eICU scores ready (%.0f s)", time.time() - t0)
    analyses = {"primary": out, "S1_no_escalation": outcome_no_escalation(out)}
    items = yaml.safe_load(open(a.items))
    keep, _ = dose_charting_hospitals(ew, ecoh, items, a.allow_unfrozen)
    sub = out[out.stay_id.map(ecoh.set_index("stay_id").hospitalid).isin(keep)]
    if len(sub):
        analyses["S2_dose_charting_hospitals"] = sub
    Ds = {k: {det: evaluate.at_risk(scores[det][scores[det].stay_id.isin(o.stay_id)], o, cfg) for det in DETS}
          for k, o in analyses.items()}
    if ev1:
        pts = {det: absolute(boot(own_frame(De, det), [det], W, 0), det) for det in DETS if len(De[det])}
        check_points("eICU", {"absolute": pts}, {det: ev1["detectors"][det]["discrimination"] for det in DETS})
        rep = {"primary": ev1["vs_news2"]}
        if esens:
            rep["S1_no_escalation"] = esens["analyses"]["S1_no_escalation"]["vs_news2"]
            if "S2_dose_charting_hospitals" in esens["analyses"]:
                rep["S2_dose_charting_hospitals"] = esens["analyses"]["S2_dose_charting_hospitals"]["vs_news2"]
        for k, r in rep.items():
            for det in ("supervised_ews", RESID, "mews"):
                if k in Ds and det in r:
                    check_ci200(f"eICU {k} {det} vs NEWS2", compare(Ds[k], "news2", det, W, 200), r[det])
    if FAILED:
        return res
    for k, Dk in Ds.items():
        res["eicu"][k] = full_set(Dk, W, B, verify=1 if k == "primary" else 0)
        log.info("eICU %s done (%.0f s)", k, time.time() - t0)
    res["eicu"]["subgroups"] = {}
    for fam, groups in subgroups(ecoh, "first_careunit").items():
        for name, stays in groups.items():
            o = out[out.stay_id.isin(stays)]
            res["eicu"]["subgroups"][name] = ews_news2(subset(De, o.stay_id), o, W, B)
    log.info("eICU done (%.0f s)", time.time() - t0)
    return res


def to_md(res: dict) -> str:
    L = [f"# Confidence intervals for the manuscript: {res['run']}", "",
         f"Patient bootstrap, {res['resamples']} resamples, seed {res['seed']} (as mon.incremental_ews.boot_diff). "
         "Point = estimate on the full sample; CIs are percentile intervals; differences are paired. "
         "Nothing refitted or re-tuned. Aggregate metrics only.", "",
         f"Checks: {res['checks']}", ""]
    for cohort in ("mimic", "eicu"):
        for name, block in res[cohort].items():
            if isinstance(block, dict) and "absolute" in block:
                L += [f"## {cohort.upper()} {name}", "", "| detector | hourly AUROC | hourly AUPRC | patient AUROC |", "|---|---|---|---|"]
                for det, r in block["absolute"].items():
                    L.append(f"| {det} | " + " | ".join(f"{r[m]['point']} {r[m]['ci95']}" for m in METRICS) + " |")
                L += ["", "| paired difference | rows | hourly AUROC | hourly AUPRC | patient AUROC |", "|---|---|---|---|---|"]
                for k, r in block["paired"].items():
                    L.append(f"| {k} | {r['rows']} | " + " | ".join(f"{r[m]['point']} {r[m]['ci95']}" for m in METRICS) + " |")
                L.append("")
        groups = {k: v for k, v in res[cohort].items() if not (isinstance(v, dict) and "absolute" in v)}
        flat = {}
        for k, v in groups.items():
            if k in ("subgroups", "by_anchor_year_group"):
                flat.update({f"{k}: {g}": x for g, x in v.items()})
            else:
                flat[k] = v
        if flat:
            L += [f"## {cohort.upper()}: EWS minus NEWS2 by population", "",
                  "| population | patients | events | hourly AUROC | hourly AUPRC | patient AUROC |", "|---|---|---|---|---|---|"]
            for k, r in flat.items():
                if "note" in r:
                    L.append(f"| {k} | {r['patients']} | {r['events_in_analysis']} | {r['note']} | | |")
                else:
                    L.append(f"| {k} | {r['patients']} | {r['events_in_analysis']} | " +
                             " | ".join(f"{r[m]['point']} {r[m]['ci95']}" for m in METRICS) + " |")
            L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mimic-work-dir", default=os.path.join(os.environ.get("SCRATCH", "."), "mon-work"))
    ap.add_argument("--eicu-work-dir", default=os.path.join(os.environ.get("SCRATCH", "."), "mon-work-eicu"))
    ap.add_argument("--config", default="config/mon/monitor.yaml")
    ap.add_argument("--items", default="config/mon/items_eicu.yaml")
    ap.add_argument("--run", default="ci_extras_v1")
    ap.add_argument("--v1-run", default="mon_nonllm_v1")
    ap.add_argument("--extras-run", default="manuscript_extras_v1")
    ap.add_argument("--eicu-run", default="mon_eicu_v1")
    ap.add_argument("--eicu-sens-run", default="mon_eicu_sens_v1")
    ap.add_argument("--bootstrap", type=int, default=0, help="0 = config resamples (2000)")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--allow-unfrozen", action="store_true", help="synthetic tests only")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not a.allow_unfrozen:
        check_frozen()
    t0 = time.time()
    res = run(a)
    res["checks"] = {"failed": FAILED, "all_pass": not FAILED}
    resd = Path(a.mimic_work_dir) / "results" / a.run
    resd.mkdir(parents=True, exist_ok=True)
    os.chmod(resd, 0o700)
    (resd / "results.json").write_text(json.dumps(res, indent=1, default=str))
    (resd / "results.md").write_text(to_md(res))
    log.info("written to %s (%.0f s); checks %s", resd, time.time() - t0, "PASS" if not FAILED else f"FAIL {FAILED}")
    sys.exit(0 if not FAILED else 1)


if __name__ == "__main__":
    main()
