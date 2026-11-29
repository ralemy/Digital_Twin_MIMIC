"""Evaluation of detectors (plan, section 7).

A detector is a frame of hourly scores (stay_id, T, score), where T is the
decision time. An alert fires at T when score >= threshold and no alert fired
for that stay in the previous `refractory_h` hours.

Patients are evaluated from T = at_risk_start_h to their censor time (the
first event, or the end of monitoring), with T < event time. Patients whose
first event falls in the first hour (first_hour_event) are excluded from the
event analyses.

Thresholds for a matched budget (alerts per patient-day) are chosen on the
tune split and applied unchanged to the test split.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def at_risk(scores: pd.DataFrame, out: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Scores restricted to at-risk decision times, joined with the outcome fields."""
    o = out.set_index("stay_id")
    d = scores.join(o[["composite_t", "censor_h", "first_hour_event"]], on="stay_id", how="inner")
    keep = (d["T"] >= cfg["at_risk_start_h"]) & (d["T"] <= d.censor_h) & \
           ~(d.composite_t.notna() & (d["T"] >= d.composite_t)) & ~d.first_hour_event
    return d[keep].sort_values(["stay_id", "T"]).reset_index(drop=True)


def alert_times(d: pd.DataFrame, col: str, thr: float, refractory: float) -> pd.DataFrame:
    """Rows of d where an alert fires (with the refractory rule)."""
    cand = d.loc[d[col].to_numpy() >= thr, ["stay_id", "T"]]
    if cand.empty:
        return cand
    stay, T = cand.stay_id.to_numpy(), cand["T"].to_numpy(dtype=float)
    keep = np.zeros(len(cand), bool)
    last_s, last_t = None, -np.inf
    for i in range(len(cand)):
        if stay[i] != last_s:
            last_s, last_t = stay[i], -np.inf
        if T[i] - last_t >= refractory:
            keep[i] = True
            last_t = T[i]
    return cand[keep]


def patient_days(d: pd.DataFrame) -> pd.Series:
    """Monitored days per stay: the number of at-risk decision hours / 24."""
    return d.groupby("stay_id").size() / 24.0


def per_patient(d: pd.DataFrame, col: str, thr: float, out: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Per stay: days, n_alerts, n_alerts_tp, event, detected, lead_window, lead_24."""
    ev = cfg["evaluation"]
    W, L, R = ev["event_window_h"], ev["lead_lookback_h"], ev["refractory_h"]
    days = patient_days(d)
    o = out.set_index("stay_id").loc[days.index]
    a = alert_times(d, col, thr, R).join(o.composite_t, on="stay_id")
    a["tp"] = a.composite_t.notna() & (a.composite_t - a["T"] <= W) & (a.composite_t > a["T"])
    a["in_w"] = a.tp
    a["in_L"] = a.composite_t.notna() & (a.composite_t - a["T"] <= L) & (a.composite_t > a["T"])
    g = a.groupby("stay_id")
    pp = pd.DataFrame({"days": days})
    pp["n_alerts"] = g.size().reindex(pp.index).fillna(0)
    pp["n_alerts_tp"] = g.tp.sum().reindex(pp.index).fillna(0)
    pp["event"] = o.composite_t.notna().to_numpy()
    pp["detected"] = g.in_w.any().reindex(pp.index).fillna(False).astype(bool) & pp.event
    first_w = a[a.in_w].groupby("stay_id")["T"].min()
    first_L = a[a.in_L].groupby("stay_id")["T"].min()
    pp["lead_window"] = (o.composite_t - first_w.reindex(pp.index)).where(pp.detected)
    pp["lead_24"] = (o.composite_t - first_L.reindex(pp.index)).where(pp.detected)
    return pp


def summarize(pp: pd.DataFrame) -> dict:
    ev = pp[pp.event]
    n_al = pp.n_alerts.sum()
    nonev = pp[~pp.event]
    lw, l24 = ev.lead_window.dropna(), ev.lead_24.dropna()
    q = lambda s: [round(float(s.quantile(x)), 2) for x in (0.25, 0.5, 0.75)] if len(s) else None
    return {
        "patients": int(len(pp)), "events": int(pp.event.sum()),
        "alerts_per_patient_day": round(float(n_al / pp.days.sum()), 4),
        "sensitivity": round(float(ev.detected.mean()), 4) if len(ev) else None,
        "ppv": round(float(pp.n_alerts_tp.sum() / n_al), 4) if n_al else None,
        "false_alerts_per_day_nonevent": round(float(nonev.n_alerts.sum() / nonev.days.sum()), 4)
        if len(nonev) else None,
        "lead_window_h_q25_q50_q75": q(lw),
        "lead_24h_h_q25_q50_q75": q(l24),
    }


def threshold_for_budget(d: pd.DataFrame, col: str, budget: float, cfg: dict) -> float:
    """Smallest threshold whose alerts per patient-day <= budget (bisection over score quantiles)."""
    R = cfg["evaluation"]["refractory_h"]
    days = patient_days(d).sum()
    vals = np.unique(np.quantile(d[col].dropna(), np.linspace(0, 1, 401)))
    rate = lambda thr: len(alert_times(d, col, thr, R)) / days
    lo, hi = 0, len(vals) - 1
    if rate(vals[hi]) > budget:
        return float(vals[hi]) + 1e-9
    while lo < hi:
        mid = (lo + hi) // 2
        if rate(vals[mid]) <= budget:
            hi = mid
        else:
            lo = mid + 1
    return float(vals[lo])


def discrimination(d: pd.DataFrame, col: str, cfg: dict) -> dict:
    """Patient-level AUROC of the maximum score; hourly AUROC and AUPRC for an event within 6 h."""
    W = cfg["evaluation"]["event_window_h"]
    s = d[col].fillna(d[col].min())
    mx = s.groupby(d.stay_id).max()
    ev = d.groupby("stay_id").composite_t.first().notna()
    lab = (d.composite_t.notna() & (d.composite_t - d["T"] <= W)).to_numpy()
    out = {}
    if ev.nunique() == 2:
        out["patient_auroc_max_score"] = round(float(roc_auc_score(ev, mx.loc[ev.index])), 4)
    if 0 < lab.sum() < len(lab):
        out["hourly_auroc_event_6h"] = round(float(roc_auc_score(lab, s)), 4)
        out["hourly_auprc_event_6h"] = round(float(average_precision_score(lab, s)), 4)
        out["hourly_prevalence"] = round(float(lab.mean()), 5)
    return out


def bootstrap(pps: dict[str, pd.DataFrame], cfg: dict, ref: str | None = None) -> dict:
    """Patient-level bootstrap CIs for sensitivity, alerts/day and PPV, plus paired differences vs ref.

    All frames must share the same index (stays)."""
    B, seed = cfg["evaluation"]["bootstrap"]["resamples"], cfg["evaluation"]["bootstrap"]["seed"]
    names = list(pps)
    idx = pps[names[0]].index
    n = len(idx)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(n, np.full(n, 1 / n), size=B).astype(np.float32)     # B x n weights
    res, stats = {}, {}
    for k in names:
        p = pps[k].loc[idx]
        ev = p.event.to_numpy(np.float32)
        det = p.detected.to_numpy(np.float32)
        sens = (w @ det) / np.maximum(w @ ev, 1)
        apd = (w @ p.n_alerts.to_numpy(np.float32)) / (w @ p.days.to_numpy(np.float32))
        ppv = (w @ p.n_alerts_tp.to_numpy(np.float32)) / np.maximum(w @ p.n_alerts.to_numpy(np.float32), 1)
        stats[k] = {"sensitivity": sens, "alerts_per_patient_day": apd, "ppv": ppv}
        res[k] = {m: [round(float(np.quantile(v, 0.025)), 4), round(float(np.quantile(v, 0.975)), 4)]
                  for m, v in stats[k].items()}
    if ref and ref in stats:
        for k in names:
            if k == ref:
                continue
            dd = stats[k]["sensitivity"] - stats[ref]["sensitivity"]
            res[k][f"sensitivity_minus_{ref}"] = {
                "ci95": [round(float(np.quantile(dd, 0.025)), 4), round(float(np.quantile(dd, 0.975)), 4)],
                "p_two_sided": round(float(min(1.0, 2 * min((dd <= 0).mean(), (dd >= 0).mean()))), 4)}
    return res
