"""Residual detector (plan, section 6.3).

Calibration (calibration split): for each variable and lead, the conformal
quantile of |u| at each level, where u = (y - yhat) / s and s is either 1
("global") or the patient's recent variability, std over 24 h ("normalized",
floored at the calibration split's 10th percentile).

Scoring: the lead-1 forecast from origin t is for bin t. Its residual is
scored at decision time T = t + 1. For each variable:
- adverse z = direction * u / (hw90 / 1.645);
- a 90% exceedance is an adverse z beyond 1.645, i.e. outside the 90% interval
  on the adverse side;
- a 99% exceedance is an adverse u beyond hw99, or an observed value past
  the variable's extreme limit.

The hourly surprise is s_T = sum over variables of max(0, adverse z - 1.645).
The CUSUM is S_T = max(0, S_{T-1} + s_T - k), per stay.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mon.origins import _group_start, window_sum


def _scale(o: pd.DataFrame, v: str, floor: float | None) -> np.ndarray:
    if floor is None:
        return np.ones(len(o))
    s = o[f"{v}__std24"].to_numpy(dtype=float)
    return np.where(np.isnan(s), floor, np.maximum(s, floor))


def calibrate(o: pd.DataFrame, pred: pd.DataFrame, cfg: dict) -> dict:
    method = cfg["intervals"]["method"]
    cal = {"method": method, "levels": cfg["intervals"]["levels"], "floor": {}, "hw": {}}
    for v in cfg["core_vars"]:
        floor = None
        if method == "normalized":
            st = o[f"{v}__std24"].to_numpy(dtype=float)
            st = st[~np.isnan(st) & (st > 0)]
            floor = float(np.quantile(st, 0.10)) if len(st) else 1.0
        cal["floor"][v] = floor
        s = _scale(o, v, floor)
        cal["hw"][v] = {}
        for l in range(1, cfg["horizon_h"] + 1):
            u = np.abs((o[f"{v}__y{l}"].to_numpy() - pred[f"{v}__p{l}"].to_numpy()) / s)
            u = u[~np.isnan(u)]
            n = len(u)
            cal["hw"][v][str(l)] = {str(q): float(np.quantile(u, min(1.0, np.ceil((n + 1) * q) / n))) if n else np.nan
                               for q in cal["levels"]}
    return cal


def coverage(o: pd.DataFrame, pred: pd.DataFrame, cal: dict, cfg: dict) -> dict:
    """Empirical two-sided coverage per variable and lead (aggregate)."""
    out = {}
    for v in cfg["core_vars"]:
        s = _scale(o, v, cal["floor"][v])
        out[v] = {}
        for l in range(1, cfg["horizon_h"] + 1):
            u = np.abs((o[f"{v}__y{l}"].to_numpy() - pred[f"{v}__p{l}"].to_numpy()) / s)
            m = ~np.isnan(u)
            out[v][str(l)] = {q: round(float((u[m] <= cal["hw"][v][str(l)][q]).mean()), 4) if m.any() else None
                         for q in cal["hw"][v][str(l)]}
    return out


def hourly_scores(o: pd.DataFrame, pred: pd.DataFrame, cal: dict, cfg: dict, lead: int = 1) -> pd.DataFrame:
    """Per (stay_id, T): n90, n99, surprise s, max adverse z. Rows align with o (pred must align too).

    lead L compares bin t + L - 1 with the forecast made for it at origin t
    (L hours earlier); it is scored at decision time T = t + L. Lead 1 is the
    original definition. Longer leads let a slow drift accumulate instead of
    being tracked by the forecaster.
    """
    n90 = np.zeros(len(o))
    n99 = np.zeros(len(o))
    surprise = np.zeros(len(o))
    maxz = np.full(len(o), -np.inf)
    L = str(lead)
    for v in cfg["core_vars"]:
        adv = cfg["adverse"][v]
        hw90, hw99 = cal["hw"][v][L]["0.9"], cal["hw"][v][L]["0.99"]
        y = o[f"{v}__y{lead}"].to_numpy()
        u = (y - pred[f"{v}__p{lead}"].to_numpy()) / _scale(o, v, cal["floor"][v])
        d = adv["direction"]
        au = u if d == "high" else (-u if d == "low" else np.abs(u))
        z = au / (hw90 / 1.645)
        ok = ~np.isnan(z)
        e90 = ok & (z > 1.645)
        e99 = ok & (au > hw99)
        if "extreme_low" in adv:
            e99 |= ~np.isnan(y) & (y < adv["extreme_low"])
        if "extreme_high" in adv:
            e99 |= ~np.isnan(y) & (y > adv["extreme_high"])
        n90 += e90
        n99 += e99
        surprise += np.where(ok, np.maximum(0, z - 1.645), 0)
        maxz = np.where(ok, np.maximum(maxz, z), maxz)
    return pd.DataFrame({"stay_id": o.stay_id.to_numpy(), "T": o.t.to_numpy() + lead,
                         "n90": n90, "n99": n99, "surprise": surprise,
                         "maxz": np.where(np.isinf(maxz), np.nan, maxz)})


def capped_lead_scores(o: pd.DataFrame, pred: pd.DataFrame, cal: dict, cfg: dict, lead: int) -> pd.DataFrame:
    """Lead-L scores, falling back to the longest available lead (T - first_origin_h)
    early in the stay, so that every detector covers the same decision times."""
    parts = []
    for l in range(1, lead + 1):
        s = hourly_scores(o, pred, cal, cfg, l)
        s["lead"] = l
        parts.append(s)
    df = pd.concat(parts, ignore_index=True).sort_values(["stay_id", "T", "lead"])
    return df.drop_duplicates(["stay_id", "T"], keep="last").drop(columns="lead").reset_index(drop=True)


def multi_lead_scores(o: pd.DataFrame, pred: pd.DataFrame, cal: dict, cfg: dict) -> pd.DataFrame:
    """Each new observation scored against every forecast made for it (leads 1..H).

    Counts and surprise are summed, and max z is taken, by (stay_id, T)."""
    parts = [hourly_scores(o, pred, cal, cfg, lead) for lead in range(1, cfg["horizon_h"] + 1)]
    df = pd.concat(parts, ignore_index=True)
    g = df.groupby(["stay_id", "T"], sort=True)
    return pd.concat([g[["n90", "n99", "surprise"]].sum(), g.maxz.max()], axis=1).reset_index()


def cusum(sc: pd.DataFrame, k: float) -> np.ndarray:
    """Per-stay CUSUM of the surprise; sc must be sorted by (stay_id, T)."""
    s = sc.surprise.to_numpy()
    stay = sc.stay_id.to_numpy()
    out = np.empty(len(s))
    acc = 0.0
    prev = None
    for i in range(len(s)):
        if stay[i] != prev:
            acc, prev = 0.0, stay[i]
        acc = max(0.0, acc + s[i] - k)
        out[i] = acc
    return out


def tiers(sc: pd.DataFrame, cfg: dict, cusum_col: str, cusum_thr: float) -> np.ndarray:
    """Tier per row: 0 none, 1 warning, 2 error, 3 alert (rules in config residual.tiers)."""
    r = cfg["residual"]
    t = r["tiers"]
    start = _group_start(sc.stay_id.to_numpy())
    w = r["window_h"]
    e90w, _, _ = window_sum(sc.n90.to_numpy(dtype=float), start, w)
    e99w, _, _ = window_sum(sc.n99.to_numpy(dtype=float), start, w)
    level = np.zeros(len(sc), dtype=int)
    level[e90w >= t["warning"]["exc90_in_window"]] = 1
    err = (e90w >= t["error"]["exc90_in_window"]) | (sc.n90.to_numpy() >= t["error"]["vars90_same_hour"]) | \
          (e99w >= t["error"]["exc99_in_window"])
    level[err] = 2
    alert = (e99w >= t["alert"]["exc99_in_window"]) | (sc[cusum_col].to_numpy() >= cusum_thr)
    level[alert] = 3
    return level
