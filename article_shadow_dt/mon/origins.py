"""Origin table: one row per (stay, forecast origin t), holding features from
bins < t and targets for bins t .. t+H-1.

Row convention: the row for hourly bin h is origin t = h + 1. Its features use
bins <= h, and the target at lead l is bin h + l. Rows exist for
t >= first_origin_h, up to the stay's last bin.

Everything is vectorized over the flattened hourly table. It relies on
mon/extract.py's grid, which has a row for every hour 0..floor(end_h) of each
stay, sorted by (stay_id, h).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _group_start(stay: np.ndarray) -> np.ndarray:
    """Index of the first row of each row's stay."""
    new = np.r_[True, stay[1:] != stay[:-1]]
    first = np.flatnonzero(new)
    return np.repeat(first, np.diff(np.r_[first, len(stay)]))


def window_sum(x: np.ndarray, start: np.ndarray, w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sum, count and sum of squares of the observed values in rows [i-w+1, i], within the stay."""
    obs = ~np.isnan(x)
    v = np.where(obs, x, 0.0)
    cs = np.r_[0.0, np.cumsum(v)]
    cq = np.r_[0.0, np.cumsum(v * v)]
    cn = np.r_[0, np.cumsum(obs)]
    i = np.arange(len(x))
    lo = np.maximum(i - w + 1, start)
    return cs[i + 1] - cs[lo], cn[i + 1] - cn[lo], cq[i + 1] - cq[lo]


def last_obs(x: np.ndarray, start: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Last observed value at or before each row (within the stay) and its row index (-1 if none)."""
    i = np.arange(len(x))
    idx = np.where(~np.isnan(x), i, -1)
    idx = np.maximum.accumulate(idx)
    idx = np.where(idx >= start, idx, -1)
    val = np.where(idx >= 0, x[np.maximum(idx, 0)], np.nan)
    return val, idx


def shift_within(x: np.ndarray, stay: np.ndarray, k: int) -> np.ndarray:
    """x[i + k] if row i + k belongs to the same stay, else NaN (k may be negative)."""
    out = np.full(len(x), np.nan)
    n = len(x)
    if k == 0:
        return x.astype(float).copy()
    if k > 0:
        same = stay[k:] == stay[: n - k]
        out[: n - k] = np.where(same, x[k:], np.nan)
    else:
        k = -k
        same = stay[k:] == stay[: n - k]
        out[k:] = np.where(same, x[: n - k], np.nan)
    return out


def build_origin_table(hourly: pd.DataFrame, cohort: pd.DataFrame, cfg: dict,
                       with_targets: bool = True) -> pd.DataFrame:
    hourly = hourly.sort_values(["stay_id", "h"]).reset_index(drop=True)
    stay = hourly.stay_id.to_numpy()
    start = _group_start(stay)
    i = np.arange(len(hourly))
    f = cfg["features"]
    H = cfg["horizon_h"]
    cols: dict[str, np.ndarray] = {"stay_id": stay, "t": hourly.h.to_numpy() + 1}

    for v in cfg["core_vars"]:
        x = hourly[v].to_numpy(dtype=float) if v in hourly else np.full(len(hourly), np.nan)
        last, li = last_obs(x, start)
        cols[f"{v}__last"] = last
        cols[f"{v}__hrs_since"] = np.where(li >= 0, i - li, np.nan)
        for w in f["core_windows"]:
            s, n, q = window_sum(x, start, w)
            with np.errstate(invalid="ignore", divide="ignore"):
                cols[f"{v}__mean{w}"] = np.where(n > 0, s / n, np.nan)
                if w == max(f["core_windows"]):
                    var = np.where(n > 1, (q - s * s / np.maximum(n, 1)) / np.maximum(n - 1, 1), np.nan)
                    cols[f"{v}__std{w}"] = np.sqrt(np.clip(var, 0, None))
                    cols[f"{v}__n{w}"] = n.astype(float)
        cols[f"{v}__delta{f['delta_h']}"] = last - shift_within(last, stay, -f["delta_h"])
        if with_targets:
            for l in range(1, H + 1):
                cols[f"{v}__y{l}"] = shift_within(x, stay, l)

    for v in f["context_numeric"]:
        if v not in hourly:
            continue
        x = hourly[v].to_numpy(dtype=float)
        last, li = last_obs(x, start)
        cols[f"{v}__last"] = last
        cols[f"{v}__hrs_since"] = np.where(li >= 0, i - li, np.nan)
    for v in f["treatments_now"]:
        if v in hourly:
            cols[f"{v}__now"] = hourly[v].to_numpy(dtype=float)
    for v in f["treatments_sum6"]:
        if v in hourly:
            s, _, _ = window_sum(hourly[v].to_numpy(dtype=float), start, 6)
            cols[f"{v}__sum6"] = s

    o = pd.DataFrame(cols)
    st = cohort.set_index("stay_id")
    o["age"] = o.stay_id.map(st.age).astype(float)
    if "gender" in st:
        o["male"] = o.stay_id.map(st.gender.eq("M")).astype(float)
    if "weight_kg" in st:
        o["weight_kg"] = o.stay_id.map(st.weight_kg).astype(float)
    if "admission_type" in st:
        o["emergency"] = o.stay_id.map(st.admission_type.astype(str).str.contains("EMER|URGENT")).astype(float)
    o["hours_in_icu"] = o.t.astype(float)
    o = o[o.t >= cfg["first_origin_h"]].reset_index(drop=True)
    return o


def feature_columns(o: pd.DataFrame) -> list[str]:
    return [c for c in o.columns if c not in ("stay_id", "t") and "__y" not in c]


def target_columns(cfg: dict) -> list[tuple[str, int, str]]:
    return [(v, l, f"{v}__y{l}") for v in cfg["core_vars"] for l in range(1, cfg["horizon_h"] + 1)]
