"""Comparator scores (plan, section 6.4), on the same decision times as the
residual detector.

The score at decision time T = b + 1 uses bins <= b. Values are carried
forward within the stay up to config locf_h hours. Missing items score 0, as
NEWS2 and MEWS are scored in practice when an item is not recorded.

- NEWS2: Royal College of Physicians 2017, SpO2 scale 1. Consciousness is
  "not alert" when GCS total < 15. Supplemental O2 means O2 support level >= 1
  or invasive ventilation.
- MEWS: Subbe et al., QJM 2001. AVPU is mapped from GCS: 15 A, 13–14 V, 9–12 P, <= 8 U.
- Threshold and trend rules: config `thresholds` and `trends`.

Limitation: in ventilated, sedated patients a low GCS reflects sedation.
NEWS2 was not designed for the ICU; it is included because clinicians use it
as a reference.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mon.origins import _group_start, last_obs


def _locf(h: pd.DataFrame, col: str, start: np.ndarray, limit: int) -> np.ndarray:
    if col not in h:
        return np.full(len(h), np.nan)
    val, idx = last_obs(h[col].to_numpy(dtype=float), start)
    age = np.arange(len(h)) - idx
    return np.where((idx >= 0) & (age < limit), val, np.nan)


def _band(x, edges, points, missing=0):
    """Score x by bands: edges are upper bounds (inclusive); points has len(edges) + 1."""
    out = np.full(len(x), points[-1], dtype=float)
    for e, p in reversed(list(zip(edges, points[:-1]))):
        out = np.where(x <= e, p, out)
    return np.where(np.isnan(x), missing, out)


def comparator_scores(hourly: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    h = hourly.sort_values(["stay_id", "h"]).reset_index(drop=True)
    start = _group_start(h.stay_id.to_numpy())
    L = cfg["locf_h"]
    rr = _locf(h, "resp_rate", start, L["vitals"])
    spo2 = _locf(h, "spo2", start, L["vitals"])
    sbp = _locf(h, "sbp", start, L["vitals"])
    hr = _locf(h, "heart_rate", start, L["vitals"])
    temp = _locf(h, "temperature", start, L["vitals"])
    mapv = _locf(h, "map", start, L["vitals"])
    lac = _locf(h, "lactate", start, L["lactate"])
    gcs = sum(_locf(h, c, start, L["gcs"]) for c in ("gcs_eye", "gcs_verbal", "gcs_motor"))
    o2 = _locf(h, "o2_support", start, L["gcs"])
    vent = h["proc_invasive_vent"].to_numpy(dtype=float) if "proc_invasive_vent" in h else np.zeros(len(h))
    on_o2 = (np.nan_to_num(o2) >= 1) | (vent > 0)

    news2 = (_band(rr, [8, 11, 20, 24], [3, 1, 0, 2, 3])
             + _band(spo2, [91, 93, 95], [3, 2, 1, 0])
             + 2 * on_o2
             + _band(sbp, [90, 100, 110, 219], [3, 2, 1, 0, 3])
             + _band(hr, [40, 50, 90, 110, 130], [3, 1, 0, 1, 2, 3])
             + np.where(np.isnan(gcs), 0, np.where(gcs < 15, 3, 0))
             + _band(temp, [35.0, 36.0, 38.0, 39.0], [3, 1, 0, 1, 2]))
    avpu = np.where(np.isnan(gcs), 0, np.select([gcs >= 15, gcs >= 13, gcs >= 9], [0, 1, 2], 3))
    mews = (_band(sbp, [70, 80, 100, 199], [3, 2, 1, 0, 2])
            + _band(hr, [40, 50, 100, 110, 129], [2, 1, 0, 1, 2, 3])
            + _band(rr, [8, 14, 20, 29], [2, 0, 1, 2, 3])
            + _band(temp, [34.9, 38.4], [2, 0, 2])
            + avpu)

    th = cfg["thresholds"]
    thr = ((mapv < th["map_lt"]).astype(int) + (spo2 < th["spo2_lt"]) + (hr > th["hr_gt"]) + (hr < th["hr_lt"])
           + (rr > th["rr_gt"]) + (lac > th["lactate_gt"][0]) + (lac > th["lactate_gt"][1]))

    tr = cfg["trends"]
    stay = h.stay_id.to_numpy()
    def back(x, k):
        out = np.full(len(x), np.nan)
        same = stay[k:] == stay[:-k]
        out[k:] = np.where(same, x[:-k], np.nan)
        return out
    map3, rr3 = back(mapv, 3), back(rr, 3)
    with np.errstate(invalid="ignore", divide="ignore"):
        map_fall = (map3 - mapv) / map3 * 100 >= tr["map_fall_pct"]
    rr_rise = (rr - rr3) >= tr["rr_rise"]
    # lactate rise: the latest value vs the one before it, both within the LOCF limit
    lx = h["lactate"].to_numpy(dtype=float) if "lactate" in h else np.full(len(h), np.nan)
    lval, lidx = last_obs(lx, start)
    prev_idx = np.where(lidx > 0, lidx - 1, -1)
    pval, pidx = last_obs(lx, start)
    pv = np.where((prev_idx >= start), pval[np.maximum(prev_idx, 0)], np.nan)
    pi = np.where((prev_idx >= start), pidx[np.maximum(prev_idx, 0)], -1)
    age_prev = np.arange(len(h)) - pi
    lac_rise = (pi >= 0) & (age_prev < L["lactate"]) & ~np.isnan(lac) & ((lac - pv) >= tr["lactate_rise"])
    trend = map_fall.astype(int) + rr_rise + lac_rise

    return pd.DataFrame({"stay_id": stay, "T": h.h.to_numpy() + 1, "news2": news2, "mews": mews,
                         "thresholds": thr.astype(float), "trends": trend.astype(float)})
