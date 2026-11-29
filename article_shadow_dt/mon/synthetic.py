"""Synthetic cohort for the monitoring smoke test (no real data).

Writes <work>/cache/{cohort,hourly,outcomes}.parquet in the same schema as
mon/extract.py and mon/outcomes.py:
- each patient has their own baseline and noise level, with AR(1) dynamics;
- in patients with an event, the vital signs drift adversely over the 8 h
  before it;
- missingness is realistic (temperature about 4-hourly, lactate sparse).

A working detector must find these drifts; a broken one will not.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from mon.outcomes import assign_splits

DRIFT = {"heart_rate": 25, "resp_rate": 8, "spo2": -4, "map": -15, "sbp": -22, "temperature": 0.8, "lactate": 2.5}


def generate(n: int = 600, seed: int = 0, event_rate: float = 0.25):
    rng = np.random.default_rng(seed)
    base = {"heart_rate": (85, 12, 3), "resp_rate": (18, 4, 1.5), "spo2": (96, 1.5, 0.8), "map": (78, 8, 3),
            "sbp": (118, 12, 5), "temperature": (37.0, 0.4, 0.15), "lactate": (1.5, 0.5, 0.2)}
    obs_p = {"heart_rate": .97, "resp_rate": .95, "spo2": .95, "map": .94, "sbp": .94, "temperature": .25,
             "lactate": .05}
    cohort, hourly, outc = [], [], []
    for sid in range(1, n + 1):
        end = min(336.0, 30 + rng.exponential(50))
        H = int(np.floor(end)) + 1
        ev = rng.random() < event_rate
        e = rng.uniform(26, max(27, end - 0.5)) if ev else np.nan
        noise_mult = rng.lognormal(0, 0.4)
        h = np.arange(H)
        ramp = np.zeros(H) if not ev else np.clip((h - (e - 8)) / 8, 0, None)
        row = {"stay_id": sid, "h": h}
        for v, (mu0, sd0, sn) in base.items():
            mu = mu0 + rng.normal(0, sd0)
            x = np.empty(H)
            x[0] = mu
            for i in range(1, H):
                x[i] = mu + 0.8 * (x[i - 1] - mu) + rng.normal(0, sn * noise_mult)
            x = x + DRIFT[v] * ramp
            p = obs_p[v] * (6 if v == "lactate" and ev else 1)
            x[rng.random(H) > min(p, 0.9 if v == "lactate" else 1)] = np.nan
            row[v] = x
        row["dbp"] = row["map"] - 12
        row["gcs_eye"], row["gcs_verbal"], row["gcs_motor"] = np.full(H, 4.0), np.full(H, 5.0), np.full(H, 6.0)
        row["o2_support"] = np.where(ramp > 0.5, 1.0, 0.0)
        row["ne_eq_dose"] = np.zeros(H)
        row["proc_invasive_vent"] = np.zeros(H)
        row["urine_ml"] = rng.normal(60, 15, H) * (1 - 0.5 * np.clip(ramp, 0, 1))
        hourly.append(pd.DataFrame(row))
        cohort.append({"stay_id": sid, "subject_id": sid, "hadm_id": sid, "age": rng.integers(20, 90),
                       "gender": rng.choice(["M", "F"]), "weight_kg": rng.normal(80, 15),
                       "admission_type": "EW EMER.", "end_h": end, "los_h": end,
                       "anchor_year_group": "2014 - 2016"})
        outc.append({"stay_id": sid, "subject_id": sid, "end_h": end, "composite_t": e,
                     "composite_first": "t_vaso_new" if ev else None})
    o = pd.DataFrame(outc)
    o["censor_h"] = np.minimum(o.end_h, o.composite_t.fillna(np.inf))
    o["first_hour_event"] = o.composite_t.le(25)
    o["comfort_before_end"] = False
    o = o.set_index("stay_id").join(assign_splits(o.set_index("stay_id"), o.composite_t.notna().values)).reset_index()
    return pd.DataFrame(cohort), pd.concat(hourly, ignore_index=True), o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--n", type=int, default=600)
    a = ap.parse_args()
    cache = Path(a.work_dir) / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    os.chmod(a.work_dir, 0o700)
    c, h, o = generate(a.n)
    c.to_parquet(cache / "cohort.parquet", index=False)
    h.to_parquet(cache / "hourly.parquet", index=False)
    o.to_parquet(cache / "outcomes.parquet", index=False)
    print(f"synthetic: {len(c)} stays, {len(h)} hourly rows, {int(o.composite_t.notna().sum())} events")


if __name__ == "__main__":
    main()
