"""Phase 4b check: why is the HiRID composite event rate (29%) above MIMIC (20%) and eICU (17%)?

Aggregate-only diagnostics of the three components that differ most (new invasive ventilation,
new RRT, new vasopressor), from the cached extraction (mon/hirid_extract.py) and the raw
airway-code / haemofiltration observations. Uses no model and no score.
Output: <work>/hirid/diagnose.json.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yaml

from mon.phase0_counts import sup


def q(s: pd.Series, qs=(0.1, 0.25, 0.5, 0.75, 0.9)) -> list:
    s = s.dropna()
    return [round(float(x), 2) for x in s.quantile(list(qs))] if len(s) >= 11 else "<11"


def share(b: pd.Series) -> float:
    return round(float(b.mean()), 3) if len(b) else None


def main() -> None:
    ap = argparse.ArgumentParser()
    scr = os.environ.get("SCRATCH", ".")
    ap.add_argument("--raw-dir", default=os.path.join(scr, "mon-work/hirid/raw"))
    ap.add_argument("--ref-dir", default=os.path.join(scr, "mon-work/hirid/ref"))
    ap.add_argument("--work-dir", default=os.path.join(scr, "mon-work-hirid"))
    ap.add_argument("--items", default="config/mon/items_hirid.yaml")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.items))
    work = Path(a.work_dir)
    o = pd.read_parquet(work / "cache/outcomes.parquet").set_index("stay_id")
    h = pd.read_parquet(work / "cache/hourly.parquet",
                        columns=["stay_id", "h", "proc_invasive_vent", "proc_niv", "proc_rrt", "ne_eq_dose", "o2_flow"])
    coh = pd.read_parquet(work / "cache/cohort.parquet")[["stay_id", "intime"]]
    vr = pd.read_parquet(work / "cache/vaso_intervals.parquet")
    con = duckdb.connect(config={"threads": a.threads, "memory_limit": "24GB"})
    files = sorted(str(p) for p in Path(a.raw_dir).rglob("*.parquet") if "observation" in str(p))
    con.register("coh", coh)
    raw = con.execute(f"""
        SELECT c.stay_id, o.variableid, o.value, epoch(o.datetime - c.intime) / 3600.0 AS t_h
        FROM read_parquet({files!r}) o JOIN coh c ON o.patientid = c.stay_id
        WHERE o.variableid IN ({cfg['airway_variable']}, {cfg['rrt_variable']}) AND (o.status & 2) = 0""").df()
    res = {"stays": sup(len(o))}

    # --- ventilation: what precedes a "new" ventilation start? ---
    air = raw[raw.variableid == cfg["airway_variable"]]
    ev = o.t_vent_new.dropna()
    hv = h.set_index(["stay_id", "h"])
    airg = {k: g for k, g in air.groupby("stay_id")}
    empty_air = air.iloc[:0]
    rows = []
    for sid, t in ev.items():
        g = hv.loc[sid]
        before = g.loc[:t - 1]
        vent_before = before.index[before.proc_invasive_vent > 0]
        a_s = airg.get(sid, empty_air)
        near = a_s[(a_s.t_h >= t - 2) & (a_s.t_h <= t + 2)]
        last = a_s[a_s.t_h <= t].sort_values("t_h").tail(1)
        rows.append({"gap_h": (t - (vent_before.max() + 1)) if len(vent_before) else np.nan,
                     "ever_before": len(vent_before) > 0,
                     "niv_6h_before": bool((before.loc[t - 6:].proc_niv > 0).any()),
                     "o2flow_6h_before": bool(before.loc[t - 6:].o2_flow.notna().any()),
                     "airway_near": sorted(set(near.value.astype(int))) if len(near) else [],
                     "airway_last_age_h": float(t - last.t_h.iloc[0]) if len(last) else np.nan,
                     "airway_last": int(last.value.iloc[0]) if len(last) else -1,
                     "len_h": int((g.loc[t:].proc_invasive_vent.cumprod()).sum())})
    v = pd.DataFrame(rows)
    res["vent_new"] = {
        "n": sup(len(v)), "first_ever_share": share(~v.ever_before), "gap_h_q_if_before": q(v.gap_h),
        "niv_in_6h_before_share": share(v.niv_6h_before), "o2flow_in_6h_before_share": share(v.o2flow_6h_before),
        "airway_code_within_2h_share": share(v.airway_near.map(len) > 0),
        "airway_intubated_or_trach_within_2h_share": share(v.airway_near.map(lambda s: bool({1, 2} & set(s)))),
        "airway_mask_within_2h_share": share(v.airway_near.map(lambda s: bool({3, 4} & set(s)))),
        "last_airway_age_h_q": q(v.airway_last_age_h),
        "last_airway_code": {str(k): sup(x) for k, x in v.airway_last.value_counts().items()},
        "episode_length_h_q": q(v.len_h),
        "episode_le_2h_share": share(v.len_h <= 2), "episode_le_6h_share": share(v.len_h <= 6)}

    # --- RRT: charting pattern ---
    r = raw[raw.variableid == cfg["rrt_variable"]].sort_values(["stay_id", "t_h"])
    ja = r[r.value == 1]
    gaps = ja.groupby("stay_id").t_h.diff()
    pts_ja = ja.stay_id.unique()
    per_day = r.groupby("stay_id").size() / (o.end_h.reindex(r.stay_id.unique()) / 24).clip(lower=1)
    rrt_ev = o.t_rrt_new.dropna()
    ev_len = [int((hv.loc[sid].loc[t:].proc_rrt.cumprod()).sum()) for sid, t in rrt_ev.items()]
    ja_per = ja.groupby("stay_id").size()
    res["rrt"] = {"stays_charted": sup(r.stay_id.nunique()), "stays_with_ja": sup(len(pts_ja)),
                  "records_per_day_q": q(per_day), "gap_between_ja_h_q": q(gaps),
                  "ja_records_per_stay_q": q(ja_per), "stays_with_single_ja": sup(int((ja_per == 1).sum())),
                  "new_events": sup(len(rrt_ev)), "event_episode_length_h_q": q(pd.Series(ev_len, dtype=float)),
                  "events_from_single_ja_stays": sup(int(rrt_ev.index.isin(ja_per[ja_per == 1].index).sum())),
                  "hours_share_on": round(float((h.proc_rrt > 0).mean()), 4)}

    # --- vasopressors: first-ever vs restart, dose at start ---
    vt = o.t_vaso_new.dropna()
    vr = vr.sort_values(["stay_id", "s_h"])
    vrg = {k: g for k, g in vr.groupby("stay_id")}
    rows = []
    for sid, t in vt.items():
        g = vrg[sid]
        prior = g[g.e_h <= t]
        first = g[(g.s_h >= t - 1e-9) & (g.s_h < t + 1)]
        dur = hv.loc[sid].loc[int(t):].ne_eq_dose.gt(0).cumprod().sum()
        rows.append({"ever_before": len(prior) > 0, "gap_h": t - prior.e_h.max() if len(prior) else np.nan,
                     "dose_first_h": float(np.nanmean(first.ne_eq)) if first.ne_eq.notna().any() else np.nan,
                     "drug": g[g.s_h >= t - 1e-9].drug.iloc[0] if len(g[g.s_h >= t - 1e-9]) else "?",
                     "run_h": int(dur)})
    d = pd.DataFrame(rows)
    res["vaso_new"] = {"n": sup(len(d)), "first_ever_share": share(~d.ever_before), "gap_h_q_if_before": q(d.gap_h),
                       "dose_first_hour_q": q(d.dose_first_h), "dose_lt_0.02_share": share(d.dose_first_h < 0.02),
                       "drug": {k: sup(x) for k, x in d.drug.value_counts().items()},
                       "run_h_q": q(d.run_h), "run_le_1h_share": share(d.run_h <= 1),
                       "run_le_2h_share": share(d.run_h <= 2)}
    (work / "hirid/diagnose.json").write_text(json.dumps(res, indent=1, default=str))
    os.chmod(work / "hirid/diagnose.json", 0o600)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
