"""Phase 4b: HiRID circulatory-failure outcome (additional outcome; config/mon/items_hirid.yaml `circ`).

Adds to <work>/cache/outcomes.parquet (written by mon/hirid_extract.py):
- circ_on24: circulatory-failure state at hour 24;
- t_circ_new: first new onset in (24 h, end], hours from admission (window end).
Definition (Hyland et al. 2020): lactate >= 2 mmol/L and (MAP <= 65 mmHg or a vasoactive/inotropic
infusion) in at least 6 of 9 five-minute bins (2/3 of 45 min). "New" = no circulatory-failure state in
the previous 6 h. Aggregate counts only to <work>/hirid/circ_summary.json. No model is scored here.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yaml

from mon.hirid_extract import ids, pharma_intervals
from mon.phase0_counts import LOOKBACK_NEW_H, MAX_H, WARMUP_H, sup


def circ_events(lac: pd.DataFrame, mp: pd.DataFrame, drug: pd.DataFrame, end_h: pd.Series, c: dict) -> pd.DataFrame:
    """lac/mp: (stay_id, k, value) per bin; drug: (stay_id, s_h, e_h) running intervals."""
    per_h = 60 // c["bin_min"]
    lac_hold, map_hold = int(c["lactate_hold_h"] * per_h), int(c["map_hold_min"] // c["bin_min"])
    lb = LOOKBACK_NEW_H * per_h
    lg, mg, dg = (dict(tuple(x.groupby("stay_id"))) for x in (lac, mp, drug))
    out = []
    for sid, end in end_h.items():
        n = int(np.floor(min(end, MAX_H) * per_h)) + 1

        def locf(df, hold):
            v = np.full(n, np.nan)
            if df is None:
                return v
            k = df.k.to_numpy()
            ok = (k >= 0) & (k < n)
            v[k[ok]] = df.value.to_numpy()[ok]
            s = pd.Series(v).ffill(limit=hold)
            return s.to_numpy()

        la, ma = locf(lg.get(sid), lac_hold), locf(mg.get(sid), map_hold)
        on = np.zeros(n + 1)
        d = dg.get(sid)
        if d is not None:
            s = np.clip(np.ceil(d.s_h.to_numpy() * per_h).astype(int), 0, n)
            e = np.clip(np.ceil(d.e_h.to_numpy() * per_h).astype(int), 0, n)
            np.add.at(on, s, 1)
            np.add.at(on, e, -1)
        vaso = np.cumsum(on)[:n] > 0
        cond = (np.nan_to_num(la, nan=-1) >= c["lactate_threshold"]) & \
               ((np.nan_to_num(ma, nan=1e9) <= c["map_threshold"]) | vaso)
        cnt = pd.Series(cond.astype(int)).rolling(c["window_bins"], min_periods=c["window_bins"]).sum().to_numpy()
        state = np.nan_to_num(cnt) >= c["min_bins"]
        prev = pd.Series(state.astype(int)).rolling(lb, min_periods=1).max().shift(1).fillna(0).to_numpy() > 0
        k24 = WARMUP_H * per_h
        idx = np.arange(n)
        m = (idx > k24) & state & ~prev
        out.append({"stay_id": sid, "circ_on24": bool(state[k24]) if k24 < n else False,
                    "t_circ_new": float(idx[np.argmax(m)] / per_h) if m.any() else np.nan,
                    "circ_any_state": bool(state.any())})
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    scr = os.environ.get("SCRATCH", ".")
    ap.add_argument("--raw-dir", default=os.path.join(scr, "mon-work/hirid/raw"))
    ap.add_argument("--work-dir", default=os.path.join(scr, "mon-work-hirid"))
    ap.add_argument("--items", default="config/mon/items_hirid.yaml")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--memory-gb", type=int, default=24)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.items))
    c = cfg["circ"]
    work = Path(a.work_dir)
    t0 = time.time()
    coh = pd.read_parquet(work / "cache/cohort.parquet")
    coh = coh.assign(admissiontime=coh.intime)[["stay_id", "admissiontime", "end_h"]]
    con = duckdb.connect(config={"threads": a.threads, "memory_limit": f"{a.memory_gb}GB",
                                 "temp_directory": os.environ.get("SLURM_TMPDIR", str(work / "duckdb_tmp"))})
    raw = Path(a.raw_dir)
    obs = sorted(str(p) for p in raw.rglob("*.parquet") if "observation" in str(p))
    pha = sorted(str(p) for p in raw.rglob("*.parquet") if "pharma" in str(p))
    con.execute(f"CREATE VIEW obs AS SELECT * FROM read_parquet({obs!r}, union_by_name=true)")
    con.execute(f"CREATE VIEW pha AS SELECT * FROM read_parquet({pha!r}, union_by_name=true)")
    con.register("coh", coh)
    per_h = 60 // c["bin_min"]

    def binned(vars_, agg):
        return con.execute(f"""
            SELECT c.stay_id, CAST(floor(epoch(o.datetime - c.admissiontime) / 3600.0 * {per_h}) AS INTEGER) AS k,
                   {agg}(o.value) AS value
            FROM obs o JOIN coh c ON o.patientid = c.stay_id
            WHERE o.variableid IN ({ids(vars_)}) AND (o.status & 2) = 0 AND o.value IS NOT NULL
              AND o.value BETWEEN {{lo}} AND {{hi}}
              AND epoch(o.datetime - c.admissiontime) / 3600.0 BETWEEN -{c['lactate_hold_h']} AND c.end_h + 1
            GROUP BY ALL""".replace("{lo}", "0.1" if agg == "max" else "20").replace("{hi}", "30" if agg == "max" else "180")).df()

    lac = binned(c["lactate_variables"], "max")
    mp = binned(c["map_variables"], "median")
    # vasoactive infusions running (givendose > 0); first bins before admission are dropped by the index
    dr, dinfo = pharma_intervals(con, cfg, c["vasoactive"], coh)
    dr = dr[dr.givendose > 0][["stay_id", "s_h", "e_h", "drug"]]
    ev = circ_events(lac, mp, dr, coh.set_index("stay_id").end_h, c).set_index("stay_id")

    o = pd.read_parquet(work / "cache/outcomes.parquet").set_index("stay_id")
    for col in ("circ_on24", "t_circ_new"):
        o[col] = ev[col].reindex(o.index)
    o["circ_on24"] = o.circ_on24.fillna(False).astype(bool)
    o.reset_index().to_parquet(work / "cache/outcomes.parquet", index=False)

    after = o.t_circ_new.notna()
    summ = {"stays": sup(len(o)), "circ_any_state_stays": sup(int(ev.circ_any_state.sum())),
            "circ_on24": sup(int(o.circ_on24.sum())), "t_circ_new": sup(int(after.sum())),
            "t_circ_new_share": round(float(after.mean()), 4),
            "t_circ_new_in_(24,25]": sup(int(o.t_circ_new.le(25).sum())),
            "t_circ_new_with_composite_before": sup(int((after & o.composite_t.lt(o.t_circ_new)).sum())),
            "t_circ_new_with_composite_within_6h": sup(int((after & (o.composite_t - o.t_circ_new).abs().le(6)).sum())),
            "lactate_bins": sup(len(lac)), "map_bins": sup(len(mp)), "vasoactive": dinfo,
            "seconds": round(time.time() - t0)}
    (work / "hirid/circ_summary.json").write_text(json.dumps(summ, indent=2, default=str))
    os.chmod(work / "hirid/circ_summary.json", 0o600)
    print(json.dumps(summ, indent=2, default=str))


if __name__ == "__main__":
    main()
