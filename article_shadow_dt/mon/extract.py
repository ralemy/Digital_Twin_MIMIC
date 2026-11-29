"""Phase 1: hourly extraction for the monitoring study (MIMIC-IV).

Builds, in the private work directory (<work>/cache, mode 700):
- cohort.parquet: one row per stay, with static covariates;
- raw_*.parquet: filtered source rows, so later steps never rescan the CSVs;
- hourly.parquet: one row per (stay_id, hour), for hour = 0..floor(end_h),
  with the core panel, context variables, treatments and support levels.

Hour h covers [intime + h, intime + h + 1). Item definitions are in
config/mon/items_mimic.yaml.

Logs and the summary (<work>/extract/summary.json) hold counts and
missingness shares only. Raw steps are skipped when their parquet file
exists (resumable); delete a file to rebuild it.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yaml

from mon.phase0_counts import VASO_ITEMS, build_cohort, find, ne_rate

log = logging.getLogger("mon.extract")


def ids(xs) -> str:
    return ",".join(str(int(x)) for x in xs)


def numeric_map(cfg: dict) -> pd.DataFrame:
    """itemid -> (var, lo, hi, transform, agg) for numeric chart and lab items."""
    rows = []
    for var, d in cfg["core"].items():
        for it in d["items"]:
            rows.append((d["source"], it, var, *d["range"], "none", d.get("agg", "mean")))
        for it in d.get("f_items", []):
            rows.append((d["source"], it, var, *d["range"], "f_to_c", d.get("agg", "mean")))
    for var, d in cfg["context_chart"].items():
        for it in d["items"]:
            rows.append(("chart", it, var, *d["range"], "fio2" if var == "fio2" else "none", d.get("agg", "mean")))
    for var, d in cfg["context_lab"].items():
        for it in d["items"]:
            rows.append(("lab", it, var, *d["range"], "none", d.get("agg", "mean")))
    return pd.DataFrame(rows, columns=["source", "itemid", "var", "lo", "hi", "transform", "agg"])


def copy_once(con, name: str, sql: str, cache: Path) -> Path:
    path = cache / f"raw_{name}.parquet"
    if path.exists():
        log.info("raw_%s: reusing", name)
        return path
    t0 = time.time()
    tmp = path.with_suffix(".tmp.parquet")
    con.execute(f"COPY ({sql}) TO '{tmp}' (FORMAT PARQUET)")
    tmp.rename(path)
    n = con.execute(f"SELECT count(*) FROM '{path}'").fetchone()[0]
    log.info("raw_%s: %d rows in %.0f s", name, n, time.time() - t0)
    return path


def extract_raw(con, mimic: Path, cfg: dict, nmap: pd.DataFrame, cache: Path) -> dict[str, Path]:
    ce, le = find(mimic, "icu", "chartevents"), find(mimic, "hosp", "labevents")
    ie, oe, pe = find(mimic, "icu", "inputevents"), find(mimic, "icu", "outputevents"), find(mimic, "icu", "procedureevents")
    chart_num = nmap[nmap.source == "chart"].itemid.tolist() + cfg["weight_items"]
    chart_txt = [i for v in cfg["chart_text"].values() for i in v]
    lab = nmap[nmap.source == "lab"].itemid.tolist()
    infus = list(VASO_ITEMS) + [i for v in cfg["sedation"].values() for i in v] + \
        [i for v in cfg["fluids"].values() for i in v]
    urine = cfg["urine_items"] + cfg["urine_negative_items"]
    procs = [i for v in cfg["procedures"].values() for i in v]
    th = "date_diff('second', c.intime, {t}) / 3600.0"
    win = "BETWEEN -24 AND c.end_h + 1"
    p = {}
    p["chart_num"] = copy_once(con, "chart_num", f"""
        SELECT c.stay_id, e.itemid, {th.format(t='e.charttime')} AS t_h, e.valuenum AS v
        FROM read_csv_auto('{ce}', types={{'value': 'VARCHAR'}}) e JOIN coh c USING (stay_id)
        WHERE e.itemid IN ({ids(chart_num)}) AND e.valuenum IS NOT NULL
          AND {th.format(t='e.charttime')} {win}""", cache)
    p["chart_txt"] = copy_once(con, "chart_txt", f"""
        SELECT c.stay_id, e.itemid, {th.format(t='e.charttime')} AS t_h, e.value AS txt
        FROM read_csv_auto('{ce}', types={{'value': 'VARCHAR'}}) e JOIN coh c USING (stay_id)
        WHERE e.itemid IN ({ids(chart_txt)}) AND {th.format(t='e.charttime')} {win}""", cache)
    p["lab"] = copy_once(con, "lab", f"""
        SELECT c.stay_id, e.itemid, {th.format(t='e.charttime')} AS t_h, e.valuenum AS v
        FROM read_csv_auto('{le}', types={{'value': 'VARCHAR', 'comments': 'VARCHAR'}}) e
        JOIN coh c ON e.subject_id = c.subject_id
        WHERE e.itemid IN ({ids(lab)}) AND e.valuenum IS NOT NULL
          AND {th.format(t='e.charttime')} {win}""", cache)
    p["input"] = copy_once(con, "input", f"""
        SELECT c.stay_id, e.itemid, e.rate, e.rateuom, e.amount, e.amountuom, e.patientweight,
               {th.format(t='e.starttime')} AS s_h, {th.format(t='e.endtime')} AS e_h
        FROM read_csv_auto('{ie}') e JOIN coh c USING (stay_id)
        WHERE e.itemid IN ({ids(infus)}) AND {th.format(t='e.endtime')} > -24
          AND {th.format(t='e.starttime')} < c.end_h + 1""", cache)
    p["output"] = copy_once(con, "output", f"""
        SELECT c.stay_id, e.itemid, {th.format(t='e.charttime')} AS t_h, e.value AS v
        FROM read_csv_auto('{oe}') e JOIN coh c USING (stay_id)
        WHERE e.itemid IN ({ids(urine)}) AND {th.format(t='e.charttime')} {win}""", cache)
    p["proc"] = copy_once(con, "proc", f"""
        SELECT c.stay_id, e.itemid, {th.format(t='e.starttime')} AS s_h, {th.format(t='e.endtime')} AS e_h
        FROM read_csv_auto('{pe}') e JOIN coh c USING (stay_id)
        WHERE e.itemid IN ({ids(procs)})""", cache)
    return p


def hourly_numeric(con, p: dict, nmap: pd.DataFrame) -> pd.DataFrame:
    con.register("nmap", nmap)
    df = con.sql(f"""
        WITH r AS (
          SELECT stay_id, itemid, t_h, v FROM '{p["chart_num"]}'
          UNION ALL SELECT stay_id, itemid, t_h, v FROM '{p["lab"]}'),
        x AS (
          SELECT r.stay_id, CAST(floor(r.t_h) AS INTEGER) AS h, m.var, m.agg,
                 CASE m.transform WHEN 'f_to_c' THEN (r.v - 32) * 5.0 / 9.0
                                  WHEN 'fio2' THEN CASE WHEN r.v <= 1 THEN r.v * 100 ELSE r.v END
                                  ELSE r.v END AS x, m.lo, m.hi
          FROM r JOIN nmap m USING (itemid))
        SELECT stay_id, h, var,
               CASE any_value(agg) WHEN 'max' THEN max(x) WHEN 'min' THEN min(x) ELSE avg(x) END AS val
        FROM x WHERE x BETWEEN lo AND hi
        GROUP BY stay_id, h, var""")
    wide = con.sql("PIVOT df ON var USING first(val) GROUP BY stay_id, h").df()
    return wide.set_index(["stay_id", "h"])


def hourly_text(p: dict, cfg: dict) -> tuple[pd.DataFrame, pd.Series, dict]:
    t = pd.read_parquet(p["chart_txt"]).dropna(subset=["txt"])
    t["h"] = np.floor(t.t_h).astype(int)
    dev = t[t.itemid.isin(cfg["chart_text"]["o2_device"])]
    level_of = {s.lower(): lvl for lvl, ss in cfg["o2_device_levels"].items() for s in ss}
    rank = {"invasive": 4, "niv": 3, "hfnc": 2, "o2": 1, "none": 0}
    dev = dev.assign(level=dev.txt.str.strip().str.lower().map(level_of).fillna("o2"))
    dev["rank"] = dev.level.map(rank)
    support = dev.groupby(["stay_id", "h"])["rank"].max().rename("o2_support")   # 0 none .. 4 invasive
    device_counts = dev.txt.str.strip().value_counts().head(40).to_dict()
    cs = t[t.itemid.isin(cfg["chart_text"]["code_status"])]
    comfort_h = cs[cs.txt.str.contains("comfort", case=False)].groupby("stay_id").t_h.min().rename("comfort_h")
    return support.to_frame(), comfort_h, {k: int(v) for k, v in device_counts.items()}


def expand_hours(df: pd.DataFrame, end: pd.Series) -> pd.DataFrame:
    """One row per (input row, hour bin it overlaps), with the overlap in hours."""
    d = df[(df.e_h > df.s_h)].copy()
    d["h0"] = np.floor(d.s_h.clip(lower=0)).astype(int)
    d["h1"] = np.floor(np.minimum(d.e_h, d.stay_id.map(end) + 1) - 1e-9).astype(int)
    d = d[d.h1 >= d.h0]
    rep = (d.h1 - d.h0 + 1).to_numpy()
    out = d.loc[d.index.repeat(rep)].copy()
    starts = np.repeat(np.cumsum(rep) - rep, rep)                 # offset of each row's block
    out["h"] = out.h0.to_numpy() + (np.arange(rep.sum()) - starts)
    out["ov"] = (np.minimum(out.e_h, out.h + 1) - np.maximum(out.s_h, out.h)).clip(lower=0)
    return out


def hourly_treatments(p: dict, cfg: dict, end: pd.Series) -> pd.DataFrame:
    inp = pd.read_parquet(p["input"])
    parts = []
    # Vasopressors: time-weighted mean NE-equivalent dose in the hour.
    v = inp[inp.itemid.isin(list(VASO_ITEMS)) & inp.rate.notna() & (inp.rate > 0)].copy()
    v["ne_eq"], _ = ne_rate(v)
    ve = expand_hours(v, end)
    ve["dose_h"] = np.nan_to_num(ve.ne_eq) * ve.ov
    parts.append(ve.groupby(["stay_id", "h"]).dose_h.sum().rename("ne_eq_dose"))
    # Sedation: any running infusion of the group in the hour.
    for grp, items in cfg["sedation"].items():
        s = inp[inp.itemid.isin(items) & inp.rate.notna() & (inp.rate > 0)]
        se = expand_hours(s, end)
        parts.append(se.groupby(["stay_id", "h"]).size().gt(0).astype("int8").rename(f"sed_{grp}"))
    # Fluids: volume (mL) allocated in proportion to overlap.
    for grp, items in cfg["fluids"].items():
        f = inp[inp.itemid.isin(items) & inp.amount.notna() & (inp.amount > 0)].copy()
        f["e_h"] = np.maximum(f.e_h, f.s_h + 1 / 60)        # boluses with end == start
        fe = expand_hours(f, end)
        fe["ml"] = fe.amount * fe.ov / (fe.e_h - fe.s_h)
        parts.append(fe.groupby(["stay_id", "h"]).ml.sum().rename(f"fluid_{grp}_ml"))
    # Procedures: running in the hour.
    pr = pd.read_parquet(p["proc"])
    for grp, items in cfg["procedures"].items():
        pe = expand_hours(pr[pr.itemid.isin(items)], end)
        parts.append(pe.groupby(["stay_id", "h"]).size().gt(0).astype("int8").rename(f"proc_{grp}"))
    # Urine output (mL in the hour); irrigant in is subtracted.
    o = pd.read_parquet(p["output"])
    o["v"] = np.where(o.itemid.isin(cfg["urine_negative_items"]), -o.v, o.v)
    o["h"] = np.floor(o.t_h).astype(int)
    parts.append(o.groupby(["stay_id", "h"]).v.sum().rename("urine_ml"))
    return pd.concat(parts, axis=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mimic-dir", default=os.environ.get("DT_MIMIC_DIR"))
    ap.add_argument("--work-dir", default=os.path.join(os.environ.get("SCRATCH", "."), "mon-work"))
    ap.add_argument("--items", default="config/mon/items_mimic.yaml")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--memory-gb", type=int, default=12)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = yaml.safe_load(open(a.items))
    mimic, work = Path(a.mimic_dir), Path(a.work_dir)
    cache, outd = work / "cache", work / "extract"
    for d in (work, cache, outd):
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o700)
    tmp = os.environ.get("SLURM_TMPDIR", str(work / "duckdb_tmp"))
    con = duckdb.connect(config={"threads": a.threads, "memory_limit": f"{a.memory_gb}GB", "temp_directory": tmp})
    t0 = time.time()

    cohort, funnel = build_cohort(con, mimic)
    pat, adm, icu = find(mimic, "hosp", "patients"), find(mimic, "hosp", "admissions"), find(mimic, "icu", "icustays")
    static = con.execute(f"""
        SELECT i.stay_id, i.first_careunit, p.gender, a.admission_type
        FROM read_csv_auto('{icu}') i JOIN read_csv_auto('{pat}') p USING (subject_id)
        JOIN read_csv_auto('{adm}') a USING (hadm_id)""").df()
    cohort = cohort.merge(static, on="stay_id", how="left")
    con.register("coh", cohort[["stay_id", "subject_id", "hadm_id", "intime", "end_h"]])
    log.info("cohort: %d stays", len(cohort))

    nmap = numeric_map(cfg)
    p = extract_raw(con, mimic, cfg, nmap, cache)

    # weight: first admission weight, else first daily weight
    w = pd.read_parquet(p["chart_num"], filters=[("itemid", "in", cfg["weight_items"])])
    w = w[w.v.between(20, 300)]
    w = w.assign(pri=(w.itemid != cfg["weight_items"][0]).astype(int)).sort_values(["stay_id", "pri", "t_h"])
    cohort["weight_kg"] = cohort.stay_id.map(w.groupby("stay_id").v.first())

    t1 = time.time()
    num = hourly_numeric(con, p, nmap)
    sup, comfort_h, device_counts = hourly_text(p, cfg)
    end = cohort.set_index("stay_id").end_h
    trt = hourly_treatments(p, cfg, end)
    log.info("hourly tables built in %.0f s", time.time() - t1)

    grid = pd.DataFrame({"stay_id": np.repeat(cohort.stay_id.to_numpy(), np.floor(cohort.end_h).astype(int) + 1)})
    grid["h"] = grid.groupby("stay_id").cumcount()
    hourly = grid.set_index(["stay_id", "h"]).join(num).join(sup).join(trt)
    for c in [c for c in hourly.columns if c.startswith(("sed_", "proc_"))] + ["ne_eq_dose"]:
        hourly[c] = hourly[c].fillna(0)
    hourly = hourly.reset_index()
    hourly.to_parquet(cache / "hourly.parquet", index=False)
    cohort["comfort_h"] = cohort.stay_id.map(comfort_h)
    cohort.to_parquet(cache / "cohort.parquet", index=False)

    summary = {
        "funnel": funnel,
        "stays": int(len(cohort)),
        "hourly_rows": int(len(hourly)),
        "observed_share_by_column": {c: round(float(hourly[c].notna().mean()), 4)
                                     for c in hourly.columns if c not in ("stay_id", "h")},
        "nonzero_share": {c: round(float((hourly[c] > 0).mean()), 4)
                          for c in hourly.columns if c.startswith(("sed_", "proc_", "ne_eq", "fluid_"))},
        "weight_missing_share": round(float(cohort.weight_kg.isna().mean()), 4),
        "comfort_code_status_stays": int(cohort.comfort_h.notna().sum()),
        "o2_device_value_counts_top40": device_counts,
        "seconds": round(time.time() - t0),
    }
    (outd / "summary.json").write_text(json.dumps(summary, indent=2))
    log.info("hourly.parquet: %d rows x %d columns; total %.0f s", len(hourly), hourly.shape[1], time.time() - t0)


if __name__ == "__main__":
    main()
