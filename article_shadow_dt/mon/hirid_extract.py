"""Phase 4b: HiRID 1.1.1 extraction into the MIMIC monitoring schema (plan decision log, 2026-11-28).

Writes, in a separate private work directory (default $SCRATCH/mon-work-hirid, mode 700):
- cache/cohort.parquet, cache/hourly.parquet: the same columns as mon/extract.py and
  mon/eicu_extract.py, so mon/origins.py, mon/comparators.py and the frozen models apply unchanged;
- cache/outcomes.parquet: the same composite outcome as mon/outcomes.py, through the same event
  functions (mon.phase0_counts.vaso_events / interval_events). Every stay is split "external".
- hirid/summary.json: aggregate counts and observed shares only (counts 1-10 suppressed).

Mapping: config/mon/items_hirid.yaml (from mon/hirid_explore.py). Differences from MIMIC:
- no discharge time: the stay ends at the last charted heart rate / SpO2 / MAP;
- no death time: an ICU death (discharge_status = dead) is placed at the end of the stay,
  as eICU unit deaths are;
- infusions are records of the dose given since the previous record of the same infusion,
  so a record's rate = givendose / elapsed time (at most max_hold_h back);
- invasive ventilation from the ventilator mode (charted every few minutes) and the airway code;
- RRT from the "Haemofiltration" yes/no observation; no diagnoses, so no ESRD exclusion;
- crystalloids and colloids from cumulative observations (hourly increase);
- no admission type: a surgical APACHE group stands in for an elective admission;
- one unit, no year information (dates are shifted), no comfort-care field.

No outcome is scored against any model here. Scoring waits for the mon-freeze-ext-v2 tag.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yaml

from mon.eicu_extract import PSEUDO_ITEM, hours_to_intervals, vent_intervals
from mon.extract import expand_hours
from mon.outcomes import AT_RISK_START_H, PRIMARY_X
from mon.phase0_counts import (DEATH_GRACE_H, DISSERTATION_DRUGS, ESCALATION_X, MAX_H, MIN_LOS_H, RRT_ITEMS,
                               VENT_INVASIVE, WARMUP_H, interval_events, sup, vaso_events)

log = logging.getLogger("mon.hirid_extract")

NE_EQ = {"norepinephrine": 1.0, "epinephrine": 1.0, "vasopressin": 2.5}   # per ug/kg/min; vasopressin per U/min
HOUR = "CAST(floor(epoch(o.datetime - c.admissiontime) / 3600.0) AS INTEGER)"


def ids(xs) -> str:
    return ",".join(str(int(x)) for x in xs)


def build_cohort(con, cfg: dict, limit: int) -> tuple[pd.DataFrame, dict]:
    gen = con.execute("SELECT patientid, admissiontime, sex, age, discharge_status FROM gen").df()
    funnel = {"icu_stays": len(gen)}
    gen = gen[gen.age >= 18]
    funnel["adult"] = len(gen)
    con.register("gen_ad", gen)
    span = con.execute(f"""
        SELECT o.patientid, epoch(max(o.datetime) - any_value(g.admissiontime)) / 3600.0 AS los_h
        FROM obs o JOIN gen_ad g USING (patientid)
        WHERE o.variableid IN ({ids(cfg['los_variables'])}) AND (o.status & 2) = 0
        GROUP BY o.patientid""").df()
    df = gen.merge(span, on="patientid")
    funnel["with_vitals"] = len(df)
    df = df[df.los_h >= MIN_LOS_H].copy()
    funnel[f"los_ge_{MIN_LOS_H}h"] = len(df)
    if limit:
        df = df.sort_values("patientid").sample(n=min(limit, len(df)), random_state=0)
        funnel["test_subset"] = len(df)
    df = df.rename(columns={"patientid": "stay_id"})
    df["subject_id"] = df.stay_id
    df["hadm_id"] = df.stay_id
    df["gender"] = df.sex.where(df.sex.isin(["M", "F"]))
    df["end_h"] = np.minimum(df.los_h, MAX_H)
    df["death_h"] = np.where(df.discharge_status.eq("dead"), df.los_h, np.nan)
    df["first_careunit"] = "HiRID ICU"
    df["hospitalid"] = 0
    df["anchor_year_group"] = "HiRID"
    df["intime"] = df.admissiontime
    con.register("coh", df[["stay_id", "admissiontime", "end_h"]])
    st = con.execute(f"""
        SELECT c.stay_id, o.variableid, arg_min(o.value, o.datetime) AS v
        FROM obs o JOIN coh c ON o.patientid = c.stay_id
        WHERE o.variableid IN ({ids([cfg['weight_variable'], cfg['apache_ii_variable'], cfg['apache_iv_variable']])})
          AND (o.status & 2) = 0 AND o.value IS NOT NULL
        GROUP BY ALL""").df().pivot(index="stay_id", columns="variableid", values="v")
    w = df.stay_id.map(st.get(cfg["weight_variable"], pd.Series(dtype=float)))
    df["weight_kg"] = w.where(w.between(20, 300))
    ap4 = df.stay_id.map(st.get(cfg["apache_iv_variable"], pd.Series(dtype=float)))
    ap2 = df.stay_id.map(st.get(cfg["apache_ii_variable"], pd.Series(dtype=float)))
    grp = ap4.fillna(ap2)        # APACHE IV group when charted, else II
    df["apache_missing"] = grp.isna()
    df["admission_type"] = np.where(grp.isin(cfg["apache_surgical"]), "ELECTIVE", "URGENT")
    df["comfort_h"] = np.nan
    keep = ["stay_id", "subject_id", "hadm_id", "age", "gender", "first_careunit", "admission_type", "weight_kg",
            "los_h", "end_h", "death_h", "anchor_year_group", "hospitalid", "intime", "comfort_h", "apache_missing",
            "discharge_status"]
    return df[keep].sort_values("stay_id").reset_index(drop=True), funnel


def hourly_numeric(con, cfg: dict, ref: Path) -> pd.DataFrame:
    vmap = pd.DataFrame([(int(k), v[0], float(v[1])) for k, v in cfg["observations"].items()],
                        columns=["variableid", "var", "factor"])
    # nasal O2: code -> l/min (plain numbers only)
    oref = pd.read_csv(ref / "ordinal_vars_ref.csv")
    nas = oref[oref.variableid == cfg["o2_nasal_variable"]].copy()
    nas["lpm"] = pd.to_numeric(nas.stringvalue, errors="coerce")
    nas = nas.dropna(subset=["lpm"])[["code", "lpm"]]
    rng = pd.DataFrame([(k, *v) for k, v in cfg["ranges"].items()], columns=["var", "lo", "hi"])
    con.register("vmap", vmap)
    con.register("nas", nas)
    con.register("rng", rng)
    df = con.sql(f"""
        WITH x AS (
          SELECT c.stay_id, {HOUR} AS h, m.var, o.value * m.factor AS x
          FROM obs o JOIN coh c ON o.patientid = c.stay_id JOIN vmap m ON o.variableid = m.variableid
          WHERE (o.status & 2) = 0 AND o.value IS NOT NULL
          UNION ALL
          SELECT c.stay_id, {HOUR}, 'o2_flow', n.lpm
          FROM obs o JOIN coh c ON o.patientid = c.stay_id JOIN nas n ON o.value = n.code
          WHERE o.variableid = {int(cfg['o2_nasal_variable'])} AND (o.status & 2) = 0)
        SELECT x.stay_id, x.h, x.var,
               CASE WHEN x.var IN ({",".join(repr(v) for v in cfg['agg_max'])}) THEN max(x.x)
                    WHEN x.var IN ({",".join(repr(v) for v in cfg['agg_min'])}) THEN min(x.x) ELSE avg(x.x) END AS val
        FROM x JOIN rng USING (var) JOIN coh c USING (stay_id)
        WHERE x.x BETWEEN rng.lo AND rng.hi AND x.h >= 0 AND x.h <= c.end_h
        GROUP BY x.stay_id, x.h, x.var""")
    wide = con.sql("PIVOT df ON var USING first(val) GROUP BY stay_id, h").df()
    return wide.set_index(["stay_id", "h"])


def hourly_obs(con, variable: int, extra: str = "") -> pd.DataFrame:
    return con.execute(f"""
        SELECT c.stay_id, {HOUR} AS h, epoch(o.datetime - c.admissiontime) / 3600.0 AS t_h, o.value
        FROM obs o JOIN coh c ON o.patientid = c.stay_id
        WHERE o.variableid = {int(variable)} AND (o.status & 2) = 0 AND o.value IS NOT NULL {extra}
          AND epoch(o.datetime - c.admissiontime) / 3600.0 BETWEEN -24 AND c.end_h + 1""").df()


def ventilation(con, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Hours with an invasive / NIV / stand-by mode, the airway code carried forward."""
    mode = con.execute(f"""
        SELECT c.stay_id, {HOUR} AS h, CAST(o.value AS INTEGER) AS mode, count(*) n
        FROM obs o JOIN coh c ON o.patientid = c.stay_id
        WHERE o.variableid = {int(cfg['vent_mode_variable'])} AND (o.status & 2) = 0 AND o.value IS NOT NULL
          AND epoch(o.datetime - c.admissiontime) / 3600.0 BETWEEN -24 AND c.end_h + 1
        GROUP BY ALL""").df()
    air = hourly_obs(con, cfg["airway_variable"]).sort_values(["stay_id", "t_h"])
    air = air.groupby(["stay_id", "h"], as_index=False).value.last()   # last code in the hour
    m = mode.groupby(["stay_id", "h"]).mode.agg(lambda s: set(s)).reset_index()
    m = pd.merge_asof(m.sort_values("h"), air.rename(columns={"value": "airway"}).sort_values("h"),
                      on="h", by="stay_id", direction="backward").sort_values(["stay_id", "h"])
    inv = m["mode"].map(lambda s: bool(s & set(cfg["vent_mode_invasive"])))
    niv_mode = m["mode"].map(lambda s: bool(s & set(cfg["vent_mode_niv"])))
    mask = m.airway.isin(cfg["airway_noninvasive"])
    standby_only = m["mode"].map(lambda s: s <= set(cfg["vent_mode_standby"]))
    on = m[inv & ~mask][["stay_id", "h"]]
    niv = m[niv_mode | (inv & mask)][["stay_id", "h"]]
    off = m[~(inv & ~mask)][["stay_id", "h"]]        # a charted mode hour that is not invasive
    info = {"mode_hours": sup(len(m)), "invasive_hours": sup(len(on)), "niv_hours": sup(len(niv)),
            "standby_only_hours": sup(int(standby_only.sum())),
            "invasive_mode_on_mask_hours": sup(int((inv & mask).sum())),
            "mode_hours_without_airway_code": sup(int(m.airway.isna().sum()))}
    return on, niv, off, info


def pharma_intervals(con, cfg: dict, groups: dict, cohort: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Records -> intervals (previous record, this record] with rate = givendose / elapsed minutes."""
    allids = [i for v in groups.values() for i in v]
    bad = sum(int(b) for b in cfg["pharma_exclude_bits"])
    p = con.execute(f"""
        SELECT c.stay_id, p.pharmaid, p.infusionid, p.route, p.recordstatus, p.givendose,
               epoch(p.givenat - c.admissiontime) / 3600.0 AS t_h
        FROM pha p JOIN coh c ON p.patientid = c.stay_id
        WHERE p.pharmaid IN ({ids(allids)})
          AND epoch(p.givenat - c.admissiontime) / 3600.0 BETWEEN -24 AND c.end_h + 1""").df()
    info = {"rows": sup(len(p)), "rows_excluded_status": sup(int((p.recordstatus & bad > 0).sum())),
            "rows_non_infusion_route": sup(int((~p.route.fillna("").str.endswith("-inf")).sum()))}
    p = p[((p.recordstatus & bad) == 0) & p.route.fillna("").str.endswith("-inf")].copy()
    gmap = {i: g for g, v in groups.items() for i in v}
    p["drug"] = p.pharmaid.map(gmap)
    p = p.sort_values(["stay_id", "infusionid", "t_h"])
    prev = p.groupby(["stay_id", "infusionid"]).t_h.shift()
    p["e_h"] = p.t_h
    p["s_h"] = np.maximum(prev.fillna(-np.inf), p.t_h - cfg["max_hold_h"])
    p = p[prev.notna() & (p.e_h > p.s_h)]            # a first record (start) carries no elapsed time
    p["per_min"] = p.givendose / ((p.e_h - p.s_h) * 60.0)
    info["intervals"] = sup(len(p))
    info["by_drug_patients"] = {k: sup(v) for k, v in p[p.givendose > 0].groupby("drug").stay_id.nunique().items()}
    return p, info


def cumulative_increase(con, variable: int) -> tuple[pd.Series, int]:
    """Hourly increase of a cumulative observation. A drop in the running total is a reset: the new
    value counts from 0. Hours without an increase stay missing, as in MIMIC (no fluid row = NaN)."""
    d = hourly_obs(con, variable).sort_values(["stay_id", "t_h"])
    step = d.groupby("stay_id").value.diff()
    step = step.where(step.notna(), d.value)         # the first value counts from 0
    reset = step < 0
    resets = int(reset.sum())
    d["x"] = step.where(~reset, d.value)
    s = d[d.h >= 0].groupby(["stay_id", "h"]).x.sum()
    return s[(s > 0) & (s <= 5000)], resets


def main() -> None:
    ap = argparse.ArgumentParser()
    scr = os.environ.get("SCRATCH", ".")
    ap.add_argument("--raw-dir", default=os.path.join(scr, "mon-work/hirid/raw"))
    ap.add_argument("--ref-dir", default=os.path.join(scr, "mon-work/hirid/ref"))
    ap.add_argument("--work-dir", default=os.path.join(scr, "mon-work-hirid"))
    ap.add_argument("--items", default="config/mon/items_hirid.yaml")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--memory-gb", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0, help="random subset of this many stays (test runs)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = yaml.safe_load(open(a.items))
    raw, ref, work = Path(a.raw_dir), Path(a.ref_dir), Path(a.work_dir)
    cache, outd = work / "cache", work / "hirid"
    for d in (work, cache, outd):
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o700)
    tmp = os.environ.get("SLURM_TMPDIR", str(work / "duckdb_tmp"))
    con = duckdb.connect(config={"threads": a.threads, "memory_limit": f"{a.memory_gb}GB", "temp_directory": tmp})
    obs_files = sorted(str(p) for p in raw.rglob("*.parquet") if "observation" in str(p))
    pha_files = sorted(str(p) for p in raw.rglob("*.parquet") if "pharma" in str(p))
    if not obs_files or not pha_files:
        raise SystemExit(f"no parquet under {raw}")
    con.execute(f"CREATE VIEW obs AS SELECT * FROM read_parquet({obs_files!r}, union_by_name=true)")
    con.execute(f"CREATE VIEW pha AS SELECT * FROM read_parquet({pha_files!r}, union_by_name=true)")
    con.execute(f"CREATE VIEW gen AS SELECT * FROM read_csv_auto('{ref / 'general_table.csv'}')")
    t0 = time.time()

    cohort, funnel = build_cohort(con, cfg, a.limit)
    log.info("cohort: %d stays (%.0f s)", len(cohort), time.time() - t0)
    end = cohort.set_index("stay_id").end_h
    num = hourly_numeric(con, cfg, ref)
    log.info("numeric: %d hour rows (%.0f s)", len(num), time.time() - t0)

    parts = []
    vent_on, niv_h, vent_off, vent_info = ventilation(con, cfg)
    o2 = num["o2_flow"].dropna().reset_index() if "o2_flow" in num else pd.DataFrame(columns=["stay_id", "h", "o2_flow"])
    rank = pd.concat([vent_on.assign(rank=4), niv_h.assign(rank=3),
                      o2.assign(rank=np.where(o2.o2_flow > 0, 1, 0))[["stay_id", "h", "rank"]]])
    rank = rank[rank.h >= 0]
    parts.append(rank.groupby(["stay_id", "h"])["rank"].max().rename("o2_support"))
    off = pd.concat([vent_off, o2[o2.o2_flow > 0][["stay_id", "h"]]])
    rrt = hourly_obs(con, cfg["rrt_variable"], "AND o.value = 1")
    intervals = {"invasive_vent": vent_intervals(vent_on, off, cfg["vent_merge_gap_h"]),
                 "niv": hours_to_intervals(niv_h, cfg["niv_merge_gap_h"]),
                 "rrt": hours_to_intervals(rrt[["stay_id", "h"]], cfg["rrt_merge_gap_h"])}
    for k, iv in intervals.items():
        e = expand_hours(iv, end)
        parts.append(e.groupby(["stay_id", "h"]).size().gt(0).astype("int8").rename(f"proc_{k}"))

    # Vasopressors: NE-equivalent (ug/kg/min), time-weighted mean in the hour
    vp, vaso_info = pharma_intervals(con, cfg, cfg["vasopressors"], cohort)
    w = vp.stay_id.map(cohort.set_index("stay_id").weight_kg)
    per_kg = np.where(vp.drug.eq("vasopressin"), vp.per_min, vp.per_min / w)
    vp["ne_eq"] = per_kg * vp.drug.map(NE_EQ).to_numpy()
    vp.loc[vp.ne_eq > 5, "ne_eq"] = np.nan
    vp["rate"] = np.where(vp.givendose > 0, 1.0, 0.0)
    vp["itemid"] = vp.drug.map(PSEUDO_ITEM)
    vr = vp[vp.rate > 0][["stay_id", "itemid", "drug", "rate", "ne_eq", "s_h", "e_h"]].reset_index(drop=True)
    vaso_info["weight_missing_share_of_rows"] = round(float(w[vp.rate > 0].isna().mean()), 4) if len(vr) else None
    vaso_info["ne_eq_q"] = [round(float(x), 4) for x in vr.ne_eq.quantile([0.1, 0.5, 0.9]).fillna(-1)]
    ve = expand_hours(vr, end)
    ve["dose_h"] = np.nan_to_num(ve.ne_eq) * ve.ov
    parts.append(ve.groupby(["stay_id", "h"]).dose_h.sum().rename("ne_eq_dose"))
    # Sedation: any running infusion of the group in the hour
    sp, sed_info = pharma_intervals(con, cfg, cfg["sedation"], cohort)
    sp = sp[sp.givendose > 0]
    for grp in cfg["sedation"]:
        se = expand_hours(sp[sp.drug == grp], end)
        parts.append(se.groupby(["stay_id", "h"]).size().gt(0).astype("int8").rename(f"sed_{grp}"))
    # Urine and fluids
    ur = hourly_obs(con, cfg["urine_variable"])
    ur = ur[ur.value.between(0, 5000) & (ur.h >= 0)]
    parts.append(ur.groupby(["stay_id", "h"]).value.sum().rename("urine_ml"))
    cry, cry_resets = cumulative_increase(con, cfg["crystalloid_cumulative"])
    col, col_resets = cumulative_increase(con, cfg["colloid_cumulative"])
    parts.append(cry.rename("fluid_crystalloid_ml"))
    parts.append(col.rename("fluid_albumin_ml"))
    trt = pd.concat(parts, axis=1)
    log.info("treatments done (%.0f s)", time.time() - t0)

    grid = pd.DataFrame({"stay_id": np.repeat(cohort.stay_id.to_numpy(), np.floor(cohort.end_h).astype(int) + 1)})
    grid["h"] = grid.groupby("stay_id").cumcount()
    hourly = grid.set_index(["stay_id", "h"]).join(num).join(trt)
    for c in [c for c in hourly.columns if c.startswith(("sed_", "proc_"))] + ["ne_eq_dose"]:
        hourly[c] = hourly[c].fillna(0)
    # same column order as eICU
    order = ["bicarbonate", "bilirubin_total", "bun", "creatinine", "dbp", "fio2", "gcs_eye", "gcs_motor",
             "gcs_verbal", "glucose", "heart_rate", "hemoglobin", "lactate", "map", "o2_flow", "pco2", "peep", "ph",
             "platelet", "po2", "potassium", "rass", "resp_rate", "sbp", "sodium", "spo2", "temperature", "wbc",
             "o2_support", "proc_invasive_vent", "proc_niv", "proc_rrt", "ne_eq_dose"] + \
            [f"sed_{g}" for g in cfg["sedation"]] + ["urine_ml", "fluid_crystalloid_ml", "fluid_albumin_ml"]
    for c in order:
        if c not in hourly:
            hourly[c] = np.nan
    hourly = hourly[order].reset_index()

    # Outcomes, with the MIMIC event logic
    o = cohort.set_index("stay_id")[["subject_id", "end_h", "anchor_year_group"]].copy()
    va = vaso_events(vr, end).set_index("stay_id")
    vd = vaso_events(vr, end, DISSERTATION_DRUGS).set_index("stay_id")
    vent_rows = intervals["invasive_vent"].assign(itemid=VENT_INVASIVE[0])
    rrt_rows = intervals["rrt"].assign(itemid=RRT_ITEMS[0])
    vi = interval_events(vent_rows, VENT_INVASIVE, end, first_ever=False).set_index("stay_id")
    ri = interval_events(rrt_rows, RRT_ITEMS, end, first_ever=True).set_index("stay_id")
    o["t_vaso_new"] = va.t_new.reindex(o.index) if len(va) else np.nan
    for x in ESCALATION_X:
        o[f"t_vaso_esc_{x}"] = va[f"t_esc_{x}"].reindex(o.index) if len(va) else np.nan
    o["t_vent_new"] = vi.t_new.reindex(o.index) if len(vi) else np.nan
    o["esrd"] = False                                   # not identifiable in HiRID
    o["t_rrt_new"] = ri.t_new.reindex(o.index) if len(ri) else np.nan
    c = cohort.set_index("stay_id")
    o["t_death"] = c.death_h.where((c.death_h > WARMUP_H) & (c.death_h <= np.minimum(c.los_h + DEATH_GRACE_H, MAX_H)))
    o["vaso_only_t"] = vd.t_new.reindex(o.index) if len(vd) else np.nan
    for flag, src in (("vaso_on24", va), ("vent_on24", vi), ("rrt_on24", ri)):
        o[flag] = src.on_at_24.reindex(o.index).fillna(False).astype(bool) if len(src) else False

    def composite(x):
        cols = ["t_vaso_new", f"t_vaso_esc_{x}", "t_vent_new", "t_rrt_new", "t_death"]
        t = o[cols].astype(float)
        first = np.array(cols)[np.argmin(t.fillna(np.inf).to_numpy(), axis=1)]
        return t.min(axis=1), pd.Series(first, index=o.index).where(t.min(axis=1).notna())

    o["composite_t"], o["composite_first"] = composite(PRIMARY_X)
    o["composite_t_esc005"], _ = composite(0.05)
    o["composite_t_esc02"], _ = composite(0.2)
    o["censor_h"] = np.minimum(o.end_h, o.composite_t.fillna(np.inf))
    o["first_hour_event"] = o.composite_t.le(AT_RISK_START_H)
    o["comfort_h"] = np.nan
    o["comfort_before_end"] = False
    o["split"] = "external"
    o["llm_rank"] = -1
    o = o.reset_index()

    hourly.to_parquet(cache / "hourly.parquet", index=False)
    cohort.drop(columns=["death_h", "discharge_status", "apache_missing"]).to_parquet(cache / "cohort.parquet", index=False)
    o.to_parquet(cache / "outcomes.parquet", index=False)
    vr.to_parquet(cache / "vaso_intervals.parquet", index=False)

    summary = {
        "funnel": funnel, "stays": sup(len(cohort)), "hourly_rows": int(len(hourly)),
        "observed_share_by_column": {k: round(float(hourly[k].notna().mean()), 4)
                                     for k in hourly.columns if k not in ("stay_id", "h")},
        "nonzero_share": {k: round(float((hourly[k] > 0).mean()), 4)
                          for k in hourly.columns if k.startswith(("sed_", "proc_", "ne_eq", "fluid_", "urine"))},
        "median_when_positive": {k: round(float(hourly.loc[hourly[k] > 0, k].median()), 3)
                                 for k in ("ne_eq_dose", "urine_ml", "fluid_crystalloid_ml", "fluid_albumin_ml")
                                 if (hourly[k] > 0).any()},
        "weight_missing_share": round(float(cohort.weight_kg.isna().mean()), 4),
        "apache_missing_share": round(float(cohort.apache_missing.mean()), 4),
        "admission_type": {k: sup(v) for k, v in cohort.admission_type.value_counts().items()},
        "male_share": round(float(cohort.gender.eq("M").mean()), 4),
        "age_median": float(cohort.age.median()),
        "icu_deaths": sup(int(cohort.discharge_status.eq("dead").sum())),
        "discharge_status_unknown": sup(int((~cohort.discharge_status.isin(["dead", "alive"])).sum())),
        "los_h_q": [round(float(x), 1) for x in cohort.los_h.quantile([0.25, 0.5, 0.75])],
        "ventilation": vent_info, "vasopressors": vaso_info, "sedation": sed_info,
        "cumulative_resets": {"crystalloid": sup(cry_resets), "colloid": sup(col_resets)},
        "interval_counts": {k: sup(len(v)) for k, v in intervals.items()},
        "events": {"composite": sup(o.composite_t.notna().sum()),
                   "first_hour_excluded": sup(o.first_hour_event.sum()),
                   "in_analysis": sup((o.composite_t.notna() & ~o.first_hour_event).sum()),
                   "first_component": {k: sup(v) for k, v in o.composite_first.value_counts().items()},
                   "any_component": {k: sup(o[k].notna().sum()) for k in
                                     ["t_vaso_new", "t_vaso_esc_0.1", "t_vent_new", "t_rrt_new", "t_death"]},
                   "esc_0.05": sup(o.composite_t_esc005.notna().sum()), "esc_0.2": sup(o.composite_t_esc02.notna().sum()),
                   "on_at_24": {f: sup(o[f].sum()) for f in ("vaso_on24", "vent_on24", "rrt_on24")}},
        "seconds": round(time.time() - t0),
    }
    (outd / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    os.chmod(outd / "summary.json", 0o600)
    log.info("HiRID: %d stays, %d hourly rows; total %.0f s", len(cohort), len(hourly), time.time() - t0)


if __name__ == "__main__":
    main()
