"""Phase 4: eICU-CRD 2.0 extraction into the MIMIC monitoring schema (plan v3, part 2).

Writes, in a separate private work directory (default $SCRATCH/mon-work-eicu, mode 700):
- cache/cohort.parquet, cache/hourly.parquet: the same columns as mon/extract.py, so
  mon/origins.py, mon/comparators.py and the frozen models apply unchanged;
- cache/outcomes.parquet: the same composite outcome as mon/outcomes.py. Events come from
  rows mapped onto the MIMIC pseudo-items (vasopressors -> VASO_ITEMS, invasive ventilation
  -> VENT_INVASIVE, RRT -> RRT_ITEMS), so mon.phase0_counts.vaso_events / interval_events
  are reused as they are. Every stay is split "external".
- eicu/summary.json: aggregate counts and observed shares only.

Mapping: config/mon/items_eicu.yaml (from the dictionary survey, mon/eicu_explore.py).
Differences from MIMIC that the mapping has to bridge (documented in the plan):
- infusions are charted rates at offsets, not intervals: a rate holds until the next row
  for that drug, at most max_hold_h;
- many vasopressor rows are in ml/hr: the concentration comes from the drug name when
  it states one, otherwise a standard premix concentration;
- the same infusion is often charted twice (a dose row and an ml/hr row): one row per
  (stay, drug, time), preferring dose units;
- invasive ventilation has no start/end times: hours with a ventilator device, ventilator
  settings or a mechanical-ventilation treatment entry are merged into intervals;
- no admission type: unit admission source stands in (operating/recovery room = elective).

No outcome is scored against any model here. Scoring happens only after the
mon-freeze-ext-v1 tag (mon/eicu_validate.py).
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

from mon.extract import expand_hours
from mon.outcomes import AT_RISK_START_H, PRIMARY_X
from mon.phase0_counts import (DEATH_GRACE_H, DISSERTATION_DRUGS, ESCALATION_X, MAX_H, MIN_LOS_H, RRT_ITEMS,
                               VENT_INVASIVE, WARMUP_H, interval_events, sup, vaso_events)

log = logging.getLogger("mon.eicu_extract")

PSEUDO_ITEM = {"norepinephrine": 221906, "epinephrine": 221289, "phenylephrine": 221749,
               "dopamine": 221662, "vasopressin": 222315}
NE_EQ = {"norepinephrine": 1.0, "epinephrine": 1.0, "phenylephrine": 0.1, "dopamine": 0.01, "vasopressin": 2.5}
LEVEL_RANK = {"none": 0, "o2": 1, "hfnc": 2, "niv": 3, "invasive": 4}


def sql_list(xs) -> str:
    return ",".join("'" + str(x).replace("'", "''") + "'" for x in xs)


def first_match(s: pd.Series, rules: list) -> pd.Series:
    out = pd.Series(None, index=s.index, dtype=object)
    low = s.fillna("").str.lower()
    for name, rx in rules:
        rx = re.sub(r"\((?!\?)", "(?:", rx)          # non-capturing groups
        m = out.isna() & low.str.contains(rx, regex=True)
        out[m] = name
    return out


class Raw:
    """Filtered source rows, cached as parquet (resumable)."""

    def __init__(self, con, eicu: Path, cache: Path):
        self.con, self.eicu, self.cache = con, eicu, cache

    def src(self, table: str) -> str:
        return (f"read_csv('{self.eicu / (table + '.csv.gz')}', all_varchar=true, header=true, "
                + "quote='\"', escape='\"')")

    def copy(self, name: str, sql: str) -> Path:
        path = self.cache / f"raw_{name}.parquet"
        if path.exists():
            log.info("raw_%s: reusing", name)
            return path
        t0 = time.time()
        tmp = path.with_suffix(".tmp.parquet")
        self.con.execute(f"COPY ({sql}) TO '{tmp}' (FORMAT PARQUET)")
        tmp.rename(path)
        n = self.con.execute(f"SELECT count(*) FROM '{path}'").fetchone()[0]
        log.info("raw_%s: %d rows in %.0f s", name, n, time.time() - t0)
        return path


def build_cohort(con, raw: Raw, cfg: dict, limit: int) -> tuple[pd.DataFrame, dict]:
    df = con.execute(f"""
        SELECT TRY_CAST(patientunitstayid AS BIGINT) AS stay_id, uniquepid,
               TRY_CAST(patienthealthsystemstayid AS BIGINT) AS hadm_id,
               CASE WHEN age = '> 89' THEN 90 ELSE TRY_CAST(age AS INTEGER) END AS age,
               CASE gender WHEN 'Male' THEN 'M' WHEN 'Female' THEN 'F' ELSE NULL END AS gender,
               unittype AS first_careunit, unitadmitsource, hospitalid,
               TRY_CAST(admissionweight AS DOUBLE) AS weight_kg,
               TRY_CAST(unitdischargeoffset AS DOUBLE) / 60.0 AS los_h, unitdischargestatus,
               TRY_CAST(hospitaldischargeoffset AS DOUBLE) / 60.0 AS hosp_dis_h, hospitaldischargestatus,
               hospitaldischargeyear AS anchor_year_group,
               row_number() OVER (PARTITION BY uniquepid ORDER BY TRY_CAST(hospitaldischargeyear AS INT),
                   TRY_CAST(patienthealthsystemstayid AS BIGINT), TRY_CAST(unitvisitnumber AS INT)) AS rn
        FROM {raw.src('patient')}""").df()
    funnel = {"icu_stays": len(df)}
    df = df[df.rn == 1]
    funnel["first_stay_per_patient"] = len(df)
    df = df[df.age >= 18]
    funnel["adult"] = len(df)
    df = df[df.los_h >= MIN_LOS_H].copy()
    funnel[f"los_ge_{MIN_LOS_H}h"] = len(df)
    if limit:
        df = df.sort_values("stay_id").sample(n=min(limit, len(df)), random_state=0)   # deterministic
        funnel["test_subset"] = len(df)
    df["end_h"] = np.minimum(df.los_h, MAX_H)
    df["subject_id"] = df.uniquepid.rank(method="dense").astype("int64")
    df["weight_kg"] = df.weight_kg.where(df.weight_kg.between(20, 300))
    df["admission_type"] = np.where(df.unitadmitsource.isin(cfg["emergency_sources_exclude"]), "ELECTIVE", "URGENT")
    death = np.where(df.unitdischargestatus.eq("Expired"), df.los_h,
                     np.where(df.hospitaldischargestatus.eq("Expired") & (df.hosp_dis_h <= df.los_h + DEATH_GRACE_H),
                              df.hosp_dis_h, np.nan))
    df["death_h"] = death
    df["intime"] = pd.Timestamp("2100-01-01")          # eICU has offsets only; times are relative
    keep = ["stay_id", "subject_id", "hadm_id", "age", "gender", "first_careunit", "admission_type", "weight_kg",
            "los_h", "end_h", "death_h", "anchor_year_group", "hospitalid", "intime"]
    return df[keep].sort_values("stay_id").reset_index(drop=True), funnel


def extract_raw(raw: Raw, cfg: dict) -> dict[str, Path]:
    win = "BETWEEN -24 AND c.end_h + 1"
    p = {}
    vp = cfg["vital_periodic"]
    p["vitalp"] = raw.copy("vitalp", f"""
        WITH v AS (SELECT c.stay_id, TRY_CAST(v.observationoffset AS DOUBLE) / 60.0 AS t_h,
                   {", ".join(f"TRY_CAST(v.{k} AS DOUBLE) AS {k}" for k in vp)}
                   FROM {raw.src('vitalPeriodic')} v JOIN coh c ON TRY_CAST(v.patientunitstayid AS BIGINT) = c.stay_id
                   WHERE TRY_CAST(v.observationoffset AS DOUBLE) / 60.0 {win})
        SELECT stay_id, t_h, col, x FROM (UNPIVOT v ON {", ".join(vp)} INTO NAME col VALUE x)""")
    va = cfg["vital_aperiodic"]
    p["vitala"] = raw.copy("vitala", f"""
        WITH v AS (SELECT c.stay_id, TRY_CAST(v.observationoffset AS DOUBLE) / 60.0 AS t_h,
                   {", ".join(f"TRY_CAST(v.{k} AS DOUBLE) AS {k}" for k in va)}
                   FROM {raw.src('vitalAperiodic')} v JOIN coh c ON TRY_CAST(v.patientunitstayid AS BIGINT) = c.stay_id
                   WHERE TRY_CAST(v.observationoffset AS DOUBLE) / 60.0 {win})
        SELECT stay_id, t_h, col, x FROM (UNPIVOT v ON {", ".join(va)} INTO NAME col VALUE x)""")
    names = list(cfg["nurse_numeric"]) + ["Sedation Score", "Sedation Scale"]
    labels = cfg["rass_labels"] + cfg["o2_device_labels_nurse"]
    p["nurse"] = raw.copy("nurse", f"""
        SELECT c.stay_id, TRY_CAST(n.nursingchartoffset AS DOUBLE) / 60.0 AS t_h,
               n.nursingchartcelltypevallabel AS label, n.nursingchartcelltypevalname AS name,
               n.nursingchartvalue AS value
        FROM {raw.src('nurseCharting')} n JOIN coh c ON TRY_CAST(n.patientunitstayid AS BIGINT) = c.stay_id
        WHERE (n.nursingchartcelltypevalname IN ({sql_list(names)}) OR n.nursingchartcelltypevallabel IN ({sql_list(labels)}))
          AND TRY_CAST(n.nursingchartoffset AS DOUBLE) / 60.0 {win}""")
    rl = list(cfg["resp_numeric"]) + cfg["resp_vent_labels"] + cfg["o2_device_labels_resp"]
    p["resp"] = raw.copy("resp", f"""
        SELECT c.stay_id, TRY_CAST(r.respchartoffset AS DOUBLE) / 60.0 AS t_h, r.respchartvaluelabel AS label,
               r.respchartvalue AS value
        FROM {raw.src('respiratoryCharting')} r JOIN coh c ON TRY_CAST(r.patientunitstayid AS BIGINT) = c.stay_id
        WHERE r.respchartvaluelabel IN ({sql_list(rl)}) AND TRY_CAST(r.respchartoffset AS DOUBLE) / 60.0 {win}""")
    p["lab"] = raw.copy("lab", f"""
        SELECT c.stay_id, TRY_CAST(l.labresultoffset AS DOUBLE) / 60.0 AS t_h, l.labname AS label,
               TRY_CAST(l.labresult AS DOUBLE) AS x
        FROM {raw.src('lab')} l JOIN coh c ON TRY_CAST(l.patientunitstayid AS BIGINT) = c.stay_id
        WHERE l.labname IN ({sql_list(cfg['labs'])}) AND TRY_CAST(l.labresult AS DOUBLE) IS NOT NULL
          AND TRY_CAST(l.labresultoffset AS DOUBLE) / 60.0 {win}""")
    drx = "|".join(rx for _, rx in cfg["vasopressors"] + cfg["sedation"])
    p["infusion"] = raw.copy("infusion", f"""
        SELECT c.stay_id, TRY_CAST(i.infusionoffset AS DOUBLE) / 60.0 AS t_h, i.drugname,
               TRY_CAST(i.drugrate AS DOUBLE) AS rate, lower(trim(i.drugrate)) AS rate_txt,
               TRY_CAST(i.patientweight AS DOUBLE) AS patientweight
        FROM {raw.src('infusionDrug')} i JOIN coh c ON TRY_CAST(i.patientunitstayid AS BIGINT) = c.stay_id
        WHERE regexp_matches(lower(i.drugname), '{drx}')
          AND TRY_CAST(i.infusionoffset AS DOUBLE) / 60.0 BETWEEN -24 AND c.end_h + 1""")
    iorx = "|".join([cfg["urine_regex"], cfg["crystalloid_regex"], cfg["albumin_regex"], cfg["rrt_io_regex"]])
    p["io"] = raw.copy("io", f"""
        SELECT c.stay_id, TRY_CAST(o.intakeoutputoffset AS DOUBLE) / 60.0 AS t_h, o.celllabel, o.cellpath,
               TRY_CAST(o.cellvaluenumeric AS DOUBLE) AS x
        FROM {raw.src('intakeOutput')} o JOIN coh c ON TRY_CAST(o.patientunitstayid AS BIGINT) = c.stay_id
        WHERE regexp_matches(lower(o.celllabel || ' ' || o.cellpath), '{iorx.replace("'", "''")}')
          AND TRY_CAST(o.intakeoutputoffset AS DOUBLE) / 60.0 {win}""")
    trx = "|".join([cfg["treatment_vent_regex"], cfg["treatment_niv_regex"], cfg["treatment_rrt_regex"]])
    p["treatment"] = raw.copy("treatment", f"""
        SELECT c.stay_id, TRY_CAST(t.treatmentoffset AS DOUBLE) / 60.0 AS t_h, lower(t.treatmentstring) AS txt
        FROM {raw.src('treatment')} t JOIN coh c ON TRY_CAST(t.patientunitstayid AS BIGINT) = c.stay_id
        WHERE regexp_matches(lower(t.treatmentstring), '{trx}')
          AND TRY_CAST(t.treatmentoffset AS DOUBLE) / 60.0 BETWEEN -24 AND c.end_h + 1""")
    return p


def hourly_numeric(raw: Raw, p: dict, cfg: dict) -> pd.DataFrame:
    con = raw.con
    vmap = pd.DataFrame([("vitalp", k, v) for k, v in cfg["vital_periodic"].items()] +
                        [("vitala", k, v) for k, v in cfg["vital_aperiodic"].items()] +
                        [("nurse", k, v) for k, v in cfg["nurse_numeric"].items()] +
                        [("resp", k, v) for k, v in cfg["resp_numeric"].items()] +
                        [("lab", k, v) for k, v in cfg["labs"].items()], columns=["src", "key", "var"])
    rng = pd.DataFrame([(k, *v) for k, v in cfg["ranges"].items()], columns=["var", "lo", "hi"])
    con.register("vmap", vmap)
    con.register("rng", rng)
    # RASS: the RASS cell, or Sedation Score charted at the same offset as Sedation Scale = RASS
    df = con.sql(f"""
        WITH r AS (
          SELECT stay_id, t_h, 'vitalp' AS src, col AS key, x FROM '{p["vitalp"]}'
          UNION ALL SELECT stay_id, t_h, 'vitala', col, x FROM '{p["vitala"]}'
          UNION ALL SELECT stay_id, t_h, 'nurse', name, TRY_CAST(value AS DOUBLE) FROM '{p["nurse"]}'
          UNION ALL SELECT stay_id, t_h, 'resp', label, TRY_CAST(replace(value, '%', '') AS DOUBLE) FROM '{p["resp"]}'
          UNION ALL SELECT stay_id, t_h, 'lab', label, x FROM '{p["lab"]}'),
        x AS (
          SELECT r.stay_id, CAST(floor(r.t_h) AS INTEGER) AS h, m.var,
                 CASE WHEN m.var = 'fio2' AND r.x <= 1 THEN r.x * 100 ELSE r.x END AS x
          FROM r JOIN vmap m ON r.src = m.src AND r.key = m.key
          UNION ALL
          SELECT stay_id, CAST(floor(t_h) AS INTEGER), 'rass', TRY_CAST(value AS DOUBLE)
          FROM '{p["nurse"]}' WHERE label IN ({sql_list(cfg['rass_labels'])})
          UNION ALL
          SELECT s.stay_id, CAST(floor(s.t_h) AS INTEGER), 'rass', TRY_CAST(s.value AS DOUBLE)
          FROM '{p["nurse"]}' s JOIN '{p["nurse"]}' k ON s.stay_id = k.stay_id AND s.t_h = k.t_h
          WHERE s.name = 'Sedation Score' AND k.name = 'Sedation Scale' AND upper(k.value) LIKE '%RASS%')
        SELECT x.stay_id, x.h, x.var,
               CASE WHEN x.var IN ({sql_list(cfg['agg_max'])}) THEN max(x.x)
                    WHEN x.var IN ({sql_list(cfg['agg_min'])}) THEN min(x.x) ELSE avg(x.x) END AS val
        FROM x JOIN rng USING (var) WHERE x.x BETWEEN rng.lo AND rng.hi AND x.h >= 0
        GROUP BY x.stay_id, x.h, x.var""")
    wide = con.sql("PIVOT df ON var USING first(val) GROUP BY stay_id, h").df()
    return wide.set_index(["stay_id", "h"])


def hours_to_intervals(hours: pd.DataFrame, gap: float) -> pd.DataFrame:
    """(stay_id, h) indicator hours -> intervals [first h, last h + 1), merging gaps <= gap hours."""
    if hours.empty:
        return pd.DataFrame(columns=["stay_id", "s_h", "e_h"])
    d = hours[["stay_id", "h"]].drop_duplicates().sort_values(["stay_id", "h"])
    new = (d.stay_id != d.stay_id.shift()) | (d.h - d.h.shift() > gap)
    d["grp"] = new.cumsum()
    g = d.groupby("grp").agg(stay_id=("stay_id", "first"), s_h=("h", "min"), e_h=("h", "max"))
    g["e_h"] = g.e_h + 1.0
    return g.reset_index(drop=True).astype({"s_h": float})


def vent_intervals(on: pd.DataFrame, off: pd.DataFrame, gap: float) -> pd.DataFrame:
    """Ventilated hours -> intervals. An interval ends after its last ventilated hour when the next
    ventilated hour is more than `gap` hours later, or when a non-invasive device is charted in between
    (charted evidence of extubation)."""
    if on.empty:
        return pd.DataFrame(columns=["stay_id", "s_h", "e_h"])
    ev = pd.concat([on[["stay_id", "h"]].drop_duplicates().assign(on=1),
                    off[["stay_id", "h"]].drop_duplicates().assign(on=0)])
    # an hour with both counts as ventilated
    ev = ev.groupby(["stay_id", "h"], as_index=False).on.max().sort_values(["stay_id", "h"])
    ev["off_before"] = ev.groupby("stay_id").on.transform(lambda s: (s == 0).cumsum())
    v = ev[ev.on == 1].copy()
    prev_h = v.groupby("stay_id").h.shift()
    prev_off = v.groupby("stay_id").off_before.shift()
    new = prev_h.isna() | (v.h - prev_h > gap) | (v.off_before != prev_off)
    v["grp"] = new.cumsum()
    g = v.groupby("grp").agg(stay_id=("stay_id", "first"), s_h=("h", "min"), e_h=("h", "max"))
    g["e_h"] = g.e_h + 1.0
    return g.reset_index(drop=True).astype({"s_h": float})


def infusion_intervals(inf: pd.DataFrame, rules: list, max_hold: float) -> pd.DataFrame:
    """Charted rates -> intervals per (stay, drug): each row holds until the next row, at most max_hold h."""
    d = inf.assign(drug=first_match(inf.drugname, rules)).dropna(subset=["drug"])
    d = d.sort_values(["stay_id", "drug", "t_h"])
    nxt = d.groupby(["stay_id", "drug"]).t_h.shift(-1)
    d["s_h"] = d.t_h
    d["e_h"] = np.minimum(nxt.fillna(np.inf), d.t_h + max_hold)
    return d


def vaso_rows(inf: pd.DataFrame, cohort: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    d = inf.assign(drug=first_match(inf.drugname, cfg["vasopressors"])).dropna(subset=["drug"]).copy()
    d["unit"] = d.drugname.str.extract(r"\(([^()]*)\)\s*$", expand=False).fillna("").str.strip().str.lower()
    d.loc[d.rate.isna() & d.rate_txt.isin(["off", "stopped", "d/c", "dc"]), "rate"] = 0.0
    d = d[d.rate.notna() & (d.rate >= 0)]
    w = d.stay_id.map(cohort.set_index("stay_id").weight_kg).fillna(d.patientweight.where(d.patientweight.between(20, 300)))
    # concentration (mcg/mL or units/mL) stated in the drug name, e.g. "STD 4 mg Dextrose 5% 250 ml"
    m = d.drugname.str.extract(r"(\d+(?:\.\d+)?)\s*(mg|mcg|units?)\b.*?(\d+(?:\.\d+)?)\s*ml", flags=re.I)
    amt = pd.to_numeric(m[0], errors="coerce") * np.where(m[1].str.lower() == "mg", 1000.0, 1.0)
    conc_name = amt / pd.to_numeric(m[2], errors="coerce")
    conc = conc_name.fillna(d.drug.map(cfg["std_concentration"]))
    r, u, vaso = d.rate, d.unit, d.drug.eq("vasopressin")
    per_min = np.select(   # mcg/kg/min (units/min for vasopressin)
        [u.eq("mcg/kg/min") & ~vaso, u.eq("mcg/min") & ~vaso, u.eq("mcg/hr") & ~vaso, u.eq("mg/hr") & ~vaso,
         u.eq("units/min") & vaso, u.eq("units/hr") & vaso, u.eq("ml/hr") & ~vaso, u.eq("ml/hr") & vaso],
        [r, r / w, r / 60 / w, r * 1000 / 60 / w, r, r / 60, r * conc / 60 / w, r * conc / 60], np.nan)
    d["ne_eq"] = per_min * d.drug.map(NE_EQ).to_numpy()
    d.loc[d.ne_eq > 5, "ne_eq"] = np.nan                    # implausible (> 5 mcg/kg/min NE-eq)
    d["dose_unit_row"] = ~u.eq("ml/hr")
    d["std_conc_used"] = u.eq("ml/hr") & conc_name.isna()
    units = {"rows_by_unit": {k: sup(v) for k, v in u.value_counts().head(12).items()},
             "share_rows_with_dose": round(float(d.ne_eq.notna().mean()), 4),
             "share_dose_rows_from_std_concentration": round(float((d.std_conc_used & d.ne_eq.notna()).sum() /
                                                                  max(d.ne_eq.notna().sum(), 1)), 4)}
    # one row per (stay, drug, time): on if any rate > 0; dose from a dose-unit row when there is one
    d = d.sort_values(["stay_id", "drug", "t_h", "dose_unit_row"], ascending=[True, True, True, False])
    g = d.groupby(["stay_id", "drug", "t_h"], sort=False)
    one = g.agg(on=("rate", lambda s: bool((s > 0).any())), ne_eq=("ne_eq", "first")).reset_index()
    one = one.sort_values(["stay_id", "drug", "t_h"])
    nxt = one.groupby(["stay_id", "drug"]).t_h.shift(-1)
    one["s_h"] = one.t_h
    one["e_h"] = np.minimum(nxt.fillna(np.inf), one.t_h + cfg["max_hold_h"])
    one = one[one.on]
    one["itemid"] = one.drug.map(PSEUDO_ITEM)
    one["rate"] = 1.0
    return one[["stay_id", "itemid", "drug", "rate", "ne_eq", "s_h", "e_h"]], units


def device_levels(p: dict, cfg: dict) -> pd.DataFrame:
    n = pd.read_parquet(p["nurse"])
    n = n[n.label.isin(cfg["o2_device_labels_nurse"])][["stay_id", "t_h", "value"]]
    r = pd.read_parquet(p["resp"])
    r = r[r.label.isin(cfg["o2_device_labels_resp"])][["stay_id", "t_h", "value"]]
    d = pd.concat([n, r]).dropna(subset=["value"])
    d["level"] = first_match(d.value.str.strip(), cfg["o2_device_levels"])
    d["rank"] = d.level.map(LEVEL_RANK)
    d["h"] = np.floor(d.t_h).astype(int)
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eicu-dir", default=os.path.expanduser("~/physionet.org/files/eicu-crd/2.0"))
    ap.add_argument("--work-dir", default=os.path.join(os.environ.get("SCRATCH", "."), "mon-work-eicu"))
    ap.add_argument("--items", default="config/mon/items_eicu.yaml")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--memory-gb", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0, help="random subset of this many stays (test runs)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = yaml.safe_load(open(a.items))
    work = Path(a.work_dir)
    cache, outd = work / "cache", work / "eicu"
    for d in (work, cache, outd):
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o700)
    tmp = os.environ.get("SLURM_TMPDIR", str(work / "duckdb_tmp"))
    con = duckdb.connect(config={"threads": a.threads, "memory_limit": f"{a.memory_gb}GB", "temp_directory": tmp})
    raw = Raw(con, Path(a.eicu_dir), cache)
    t0 = time.time()

    cohort, funnel = build_cohort(con, raw, cfg, a.limit)
    con.register("coh", cohort[["stay_id", "end_h"]])
    log.info("cohort: %d stays", len(cohort))
    p = extract_raw(raw, cfg)
    end = cohort.set_index("stay_id").end_h

    num = hourly_numeric(raw, p, cfg)
    parts = []
    # O2 support level, raised to invasive in hours with ventilator settings charted
    dev = device_levels(p, cfg)
    rs = pd.read_parquet(p["resp"])
    vent_set = rs[rs.label.isin(cfg["resp_vent_labels"]) & rs.value.notna()].assign(h=lambda x: np.floor(x.t_h).astype(int))
    tr = pd.read_parquet(p["treatment"]).assign(h=lambda x: np.floor(x.t_h).astype(int))
    tr_vent = tr[tr.txt.str.contains(cfg["treatment_vent_regex"]) & ~tr.txt.str.contains(cfg["treatment_vent_exclude_regex"])]
    vent_hours = pd.concat([dev[dev.level == "invasive"][["stay_id", "h"]], vent_set[["stay_id", "h"]],
                            tr_vent[["stay_id", "h"]]])
    sup_h = pd.concat([dev[["stay_id", "h", "rank"]], vent_set[["stay_id", "h"]].assign(rank=4)])
    parts.append(sup_h.groupby(["stay_id", "h"])["rank"].max().rename("o2_support"))
    # NIV and RRT hours
    niv_hours = pd.concat([dev[dev.level == "niv"][["stay_id", "h"]],
                           tr[tr.txt.str.contains(cfg["treatment_niv_regex"])][["stay_id", "h"]]])
    io = pd.read_parquet(p["io"])
    io["h"] = np.floor(io.t_h).astype(int)
    lab_io = (io.celllabel.fillna("") + " " + io.cellpath.fillna("")).str.lower()
    rrt_hours = pd.concat([tr[tr.txt.str.contains(cfg["treatment_rrt_regex"])][["stay_id", "h"]],
                           io[io.celllabel.fillna("").str.lower().str.contains(cfg["rrt_io_regex"])][["stay_id", "h"]]])
    off_hours = dev[dev.level.isin(["none", "o2", "hfnc", "niv"])][["stay_id", "h"]]
    intervals = {"invasive_vent": vent_intervals(vent_hours, off_hours, cfg["vent_merge_gap_h"]),
                 "niv": hours_to_intervals(niv_hours, cfg["niv_merge_gap_h"]),
                 "rrt": hours_to_intervals(rrt_hours, cfg["rrt_merge_gap_h"])}
    for k, iv in intervals.items():
        e = expand_hours(iv, end)
        parts.append(e.groupby(["stay_id", "h"]).size().gt(0).astype("int8").rename(f"proc_{k}"))
    # Vasopressors (NE-equivalent, time-weighted mean in the hour) and sedation
    inf = pd.read_parquet(p["infusion"])
    vr, vaso_units = vaso_rows(inf, cohort, cfg)
    ve = expand_hours(vr, end)
    ve["dose_h"] = np.nan_to_num(ve.ne_eq) * ve.ov
    parts.append(ve.groupby(["stay_id", "h"]).dose_h.sum().rename("ne_eq_dose"))
    sed = infusion_intervals(inf[inf.rate.fillna(0) > 0], cfg["sedation"], cfg["max_hold_h"])
    for grp, _ in cfg["sedation"]:
        se = expand_hours(sed[sed.drug == grp], end)
        parts.append(se.groupby(["stay_id", "h"]).size().gt(0).astype("int8").rename(f"sed_{grp}"))
    # Urine and fluids (mL charted in the hour)
    out_path = io.cellpath.fillna("").str.lower().str.contains("output")
    urine = io[out_path & lab_io.str.contains(cfg["urine_regex"]) & ~lab_io.str.contains(cfg["urine_exclude_regex"])
               & io.x.between(0, 5000)]
    parts.append(urine.groupby(["stay_id", "h"]).x.sum().rename("urine_ml"))
    intake = io[io.cellpath.fillna("").str.lower().str.contains("intake") & io.x.between(0, 5000)]
    lab_in = intake.celllabel.fillna("").str.lower()
    cry = intake[lab_in.str.contains(cfg["crystalloid_regex"]) & ~lab_in.str.contains(cfg["crystalloid_exclude_regex"])]
    alb = intake[lab_in.str.contains(cfg["albumin_regex"])]
    parts.append(cry.groupby(["stay_id", "h"]).x.sum().rename("fluid_crystalloid_ml"))
    parts.append(alb.groupby(["stay_id", "h"]).x.sum().rename("fluid_albumin_ml"))
    trt = pd.concat(parts, axis=1)

    grid = pd.DataFrame({"stay_id": np.repeat(cohort.stay_id.to_numpy(), np.floor(cohort.end_h).astype(int) + 1)})
    grid["h"] = grid.groupby("stay_id").cumcount()
    hourly = grid.set_index(["stay_id", "h"]).join(num).join(trt)
    for c in [c for c in hourly.columns if c.startswith(("sed_", "proc_"))] + ["ne_eq_dose"]:
        hourly[c] = hourly[c].fillna(0)
    hourly = hourly.reset_index()

    # Comfort care, ESRD
    comfort = con.execute(f"""
        SELECT TRY_CAST(patientunitstayid AS BIGINT) AS stay_id, min(TRY_CAST(cplitemoffset AS DOUBLE)) / 60.0 AS comfort_h
        FROM {raw.src('carePlanGeneral')} WHERE cplitemvalue IN ({sql_list(cfg['comfort_values'])}) GROUP BY 1""").df()
    cohort["comfort_h"] = cohort.stay_id.map(comfort.set_index("stay_id").comfort_h)
    esrd = set(con.execute(f"""
        SELECT DISTINCT TRY_CAST(patientunitstayid AS BIGINT) FROM {raw.src('diagnosis')}
        WHERE regexp_matches(icd9code, '{cfg['esrd_icd_regex']}')
        UNION SELECT DISTINCT TRY_CAST(patientunitstayid AS BIGINT) FROM {raw.src('pastHistory')}
        WHERE regexp_matches(lower(pasthistorypath), '{cfg['esrd_history_regex']}')""").fetchnumpy()
        .popitem()[1].tolist())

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
    o["esrd"] = o.index.isin(esrd)
    o["t_rrt_new"] = (ri.t_new.reindex(o.index) if len(ri) else pd.Series(np.nan, index=o.index)).where(~o.esrd)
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
    o["comfort_h"] = c.comfort_h
    o["comfort_before_end"] = c.comfort_h.lt(o.censor_h).fillna(False)
    o["split"] = "external"
    o["llm_rank"] = -1
    o = o.reset_index()

    hourly.to_parquet(cache / "hourly.parquet", index=False)
    cohort.drop(columns=["death_h"]).to_parquet(cache / "cohort.parquet", index=False)
    o.to_parquet(cache / "outcomes.parquet", index=False)
    vr.to_parquet(cache / "vaso_intervals.parquet", index=False)

    summary = {
        "funnel": funnel, "stays": sup(len(cohort)), "hourly_rows": int(len(hourly)),
        "observed_share_by_column": {k: round(float(hourly[k].notna().mean()), 4)
                                     for k in hourly.columns if k not in ("stay_id", "h")},
        "nonzero_share": {k: round(float((hourly[k] > 0).mean()), 4)
                          for k in hourly.columns if k.startswith(("sed_", "proc_", "ne_eq", "fluid_", "urine"))},
        "weight_missing_share": round(float(cohort.weight_kg.isna().mean()), 4),
        "vasopressor_units": vaso_units,
        "o2_device_levels": {k: sup(v) for k, v in dev.level.value_counts().items()},
        "o2_device_unmatched_top": {k: sup(v) for k, v in dev[dev.level == "o2"].value.str.strip().str.lower()
                                    .value_counts().head(15).items()},
        "interval_counts": {k: sup(len(v)) for k, v in intervals.items()},
        "comfort_stays": sup(cohort.comfort_h.notna().sum()), "esrd_stays": sup(o.esrd.sum()),
        "events": {"composite": sup(o.composite_t.notna().sum()),
                   "first_hour_excluded": sup(o.first_hour_event.sum()),
                   "in_analysis": sup((o.composite_t.notna() & ~o.first_hour_event).sum()),
                   "first_component": {k: sup(v) for k, v in o.composite_first.value_counts().items()},
                   "any_component": {k: sup(o[k].notna().sum()) for k in
                                     ["t_vaso_new", "t_vaso_esc_0.1", "t_vent_new", "t_rrt_new", "t_death"]},
                   "esc_0.05": sup(o.composite_t_esc005.notna().sum()), "esc_0.2": sup(o.composite_t_esc02.notna().sum()),
                   "on_at_24": {f: sup(o[f].sum()) for f in ("vaso_on24", "vent_on24", "rrt_on24")}},
        "hospitals": sup(cohort.hospitalid.nunique()),
        "seconds": round(time.time() - t0),
    }
    (outd / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log.info("eICU: %d stays, %d hourly rows; total %.0f s", len(cohort), len(hourly), time.time() - t0)


if __name__ == "__main__":
    main()
