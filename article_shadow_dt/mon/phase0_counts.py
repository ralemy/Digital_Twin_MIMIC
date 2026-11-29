"""Phase 0 of the monitoring study (docs/summary.md).

This script:
- builds the cohort;
- finds the outcome events from treatment and administrative tables;
- writes AGGREGATE counts only (JSON and markdown) for choosing the outcome
  definitions and judging statistical power.

Patient-level intermediate files go to <work>/cache (private scratch). They
are never printed or logged. Counts from 1 to 10 are shown as "<11" in the
reports (small-cell suppression).

Run as a Slurm CPU job: jobs/mon/phase0_counts.sh.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

log = logging.getLogger("mon.phase0")

# --- Definitions -----------------------------------------------------------
# The vasopressor item IDs (MIMIC-IV 3.1 d_items) and the norepinephrine-
# equivalent factors follow Goradia S. et al., "Vasopressor dose equivalence:
# a scoping review and suggested formula", J Crit Care 2021;61:233-240.
# Factors multiply a rate in the stated unit to give NE-equivalent ug/kg/min.
VASO_ITEMS = {
    221906: "norepinephrine",
    221289: "epinephrine", 229617: "epinephrine",
    221749: "phenylephrine", 229630: "phenylephrine", 229631: "phenylephrine", 229632: "phenylephrine",
    221662: "dopamine",
    222315: "vasopressin",
    229709: "angiotensin_ii", 229764: "angiotensin_ii",
}
DISSERTATION_DRUGS = {"norepinephrine", "epinephrine", "phenylephrine", "dopamine", "vasopressin"}
NE_FACTOR = {  # (drug, rate unit) -> factor; "/kg" units are per kg already
    ("norepinephrine", "mcg/kg/min"): 1.0,
    ("epinephrine", "mcg/kg/min"): 1.0,
    ("phenylephrine", "mcg/kg/min"): 0.1,
    ("dopamine", "mcg/kg/min"): 0.01,
    ("vasopressin", "units/min"): 2.5,          # 0.04 U/min ~ 0.1 NE
    ("vasopressin", "units/hour"): 2.5 / 60.0,
    ("angiotensin_ii", "ng/kg/min"): 0.01,     # 10 ng/kg/min ~ 0.1 NE
}
# Rates per minute without /kg are divided by the row's patientweight first.
PER_WEIGHT = {("norepinephrine", "mcg/min"): 1.0, ("epinephrine", "mcg/min"): 1.0,
              ("phenylephrine", "mcg/min"): 0.1, ("dopamine", "mcg/min"): 0.01}

VENT_INVASIVE = [225792]                                   # procedureevents "Invasive Ventilation"
RRT_ITEMS = [225802, 225803, 225805, 225809, 225955, 225441]  # CRRT/CVVHD/PD/CVVHDF/SCUF/HD
ESRD_ICD = ("N186", "5856", "Z992", "V4511")               # end-stage renal disease / dialysis status

WARMUP_H = 24          # monitoring starts here
MAX_H = 14 * 24        # monitoring cap
MIN_LOS_H = 30
LOOKBACK_NEW_H = 6     # "new" = absent in the previous 6 h
DEATH_GRACE_H = 6      # deaths up to 6 h after ICU discharge count as ICU deaths
GRID = 6               # 10-minute grid for vasopressor rates
ESCALATION_X = [0.05, 0.1, 0.2]
PRIMARY_X = 0.1
TEST_SHARE = 0.20


def sup(n: int) -> int | str:
    """Small-cell suppression for reported counts."""
    n = int(n)
    return "<11" if 0 < n < 11 else n


def find(root: Path, sub: str, name: str) -> str:
    for ext in (".csv.gz", ".csv"):
        p = root / sub / f"{name}{ext}"
        if p.exists():
            return str(p)
    raise FileNotFoundError(f"{sub}/{name}.csv(.gz) not found under {root}")


# --- Extraction (DuckDB) ---------------------------------------------------
def build_cohort(con, mimic: Path) -> tuple[pd.DataFrame, dict]:
    icu, pat, adm = find(mimic, "icu", "icustays"), find(mimic, "hosp", "patients"), find(mimic, "hosp", "admissions")
    df = con.execute(f"""
        WITH s AS (
          SELECT i.subject_id, i.hadm_id, i.stay_id, i.intime, i.outtime,
                 p.anchor_age + (year(i.intime) - p.anchor_year) AS age,
                 p.anchor_year_group,
                 a.deathtime, a.hospital_expire_flag,
                 row_number() OVER (PARTITION BY i.subject_id ORDER BY i.intime) AS rn
          FROM read_csv_auto('{icu}') i
          JOIN read_csv_auto('{pat}') p USING (subject_id)
          JOIN read_csv_auto('{adm}') a USING (subject_id, hadm_id)
        )
        SELECT *, date_diff('second', intime, outtime) / 3600.0 AS los_h FROM s
    """).df()
    funnel = {"icu_stays": len(df)}
    df = df[df.rn == 1]
    funnel["first_stay_per_patient"] = len(df)
    df = df[df.age >= 18]
    funnel["adult"] = len(df)
    df = df[df.los_h >= MIN_LOS_H].copy()
    funnel[f"los_ge_{MIN_LOS_H}h"] = len(df)
    df["end_h"] = np.minimum(df.los_h, MAX_H)
    return df.drop(columns="rn").reset_index(drop=True), funnel


def extract_rows(con, mimic: Path, cohort: pd.DataFrame, cache: Path) -> dict[str, pd.DataFrame]:
    con.register("coh", cohort[["stay_id", "hadm_id", "intime"]])
    ie, pe, dx = find(mimic, "icu", "inputevents"), find(mimic, "icu", "procedureevents"), find(mimic, "hosp", "diagnoses_icd")
    vaso_ids = ",".join(map(str, VASO_ITEMS))
    out = {}
    q = {
        "vaso_rows": f"""
            SELECT e.stay_id, e.itemid, e.rate, e.rateuom, e.patientweight,
                   date_diff('second', c.intime, e.starttime) / 3600.0 AS s_h,
                   date_diff('second', c.intime, e.endtime) / 3600.0 AS e_h
            FROM read_csv_auto('{ie}') e JOIN coh c USING (stay_id)
            WHERE e.itemid IN ({vaso_ids})""",
        "proc_rows": f"""
            SELECT e.stay_id, e.itemid,
                   date_diff('second', c.intime, e.starttime) / 3600.0 AS s_h,
                   date_diff('second', c.intime, e.endtime) / 3600.0 AS e_h
            FROM read_csv_auto('{pe}') e JOIN coh c USING (stay_id)
            WHERE e.itemid IN ({",".join(map(str, VENT_INVASIVE + RRT_ITEMS))})""",
        "esrd_hadm": f"""
            SELECT DISTINCT d.hadm_id FROM read_csv_auto('{dx}', types={{'icd_code': 'VARCHAR'}}) d
            JOIN coh c USING (hadm_id)
            WHERE {" OR ".join(f"d.icd_code LIKE '{c}%'" for c in ESRD_ICD)}""",
    }
    for name, sql in q.items():
        t0 = time.time()
        path = cache / f"{name}.parquet"
        con.execute(f"COPY ({sql}) TO '{path}' (FORMAT PARQUET)")
        out[name] = pd.read_parquet(path)
        log.info("%s: %d rows in %.0f s", name, len(out[name]), time.time() - t0)
    return out


# --- Event detection -------------------------------------------------------
def ne_rate(rows: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    drug = rows.itemid.map(VASO_ITEMS)
    key = list(zip(drug, rows.rateuom))
    f = np.array([NE_FACTOR.get(k, np.nan) for k in key])
    w = np.array([PER_WEIGHT.get(k, np.nan) for k in key])
    rate = rows.rate.to_numpy(dtype=float)
    ne = np.where(~np.isnan(f), rate * f, rate * w / rows.patientweight.to_numpy(dtype=float))
    units = (pd.DataFrame({"drug": drug, "rateuom": rows.rateuom.fillna("none"),
                           "converted": ~np.isnan(ne) & rows.rate.notna()})
             .value_counts().rename("rows").reset_index())
    return pd.Series(ne, index=rows.index), units


def vaso_events(rows: pd.DataFrame, end_h: pd.Series, drugs: set[str] | None = None) -> pd.DataFrame:
    """Per stay:
    - on_at_24: on a vasopressor at hour 24;
    - t_new: first new vasopressor start in (24, end];
    - t_esc_<X>: first escalation by at least X in (24, end].

    Uses infusions only (rate present). "New" means no vasopressor in the
    previous 6 h. Escalation is NE-eq(t) - min NE-eq over (t-6h, t) >= X,
    with that minimum > 0.
    """
    r = rows[rows.rate.notna() & (rows.rate > 0) & (rows.e_h > rows.s_h)]
    if drugs is not None:
        r = r[r.itemid.map(VASO_ITEMS).isin(drugs)]
    n = (MAX_H + LOOKBACK_NEW_H + 2) * GRID
    lb = LOOKBACK_NEW_H * GRID
    res = []
    for sid, g in r.groupby("stay_id", sort=False):
        tot = np.zeros(n + 1)
        on = np.zeros(n + 1)
        s = np.clip(np.ceil(g.s_h.to_numpy() * GRID).astype(int), 0, n)
        e = np.clip(np.ceil(g.e_h.to_numpy() * GRID).astype(int), 0, n)
        ne = np.nan_to_num(g["ne_eq"].to_numpy(), nan=0.0)
        np.add.at(tot, s, ne); np.add.at(tot, e, -ne)
        np.add.at(on, s, 1); np.add.at(on, e, -1)
        tot, on = np.cumsum(tot)[:n], np.cumsum(on)[:n] > 0
        lo, hi = WARMUP_H * GRID + 1, int(math.floor(end_h[sid] * GRID))
        row = {"stay_id": sid, "on_at_24": bool(on[WARMUP_H * GRID])}
        idx = np.arange(n)
        inwin = (idx >= lo) & (idx <= hi)
        # any infusion over the previous lb grid points [i-lb, i-1]
        prev_any = pd.Series(on.astype(int)).rolling(lb, min_periods=1).max().shift(1).fillna(0).to_numpy() > 0
        # minimum NE-eq rate over the same window
        prev_min = pd.Series(tot).rolling(lb, min_periods=lb).min().shift(1).to_numpy()
        first = lambda m: (np.argmax(m) / GRID) if m.any() else None
        row["t_new"] = first(inwin & on & ~prev_any)
        for x in ESCALATION_X:
            row[f"t_esc_{x}"] = first(inwin & on & (prev_min > 1e-6) & (tot - prev_min >= x - 1e-9))
        res.append(row)
    return pd.DataFrame(res)


def interval_events(rows: pd.DataFrame, items: list[int], end_h: pd.Series, first_ever: bool) -> pd.DataFrame:
    """Per stay: on_at_24 and t_new, the first start in (24, end] that is new.

    With first_ever=False, a start is new if no interval covers the previous
    6 h. With first_ever=True, the stay must have no earlier start at all.
    """
    r = rows[rows.itemid.isin(items)].sort_values(["stay_id", "s_h"])
    res = []
    for sid, g in r.groupby("stay_id", sort=False):
        s, e = g.s_h.to_numpy(), g.e_h.to_numpy()
        on24 = bool(((s <= WARMUP_H) & (e > WARMUP_H)).any())
        t_new = None
        for j in range(len(s)):
            if not (WARMUP_H < s[j] <= end_h[sid]):
                continue
            prior = slice(0, j)
            if first_ever:
                ok = j == 0 or not (s[prior] < s[j]).any()
            else:
                ok = not ((s[prior] < s[j]) & (e[prior] > s[j] - LOOKBACK_NEW_H)).any()
            if ok:
                t_new = float(s[j])
                break
        res.append({"stay_id": sid, "on_at_24": on24, "t_new": t_new})
    return pd.DataFrame(res)


# --- Reporting -------------------------------------------------------------
def time_bins(t: pd.Series) -> dict:
    bins = [(24, 25), (25, 48), (48, 72), (72, 120), (120, MAX_H)]
    return {f"({a},{b}]": sup(((t > a) & (t <= b)).sum()) for a, b in bins}


def ci_halfwidth(n_events: float, p: float) -> float | None:
    return None if n_events <= 0 else round(1.96 * math.sqrt(p * (1 - p) / n_events), 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mimic-dir", default=os.environ.get("DT_MIMIC_DIR"))
    ap.add_argument("--work-dir", default=os.path.join(os.environ.get("SCRATCH", "."), "mon-work"))
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--memory-gb", type=int, default=12)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    mimic, work = Path(a.mimic_dir), Path(a.work_dir)
    cache, outd = work / "cache", work / "phase0"
    for d in (work, cache, outd):
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o700)
    tmp = os.environ.get("SLURM_TMPDIR", str(work / "duckdb_tmp"))
    con = duckdb.connect(config={"threads": a.threads, "memory_limit": f"{a.memory_gb}GB", "temp_directory": tmp})

    t0 = time.time()
    cohort, funnel = build_cohort(con, mimic)
    cohort.to_parquet(cache / "cohort.parquet")
    log.info("cohort: %d stays (%.0f s)", len(cohort), time.time() - t0)
    rows = extract_rows(con, mimic, cohort, cache)
    end_h = cohort.set_index("stay_id").end_h

    vr = rows["vaso_rows"].copy()
    vr["ne_eq"], unit_table = ne_rate(vr)
    t1 = time.time()
    vaso_all = vaso_events(vr, end_h)
    vaso_diss = vaso_events(vr, end_h, DISSERTATION_DRUGS)[["stay_id", "on_at_24", "t_new"]]
    vent = interval_events(rows["proc_rows"], VENT_INVASIVE, end_h, first_ever=False)
    rrt = interval_events(rows["proc_rows"], RRT_ITEMS, end_h, first_ever=True)
    log.info("event detection: %.0f s", time.time() - t1)

    c = cohort.set_index("stay_id")
    ev = pd.DataFrame(index=c.index)
    ev["vaso_on24"] = vaso_all.set_index("stay_id").on_at_24.reindex(ev.index).fillna(False).astype(bool)
    ev["vaso_new"] = vaso_all.set_index("stay_id").t_new.reindex(ev.index)
    for x in ESCALATION_X:
        ev[f"vaso_esc_{x}"] = vaso_all.set_index("stay_id")[f"t_esc_{x}"].reindex(ev.index)
    ev["vasodiss_on24"] = vaso_diss.set_index("stay_id").on_at_24.reindex(ev.index).fillna(False).astype(bool)
    ev["vasodiss_new"] = vaso_diss.set_index("stay_id").t_new.reindex(ev.index)
    ev["vent_on24"] = vent.set_index("stay_id").on_at_24.reindex(ev.index).fillna(False).astype(bool)
    ev["vent_new"] = vent.set_index("stay_id").t_new.reindex(ev.index)
    ev["rrt_on24"] = rrt.set_index("stay_id").on_at_24.reindex(ev.index).fillna(False).astype(bool)
    ev["rrt_new"] = rrt.set_index("stay_id").t_new.reindex(ev.index)
    dt = (pd.to_datetime(c.deathtime) - pd.to_datetime(c.intime)).dt.total_seconds() / 3600.0
    ev["death"] = dt.where((dt > WARMUP_H) & (dt <= np.minimum(c.los_h + DEATH_GRACE_H, MAX_H)))
    ev["esrd"] = c.hadm_id.isin(set(rows["esrd_hadm"].hadm_id))
    ev["year_group"] = c.anchor_year_group
    ev["end_h"] = c.end_h

    comps = {"vaso_new": "vaso_new", "vaso_escalation": f"vaso_esc_{PRIMARY_X}",
             "vent_new": "vent_new", "rrt_new": "rrt_new", "death": "death"}
    tcols = ev[list(comps.values())].astype(float)
    ev["composite_t"] = tcols.min(axis=1)
    first_idx = np.argmin(tcols.fillna(np.inf).to_numpy(), axis=1)
    ev["composite_first"] = pd.Series(np.array(list(comps.values()))[first_idx], index=ev.index).where(
        ev.composite_t.notna())
    ev["censor_h"] = np.minimum(ev.end_h, ev.composite_t.fillna(np.inf))
    mon_h = (ev.censor_h - WARMUP_H).clip(lower=0)

    n = len(ev)
    n_comp = int(ev.composite_t.notna().sum())
    per_day = n_comp / (mon_h.sum() / 24)
    exp_test = n_comp * TEST_SHARE

    # Variants of the escalation threshold X
    esc_variants = {}
    for x in ESCALATION_X:
        tx = ev[[comps["vaso_new"], f"vaso_esc_{x}", "vent_new", "rrt_new", "death"]].min(axis=1)
        esc_variants[str(x)] = {"escalation_events": sup(ev[f"vaso_esc_{x}"].notna().sum()),
                                "composite_events": sup(tx.notna().sum())}
    # Composite without RRT among ESRD patients (routine dialysis is not deterioration)
    rrt_ok = ev.rrt_new.where(~ev.esrd)
    tx = pd.concat([ev.vaso_new, ev[f"vaso_esc_{PRIMARY_X}"], ev.vent_new, rrt_ok, ev.death], axis=1).min(axis=1)

    # Secondary: the dissertation's label (start in (24, 48], not on a vasopressor in the first 24 h)
    first24 = vr[vr.itemid.map(VASO_ITEMS).isin(DISSERTATION_DRUGS) & (vr.s_h <= WARMUP_H)].stay_id.unique()
    not_on_first24 = ~ev.index.isin(first24)
    diss_24_48 = ev.vasodiss_new.where(not_on_first24)
    diss_24_48 = diss_24_48[(diss_24_48 > 24) & (diss_24_48 <= 48)]

    report = {
        "generated": time.strftime("%Y-%m-%d %H:%M"),
        "definitions": {
            "warmup_h": WARMUP_H, "max_h": MAX_H, "min_los_h": MIN_LOS_H,
            "new_lookback_h": LOOKBACK_NEW_H, "death_grace_h": DEATH_GRACE_H,
            "primary_escalation_x_ne_ugkgmin": PRIMARY_X,
            "vent": "procedureevents 225792 (Invasive Ventilation)",
            "rrt": "procedureevents 225802/225803/225805/225809/225955/225441, first ever in the stay",
            "ne_equivalents": "Goradia et al., J Crit Care 2021",
        },
        "funnel": {k: sup(v) for k, v in funnel.items()},
        "monitoring": {
            "patients": sup(n),
            "monitored_patient_hours": int(mon_h.sum()),
            "median_monitored_h": round(float(mon_h.median()), 1),
            "on_at_hour_24": {"vasopressor": sup(ev.vaso_on24.sum()), "invasive_vent": sup(ev.vent_on24.sum()),
                              "rrt": sup(ev.rrt_on24.sum())},
        },
        "events_any_time_in_window": {k: sup(ev[v].notna().sum()) for k, v in comps.items()},
        "composite": {
            "patients_with_event": sup(n_comp),
            "share": round(n_comp / n, 4),
            "per_monitored_patient_day": round(per_day, 4),
            "first_component": {k: sup((ev.composite_first == v).sum()) for k, v in comps.items()},
            "time_bins_h": time_bins(ev.composite_t.dropna()),
            "expected_test_events": round(exp_test),
            "test_sensitivity_ci95_halfwidth": {"p=0.5": ci_halfwidth(exp_test, 0.5),
                                                "p=0.7": ci_halfwidth(exp_test, 0.7)},
            "excluding_rrt_in_esrd": sup(tx.notna().sum()),
        },
        "escalation_threshold_variants": esc_variants,
        "rrt": {"new_rrt_events": sup(ev.rrt_new.notna().sum()),
                "of_which_esrd": sup((ev.rrt_new.notna() & ev.esrd).sum()),
                "esrd_patients": sup(ev.esrd.sum())},
        "secondary_vasopressor_only": {
            "new_start_in_window": sup(ev.vasodiss_new.notna().sum()),
            "dissertation_label_24_48h": sup(len(diss_24_48)),
            "dissertation_label_eligible": sup(int(not_on_first24.sum())),
            "excluded_on_vasopressor_first_24h": sup(int((~not_on_first24).sum())),
        },
        "by_anchor_year_group": {
            g: {"patients": sup(len(d)), "composite_events": sup(d.composite_t.notna().sum())}
            for g, d in ev.groupby("year_group")
        },
        "vasopressor_rate_units": [
            {**r, "rows": sup(r["rows"])} for r in unit_table.to_dict("records")
        ],
        "llm_load_estimate": {
            "forecast_origins_all_patients": int(mon_h.sum()),
            "forecast_origins_test_split": int(mon_h.sum() * TEST_SHARE),
        },
    }
    (outd / "phase0_counts.json").write_text(json.dumps(report, indent=2, default=str))
    write_markdown(report, outd / "phase0_counts.md")
    log.info("wrote %s and .md (total %.0f s)", outd / "phase0_counts.json", time.time() - t0)


def write_markdown(r: dict, path: Path) -> None:
    L = ["# Phase 0: cohort and event counts (aggregate)", "",
         f"Generated {r['generated']}. Counts from 1 to 10 are shown as <11.", "",
         "## Funnel", ""] + [f"- {k}: {v}" for k, v in r["funnel"].items()]
    m = r["monitoring"]
    L += ["", "## Monitoring", "",
          f"- patients: {m['patients']}; monitored patient-hours: {m['monitored_patient_hours']}; "
          f"median monitored hours: {m['median_monitored_h']}",
          f"- on at hour 24: {m['on_at_hour_24']}", "", "## Composite outcome", ""]
    L += [f"- {k}: {v}" for k, v in r["composite"].items()]
    L += ["", "## Each component, any time in the window", ""] + \
         [f"- {k}: {v}" for k, v in r["events_any_time_in_window"].items()]
    for sec in ("escalation_threshold_variants", "rrt", "secondary_vasopressor_only", "by_anchor_year_group",
                "llm_load_estimate"):
        L += ["", f"## {sec.replace('_', ' ').capitalize()}", ""] + [f"- {k}: {v}" for k, v in r[sec].items()]
    L += ["", "## Vasopressor rate units", "", "| drug | unit | converted | rows |", "|---|---|---|---|"]
    L += [f"| {u['drug']} | {u['rateuom']} | {u['converted']} | {u['rows']} |" for u in r["vasopressor_rate_units"]]
    L += ["", "## Definitions", ""] + [f"- {k}: {v}" for k, v in r["definitions"].items()]
    path.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
