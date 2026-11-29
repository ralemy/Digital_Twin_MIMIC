"""Phase 1: outcome events and patient splits (docs/summary.md).

Reads the caches written by mon/extract.py (cohort.parquet, raw_input.parquet,
raw_proc.parquet) and diagnoses_icd. Writes <work>/cache/outcomes.parquet,
one row per stay. It holds:
- t_* columns: time of each component, in hours from ICU admission, or NaN;
- composite_t and composite_first: the primary composite and its first
  component. Escalation threshold 0.1; RRT in ESRD patients is not an event;
- composite_t_esc005 and composite_t_esc02: sensitivity variants;
- vaso_only_t: the secondary outcome (new start of the dissertation's five drugs);
- censor_h = min(end_h, composite_t): end of monitoring;
- first_hour_event: first event in (24, 25], excluded from event analyses;
- comfort_before_end: comfort-measures code status before censor_h (sensitivity analysis);
- split: train / calib / tune / test (60/10/10/20), stratified by event status, seed 42;
- llm_rank: a random rank within each split. The LLM subset of a split is the
  rows with llm_rank < N, so the subset size can be set later without
  redrawing it.

Only an aggregate summary is written (<work>/outcomes/summary.json).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from mon.phase0_counts import (DEATH_GRACE_H, DISSERTATION_DRUGS, ESCALATION_X, ESRD_ICD, MAX_H, RRT_ITEMS,
                               VASO_ITEMS, VENT_INVASIVE, WARMUP_H, find, interval_events, ne_rate, sup,
                               vaso_events)

log = logging.getLogger("mon.outcomes")

PRIMARY_X = 0.1
AT_RISK_START_H = 25
SPLITS = [("train", 0.6), ("calib", 0.1), ("tune", 0.1), ("test", 0.2)]
SEED = 42


def esrd_hadm(mimic: Path, hadm_ids: pd.Series) -> set:
    dx = find(mimic, "hosp", "diagnoses_icd")
    con = duckdb.connect()
    con.register("h", pd.DataFrame({"hadm_id": hadm_ids.unique()}))
    like = " OR ".join(f"d.icd_code LIKE '{c}%'" for c in ESRD_ICD)
    return set(con.execute(f"""SELECT DISTINCT d.hadm_id FROM read_csv_auto('{dx}', types={{'icd_code': 'VARCHAR'}}) d
                               JOIN h USING (hadm_id) WHERE {like}""").df().hadm_id)


def assign_splits(df: pd.DataFrame, strat: pd.Series) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    split = pd.Series(index=df.index, dtype=object)
    for _, idx in df.groupby(np.asarray(strat)).groups.items():
        idx = np.array(list(idx))
        rng.shuffle(idx)
        cuts = np.round(np.cumsum([f for _, f in SPLITS]) * len(idx)).astype(int)
        start = 0
        for (name, _), stop in zip(SPLITS, cuts):
            split.loc[idx[start:stop]] = name
            start = stop
    out = pd.DataFrame({"split": split})
    out["llm_rank"] = -1
    for name, _ in SPLITS:
        idx = out.index[out.split == name].to_numpy()
        out.loc[idx, "llm_rank"] = rng.permutation(len(idx))
    return out


def build(work: Path, mimic: Path) -> tuple[pd.DataFrame, dict]:
    cache = work / "cache"
    c = pd.read_parquet(cache / "cohort.parquet").set_index("stay_id")
    end_h = c.end_h
    inp = pd.read_parquet(cache / "raw_input.parquet")
    vr = inp[inp.itemid.isin(list(VASO_ITEMS))].copy()
    vr["ne_eq"], _ = ne_rate(vr)
    proc = pd.read_parquet(cache / "raw_proc.parquet")

    va = vaso_events(vr, end_h).set_index("stay_id")
    vd = vaso_events(vr, end_h, DISSERTATION_DRUGS).set_index("stay_id")
    ve = interval_events(proc, VENT_INVASIVE, end_h, first_ever=False).set_index("stay_id")
    rr = interval_events(proc, RRT_ITEMS, end_h, first_ever=True).set_index("stay_id")

    o = pd.DataFrame(index=c.index)
    o["subject_id"] = c.subject_id
    o["end_h"] = end_h
    o["anchor_year_group"] = c.anchor_year_group
    o["t_vaso_new"] = va.t_new.reindex(o.index)
    for x in ESCALATION_X:
        o[f"t_vaso_esc_{x}"] = va[f"t_esc_{x}"].reindex(o.index)
    o["t_vent_new"] = ve.t_new.reindex(o.index)
    o["esrd"] = c.hadm_id.isin(esrd_hadm(mimic, c.hadm_id))
    o["t_rrt_new"] = rr.t_new.reindex(o.index).where(~o.esrd)
    dt = (pd.to_datetime(c.deathtime) - pd.to_datetime(c.intime)).dt.total_seconds() / 3600.0
    o["t_death"] = dt.where((dt > WARMUP_H) & (dt <= np.minimum(c.los_h + DEATH_GRACE_H, MAX_H)))
    o["vaso_only_t"] = vd.t_new.reindex(o.index)
    for flag, src in (("vaso_on24", va), ("vent_on24", ve), ("rrt_on24", rr)):
        o[flag] = src.on_at_24.reindex(o.index).fillna(False).astype(bool)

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

    o = o.join(assign_splits(o, o.composite_t.notna()))

    summ = {"stays": sup(len(o)), "splits": {}}
    for name, _ in SPLITS:
        d = o[o.split == name]
        summ["splits"][name] = {
            "patients": sup(len(d)),
            "composite_events": sup(d.composite_t.notna().sum()),
            "first_hour_events_excluded": sup(d.first_hour_event.sum()),
            "events_in_analysis": sup((d.composite_t.notna() & ~d.first_hour_event).sum()),
            "comfort_before_end": sup(d.comfort_before_end.sum()),
            "monitored_hours_from_25": int((d.censor_h - AT_RISK_START_H).clip(lower=0).sum()),
        }
    summ["composite_first_component"] = {k: sup(v) for k, v in o.composite_first.value_counts().items()}
    summ["variants"] = {"esc_0.05": sup(o.composite_t_esc005.notna().sum()),
                        "esc_0.2": sup(o.composite_t_esc02.notna().sum()),
                        "vaso_only": sup(o.vaso_only_t.notna().sum())}
    summ["esrd_patients"] = sup(o.esrd.sum())
    return o.reset_index(), summ


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mimic-dir", default=os.environ.get("DT_MIMIC_DIR"))
    ap.add_argument("--work-dir", default=os.path.join(os.environ.get("SCRATCH", "."), "mon-work"))
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    work = Path(a.work_dir)
    o, summ = build(work, Path(a.mimic_dir))
    o.to_parquet(work / "cache" / "outcomes.parquet", index=False)
    outd = work / "outcomes"
    outd.mkdir(exist_ok=True)
    os.chmod(outd, 0o700)
    (outd / "summary.json").write_text(json.dumps(summ, indent=2, default=str))
    log.info("outcomes: %d stays; summary written", len(o))


if __name__ == "__main__":
    main()
