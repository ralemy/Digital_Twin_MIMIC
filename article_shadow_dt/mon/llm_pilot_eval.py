"""Evaluation of the LLM risk-assessor pilot (plan v2, section 9, phase 2 gate).

All detectors are scored on the same pilot decision grid (every 3 h, tune
patients with llm_rank < n). A score made at T holds until the next grid
time (T+1, T+2), which is how a 3-hourly assessment would be used, so the
standard hourly evaluation (alerts per patient-day, refractory period) applies
unchanged. Detectors:
- LLM arms (R2, R3): risk_percent; failed answers are counted and scored 0;
- supervised EWS: retrained on the train split exactly as in mon_nonllm_v1;
- NEWS2;
- EWS + LLM: logistic regression on logit(EWS) and logit(LLM risk),
  cross-fitted over 5 patient folds within the pilot.

Metrics: hourly AUROC and AUPRC (event within 6 h), patient AUROC (max score),
and sensitivity at the primary budget (threshold set on the pilot itself, by
alert rate only). Paired patient bootstrap of each LLM detector against EWS.
Also: JSON failure rate, throughput and latency per arm.
Aggregate output only: <work>/results/<run>/pilot.{json,md}.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression

from mon import comparators, evaluate
from mon.incremental_ews import boot_diff
from mon.origins import build_origin_table
from mon.run_nonllm import supervised_ews

log = logging.getLogger("mon.pilot")


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def hold(grid_scores: pd.DataFrame, cols: list[str], step: int) -> pd.DataFrame:
    """Repeat each grid score at T, T+1, ..., T+step-1."""
    parts = []
    for k in range(step):
        g = grid_scores.copy()
        g["T"] = g["T"] + k
        parts.append(g)
    return pd.concat(parts, ignore_index=True)[["stay_id", "T"] + cols]


def metrics(d: pd.DataFrame, col: str, out: pd.DataFrame, cfg: dict) -> dict:
    x = d[["stay_id", "T", col, "composite_t", "censor_h", "first_hour_event"]].rename(columns={col: "score"})
    disc = evaluate.discrimination(x, "score", cfg)          # raw scores (ties count half)
    n_distinct = int(x.score.nunique())
    if n_distinct < 200:
        # Coarse scores (an LLM answering 1%, 4%, 5%, ...) can't hit the budget: every threshold step moves
        # many alerts at once. Break ties with tiny seeded noise, for the budget threshold only, which is
        # equivalent to alerting on a random share of the tied cases.
        gap = np.diff(np.unique(x.score.dropna())).min() if n_distinct > 1 else 1.0
        x = x.assign(score=x.score + np.random.default_rng(7).uniform(0, gap * 0.5, len(x)))
    thr = evaluate.threshold_for_budget(x, "score", cfg["evaluation"]["primary_budget"], cfg)
    s = evaluate.summarize(evaluate.per_patient(x, "score", thr, out, cfg))
    return {"distinct_scores": n_distinct, "sensitivity": s["sensitivity"], "alerts_per_patient_day": s["alerts_per_patient_day"], "ppv": s["ppv"],
            "patient_auroc": disc.get("patient_auroc_max_score"), "hourly_auroc": disc.get("hourly_auroc_event_6h"),
            "hourly_auprc": disc.get("hourly_auprc_event_6h")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=os.path.join(os.environ.get("SCRATCH", "."), "mon-work"))
    ap.add_argument("--config", default="config/mon/monitor.yaml")
    ap.add_argument("--llm-config", default="config/mon/llm_risk.yaml")
    ap.add_argument("--run", default="mon_llm_pilot_v1")
    ap.add_argument("--out-subdir", default="out", help="out or out_smoke")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--max-train-rows", type=int, default=600_000)
    ap.add_argument("--bootstrap", type=int, default=500)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    cfg = yaml.safe_load(open(a.config))
    rcfg = yaml.safe_load(open(a.llm_config))
    step = rcfg["pilot"]["grid_step_h"]
    work = Path(a.work_dir)
    resd = work / "results" / a.run
    resd.mkdir(parents=True, exist_ok=True)
    os.chmod(resd, 0o700)
    out = pd.read_parquet(work / "cache" / "outcomes.parquet")

    # LLM results
    G = None
    ops = {}
    for arm in rcfg["arms"]:
        files = sorted((work / "llm" / a.out_subdir / arm).glob("shard*_part*.parquet"))
        if not files:
            log.warning("no results for arm %s", arm)
            continue
        r = pd.concat([pd.read_parquet(f) for f in files])
        r = r.drop(columns=["rationale", "prompt"], errors="ignore")
        r = r.drop_duplicates(["stay_id", "T"], keep="last")
        ops[arm] = {"answers": int(len(r)), "failed": int(r.error.notna().sum()),
                    "failed_share": round(float(r.error.notna().mean()), 4),
                    "failure_types": r.error.value_counts().to_dict(),
                    "latency_s_median": round(float(r.latency_s.median()), 2),
                    "risk_percent_q10_q50_q90": [round(float(q), 2) for q in r.risk.quantile([.1, .5, .9])]}
        r[f"llm_{arm}"] = r.risk.fillna(0) / 100
        keep_cols = ["stay_id", "T", f"llm_{arm}"]
        if "risk_ev" in r and r.risk_ev.notna().any():
            # Logprob arms: the primary score is the expected risk; the stated answer is kept as llm_<arm>_stated.
            r[f"llm_{arm}_stated"] = r[f"llm_{arm}"]
            r[f"llm_{arm}"] = r.risk_ev.fillna(r.risk).fillna(0) / 100
            keep_cols.append(f"llm_{arm}_stated")
            ops[arm]["ev_missing"] = int(r.risk_ev.isna().sum())
            ops[arm]["ev_mass_median"] = round(float(r.ev_mass.median()), 4)
            ops[arm]["distinct_ev"] = int(r.risk_ev.round(4).nunique())
        G = r[keep_cols] if G is None else G.merge(r[keep_cols], on=["stay_id", "T"], how="inner")
    if G is None:
        raise SystemExit("no LLM results found")
    stays = set(G.stay_id)
    log.info("grid: %d decision times, %d stays", len(G), len(stays))

    # Supervised EWS (train split, as in v1) and NEWS2, on the pilot grid
    split = out.set_index("stay_id").split
    keep = set(split[split == "train"].index) | stays
    cohort = pd.read_parquet(work / "cache" / "cohort.parquet")
    hourly = pd.read_parquet(work / "cache" / "hourly.parquet")
    hourly = hourly[hourly.stay_id.isin(keep)].reset_index(drop=True)
    O = build_origin_table(hourly, cohort, cfg)
    O["split"] = O.stay_id.map(lambda s: "pilot" if s in stays else "train")
    m, feats = supervised_ews(O, out, cfg, a.threads, a.max_train_rows)
    P = O[O.split == "pilot"]
    ews = pd.DataFrame({"stay_id": P.stay_id.to_numpy(), "T": P.t.to_numpy(),
                        "ews": m.predict_proba(P[feats].to_numpy(np.float32))[:, 1]})
    comp = comparators.comparator_scores(hourly[hourly.stay_id.isin(stays)], cfg)[["stay_id", "T", "news2"]]
    del O, hourly
    G = G.merge(ews, on=["stay_id", "T"], how="left").merge(comp, on=["stay_id", "T"], how="left")
    log.info("EWS missing on %d grid rows, NEWS2 on %d", int(G.ews.isna().sum()), int(G.news2.isna().sum()))

    # EWS + LLM, cross-fitted by patient
    W = cfg["evaluation"]["event_window_h"]
    o = out.set_index("stay_id")
    e = G.stay_id.map(o.composite_t).to_numpy()
    y = (~np.isnan(e) & (e > G["T"].to_numpy()) & (e - G["T"].to_numpy() <= W)).astype(int)
    us = np.array(sorted(stays))
    fold = G.stay_id.map(dict(zip(us, np.random.default_rng(42).permutation(len(us)) % 5))).to_numpy()
    llm_cols = [c for c in G.columns if c.startswith("llm_")]
    for c in llm_cols:
        X = np.c_[_logit(G.ews.fillna(G.ews.median()).to_numpy()), _logit(G[c].to_numpy())]
        s = np.full(len(G), np.nan)
        for f in range(5):
            tr, te = fold != f, fold == f
            if y[tr].min() == y[tr].max():
                continue
            s[te] = LogisticRegression(max_iter=1000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        G[f"ews+{c}"] = s

    cols = ["news2", "ews"] + llm_cols + [f"ews+{c}" for c in llm_cols]
    d = evaluate.at_risk(hold(G, cols, step), out, cfg)
    res = {"run": a.run, "generated": time.strftime("%Y-%m-%d %H:%M"), "grid_step_h": step,
           "patients": int(d.stay_id.nunique()), "events": int(d.groupby("stay_id").composite_t.first().notna().sum()),
           "grid_rows": int(len(G)), "operations": ops, "detectors": {}, "vs_ews": {}, "config": rcfg}
    for c in cols:
        res["detectors"][c] = metrics(d.fillna({c: d[c].min()}), c, out, cfg)
    for c in cols:
        if c.startswith(("llm_", "ews+")):
            res["vs_ews"][c] = boot_diff(d.fillna({"ews": d.ews.min()}), "ews", c, cfg, a.bootstrap)
    (resd / "pilot.json").write_text(json.dumps(res, indent=1, default=str))
    L = [f"# LLM risk-assessor pilot: {a.run}", "",
         f"{res['patients']} tune patients, {res['events']} events, {res['grid_rows']} decision times "
         f"(every {step} h; a score holds until the next). Budget {cfg['evaluation']['primary_budget']} alerts per "
         "patient-day (threshold set on the pilot by alert rate). Aggregate metrics only.", "",
         "| detector | sensitivity | alerts/pt-day | PPV | patient AUROC | hourly AUROC | hourly AUPRC |",
         "|---|---|---|---|---|---|---|"]
    for c, r in res["detectors"].items():
        L.append(f"| {c} | {r['sensitivity']} | {r['alerts_per_patient_day']} | {r['ppv']} | {r['patient_auroc']} | "
                 f"{r['hourly_auroc']} | {r['hourly_auprc']} |")
    L += ["", "## Against the supervised EWS (patient bootstrap, detector minus EWS)", "", "```json",
          json.dumps(res["vs_ews"], indent=1), "```", "", "## Operations", "", "```json",
          json.dumps(ops, indent=1), "```", ""]
    (resd / "pilot.md").write_text("\n".join(L))
    log.info("written to %s (%.0f s)", resd, time.time() - t0)


if __name__ == "__main__":
    main()
