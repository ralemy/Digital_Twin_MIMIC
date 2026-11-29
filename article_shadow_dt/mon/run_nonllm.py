"""Phase 1: every non-LLM result, end to end.

Steps:
1. Build the origin table.
2. Forecasters (last value, recent mean, GBM): fit on the train split, predict
   calib, tune and test.
3. Conformal calibration (calib split), then residual scores and a CUSUM per k.
   k is chosen on the tune split.
4. Comparators (NEWS2, MEWS, thresholds, trends) and a supervised
   early-warning GBM (trained on the train split).
5. Thresholds for each alert budget, from the tune split, applied once to the
   test split. Metrics, discrimination, bootstrap CIs and tier rates.

Patient-level predictions and scores stay in <work>/preds and <work>/scores
(private). Aggregate results go to <work>/results/<run>/results.{json,md}.

LLM arms reuse steps 3–5 later, reading their predictions from <work>/preds.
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

from mon import comparators, evaluate, residuals
from mon.forecasters import FORECASTERS, GBM, forecast_accuracy
from mon.origins import build_origin_table, feature_columns

log = logging.getLogger("mon.run")


def supervised_ews(O: pd.DataFrame, out: pd.DataFrame, cfg: dict, threads: int, max_rows: int, seed=42):
    """GBM predicting a composite event within 6 h of decision time T = t (features from bins < t)."""
    import xgboost as xgb
    W = cfg["evaluation"]["event_window_h"]
    o = out.set_index("stay_id")
    e = O.stay_id.map(o.composite_t).to_numpy()
    cen = O.stay_id.map(o.censor_h).to_numpy()
    T = O.t.to_numpy()
    lab = (~np.isnan(e) & (e > T) & (e - T <= W)).astype(int)
    tr = (O.split == "train").to_numpy() & (T >= cfg["at_risk_start_h"]) & (T <= cen) & \
         (np.isnan(e) | (T < e))
    idx = np.flatnonzero(tr)
    rng = np.random.default_rng(seed)
    if len(idx) > max_rows:
        idx = rng.choice(idx, max_rows, replace=False)
    feats = feature_columns(O.drop(columns=["split"]))
    pos = lab[idx].mean()
    m = xgb.XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.8, tree_method="hist", n_jobs=threads, random_state=seed,
                          scale_pos_weight=(1 - pos) / max(pos, 1e-6))
    m.fit(O[feats].to_numpy(np.float32)[idx], lab[idx])
    log.info("supervised EWS trained on %d rows (positive share %.3f)", len(idx), pos)
    return m, feats


def to_md(res: dict) -> str:
    L = [f"# Non-LLM results: {res['run']}", "", f"Generated {res['generated']}. Aggregate metrics only.", ""]
    L += ["## Forecast accuracy (test, MAE at leads 1 and 6)", "", "| forecaster | " +
          " | ".join(res["config"]["core_vars"]) + " |", "|---|" + "---|" * len(res["config"]["core_vars"])]
    for f, acc in res["forecast_accuracy_test"].items():
        L.append(f"| {f} | " + " | ".join(f"{acc[v]['1']['mae']} / {acc[v]['6']['mae']}"
                                          for v in res["config"]["core_vars"]) + " |")
    pb = res["config"]["evaluation"]["primary_budget"]
    L += ["", f"## Detectors on test at the primary budget ({pb} alerts per patient-day, threshold from tune)", "",
          "| detector | alerts/pt-day | sensitivity (95% CI) | PPV | median lead (h, 24 h look-back) | "
          "patient AUROC | hourly AUROC | hourly AUPRC |", "|---|---|---|---|---|---|---|---|"]
    for k, r in res["detectors"].items():
        s = r["budgets"][str(pb)]["test"]
        ci = r.get("bootstrap_primary", {}).get("sensitivity")
        lead = s["lead_24h_h_q25_q50_q75"][1] if s["lead_24h_h_q25_q50_q75"] else None
        dsc = r["discrimination_test"]
        L.append(f"| {k} | {s['alerts_per_patient_day']} | {s['sensitivity']} {ci} | {s['ppv']} | {lead} | "
                 f"{dsc.get('patient_auroc_max_score')} | {dsc.get('hourly_auroc_event_6h')} | "
                 f"{dsc.get('hourly_auprc_event_6h')} |")
    L += ["", "## Sensitivity by budget (test)", "", "| detector | " +
          " | ".join(str(b) for b in res["config"]["evaluation"]["budgets_per_patient_day"]) + " |",
          "|---|" + "---|" * len(res["config"]["evaluation"]["budgets_per_patient_day"])]
    for k, r in res["detectors"].items():
        L.append(f"| {k} | " + " | ".join(
            f"{r['budgets'][str(b)]['test']['sensitivity']} ({r['budgets'][str(b)]['test']['alerts_per_patient_day']})"
            for b in res["config"]["evaluation"]["budgets_per_patient_day"]) + " |")
    L += ["", "## Other", "", "```json", json.dumps({k: res.get(k) for k in ("cohort", "primary_variant_by_tune", "chosen_cusum_k", "tiers_test",
                                                                       "paired_vs_reference")}, indent=1),
          "```"]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=os.path.join(os.environ.get("SCRATCH", "."), "mon-work"))
    ap.add_argument("--config", default="config/mon/monitor.yaml")
    ap.add_argument("--run", default="mon_nonllm_v1")
    ap.add_argument("--forecasters", default="last_value,recent_mean,gbm,gbm_stable")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--max-train-rows", type=int, default=600_000)
    ap.add_argument("--gbm-trees", type=int, default=400)
    ap.add_argument("--bootstrap", type=int, default=None, help="override resamples (smoke test)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = yaml.safe_load(open(a.config))
    if a.bootstrap:
        cfg["evaluation"]["bootstrap"]["resamples"] = a.bootstrap
    work = Path(a.work_dir)
    cache = work / "cache"
    dirs = {k: work / k for k in ("preds", "scores", "models")}
    resd = work / "results" / a.run
    for d in [*dirs.values(), resd]:
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o700)
    t0 = time.time()

    cohort = pd.read_parquet(cache / "cohort.parquet")
    hourly = pd.read_parquet(cache / "hourly.parquet")
    out = pd.read_parquet(cache / "outcomes.parquet")
    split = out.set_index("stay_id").split
    O = build_origin_table(hourly, cohort, cfg)
    O["split"] = O.stay_id.map(split)
    O = O[O.split.notna()].reset_index(drop=True)
    log.info("origin table: %d rows x %d columns (%.0f s)", len(O), O.shape[1], time.time() - t0)
    S = {s: O[O.split == s].drop(columns="split").reset_index(drop=True) for s in ("train", "calib", "tune", "test")}

    res = {"run": a.run, "generated": time.strftime("%Y-%m-%d %H:%M"), "config": cfg,
           "cohort": {s: {"stays": int(d.stay_id.nunique()), "origins": int(len(d))} for s, d in S.items()},
           "forecast_accuracy_test": {}, "coverage_test": {}, "chosen_cusum_k": {}, "detectors": {},
           "tiers_test": {}}
    scores = {"tune": {}, "test": {}}
    pb = cfg["evaluation"]["primary_budget"]

    o_idx = out.set_index("stay_id")
    for name in a.forecasters.split(","):
        t1 = time.time()
        if name in ("gbm", "gbm_stable"):
            excl = None
            if name == "gbm_stable":
                tr = S["train"]
                e = tr.stay_id.map(o_idx.composite_t).to_numpy()
                excl = ~np.isnan(e) & (tr.t.to_numpy() + cfg["horizon_h"] > e - cfg["residual"]["stable_exclude_h"])
                log.info("gbm_stable: excluding %d of %d training origins", int(excl.sum()), len(tr))
            f = GBM(n_estimators=a.gbm_trees, max_train_rows=a.max_train_rows, threads=a.threads)
            f.fit(S["train"], cfg, exclude=excl)
            f.save(dirs["models"] / f"{name}_forecaster")
        else:
            f = FORECASTERS[name]().fit(S["train"], cfg)
        P = {s: f.predict(S[s], cfg) for s in ("calib", "tune", "test")}
        for s, p in P.items():
            p.to_parquet(dirs["preds"] / f"{name}_{s}.parquet", index=False)
        res["forecast_accuracy_test"][name] = forecast_accuracy(S["test"], P["test"], cfg)
        cal = residuals.calibrate(S["calib"], P["calib"], cfg)
        res["coverage_test"][name] = residuals.coverage(S["test"], P["test"], cal, cfg)
        (resd / f"calibration_{name}.json").write_text(json.dumps(cal, indent=1))     # aggregate quantiles only
        best_variant = None
        for variant in cfg["residual"]["lead_variants"]:
            fn = (lambda o, p: residuals.multi_lead_scores(o, p, cal, cfg)) if variant == "multi" else \
                 (lambda o, p, L=int(variant): residuals.capped_lead_scores(o, p, cal, cfg, L))
            sc = {s: fn(S[s], P[s]).sort_values(["stay_id", "T"]).reset_index(drop=True) for s in ("tune", "test")}
            best = None
            for k in cfg["residual"]["cusum_k_grid"]:
                for s in sc:
                    sc[s][f"cusum_k{k}"] = residuals.cusum(sc[s], k)
                d = evaluate.at_risk(sc["tune"][["stay_id", "T", f"cusum_k{k}"]], out, cfg)
                thr = evaluate.threshold_for_budget(d, f"cusum_k{k}", pb, cfg)
                sens = evaluate.summarize(evaluate.per_patient(d, f"cusum_k{k}", thr, out, cfg))["sensitivity"] or 0
                if best is None or sens > best[1]:
                    best = (k, sens)
            det = f"resid_{name}_l{variant}"
            res["chosen_cusum_k"][det] = {"k": best[0], "tune_sensitivity": best[1]}
            log.info("%s: k=%s, tune sensitivity %.3f", det, best[0], best[1])
            if best_variant is None or best[1] > best_variant[1]:
                best_variant = (det, best[1])
            for s in sc:
                sc[s]["score"] = sc[s][f"cusum_k{best[0]}"]
                sc[s].to_parquet(dirs["scores"] / f"{det}_{s}.parquet", index=False)
                scores[s][det] = sc[s]
        res.setdefault("primary_variant_by_tune", {})[name] = best_variant[0]
        log.info("forecaster %s done in %.0f s (primary variant %s)", name, time.time() - t1, best_variant[0])

    comp = comparators.comparator_scores(hourly, cfg)
    comp["split"] = comp.stay_id.map(split)
    for s in ("tune", "test"):
        cs = comp[comp.split == s]
        for c in ("news2", "mews", "thresholds", "trends"):
            scores[s][c] = cs[["stay_id", "T", c]].rename(columns={c: "score"})
    m, feats = supervised_ews(O, out, cfg, a.threads, a.max_train_rows)
    for s in ("tune", "test"):
        scores[s]["supervised_ews"] = pd.DataFrame({"stay_id": S[s].stay_id, "T": S[s].t,
                                                    "score": m.predict_proba(S[s][feats].to_numpy(np.float32))[:, 1]})

    # Evaluation
    test_pp_primary = {}
    for det in scores["test"]:
        dt = evaluate.at_risk(scores["tune"][det][["stay_id", "T", "score"]], out, cfg)
        de = evaluate.at_risk(scores["test"][det][["stay_id", "T", "score"]], out, cfg)
        r = {"budgets": {}, "discrimination_test": evaluate.discrimination(de, "score", cfg)}
        for b in cfg["evaluation"]["budgets_per_patient_day"]:
            thr = evaluate.threshold_for_budget(dt, "score", b, cfg)
            pp = evaluate.per_patient(de, "score", thr, out, cfg)
            r["budgets"][str(b)] = {"threshold": round(thr, 6),
                                    "tune": evaluate.summarize(evaluate.per_patient(dt, "score", thr, out, cfg)),
                                    "test": evaluate.summarize(pp)}
            if b == pb:
                test_pp_primary[det] = pp
        res["detectors"][det] = r
    common = sorted(set.intersection(*[set(p.index) for p in test_pp_primary.values()]))
    boot = evaluate.bootstrap({k: p.loc[common] for k, p in test_pp_primary.items()}, cfg, ref="news2")
    for k, b in boot.items():
        res["detectors"][k]["bootstrap_primary"] = b
    res["paired_vs_reference"] = {k: b.get("sensitivity_minus_news2") for k, b in boot.items()}

    # Tier rates for the residual detectors on test (alert-tier CUSUM threshold = primary-budget threshold)
    for det, s in scores["test"].items():
        if not det.startswith("resid_"):
            continue
        thr = res["detectors"][det]["budgets"][str(pb)]["threshold"]
        d = s.sort_values(["stay_id", "T"]).reset_index(drop=True)
        d["tier"] = residuals.tiers(d, cfg, "score", thr)
        dd = evaluate.at_risk(d[["stay_id", "T", "tier"]], out, cfg)
        days = evaluate.patient_days(dd).sum()
        rates = {}
        for lvl, nm in ((1, "warning_or_higher"), (2, "error_or_higher"), (3, "alert")):
            pp = evaluate.per_patient(dd, "tier", lvl, out, cfg)
            rates[nm] = evaluate.summarize(pp)
        res["tiers_test"][det] = rates

    (resd / "results.json").write_text(json.dumps(res, indent=1, default=str))
    (resd / "results.md").write_text(to_md(res))
    log.info("results written to %s (total %.0f s)", resd, time.time() - t0)


if __name__ == "__main__":
    main()
