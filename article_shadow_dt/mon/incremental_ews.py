"""Incremental value of forecast residuals in a supervised early-warning model (deviation D1, step 2).

Question: do residuals from a forecaster add anything to a supervised
early-warning GBM trained directly on the composite outcome?

Design (calib and tune splits only; the test split is not read):
- The forecaster's residuals are out-of-sample only on calib and tune
  (it was trained on train), so the comparison is cross-fitted over
  calib + tune: 5 patient-level folds; each model is trained on 4 folds and
  scores the 5th.
- Residual features at decision time T (row t = T): for each core variable,
  the signed residual of bin T-1 against the forecasts made 1, 3 and 6 h
  earlier (y_L - p_L from origin T-L), and the mean lead-6 residual over the
  last 3 h.
- Four models on identical rows, labels and hyperparameters:
  full (all v1 EWS features), full + residuals, vitals (core-variable
  features, age, hours in ICU), vitals + residuals.
- Metrics on the out-of-fold scores: patient AUROC (max score), hourly AUROC
  and AUPRC for an event within 6 h, and sensitivity at the primary budget.
  The difference (with residuals minus without) gets a patient-level bootstrap CI.

Aggregate output only: <work>/results/<run>/incremental.{json,md}.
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
from sklearn.metrics import average_precision_score, roc_auc_score

from mon import evaluate
from mon.origins import build_origin_table, feature_columns, shift_within

log = logging.getLogger("mon.incr")
SPLITS = ("calib", "tune")


def residual_features(O: pd.DataFrame, P: pd.DataFrame, cfg: dict, leads=(1, 3, 6)) -> pd.DataFrame:
    """O and P aligned and sorted by (stay_id, t), one row per hour per stay."""
    stay = O.stay_id.to_numpy()
    R = {}
    for v in cfg["core_vars"]:
        for L in range(1, max(leads) + 1):
            r = O[f"{v}__y{L}"].to_numpy(dtype=float) - P[f"{v}__p{L}"].to_numpy(dtype=float)
            sh = shift_within(r, stay, -L)          # value from origin t - L, at row t
            if L in leads:
                R[f"{v}__res_l{L}"] = sh
            if L == max(leads):
                s = pd.Series(sh)
                R[f"{v}__res_l{L}_mean3"] = s.groupby(stay).transform(
                    lambda x: x.rolling(3, min_periods=1).mean()).to_numpy()
    return pd.DataFrame(R)


def labels(O: pd.DataFrame, out: pd.DataFrame, cfg: dict):
    W = cfg["evaluation"]["event_window_h"]
    o = out.set_index("stay_id")
    e = O.stay_id.map(o.composite_t).to_numpy()
    cen = O.stay_id.map(o.censor_h).to_numpy()
    fh = O.stay_id.map(o.first_hour_event).to_numpy().astype(bool)
    T = O.t.to_numpy()
    lab = (~np.isnan(e) & (e > T) & (e - T <= W)).astype(int)
    at_risk = (T >= cfg["at_risk_start_h"]) & (T <= cen) & (np.isnan(e) | (T < e)) & ~fh
    return lab, at_risk


def fit_predict(X, y, tr, te, threads, trees, seed=42):
    import xgboost as xgb
    pos = y[tr].mean()
    m = xgb.XGBClassifier(n_estimators=trees, max_depth=6, learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.8, tree_method="hist", n_jobs=threads, random_state=seed,
                          scale_pos_weight=(1 - pos) / max(pos, 1e-6))
    m.fit(X[tr], y[tr])
    return m.predict_proba(X[te])[:, 1]


def metrics(d: pd.DataFrame, out: pd.DataFrame, cfg: dict) -> dict:
    pb = cfg["evaluation"]["primary_budget"]
    thr = evaluate.threshold_for_budget(d, "score", pb, cfg)
    s = evaluate.summarize(evaluate.per_patient(d, "score", thr, out, cfg))
    disc = evaluate.discrimination(d, "score", cfg)
    return {"sensitivity": s["sensitivity"], "alerts_per_patient_day": s["alerts_per_patient_day"], "ppv": s["ppv"],
            "patient_auroc": disc.get("patient_auroc_max_score"), "hourly_auroc": disc.get("hourly_auroc_event_6h"),
            "hourly_auprc": disc.get("hourly_auprc_event_6h")}


def boot_diff(d: pd.DataFrame, a: str, b: str, cfg: dict, B: int, seed: int = 42) -> dict:
    """Patient-level bootstrap of (b - a) for hourly AUROC, hourly AUPRC and patient AUROC."""
    W = cfg["evaluation"]["event_window_h"]
    stays, inv = np.unique(d.stay_id.to_numpy(), return_inverse=True)
    lab = (d.composite_t.notna() & (d.composite_t - d["T"] <= W)).to_numpy()
    pmax = d.groupby("stay_id")[[a, b]].max().loc[stays]
    pev = d.groupby("stay_id").composite_t.first().notna().loc[stays].to_numpy()
    rng = np.random.default_rng(seed)
    out = {"hourly_auroc": [], "hourly_auprc": [], "patient_auroc": []}
    for _ in range(B):
        w = rng.multinomial(len(stays), np.full(len(stays), 1 / len(stays))).astype(float)
        rw = w[inv]
        m = rw > 0
        out["hourly_auroc"].append(roc_auc_score(lab[m], d[b].to_numpy()[m], sample_weight=rw[m]) -
                                   roc_auc_score(lab[m], d[a].to_numpy()[m], sample_weight=rw[m]))
        out["hourly_auprc"].append(average_precision_score(lab[m], d[b].to_numpy()[m], sample_weight=rw[m]) -
                                   average_precision_score(lab[m], d[a].to_numpy()[m], sample_weight=rw[m]))
        pm = w > 0
        out["patient_auroc"].append(roc_auc_score(pev[pm], pmax[b].to_numpy()[pm], sample_weight=w[pm]) -
                                    roc_auc_score(pev[pm], pmax[a].to_numpy()[pm], sample_weight=w[pm]))
    return {k: {"mean": round(float(np.mean(v)), 4),
                "ci95": [round(float(np.quantile(v, 0.025)), 4), round(float(np.quantile(v, 0.975)), 4)]}
            for k, v in out.items()}


def to_md(res: dict) -> str:
    L = [f"# Incremental value of residuals in a supervised EWS: {res['run']}", "",
         f"Cross-fitted ({res['folds']} patient folds) over calib + tune ({res['patients']} patients, "
         f"{res['events']} events); the test split was not read. Residuals from `{res['forecaster']}`. "
         f"Budget {res['config']['evaluation']['primary_budget']} alerts per patient-day. Aggregate metrics only.", "",
         "| model | features | sensitivity | alerts/pt-day | PPV | patient AUROC | hourly AUROC | hourly AUPRC |",
         "|---|---|---|---|---|---|---|---|"]
    for k, m in res["models"].items():
        L.append(f"| {k} | {res['n_features'][k]} | {m['sensitivity']} | {m['alerts_per_patient_day']} | {m['ppv']} | "
                 f"{m['patient_auroc']} | {m['hourly_auroc']} | {m['hourly_auprc']} |")
    L += ["", "## Effect of adding residuals (patient bootstrap, with minus without)", "", "```json",
          json.dumps(res["difference"], indent=1), "```", ""]
    if res.get("reference_v1"):
        L += [f"Reference (mon_nonllm_v1, EWS trained on the train split, tune split): {res['reference_v1']}", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=os.path.join(os.environ.get("SCRATCH", "."), "mon-work"))
    ap.add_argument("--config", default="config/mon/monitor.yaml")
    ap.add_argument("--run", default="mon_incr_v1")
    ap.add_argument("--ref-run", default="mon_nonllm_v1")
    ap.add_argument("--forecaster", default="gbm_stable")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--trees", type=int, default=400)
    ap.add_argument("--bootstrap", type=int, default=200)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    cfg = yaml.safe_load(open(a.config))
    work = Path(a.work_dir)
    resd = work / "results" / a.run
    resd.mkdir(parents=True, exist_ok=True)
    os.chmod(resd, 0o700)

    out = pd.read_parquet(work / "cache" / "outcomes.parquet")
    split = out.set_index("stay_id").split
    stays = set(split[split.isin(SPLITS)].index)
    cohort = pd.read_parquet(work / "cache" / "cohort.parquet")
    hourly = pd.read_parquet(work / "cache" / "hourly.parquet")
    hourly = hourly[hourly.stay_id.isin(stays)].reset_index(drop=True)
    O = build_origin_table(hourly, cohort, cfg)
    del hourly
    O = O.sort_values(["stay_id", "t"]).reset_index(drop=True)
    P = pd.concat([pd.read_parquet(work / "preds" / f"{a.forecaster}_{s}.parquet") for s in SPLITS])
    P = O[["stay_id", "t"]].merge(P, on=["stay_id", "t"], how="left")
    assert len(P) == len(O)
    R = residual_features(O, P, cfg)
    del P
    base = feature_columns(O)
    vit = [c for c in base if c.split("__")[0] in cfg["core_vars"]] + [c for c in ("age", "hours_in_icu") if c in O]
    Xall = pd.concat([O[base], R], axis=1)
    sets = {"full": base, "full+resid": base + list(R.columns), "vitals": vit, "vitals+resid": vit + list(R.columns)}
    y, at_risk = labels(O, out, cfg)
    log.info("rows %d (at risk %d), base features %d, residual features %d (%.0f s)",
             len(O), at_risk.sum(), len(base), R.shape[1], time.time() - t0)

    us = np.unique(O.stay_id.to_numpy())
    fold_of = dict(zip(us, np.random.default_rng(42).permutation(len(us)) % a.folds))
    fold = O.stay_id.map(fold_of).to_numpy()
    scores = {k: np.full(len(O), np.nan) for k in sets}
    for k, cols in sets.items():
        X = Xall[cols].to_numpy(np.float32)
        for f in range(a.folds):
            tr = at_risk & (fold != f)
            te = fold == f
            scores[k][te] = fit_predict(X, y, tr, te, a.threads, a.trees)
        log.info("model %s done (%.0f s)", k, time.time() - t0)

    d = pd.DataFrame({"stay_id": O.stay_id.to_numpy(), "T": O.t.to_numpy(), **scores})
    d = evaluate.at_risk(d, out, cfg)
    res = {"run": a.run, "config": cfg, "forecaster": a.forecaster, "folds": a.folds,
           "patients": int(d.stay_id.nunique()), "events": int(d.groupby("stay_id").composite_t.first().notna().sum()),
           "n_features": {k: len(c) for k, c in sets.items()}, "models": {}, "difference": {}}
    for k in sets:
        res["models"][k] = metrics(d.rename(columns={k: "score"})[["stay_id", "T", "score", "composite_t", "censor_h",
                                                                    "first_hour_event"]], out, cfg)
    for a_, b_ in (("full", "full+resid"), ("vitals", "vitals+resid")):
        res["difference"][f"{b_} minus {a_}"] = boot_diff(d, a_, b_, cfg, a.bootstrap)
    refp = work / "results" / a.ref_run / "results.json"
    if refp.exists():
        r1 = json.loads(refp.read_text())
        pb = str(cfg["evaluation"]["primary_budget"])
        res["reference_v1"] = {"supervised_ews_tune_sensitivity":
                               r1["detectors"]["supervised_ews"]["budgets"][pb]["tune"]["sensitivity"]}
    res["generated"] = time.strftime("%Y-%m-%d %H:%M")
    (resd / "incremental.json").write_text(json.dumps(res, indent=1, default=str))
    (resd / "incremental.md").write_text(to_md(res))
    log.info("written to %s (total %.0f s)", resd, time.time() - t0)


if __name__ == "__main__":
    main()
