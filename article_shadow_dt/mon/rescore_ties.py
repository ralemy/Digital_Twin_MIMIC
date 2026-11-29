"""Plan v3, part 3 (deviation D2): re-score the v1 test results with tie-breaking.

In v1, integer-valued scores (NEWS2, MEWS, threshold and trend rules) could not
reach the 0.5 alerts per patient-day budget: one threshold step moves many
alerts at once, so they fired at 0.15–0.39 per day and their budget-matched
sensitivity is understated. Here every detector with fewer than
`--max-distinct` distinct values on tune gets tiny seeded noise, U(0, gap/2)
with gap the smallest difference between distinct values, which keeps the
order of distinct scores and is equivalent to alerting on a random share of
tied cases. The threshold is still chosen on tune and applied once to test.
Discrimination (AUROC, AUPRC) is unchanged and computed on the raw scores.

The v1 numbers remain the pre-specified analysis; this run is reported
alongside them as D2.

Also, for phase 4 (external validation), this job freezes the supervised EWS:
it retrains it exactly as v1 did (same seed, rows and settings), checks that
the test results reproduce v1, and saves the model plus an isotonic
calibration fitted on the calib split (<work>/models/supervised_ews.*).

Inputs: <work>/cache/*.parquet and <work>/scores/resid_*_{tune,test}.parquet from v1.
Output (aggregate only): <work>/results/<run>/results.{json,md}.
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
from sklearn.isotonic import IsotonicRegression

from mon import comparators, evaluate
from mon.origins import build_origin_table
from mon.run_nonllm import supervised_ews

log = logging.getLogger("mon.rescore_ties")


def tie_break(tune: pd.Series, test: pd.Series, max_distinct: int) -> tuple[pd.Series, pd.Series, int, bool]:
    vals = np.unique(np.r_[tune.dropna().to_numpy(), test.dropna().to_numpy()])
    n = int(tune.nunique())
    if n >= max_distinct or len(vals) < 2:
        return tune, test, n, False
    gap = float(np.diff(vals).min())
    jt = tune + np.random.default_rng(7).uniform(0, gap * 0.5, len(tune))
    je = test + np.random.default_rng(8).uniform(0, gap * 0.5, len(test))
    return jt, je, n, True


def to_md(res: dict) -> str:
    pb = res["primary_budget"]
    L = [f"# v1 re-scored with tie-breaking (deviation D2): {res['run']}", "",
         f"Generated {res['generated']}. Aggregate metrics only. Budget {pb} alerts per patient-day; "
         "threshold chosen on tune, applied once to test. v1 columns are the pre-specified analysis, "
         "reproduced here as a check.", "",
         "| detector | distinct scores (tune) | tie-broken | v1 alerts/pt-day | v1 sensitivity | "
         "D2 alerts/pt-day | D2 sensitivity (95% CI) | D2 PPV | D2 minus NEWS2 (95% CI) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for k, r in res["detectors"].items():
        v1, d2 = r["v1"]["test"], r["d2"]["test"]
        ci = r.get("bootstrap_d2", {}).get("sensitivity")
        dn = r.get("bootstrap_d2", {}).get("sensitivity_minus_news2", {}).get("ci95")
        L.append(f"| {k} | {r['distinct_tune']} | {'yes' if r['tie_broken'] else 'no'} | "
                 f"{v1['alerts_per_patient_day']} | {v1['sensitivity']} | {d2['alerts_per_patient_day']} | "
                 f"{d2['sensitivity']} {ci} | {d2['ppv']} | {dn} |")
    L += ["", "## Sensitivity by budget, D2 (test; alerts per patient-day in brackets)", "",
          "| detector | " + " | ".join(str(b) for b in res["budgets"]) + " |", "|---|" + "---|" * len(res["budgets"])]
    for k, r in res["detectors"].items():
        L.append(f"| {k} | " + " | ".join(
            f"{r['d2_by_budget'][str(b)]['sensitivity']} ({r['d2_by_budget'][str(b)]['alerts_per_patient_day']})"
            for b in res["budgets"]) + " |")
    L += ["", "## Frozen supervised EWS", "", "```json", json.dumps(res["ews_freeze"], indent=1), "```", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=os.path.join(os.environ.get("SCRATCH", "."), "mon-work"))
    ap.add_argument("--config", default="config/mon/monitor.yaml")
    ap.add_argument("--run", default="mon_v1_tiebreak")
    ap.add_argument("--v1-run", default="mon_nonllm_v1")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--max-train-rows", type=int, default=600_000)
    ap.add_argument("--max-distinct", type=int, default=1000)
    ap.add_argument("--bootstrap", type=int, default=None)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    cfg = yaml.safe_load(open(a.config))
    if a.bootstrap:
        cfg["evaluation"]["bootstrap"]["resamples"] = a.bootstrap
    work = Path(a.work_dir)
    resd = work / "results" / a.run
    resd.mkdir(parents=True, exist_ok=True)
    os.chmod(resd, 0o700)
    (work / "models").mkdir(parents=True, exist_ok=True)
    v1 = json.loads((work / "results" / a.v1_run / "results.json").read_text())

    cohort = pd.read_parquet(work / "cache" / "cohort.parquet")
    hourly = pd.read_parquet(work / "cache" / "hourly.parquet")
    out = pd.read_parquet(work / "cache" / "outcomes.parquet")
    split = out.set_index("stay_id").split
    O = build_origin_table(hourly, cohort, cfg)
    O["split"] = O.stay_id.map(split)
    O = O[O.split.notna()].reset_index(drop=True)

    scores = {"tune": {}, "test": {}}
    for det in v1["detectors"]:
        if det.startswith("resid_"):
            for s in scores:
                scores[s][det] = pd.read_parquet(work / "scores" / f"{det}_{s}.parquet", columns=["stay_id", "T", "score"])
    comp = comparators.comparator_scores(hourly, cfg)
    comp["split"] = comp.stay_id.map(split)
    for s in scores:
        cs = comp[comp.split == s]
        for c in ("news2", "mews", "thresholds", "trends"):
            scores[s][c] = cs[["stay_id", "T", c]].rename(columns={c: "score"})

    m, feats = supervised_ews(O, out, cfg, a.threads, a.max_train_rows)
    for s in ("tune", "test", "calib"):
        S = O[O.split == s]
        sc = pd.DataFrame({"stay_id": S.stay_id.to_numpy(), "T": S.t.to_numpy(),
                           "score": m.predict_proba(S[feats].to_numpy(np.float32))[:, 1]})
        if s == "calib":
            # Isotonic calibration on calib at-risk decision times (the training used class weights).
            d = evaluate.at_risk(sc, out, cfg)
            W = cfg["evaluation"]["event_window_h"]
            y = (d.composite_t.notna() & (d.composite_t - d["T"] <= W)).to_numpy().astype(int)
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(d.score, y)
            calib_info = {"calib_rows": int(len(d)), "calib_prevalence": round(float(y.mean()), 5)}
        else:
            scores[s]["supervised_ews"] = sc
    m.save_model(str(work / "models" / "supervised_ews.json"))
    (work / "models" / "supervised_ews_meta.json").write_text(json.dumps({
        "features": feats, "isotonic_x": iso.X_thresholds_.tolist(), "isotonic_y": iso.y_thresholds_.tolist(),
        "trained": "train split, seed 42, mon.run_nonllm.supervised_ews", **calib_info}, indent=1))

    pb = cfg["evaluation"]["primary_budget"]
    res = {"run": a.run, "generated": time.strftime("%Y-%m-%d %H:%M"), "primary_budget": pb,
           "budgets": cfg["evaluation"]["budgets_per_patient_day"], "max_distinct": a.max_distinct,
           "detectors": {}, "ews_freeze": {}}
    pp_primary = {}
    for det in v1["detectors"]:
        dt = evaluate.at_risk(scores["tune"][det], out, cfg)
        de = evaluate.at_risk(scores["test"][det], out, cfg)
        thr1 = evaluate.threshold_for_budget(dt, "score", pb, cfg)
        r = {"v1": {"threshold": round(thr1, 6), "test": evaluate.summarize(evaluate.per_patient(de, "score", thr1, out, cfg))}}
        jt, je, n, broken = tie_break(dt.score, de.score, a.max_distinct)
        dt2, de2 = dt.assign(score=jt), de.assign(score=je)
        r.update(distinct_tune=n, tie_broken=broken, d2_by_budget={})
        for b in res["budgets"]:
            thr = evaluate.threshold_for_budget(dt2, "score", b, cfg)
            pp = evaluate.per_patient(de2, "score", thr, out, cfg)
            r["d2_by_budget"][str(b)] = evaluate.summarize(pp)
            if b == pb:
                r["d2"] = {"threshold": round(thr, 6), "tune": evaluate.summarize(evaluate.per_patient(dt2, "score", thr, out, cfg)),
                           "test": r["d2_by_budget"][str(b)]}
                pp_primary[det] = pp
        r["v1_reproduced"] = r["v1"]["test"]["sensitivity"] == v1["detectors"][det]["budgets"][str(pb)]["test"]["sensitivity"]
        res["detectors"][det] = r
        log.info("%s: distinct %d, tie-broken %s, v1 reproduced %s, sens %s -> %s, apd %s -> %s", det, n, broken,
                 r["v1_reproduced"], r["v1"]["test"]["sensitivity"], r["d2"]["test"]["sensitivity"],
                 r["v1"]["test"]["alerts_per_patient_day"], r["d2"]["test"]["alerts_per_patient_day"])
    common = sorted(set.intersection(*[set(p.index) for p in pp_primary.values()]))
    boot = evaluate.bootstrap({k: p.loc[common] for k, p in pp_primary.items()}, cfg, ref="news2")
    for k, b in boot.items():
        res["detectors"][k]["bootstrap_d2"] = b
    ew = res["detectors"]["supervised_ews"]
    res["ews_freeze"] = {"saved": "models/supervised_ews.json (+ _meta.json with features and isotonic map)",
                         "v1_threshold": v1["detectors"]["supervised_ews"]["budgets"][str(pb)]["threshold"],
                         "refit_threshold": ew["v1"]["threshold"], "v1_reproduced": ew["v1_reproduced"], **calib_info}
    (resd / "results.json").write_text(json.dumps(res, indent=1, default=str))
    (resd / "results.md").write_text(to_md(res))
    log.info("written to %s (%.0f s)", resd, time.time() - t0)


if __name__ == "__main__":
    main()
