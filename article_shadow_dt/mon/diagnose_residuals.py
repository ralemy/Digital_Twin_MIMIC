"""Diagnostic for the residual detectors after mon_nonllm_v1 (plan, section 6.3, deviation D1).

mon_nonllm_v1 found every residual detector worse than NEWS2, with a
patient-level AUROC near 0.5. The suspected cause is the normalized scaling:
residuals are divided by the patient's own std over the last 24 h, which grows
as the patient deteriorates and so shrinks the z-scores just before events.

This script uses ONLY the calib and tune splits (the test split is not read).
It reuses the forecasters' saved calib/tune predictions (<work>/preds), so
nothing is retrained. Steps:

1. Scaling variants, conformal-calibrated on calib and scored on tune:
   - normalized: as in v1 (std24, floored at the calib 10th percentile);
   - global: one interval width per variable and lead;
   - baseline (exploratory): the stay's std24 at its first origin (hours
     0-23), held fixed, so the scale is patient-specific but cannot inflate
     during deterioration.
2. Pre-event profile: per variable, adverse z (normalized and global) and
   std24 by hour before the event, against stable hours in patients
   without an event. Also the patient-level AUROC of baseline std for an
   event (are unstable patients the ones with events?).
3. Patient scores: CUSUM at each k on the grid, raw hourly surprise, and max
   adverse z. Each is evaluated as a detector on tune.

Tune metrics are in-sample for the budget threshold and for the choice of k,
so they are optimistic. They are for comparing variants, not for reporting.
Aggregate output only: <work>/results/<run>/diagnostic.{json,md}.
Cells with fewer than 11 patients are suppressed.
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

from mon import comparators, evaluate, residuals
from mon.origins import build_origin_table

log = logging.getLogger("mon.diag")
SCALINGS = ("normalized", "global", "baseline")
SPLITS = ("calib", "tune")
G: dict = {}          # shared with forked workers


def with_baseline_std(o: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Copy of o with each {v}__std24 replaced by the stay's std24 at its first origin."""
    o = o.copy()
    first = o.t.to_numpy() == o.groupby("stay_id").t.transform("min").to_numpy()
    for v in cfg["core_vars"]:
        b = o.loc[first].set_index("stay_id")[f"{v}__std24"]
        o[f"{v}__std24"] = o.stay_id.map(b).to_numpy()
    return o


def cfg_for(scaling: str) -> dict:
    c = copy.deepcopy(G["cfg"])
    c["intervals"]["method"] = "global" if scaling == "global" else "normalized"
    return c


def frames(scaling: str) -> dict:
    return {s: (with_baseline_std(G["O"][s], G["cfg"]) if scaling == "baseline" else G["O"][s]) for s in SPLITS}


def load_preds(name: str) -> dict:
    P = {}
    for s in SPLITS:
        p = pd.read_parquet(G["work"] / "preds" / f"{name}_{s}.parquet")
        P[s] = G["O"][s][["stay_id", "t"]].merge(p, on=["stay_id", "t"], how="left")
        assert len(P[s]) == len(G["O"][s]), f"{name}_{s}: prediction rows do not align"
    return P


def evaluate_score(sc: pd.DataFrame, col: str) -> dict:
    cfg, out = G["cfg"], G["out"]
    d = evaluate.at_risk(sc[["stay_id", "T", col]], out, cfg)
    thr = evaluate.threshold_for_budget(d, col, cfg["evaluation"]["primary_budget"], cfg)
    s = evaluate.summarize(evaluate.per_patient(d, col, thr, out, cfg))
    disc = evaluate.discrimination(d, col, cfg)
    return {"sensitivity": s["sensitivity"], "alerts_per_patient_day": s["alerts_per_patient_day"], "ppv": s["ppv"],
            "patient_auroc": disc.get("patient_auroc_max_score"), "hourly_auroc": disc.get("hourly_auroc_event_6h"),
            "hourly_auprc": disc.get("hourly_auprc_event_6h")}


def task(args: tuple[str, str]) -> tuple[str, str, dict]:
    """One forecaster x one scaling: coverage on tune, then every lead variant and patient score."""
    name, scaling = args
    t0 = time.time()
    cfg = cfg_for(scaling)
    O = frames(scaling)
    P = load_preds(name)
    cal = residuals.calibrate(O["calib"], P["calib"], cfg)
    cov = residuals.coverage(O["tune"], P["tune"], cal, cfg)
    res = {"coverage_tune_l1_l6": {v: {l: cov[v][l] for l in ("1", "6")} for v in cfg["core_vars"]}, "variants": {}}
    for variant in cfg["residual"]["lead_variants"]:
        if variant == "multi":
            sc = residuals.multi_lead_scores(O["tune"], P["tune"], cal, cfg)
        else:
            sc = residuals.capped_lead_scores(O["tune"], P["tune"], cal, cfg, int(variant))
        sc = sc.sort_values(["stay_id", "T"]).reset_index(drop=True)
        r = {}
        for k in cfg["residual"]["cusum_k_grid"]:
            sc["c"] = residuals.cusum(sc, k)
            r[f"cusum_k{k}"] = evaluate_score(sc, "c")
        r["surprise"] = evaluate_score(sc, "surprise")
        r["maxz"] = evaluate_score(sc, "maxz")
        res["variants"][variant] = r
    log.info("%s / %s done in %.0f s", name, scaling, time.time() - t0)
    return name, scaling, res


def adverse_z(o, p, cal, cfg, v, lead) -> np.ndarray:
    adv = cfg["adverse"][v]
    hw90 = cal["hw"][v][str(lead)]["0.9"]
    u = (o[f"{v}__y{lead}"].to_numpy() - p[f"{v}__p{lead}"].to_numpy()) / residuals._scale(o, v, cal["floor"][v])
    d = adv["direction"]
    au = u if d == "high" else (-u if d == "low" else np.abs(u))
    return au / (hw90 / 1.645)


REL_BINS = [(-1, -1), (-2, -2), (-3, -3), (-6, -4), (-12, -7), (-24, -13)]


def _stats(x: np.ndarray, n_pat: int) -> dict | None:
    x = x[~np.isnan(x)]
    if n_pat < 11 or not len(x):
        return None
    return {"patients": int(n_pat), "hours": int(len(x)), "median": round(float(np.median(x)), 3),
            "q90": round(float(np.quantile(x, 0.9)), 3), "frac_gt_1.645": round(float((x > 1.645).mean()), 4)}


def profile(name: str, leads=(1, 6)) -> dict:
    """Per variable: adverse z (normalized, global) and std24 by hour before the event vs stable hours (tune)."""
    cfg, out = G["cfg"], G["out"]
    P = load_preds(name)
    ob = with_baseline_std(G["O"]["tune"], cfg)
    res = {}
    for lead in leads:
        o = G["O"]["tune"]
        base = pd.DataFrame({"stay_id": o.stay_id.to_numpy(), "T": o.t.to_numpy() + lead})
        for scaling in ("normalized", "global"):
            c = cfg_for(scaling)
            cal = residuals.calibrate(G["O"]["calib"], P["calib"], c)
            for v in cfg["core_vars"]:
                base[f"z_{scaling}__{v}"] = adverse_z(o, P["tune"], cal, c, v, lead)
        for v in cfg["core_vars"]:
            base[f"std24__{v}"] = o[f"{v}__std24"].to_numpy()
            with np.errstate(invalid="ignore", divide="ignore"):
                base[f"stdratio__{v}"] = o[f"{v}__std24"].to_numpy() / ob[f"{v}__std24"].to_numpy()
        d = evaluate.at_risk(base, out, cfg)
        rel = (d["T"] - d.composite_t).to_numpy()
        stable = d.composite_t.isna().to_numpy()
        groups = {"stable (no event)": stable}
        for lo, hi in REL_BINS:
            groups[f"{hi}" if lo == hi else f"{hi}..{lo}"] = ~stable & (rel >= lo) & (rel <= hi)
        r = {}
        for col in [c for c in d.columns if "__" in c]:
            r[col] = {g: _stats(d[col].to_numpy(dtype=float)[m], d.stay_id[m].nunique()) for g, m in groups.items()}
        res[f"lead{lead}"] = r
    # Are unstable patients the ones with events? Patient-level AUROC of baseline std (hours 0-23).
    first = ob.groupby("stay_id").first()
    o_ = out.set_index("stay_id").loc[first.index]
    keep = ~o_.first_hour_event.to_numpy()
    ev = o_.composite_t.notna().to_numpy()[keep]
    res["baseline_std_auroc_for_event"] = {}
    for v in cfg["core_vars"]:
        x = first[f"{v}__std24"].to_numpy()[keep]
        m = ~np.isnan(x)
        if m.sum() > 100 and 0 < ev[m].sum() < m.sum():
            res["baseline_std_auroc_for_event"][v] = round(float(roc_auc_score(ev[m], x[m])), 4)
    return res


def to_md(res: dict) -> str:
    cfg = res["config"]
    pb = cfg["evaluation"]["primary_budget"]
    L = [f"# Residual-detector diagnostic: {res['run']}", "",
         f"Calib and tune splits only; the test split was not read. Budget {pb} alerts per patient-day; "
         "thresholds and k are chosen on tune, so these numbers are optimistic and only for comparing variants. "
         "Aggregate metrics only.", "",
         "## 1 and 3. Scaling x lead variant x patient score (tune)", "",
         "Each cell: sensitivity / patient AUROC / hourly AUROC. CUSUM shows the best k on the grid.", ""]
    ref = res["references_tune"]
    L += [f"References on tune: NEWS2 {ref.get('news2')}; supervised EWS sensitivity "
          f"{ref.get('supervised_ews_sensitivity_v1')} (from mon_nonllm_v1).", ""]
    for name, by_s in res["detectors"].items():
        L += [f"### {name}", "", "| scaling | lead | best CUSUM (k) | hourly surprise | max z |", "|---|---|---|---|---|"]
        for scaling in SCALINGS:
            r = by_s.get(scaling)
            if not r:
                continue
            for variant, m in r["variants"].items():
                ck = max((k for k in m if k.startswith("cusum")), key=lambda k: m[k]["sensitivity"] or 0)
                f = lambda x: f"{x['sensitivity']} / {x['patient_auroc']} / {x['hourly_auroc']}"
                L.append(f"| {scaling} | {variant} | {f(m[ck])} ({ck[7:]}) | {f(m['surprise'])} | {f(m['maxz'])} |")
        L.append("")
    L += ["## 2. Pre-event profile (tune)", "",
          "Median adverse z (fraction of hours beyond 1.645) by hour before the event, against stable hours in "
          "patients without an event. stdratio = std24 now / the stay's std24 over hours 0-23.", ""]
    for name, pr in res["profile"].items():
        for lead in [k for k in pr if k.startswith("lead")]:
            cols = list(pr[lead])
            groups = list(pr[lead][cols[0]])
            L += [f"### {name}, {lead}", "", "| quantity | " + " | ".join(groups) + " |", "|---|" + "---|" * len(groups)]
            for col in cols:
                cells = []
                for g in groups:
                    s = pr[lead][col][g]
                    cells.append("–" if s is None else (f"{s['median']} ({s['frac_gt_1.645']})" if col.startswith("z_")
                                                        else f"{s['median']}"))
                L.append(f"| {col} | " + " | ".join(cells) + " |")
            L.append("")
        L += [f"Patient-level AUROC of baseline std (hours 0-23) for an event ({name} run): "
              f"`{json.dumps(pr['baseline_std_auroc_for_event'])}`", ""]
    L += ["## Interval coverage on tune (lead 1 and 6, nominal 0.9 / 0.99)", "", "```json",
          json.dumps({n: {s: r["coverage_tune_l1_l6"] for s, r in by_s.items()} for n, by_s in res["detectors"].items()},
                     indent=None)[:20000], "```"]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=os.path.join(os.environ.get("SCRATCH", "."), "mon-work"))
    ap.add_argument("--config", default="config/mon/monitor.yaml")
    ap.add_argument("--run", default="mon_diag_scaling_v1")
    ap.add_argument("--ref-run", default="mon_nonllm_v1", help="results to read the tune-split EWS reference from")
    ap.add_argument("--forecasters", default="last_value,recent_mean,gbm,gbm_stable")
    ap.add_argument("--profile-forecasters", default="last_value,gbm_stable")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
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
    keep = ["stay_id", "t"] + [f"{v}__{x}" for v in cfg["core_vars"]
                               for x in ["std24"] + [f"y{l}" for l in range(1, cfg["horizon_h"] + 1)]]
    O = O[keep]
    O["split"] = O.stay_id.map(split)
    G.update(cfg=cfg, out=out, work=work,
             O={s: O[O.split == s].drop(columns="split").reset_index(drop=True) for s in SPLITS})
    del O
    log.info("origins: %s (%.0f s)", {s: len(d) for s, d in G["O"].items()}, time.time() - t0)

    res = {"run": a.run, "generated": None, "config": cfg, "splits_used": list(SPLITS),
           "detectors": {}, "profile": {}, "references_tune": {}}

    # References on tune: NEWS2 computed here; supervised EWS sensitivity from the v1 results.
    comp = comparators.comparator_scores(hourly, cfg)
    comp = comp[comp.stay_id.map(split) == "tune"]
    res["references_tune"]["news2"] = evaluate_score(comp[["stay_id", "T", "news2"]].rename(columns={"news2": "s"}), "s")
    refp = work / "results" / a.ref_run / "results.json"
    if refp.exists():
        r1 = json.loads(refp.read_text())
        pb = str(cfg["evaluation"]["primary_budget"])
        res["references_tune"]["supervised_ews_sensitivity_v1"] = \
            r1["detectors"]["supervised_ews"]["budgets"][pb]["tune"]["sensitivity"]
    del hourly, comp

    jobs = [(n, s) for n in a.forecasters.split(",") for s in SCALINGS]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for name, scaling, r in ex.map(task, jobs):
            res["detectors"].setdefault(name, {})[scaling] = r
    for name in a.profile_forecasters.split(","):
        res["profile"][name] = profile(name)
        log.info("profile %s done", name)

    res["generated"] = time.strftime("%Y-%m-%d %H:%M")
    (resd / "diagnostic.json").write_text(json.dumps(res, indent=1, default=str))
    (resd / "diagnostic.md").write_text(to_md(res))
    log.info("written to %s (total %.0f s)", resd, time.time() - t0)


if __name__ == "__main__":
    main()
