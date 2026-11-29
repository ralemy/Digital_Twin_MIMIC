"""R2 scoring, Nibi (CPU), with the conventions of the kuo1 analyses (article_orchestration/kuo1_analyses.py, which this
reuses: per-patient sMAPE, fresh RandomState(42) bootstrap per CI with B = 2,000, Wilcoxon, subgroups
with Mann-Whitney, pooled = concatenation in replication order, L1's LSTM from tri_lean_exp3.4_lstm).

    python article_orchestration/r2/score.py five        (exp1 venv; reads $SCRATCH/kuo1_r2/results)

Writes aggregates only to $SCRATCH/kuo1_r2/out/: kuo1_R2_results.json, kuo1_R2_tuning.json,
kuo1_R2_tables.md, kuo1_R2_report.md. The R2 forecasts are linked (not copied) into a scoring view,
$SCRATCH/kuo1_r2/view/<rep>/r2_<model>[_s<seed>]_raw.npz plus a calibration.json holding R2's
own conformal factors, so the kuo1 functions read them like any archived condition.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import kuo1_analyses as k1  # noqa: E402

ka = k1.ka
CFG = yaml.safe_load((HERE / "config_r2.yaml").read_text())
BASE = Path(os.environ.get("R2_BASE", os.path.expandvars("$SCRATCH/kuo1_r2")))
RES = Path(os.environ.get("R2_RESULTS", BASE / "results"))     # overridable for smoke tests
VIEW = Path(os.environ.get("R2_VIEW", BASE / "view"))
OUT = Path(os.environ.get("R2_SCORE_OUT", BASE / "out"))
MODELS = CFG["models"]
SEEDS = [CFG["seeds"]["primary"]] + list(CFG["seeds"]["spread"])
COMPARE_WITH = ["full_pipeline", "lstm", "single_model_llm", "recent_mean", "naive", "gbm"]
EXPECTED = {"five": {"lstm": 0.1095, "full_pipeline": 0.1082, "naive": 0.1240, "recent_mean": 0.1126},
            "nineteen": {"full_pipeline": 0.1046, "recent_mean": 0.1068, "naive": 0.1139, "lstm": 0.1174}}
NAMES = {"nbeats": "N-BEATS", "patchtst": "PatchTST", "tide": "TiDE", "tft": "TFT"}


def cond(model, seed=None):
    return f"r2_{model}" if seed in (None, CFG["seeds"]["primary"]) else f"r2_{model}_s{seed}"


def build_view(panel):
    """Symlinks to the R2 test forecasts and a calibration.json per replication; returns the models found."""
    found = set()
    for label, _, run in k1.LABELS[panel]:
        v = VIEW / label
        v.mkdir(parents=True, exist_ok=True)
        os.chmod(VIEW, 0o700)
        cal = {"alpha": 1 - CFG["interval_width_pct"] / 100, "conditions": {}}
        for m in MODELS:
            for s in SEEDS:
                src = RES / label / "final" / f"{m}_seed{s}_test.npz"
                if not src.is_file():
                    continue
                found.add(m)
                link = v / f"{cond(m, s)}_raw.npz"
                if link.is_symlink() or link.exists():
                    link.unlink()
                link.symlink_to(src)
                z = np.load(src)
                cal["conditions"][cond(m, s)] = {
                    "factors": dict(zip([str(x) for x in z["variables"]], z["conformal_factors"].tolist()))}
        (v / "calibration.json").write_text(json.dumps(cal, indent=1))
    return [m for m in MODELS if m in found]


def r2_samples(panel, models):
    smp = k1.samples(panel, refit=False)
    for s in smp:
        if panel == "nineteen":
            # the corrected LSTM (change target; thesis Table 5.12, pooled 0.1174) is the LSTM of the 19-variable
            # comparisons, as in kuo1 (there only with refit=True, which also swaps in the refit LLM conditions)
            s.overrides["lstm"] = s.results / "lstm_variants/delta"
        for m in models:
            for sd in SEEDS:
                if (VIEW / s.label / f"{cond(m, sd)}_raw.npz").exists():
                    s.overrides[cond(m, sd)] = VIEW / s.label
    return smp


def per_hour(smp, c):
    cl = []
    for s in smp:
        d = k1.fc(s, c)
        cl.append(ka.cells(d["y_true"], d["y_pred"]))
    cl = np.concatenate(cl)
    return [float(np.nanmean(cl[:, h, :])) for h in range(cl.shape[1])]


def c7_for(smp, conds):
    out = {}
    for c in conds:
        ss = [s for s in smp if k1.has(s, c)]
        yt = np.concatenate([k1.fc(s, c)["y_true"] for s in ss])
        yp = np.concatenate([k1.fc(s, c)["y_pred"] for s in ss])
        last6 = np.concatenate([k1.obs_for(s, k1.fc(s, c)["stay_ids"])[:, -6:, :] for s in ss])
        res = {}
        for v, op, thr, lab in k1.THRESHOLDS:
            j = k1.FIVE.index(v)
            cell, pat = k1.c7_counts(yt, yp, last6, j, op, thr)
            tot = {k: int(np.sum(x)) for k, x in cell.items()}
            r = {"cell": {**{k: float(x) for k, x in k1._metrics(tot).items()}, "event_cells": tot["tp"] + tot["fn"],
                          "cells": sum(tot.values()), "sparse": tot["tp"] + tot["fn"] < 30}}
            for k_, cc in pat.items():
                tt = {k: int(np.sum(x)) for k, x in cc.items()}
                r[f"patient:{k_}"] = {**{k: float(x) for k, x in k1._metrics(tt).items()},
                                      "events": tt["tp"] + tt["fn"], "patients": sum(tt.values()),
                                      "sparse": tt["tp"] + tt["fn"] < 30}
            res[lab] = r
        out[c] = {"replications": [s.label for s in ss], "n_patients": int(len(yt)), "thresholds": res}
    return out


def _pipeline_calibration(s, variables):
    """The pipeline's calibration-patient forecasts as calibrate.py fitted its factors on them: step-2
    checkpoints, re-post-processed with the parameters in calibration.json and clipped to the plausible range
    for the final-stage critic (as exp1/src/offline_runs.FinishedRun.calibration_forecasts, with archive paths)."""
    import glob
    from common import hard_ranges
    from critic_agent import critic_review_stage
    from forecasting_agent import postprocess_arrays
    cfg = ka.run_cfg(k1.RUNDIR[s.run])
    cal = json.loads((s.results / "calibration.json").read_text())
    root = k1.O / k1.RUNDIR[s.run] / "work/checkpoints_tuned/calibration/conditions"

    def load(c):
        parts = [dict(np.load(f)) for f in sorted(glob.glob(str(root / c / "batch_*.npz")))]
        return {k: np.concatenate([p[k] for p in parts]) for k in ("stay_ids", "y_pred", "y_lower", "y_upper")
                if k in parts[0]} | ({"y_raw": np.concatenate([p["y_raw"] for p in parts])} if "y_raw" in parts[0] else {})

    cfg_vars = [v["name"] for v in cfg["variables"]]
    assert cfg_vars == list(variables), (cfg_vars, variables)
    pipe, lstm = load("full_pipeline"), load("lstm")
    pp = cal["conditions"]["full_pipeline"]["postprocess"]
    half = (pipe["y_upper"] - pipe["y_lower"]) / 2
    hard = np.array([hard_ranges(cfg)[v] for v in cfg_vars])
    obs = k1.obs_for(s, pipe["stay_ids"])
    y = postprocess_arrays(pipe["y_raw"], obs, pp, hard)
    if critic_review_stage(cfg) == "final":
        pl = np.array([v["plausible_range"] for v in cfg["variables"]], dtype=float)
        y = np.clip(y, pl[:, 0], pl[:, 1])
    pipe = {"stay_ids": pipe["stay_ids"], "y_pred": y, "y_lower": y - half, "y_upper": y + half}
    return pipe, lstm, cal


def _calibrate(y_true, y_pred, half, alpha, variables):
    from calibrate import conformal_factor
    return {v: conformal_factor(y_true[..., i], y_pred[..., i], half[..., i], alpha) for i, v in enumerate(variables)}


def ensemble_diag(smp, best):
    """Plan item 9 (diagnostic): best R2 model + pipeline, the cell-wise mean of the two point forecasts with the
    mean of their uncalibrated half-widths, calibrated as a condition of its own (exp1 pipeline.ensemble_result
    and calibrate.record, as pipeline + LSTM). Checks first that the archived pipeline and pipeline + LSTM
    calibrations are reproduced exactly (fatal)."""
    from calibrate import apply_factors
    from evaluate_results import per_patient_smape
    rc = cond(best)
    ens = f"{rc}+full_pipeline"
    alpha = 1 - CFG["interval_width_pct"] / 100
    per_rep, acc = {}, None
    for s in smp:
        rcal = np.load(RES / s.label / "final" / f"{best}_seed{CFG['seeds']['primary']}_calib.npz")
        variables = [str(v) for v in rcal["variables"]]
        pipe, lstm, cal = _pipeline_calibration(s, variables)
        csm = np.load(s.results / "calibration_smape.npz")
        ids, yt = rcal["stay_ids"], rcal["y_true"]
        k1.check(f"{s.label}: calibration stay_ids R2 == pipeline checkpoint == lstm checkpoint == calibration_smape",
                 np.array_equal(ids, pipe["stay_ids"]) and np.array_equal(ids, lstm["stay_ids"])
                 and np.array_equal(ids, csm["stay_ids"]))
        k1.check(f"{s.label}: rebuilt pipeline calibration per-patient sMAPE == calibration_smape.npz",
                 np.allclose(per_patient_smape(yt, pipe["y_pred"]), csm["full_pipeline"], rtol=0, atol=1e-12, equal_nan=True))
        f_pipe = _calibrate(yt, pipe["y_pred"], (pipe["y_upper"] - pipe["y_lower"]) / 2, alpha, variables)
        arch = cal["conditions"]["full_pipeline"]["factors"]
        k1.check(f"{s.label}: rebuilt pipeline conformal factors == calibration.json",
                 all(abs(f_pipe[v] - arch[v]) < 1e-9 for v in variables), f_pipe, arch)
        if "full_pipeline+lstm" in cal["conditions"]:
            yl = np.mean([pipe["y_pred"], lstm["y_pred"]], axis=0)
            hl = np.mean([(pipe["y_upper"] - pipe["y_lower"]) / 2, (lstm["y_upper"] - lstm["y_lower"]) / 2], axis=0)
            f_pl = _calibrate(yt, yl, hl, alpha, variables)
            arch = cal["conditions"]["full_pipeline+lstm"]["factors"]
            k1.check(f"{s.label}: rebuilt pipeline + LSTM conformal factors == calibration.json (method check)",
                     all(abs(f_pl[v] - arch[v]) < 1e-9 for v in variables), f_pl, arch)
        if any(not c["pass"] and c["fatal"] for c in k1.CHECKS):
            return None
        # the ensemble: calibration patients -> factors; test patients -> calibrated intervals
        y_c = np.mean([rcal["y_pred"], pipe["y_pred"]], axis=0)
        h_c = np.mean([(rcal["y_upper"] - rcal["y_lower"]) / 2, (pipe["y_upper"] - pipe["y_lower"]) / 2], axis=0)
        fac = _calibrate(yt, y_c, h_c, alpha, variables)
        a, b = ka.npz(VIEW / s.label / f"{rc}_raw.npz"), ka.npz(s.results / "full_pipeline_raw.npz")
        k1.check(f"{s.label}: {ens} test members on the same patients", np.array_equal(a["stay_ids"], b["stay_ids"]))
        y = np.mean([a["y_pred"], b["y_pred"]], axis=0)
        h = np.mean([(a["y_upper"] - a["y_lower"]) / 2, (b["y_upper"] - b["y_lower"]) / 2], axis=0)
        lo, hi = apply_factors(y, y - h, y + h, fac, variables)
        t = a["y_true"]
        obs = ~np.isnan(t)
        with np.errstate(invalid="ignore"):
            inb, ina = (t >= y - h) & (t <= y + h) & obs, (t >= lo) & (t <= hi) & obs
        r = {"in_b": inb.sum((0, 1)), "in_a": ina.sum((0, 1)), "n": obs.sum((0, 1)),
             "w_b": np.where(np.isfinite(h), 2 * h, 0).sum((0, 1)),
             "w_a": np.where(np.isfinite(h), hi - lo, 0).sum((0, 1)), "nw": np.isfinite(h).sum((0, 1))}
        acc = r if acc is None else {k: acc[k] + r[k] for k in r}
        per_rep[s.label] = {"factors": fac, "calibration_smape_mean": float(np.nanmean(per_patient_smape(yt, y_c))),
                            "coverage_before": float(inb.sum() / obs.sum()), "coverage_after": float(ina.sum() / obs.sum())}
    out = {"condition": ens, "flag": "diagnostic, not a candidate system (plan item 9)", "members": [rc, "full_pipeline"],
           "replications": [s.label for s in smp],
           "smape": {s.label: k1.pooled_mean([s], ens) for s in smp} | {"pooled": k1.pooled_mean(smp, ens)},
           "comparisons": {f"{ens} - {b}": k1.compare(smp, ens, b) for b in [rc, "full_pipeline", "lstm"]}}
    if all(k1.has(s, "full_pipeline+lstm") for s in smp):
        out["comparisons"][f"{ens} - full_pipeline+lstm"] = k1.compare(smp, ens, "full_pipeline+lstm")
    out["coverage"] = {"per_replication": per_rep, "pooled": {
        "coverage_before": float(acc["in_b"].sum() / acc["n"].sum()), "coverage_after": float(acc["in_a"].sum() / acc["n"].sum()),
        "per_variable": {v: {"coverage_before": float(acc["in_b"][j] / acc["n"][j]), "coverage_after": float(acc["in_a"][j] / acc["n"][j]),
                             "width_before": float(acc["w_b"][j] / acc["nw"][j]), "width_after": float(acc["w_a"][j] / acc["nw"][j])}
                         for j, v in enumerate(variables)}}}
    return out


def records(panel, models):
    """Tuning records (objectives and decisions only) and compute (fits, forecasts, wall times)."""
    tuning, compute = {}, {}
    for label, _, _ in k1.LABELS[panel]:
        for m in models:
            rp = RES / label / "tuning" / f"{m}_record.json"
            if rp.is_file():
                r = json.loads(rp.read_text())
                tuning.setdefault(label, {})[m] = {
                    "tuned": r["tuned"], "complete": r["complete"],
                    "rounds": [{"round": x["round"], "incumbent_objective": x["incumbent_objective"],
                                "candidates": {k: {"params": c["params"], "objective": c["objective"], "wall_s": c["wall_s"]}
                                               for k, c in x["candidates"].items()},
                                "best": x["best"], "winner": x["winner"], "adopted": x["adopted"]} for x in r["rounds"]]}
            evs = sorted((RES / label / "tuning" / "evals").glob(f"{m}_*.json"))
            fin = sorted((RES / label / "final").glob(f"{m}_seed*.json"))
            ev = [json.loads(p.read_text()) for p in evs]
            fn = [json.loads(p.read_text()) for p in fin]
            compute.setdefault(m, {})[label] = {
                "tuning_evaluations": len(ev), "tuning_fit_s_total": float(sum(e["fit_s"] for e in ev)),
                "tuning_fit_s_median": float(np.median([e["fit_s"] for e in ev])) if ev else None,
                "final_fits": len(fn), "final_fit_s": [f["fit_s"] for f in fn],
                "test_forecast_s": [f["test_predict_s"] for f in fn],
                "threads_per_fit": sorted({e["threads"] for e in ev + fn}),
                "nodes": sorted({e.get("node", "") for e in ev + fn}),
                "clipped_test_values": {str(f["seed"]): f["test_clipped_count"] for f in fn},
                "nonfinite_test_values": int(sum(f["test_n_nonfinite"] for f in fn))}
    jobs = BASE / "r2_jobs.json"
    compute["jobs"] = json.loads(jobs.read_text()) if jobs.is_file() else None
    return tuning, compute


def main():
    panel = sys.argv[1] if len(sys.argv) > 1 else "five"
    OUT.mkdir(parents=True, exist_ok=True)
    models = build_view(panel)
    smp = r2_samples(panel, models)
    labels = [s.label for s in smp]
    k1.log(f"R2 scoring: panel {panel}, models {models}, replications {labels}")

    # reproduction first (STOP on failure)
    for c, e in EXPECTED[panel].items():
        m = k1.pooled_mean(smp, c)["mean"]
        k1.check(f"reproduce pooled {c} = {e}", k1.r4(m) == e, m, e)
    for s in smp:
        nv = k1.fc(s, "naive")
        for m in models:
            for sd in SEEDS:
                c = cond(m, sd)
                if not k1.has(s, c):
                    k1.warn(f"{s.label}: {c} missing")
                    continue
                d = k1.fc(s, c)
                k1.check(f"{s.label}:{c}: stay_ids == naive", np.array_equal(d["stay_ids"], nv["stay_ids"]))
                k1.check(f"{s.label}:{c}: y_true == naive y_true", ka.nan_equal(d["y_true"], nv["y_true"]))
                k1.check(f"{s.label}:{c}: y_pred finite", bool(np.isfinite(d["y_pred"]).all()))
    if any(not c["pass"] and c["fatal"] for c in k1.CHECKS):
        write_outputs(panel, {"checks": k1.CHECKS, "status": "reproduction failed: STOP"}, {}, models)
        k1.log("reproduction FAILED: STOP")
        sys.exit(1)

    res = {"models": models, "replications": labels, "per_model": {}, "seed_spread": {}, "by_hour": {},
           "coverage": {}, "thresholds": {}}
    for c in ["full_pipeline", "lstm", "naive", "recent_mean"]:
        res["by_hour"][c] = per_hour(smp, c)
    for m in models:
        c = cond(m)
        ss = [s for s in smp if k1.has(s, c)]
        pm = {"replications": [s.label for s in ss],
              "smape": {s.label: k1.pooled_mean([s], c) for s in ss} | {"pooled": k1.pooled_mean(ss, c)},
              "comparisons": {f"{c} - {b}": k1.compare(ss, c, b) for b in COMPARE_WITH},
              "mae_per_variable": k1.mae_diffs(ss, c, "full_pipeline")}
        res["per_model"][m] = pm
        res["by_hour"][c] = per_hour(ss, c)
        spread = {}
        for sd in SEEDS:
            cs = cond(m, sd)
            s2 = [s for s in smp if k1.has(s, cs)]
            if len(s2) != len(ss):
                continue
            r = k1.compare(s2, cs, "full_pipeline", subgroups=False)["pooled"]
            spread[str(sd)] = {"pooled_smape": float(np.mean(np.concatenate([k1.ppv(s, cs) for s in s2]))),
                               "minus_pipeline": r["mean"], "minus_pipeline_ci95": r["ci95"]}
        if spread:
            v = np.array([x["pooled_smape"] for x in spread.values()])
            dlt = np.array([x["minus_pipeline"] for x in spread.values()])
            res["seed_spread"][m] = {"per_seed": spread, "n_seeds": len(spread),
                                     "pooled_smape_mean": float(v.mean()), "pooled_smape_range": [float(v.min()), float(v.max())],
                                     "minus_pipeline_mean": float(dlt.mean()), "minus_pipeline_range": [float(dlt.min()), float(dlt.max())]}
    if panel == "five":
        res["coverage"] = k1.coverage_table(smp, [cond(m) for m in models])
        res["thresholds"] = c7_for(smp, [cond(m) for m in models])
    best = min(models, key=lambda m: res["per_model"][m]["smape"]["pooled"]["mean"]) if models else None
    res["best_model"] = best
    if best:
        res["ensemble_diagnostic"] = ensemble_diag(smp, best)
        if res["ensemble_diagnostic"] is None:
            res["checks"] = k1.CHECKS
            write_outputs(panel, {**res, "status": "ensemble calibration check failed: STOP"}, {}, models)
            k1.log("ensemble calibration check FAILED: STOP")
            sys.exit(1)
    tuning, compute = records(panel, models)
    res["compute"] = compute
    res["checks"] = k1.CHECKS
    res["warnings"] = k1.WARNINGS
    write_outputs(panel, res, tuning, models)
    k1.log("done")


def write_outputs(panel, res, tuning, models):
    commit = subprocess.run(["git", "-C", str(HERE.parent.parent), "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    head = {"analysis": f"R2: deep forecasting baselines ({', '.join(NAMES[m] for m in models)}), {panel}-variable panel",
            "code": {"script": "article_orchestration/r2/score.py", "repo_commit": commit, "sha256": ka.sha256(Path(__file__)),
                     "scoring_helpers": "article_orchestration/kuo1_analyses.py", "experiment_commit": k1.EXPERIMENT_COMMIT},
            "conventions": {"metric": "per-patient sMAPE (eps 1e-8; observed cells)", "ci": "patient bootstrap, B = 2000, "
                            "fresh RandomState(42) per CI", "test": "two-sided Wilcoxon signed-rank; subgroups Mann-Whitney",
                            "pooling": "concatenation in replication order", "primary_seed": CFG["seeds"]["primary"],
                            "r2_condition_names": "r2_<model> (primary seed), r2_<model>_s<seed>"},
            "scored_on": platform.node(), "panel": panel}
    rj = OUT / f"kuo1_R2_results{'' if panel == 'five' else '_nineteen'}.json"
    rj.write_text(json.dumps(ka.clean({**head, **k1.strip(res)}), indent=1, allow_nan=False))
    tj = OUT / f"kuo1_R2_tuning{'' if panel == 'five' else '_nineteen'}.json"
    tj.write_text(json.dumps(ka.clean({**head, "tuning": tuning}), indent=1, allow_nan=False))
    L = [f"# R2 tables ({panel}-variable panel)", "",
         "Pooled rows in bold. Differences are A - B in per-patient sMAPE (negative favours A); 95% patient "
         "bootstrap CIs; two-sided Wilcoxon.", ""]
    body = {k: v for k, v in json.loads(rj.read_text()).items() if k not in ("analysis", "code", "conventions", "checks")}
    k1._table("R2", body, L)
    L += ["", "## Tuning", ""]
    k1._table("tuning", json.loads(tj.read_text())["tuning"], L)
    (OUT / f"kuo1_R2_tables{'' if panel == 'five' else '_nineteen'}.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
