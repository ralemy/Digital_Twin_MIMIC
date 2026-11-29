#!/usr/bin/env python
"""Analyses Suggested by Dr Kuo.

Implements $SCRATCH/kuo1_analyses/nibi_analysis_plan.md:
  check     §3 reproduction checks (plus every comparison in the four pooled_*.json)
  C1 .. C7  the analyses of §5
  R1report  aggregates of the new no-critic run in L3 ($SCRATCH/kuo1_r1)
  all       check, then C1..C7 and R1report; stops if a check fails

Reads the run archive $SCRATCH/output read-only, writes aggregates only
to $SCRATCH/kuo1_analyses/out. No stay_ids, no per-patient values, no
prompt text. Reuses the Article 2 helpers (kuo_analyses.py) and the experiment
code (exp1 at bc02034) for post-processing, tensors and the similarity agent.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import logging
import os
import platform
import re
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import yaml
from scipy.stats import mannwhitneyu

# Locations: EXP1_DIR (experiment code; default this repository), KUO_ANALYSES_DIR (kuo_analyses.py; default
# this folder), KUO1_ARCHIVE (run archive; default $SCRATCH/output), KUO1_HERE (working folder holding out/ and
# reference/; default $SCRATCH/kuo1_analyses) and KUO1_R1_DIR (the R1 run; default $SCRATCH/kuo1_r1).
EXP1 = Path(os.environ.get("EXP1_DIR", Path(__file__).resolve().parents[1]))   # repository root (src/)
sys.path.insert(0, os.environ.get("KUO_ANALYSES_DIR", str(Path(__file__).resolve().parent)))
sys.path.insert(1, str(EXP1 / "src"))
import kuo_analyses as ka  # noqa: E402

O = Path(os.environ.get("KUO1_ARCHIVE", os.path.expandvars("$SCRATCH/output")))
if O != ka.O:          # the helper module hard-codes the Nibi archive; point it at the same copy
    ka.O, ka.EXP_SRC = O, EXP1
HERE = Path(os.environ.get("KUO1_HERE", os.path.expandvars("$SCRATCH/kuo1_analyses")))
OUT = HERE / "out"
REF = HERE / "reference"
EXPERIMENT_COMMIT = "bc02034"   # cluster checkout where the analyses ran; in this repository: 864e8e1
R1_DIR = Path(os.environ.get("KUO1_R1_DIR", os.path.expandvars("$SCRATCH/kuo1_r1")))
R1_RESULTS = R1_DIR / "dt_results/mimic-iv-twin-work/ror_lean_exp5/results_tuned"
B, SEED = 2000, 42

FIVE = ["heart_rate", "resp_rate", "spo2", "map", "lactate"]
FULL = ka.FULL_VARS
VITALS19 = ka.VITALS
LABS19 = ka.LABS

RUNDIR = {"tri_lean_exp3.4": "tri_lean_exp3.4/trillium", "tri_lean_exp4": "tri_lean_exp4/trillium",
          "ror_lean_exp5": "ror_lean_exp5/rorqual", "tri_lean_exp3.4_lstm": "tri_lean_exp3.4_lstm/trillium",
          "nibi_full_oct13": "nibi_full_oct13/nibi", "ror_full_oct13": "ror_full_oct13/nibi",
          "tri_full_oct13": "tri_full_oct13/nibi"}
LABELS = {"five": [("L1", "s42", "tri_lean_exp3.4"), ("L2", "s43", "tri_lean_exp4"), ("L3", "s44", "ror_lean_exp5")],
          "nineteen": [("F1", "s43", "nibi_full_oct13"), ("F2", "s44", "ror_full_oct13"), ("F3", "s45", "tri_full_oct13")]}
RQ2_RUN = "ror_lean_rq2_exp1/rorqual"
FULLCOHORT_RUN = "ror_lean_fullcohort/rorqual"
FIR_RUN = "fir_full_v2/fir"
LLM_BASES = ("single_model_llm", "full_pipeline", "full_pipeline_no_similarity", "full_pipeline_no_critic",
             "full_pipeline_clip_critic")
LLM5 = ["single_model_llm", "full_pipeline", "full_pipeline_no_similarity", "single_model_llm@llama3_70b",
        "full_pipeline@llama3_70b"]

T0 = time.time()
CHECKS, WARNINGS, REFS = [], [], {}
_C: dict = {}
logging.getLogger().setLevel(logging.WARNING)


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def check(name, ok, value=None, expected=None, fatal=True):
    CHECKS.append({"check": name, "pass": bool(ok), "value": ka.clean(value), "expected": ka.clean(expected),
                   "fatal": fatal})
    if not ok:
        log(f"CHECK {'FAIL' if fatal else 'WARN'}: {name}: value={value} expected={expected}")
    return ok


def warn(msg):
    if msg not in WARNINGS:
        WARNINGS.append(msg)


def is_llm(cond):
    return cond.split("@")[0] in LLM_BASES


def r4(x):
    return None if x is None else round(float(x), 4)


# ---------------------------------------------------------------- samples and forecasts
class Sample:
    def __init__(self, label, rep, run, panel, overrides=None):
        self.label, self.rep, self.run, self.panel = label, rep, run, panel
        self.results = O / RUNDIR[run] / "work/results_tuned"
        self.overrides = overrides or {}

    def key(self):
        return (self.label, tuple(sorted((k, str(v)) for k, v in self.overrides.items())))


def samples(panel="five", refit=False, r1=False, only=None):
    out = []
    for label, rep, run in LABELS[panel]:
        if only and label not in only:
            continue
        ov = {}
        res = O / RUNDIR[run] / "work/results_tuned"
        if panel == "five" and label == "L1":
            ov["lstm"] = O / RUNDIR["tri_lean_exp3.4_lstm"] / "work/results_tuned"
        if refit:
            # As exp1/config/pooled_lean_rescored.yaml: the five-variable spec does not override the Llama 3
            # single model (its Llama row compares a refit pipeline with the primary-fit single model).
            conds = [c for c in LLM5 if c != "single_model_llm@llama3_70b"] if panel == "five" else LLM5
            for c in conds:
                ov[c] = res / "rescored_vitals_labs_extended"
            if panel == "nineteen":
                ov["lstm"] = res / "lstm_variants/delta"
        if r1 and label == "L3" and (R1_RESULTS / "full_pipeline_no_critic_raw.npz").is_file():
            ov["full_pipeline_no_critic"] = R1_RESULTS
        out.append(Sample(label, rep, run, panel, ov))
    return out


def has(sample, cond):
    if "+" in cond:
        return all(has(sample, m) for m in cond.split("+"))
    return (sample.overrides.get(cond, sample.results) / f"{cond}_raw.npz").is_file()


def fc(sample: Sample, cond: str) -> dict:
    """stay_ids, y_true, y_pred (+ y_raw for LLM conditions) of one condition in one sample,
    as pool_runs.condition_forecasts builds it (overrides; ensembles rebuilt when a member is overridden)."""
    key = ("fc", sample.key(), cond)
    if key in _C:
        return _C[key]
    members = cond.split("+")
    saved = sample.results / f"{cond}_raw.npz"
    if len(members) == 1 or (saved.exists() and not any(m in sample.overrides for m in members)):
        src = sample.overrides.get(cond, sample.results)
        d = ka.npz(src / f"{cond}_raw.npz")
        d["src"] = str(src)
    else:
        parts = [fc(sample, m) for m in members]
        for p in parts[1:]:
            if not np.array_equal(p["stay_ids"], parts[0]["stay_ids"]):
                raise ValueError(f"{sample.label}: members of {cond} forecast different patients")
        d = {"stay_ids": parts[0]["stay_ids"], "y_true": parts[0]["y_true"],
             "y_pred": np.mean([p["y_pred"] for p in parts], axis=0), "src": "rebuilt from members"}
    _C[key] = d
    return d


def ensure_raw(sample: Sample, cond: str) -> dict:
    """y_raw of an LLM condition; from the step-3 checkpoints when the results file lacks it (L1)."""
    d = fc(sample, cond)
    if "y_raw" not in d:
        src = Path(d["src"])
        ck = ka.checkpoints(str(src.parent.relative_to(O).parent), cond) if src == sample.results else None
        ok = (ck is not None and np.array_equal(ck["stay_ids"], d["stay_ids"])
              and ka.nan_equal(ck["y_pred"], d["y_pred"]) and "y_raw" in ck)
        check(f"{sample.label}:{cond}: y_raw from checkpoints (stay_ids and y_pred agree)", ok)
        if not ok:
            raise SystemExit(f"no y_raw for {sample.label}:{cond}")
        d["y_raw"] = ck["y_raw"]
        d["y_raw_source"] = "checkpoints"
    return d


def det_ids(sample: Sample) -> set:
    key = ("det", sample.label)
    if key not in _C:
        with open(sample.results / "statistical_analysis.json") as f:
            _C[key] = {int(s) for s in json.load(f)["RQ3_deterioration_subgroup"]["deteriorating_stay_ids"]}
    return _C[key]


def det_mask(sample: Sample, cond="naive") -> np.ndarray:
    ids = fc(sample, cond)["stay_ids"]
    d = det_ids(sample)
    return np.array([int(s) in d for s in ids])


def ppv(sample, cond, field="y_pred", var_idx=None, hours=None):
    """Per-patient sMAPE vector of one condition (optionally on some variables / hours)."""
    d = ensure_raw(sample, cond) if field == "y_raw" else fc(sample, cond)
    yt, yp = d["y_true"], d[field]
    if var_idx is not None:
        yt, yp = yt[..., var_idx], yp[..., var_idx]
    if hours is not None:
        yt, yp = yt[:, hours], yp[:, hours]
    return ka.per_patient(yt, yp)[0]


# ---------------------------------------------------------------- comparisons
def summary(d, bvals=None):
    mean, ci = ka.boot_ci(d)
    out = {"n": int(len(d)), "mean": mean, "ci95": ci, "wilcoxon_p": ka.wilcoxon_p(d),
           "share_a_better": float(np.mean(d < 0)) if len(d) else None}
    if bvals is not None and len(bvals):
        mb = float(np.mean(bvals))
        out["mean_b"] = mb
        out["rel_pct"] = 100 * mean / mb if mean is not None and mb else None
    return out


def compare(smp, a, b, fa="y_pred", fb="y_pred", var_idx=None, hours=None, subgroups=True):
    """A - B per-patient sMAPE: per sample, pooled (concatenated in sample order) and by subgroup."""
    smp = [s for s in smp if has(s, a) and has(s, b)]
    per, pooled, pooled_b, groups = {}, [], [], {"stable": ([], []), "deteriorating": ([], [])}
    for s in smp:
        da, db = fc(s, a), fc(s, b)
        if not np.array_equal(da["stay_ids"], db["stay_ids"]):
            raise ValueError(f"{s.label}: {a} and {b} forecast different patients")
        pa, pb = ppv(s, a, fa, var_idx, hours), ppv(s, b, fb, var_idx, hours)
        d = pa - pb
        keep = ~np.isnan(d)
        per[s.label] = summary(d[keep], pb[keep])
        per[s.label]["n_dropped"] = int((~keep).sum())
        pooled.append(d[keep]); pooled_b.append(pb[keep])
        if subgroups:
            det = det_mask(s, a)
            for g, m in (("stable", keep & ~det), ("deteriorating", keep & det)):
                groups[g][0].append(d[m]); groups[g][1].append(pb[m])
    out = {"a": a, "b": b, "field_a": fa, "field_b": fb, "samples": [s.label for s in smp], "per_sample": per}
    if smp:
        out["pooled"] = summary(np.concatenate(pooled), np.concatenate(pooled_b))
        if subgroups:
            sg = {g: summary(np.concatenate(v[0]), np.concatenate(v[1])) for g, v in groups.items()}
            out["subgroups"] = sg
            s_, t_ = np.concatenate(groups["stable"][0]), np.concatenate(groups["deteriorating"][0])
            out["subgroup_interaction_mannwhitney_p"] = float(mannwhitneyu(s_, t_).pvalue) if len(s_) and len(t_) else None
    return out


def pooled_mean(smp, cond, field="y_pred", var_idx=None):
    v = np.concatenate([ppv(s, cond, field, var_idx) for s in smp if has(s, cond)])
    m, ci = ka.boot_ci(v)
    return {"mean": m, "ci95": ci, "n": int((~np.isnan(v)).sum())}


def cell_pooled_mae(smp, cond, j):
    num = den = 0.0
    for s in smp:
        d = fc(s, cond)
        e = np.abs(d["y_true"][..., j] - d["y_pred"][..., j])
        num += np.nansum(e); den += np.sum(~np.isnan(e))
    return num / den


# ---------------------------------------------------------------- check
def check_pooled_json(fname, smp):
    ref = json.loads((REF / fname).read_text())
    for c in ref["comparisons"]:
        a, b = c["comparison"].split("_vs_")
        r = compare(smp, a, b)
        p, rp = r["pooled"], c["pooled"]
        tag = f"{fname}: {a} - {b}"
        check(f"{tag}: pooled mean_diff (1e-9)", abs(p["mean"] - rp["mean_diff"]) <= 1e-9, p["mean"], rp["mean_diff"])
        check(f"{tag}: pooled n, share better", p["n"] == rp["n"] and abs(p["share_a_better"] - rp["share_a_better"]) < 1e-12,
              [p["n"], p["share_a_better"]], [rp["n"], rp["share_a_better"]])
        if rp["wilcoxon_pvalue"] is not None:
            check(f"{tag}: pooled Wilcoxon p (rel 1e-6)",
                  abs(p["wilcoxon_p"] - rp["wilcoxon_pvalue"]) <= 1e-6 * max(rp["wilcoxon_pvalue"], 1e-300), p["wilcoxon_p"],
                  rp["wilcoxon_pvalue"])
        check(f"{tag}: pooled CI within 3e-4 of pool_runs (shared-generator CI)",
              max(abs(p["ci95"][0] - rp["mean_diff_ci95"][0]), abs(p["ci95"][1] - rp["mean_diff_ci95"][1])) <= 3e-4,
              p["ci95"], rp["mean_diff_ci95"], fatal=False)
        for lab, rep in zip(r["samples"], ref["samples"]):
            rs = c["per_sample"][rep]["all"]
            check(f"{tag}: {lab} mean_diff", abs(r["per_sample"][lab]["mean"] - rs["mean_diff"]) <= 1e-9,
                  r["per_sample"][lab]["mean"], rs["mean_diff"])
        for g in ("stable", "deteriorating"):
            rg = c["subgroups"][g]
            check(f"{tag}: {g} n and mean_diff", r["subgroups"][g]["n"] == rg["n"]
                  and abs(r["subgroups"][g]["mean"] - rg["mean_diff"]) <= 1e-9,
                  [r["subgroups"][g]["n"], r["subgroups"][g]["mean"]], [rg["n"], rg["mean_diff"]])
        mw = c["subgroup_interaction_mannwhitney_pvalue"]
        check(f"{tag}: Mann-Whitney p", abs(r["subgroup_interaction_mannwhitney_p"] - mw) <= 1e-9 * max(1, mw),
              r["subgroup_interaction_mannwhitney_p"], mw)


def cmd_check() -> bool:
    log("== check")
    for panel in ("five", "nineteen"):
        for s in samples(panel):
            ka.check_variables(panel, RUNDIR[s.run])
    s5, s5r, s19, s19r = samples("five"), samples("five", refit=True), samples("nineteen"), samples("nineteen", refit=True)
    for fname, smp in (("pooled_lean.json", s5), ("pooled_lean_rescored.json", s5r),
                       ("pooled_full_v3.json", s19), ("pooled_full_v3_rescored.json", s19r)):
        check_pooled_json(fname, smp)
        log(f"checked {fname}")
    exp = {"naive": 0.1240, "recent_mean": 0.1126, "persistence_blend": 0.1128, "gbm": 0.1131, "lstm": 0.1095,
           "single_model_llm": 0.1111, "full_pipeline": 0.1082, "full_pipeline_no_similarity": 0.1122,
           "single_model_llm@llama3_70b": 0.1113, "full_pipeline@llama3_70b": 0.1089, "full_pipeline+lstm": 0.1072}
    for c, e in exp.items():
        v = pooled_mean(s5, c)["mean"]
        check(f"pooled five-variable {c} (4 d.p.)", r4(v) == e, v, e)
    r = compare(s5, "full_pipeline", "single_model_llm")
    p = r["pooled"]
    check("pipeline - single: mean, p, share", r4(p["mean"]) == -0.0029 and f"{p['wilcoxon_p']:.1e}" == "3.3e-13"
          and round(p["share_a_better"], 3) == 0.582, [p["mean"], p["wilcoxon_p"], p["share_a_better"]], [-0.0029, 3.3e-13, 0.582])
    check("pipeline - single: CI (4 d.p., fresh RandomState(42))", [r4(x) for x in p["ci95"]] == [-0.0036, -0.0022],
          p["ci95"], [-0.0036, -0.0022], fatal=False)
    sg = r["subgroups"]
    check("subgroups pipeline - single: stable/deteriorating means and n, MW p",
          r4(sg["stable"]["mean"]) == -0.0028 and sg["stable"]["n"] == 972 and r4(sg["deteriorating"]["mean"]) == -0.0032
          and sg["deteriorating"]["n"] == 378 and round(r["subgroup_interaction_mannwhitney_p"], 3) == 0.944,
          [sg["stable"]["mean"], sg["stable"]["n"], sg["deteriorating"]["mean"], sg["deteriorating"]["n"],
           r["subgroup_interaction_mannwhitney_p"]], [-0.0028, 972, -0.0032, 378, 0.944])
    for lab, e in (("L1", 0.1094), ("L2", 0.1073)):
        sm = [s for s in s5 if s.label == lab][0]
        v = float(np.nanmean(ppv(sm, "full_pipeline_no_critic")))
        check(f"no-critic pipeline {lab} y_pred (4 d.p.)", r4(v) == e, v, e)
    for c, e in zip(LLM5, (0.1166, 0.1173, 0.1423, 0.1419, 0.1396)):
        v = pooled_mean(s5, c, "y_raw")["mean"]
        check(f"raw pooled {c} (4 d.p.)", r4(v) == e, v, e)
    # RQ2 run
    rq = rq2_sample()
    arms = {"llm_critic": "full_pipeline@llama3_70b", "no_critic": "full_pipeline_no_critic@llama3_70b",
            "clip_only": "full_pipeline_clip_critic@llama3_70b"}
    for arm, e in zip(arms, (0.1096, 0.1097, 0.1095)):
        v = float(np.nanmean(ppv(rq, arms[arm])))
        check(f"RQ2 {arm} mean (4 d.p.)", r4(v) == e, v, e)
    for arm, e in (("no_critic", 0.75), ("clip_only", 0.65)):
        rr = compare([rq], arms[arm], arms["llm_critic"], subgroups=False)
        pv = rr["pooled"]["wilcoxon_p"]
        check(f"RQ2 p {arm} vs LLM critic (2 d.p.)", round(pv, 2) == e, pv, e)
    l1 = s5[0]
    check("RQ2 run forecasts L1's test patients", np.array_equal(fc(rq, arms["llm_critic"])["stay_ids"], fc(l1, "naive")["stay_ids"]))
    r = compare(s19, "full_pipeline", "single_model_llm")
    check("19-var pipeline - single (primary): mean, p", r4(r["pooled"]["mean"]) == -0.0013 and f"{r['pooled']['wilcoxon_p']:.1e}" == "1.2e-11",
          [r["pooled"]["mean"], r["pooled"]["wilcoxon_p"]], [-0.0013, 1.2e-11])
    r = compare(s19r, "full_pipeline", "single_model_llm")
    check("19-var pipeline - single (refit): mean, p", r4(r["pooled"]["mean"]) == 0.0001 and round(r["pooled"]["wilcoxon_p"], 2) == 0.46,
          [r["pooled"]["mean"], r["pooled"]["wilcoxon_p"]], [0.0001, 0.46])
    mae = {c: [round(cell_pooled_mae(s5, c, j), 1) for j in (0, 3)] for c in ("full_pipeline", "single_model_llm", "naive")}
    check("MAE heart rate pipeline / single / naive (1 d.p.; pipeline corrected 9.3 -> 9.2)",
          [mae[c][0] for c in mae] == [9.2, 9.6, 10.2], [mae[c][0] for c in mae], [9.2, 9.6, 10.2])
    check("MAE MAP pipeline / single (1 d.p.)", [mae["full_pipeline"][1], mae["single_model_llm"][1]] == [8.7, 8.9],
          [mae["full_pipeline"][1], mae["single_model_llm"][1]], [8.7, 8.9])
    cov = coverage_table(s5)
    cb = {c: cov[c]["pooled"]["coverage_before"] for c in ("single_model_llm", "full_pipeline")}
    check("model-stated coverage single ≈ 0.38, pipeline ≈ 0.46 (2 d.p.)",
          round(cb["single_model_llm"], 2) == 0.38 and round(cb["full_pipeline"], 2) == 0.46, cb, [0.38, 0.46], fatal=False)
    ca = [cov[c]["pooled"]["coverage_after"] for c in cov]
    check("calibrated coverage of every condition in 0.88-0.91 (pooled)", all(0.875 <= x < 0.915 for x in ca),
          [min(ca), max(ca)], [0.88, 0.91], fatal=False)
    for c, rng_ in (("single_model_llm", (3.7, 10.1)), ("full_pipeline", (2.4, 3.9))):
        fs = [f for s in s5 for f in ka.calibration(RUNDIR[s.run])["conditions"][c]["factors"].values()]
        check(f"conformal factors {c} range (1 d.p.; manuscript corrected to actual)",
              (round(min(fs), 1), round(max(fs), 1)) == rng_, [min(fs), max(fs)], list(rng_), fatal=False)
    fatal = [c for c in CHECKS if not c["pass"] and c["fatal"]]
    log(f"checks: {sum(c['pass'] for c in CHECKS)}/{len(CHECKS)} passed; fatal failures {len(fatal)}")
    return not fatal


def rq2_sample():
    s = Sample("RQ2", "s42", "tri_lean_exp3.4", "five")
    s.results = O / RQ2_RUN / "work/results_tuned"
    s.label = "RQ2"
    return s


# ---------------------------------------------------------------- coverage (C6, check)
def coverage_table(smp, conds=None):
    """Model-stated and calibrated 90% coverage (pooled over samples, cell-pooled) and calibrated width
    per variable; calibrated interval = y_pred -/+ f_v x (y_pred - y_lower / y_upper - y_pred)
    (calibrate.apply_factors), factors from each run's calibration.json."""
    from calibrate import apply_factors
    conds = conds or ["naive", "recent_mean", "persistence_blend", "gbm", "lstm", "single_model_llm", "full_pipeline",
                      "full_pipeline_no_similarity", "full_pipeline_no_critic", "single_model_llm@llama3_70b",
                      "full_pipeline@llama3_70b", "full_pipeline+lstm"]
    out = {}
    for c in conds:
        acc = {"in_b": np.zeros(5), "in_a": np.zeros(5), "n": np.zeros(5), "w_b": np.zeros(5), "w_a": np.zeros(5),
               "nw": np.zeros(5)}
        per_rep, used = {}, []
        for s in smp:
            if not has(s, c):
                continue
            ov = s.overrides.get(c)
            cal_src = ov if ov is not None else s.results
            calj = json.loads((cal_src / "calibration.json").read_text()) if (cal_src / "calibration.json").is_file() \
                else ka.calibration(RUNDIR[s.run])
            entry = calj["conditions"].get(c)
            if entry is None:
                warn(f"coverage: no calibration entry for {s.label}:{c}")
                continue
            if fc(s, c)["src"] == "rebuilt from members":
                warn(f"coverage: {s.label}:{c} is rebuilt from members (overridden LSTM); its interval is not reported")
                continue
            z = ka.npz(Path(fc(s, c)["src"]) / f"{c}_raw.npz")
            yt, yp, yl, yu = z["y_true"], z["y_pred"], z["y_lower"], z["y_upper"]
            lo, hi = apply_factors(yp, yl, yu, entry["factors"], FIVE)
            obs = ~np.isnan(yt) & ~np.isnan(yl) & ~np.isnan(yu)
            with np.errstate(invalid="ignore"):
                inb = (yt >= yl) & (yt <= yu)
                ina = (yt >= lo) & (yt <= hi)
            acc["in_b"] += (inb & obs).sum((0, 1)); acc["in_a"] += (ina & obs).sum((0, 1)); acc["n"] += obs.sum((0, 1))
            wm = ~np.isnan(yl) & ~np.isnan(yu)
            acc["w_b"] += np.where(wm, yu - yl, 0).sum((0, 1)); acc["w_a"] += np.where(wm, hi - lo, 0).sum((0, 1))
            acc["nw"] += wm.sum((0, 1))
            per_rep[s.label] = {"factors": entry["factors"],
                                "coverage_before": float((inb & obs).sum() / obs.sum()),
                                "coverage_after": float((ina & obs).sum() / obs.sum())}
            used.append(s.label)
        if not used:
            continue
        out[c] = {"samples": used, "per_replication": per_rep,
                  "pooled": {"coverage_before": float(acc["in_b"].sum() / acc["n"].sum()),
                             "coverage_after": float(acc["in_a"].sum() / acc["n"].sum()),
                             "per_variable": {v: {"coverage_before": float(acc["in_b"][j] / acc["n"][j]),
                                                  "coverage_after": float(acc["in_a"][j] / acc["n"][j]),
                                                  "width_before": float(acc["w_b"][j] / acc["nw"][j]),
                                                  "width_after": float(acc["w_a"][j] / acc["nw"][j])}
                                              for j, v in enumerate(FIVE)}}}
    return out


# ---------------------------------------------------------------- tensors (obs windows) via the experiment code
def tensors(run: str, interpolate=True) -> dict:
    key = ("tensors", run, interpolate)
    if key in _C:
        return _C[key]
    import harmonization_agent as ha
    cfg = ka.run_cfg(RUNDIR[run])
    work = O / RUNDIR[run] / "work"
    cohort, panel = pd.read_parquet(work / "cohort.parquet"), pd.read_parquet(work / "panel_long.parquet")
    orig = ha._interpolate_short_gaps
    if not interpolate:
        ha._interpolate_short_gaps = lambda arr, max_gap_hours=3: arr
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            t = ha.build_tensors(cfg, cohort, panel)
    finally:
        ha._interpolate_short_gaps = orig
    _C[key] = (t, cohort)
    return _C[key]


def obs_for(sample: Sample, ids) -> np.ndarray:
    t, _ = tensors(sample.run)
    return np.stack([t[int(s)]["obs"] for s in ids])


# ---------------------------------------------------------------- C1
def c1():
    log("== C1")
    from common import hard_ranges
    from forecasting_agent import postprocess_arrays
    s5, s5r1 = samples("five"), samples("five", r1=True)
    out = {"C1a": {}, "C1b": {}, "C1c": {}, "C1d": {}}
    pairs = [("full_pipeline", "single_model_llm"), ("full_pipeline", "full_pipeline_no_similarity"),
             ("full_pipeline_no_critic", "single_model_llm"), ("full_pipeline@llama3_70b", "single_model_llm@llama3_70b")]
    for a, b in pairs:
        smp = s5r1 if "no_critic" in a else s5
        out["C1a"][f"{a} - {b}"] = {"raw": compare(smp, a, b, "y_raw", "y_raw"), "final": compare(smp, a, b)}
    s19 = samples("nineteen")
    for a, b in pairs[:1] + pairs[3:]:
        out["C1a"][f"nineteen: {a} - {b}"] = {"raw": compare(s19, a, b, "y_raw", "y_raw"), "final": compare(s19, a, b)}

    # C1b: decomposition with the experiment's postprocess_arrays
    conds = ["single_model_llm", "full_pipeline", "full_pipeline_no_similarity", "full_pipeline_no_critic",
             "single_model_llm@llama3_70b", "full_pipeline@llama3_70b"]
    trans = {}
    for s in s5r1:
        cfg = ka.run_cfg(RUNDIR[s.run])
        hard = np.array([hard_ranges(cfg)[v] for v in FIVE])
        window = (cfg.get("forecasting_agent") or {}).get("level_window_hours", 6)
        for c in conds:
            if not has(s, c):
                continue
            d = ensure_raw(s, c)
            src = s.overrides.get(c)
            calj = json.loads((src / "calibration.json").read_text()) if src is not None else ka.calibration(RUNDIR[s.run])
            pp = calj["conditions"][c]["postprocess"]
            lam, w = float(pp["drift_damping"]), float(pp["level_anchor_weight"])
            obs = obs_for(s, d["stay_ids"])
            ys = {"raw": d["y_raw"]}
            for name, (ww, ll) in {"anchor_only": (w, 1.0), "damping_only": (0.0, lam), "both": (w, lam)}.items():
                ys[name] = postprocess_arrays(d["y_raw"], obs, {"drift_damping": ll, "level_anchor_weight": ww,
                                                                 "level_window_hours": window}, hard)
            both, yp = ys["both"], d["y_pred"]
            m = ~np.isnan(both) & ~np.isnan(yp)
            diff = np.abs(both - yp)[m]
            n_diff = int((diff > 1e-9).sum())
            base = c.split("@")[0]
            if base in ("single_model_llm", "full_pipeline_no_critic"):
                check(f"C1b {s.label}:{c}: rebuilt y_pred (both) == y_pred to 1e-9", n_diff == 0 and
                      ka.nan_equal(np.isnan(both), np.isnan(yp)), {"max_abs": float(diff.max()) if diff.size else 0, "n_cells_differ": n_diff}, 0)
            trans[(s.label, c)] = {"pp": {"w": w, "lambda": lam}, "n_cells_differ_from_y_pred": n_diff,
                                   "max_abs_diff": float(diff.max()) if diff.size else 0.0,
                                   "pp_vec": {k: ka.per_patient(d["y_true"], v)[0] for k, v in ys.items()},
                                   "y": ys, "y_true": d["y_true"], "y_pred": yp, "ids": d["stay_ids"]}
    T = ["raw", "anchor_only", "damping_only", "both"]
    dec = {"per_condition": {}, "pipeline_minus_single": {}}
    for c in conds:
        labs = [s.label for s in s5r1 if (s.label, c) in trans]
        if not labs:
            continue
        row = {"replications": labs,
               "postprocess": {l: trans[(l, c)]["pp"] for l in labs},
               "cells_where_both_differs_from_y_pred": {l: trans[(l, c)]["n_cells_differ_from_y_pred"] for l in labs}}
        for t in T:
            v = np.concatenate([trans[(l, c)]["pp_vec"][t] for l in labs])
            m_, ci = ka.boot_ci(v)
            row[t] = {"mean": m_, "ci95": ci}
        dec["per_condition"][c] = row
    for a, b in (("full_pipeline", "single_model_llm"), ("full_pipeline_no_critic", "single_model_llm"),
                 ("full_pipeline@llama3_70b", "single_model_llm@llama3_70b")):
        labs = [s.label for s in s5r1 if (s.label, a) in trans and (s.label, b) in trans]
        res = {"replications": labs}
        for t in T:
            d = np.concatenate([trans[(l, a)]["pp_vec"][t] - trans[(l, b)]["pp_vec"][t] for l in labs])
            pb = np.concatenate([trans[(l, b)]["pp_vec"][t] for l in labs])
            k = ~np.isnan(d)
            res[t] = summary(d[k], pb[k])
        dec["pipeline_minus_single"][f"{a} - {b}"] = res
    out["C1b"] = dec

    # C1c: level vs trajectory
    blocks = {"h1": [0], "h2_24": list(range(1, 24)), "h1_6": list(range(0, 6)), "h7_12": list(range(6, 12)),
              "h13_18": list(range(12, 18)), "h19_24": list(range(18, 24))}
    lt = {"by_hours": {}, "hour1_signed_error": {}, "trend_magnitude": {}, "per_replication_trend": {}}
    for field in ("y_raw", "y_pred"):
        for a, b in (("full_pipeline", "single_model_llm"), ("full_pipeline_no_similarity", "single_model_llm"),
                     ("full_pipeline", "full_pipeline_no_similarity"), ("full_pipeline_no_critic", "single_model_llm"),
                     ("full_pipeline@llama3_70b", "single_model_llm@llama3_70b")):
            smp = s5r1 if "no_critic" in a else s5
            lt["by_hours"][f"{field}: {a} - {b}"] = {
                k: compare(smp, a, b, field, field, hours=h, subgroups=False)["pooled"] for k, h in blocks.items()}
        for c in conds + ["naive", "recent_mean"]:
            smp = s5r1 if c == "full_pipeline_no_critic" else s5
            f = field if is_llm(c) else "y_pred"
            lt["by_hours"].setdefault("means", {}).setdefault(field, {})[c] = {
                k: float(np.nanmean(np.concatenate([ppv(s, c, f, hours=h) for s in smp if has(s, c)]))) for k, h in blocks.items()}
    for c in conds + ["naive", "truth"]:
        for field in ("y_raw", "y_pred"):
            if c in ("naive", "truth") and field == "y_raw":
                continue
            smp = s5r1 if c == "full_pipeline_no_critic" else s5
            cc = c if c != "truth" else "naive"
            src = [ensure_raw(s, cc) if field == "y_raw" else fc(s, cc) for s in smp if has(s, cc)]
            yt = np.concatenate([d["y_true"] for d in src])
            yh = yt if c == "truth" else np.concatenate([d[field] for d in src])
            key = f"{c}" if c in ("naive", "truth") else f"{c} [{field}]"
            if c != "truth":
                e1 = yh[:, 0, :] - yt[:, 0, :]
                lt["hour1_signed_error"][key] = {v: {"mean": float(np.nanmean(e1[:, j])), "n_cells": int((~np.isnan(e1[:, j])).sum())}
                                                 for j, v in enumerate(FIVE)}
            tr = np.abs(yh[:, 23, :] - yh[:, 0, :])
            lt["trend_magnitude"][key] = {v: {"median": float(np.nanmedian(tr[:, j])), "n": int((~np.isnan(tr[:, j])).sum())}
                                          for j, v in enumerate(FIVE)}
    for s in s5r1:
        rep = {}
        for c in ("single_model_llm", "full_pipeline", "full_pipeline_no_similarity", "full_pipeline_no_critic"):
            if not has(s, c):
                continue
            d = ensure_raw(s, c)
            for field in ("y_raw", "y_pred"):
                tr = np.abs(d[field][:, 23, :] - d[field][:, 0, :])
                rep[f"{c} [{field}]"] = {v: float(np.nanmedian(tr[:, j])) for j, v in enumerate(FIVE)}
        tt = np.abs(fc(s, "naive")["y_true"][:, 23, :] - fc(s, "naive")["y_true"][:, 0, :])
        rep["truth"] = {v: float(np.nanmedian(tt[:, j])) for j, v in enumerate(FIVE)}
        lt["per_replication_trend"][s.label] = rep
    out["C1c"] = lt

    # C1d: no-similarity outlier vs trend hint
    from common import forecasting_settings
    d1 = {}
    for s in s5:
        cfg = ka.run_cfg(RUNDIR[s.run])
        hints = {c: forecasting_settings(cfg, c).get("trend_hint", "(default)") for c in
                 ("single_model_llm", "full_pipeline", "full_pipeline_no_similarity", "full_pipeline_no_critic")}
        raw = {c: float(np.nanmean(ppv(s, c, "y_raw"))) for c in ("single_model_llm", "full_pipeline", "full_pipeline_no_similarity")
               if has(s, c)}
        d1[s.label] = {"trend_hint": hints, "per_condition_prompts": "per_condition" in (cfg.get("forecasting_agent") or {}),
                       "raw_smape": raw, "median_abs_change_h1_to_h24": lt["per_replication_trend"][s.label]}
    out["C1d"] = d1
    _C["C1"] = out
    return out


# ---------------------------------------------------------------- C2
def c2():
    log("== C2")
    smp = samples("five", r1=True)
    smp = [s for s in smp if has(s, "full_pipeline_no_critic")]
    n_reps = len(smp)
    if n_reps < 3:
        warn("C2: R1 not available; the retrieval-augmented single agent is reported on L1 + L2 (n = 900)")
    out = {"n_reps": n_reps, "replications": [s.label for s in smp], "comparisons": {}}
    for b in ("single_model_llm", "full_pipeline", "full_pipeline_no_similarity", "lstm", "recent_mean", "naive"):
        out["comparisons"][f"full_pipeline_no_critic - {b}"] = compare(smp, "full_pipeline_no_critic", b)
    out["no_critic_mean"] = pooled_mean(smp, "full_pipeline_no_critic")
    out["mae"] = {}
    for c in ("full_pipeline_no_critic", "single_model_llm", "full_pipeline"):
        out["mae"][c] = {v: cell_pooled_mae(smp, c, j) for j, v in ((0, "heart_rate"), (3, "map"))}
    out["mae_diff_ci"] = mae_diffs(smp, "full_pipeline_no_critic", "single_model_llm")
    return out


def mae_diffs(smp, a, b, conds_extra=()):
    """Per-variable cell-pooled MAE of a and b and a - b with a shared patient-bootstrap index (analysis B)."""
    Sa, Sb, Na, Nb = [], [], [], []
    for s in smp:
        da, db = fc(s, a), fc(s, b)
        ea, eb = np.abs(da["y_true"] - da["y_pred"]), np.abs(db["y_true"] - db["y_pred"])
        Sa.append(np.nansum(ea, 1)); Na.append((~np.isnan(ea)).sum(1))
        Sb.append(np.nansum(eb, 1)); Nb.append((~np.isnan(eb)).sum(1))
    Sa, Sb, Na, Nb = map(np.concatenate, (Sa, Sb, Na, Nb))
    n = len(Sa)
    idx = np.random.RandomState(SEED).randint(0, n, size=(B, n))
    ma, mb = Sa.sum(0) / Na.sum(0), Sb.sum(0) / Nb.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ba, bb = Sa[idx].sum(1) / Na[idx].sum(1), Sb[idx].sum(1) / Nb[idx].sum(1)
    pct = lambda x: [float(np.percentile(x[np.isfinite(x)], 2.5)), float(np.percentile(x[np.isfinite(x)], 97.5))]
    return {v: {"mae_a": float(ma[j]), "mae_a_ci95": pct(ba[:, j]), "mae_b": float(mb[j]), "mae_b_ci95": pct(bb[:, j]),
                "diff": float(ma[j] - mb[j]), "diff_ci95": pct(ba[:, j] - bb[:, j])} for j, v in enumerate(FIVE)}


# ---------------------------------------------------------------- C3
def c3():
    log("== C3")
    s5, s5r, s19, s19r = samples("five"), samples("five", refit=True), samples("nineteen"), samples("nineteen", refit=True)
    out = {"table3": {}, "critic": {}, "nineteen": {}, "five_on_19_cohort": {}}
    rows = [("full_pipeline", "single_model_llm", s5, "primary"),
            ("full_pipeline@llama3_70b", "single_model_llm@llama3_70b", s5, "llama3"),
            ("full_pipeline", "single_model_llm", s5r, "sensitivity_refit"),
            ("full_pipeline", "full_pipeline_no_similarity", s5, "primary"),
            ("full_pipeline", "lstm", s5, "primary"), ("full_pipeline", "recent_mean", s5, "primary"),
            ("full_pipeline", "naive", s5, "primary"), ("full_pipeline+lstm", "full_pipeline", s5, "primary")]
    for a, b, smp, tag in rows:
        out["table3"][f"{a} - {b} ({tag})"] = compare(smp, a, b)
    l1, l2 = s5[0], s5[1]
    out["critic"]["L1: full_pipeline - full_pipeline_no_critic"] = compare([l1], "full_pipeline", "full_pipeline_no_critic")
    out["critic"]["L1+L2: full_pipeline - full_pipeline_no_critic"] = compare([l1, l2], "full_pipeline", "full_pipeline_no_critic")
    rq = rq2_sample()
    arms = {"llm_critic": "full_pipeline@llama3_70b", "no_critic": "full_pipeline_no_critic@llama3_70b",
            "clip_only": "full_pipeline_clip_critic@llama3_70b"}
    for a, b in (("llm_critic", "no_critic"), ("llm_critic", "clip_only"), ("clip_only", "no_critic")):
        out["critic"][f"RQ2: {a} - {b}"] = compare([rq], arms[a], arms[b], subgroups=False)
    out["critic"]["RQ2_counts"] = {arm: ({k: int(fc(rq, c)[k]) for k in ("precritic_violations", "critic_clipped", "n_cells")}
                                         if "precritic_violations" in fc(rq, c) else None) for arm, c in arms.items()}
    vi = [FULL.index(v) for v in VITALS19]
    li = [FULL.index(v) for v in LABS19]
    for tag, smp in (("primary", s19), ("refit", s19r)):
        out["nineteen"][f"full_pipeline - single_model_llm ({tag})"] = compare(smp, "full_pipeline", "single_model_llm")
        out["nineteen"][f"full_pipeline - single_model_llm, vital signs ({tag})"] = compare(smp, "full_pipeline", "single_model_llm", var_idx=vi)
        out["nineteen"][f"full_pipeline - single_model_llm, laboratory values ({tag})"] = compare(smp, "full_pipeline", "single_model_llm", var_idx=li)
    out["nineteen"]["full_pipeline - full_pipeline_no_similarity"] = compare(s19, "full_pipeline", "full_pipeline_no_similarity")
    out["nineteen"]["full_pipeline - naive"] = compare(s19, "full_pipeline", "naive")
    out["nineteen"]["critic_replay"] = critic_replay_19()
    # five variables on the 19-variable cohort
    a = Sample("FC", "s42", "tri_lean_exp3.4", "five"); a.results = O / FULLCOHORT_RUN / "work/results_tuned"
    f = Sample("FIR", "s42", "tri_lean_exp3.4", "nineteen"); f.results = O / FIR_RUN / "work/results_tuned"
    da, df = fc(a, "full_pipeline"), fc(f, "full_pipeline")
    check("five-on-19: same patients", np.array_equal(da["stay_ids"], df["stay_ids"]))
    p5 = ka.per_patient(da["y_true"], da["y_pred"])[0]
    p19 = ka.per_patient(df["y_true"][..., :5], df["y_pred"][..., :5])[0]
    check("five-on-19: y_true of the core five equal", ka.nan_equal(da["y_true"], df["y_true"][..., :5]), fatal=False)
    d = p5 - p19
    k = ~np.isnan(d)
    out["five_on_19_cohort"] = {"five_variable_forecast_mean": float(np.nanmean(p5)),
                                "nineteen_variable_forecast_core5_mean": float(np.nanmean(p19)),
                                "five_minus_nineteen": summary(d[k], p19[k])}
    return out


def critic_replay_19():
    d = O / "nibi_full_oct13/nibi/work/results_tuned/critic_replay"
    out = {"files": sorted(p.name for p in d.iterdir())}
    js = json.loads((d / "critic_replay_full_pipeline.json").read_text())

    def scalars(o, path=""):
        res = {}
        if isinstance(o, dict):
            for k, v in o.items():
                if "stay" in k.lower():
                    continue
                res.update(scalars(v, f"{path}.{k}" if path else k))
        elif isinstance(o, (int, float)) and not isinstance(o, bool):
            res[path] = o
        elif isinstance(o, str) and len(o) < 200:
            res[path] = o
        return res
    out["json_scalars"] = scalars(js)
    arms = {}
    for name in ("llm_critic_raw_global_standard", "no_critic_global_standard", "clip_raw_global_standard",
                 "llm_critic_raw_vitals_labs_extended", "no_critic_vitals_labs_extended", "clip_raw_vitals_labs_extended"):
        p = d / f"{name}_raw.npz"
        if p.is_file():
            z = ka.npz(p)
            arms[name] = {"pp": ka.per_patient(z["y_true"], z["y_pred"])[0], "ids": z["stay_ids"]}
    res = {}
    for st in ("global_standard", "vitals_labs_extended"):
        names = [f"llm_critic_raw_{st}", f"no_critic_{st}", f"clip_raw_{st}"]
        if not all(n in arms for n in names):
            continue
        for x, y in ((0, 1), (0, 2), (2, 1)):
            a, b = arms[names[x]], arms[names[y]]
            if not np.array_equal(a["ids"], b["ids"]):
                continue
            dd = a["pp"] - b["pp"]
            k = ~np.isnan(dd)
            res[f"{names[x]} - {names[y]}"] = {"mean": float(dd[k].mean()), "max_abs_patient_diff": float(np.abs(dd[k]).max()),
                                                "mean_a": float(np.nanmean(a["pp"])), "mean_b": float(np.nanmean(b["pp"])),
                                                "wilcoxon_p": ka.wilcoxon_p(dd[k]), "n": int(k.sum())}
    out["arm_differences"] = res
    return out


# ---------------------------------------------------------------- C4
def c4():
    log("== C4")
    out = {}
    for label, rep, run in LABELS["five"]:
        rounds = json.loads((O / RUNDIR[run] / "work/results/tuning/rounds.json").read_text())
        trials = pd.read_csv(O / RUNDIR[run] / "work/results/tuning/trials.csv")
        rr = {}
        for r in rounds:
            entry = {k: r.get(k) for k in ("conditions", "per_condition", "winner", "objective", "incumbent_before")}
            entry["candidates"] = r.get("candidates")
            if r["round"] in ("k_neighbors", "similarity_context"):
                tr = trials[trials["round"] == r["round"]]
                entry["trials"] = [{"trial": t["trial"], "objective": t["objective"], "fallback_rate": t["fallback_rate"],
                                    "interval_coverage": t["interval_coverage"], "plausibility_violation_rate": t["plausibility_violation_rate"],
                                    "n_patients": int(t["n_patients"]), "overrides": t["overrides"]} for _, t in tr.iterrows()]
            rr[r["round"]] = entry
        k = rr.get("k_neighbors")
        if k:
            inc = k["candidates"]["incumbent"]["objective"]
            k["summary"] = {"k30_incumbent": inc, "k10": k["candidates"].get("k10", {}).get("objective"),
                            "k50": k["candidates"].get("k50", {}).get("objective"), "threshold": 0.002,
                            "best_improvement": inc - min(v["objective"] for n, v in k["candidates"].items() if n != "incumbent"),
                            "decision": k["winner"]}
        out[label] = {"run": RUNDIR[run], "rounds": rr}
        sc = rr.get("similarity_context")
        exp = {"L1": (0.1324, 0.1139), "L2": (0.1360, 0.1100), "L3": (0.1356, 0.1170)}[label]
        if sc:
            check(f"C4 {label}: similarity-context round incumbent -> selected (4 d.p.)",
                  (r4(sc["incumbent_before"]), r4(sc["objective"])) == exp, [sc["incumbent_before"], sc["objective"]], list(exp))
    return out


# ---------------------------------------------------------------- outputs
def header(analysis, runs):
    return {"analysis": analysis,
            "code": {"script": "kuo1_analyses.py", "sha256": ka.sha256(Path(__file__)), "experiment_commit": EXPERIMENT_COMMIT},
            "conventions": {"smape_eps": 1e-8, "bootstrap_B": B, "bootstrap_seed": SEED,
                            "bootstrap": "percentile over patients, unstratified, fresh RandomState(42) per CI (rng.choice loop, evaluate_results.bootstrap_ci)",
                            "cell_pooled_bootstrap": "RandomState(42).randint(0, n, (2000, n)) shared across variables/conditions",
                            "wilcoxon": "scipy.stats.wilcoxon defaults", "interaction": "scipy.stats.mannwhitneyu defaults",
                            "difference": "A - B per-patient sMAPE; negative = A better; rel_pct = 100 * mean / mean_B",
                            "pooling": "concatenation in the order L1, L2, L3 (F1, F2, F3)"},
            "runs": runs}


def strip(o):
    """Drop private keys (arrays) before writing."""
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if not isinstance(v, np.ndarray) and k not in ("y", "pp_vec", "ids", "y_true", "y_pred")}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o


def write_json(name, analysis, body, runs=None):
    runs = runs or {f"{l} ({p})": RUNDIR[r] for p in LABELS for l, _, r in LABELS[p]}
    doc = {**header(analysis, runs), **strip(body)}
    with open(OUT / name, "w") as f:
        json.dump(ka.clean(doc), f, indent=1, allow_nan=False)
    log(f"wrote {name}")



# ---------------------------------------------------------------- C5
def c5():
    log("== C5")
    import os
    from common import cfg_for_prompt_group
    from forecasting_agent import ForecastingAgent, _format_similarity_trajectory
    from harmonization_agent import reference_stats
    from similarity_agent import SimilarityAgent
    out = {"C5_1_retrieval": {}, "C5_2_prompt_length": {}, "C5_3_inference_time": {}, "C5_4_unobserved": {},
           "C5_5_interpolation": {}, "C5_6_vasopressor_at_baseline": {}}
    out["cpu_threads"] = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "SLURM_CPUS_PER_TASK")}
    s5 = samples("five")
    per_run = {}
    for s in s5:
        t, cohort = tensors(s.run)
        train = {int(i): t[int(i)] for i in cohort.loc[cohort["split"] == "train", "stay_id"]}
        test_ids = [int(i) for i in fc(s, "naive")["stay_ids"]]
        per_run[s.label] = (t, cohort, train, test_ids)
    # C5.1 retrieval overhead (L3)
    t, cohort, train, test_ids = per_run["L3"]
    cfg = ka.run_cfg(RUNDIR["ror_lean_exp5"])
    k = cfg["similarity_agent"]["k_neighbors"]
    builds, queries, renders = [], [], []
    for _ in range(5):
        t0 = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            sim = SimilarityAgent(FIVE, k=k).fit(train)
        builds.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        ctxs = [sim.query(t[i]["obs"]) for i in test_ids]
        queries.append(time.perf_counter() - t0)
        units = {v["name"]: v["unit"] for v in cfg["variables"]}
        t0 = time.perf_counter()
        for c_ in ctxs:
            _format_similarity_trajectory(c_, FIVE, units, 24)
        renders.append(time.perf_counter() - t0)
    out["C5_1_retrieval"] = {"replication": "L3", "n_train": len(train), "n_test_queries": len(test_ids), "k": k,
                             "index_build_s_median": statistics.median(builds), "queries_450_s_median": statistics.median(queries),
                             "per_query_ms_median": 1000 * statistics.median(queries) / len(test_ids),
                             "render_context_450_s_median": statistics.median(renders), "repeats": 5,
                             "timer": "time.perf_counter wall time, one job CPU core"}
    # C5.2 prompt length (L3 test set)
    ref = reference_stats(train, FIVE)
    agents = {c: ForecastingAgent(None, cfg_for_prompt_group(cfg, c), ref) for c in ("single_model_llm", "full_pipeline")}
    lens = {c: {"chars": [], "words": []} for c in agents}
    for i, ctx in zip(test_ids, ctxs):
        for c, ag in agents.items():
            pr = ag.build_prompt(t[i]["obs"], similarity_context=ctx if c == "full_pipeline" else None)
            lens[c]["chars"].append(len(pr)); lens[c]["words"].append(len(pr.split()))
    out["C5_2_prompt_length"] = {"replication": "L3", "unit": "characters and whitespace-separated words (no offline Llama 3 tokenizer; "
                                 "token counts were not recorded per request)",
                                 "system_prompt_chars": len(agents["full_pipeline"].system_prompt),
                                 **{c: {m: {"mean": float(np.mean(v)), "min": int(min(v)), "max": int(max(v))} for m, v in lens[c].items()}
                                    for c in agents},
                                 "added_by_similarity_context_chars_mean": float(np.mean(lens["full_pipeline"]["chars"]) - np.mean(lens["single_model_llm"]["chars"]))}
    # C5.3 inference time from job logs
    out["C5_3_inference_time"] = inference_times()
    # C5.4 unobserved variables
    j = FIVE.index("lactate")
    u = {"prompt_rule_unobserved": "forecasting_agent.py:165-170: '- {var}: not measured in this window; typical value in this ICU cohort: "
                                   "median {median}{unit} (interquartile range {q1}–{q3})' (training-cohort reference_stats)",
         "similarity_rule": "forecasting_agent.py:231-251: per variable and reported hour (+1, +6, +12, +18, +24 h) the neighbours' "
                            "median [IQR] is shown only if >= 3 of the k = 30 neighbours had a value; otherwise that hour is omitted, and a "
                            "variable with no reported hour is left out of the block",
         "per_replication": {}}
    for s in s5:
        t, cohort, train, test_ids = per_run[s.label]
        cfg_r = ka.run_cfg(RUNDIR[s.run])
        with contextlib.redirect_stdout(io.StringIO()):
            sim = SimilarityAgent(FIVE, k=cfg_r["similarity_agent"]["k_neighbors"]).fit(train)
        no_lac = sum(np.isnan(t[i]["obs"][:, j]).all() for i in test_ids)
        hrs = [1, 6, 12, 18, 24]
        cnt = np.zeros((len(hrs), 31), int)
        for i in test_ids:
            nh = sim.query(t[i]["obs"])["neighbor_horizons"][:, :, j]
            for hi, h in enumerate(hrs):
                cnt[hi, int((~np.isnan(nh[:, h - 1])).sum())] += 1
        tot = len(test_ids) * len(hrs)
        u["per_replication"][s.label] = {
            "n_test": len(test_ids), "no_lactate_in_observation_window": int(no_lac),
            "patient_hours": tot,
            "neighbours_with_lactate_lt5": int(cnt[:, :5].sum()), "neighbours_with_lactate_lt3_omitted": int(cnt[:, :3].sum()),
            "neighbours_with_lactate_0": int(cnt[:, 0].sum()),
            "by_hour_lt5": {f"+{h}h": int(cnt[hi, :5].sum()) for hi, h in enumerate(hrs)},
            "median_neighbours_with_lactate": float(np.median(np.repeat(np.arange(31), cnt.sum(0))))}
    out["C5_4_unobserved"] = u
    # C5.5 interpolation share
    num_h = np.zeros(5); den_h = np.zeros(5); num_o = np.zeros(5); den_o = np.zeros(5)
    for s in s5:
        t, cohort, _, test_ids = per_run[s.label]
        t0_, _ = tensors(s.run, interpolate=False)
        for i in test_ids:
            for key, num, den in (("horizon", num_h, den_h), ("obs", num_o, den_o)):
                a, r = t[i][key], t0_[i][key]
                ev = ~np.isnan(a)
                num += (ev & np.isnan(r)).sum(0); den += ev.sum(0)
    out["C5_5_interpolation"] = {"definition": "cells non-NaN after harmonization but NaN without _interpolate_short_gaps (pooled L1-L3 test patients)",
                                 "horizon": {v: {"interpolated": int(num_h[jj]), "evaluated": int(den_h[jj]), "share": float(num_h[jj] / den_h[jj])} for jj, v in enumerate(FIVE)},
                                 "observation_window": {v: {"interpolated": int(num_o[jj]), "observed": int(den_o[jj]), "share": float(num_o[jj] / den_o[jj])} for jj, v in enumerate(FIVE)},
                                 "horizon_all": float(num_h.sum() / den_h.sum()), "observation_all": float(num_o.sum() / den_o.sum())}
    # C5.6 vasopressor at baseline
    tot = {"all": [0, 0], "stable": [0, 0], "deteriorating": [0, 0]}
    for s in s5:
        t, cohort, _, test_ids = per_run[s.label]
        vp = O / RUNDIR[s.run] / "work/cache/vasopressor_events_48h.parquet"
        if not vp.is_file():
            warn(f"C5.6: {vp} missing; skipped")
            continue
        vaso = pd.read_parquet(vp).merge(cohort[["stay_id", "intime"]], on="stay_id")
        vaso["hour"] = (pd.to_datetime(vaso["starttime"]) - pd.to_datetime(vaso["intime"])).dt.total_seconds() / 3600
        base = set(int(x) for x in vaso.loc[(vaso["hour"] >= 0) & (vaso["hour"] < 24), "stay_id"].unique())
        det = det_ids(s)
        for i in test_ids:
            g = "deteriorating" if i in det else "stable"
            for gg in ("all", g):
                tot[gg][0] += i in base; tot[gg][1] += 1
    out["C5_6_vasopressor_at_baseline"] = {
        "definition": "test patients with a vasopressor inputevents start in [0, 24) h after ICU intime (same cache and drug list as the "
                      "deterioration label, extract_cohort.py:197-245; starts before ICU admission are not in the cache)",
        **{g: {"on_vasopressor_in_window": v[0], "n": v[1], "share": v[0] / v[1] if v[1] else None} for g, v in tot.items()}}
    return out


def inference_times():
    """Mean seconds per batch of 32 test patients per condition, from the step-3 job logs ('batch k/15 done (Ns/batch')."""
    pat = re.compile(r"Condition '([^']+)': batch (\d+)/(\d+) done \((\d+)s/batch")
    out = {}
    runs = [(l, RUNDIR[r]) for l, _, r in LABELS["five"]]
    for label, rd in runs:
        res = {}
        for f in sorted((O / rd / "logs").glob("*step3-experiment*.out")):
            for line in f.read_text(errors="replace").splitlines():
                m = pat.search(line)
                if m and m.group(3) == "15":
                    c, k, n, sec = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
                    res.setdefault(c, {})[k] = sec
        out[label] = {c: {"s_per_batch_final_running_mean": v[max(v)], "batches_seen": len(v),
                          "gpu_s_per_patient": v[max(v)] / 32} for c, v in res.items()}
    r1log = sorted((R1_DIR / "logs").glob("kuo1_r1-*.out"))
    res = {}
    for f in r1log:
        for line in f.read_text(errors="replace").splitlines():
            m = pat.search(line)
            if m and m.group(3) == "15":
                res.setdefault(m.group(1), {})[int(m.group(2))] = int(m.group(4))
    if res:
        out["R1 (L3)"] = {c: {"s_per_batch_final_running_mean": v[max(v)], "batches_seen": len(v), "gpu_s_per_patient": v[max(v)] / 32}
                          for c, v in res.items()}
    out["note"] = ("the log prints a running mean of seconds per batch; the value after the last batch is the mean over all batches "
                   "(one H100, 8 concurrent requests). GPU seconds per patient = s/batch / 32. Five-variable runs had no critic "
                   "corrections (0 pre-critic violations), so the pipeline made one LLM call per patient.")
    return out


# ---------------------------------------------------------------- C6
TABLE2 = ["naive", "recent_mean", "persistence_blend", "gbm", "lstm", "single_model_llm", "full_pipeline_no_similarity",
          "full_pipeline", "full_pipeline_no_critic", "single_model_llm@llama3_70b", "full_pipeline@llama3_70b", "full_pipeline+lstm"]


def c6(c5out=None):
    log("== C6")
    smp = samples("five", r1=True)
    out = {"conditions": {}, "mae_differences": {}}
    cov = coverage_table(smp)
    it = (c5out or {}).get("C5_3_inference_time") or inference_times()
    for c in TABLE2:
        ss = [s for s in smp if has(s, c)]
        if not ss:
            continue
        row = {"replications": [s.label for s in ss], "smape": pooled_mean(ss, c)}
        Sa, Na = [], []
        for s in ss:
            d = fc(s, c)
            e = np.abs(d["y_true"] - d["y_pred"])
            Sa.append(np.nansum(e, 1)); Na.append((~np.isnan(e)).sum(1))
        Sa, Na = np.concatenate(Sa), np.concatenate(Na)
        n = len(Sa)
        idx = np.random.RandomState(SEED).randint(0, n, size=(B, n))
        bm = Sa[idx].sum(1) / Na[idx].sum(1)
        row["mae"] = {v: {"mae": float(Sa[:, j].sum() / Na[:, j].sum()),
                          "ci95": [float(np.percentile(bm[:, j], 2.5)), float(np.percentile(bm[:, j], 97.5))],
                          "unit": u} for j, (v, u) in enumerate(zip(FIVE, ["bpm", "breaths/min", "%", "mmHg", "mmol/L"]))}
        row["coverage"] = cov.get(c)
        if is_llm(c):
            gs = [it.get(s.label, {}).get(c, {}).get("gpu_s_per_patient") for s in ss]
            if c == "full_pipeline_no_critic" and "R1 (L3)" in it:
                gs = [it.get(s.label, {}).get(c, {}).get("gpu_s_per_patient") if s.label != "L3" else
                      it["R1 (L3)"].get(c, {}).get("gpu_s_per_patient") for s in ss]
            viol = sum(int(fc(s, c).get("precritic_violations", 0)) for s in ss)
            calls = 1.0 if c.split("@")[0] in ("single_model_llm", "full_pipeline_no_critic") else None
            row["cost"] = {"llm_calls_per_patient": calls if calls is not None else 1.0,
                           "precritic_violations_total": viol,
                           "llm_calls_note": "1 forecast call; the critic asks for a correction only when a value is implausible "
                                             "(0 times in the five-variable runs)" if calls is None else "1 forecast call",
                           "gpu_s_per_patient_by_replication": dict(zip([s.label for s in ss], gs))}
        else:
            row["cost"] = {"llm_calls_per_patient": 0}
        out["conditions"][c] = row
    s5 = samples("five")
    for a, b in (("full_pipeline", "single_model_llm"), ("full_pipeline", "naive")):
        out["mae_differences"][f"{a} - {b}"] = mae_diffs(s5, a, b)
    return out


# ---------------------------------------------------------------- C7
THRESHOLDS = [("map", "lt", 65, "MAP < 65 mmHg"), ("heart_rate", "gt", 100, "HR > 100 bpm"),
              ("heart_rate", "gt", 120, "HR > 120 bpm"), ("spo2", "lt", 90, "SpO2 < 90%"),
              ("resp_rate", "gt", 25, "RR > 25 /min"), ("lactate", "ge", 2, "lactate >= 2 mmol/L"),
              ("lactate", "ge", 4, "lactate >= 4 mmol/L")]
C7_CONDS = ["full_pipeline", "single_model_llm", "full_pipeline_no_critic", "lstm", "recent_mean", "naive"]


def _ev(x, op, thr):
    with np.errstate(invalid="ignore"):
        r = {"lt": x < thr, "gt": x > thr, "ge": x >= thr}[op]
    return np.where(np.isnan(x), False, r)


def c7_counts(yt, yp, obs_last6, j, op, thr):
    """Per-patient counts for one variable/threshold: cell level (observed cells) and patient level."""
    t, f = yt[..., j], yp[..., j]
    m = ~np.isnan(t) & ~np.isnan(f)
    te, fe = _ev(t, op, thr) & m, _ev(f, op, thr) & m
    cell = {"tp": (te & fe).sum(1), "fn": (te & ~fe).sum(1), "fp": (~te & fe & m).sum(1), "tn": (~te & ~fe & m).sum(1)}
    has_obs = (~np.isnan(t)).any(1)
    event = _ev(t, op, thr).any(1)
    pred_all = _ev(f, op, thr).any(1)
    pred_obs = (_ev(f, op, thr) & ~np.isnan(t)).any(1)
    prior = _ev(obs_last6[..., j], op, thr).any(1)
    pat = {}
    for name, pred in (("all_hours", pred_all), ("observed_hours", pred_obs)):
        for pop, popm in (("all", has_obs), ("new", has_obs & ~prior)):
            ev = event & popm
            pat[f"{pop}:{name}"] = {"tp": (ev & pred).astype(int), "fn": (ev & ~pred).astype(int),
                                    "fp": (popm & ~event & pred).astype(int), "tn": (popm & ~event & ~pred).astype(int)}
    return cell, pat


def _metrics(c):
    tp, fn, fp, tn = (np.asarray(c[k], float) for k in ("tp", "fn", "fp", "tn"))
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp), "ppv": tp / (tp + fp),
                "misclassified": (fn + fp) / (tp + fn + fp + tn), "prevalence": (tp + fn) / (tp + fn + fp + tn)}


def c7():
    log("== C7")
    s5r1 = samples("five", r1=True)
    s5 = samples("five")
    out = {"definitions": {"events": [{"variable": v, "operator": {"lt": "<", "gt": ">", "ge": ">="}[op], "threshold": thr, "label": lab}
                                      for v, op, thr, lab in THRESHOLDS],
                           "cell_level": "observed horizon cells (truth and forecast present); misclassified = forecast and truth on opposite sides",
                           "patient_level": "event = any observed horizon hour meets the definition; predicted = any forecast hour meets it "
                                            "(all_hours: all 24 forecast hours; observed_hours: only hours with an observed truth); "
                                            "patients with >= 1 observed horizon value of the variable",
                           "new_events": "population = patients with no event value in the last 6 observation hours (no observation there "
                                         "counts as no event); events among them are new",
                           "sparse": "fewer than 30 events"},
           "conditions": {}, "comparisons": {}}
    per = {}
    for c in C7_CONDS:
        smp = s5r1 if c == "full_pipeline_no_critic" else s5
        smp = [s for s in smp if has(s, c)]
        yt = np.concatenate([fc(s, c)["y_true"] for s in smp])
        yp = np.concatenate([fc(s, c)["y_pred"] for s in smp])
        last6 = np.concatenate([obs_for(s, fc(s, c)["stay_ids"])[:, -6:, :] for s in smp])
        res = {"replications": [s.label for s in smp], "n_patients": len(yt), "thresholds": {}}
        per[c] = {}
        for v, op, thr, lab in THRESHOLDS:
            j = FIVE.index(v)
            cell, pat = c7_counts(yt, yp, last6, j, op, thr)
            per[c][lab] = (cell, pat)
            tot = {k: int(np.sum(x)) for k, x in cell.items()}
            mc = {k: float(x) for k, x in _metrics(tot).items()}
            r = {"cell": {**mc, "event_cells": tot["tp"] + tot["fn"], "cells": sum(tot.values()),
                          "sparse": tot["tp"] + tot["fn"] < 30}}
            for k_, cc in pat.items():
                tt = {k: int(np.sum(x)) for k, x in cc.items()}
                r[f"patient:{k_}"] = {**{k: float(x) for k, x in _metrics(tt).items()}, "events": tt["tp"] + tt["fn"],
                                      "patients": sum(tt.values()), "sparse": tt["tp"] + tt["fn"] < 30}
            res["thresholds"][lab] = r
        out["conditions"][c] = res
    n = len(per["full_pipeline"]["MAP < 65 mmHg"][0]["tp"])
    idx = np.random.RandomState(SEED).randint(0, n, size=(B, n))
    for a, b in (("full_pipeline", "single_model_llm"), ("full_pipeline", "naive")):
        comp = {}
        for v, op, thr, lab in THRESHOLDS:
            r = {}
            levels = [("cell", per[a][lab][0], per[b][lab][0])] + \
                     [(f"patient:{k_}", per[a][lab][1][k_], per[b][lab][1][k_]) for k_ in per[a][lab][1]]
            for lev, ca, cb in levels:
                pa = _metrics({k: np.sum(x) for k, x in ca.items()}); pb = _metrics({k: np.sum(x) for k, x in cb.items()})
                ba = _metrics({k: np.asarray(x)[idx].sum(1) for k, x in ca.items()})
                bb = _metrics({k: np.asarray(x)[idx].sum(1) for k, x in cb.items()})
                r[lev] = {}
                for mname in ("sensitivity", "specificity", "ppv", "misclassified"):
                    dd = ba[mname] - bb[mname]
                    dd = dd[np.isfinite(dd)]
                    r[lev][mname] = {"diff": float(pa[mname] - pb[mname]),
                                     "ci95": [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))] if dd.size else None,
                                     "n_resamples_used": int(dd.size)}
            comp[lab] = r
        out["comparisons"][f"{a} - {b}"] = comp
    return out


# ---------------------------------------------------------------- R1 report
def r1report():
    log("== R1report")
    out = {"run_dir": str(R1_DIR), "config_diff_vs_L3": "conditions: + full_pipeline_no_critic (paths unchanged; DT_RESULTS_DIR -> kuo1_r1/dt_results)"}
    f = R1_RESULTS / "full_pipeline_no_critic_raw.npz"
    jobs_file = R1_DIR / "r1_jobs.json"
    out["jobs"] = json.loads(jobs_file.read_text()) if jobs_file.is_file() else None
    if not f.is_file():
        warn("R1: results not found; R1 not reported")
        out["status"] = "not available"
        return out
    r1 = ka.npz(f)
    l3 = samples("five")[2]
    fp = ensure_raw(l3, "full_pipeline")
    check("R1: stay_ids == L3 full_pipeline", np.array_equal(r1["stay_ids"], fp["stay_ids"]))
    check("R1: y_true == L3 full_pipeline (NaN-equal)", ka.nan_equal(r1["y_true"], fp["y_true"]))
    cal = json.loads((R1_RESULTS / "calibration.json").read_text())["conditions"]["full_pipeline_no_critic"]
    pp = cal["postprocess"]
    out["postprocess_fitted"] = pp
    out["conformal_factors"] = cal.get("factors")
    out["calibration_fit"] = {k: cal.get(k) for k in ("smape_mean", "llm_fallbacks", "llm_fallback_rate", "llm_filled", "coverage_before", "coverage_after", "postprocess_fit")}
    files = sorted((R1_RESULTS.parent / "checkpoints_tuned/run_experiment/conditions/full_pipeline_no_critic").glob("batch_*.npz"))
    parts = [ka.npz(x) for x in files]
    if parts:
        ids = np.concatenate([p["stay_ids"] for p in parts])
        out["test_fallbacks"] = int(sum(int(p.get("fallbacks", 0)) for p in parts)) if np.array_equal(ids, r1["stay_ids"]) else None
        out["test_filled_per_variable"] = np.sum([p["filled"] for p in parts], axis=0).tolist() if np.array_equal(ids, r1["stay_ids"]) else None
    pr, _ = ka.per_patient(r1["y_true"], r1["y_raw"])
    pf, _ = ka.per_patient(r1["y_true"], r1["y_pred"])
    out["test_smape"] = {"final": ka.boot_ci(pf[~np.isnan(pf)]), "raw": ka.boot_ci(pr[~np.isnan(pr)])}
    lam = float(pp["drift_damping"])
    den = r1["y_raw"][:, 1:, :] - r1["y_raw"][:, :1, :]
    num = r1["y_pred"][:, 1:, :] - r1["y_pred"][:, :1, :]
    m = (np.abs(den) > 1e-6) & np.isfinite(num)
    rr = num[m] / den[m]
    med = float(np.median(rr))
    out["damping_check"] = {"lambda": lam, "median_ratio": med, "share_within_1e-6": float(np.mean(np.abs(rr - lam) <= 1e-6))}
    if lam < 1:
        check("R1: damping median ratio == lambda", abs(med - lam) <= 1e-6, med, lam)
    pfr = ka.per_patient(fp["y_true"], fp["y_raw"])[0]
    d = pr - pfr
    k = ~np.isnan(d)
    out["raw_vs_L3_full_pipeline_raw"] = {"r1_raw": float(np.nanmean(pr)), "l3_full_pipeline_raw": float(np.nanmean(pfr)),
                                          "paired": summary(d[k], pfr[k])}
    check("R1: |raw no-critic - raw full pipeline| <= 0.003 (else STOP)", abs(float(np.mean(d[k]))) <= 0.003,
          float(np.mean(d[k])), "<= 0.003")
    for lab in ("L1", "L2"):
        sm = [s for s in samples("five") if s.label == lab][0]
        a, b = ppv(sm, "full_pipeline_no_critic", "y_raw"), ppv(sm, "full_pipeline", "y_raw")
        out.setdefault("reference_L1_L2_raw_no_critic_vs_full", {})[lab] = [float(np.nanmean(a)), float(np.nanmean(b))]
    out["l3_full_pipeline_postprocess"] = ka.calibration(RUNDIR["ror_lean_exp5"])["conditions"]["full_pipeline"]["postprocess"]
    return out



# ---------------------------------------------------------------- readable tables
def _f(x):
    if x is None:
        return ""
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        return f"{x:.3g}" if (abs(x) < 1e-3 and x != 0) or abs(x) >= 1e4 else f"{x:.4f}".rstrip("0").rstrip(".")
    if isinstance(x, list) and len(x) <= 6 and all(isinstance(v, (int, float)) or v is None for v in x):
        return "[" + ", ".join(_f(v) for v in x) + "]"
    return json.dumps(x)[:120]


SUMCOLS = ["n", "mean", "ci95", "wilcoxon_p", "share_a_better", "mean_b", "rel_pct"]


def _is_summary(d):
    return isinstance(d, dict) and "mean" in d and ("ci95" in d or "n" in d)


def _sumrow(label, d, bold=False):
    cells = [_f(d.get(k)) for k in SUMCOLS]
    if bold:
        label, cells = f"**{label}**", [f"**{c}**" if c else c for c in cells]
    return f"| {label} | " + " | ".join(cells) + " |"


def _table(path, d, L):
    """Render one JSON node: comparisons (per sample + pooled in bold + subgroups), dicts of summaries, flat scalars."""
    if isinstance(d, dict) and "per_sample" in d and "pooled" in d:
        L += [f"### {path}", "", f"A = `{d.get('a')}` ({d.get('field_a')}), B = `{d.get('b')}` ({d.get('field_b')}); "
              "difference A - B in per-patient sMAPE.", "",
              "| sample | " + " | ".join(SUMCOLS) + " |", "|---" * (len(SUMCOLS) + 1) + "|"]
        for k, v in d["per_sample"].items():
            L.append(_sumrow(k, v))
        L.append(_sumrow("pooled", d["pooled"], bold=True))
        for k, v in (d.get("subgroups") or {}).items():
            L.append(_sumrow(f"pooled, {k}", v))
        if d.get("subgroup_interaction_mannwhitney_p") is not None:
            L.append(f"\nSubgroup interaction (Mann-Whitney) p = {_f(d['subgroup_interaction_mannwhitney_p'])}.")
        L.append("")
        return
    if isinstance(d, dict) and d and all(_is_summary(v) for v in d.values()):
        L += [f"### {path}", "", "| row | " + " | ".join(SUMCOLS) + " |", "|---" * (len(SUMCOLS) + 1) + "|"]
        L += [_sumrow(k, v, bold=k.lower().startswith("pooled")) for k, v in d.items()] + [""]
        return
    if isinstance(d, dict) and d and all(isinstance(v, dict) for v in d.values()) and \
            all(not isinstance(x, dict) for v in d.values() for x in v.values()):
        cols = list(dict.fromkeys(c for v in d.values() for c in v))
        if len(cols) <= 12:
            L += [f"### {path}", "", "| row | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
            for k, v in d.items():
                lab = f"**{k}**" if k.lower().startswith("pooled") else k
                L.append(f"| {lab} | " + " | ".join(_f(v.get(c)) for c in cols) + " |")
            L.append("")
            return
    if isinstance(d, dict):
        flat = {k: v for k, v in d.items() if not isinstance(v, dict)}
        if flat:
            L += [f"### {path}", "", "| key | value |", "|---|---|"]
            L += [f"| {'**' + k + '**' if k.lower().startswith('pooled') else k} | {_f(v)} |" for k, v in flat.items()] + [""]
        for k, v in d.items():
            if isinstance(v, dict):
                _table(f"{path} / {k}", v, L)


def write_tables():
    L = ["# Kuo review, Article 1: tables", "",
         "Generated from the JSON files in this folder by kuo1_analyses.py. Pooled rows in bold. "
         "Differences are A - B in per-patient sMAPE (negative favours A) unless a table says otherwise; "
         "CIs are 95% patient bootstrap (B = 2000, seed 42), p-values two-sided Wilcoxon signed-rank.", ""]
    for f in sorted(OUT.glob("kuo1_*.json")):
        doc = json.loads(f.read_text())
        L += [f"## {f.name}: {doc.get('analysis', '')}", ""]
        body = {k: v for k, v in doc.items() if k not in ("analysis", "code", "conventions", "runs")}
        _table(f.stem, body, L)
    (OUT / "kuo1_tables.md").write_text("\n".join(L) + "\n")
    log("wrote kuo1_tables.md")

# ---------------------------------------------------------------- report and main
def write_report(cmds, extra_sections=()):
    allchecks = CHECKS + [{**c, "check": "kuo_analyses: " + c["check"]} for c in ka.CHECKS]
    L = ["# Run report: kuo1_analyses.py", "",
         f"Sub-commands: {', '.join(cmds)}. Runtime {time.time() - T0:.0f} s on {platform.node()}.",
         f"Python {platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}, pandas {pd.__version__}.",
         f"Script sha256 {ka.sha256(Path(__file__))}; helpers from $SCRATCH/kuo_analyses/kuo_analyses.py "
         f"(sha256 {ka.sha256(Path(ka.__file__))}); experiment code {EXP1} at {EXPERIMENT_COMMIT}.", ""]
    L += ["## Code references", ""] + [f"- **{k}**: {v}" for k, v in CODE_REFS.items()] + [""]
    L += ["## Checks", "", f"{sum(c['pass'] for c in allchecks)}/{len(allchecks)} passed; "
          f"fatal failures: {sum((not c['pass']) and c['fatal'] for c in allchecks)}.", "",
          "| check | result | value | expected |", "|---|---|---|---|"]
    for c in allchecks:
        res = "pass" if c["pass"] else ("FAIL" if c["fatal"] else "warn")
        L.append(f"| {c['check']} | {res} | {json.dumps(ka.clean(c['value']))[:160] if c['value'] is not None else ''} | "
                 f"{json.dumps(ka.clean(c['expected']))[:100] if c['expected'] is not None else ''} |")
    for title, body in extra_sections:
        L += ["", f"## {title}", ""] + body
    L += ["", "## Warnings", ""] + ([f"- {w}" for w in dict.fromkeys(WARNINGS + ka.WARNINGS)] or ["- none"])
    (OUT / "kuo1_run_report.md").write_text("\n".join(L) + "\n")


CODE_REFS = {
    "per-patient sMAPE": "exp1/src/metrics.py:32-45 (smape, eps 1e-8, NaN cells dropped); evaluate_results.py:51-57",
    "bootstrap CI": "exp1/src/evaluate_results.py:60-72 (rng.choice loop); here a fresh RandomState(42) per CI",
    "pooling, subgroups, Mann-Whitney": "exp1/src/pool_runs.py:56-118 (condition_forecasts, deteriorating_ids, compare)",
    "deteriorating label": "exp1/src/evaluate_results.py:233-254 (vasopressor start in [24, 48] h after intime; "
                           "stored per run in statistical_analysis.json RQ3_deterioration_subgroup)",
    "L1 LSTM and ensemble": "exp1/config/pooled_lean.yaml (s42 overrides lstm from tri_lean_exp3.4_lstm; ensemble rebuilt)",
    "sensitivity refit": "exp1/config/pooled_lean_rescored.yaml, pooled_full_v3_rescored.yaml (rescored_vitals_labs_extended; 19-var LSTM lstm_variants/delta)",
    "post-processing": "exp1/src/forecasting_agent.py:112-132 (postprocess_arrays: anchor, damping, hard clip)",
    "y_raw": "exp1/src/pipeline.py:286-381; forecasting_agent.py:392-427 (as in the Article 2 report)",
    "prompt group of full_pipeline_no_critic": "exp1/src/common.py:187-204 (prompt_group: every full_pipeline* base uses the full_pipeline settings)",
    "tensors and interpolation": "exp1/src/harmonization_agent.py:39-47 (linear, limit 3 h, inside only), 64-89 (build_tensors)",
    "similarity agent": "exp1/src/similarity_agent.py:27-95 (20 features, NaN -> training mean, StandardScaler, Euclidean k-NN, unweighted)",
    "calibrated interval": "exp1/src/calibrate.py:93-102 (apply_factors); evaluate_results.py:282-322",
    "tuning record": "exp1/src/tune.py (rounds.json, trials.csv in <run>/work/results/tuning/)",
}


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    OUT.mkdir(parents=True, exist_ok=True)
    cmds, sections = [], []
    if cmd in ("check", "all"):
        cmds.append("check")
        if not cmd_check():
            write_report(cmds)
            log("check FAILED: STOP (see out/kuo1_run_report.md)")
            sys.exit(1)
    steps = {"C1": lambda: write_json("kuo1_C1_postprocessing.json", "C1: post-processing between conditions and its decomposition", c1()),
             "C2": lambda: write_json("kuo1_C2_rag_single_agent.json", "C2: the retrieval-augmented single agent (no-critic pipeline)", c2()),
             "C3": lambda: write_json("kuo1_C3_cis.json", "C3: confidence intervals where the article gives only p-values", c3()),
             "C4": lambda: write_json("kuo1_C4_tuning.json", "C4: tuning record (k neighbours, similarity context, prompt rounds)", c4())}
    steps.update(EXTRA_STEPS)
    if cmd == "tables":
        write_tables(); return
    for name, fn in steps.items():
        if cmd in (name, "all"):
            cmds.append(name)
            fn()
    write_tables()
    write_report(cmds, sections)
    fatal = [c for c in CHECKS + ka.CHECKS if not c["pass"] and c["fatal"]]
    log(f"done; fatal failures {len(fatal)}")
    sys.exit(1 if fatal else 0)


EXTRA_STEPS: dict = {
    "C5": lambda: _C.__setitem__("C5", c5()) or write_json("kuo1_C5_compute_data.json", "C5: computation, retrieval and data checks", _C["C5"]),
    "C6": lambda: write_json("kuo1_C6_summary.json", "C6: summary metrics per condition (supplementary table)", c6(_C.get("C5"))),
    "C7": lambda: write_json("kuo1_C7_thresholds.json", "C7: clinical thresholds", c7()),
    "R1report": lambda: write_json("kuo1_R1_run.json", "R1: no-critic pipeline in L3 (retrieval-augmented single agent)", r1report()),
}

if __name__ == "__main__":
    main()
