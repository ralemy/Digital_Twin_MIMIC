#!/usr/bin/env python
"""
Implements nibi_analysis_design_doc.md Suggested by Dr Kuo:
  check   §3.2 array checks + §3.3 reproduction checks
  A       test-set sMAPE before (y_raw) and after (y_pred) post-processing (A1, A2, A3, A4)
  B       Figure 1 (19 variables, full_pipeline vs naive, pooled F1-F3) with patient-bootstrap CIs
  all     check, then A, then B; stops if a check fails

Reads the run archive $SCRATCH/output read-only and writes aggregates only
to $SCRATCH/kuo_analyses/out. Never writes stay_ids, per-patient values or
arrays with a patient axis. Local numpy/scipy only.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import os
import time
from pathlib import Path

import numpy as np
import scipy
import yaml
from scipy.stats import wilcoxon

O = Path(os.environ.get("KUO1_ARCHIVE", os.path.expandvars("$SCRATCH/output")))
OUT = Path(os.path.expandvars("$SCRATCH/kuo_analyses/out"))
EXP_SRC = Path(os.environ.get("EXP1_DIR", Path(__file__).resolve().parents[1]))   # repository root
EXPERIMENT_COMMIT = "bc02034"   # cluster checkout where the analyses ran; in this repository: 864e8e1

EPS = 1e-8
B = 2000
SEED = 42

FIVE_VARS = ["heart_rate", "resp_rate", "spo2", "map", "lactate"]
FULL_VARS = ["heart_rate", "resp_rate", "spo2", "map", "lactate", "sbp", "dbp", "temperature", "creatinine",
             "bun", "sodium", "potassium", "wbc", "platelet", "hemoglobin", "bicarbonate", "glucose",
             "bilirubin_total", "ph"]
FULL_UNITS = ["bpm", "breaths/min", "%", "mmHg", "mmol/L", "mmHg", "mmHg", "°F", "mg/dL", "mg/dL", "mEq/L",
              "mEq/L", "K/uL", "K/uL", "g/dL", "mEq/L", "mg/dL", "mg/dL", None]
VITALS = ["heart_rate", "resp_rate", "spo2", "map", "sbp", "dbp", "temperature"]
LABS = [v for v in FULL_VARS if v not in VITALS]

# §2.2 run table
PRIMARY = {
    "five": [("s42", "tri_lean_exp3.4/trillium"), ("s43", "tri_lean_exp4/trillium"), ("s44", "ror_lean_exp5/rorqual")],
    "nineteen": [("s43", "nibi_full_oct13/nibi"), ("s44", "ror_full_oct13/nibi"), ("s45", "tri_full_oct13/nibi")],
}
SIX_MODEL = {"five": ("s42", "tri_lean_exp3.4/trillium"), "nineteen": ("s42", "fir_full_v2/fir")}
PANEL_VARS = {"five": FIVE_VARS, "nineteen": FULL_VARS}

MODELS = {"": "med42:70b", "@llama3_70b": "llama3:70b", "@medgemma": "medgemma:27b", "@gemma3": "gemma3:27b",
          "@baichuan_m2": "baichuan-m2:32b", "@qwen2_5_32b": "qwen2.5:32b"}
A1_CONDS = ["single_model_llm", "full_pipeline", "full_pipeline_no_similarity", "single_model_llm@llama3_70b",
            "full_pipeline@llama3_70b", "full_pipeline_no_critic"]
A2_CONDS = [f"{b}{m}" for m in MODELS for b in ("single_model_llm", "full_pipeline")] + ["full_pipeline_no_critic"]

# §3.3 expected values
EXP_POOLED = {("five", "full_pipeline"): 0.1082, ("nineteen", "full_pipeline"): 0.1046,
              ("five", "recent_mean"): 0.1126, ("nineteen", "recent_mean"): 0.1068}
EXP_FIG1 = {  # variable: (pipeline, naive, rel %)
    "heart_rate": (0.1117, 0.1182, -5.5), "resp_rate": (0.1834, 0.2153, -14.8), "spo2": (0.0195, 0.0226, -13.7),
    "map": (0.1114, 0.1303, -14.5), "lactate": (0.2720, 0.2614, 4.0), "sbp": (0.1081, 0.1243, -13.1),
    "dbp": (0.1281, 0.1501, -14.7), "temperature": (0.0064, 0.0066, -2.8), "creatinine": (0.1474, 0.1251, 17.8),
    "bun": (0.1498, 0.1341, 11.7), "sodium": (0.0149, 0.0141, 5.1), "potassium": (0.0859, 0.0836, 2.8),
    "wbc": (0.1888, 0.1803, 4.7), "platelet": (0.1617, 0.1529, 5.7), "hemoglobin": (0.0724, 0.0727, -0.4),
    "bicarbonate": (0.0859, 0.0828, 3.7), "glucose": (0.1939, 0.1863, 4.1),
    "bilirubin_total": (0.2647, 0.2344, 12.9), "ph": (0.0064, 0.0060, 7.2)}
EXP_LABS_GROUP = (0.1155, 0.1079)

Y_RAW_DEFINITION = {
    "single_model_llm": (
        "The LLM's parsed forecast before post-processing. Before it is stored, the forecaster has already "
        "(i) clipped every value to the hard ranges, (ii) replaced variables the answer left out or that held "
        "non-finite/absurd values with the naive (last value carried forward) forecast, counted as 'filled', and "
        "(iii) on a failed or malformed call, substituted the naive forecast for all variables, counted as a "
        "'fallback'. No critic. y_pred = postprocess(y_raw): level anchor, drift damping, clip to hard ranges."),
    "full_pipeline": (
        "Same as single_model_llm (the pipeline prompt with similarity context), before both post-processing "
        "and the critic. Critic stage 'final' (no critic_agent.stage key in any tuned config): "
        "y_pred = critic(postprocess(y_raw)). The raw-to-final difference is post-processing plus the critic."),
    "full_pipeline_no_similarity": "As full_pipeline, without the similarity context.",
    "full_pipeline_no_critic": "y_pred = postprocess(y_raw); isolates post-processing in a pipeline prompt.",
    "critic_stage": "final",
    "nan_note": ("A variable left out by the LLM is filled with the naive forecast in y_raw (not NaN, unlike the "
                 "plan's §3.1 assumption); a wrong-length variable fails the whole call, which falls back to naive."),
    "source_refs": [
        "exp1/src/pipeline.py:286-308 (single_model_llm: y_pred from postprocess_forecast(raw), y_raw from raw)",
        "exp1/src/pipeline.py:310-381 (full_pipeline*: _critic_worker, stage final at 336-349, y_raw[pi] = raw_fcast at 370)",
        "exp1/src/pipeline.py:30-43 (_llm_forecast_to_arrays: NaN only for a missing/wrong-length variable)",
        "exp1/src/critic_agent.py:31-46 (critic_review_stage, default 'final')",
        "exp1/src/forecasting_agent.py:112-132 (postprocess_arrays: anchor, damping, hard clip)",
        "exp1/src/forecasting_agent.py:392-427 (forecast: absurd/missing fill at 399-405, hard clip at 408, naive fallback at 427)",
        "exp1/src/forecasting_agent.py:204-218 (_naive_fallback), 510-520 (_fill_missing)",
    ],
}

T0 = time.time()
CHECKS: list[dict] = []
WARNINGS: list[str] = []
REPORT: list[str] = []
_CACHE: dict = {}


# ---------------------------------------------------------------- helpers
def log(msg: str) -> None:
    print(msg, flush=True)


def fnum(x):
    if x is None:
        return None
    x = float(x)
    return None if not np.isfinite(x) else x


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return fnum(o)
    return o


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def nan_equal(a, b) -> bool:
    return a.shape == b.shape and bool(np.array_equal(a, b, equal_nan=True))


def check(name: str, ok: bool, value=None, expected=None, fatal: bool = True) -> bool:
    CHECKS.append({"check": name, "pass": bool(ok), "value": value, "expected": expected, "fatal": fatal})
    if not ok:
        log(f"CHECK {'FAIL' if fatal else 'WARN'}: {name}: value={value} expected={expected}")
    return ok


def cells(y, f):
    with np.errstate(invalid="ignore", divide="ignore"):
        return 2 * np.abs(y - f) / (np.abs(y) + np.abs(f) + EPS)   # NaN where y or f is NaN


def per_patient(y, f):
    s = cells(y, f)
    n = np.sum(~np.isnan(s), axis=(1, 2))
    tot = np.nansum(s, axis=(1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, tot / np.maximum(n, 1), np.nan), int(n.sum())


def boot_ci(values: np.ndarray):
    """src/evaluate_results.py: bootstrap_ci, with a fresh RandomState(42)."""
    v = values[~np.isnan(values)]
    if len(v) == 0:
        return None, [None, None]
    rng = np.random.RandomState(SEED)
    means = [np.mean(rng.choice(v, size=len(v), replace=True)) for _ in range(B)]
    return float(np.mean(v)), [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def wilcoxon_p(d):
    """src/pool_runs.py: _wilcoxon_p."""
    return float(wilcoxon(d).pvalue) if len(d) and np.any(d != 0) else None


def paired(a, b):
    """Summary of d = a - b over patients where both are present."""
    m = ~np.isnan(a) & ~np.isnan(b)
    d = a[m] - b[m]
    mean, ci = boot_ci(d)
    return {"mean": mean, "ci95": ci, "wilcoxon_p": wilcoxon_p(d), "share_a_better": float(np.mean(d < 0)) if len(d) else None,
            "n": int(m.sum())}


def run_cfg(run: str) -> dict:
    key = ("cfg", run)
    if key not in _CACHE:
        p = next((O / run / "tuned_configs").glob("*_tuned.yaml"))
        with open(p) as f:
            _CACHE[key] = yaml.safe_load(f)
    return _CACHE[key]


def calibration(run: str) -> dict:
    key = ("cal", run)
    if key not in _CACHE:
        with open(O / run / "work/results_tuned/calibration.json") as f:
            _CACHE[key] = json.load(f)
    return _CACHE[key]


def npz(path: Path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def checkpoints(run: str, cond: str):
    d = O / run / "work/checkpoints_tuned/run_experiment/conditions" / cond
    files = sorted(d.glob("batch_*.npz")) if d.is_dir() else []
    if not files:
        return None
    parts = [npz(f) for f in files]
    out = {"stay_ids": np.concatenate([p["stay_ids"] for p in parts]),
           "y_pred": np.concatenate([p["y_pred"] for p in parts]),
           "fallbacks": int(sum(int(p.get("fallbacks", 0)) for p in parts)),
           "filled": np.sum([p["filled"] for p in parts if "filled" in p], axis=0) if all("filled" in p for p in parts) else None,
           "n_batches": len(files)}
    if all("y_raw" in p for p in parts):
        out["y_raw"] = np.concatenate([p["y_raw"] for p in parts])
    return out


def load(run: str, cond: str) -> dict:
    """One condition of one run, with y_raw from the results file or (L1) the step-3 checkpoints."""
    key = ("load", run, cond)
    if key in _CACHE:
        return _CACHE[key]
    d = npz(O / run / "work/results_tuned" / f"{cond}_raw.npz")
    d["y_raw_source"] = "results_npz" if "y_raw" in d else None
    is_llm = not cond.startswith(("naive", "recent_mean"))
    if is_llm:
        ck = checkpoints(run, cond)
        complete = ck is not None and np.array_equal(ck["stay_ids"], d["stay_ids"])
        if "y_raw" not in d:
            ok = (check(f"{run}:{cond}: checkpoint stay_ids == results stay_ids", complete)
                  and check(f"{run}:{cond}: checkpoint y_pred == results y_pred", nan_equal(ck["y_pred"], d["y_pred"]))
                  and check(f"{run}:{cond}: checkpoints hold y_raw", "y_raw" in ck))
            if not ok:
                raise SystemExit(f"cannot recover y_raw for {run}:{cond}")
            d["y_raw"] = ck["y_raw"]
            d["y_raw_source"] = "checkpoints"
        elif complete and "y_raw" in ck:
            check(f"{run}:{cond}: checkpoint y_raw == results y_raw", nan_equal(ck["y_raw"], d["y_raw"]), fatal=False)
        d["fallbacks_test"] = ck["fallbacks"] if complete else None
        d["filled_test"] = ck["filled"].tolist() if complete and ck["filled"] is not None else None
        if not complete:
            WARNINGS.append(f"{run}:{cond}: checkpoints incomplete or missing; test fallback/fill counts not reported")
    _CACHE[key] = d
    return d


def postprocess_params(run: str, cond: str):
    c = calibration(run).get("conditions", {}).get(cond) or {}
    return c.get("postprocess")


def model_of(cond: str) -> str:
    suffix = cond[cond.index("@"):] if "@" in cond else ""
    return MODELS.get(suffix, suffix.lstrip("@"))


def exists(run: str, cond: str) -> bool:
    return (O / run / "work/results_tuned" / f"{cond}_raw.npz").is_file()


def refit_path(run: str, cond: str) -> Path:
    return O / run / "work/results_tuned/rescored_vitals_labs_extended" / f"{cond}_raw.npz"


# ---------------------------------------------------------------- check
def check_variables(panel: str, run: str):
    cfg = run_cfg(run)
    names = [v["name"] for v in cfg["variables"]]
    check(f"{run}: variable order", names == PANEL_VARS[panel], names, PANEL_VARS[panel])
    if panel == "nineteen":
        units = [v.get("unit") or None for v in cfg["variables"]]
        if units != FULL_UNITS:
            WARNINGS.append(f"{run}: config units differ from the plan's list: {units}")
        labs_cfg = [v["name"] for v in cfg["variables"] if v.get("source") == "hosp_labevents"]
        if sorted(labs_cfg) != sorted(LABS):
            WARNINGS.append(f"{run}: hosp_labevents variables {labs_cfg} differ from the plan's lab group {LABS}")


def array_checks(run: str, cond: str) -> dict:
    d, nv, rm = load(run, cond), load(run, "naive"), load(run, "recent_mean")
    tag = f"{run}:{cond}"
    check(f"{tag}: shapes y_raw == y_pred == y_true", d["y_raw"].shape == d["y_pred"].shape == d["y_true"].shape)
    check(f"{tag}: stay_ids == naive == recent_mean",
          np.array_equal(d["stay_ids"], nv["stay_ids"]) and np.array_equal(d["stay_ids"], rm["stay_ids"]))
    check(f"{tag}: y_true == naive == recent_mean (NaN-equal)",
          nan_equal(d["y_true"], nv["y_true"]) and nan_equal(d["y_true"], rm["y_true"]))
    raw, fin = d["y_raw"], d["y_pred"]
    out = {"nan_mismatch_raw_only": int(np.sum(np.isnan(raw) & ~np.isnan(fin))),
           "nan_mismatch_final_only": int(np.sum(~np.isnan(raw) & np.isnan(fin)))}
    pp = postprocess_params(run, cond)
    out["postprocess"] = pp
    both = ~np.isnan(raw) & ~np.isnan(fin)
    out["share_pred_ne_raw"] = float(np.mean(raw[both] != fin[both])) if both.any() else None
    if pp is None:
        WARNINGS.append(f"{tag}: no postprocess entry in calibration.json; damping check skipped")
        out["damping"] = None
        return out
    lam = float(pp["drift_damping"])
    den = raw[:, 1:, :] - raw[:, :1, :]
    num = fin[:, 1:, :] - fin[:, :1, :]
    m = (np.abs(den) > 1e-6) & np.isfinite(num) & np.isfinite(den)
    r = num[m] / den[m]
    med = float(np.median(r)) if r.size else None
    share = float(np.mean(np.abs(r - lam) <= 1e-6)) if r.size else None
    informative = lam < 1
    ok = med is not None and abs(med - lam) <= 1e-6
    out["damping"] = {"lambda": lam, "median_ratio": med, "share_within_1e-6": share, "n_cells": int(r.size),
                      "informative": informative, "pass": ok}
    base = cond.split("@")[0]
    if informative:
        check(f"{tag}: damping median ratio == lambda", ok, med, lam, fatal=(base == "single_model_llm"))
    else:
        WARNINGS.append(f"{tag}: lambda = 1, damping check uninformative")
    return out


def reproduction_checks():
    # pooled means
    for (panel, cond), exp in EXP_POOLED.items():
        vals = []
        for _, run in PRIMARY[panel]:
            d = load(run, cond)
            vals.append(per_patient(d["y_true"], d["y_pred"])[0])
        v = float(np.nanmean(np.concatenate(vals)))
        check(f"pooled {panel} {cond} per-patient sMAPE (4 d.p.)", round(v, 4) == exp, v, exp)
    # per run vs rescore.json
    for panel, reps in PRIMARY.items():
        for _, run in reps:
            with open(O / run / "work/results_tuned/rescored_vitals_labs_extended/rescore.json") as f:
                rs = json.load(f)
            for cond, c in rs["conditions"].items():
                d = load(run, cond)
                v = float(np.nanmean(per_patient(d["y_true"], d["y_pred"])[0]))
                exp = float(c["test_smape"]["run"])
                check(f"{run}:{cond} mean sMAPE == rescore.json test_smape.run (1e-9)", abs(v - exp) <= 1e-9, v, exp)


def sha_compare() -> dict:
    a, b = O / "fir_full_v2/fir", O / "fir_full_v2/trillium"
    tri_files = sorted(p.relative_to(b) for p in b.rglob("*") if p.is_file())
    shared = [p for p in tri_files if (a / p).is_file()]
    mismatch = [str(p) for p in shared if sha256(a / p) != sha256(b / p)]
    only_tri = [str(p) for p in tri_files if not (a / p).is_file()]
    res = {"n_trillium_files": len(tri_files), "n_shared": len(shared), "n_identical": len(shared) - len(mismatch),
           "mismatches": mismatch, "only_in_trillium": only_tri}
    # The forecast files must match; all_conditions_summary.csv (each folder's own condition list) and
    # checkpoints owner.json (the owning Slurm job) legitimately differ and are only reported.
    rt = [p for p in shared if str(p).startswith("work/results_tuned/") and str(p).endswith(".npz")]
    rt_mis = [p for p in mismatch if p.startswith("work/results_tuned/") and p.endswith(".npz")]
    check("fir_full_v2: results_tuned .npz files shared with trillium are byte-identical", not rt_mis,
          f"{len(rt) - len(rt_mis)}/{len(rt)} identical", "all")
    if mismatch:
        WARNINGS.append(f"fir_full_v2 fir vs trillium: {len(mismatch)} shared files differ (see report)")
    return res


def cmd_check() -> bool:
    log("== check")
    for panel, reps in PRIMARY.items():
        for _, run in reps:
            check_variables(panel, run)
    check_variables("nineteen", "fir_full_v2/fir")
    for run in {r for reps in PRIMARY.values() for _, r in reps} | {"fir_full_v2/fir"}:
        stage = (run_cfg(run).get("critic_agent") or {}).get("stage", "final")
        check(f"{run}: critic_agent.stage", stage == "final", stage, "final (default)")
    arr = {}
    for panel, reps in PRIMARY.items():
        for _, run in reps:
            for cond in A1_CONDS:
                if exists(run, cond):
                    arr[(run, cond)] = array_checks(run, cond)
    for panel, (_, run) in SIX_MODEL.items():
        for cond in A2_CONDS:
            if exists(run, cond) and (run, cond) not in arr:
                arr[(run, cond)] = array_checks(run, cond)
    reproduction_checks()
    _CACHE["array_checks"] = arr
    _CACHE["sha"] = sha_compare()
    fatal_fail = [c for c in CHECKS if not c["pass"] and c["fatal"]]
    log(f"checks: {sum(c['pass'] for c in CHECKS)}/{len(CHECKS)} passed; fatal failures: {len(fatal_fail)}")
    return not fatal_fail


# ---------------------------------------------------------------- A
def unit(run: str, cond: str, with_refit: bool) -> dict:
    d, nv, rm = load(run, cond), load(run, "naive"), load(run, "recent_mean")
    u = {"run": run, "y_true": d["y_true"], "raw": d["y_raw"], "final": d["y_pred"], "naive": nv["y_pred"],
         "recent_mean": rm["y_pred"], "source": d["y_raw_source"], "pp": postprocess_params(run, cond),
         "critic": ({k: int(d[k]) for k in ("precritic_violations", "critic_clipped", "n_cells")}
                    if "precritic_violations" in d else None),
         "fallbacks": d.get("fallbacks_test"), "filled": d.get("filled_test"), "refit": None}
    if with_refit and refit_path(run, cond).is_file():
        r = npz(refit_path(run, cond))
        ok = (check(f"{run}:{cond}: refit stay_ids == primary", np.array_equal(r["stay_ids"], d["stay_ids"]))
              and check(f"{run}:{cond}: refit y_true == primary", nan_equal(r["y_true"], d["y_true"]))
              and check(f"{run}:{cond}: refit y_raw == primary y_raw ({d['y_raw_source']})",
                        "y_raw" in r and nan_equal(r["y_raw"], d["y_raw"])))
        if ok:
            u["refit"] = r["y_pred"]
    return u


def row(panel, rep, run_set, cond, units) -> dict:
    yt = np.concatenate([u["y_true"] for u in units])
    raw, fin = np.concatenate([u["raw"] for u in units]), np.concatenate([u["final"] for u in units])
    pr, ncr = per_patient(yt, raw)
    pf, ncf = per_patient(yt, fin)
    pn, _ = per_patient(yt, np.concatenate([u["naive"] for u in units]))
    pm, _ = per_patient(yt, np.concatenate([u["recent_mean"] for u in units]))
    m = ~np.isnan(pr) & ~np.isnan(pf)
    mean_raw, ci_raw = boot_ci(pr[m])
    mean_fin, ci_fin = boot_ci(pf[m])
    dd = paired(pf, pr)
    mis_r = int(np.sum(np.isnan(raw) & ~np.isnan(fin)))
    mis_f = int(np.sum(~np.isnan(raw) & np.isnan(fin)))
    out = {
        "panel": panel, "replication": rep, "run_set": run_set, "condition": cond, "model": model_of(cond),
        "runs": [u["run"] for u in units],
        "y_raw_source": units[0]["source"] if len(units) == 1 else [u["source"] for u in units],
        "postprocess": units[0]["pp"] if len(units) == 1 else [u["pp"] for u in units],
        "n_patients": int(m.sum()), "n_patients_dropped": int(len(m) - m.sum()),
        "n_cells_raw": ncr, "n_cells_final": ncf,
        "nan_mismatch_raw_only": mis_r, "nan_mismatch_final_only": mis_f,
        "mean_raw": mean_raw, "mean_raw_ci95": ci_raw, "mean_final": mean_fin, "mean_final_ci95": ci_fin,
        "diff_final_minus_raw": {"mean": dd["mean"], "ci95": dd["ci95"],
                                 "rel_change_pct": 100 * dd["mean"] / mean_raw if mean_raw else None,
                                 "share_final_better": dd["share_a_better"], "wilcoxon_p": dd["wilcoxon_p"]},
        "reference": {"naive_mean": float(np.nanmean(pn[m])), "recent_mean_mean": float(np.nanmean(pm[m])),
                      "diff_raw_minus_recent_mean": {k: v for k, v in paired(pr, pm).items() if k in ("mean", "ci95", "wilcoxon_p", "n")},
                      "diff_raw_minus_naive": {k: v for k, v in paired(pr, pn).items() if k in ("mean", "ci95", "wilcoxon_p", "n")}},
        "critic": None, "fallbacks_test": None, "filled_test": None, "common_mask": None, "final_refit": None,
    }
    if all(u["critic"] for u in units):
        out["critic"] = {k: int(sum(u["critic"][k] for u in units)) for k in ("precritic_violations", "critic_clipped", "n_cells")}
    if all(u["fallbacks"] is not None for u in units):
        out["fallbacks_test"] = int(sum(u["fallbacks"] for u in units))
        out["filled_test"] = np.sum([u["filled"] for u in units], axis=0).tolist()
    if mis_r or mis_f:
        cm = ~np.isnan(yt) & ~np.isnan(raw) & ~np.isnan(fin)
        r2, _ = per_patient(np.where(cm, yt, np.nan), np.where(cm, raw, np.nan))
        f2, _ = per_patient(np.where(cm, yt, np.nan), np.where(cm, fin, np.nan))
        d2 = paired(f2, r2)
        out["common_mask"] = {"mean_raw": float(np.nanmean(r2)), "mean_final": float(np.nanmean(f2)),
                              "diff": d2["mean"], "ci95": d2["ci95"], "n_patients": d2["n"]}
    if all(u["refit"] is not None for u in units):
        rf = np.concatenate([u["refit"] for u in units])
        prf, _ = per_patient(yt, rf)
        mrf, cirf = boot_ci(prf[~np.isnan(prf) & m])
        dr = paired(prf, pr)
        out["final_refit"] = {"mean_final_refit": mrf, "mean_final_refit_ci95": cirf,
                              "diff_final_refit_minus_raw": {"mean": dr["mean"], "ci95": dr["ci95"],
                                                             "rel_change_pct": 100 * dr["mean"] / mean_raw if mean_raw else None,
                                                             "share_better": dr["share_a_better"], "wilcoxon_p": dr["wilcoxon_p"]}}
    return out


def per_variable(panel, cond, units) -> list:
    yt = np.concatenate([u["y_true"] for u in units])
    raw, fin = np.concatenate([u["raw"] for u in units]), np.concatenate([u["final"] for u in units])
    sr, sf = cells(yt, raw), cells(yt, fin)
    Sr, Nr = np.nansum(sr, axis=1), np.sum(~np.isnan(sr), axis=1)    # (n, V)
    Sf, Nf = np.nansum(sf, axis=1), np.sum(~np.isnan(sf), axis=1)
    n = yt.shape[0]
    idx = np.random.RandomState(SEED).randint(0, n, size=(B, n))
    with np.errstate(invalid="ignore", divide="ignore"):
        br = Sr[idx].sum(1) / Nr[idx].sum(1)                            # (B, V)
        bf = Sf[idx].sum(1) / Nf[idx].sum(1)
    cfg = run_cfg(units[0]["run"])
    out = []
    for j, var in enumerate(PANEL_VARS[panel]):
        r, f = Sr[:, j].sum() / max(Nr[:, j].sum(), 1), Sf[:, j].sum() / max(Nf[:, j].sum(), 1)
        db = (bf[:, j] - br[:, j])
        db = db[np.isfinite(db)]
        out.append({"panel": panel, "condition": cond, "variable": var, "unit": cfg["variables"][j].get("unit"),
                    "raw": float(r), "final": float(f), "diff": float(f - r),
                    "diff_ci95": [float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))],
                    "rel_change_pct": float(100 * (f / r - 1)) if r else None,
                    "n_cells_raw": int(Nr[:, j].sum()), "n_cells_final": int(Nf[:, j].sum()),
                    "n_resamples_used": int(db.size)})
    return out


def cmd_A():
    log("== A")
    results, per_var = [], []
    for panel, reps in PRIMARY.items():
        for cond in A1_CONDS:
            us = []
            for rep, run in reps:
                if not exists(run, cond):
                    continue
                u = unit(run, cond, with_refit=True)
                results.append(row(panel, rep, "primary", cond, [u]))
                us.append(u)
            if len(us) == len(reps) and cond != "full_pipeline_no_critic":
                results.append(row(panel, "pooled", "primary", cond, us))
                if cond in ("full_pipeline", "single_model_llm"):
                    per_var += per_variable(panel, cond, us)
            log(f"A1 {panel} {cond}: {len(us)} replications")
    for panel, (rep, run) in SIX_MODEL.items():
        for cond in A2_CONDS:
            if not exists(run, cond):
                WARNINGS.append(f"A2: {run}:{cond} not found")
                continue
            r = row(panel, rep, "six_model", cond, [unit(run, cond, with_refit=True)])
            r["same_as_primary_row"] = panel == "five" and cond in A1_CONDS
            results.append(r)
        log(f"A2 {panel}: done")
    doc = {
        "analysis": "A: test-set accuracy before (y_raw) and after (y_pred) post-processing",
        "code": {"script": "kuo_analyses.py", "sha256": sha256(Path(__file__)), "experiment_commit": EXPERIMENT_COMMIT},
        "conventions": {"smape_eps": EPS, "bootstrap_B": B, "bootstrap_seed": SEED,
                        "bootstrap": "percentile, patients, unstratified, fresh RandomState(42) per CI (rng.choice loop as evaluate_results.bootstrap_ci)",
                        "wilcoxon": "scipy.stats.wilcoxon defaults",
                        "means": "mean_raw and mean_final over patients with both values (n_patients)",
                        "per_variable": "cell-pooled sMAPE; CI from RandomState(42).randint(0,n,(2000,n)) shared across variables"},
        "y_raw_definition": Y_RAW_DEFINITION,
        "runs": {f"{p}_{rep}": run for p, reps in PRIMARY.items() for rep, run in reps}
                | {f"six_model_{p}": run for p, (_, run) in SIX_MODEL.items()},
        "results": results, "per_variable": per_var,
    }
    with open(OUT / "kuo_A_postprocessing.json", "w") as f:
        json.dump(clean(doc), f, indent=1, allow_nan=False)
    write_A_table(results, per_var)
    _CACHE["A"] = results


def f4(x):
    return "—" if x is None else f"{x:.4f}"


def ci(c):
    return "—" if c is None or c[0] is None else f"[{c[0]:.4f}, {c[1]:.4f}]"


def pfmt(p):
    return "—" if p is None else (f"{p:.1e}" if p < 1e-3 else f"{p:.3f}")


def write_A_table(results, per_var):
    L = ["# Analysis A: test-set sMAPE before and after post-processing", "",
         "sMAPE before = the LLM forecast before post-processing (`y_raw`; for pipeline conditions also before the critic). "
         "After = the reported forecast (`y_pred`). Difference = after − before (negative = post-processing helped), "
         "95% patient-bootstrap CI (2,000 resamples). Pooled rows (bold) concatenate three replications (n ≈ 1,350).", ""]
    hdr = ("| panel | rep. | condition | n | before | after | after − before [95% CI] | rel. % | Wilcoxon p | "
           "before − recent mean [95% CI] | recent mean | naive | after (vitals/lab refit) |")
    sep = "|" + "---|" * 13
    for run_set, title in (("primary", "## A1: Med42-70B and Llama-3-70B, three replications per panel"),
                           ("six_model", "## A2: six-model comparison (single replication: five variables s42, nineteen variables s42)")):
        L += [title, "", hdr, sep]
        for r in results:
            if r["run_set"] != run_set:
                continue
            d, ref = r["diff_final_minus_raw"], r["reference"]
            rf = r["final_refit"]["mean_final_refit"] if r["final_refit"] else None
            b = "**" if r["replication"] == "pooled" else ""
            rel = "—" if d["rel_change_pct"] is None else f"{d['rel_change_pct']:+.1f}"
            L.append(f"| {r['panel']} | {b}{r['replication']}{b} | {r['condition']} | {r['n_patients']} | "
                     f"{b}{f4(r['mean_raw'])}{b} | {b}{f4(r['mean_final'])}{b} | {f4(d['mean'])} {ci(d['ci95'])} | "
                     f"{rel} | "
                     f"{pfmt(d['wilcoxon_p'])} | {f4(ref['diff_raw_minus_recent_mean']['mean'])} {ci(ref['diff_raw_minus_recent_mean']['ci95'])} | "
                     f"{f4(ref['recent_mean_mean'])} | {f4(ref['naive_mean'])} | {f4(rf)} |")
        L.append("")
    if per_var:
        L += ["## A3: per variable (pooled, cell-weighted sMAPE)", "",
              "| panel | condition | variable | before | after | after − before [95% CI] | rel. % | cells before | cells after |",
              "|" + "---|" * 9]
        for v in per_var:
            L.append(f"| {v['panel']} | {v['condition']} | {v['variable']} | {f4(v['raw'])} | {f4(v['final'])} | "
                     f"{f4(v['diff'])} {ci(v['diff_ci95'])} | {v['rel_change_pct']:+.1f} | {v['n_cells_raw']} | {v['n_cells_final']} |")
        L.append("")
    (OUT / "kuo_A_postprocessing_table.md").write_text("\n".join(L))


# ---------------------------------------------------------------- B
def cmd_B():
    log("== B")
    runs = [r for _, r in PRIMARY["nineteen"]]
    pipe = [load(r, "full_pipeline") for r in runs]
    nv = [load(r, "naive") for r in runs]
    for r, p, q in zip(runs, pipe, nv):
        check(f"B {r}: stay_ids pipeline == naive", np.array_equal(p["stay_ids"], q["stay_ids"]))
        check(f"B {r}: y_true pipeline == naive", nan_equal(p["y_true"], q["y_true"]))
    yt = np.concatenate([p["y_true"] for p in pipe])
    yp = np.concatenate([p["y_pred"] for p in pipe])
    yn = np.concatenate([q["y_pred"] for q in nv])
    n, V = yt.shape[0], yt.shape[2]
    check("B: n_patients == 1350", n == 1350, n, 1350)
    sp, sn = cells(yt, yp), cells(yt, yn)
    with np.errstate(invalid="ignore"):
        ap, an = np.abs(yt - yp), np.abs(yt - yn)
    Sp, Np_, Ap = np.nansum(sp, 1), np.sum(~np.isnan(sp), 1), np.nansum(ap, 1)
    Sn, Nn, An = np.nansum(sn, 1), np.sum(~np.isnan(sn), 1), np.nansum(an, 1)
    common = ~np.isnan(yt) & ~np.isnan(yp) & ~np.isnan(yn)
    spc, snc = np.where(common, sp, np.nan), np.where(common, sn, np.nan)
    Spc, Snc, Nc = np.nansum(spc, 1), np.nansum(snc, 1), common.sum(1)
    idx = np.random.RandomState(SEED).randint(0, n, size=(B, n))
    bs = lambda X: X[idx].sum(1)                                        # (B, V) resampled column sums
    SpB, NpB, ApB, SnB, NnB, AnB = (bs(X) for X in (Sp, Np_, Ap, Sn, Nn, An))
    SpcB, SncB, NcB = bs(Spc), bs(Snc), bs(Nc)

    def stats(S, N, SB, NB):
        with np.errstate(invalid="ignore", divide="ignore"):
            return S.sum(0) / N.sum(0), SB / NB                         # (V,), (B, V)

    smp, smp_b = stats(Sp, Np_, SpB, NpB)
    smn, smn_b = stats(Sn, Nn, SnB, NnB)
    maep, maep_b = stats(Ap, Np_, ApB, NpB)
    maen, maen_b = stats(An, Nn, AnB, NnB)
    rel = 100 * (smp / smn - 1)
    rel_b = 100 * (smp_b / smn_b - 1)
    pctl = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    cfg = run_cfg(runs[0])
    variables = []
    for j, var in enumerate(FULL_VARS):
        ok = np.isfinite(smp_b[:, j]) & np.isfinite(smn_b[:, j])
        rb = rel_b[ok, j]
        rci = pctl(rb)
        npat = int(np.sum(common[:, :, j].any(1)))
        ncom = int(Nc[:, j].sum())
        v = {"variable": var, "group": "vital" if var in VITALS else "lab", "unit": cfg["variables"][j].get("unit"),
             "n_cells_pipe": int(Np_[:, j].sum()), "n_cells_naive": int(Nn[:, j].sum()), "n_cells_common": ncom,
             "n_patients_with_cells": npat, "share_cells_observed": ncom / (n * 24),
             "sparse": bool(npat < 100 or ncom < 500),
             "smape_pipe": smp[j], "smape_pipe_ci95": pctl(smp_b[ok, j]),
             "smape_naive": smn[j], "smape_naive_ci95": pctl(smn_b[ok, j]),
             "smape_diff": smp[j] - smn[j], "smape_diff_ci95": pctl(smp_b[ok, j] - smn_b[ok, j]),
             "rel_pct": rel[j], "rel_pct_ci95": rci, "ci_excludes_zero": bool(rci[0] > 0 or rci[1] < 0),
             "p_boot_two_sided": float(2 * min(np.mean(rb < 0), np.mean(rb > 0))),
             "mae_pipe": maep[j], "mae_pipe_ci95": pctl(maep_b[ok, j]),
             "mae_naive": maen[j], "mae_naive_ci95": pctl(maen_b[ok, j]),
             "mae_diff": maep[j] - maen[j], "mae_diff_ci95": pctl(maep_b[ok, j] - maen_b[ok, j]),
             "n_resamples_used": int(ok.sum()), "rel_pct_common_mask": None, "rel_pct_common_mask_ci95": None}
        if v["n_cells_pipe"] != v["n_cells_naive"]:
            with np.errstate(invalid="ignore", divide="ignore"):
                pc, nc_ = Spc[:, j].sum() / Nc[:, j].sum(), Snc[:, j].sum() / Nc[:, j].sum()
                pcb, ncb = SpcB[:, j] / NcB[:, j], SncB[:, j] / NcB[:, j]
            rcb = 100 * (pcb / ncb - 1)
            v["rel_pct_common_mask"] = float(100 * (pc / nc_ - 1))
            v["rel_pct_common_mask_ci95"] = pctl(rcb[np.isfinite(rcb)])
        if v["sparse"]:
            WARNINGS.append(f"B: {var} is sparse ({npat} patients, {ncom} common cells); its CI rests on few patients")
        e = EXP_FIG1[var]
        check(f"B {var}: pipeline / naive / rel% reproduce curves.json",
              round(smp[j], 4) == e[0] and round(smn[j], 4) == e[1] and round(rel[j], 1) == e[2],
              [round(float(smp[j]), 4), round(float(smn[j]), 4), round(float(rel[j]), 1)], list(e))
        variables.append(v)

    groups = {}
    for g, members in (("vitals", VITALS), ("labs", LABS)):
        js = [FULL_VARS.index(m) for m in members]
        okb = np.all(np.isfinite(smp_b[:, js]) & np.isfinite(smn_b[:, js]), axis=1)
        up, un = smp[js].mean(), smn[js].mean()
        upb, unb = smp_b[okb][:, js].mean(1), smn_b[okb][:, js].mean(1)
        cwp, cwn = Sp[:, js].sum() / Np_[:, js].sum(), Sn[:, js].sum() / Nn[:, js].sum()
        cwpb = SpB[:, js].sum(1) / NpB[:, js].sum(1)
        cwnb = SnB[:, js].sum(1) / NnB[:, js].sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            ppp = Sp[:, js].sum(1) / Np_[:, js].sum(1)
            ppn = Sn[:, js].sum(1) / Nn[:, js].sum(1)
        mm = np.isfinite(ppp) & np.isfinite(ppn)
        groups[g] = {
            "smape_pipe": up, "smape_naive": un, "diff": up - un, "diff_ci95": pctl(upb - unb),
            "smape_pipe_ci95": pctl(upb), "smape_naive_ci95": pctl(unb), "n_resamples_used": int(okb.sum()),
            "definition": "unweighted mean over variables",
            "cell_weighted": {"smape_pipe": cwp, "smape_naive": cwn, "diff": cwp - cwn, "diff_ci95": pctl(cwpb - cwnb)},
            "patient_mean": {"smape_pipe": float(ppp[mm].mean()), "smape_naive": float(ppn[mm].mean()),
                             "diff": float((ppp[mm] - ppn[mm]).mean()), "n_patients": int(mm.sum())},
        }
    lab = groups["labs"]
    match = [name for name, (p, q) in (("unweighted mean over variables", (lab["smape_pipe"], lab["smape_naive"])),
                                       ("cell-weighted pooled", (lab["cell_weighted"]["smape_pipe"], lab["cell_weighted"]["smape_naive"])),
                                       ("mean of per-patient lab sMAPE", (lab["patient_mean"]["smape_pipe"], lab["patient_mean"]["smape_naive"])))
             if round(p, 4) == EXP_LABS_GROUP[0] and round(q, 4) == EXP_LABS_GROUP[1]]
    groups["labs_manuscript_check"] = {"expected": list(EXP_LABS_GROUP), "definitions_reproducing": match}
    check("B labs group reproduces manuscript 0.1155 / 0.1079 under some definition", bool(match),
          {"unweighted": [lab["smape_pipe"], lab["smape_naive"]],
           "cell_weighted": [lab["cell_weighted"]["smape_pipe"], lab["cell_weighted"]["smape_naive"]],
           "patient_mean": [lab["patient_mean"]["smape_pipe"], lab["patient_mean"]["smape_naive"]]},
          list(EXP_LABS_GROUP), fatal=False)

    def cnt(vs):
        return {"better_ci_excludes_zero": sum(v["rel_pct"] < 0 and v["ci_excludes_zero"] for v in vs),
                "worse_ci_excludes_zero": sum(v["rel_pct"] > 0 and v["ci_excludes_zero"] for v in vs),
                "ci_includes_zero": sum(not v["ci_excludes_zero"] for v in vs)}
    counts = cnt(variables) | {"vitals": cnt([v for v in variables if v["group"] == "vital"]),
                               "labs": cnt([v for v in variables if v["group"] == "lab"])}
    doc = {"analysis": "B: Figure 1, 19-variable panel, full_pipeline vs naive, pooled F1-F3",
           "code": {"script": "kuo_analyses.py", "sha256": sha256(Path(__file__)), "experiment_commit": EXPERIMENT_COMMIT},
           "runs": runs, "n_patients": n,
           "bootstrap": {"B": B, "seed": SEED, "index": "RandomState(42).randint(0,1350,(2000,1350)), shared across conditions and variables",
                         "ci": "percentile 2.5/97.5"},
           "variables": variables, "groups": groups, "counts": counts}
    with open(OUT / "kuo_B_fig1_ci.json", "w") as f:
        json.dump(clean(doc), f, indent=1, allow_nan=False)
    L = ["# Analysis B: Figure 1 with 95% patient-bootstrap CIs", "",
         "Nineteen-variable panel, `full_pipeline` (Med42-70B) vs naive persistence, pooled F1–F3 (n = 1,350). "
         "rel. % = 100 × (pipeline sMAPE / naive sMAPE − 1); negative = pipeline better. Cell-weighted sMAPE. "
         "2,000 resamples of patients, shared across variables and conditions. † = sparse.", "",
         "| variable | group | rel. % [95% CI] | sMAPE pipeline | sMAPE naive | MAE pipeline [95% CI] | MAE naive [95% CI] | unit | cells (common) | patients |",
         "|" + "---|" * 10]
    for v in variables:
        L.append(f"| {v['variable']}{' †' if v['sparse'] else ''} | {v['group']} | {v['rel_pct']:+.1f} [{v['rel_pct_ci95'][0]:+.1f}, {v['rel_pct_ci95'][1]:+.1f}] | "
                 f"{v['smape_pipe']:.4f} | {v['smape_naive']:.4f} | {v['mae_pipe']:.3g} [{v['mae_pipe_ci95'][0]:.3g}, {v['mae_pipe_ci95'][1]:.3g}] | "
                 f"{v['mae_naive']:.3g} [{v['mae_naive_ci95'][0]:.3g}, {v['mae_naive_ci95'][1]:.3g}] | {v['unit'] or '—'} | {v['n_cells_common']} | {v['n_patients_with_cells']} |")
    L += ["", "## Groups (unweighted mean over variables)", "",
          "| group | pipeline | naive | diff [95% CI] | cell-weighted pipeline / naive |", "|---|---|---|---|---|"]
    for g in ("vitals", "labs"):
        G = groups[g]
        L.append(f"| {g} | {G['smape_pipe']:.4f} | {G['smape_naive']:.4f} | {G['diff']:+.4f} {ci(G['diff_ci95'])} | "
                 f"{G['cell_weighted']['smape_pipe']:.4f} / {G['cell_weighted']['smape_naive']:.4f} |")
    L += ["", f"Manuscript labs 0.1155 / 0.1079 reproduced by: {', '.join(match) if match else 'none of the three definitions'}.",
          "", f"Counts: {json.dumps(clean(counts))}", ""]
    (OUT / "kuo_B_fig1_table.md").write_text("\n".join(L))
    _CACHE["B"] = (variables, groups, counts)


# ---------------------------------------------------------------- report
def write_report(cmds):
    L = ["# Run report: kuo_analyses.py", "",
         f"Sub-commands run: {', '.join(cmds)}. Runtime: {time.time() - T0:.1f} s. Host: {platform.node()}.",
         f"Python {platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}, PyYAML {yaml.__version__}.",
         f"Script sha256: {sha256(Path(__file__))}. Experiment code: {EXP_SRC} at {EXPERIMENT_COMMIT}.", "",
         "## y_raw definition (confirmed in the code)", ""]
    for k, v in Y_RAW_DEFINITION.items():
        if k == "source_refs":
            L += ["- source references:"] + [f"  - `{r}`" for r in v]
        else:
            L.append(f"- **{k}**: {v}")
    L += ["", "## Checks", "", "| check | result | value | expected |", "|---|---|---|---|"]
    for c in CHECKS:
        res = "pass" if c["pass"] else ("FAIL" if c["fatal"] else "warn")
        L.append(f"| {c['check']} | {res} | {json.dumps(clean(c['value']))[:200] if c['value'] is not None else ''} | "
                 f"{json.dumps(clean(c['expected']))[:120] if c['expected'] is not None else ''} |")
    arr = _CACHE.get("array_checks")
    if arr:
        L += ["", "## Array checks per condition (§3.2)", "",
              "| run | condition | λ | w | damping median ratio | share within 1e-6 | share y_pred ≠ y_raw | NaN raw-only | NaN final-only | test fallbacks | test filled (sum) |",
              "|" + "---|" * 11]
        for (run, cond), a in sorted(arr.items()):
            d = a["damping"] or {}
            pp = a["postprocess"] or {}
            ld = load(run, cond)
            fl = ld.get("filled_test")
            fmt = lambda x, spec: "—" if x is None else format(x, spec)
            med = fmt(d.get("median_ratio"), ".6f") + ("" if d.get("informative", True) else " (λ=1, uninformative)")
            L.append(f"| {run} | {cond} | {pp.get('drift_damping')} | {pp.get('level_anchor_weight')} | "
                     f"{med} | {fmt(d.get('share_within_1e-6'), '.3f')} | {fmt(a['share_pred_ne_raw'], '.3f')} | "
                     f"{a['nan_mismatch_raw_only']} | {a['nan_mismatch_final_only']} | {ld.get('fallbacks_test')} | "
                     f"{'—' if fl is None else int(sum(fl))} |")
    sha = _CACHE.get("sha")
    if sha:
        L += ["", "## fir_full_v2: fir vs trillium (sha256 of every file the two folders share)", "",
              f"- trillium files: {sha['n_trillium_files']}; shared with fir: {sha['n_shared']}; identical: {sha['n_identical']}",
              f"- mismatches: {sha['mismatches'] or 'none'}",
              f"- only in trillium: {sha['only_in_trillium'] or 'none'}"]
    L += ["", "## Warnings", ""] + ([f"- {w}" for w in dict.fromkeys(WARNINGS)] or ["- none"])
    (OUT / "kuo_run_report.md").write_text("\n".join(L) + "\n")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    OUT.mkdir(parents=True, exist_ok=True)
    assert not str(OUT.resolve()).startswith(str(O.resolve())), "output must not be under the run archive"
    cmds = []
    if cmd in ("check", "all"):
        cmds.append("check")
        ok = cmd_check()
        if not ok:
            write_report(cmds)
            log("check FAILED: stopping (see out/kuo_run_report.md)")
            sys.exit(1)
    if cmd in ("A", "all"):
        cmds.append("A")
        cmd_A()
    if cmd in ("B", "all"):
        cmds.append("B")
        cmd_B()
    if cmd not in ("check", "A", "B", "all"):
        sys.exit(f"unknown sub-command {cmd}")
    write_report(cmds)
    fatal = [c for c in CHECKS if not c["pass"] and c["fatal"]]
    log(f"done in {time.time() - T0:.1f} s; checks {sum(c['pass'] for c in CHECKS)}/{len(CHECKS)} passed; fatal failures {len(fatal)}")
    sys.exit(1 if fatal else 0)


if __name__ == "__main__":
    main()
