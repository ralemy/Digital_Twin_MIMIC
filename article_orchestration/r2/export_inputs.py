"""R2, Nibi only: rebuild each replication's harmonized arrays with the experiment's own code and
save them as one npz per replication (patient-level; stays on Alliance clusters, mode 600).

Reads the run archive ($SCRATCH/output, read only) and writes only to $R2_DATA and $R2_OUT.
Runs in the experiment's venv (pandas, pyarrow): exp1/.venv.

    R2_DATA=$SCRATCH/kuo1_r2/inputs R2_OUT=$SCRATCH/kuo1_r2/out \
        python article_orchestration/r2/export_inputs.py five          # L1-L3
        python article_orchestration/r2/export_inputs.py nineteen      # F1-F3

Checks (r2_plan.md 4.2; any failure -> exit 1, STOP):
  1. test stay_ids and order == archived naive_raw.npz; Y_horizon[test] == archived y_true (NaN-equal)
  2. split sizes 2100 / 128 / 322 / 450; calibration membership == calibration_smape.npz stay_ids
  3. naive (LOCF, training-median fill) and recent mean from X_obs[test] == archived y_pred exactly;
     also the calibration patients' naive per-patient sMAPE == calibration_smape.npz
The aggregate check record goes to $R2_OUT/export_checks_<panel>.json (no stay_ids, no values).
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
CFG = yaml.safe_load((HERE / "config_r2.yaml").read_text())
sys.path.insert(0, str(HERE.parents[1] / os.path.expandvars(CFG["exp1_src"])))   # relative to the repo root

from baselines import naive_forecast, persistence_forecast  # noqa: E402
from common import hard_ranges, valid_ranges  # noqa: E402
from harmonization_agent import build_tensors, naive_fill, reference_stats  # noqa: E402
from run_experiment import split_tensors  # noqa: E402
from tune import validation_subsets  # noqa: E402

ARCHIVE = Path(os.path.expandvars(CFG["archive"]))


def nan_equal(a, b) -> bool:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and bool(np.all((a == b) | (np.isnan(a) & np.isnan(b))))


def per_patient_smape(y, f):
    with np.errstate(invalid="ignore", divide="ignore"):
        s = 2 * np.abs(y - f) / (np.abs(y) + np.abs(f) + 1e-8)
    s[np.isnan(y) | np.isnan(f)] = np.nan
    return np.nanmean(s.reshape(len(s), -1), axis=1)


def export(rep: str, run: str, data: Path) -> dict:
    run_dir = ARCHIVE / run
    cfg = yaml.safe_load(next((run_dir / "tuned_configs").glob("*_tuned.yaml")).read_text())
    work = run_dir / "work"
    res = work / "results_tuned"
    cohort, panel = pd.read_parquet(work / "cohort.parquet"), pd.read_parquet(work / "panel_long.parquet")
    with contextlib.redirect_stdout(io.StringIO()):
        tensors = build_tensors(cfg, cohort, panel)
    splits = split_tensors(tensors, cohort)
    tf = cfg["tuned_from"]
    tune_ids, calib_ids = validation_subsets(list(splits["val"]), tf["n_tune_patients"], tf["seed"])
    variables = [v["name"] for v in cfg["variables"]]
    order = ([("train", s) for s in splits["train"]] + [("tune", s) for s in tune_ids]
             + [("calib", s) for s in calib_ids] + [("test", s) for s in sorted(splits["test"])])  # pipeline.py:99 sorts
    sid = np.array([s for _, s in order], dtype=np.int64)
    split = np.array([g for g, _ in order])
    X = np.stack([tensors[s]["obs"] for s in sid])
    Y = np.stack([tensors[s]["horizon"] for s in sid])

    train = {s: tensors[s] for s in splits["train"]}
    ref = reference_stats(train, variables)
    fill = naive_fill(ref, variables)
    obs_tr = X[split == "train"]
    norm_mean = np.nanmean(obs_tr, axis=(0, 1))
    norm_std = np.nanstd(obs_tr, axis=(0, 1))
    norm_std[norm_std == 0] = 1.0
    vr, hr = valid_ranges(cfg), hard_ranges(cfg)

    checks = []

    def check(name, ok, value=None, expected=None):
        checks.append({"replication": rep, "check": name, "pass": bool(ok), "value": value, "expected": expected})
        print(f"[{rep}] {'PASS' if ok else 'FAIL'}: {name}" + ("" if ok else f" value={value} expected={expected}"))

    n = {g: int((split == g).sum()) for g in ("train", "tune", "calib", "test")}
    check("split sizes 2100/128/322/450", n == {"train": 2100, "tune": 128, "calib": 322, "test": 450}, n)
    cal_rec = np.load(res / "calibration_smape.npz")
    check("calibration patients == calibration_smape.npz stay_ids (same set and order)",
          np.array_equal(sid[split == "calib"], cal_rec["stay_ids"]))
    naive_arch = np.load(res / "naive_raw.npz")
    test = split == "test"
    check("test stay_ids and order == archived naive_raw.npz", np.array_equal(sid[test], naive_arch["stay_ids"]))
    check("Y_horizon[test] == archived y_true (NaN-equal)", nan_equal(Y[test], naive_arch["y_true"]))
    window = int(cfg["baselines"].get("recent_mean_hours", 6))
    H = Y.shape[1]
    nv = np.stack([naive_forecast(x, H, fill)["forecast_array"] for x in X[test]])
    check("naive (LOCF) from X_obs[test] == archived naive y_pred exactly", np.array_equal(nv, naive_arch["y_pred"]),
          float(np.nanmax(np.abs(nv - naive_arch["y_pred"]))), 0.0)
    rm_arch = np.load(res / "recent_mean_raw.npz")
    rm = np.stack([persistence_forecast(x, H, "recent_mean", window, fill)["forecast_array"] for x in X[test]])
    check("recent mean from X_obs[test] == archived recent_mean y_pred exactly", np.array_equal(rm, rm_arch["y_pred"]),
          float(np.nanmax(np.abs(rm - rm_arch["y_pred"]))), 0.0)
    cal = split == "calib"
    nvc = np.stack([naive_forecast(x, H, fill)["forecast_array"] for x in X[cal]])
    e = per_patient_smape(Y[cal], nvc)
    check("calibration naive per-patient sMAPE == calibration_smape.npz naive",
          nan_equal(np.round(e, 12), np.round(cal_rec["naive"], 12)),
          float(np.nanmax(np.abs(e - cal_rec["naive"]))), 0.0)

    out = data / f"{rep}.npz"
    with open(out, "wb") as f:
        os.chmod(out, 0o600)
        np.savez(f, X_obs=X, Y_horizon=Y, split=split, stay_id=sid, variables=np.array(variables),
                 units=np.array([v.get("unit", "") for v in cfg["variables"]]),
                 valid_range=np.array([vr[v] for v in variables], float),
                 hard_range=np.array([hr[v] for v in variables], float),
                 plausible_range=np.array([v["plausible_range"] for v in cfg["variables"]], float),
                 norm_mean=norm_mean, norm_std=norm_std,
                 naive_fill=np.array(fill, float), run=np.array(run), recent_mean_hours=np.array(window))
    os.chmod(out, 0o600)
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"[{rep}] wrote {out} sha256 {sha}")
    return {"replication": rep, "run": run, "file": out.name, "sha256": sha, "n": n, "variables": variables,
            "n_cells_observed_test": int((~np.isnan(Y[test])).sum()), "checks": checks}


def main():
    panel = sys.argv[1] if len(sys.argv) > 1 else "five"
    data, out = Path(os.environ["R2_DATA"]), Path(os.environ["R2_OUT"])
    for d in (data, out):
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o700)
    recs = [export(rep, run, data) for rep, run in CFG["replications"][panel].items()]
    ok = all(c["pass"] for r in recs for c in r["checks"])
    (out / f"export_checks_{panel}.json").write_text(json.dumps({"panel": panel, "all_pass": ok, "replications": recs},
                                                               indent=1))
    print("ALL CHECKS PASS" if ok else "CHECK FAILED: STOP")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
