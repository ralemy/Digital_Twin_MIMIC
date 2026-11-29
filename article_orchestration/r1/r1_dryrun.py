"""R1 dry run: the no-critic pipeline on 5 calibration patients of L3 (ror_lean_exp5).

Checks (aggregate output only; no prompt text, no stay_ids, no patient values):
  1. the rendered full_pipeline_no_critic prompt is byte-identical to the
     full_pipeline prompt for the same patient (sha256 compared);
  2. every LLM answer parsed (fallbacks == 0) and y_raw is filled;
  3. nothing is written to disk by this script (results stay in memory).
Run from the exp1 repo base with DT_RESULTS_DIR=$SCRATCH/kuo1_r1/dt_results.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np

from common import load_config
from harmonization_agent import build_tensors
from pipeline import condition_agents, fit_models, run_condition, validate_conditions
from run_experiment import _cfg_to_fit, load_cohort_and_panel, split_tensors
from tune import validation_subsets

CONFIG = os.environ.get("R1_CONFIG", str(Path(__file__).resolve().parent / "config_alliance_lean_exp5_tuned_r1.yaml"))
N = 5


def h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


cfg = load_config(CONFIG)
validate_conditions(cfg)
cohort, panel = load_cohort_and_panel(cfg)
splits = split_tensors(build_tensors(cfg, cohort, panel), cohort)
tf = cfg["tuned_from"]
_, calib_ids = validation_subsets(splits["val"], tf["n_tune_patients"], tf["seed"])
ids = calib_ids[:N]
sub = {sid: splits["val"][sid] for sid in ids}

conds = ["full_pipeline", "full_pipeline_no_critic"]
fitted = fit_models(_cfg_to_fit(cfg, conds), splits["train"], checkpoint=None)
sim = fitted["similarity"]

same = []
lengths = []
for sid in ids:
    obs = sub[sid]["obs"]
    ctx = sim.query(obs)
    p_fp = condition_agents(fitted, "full_pipeline")["forecaster"].build_prompt(obs, similarity_context=ctx)
    p_nc = condition_agents(fitted, "full_pipeline_no_critic")["forecaster"].build_prompt(obs, similarity_context=ctx)
    same.append(h(p_fp) == h(p_nc))
    lengths.append(len(p_nc))

res = run_condition("full_pipeline_no_critic", cfg, splits["train"], sub, fitted, checkpoint=None)
y_raw, y_pred = res["y_raw"], res["y_pred"]
out = {
    "n_patients": len(ids),
    "prompt_sha256_identical_no_critic_vs_full_pipeline": same,
    "prompt_chars_min_max": [min(lengths), max(lengths)],
    "fallbacks": res["llm_fallbacks"],
    "filled_per_variable": np.asarray(res["llm_filled"]).tolist(),
    "y_raw_shape": list(y_raw.shape),
    "y_raw_finite_share": float(np.isfinite(y_raw).mean()),
    "y_pred_finite_share": float(np.isfinite(y_pred).mean()),
    "critic_violations": res["plausibility_violations_precritic"],
    "llm_errors": res.get("llm_errors"),
}
ok = all(same) and res["llm_fallbacks"] == 0 and np.isfinite(y_raw).all()
out["pass"] = bool(ok)
print("DRYRUN_RESULT " + json.dumps(out))
sys.exit(0 if ok else 1)
