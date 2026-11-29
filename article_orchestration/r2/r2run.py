"""R2 runner: tuning rounds, final fits (primary seed + 4 seeds), conformal factors and test forecasts.
Runs on Trillium (or Nibi for dry runs); needs only torch, numpy, pyyaml (requirements-r2.txt).

Environment: R2_DATA (inputs <rep>.npz), R2_OUT (outputs). Sub-commands:
  python r2run.py run    --reps L1,L2,L3 --models nbeats,patchtst,tide [--workers 48 --threads 4]
        tuning (resumes from saved evaluations by config hash), then the finals of each (rep, model)
  python r2run.py time   --reps L1 --models nbeats,patchtst,tide,tft --threads 4 [--steps 100]
        wall time of one fit per model (incumbent settings) at --steps, scaled to 500/1,000/2,000 steps
  python r2run.py dryrun --reps L1 --models nbeats --n-train 50 --steps 20
        end-to-end smoke test on a few training patients; writes under $R2_OUT/dryrun/

Tuning (thesis 4.12.2-4.12.3; r2_plan.md 4.4): rounds in config order; each round scores the
incumbent and every combination of the round's settings on the 128 tuning patients (mean
per-patient sMAPE, clinical units, after clipping), fixed seed and batch size; the best candidate
replaces the incumbent only if it lowers the objective by >= 0.002. Nothing reads test patients
before the finals, and the finals read them once per (rep, model, seed).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import itertools
import json
import os
import platform
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from models import Adapter, R2Forecaster, conformal_factor, config_hash, per_patient_smape  # noqa: E402

CFG = yaml.safe_load((HERE / "config_r2.yaml").read_text())
ALPHA = 1 - CFG["interval_width_pct"] / 100
_DATA: dict = {}


def git_commit() -> str:
    head = HERE.parent.parent / ".git" / "HEAD"
    try:
        ref = head.read_text().strip()
        if ref.startswith("ref:"):
            return (HERE.parent.parent / ".git" / ref.split()[1]).read_text().strip()
        return ref
    except OSError:
        return "unknown"


def load(rep: str) -> dict:
    if rep not in _DATA:
        d = np.load(Path(os.environ["R2_DATA"]) / f"{rep}.npz")
        _DATA[rep] = {k: d[k] for k in d.files}
    return _DATA[rep]


def part(d, group, n=None):
    m = d["split"] == group
    X, Y = d["X_obs"][m], d["Y_horizon"][m]
    return (X[:n], Y[:n]) if n else (X, Y)


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


# ---------------------------------------------------------------- one evaluation (worker process)
def _init_worker(threads: int):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)


def evaluate(rep, model, params, seed, n_train=None):
    """Fit on training patients, score on the tuning patients. Returns objective and timings."""
    d = load(rep)
    ad = Adapter(d["norm_mean"], d["norm_std"])
    Xtr, Ytr = part(d, "train", n_train)
    Xtu, Ytu = part(d, "tune")
    t0 = time.time()
    f = R2Forecaster(model, params, ad, d["valid_range"], seed, CFG["batch_size"]).fit(Xtr, Ytr)
    p = f.predict(Xtu)
    obj = float(np.nanmean(per_patient_smape(Ytu, p["y_pred"])))
    return {"objective": obj, "fit_s": f.timing["fit_s"], "wall_s": time.time() - t0,
            "clipped_count": p["clipped_count"], "n_nonfinite": p["n_nonfinite"], "final_loss": f.final_loss,
            "threads": torch.get_num_threads()}


def final_fit(rep, model, params, seed, out_dir: Path, n_train=None):
    """Fit on training patients; forecast calibration patients -> conformal factors; forecast the test
    patients once. Saves <model>_seed<seed>_test.npz and _calib.npz (archived layout + extras)."""
    d = load(rep)
    ad = Adapter(d["norm_mean"], d["norm_std"])
    Xtr, Ytr = part(d, "train", n_train)
    variables = [str(v) for v in d["variables"]]
    t0 = time.time()
    f = R2Forecaster(model, params, ad, d["valid_range"], seed, CFG["batch_size"]).fit(Xtr, Ytr)
    rec = {"fit_s": f.timing["fit_s"], "final_loss": f.final_loss, "residual_sd": f.residual_sd.tolist(),
           "threads": torch.get_num_threads()}
    factors = None
    for group in ("calib", "test"):
        X, Y = part(d, group)
        p = f.predict(X)
        if group == "calib":
            factors = np.array([conformal_factor(Y[..., i], p["y_pred"][..., i], p["half_width"][..., i], ALPHA)
                                for i in range(len(variables))], float)
        sid = d["stay_id"][d["split"] == group]
        path = out_dir / f"{model}_seed{seed}_{group}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            os.chmod(path, 0o600)
            np.savez(fh, stay_ids=sid, y_true=Y, y_pred=p["y_pred"], y_lower=p["y_pred"] - p["half_width"],
                     y_upper=p["y_pred"] + p["half_width"], half_width=p["half_width"],
                     conformal_factors=factors, clipped_count=np.array(p["clipped_count"]),
                     variables=np.array(variables))
        rec[f"{group}_predict_s"] = f.timing["predict_s"][-1]
        rec[f"{group}_clipped_count"] = p["clipped_count"]
        rec[f"{group}_n_nonfinite"] = p["n_nonfinite"]
        rec[f"{group}_smape_mean"] = float(np.nanmean(per_patient_smape(Y, p["y_pred"])))
    rec["conformal_factors"] = dict(zip(variables, factors.tolist()))
    rec["wall_s"] = time.time() - t0
    return rec


# ---------------------------------------------------------------- tuning sequence (driver thread)
class Sequence:
    """Tuning rounds then finals for one (rep, model); evaluations run on the shared process pool."""

    def __init__(self, rep, model, pool, out: Path, n_train=None, max_steps_override=None, seeds=None):
        self.rep, self.model, self.pool, self.n_train = rep, model, pool, n_train
        self.dir = out / rep
        self.spec = CFG["search"][model]
        self.max_steps_override = max_steps_override
        self.seeds = seeds or [CFG["seeds"]["primary"]] + list(CFG["seeds"]["spread"])
        self.lock = threading.Lock()

    def _p(self, params):
        p = dict(params)
        if self.max_steps_override:
            p["max_steps"] = self.max_steps_override
        return p

    def _eval(self, params):
        seed = CFG["seeds"]["primary"]
        p = self._p(params)
        h = config_hash(self.model, p, seed, f"{self.rep}|tune|n_train={self.n_train}|bs={CFG['batch_size']}")
        path = self.dir / "tuning" / "evals" / f"{self.model}_{h}.json"
        if path.exists():
            return json.loads(path.read_text())
        res = self.pool.submit(evaluate, self.rep, self.model, p, seed, self.n_train).result()
        res.update({"hash": h, "params": p, "seed": seed, "node": socket.gethostname()})
        write_json(path, res)
        return res

    def tune(self):
        rec_path = self.dir / "tuning" / f"{self.model}_record.json"
        incumbent = dict(self.spec["defaults"])
        rounds = []
        for rnd in self.spec["rounds"]:
            keys = list(rnd["grid"])
            cands = {}
            for combo in itertools.product(*(rnd["grid"][k] for k in keys)):
                c = dict(incumbent, **dict(zip(keys, combo)))
                name = "incumbent" if c == incumbent else ",".join(f"{k}={v}" for k, v in zip(keys, combo))
                cands[name] = c
            uniq = {}                                    # identical settings are evaluated once
            for c in cands.values():
                uniq.setdefault(json.dumps(self._p(c), sort_keys=True), c)
            with cf.ThreadPoolExecutor(len(uniq)) as tp:
                done = dict(zip(uniq, tp.map(self._eval, uniq.values())))
            res = {k: done[json.dumps(self._p(c), sort_keys=True)] for k, c in cands.items()}
            inc_obj = res["incumbent"]["objective"]
            finite = {k: r["objective"] for k, r in res.items() if np.isfinite(r["objective"])}
            best = min(finite, key=finite.get)
            adopt = best != "incumbent" and finite[best] <= inc_obj - CFG["adopt_threshold"]
            winner = best if adopt else "incumbent"
            rounds.append({"round": rnd["name"], "incumbent_before": dict(incumbent), "incumbent_objective": inc_obj,
                           "candidates": {k: {"params": cands[k], "objective": r["objective"], "hash": r["hash"],
                                              "wall_s": r["wall_s"]} for k, r in res.items()},
                           "best": best, "winner": winner, "adopted": adopt})
            if adopt:
                incumbent = cands[best]
            write_json(rec_path, {"rep": self.rep, "model": self.model, "rounds": rounds,
                                  "tuned": incumbent, "complete": False})
        write_json(rec_path, {"rep": self.rep, "model": self.model, "rounds": rounds, "tuned": incumbent,
                              "complete": True, "adopt_threshold": CFG["adopt_threshold"],
                              "n_tune_patients": int((load(self.rep)["split"] == "tune").sum())})
        return incumbent

    def finals(self, tuned):
        out = {}
        futs = {}
        for seed in self.seeds:
            p = self._p(tuned)
            path = self.dir / "final" / f"{self.model}_seed{seed}.json"
            if path.exists():
                out[seed] = json.loads(path.read_text())
                continue
            futs[seed] = (path, self.pool.submit(final_fit, self.rep, self.model, p, seed, self.dir / "final",
                                                 self.n_train))
        for seed, (path, fut) in futs.items():
            r = fut.result()
            r.update({"params": self._p(tuned), "seed": seed, "node": socket.gethostname()})
            write_json(path, r)
            out[seed] = r
        return out

    def run(self):
        t0 = time.time()
        tuned = self.tune()
        self.finals(tuned)
        print(f"[{self.rep} {self.model}] done in {time.time() - t0:.0f} s", flush=True)


def run_all(args, out: Path, n_train=None, max_steps_override=None, seeds=None):
    reps, models = args.reps.split(","), args.models.split(",")
    print(f"R2 run: reps {reps}, models {models}, workers {args.workers} x threads {args.threads}, "
          f"node {socket.gethostname()}, commit {git_commit()}", flush=True)
    t0 = time.time()
    ctx = torch.multiprocessing.get_context("spawn")
    with cf.ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=_init_worker,
                                initargs=(args.threads,)) as pool:
        seqs = [Sequence(r, m, pool, out, n_train, max_steps_override, seeds) for m in models for r in reps]
        with cf.ThreadPoolExecutor(len(seqs)) as tp:
            for fut in [tp.submit(s.run) for s in seqs]:
                fut.result()
    write_json(out / f"run_record_{'_'.join(models)}_{int(t0)}.json",
               {"reps": reps, "models": models, "workers": args.workers, "threads": args.threads,
                "node": socket.gethostname(), "cpu": platform.processor(), "commit": git_commit(),
                "torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version(),
                "slurm_job": os.environ.get("SLURM_JOB_ID"), "wall_s": time.time() - t0})


def cmd_time(args):
    _init_worker(args.threads)
    res = {}
    for rep in args.reps.split(","):
        for model in args.models.split(","):
            p = dict(CFG["search"][model]["defaults"], max_steps=args.steps)
            r = evaluate(rep, model, p, CFG["seeds"]["primary"])
            per_step = r["fit_s"] / args.steps
            res[f"{rep}/{model}"] = {"steps": args.steps, "fit_s": r["fit_s"], "wall_s": r["wall_s"],
                                     "est_fit_s": {s: per_step * s for s in (500, 1000, 2000)},
                                     "threads": r["threads"]}
            print(json.dumps({f"{rep}/{model}": res[f"{rep}/{model}"]}), flush=True)
    out = Path(os.environ["R2_OUT"]) / "timing" / f"timing_{socket.gethostname()}_{os.environ.get('SLURM_JOB_ID', 'local')}_t{args.threads}_{os.getpid()}.json"
    write_json(out, {"node": socket.gethostname(), "cpu": platform.processor(), "threads": args.threads,
                     "torch": torch.__version__, "results": res})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "time", "dryrun"])
    ap.add_argument("--reps", default="L1,L2,L3")
    ap.add_argument("--models", default="nbeats,patchtst,tide")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--n-train", type=int, default=50)
    args = ap.parse_args()
    out = Path(os.environ["R2_OUT"])
    out.mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o700)
    if args.cmd == "run":
        run_all(args, out)
    elif args.cmd == "time":
        cmd_time(args)
    else:
        run_all(args, out / "dryrun", n_train=args.n_train, max_steps_override=args.steps,
                seeds=[CFG["seeds"]["primary"]])


if __name__ == "__main__":
    main()
