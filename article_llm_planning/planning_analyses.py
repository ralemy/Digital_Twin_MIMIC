#!/usr/bin/env python3
"""Analyses for the planning article (model choice, compute budget and sample size; CMPB submission).

Every number in the article's Tables 2-6 and Figure 1 comes from one of the steps below. All of them read
aggregate outputs of the experiment (Slurm job logs, Ollama server logs, per-replication summary tables and
the pooled comparison files written by src/pool_runs.py) and write aggregates only: no stay identifiers and
no per-patient values.

    python planning_analyses.py jobs        --archive ARCHIVE   # GPU-hours per job, run and step (Table 3)
    python planning_analyses.py throughput  --archive ARCHIVE   # tokens, generation rate, s/batch, memory (Table 2)
    python planning_analyses.py clinical    --archive ARCHIVE   # sMAPE differences in clinical units (Table 6)
    python planning_analyses.py planning    --pooled-five F --pooled-nineteen F
                                                                # Eqs. (1)-(5), Tables 4-5
    python planning_analyses.py all         --archive ARCHIVE --pooled-five F --pooled-nineteen F

ARCHIVE is the folder that holds one sub-folder per run, named by the run name given to jobs/run_all.sh
(e.g. tri_lean_exp3.4/), with the run's logs/ and work/ folders below it, possibly once per cluster
(<run>/<cluster>/logs/...). Files are found recursively, and copies of the same job's log made on several
clusters are counted once. Outputs go to $PLANNING_OUT (default: ./out next to this script).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import statistics as st
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("PLANNING_OUT", HERE / "out"))

# ------------------------------------------------------------------ runs of the experiment
# Run name (folder under ARCHIVE) -> role in the article. Five-variable replications L1-L3, nineteen-variable
# replications F1-F3, and the runs that make up Table 3.
TABLE3_ROWS = [
    ("Pilot and early five-variable runs", ["_unnamed_lean"]),
    ("Development run 1", ["tri_lean_exp2"]),
    ("Five-variable replication 1 (with six-model comparison)", ["tri_lean_exp3.4", "tri_lean_exp3.4_lstm"]),
    ("Nineteen-variable model comparison (six models)", ["fir_full_v2"]),
    ("Five-variable replication 2", ["tri_lean_exp4"]),
    ("Five-variable replication 3", ["ror_lean_exp5"]),
    ("Nineteen-variable replication 1", ["nibi_full_oct13"]),
    ("Nineteen-variable replication 2", ["ror_full_oct13"]),
    ("Nineteen-variable replication 3", ["tri_full_oct13"]),
    ("Supporting: critic run", ["ror_lean_rq2_exp1"]),
    ("Supporting: decoding run (temperature 0)", ["ror_lean_t0"]),
    ("Supporting: five-variable panel on the nineteen-variable cohort", ["ror_lean_fullcohort"]),
]
# Steps that use the GPU and are counted (resolve, extract and evaluate run on CPUs in minutes).
STEPS = {"step3b-tune": "tuning", "step3c-calibrate": "calibration", "step3-experiment": "test"}
SUPPORT_STEPS = {"critic-replay", "lstm-seeds"}   # counted under "Supporting: critic replay and LSTM seeds"
REPLICATIONS = {"five": {"L1": "tri_lean_exp3.4", "L2": "tri_lean_exp4", "L3": "ror_lean_exp5"},
                "nineteen": {"F1": "nibi_full_oct13", "F2": "ror_full_oct13", "F3": "tri_full_oct13"}}
LLM_CONDITIONS = ("single_model_llm", "full_pipeline")
PRIMARY = "med42:70b"            # Llama3-Med42-70B, as served by Ollama in the runs

JOBLOG_RE = re.compile(r"mimic-twin-(?P<step>[a-z0-9-]+?)-(?P<job>\d+)\.out$")
OLLAMALOG_RE = re.compile(r"ollama-(?P<job>\d+)\.log$")
START_RE = re.compile(r"^== job (\d+) starting on \S+ at (.+?)(?: —.*)? ==\s*$")
FINISH_RE = re.compile(r"^== job (\d+) finished at (.+?) ==\s*$")
STAMP_RE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ ")
ELAPSED_RE = re.compile(r"^(\d+)\s+\S+\s+\S+\s+((?:\d+-)?\d+:\d\d:\d\d)\b")
CONFIG_RE = re.compile(r"config=(\S+)")
BATCH_RE = re.compile(r"Condition '([^']+)': batch (\d+)/(\d+) done \((\d+)s/batch")
EVAL_RE = re.compile(r"print_timing: id\s+\d+ \| task \d+ \|\s+eval time =\s+([\d.]+) ms /\s+(\d+) tokens")
LOAD_RE = re.compile(r'msg="using llama-server for model"')
TEMPLATE_RE = re.compile(r'msg="template selection" model=(?:registry\.ollama\.ai/library/)?(\S+)')
FILESIZE_RE = re.compile(r"^print_info: file size\s+=\s+([\d.]+) GiB \(([\d.]+) BPW\)")
DATE_FORMATS = ["%a %d %b %Y %I:%M:%S %p", "%a %b %d %H:%M:%S %Y", "%a %d %b %Y %H:%M:%S", "%a %b %d %I:%M:%S %p %Y"]


def write(name: str, body) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(body, indent=2) + "\n")
    print(f"wrote {OUT / name}.json")


def parse_date(text: str) -> datetime | None:
    """Dates in the job headers, with the time zone word removed (elapsed times stay within one cluster)."""
    words = [w for w in text.split() if not re.fullmatch(r"[A-Z]{3,4}", w)]
    text = " ".join(words)
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            pass
    return None


def hms(text: str) -> float:
    days, _, rest = text.rpartition("-")
    h, m, s = (int(x) for x in rest.split(":"))
    return (int(days or 0) * 24 + h) + m / 60 + s / 3600


def run_of(path: Path, archive: Path) -> str:
    return path.relative_to(archive).parts[0]


# ------------------------------------------------------------------ jobs: GPU-hours (Table 3)
def job_hours(path: Path) -> tuple[float | None, str, str]:
    """Elapsed hours of one job from its .out file: Slurm accounting (an "sacct -j" block that the job
    script appends where the cluster allows it), else the start and finish lines the job scripts write,
    else the start line and the last timestamped line (jobs stopped at the time limit)."""
    lines = path.read_text(errors="replace").splitlines()
    start = finish = last = None
    config, sacct = "", None
    for i, line in enumerate(lines):
        if (m := START_RE.match(line)) and start is None:
            start = parse_date(m.group(2))
            config = (CONFIG_RE.search(line) or [None, ""])[1] if CONFIG_RE.search(line) else ""
        elif m := FINISH_RE.match(line):
            finish = parse_date(m.group(2))
        elif m := STAMP_RE.match(line):
            last = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
        elif line.startswith("sacct -j") and sacct is None:
            for row in lines[i + 1:i + 6]:
                if mm := ELAPSED_RE.match(row.strip()):
                    sacct = hms(mm.group(2))
                    break
    if sacct is not None:
        return sacct, "sacct", config
    if start and finish:
        return (finish - start).total_seconds() / 3600, "finish", config
    if start and last:
        return (last - start).total_seconds() / 3600, "lastlog", config
    return None, "", config


def jobs(archive: Path) -> dict:
    seen, rows = {}, []
    for f in sorted(archive.rglob("mimic-twin-*.out")):
        m = JOBLOG_RE.search(f.name)
        if not m:
            continue
        key = (m.group("step"), m.group("job"))
        h, source, config = job_hours(f)
        run = run_of(f, archive)
        # The same job's log may have been copied between clusters: keep the copy with the best source.
        rank = {"sacct": 3, "finish": 2, "lastlog": 1, "": 0}[source]
        if key in seen and seen[key][0] >= rank:
            continue
        seen[key] = (rank, {"run": run, "cluster": f.relative_to(archive).parts[1] if len(f.relative_to(archive).parts) > 2 else "",
                            "step": m.group("step"), "job": m.group("job"), "config": config,
                            "hours": None if h is None else round(h, 3), "source": source})
    rows = sorted((v[1] for v in seen.values()), key=lambda r: (r["run"], r["step"], r["job"]))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "gpu_jobs.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT / 'gpu_jobs.tsv'} ({len(rows)} jobs)")

    def total(runs, steps):
        return sum(r["hours"] or 0 for r in rows if r["run"] in runs and r["step"] in steps)

    table = []
    for label, runs in TABLE3_ROWS:
        by_step = {name: round(total(runs, [s]), 1) for s, name in STEPS.items()}
        table.append({"row": label, "runs": runs, **by_step, "total": round(sum(by_step.values()), 1)})
    support = round(total({r["run"] for r in rows}, SUPPORT_STEPS), 1)
    table.append({"row": "Supporting: critic replay and LSTM seeds", "runs": [], "total": support})
    listed = {r for _, runs in TABLE3_ROWS for r in runs}
    other = sorted({r["run"] for r in rows if r["run"] not in listed and r["step"] in STEPS and (r["hours"] or 0) > 0})
    other_h = round(total(set(other), STEPS), 1)
    body = {"table3": table,
            "all_runs_gpu_hours": round(sum(t["total"] for t in table), 1),
            "not_in_table3": {"runs": other, "gpu_hours": other_h},
            "jobs_without_duration": [f"{r['run']}/{r['step']}-{r['job']}" for r in rows if r["hours"] is None],
            "note": "GPU steps only (tuning, calibration, test, critic replay, LSTM seeds); one H100 per job."}
    write("gpu_hours", body)
    return body


# ------------------------------------------------------------------ throughput: tokens, rate, memory (Table 2)
def summarize(values: list[float]) -> dict:
    if not values:
        return {}
    q = st.quantiles(values, n=4) if len(values) > 1 else [values[0]] * 3
    return {"n": len(values), "median": round(st.median(values), 1), "q1": round(q[0], 1), "q3": round(q[2], 1),
            "mean": round(st.mean(values), 1)}


def throughput(archive: Path) -> dict:
    """Generated tokens per request and generation rate per request slot, from Ollama's per-request
    "print_timing" lines; model file size and bits per weight from its model-loading lines; seconds per batch
    of 32 patients per LLM condition, from the job logs (the last "batch i/n done (Ns/batch)" line of each
    condition in each job, which is the running mean of the batches that job computed)."""
    per_run_model: dict[tuple[str, str], dict] = {}
    sizes: dict[str, dict] = {}
    done_jobs = set()
    for f in sorted(archive.rglob("ollama-*.log")):
        m = OLLAMALOG_RE.search(f.name)
        if not m or m.group("job") in done_jobs:
            continue
        done_jobs.add(m.group("job"))
        run, model, pending = run_of(f, archive), None, None
        for line in f.read_text(errors="replace").splitlines():
            if LOAD_RE.search(line):                     # a new model is being loaded
                model, pending = None, None
            elif mm := FILESIZE_RE.match(line):
                pending = {"file_size_gb": round(float(mm.group(1)) * 1.073741824, 1),
                           "bits_per_weight": float(mm.group(2))}
            elif mm := TEMPLATE_RE.search(line):         # the served name, e.g. med42:70b or gemma3:27b
                model = mm.group(1)
                if pending:
                    sizes[model] = pending
            elif (mm := EVAL_RE.search(line)) and model:
                ms, tok = float(mm.group(1)), int(mm.group(2))
                d = per_run_model.setdefault((run, model), {"tokens": [], "rate": []})
                d["tokens"].append(tok)
                if ms > 0:
                    d["rate"].append(tok / (ms / 1000))
    tokens = {f"{run} | {model}": {"tokens_per_request": summarize(v["tokens"]),
                                   "tokens_per_second_per_slot": summarize(v["rate"])}
              for (run, model), v in sorted(per_run_model.items())}

    batches: dict[str, dict] = {}
    seen = set()
    for f in sorted(archive.rglob("mimic-twin-step3*-*.out")):
        m = JOBLOG_RE.search(f.name)
        if not m or m.group("job") in seen:
            continue
        seen.add(m.group("job"))
        last = {}
        for line in f.read_text(errors="replace").splitlines():
            if mm := BATCH_RE.search(line):
                last[mm.group(1)] = int(mm.group(4))
        for cond, s in last.items():
            batches.setdefault(run_of(f, archive), {}).setdefault(cond, []).append(s)

    reps = {}
    for panel, runs in REPLICATIONS.items():
        tok, sec = [], []
        for run in runs.values():
            for key, v in tokens.items():
                if key == f"{run} | {PRIMARY}":
                    tok.append(v["tokens_per_request"].get("median"))
            for cond in LLM_CONDITIONS:
                sec += batches.get(run, {}).get(cond, [])
        tok = [t for t in tok if t]
        reps[panel] = {"replications": runs,
                       "primary_model_tokens_per_request_median_by_replication": tok,
                       "primary_model_seconds_per_batch": summarize([float(s) for s in sec])}
    body = {"replications": reps, "model_files": sizes, "by_run_and_model": tokens,
            "seconds_per_batch_by_run": {r: {c: summarize([float(x) for x in v]) for c, v in sorted(cs.items())}
                                         for r, cs in sorted(batches.items())},
            "note": "tokens_per_request counts every request (forecasts, tuning and critic calls); the forecast "
                    "requests dominate. GB = 10^9 bytes (Ollama reports GiB)."}
    write("throughput", body)
    return body


# ------------------------------------------------------------------ clinical: Table 6
CLIN_VARS = ["heart_rate", "resp_rate", "spo2", "map", "lactate"]
CLIN_CONDS = ["full_pipeline", "single_model_llm", "lstm"]


def clinical(archive: Path) -> dict:
    """Mean absolute error in clinical units of the pipeline, the single model and the LSTM on the
    five-variable panel: mean over L1-L3 of each replication's all_conditions_summary.csv (results_tuned/).
    L1's LSTM comes from its retrain run (tri_lean_exp3.4_lstm)."""
    def table(run):
        files = sorted((archive / run).rglob("results_tuned/all_conditions_summary.csv"))
        if not files:
            raise SystemExit(f"clinical: no results_tuned/all_conditions_summary.csv under {archive / run}")
        with open(files[0]) as fh:
            return [r for r in csv.DictReader(fh) if not r["llm_model"] or r["condition"] in LLM_CONDITIONS]

    out = {c: {v: [] for v in CLIN_VARS + ["smape"]} for c in CLIN_CONDS}
    for rep, run in REPLICATIONS["five"].items():
        rows = table(run)
        if rep == "L1":
            lstm_rows = table("tri_lean_exp3.4_lstm")
            rows = [r for r in rows if r["condition"] != "lstm"] + [r for r in lstm_rows if r["condition"] == "lstm"]
        for c in CLIN_CONDS:
            sel = [r for r in rows if r["condition"] == c and r["variable"] in CLIN_VARS]
            for r in sel:
                out[c][r["variable"]].append(float(r["mae"]))
    mae = {c: {v: round(st.mean(x), 2) for v, x in d.items() if x} for c, d in out.items()}
    body = {"mae_mean_of_L1_L3": mae, "units": {"heart_rate": "beats/min", "resp_rate": "breaths/min", "spo2": "%",
                                                "map": "mmHg", "lactate": "mmol/L"},
            "note": "sMAPE differences of Table 6 are the pooled differences of Table 5 (planning step)."}
    write("clinical_units", body)
    return body


# ------------------------------------------------------------------ planning: Eqs. (1)-(5), Tables 4-5
Z = {0.975: 1.959964, 0.8: 0.841621}
WILCOXON = 1.05            # 1 / asymptotic relative efficiency of the signed-rank test (3/pi)


def phi(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def tokens_eq1(V: float, H: float = 24, a: float = 150, b: float = 140) -> float:
    return a + b * V * H / 24


def gpu_hours_eq3(K: int, N: int, V: float, R: float, gamma: float = 1.1, H: float = 24) -> float:
    return gamma * K * N * tokens_eq1(V, H) / (3600 * R)


def n_eq4(delta: float, sd: float, power: float = 0.8) -> float:
    return WILCOXON * ((Z[0.975] + Z[power]) * sd / delta) ** 2


def power_eq4(delta: float, sd: float, n: int) -> float:
    return phi(abs(delta) * math.sqrt(n / WILCOXON) / sd - Z[0.975])


def sd_from_ci(ci: list[float], n: int) -> float:
    return (ci[1] - ci[0]) / 2 / 1.96 * math.sqrt(n)


COMPARISONS = [("Pipeline vs single model, 5 var.", "five", "full_pipeline_vs_single_model_llm"),
               ("Similarity ablation, 5 var.", "five", "full_pipeline_vs_full_pipeline_no_similarity"),
               ("Pipeline vs LSTM, 5 var.", "five", "full_pipeline_vs_lstm"),
               ("Pipeline vs single model, 19 var.", "nineteen", "full_pipeline_vs_single_model_llm")]


def planning(pooled: dict[str, Path], gpu: dict | None, thr: dict | None) -> dict:
    """Constants of Eqs. (1)-(3) and their check against the measured GPU-hours (Table 4, Figure 1A), and the
    paired standard deviations, sample sizes and power of Eqs. (4)-(5) against the observed significance
    (Table 5, Figure 1B). sigma_d = (half-width of the pooled 95% bootstrap CI / 1.96) x sqrt(n)."""
    data = {p: json.loads(Path(f).read_text()) for p, f in pooled.items()}
    t5 = []
    for label, panel, comp in COMPARISONS:
        c = next(x for x in data[panel]["comparisons"] if x["comparison"] == comp)
        n = c["pooled"]["n"]
        delta = abs(c["pooled"]["mean_diff"])
        sd = sd_from_ci(c["pooled"]["mean_diff_ci95"], n)
        per = [v["all"] for v in c["per_sample"].values()]
        t5.append({"comparison": label, "pooled_file_comparison": comp, "delta": round(delta, 4),
                   "sigma_d": round(sd, 4), "n_80": round(n_eq4(delta, sd)),
                   "power_450": round(power_eq4(delta, sd, 450), 2),
                   "significant_replications": sum(p["wilcoxon_pvalue"] < 0.05 for p in per),
                   "replication_p": [float(f"{p['wilcoxon_pvalue']:.2g}") for p in per],
                   "power_pooled": round(power_eq4(delta, sd, n), 2), "n_pooled": n,
                   "pooled_p": float(f"{c['pooled']['wilcoxon_pvalue']:.2g}")})
    sds = [r["sigma_d"] for r in t5 if r["comparison"] != "Pipeline vs single model, 19 var."]
    tuning = {"n_t": 128, "sigma_d_range": [0.012, 0.014],
              "delta_min_eq5": [round(2 * s / math.sqrt(128), 4) for s in (0.012, 0.014)],
              "sigma_d_five_variable_comparisons": sds}

    t4 = []
    for panel, V, K, R in (("Five variables", 5, 6, 118), ("Nineteen variables", 19, 5, 105)):
        t4.append({"panel": panel, "K": K, "tau": round(tokens_eq1(V)), "R": R, "N": 772,
                   "core_term": round(gpu_hours_eq3(K, 772, V, R, gamma=1.0), 1),
                   "predicted": round(gpu_hours_eq3(K, 772, V, R), 1)})
    if gpu:
        rows = {r["row"]: r for r in gpu["table3"]}
        meas = {"Five variables": [rows[f"Five-variable replication {i}"] for i in (2, 3)],
                "Nineteen variables": [rows[f"Nineteen-variable replication {i}"] for i in (1, 2, 3)]}
        for r in t4:
            r["measured_calibration_plus_test"] = [round(x["calibration"] + x["test"], 1) for x in meas[r["panel"]]]
    memory = {f"{P}B": round(P * beta / 8, 1) for P, beta in ((27, 4.8), (32, 8.5), (70, 4.8))}
    body = {"eq1_tokens": {"a": 150, "b": 140, "tau_V5": tokens_eq1(5), "tau_V19": tokens_eq1(19)},
            "eq2_weight_memory_gb": memory, "table4": t4, "table5": t5, "eq5_tuning": tuning,
            "constants_note": "a and b from the mean tokens per forecast on the two panels, R from the time per "
                              "batch, gamma = measured GPU-hours / core term of Eq. (3); see throughput.json "
                              "and gpu_hours.json for the measurements."}
    if thr:
        body["measured"] = {"tokens_and_batches": thr["replications"], "model_files": thr["model_files"]}
    write("planning", body)
    print("\nTable 5")
    for r in t5:
        print(f"  {r['comparison']:<36} d={r['delta']:.4f} sd={r['sigma_d']:.3f} n80={r['n_80']:>4} "
              f"pow450={r['power_450']:.2f} sig={r['significant_replications']}/3 pow1350={r['power_pooled']:.2f} "
              f"p={r['pooled_p']}")
    print("Table 4")
    for r in t4:
        print(f"  {r}")
    return body


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["jobs", "throughput", "clinical", "planning", "all"])
    ap.add_argument("--archive", type=Path, help="folder with one sub-folder per run (logs and work)")
    ap.add_argument("--pooled-five", type=Path, help="pooled comparisons of L1-L3 (src/pool_runs.py output)")
    ap.add_argument("--pooled-nineteen", type=Path, help="pooled comparisons of F1-F3 (src/pool_runs.py output)")
    a = ap.parse_args()
    if a.what in ("jobs", "throughput", "clinical", "all") and not a.archive:
        ap.error(f"{a.what} needs --archive")
    if a.what in ("planning", "all") and not (a.pooled_five and a.pooled_nineteen):
        ap.error(f"{a.what} needs --pooled-five and --pooled-nineteen")
    gpu = thr = None
    if a.what in ("jobs", "all"):
        gpu = jobs(a.archive)
    if a.what in ("throughput", "all"):
        thr = throughput(a.archive)
    if a.what in ("clinical", "all"):
        clinical(a.archive)
    if a.what in ("planning", "all"):
        if gpu is None and (OUT / "gpu_hours.json").exists():
            gpu = json.loads((OUT / "gpu_hours.json").read_text())
        if thr is None and (OUT / "throughput.json").exists():
            thr = json.loads((OUT / "throughput.json").read_text())
        planning({"five": a.pooled_five, "nineteen": a.pooled_nineteen}, gpu, thr)


if __name__ == "__main__":
    main()
