# article_llm_planning/

How to reproduce the results of the article on **planning retrospective clinical forecasting studies with
locally hosted large language models** (model choice, compute budget and sample size; *Computer Methods and
Programs in Biomedicine* submission).

The article derives simple planning relations and checks them against the experiment's measured costs and
its pattern of significant results:

- Eq. (1) tokens per forecast, τ(V, H) ≈ a + b·V·H/24
- Eq. (2) weight memory, M ≈ Pβ/8 GB
- Eq. (3) GPU-hours ≈ γKNτ/(3600R)
- Eq. (4) test patients for a paired comparison, with the 1.05 Wilcoxon factor
- Eq. (5) tuning resolution, Δmin ≈ 2σd/√nt

The experiment itself is the code at the root of this repository (`src/`, `config/`, `jobs/`); the
[top-level README](../README.md) explains how to set it up and run it, and
[`docs/runtime_estimates.md`](../docs/runtime_estimates.md) records the throughput measurements made while
it ran. This folder adds only the analyses that turn the experiment's logs and outputs into the article's
numbers. Every script here writes aggregates only: no stay identifiers and no per-patient values.

| File | What it does |
|---|---|
| `planning_analyses.py` | The analyses: `jobs`, `throughput`, `clinical`, `planning` (and `all`) |
| `make_figure.py` | Draws Figure 1 from the analyses' output |
| `out/` | The outputs of the analyses for the article's runs, for comparison with your own |

| Article item | Step | Output |
|---|---|---|
| Table 2 (tokens per forecast, time per batch, generation per request slot, model memory) | `throughput` | `throughput.json` |
| Table 3 (GPU-hours by run and step), Section 3.1 total | `jobs` | `gpu_jobs.tsv`, `gpu_hours.json` |
| Section 3.2 and Table 4 (Eqs. 1–3 against the measured GPU-hours) | `planning` | `planning.json` (`table4`, `eq1_tokens`, `eq2_weight_memory_gb`) |
| Section 3.4 and Table 5 (σd, test-set sizes, power, observed significance), Eq. (5) | `planning` | `planning.json` (`table5`, `eq5_tuning`) |
| Table 6 (differences in clinical units) | `clinical` | `clinical_units.json` |
| Figure 1 | `make_figure.py` | `fig1_planning.png` |

The six models' accuracies summarized in Section 3.3 come from the companion analyses in
[`../article_orchestration/`](../article_orchestration/README.md).

---

## 1. What you need

- **Data access, approvals and compute:** as in the top-level README ("Before you start"). The runs used
  one NVIDIA H100 80 GB GPU per job on Digital Research Alliance of Canada clusters.
- **Models:** the six models of Table 1, served locally by Ollama (top-level README, section 4):
  `med42:70b` (Llama3-Med42-70B, primary), `llama3:70b-instruct-q4_K_M`, `gemma3:27b`, `medgemma:27b`,
  `qwen2.5:32b`, `baichuan-m2:32b`.
- **Software:** the experiment's environment (`requirements.txt`). `planning_analyses.py` uses only the
  Python standard library; `make_figure.py` also needs numpy and matplotlib.

Use the main branch of this repository. Configurations changed between runs, and each run's config file
records the settings it used.

## 2. Run the experiment

The cost analysis covers every GPU run of the experiment (Table 3). Run each with `jobs/run_all.sh` from the
repository base (top-level README, section 6), using the run names below so that the analyses find them
(the names are listed in `TABLE3_ROWS` and `REPLICATIONS` in `planning_analyses.py`).

| Run name | Role in the article | Config |
|---|---|---|
| `tri_lean_exp3.4` | Five-variable replication L1, with the six-model comparison (all six models on the first replication) | `config/config_alliance_lean.yaml` |
| `tri_lean_exp3.4_lstm` | L1's LSTM retrained with the input representation of L2–L3 | `config/config_alliance_lean_exp3.4_lstm.yaml` |
| `tri_lean_exp4` | Five-variable replication L2 | `config/config_alliance_lean_exp4.yaml` |
| `ror_lean_exp5` | Five-variable replication L3 | `config/config_alliance_lean_exp5.yaml` |
| `fir_full_v2` | Nineteen-variable model comparison (six models) and tuning | `config/config_alliance_full.yaml` |
| `nibi_full_oct13`, `ror_full_oct13`, `tri_full_oct13` | Nineteen-variable replications F1–F3 | `config/config_alliance_full_v3_s43.yaml`, `_s44`, `_s45` |
| `ror_lean_rq2_exp1` | Supporting: critic run | `config/config_alliance_lean_rq2.yaml` |
| `ror_lean_t0` | Supporting: decoding run (temperature 0) | `config/config_alliance_lean_t0.yaml` |
| `ror_lean_fullcohort` | Supporting: five variables on the nineteen-variable cohort | `config/config_alliance_lean_fullcohort.yaml` (see `../article_minimal_panel/README.md`) |
| `_unnamed_lean`, `tri_lean_exp2` | Pilot, early runs and development run 1 | earlier versions of `config/config_alliance_lean.yaml` |

`jobs/critic_replay.sh` and `jobs/lstm_seeds.sh` give the remaining supporting jobs (critic replay, LSTM
seeds). The pilot and development runs are reported as measured; they used earlier settings while the
configuration was being developed (`docs/runtime_estimates.md`), so their costs are not expected to
reproduce exactly.

**Keep the logs.** The analyses read the Slurm `.out` file of every job (`$DT_LOGS_ROOT/<run>/`) and the
Ollama server log each job writes (`ollama-<job>.log`). `jobs/pack_run.sh <run>` packs both with the run's
results. On clusters where the job scripts can call Slurm accounting, the `.out` file ends with an
`sacct -j` block, which the analysis prefers to the start and finish lines.

## 3. Lay out the run archive and pool the replications

Unpack every run into one archive folder, one sub-folder per run name (the layout of
`../article_minimal_panel/README.md`, section 3): `<archive>/<run>/<cluster>/logs/` and
`<archive>/<run>/<cluster>/work/`. The scripts search each run folder recursively and count a job only once
if its log was copied to several clusters.

The pooled comparisons of Table 5 need the per-patient results, so run this step on the cluster, where the
data are allowed to be:

```bash
python src/pool_runs.py config/pooled_lean.yaml    --root <dir> --json <dir>/pooled_lean.json
python src/pool_runs.py config/pooled_full_v3.yaml --root <dir> --json <dir>/pooled_full_v3.json
```

(`<dir>` as described in the header of each YAML file.) The two JSON files hold aggregates only.

## 4. Run the analyses

```bash
cd article_llm_planning
export PLANNING_OUT=$SCRATCH/planning_out          # default: ./out
python planning_analyses.py all --archive <archive> \
    --pooled-five <dir>/pooled_lean.json --pooled-nineteen <dir>/pooled_full_v3.json
python make_figure.py
```

Each step can also be run on its own (`jobs`, `throughput`, `clinical`, `planning`); `planning` reads
`gpu_hours.json` and `throughput.json` from `$PLANNING_OUT` if they exist. The steps read only logs, summary
tables and pooled JSON files, so they run in a few minutes without a GPU.

## 5. How the numbers are measured

- **GPU-hours** (`jobs`): elapsed time of every tuning (`step3b-tune`), calibration (`step3c-calibrate`) and
  test (`step3-experiment`) job, plus critic-replay and LSTM-seed jobs, one GPU each. The elapsed time is
  taken from the `sacct` block in the job's `.out` file where there is one, otherwise from the job's
  logged start and finish lines, otherwise from its start line and last timestamped line (jobs stopped at
  the 8-hour limit). Resolve, extract and evaluate run on CPUs in minutes and are not counted. Runs that
  appear in the archive but not in Table 3 are listed under `not_in_table3`.
- **Tokens and generation rate** (`throughput`): Ollama's per-request `print_timing` lines give the tokens
  generated and the generation time of every request, grouped by run and by the model being served. The
  median over a run is dominated by the forecast requests; tuning and critic requests are included.
- **Time per batch** (`throughput`): the last `batch i/n done (Ns/batch)` line of each language-model
  condition in each job, which is the running mean of the batches that job computed.
- **Model memory** (`throughput`): the file size and bits per weight that Ollama reports when it loads
  each model (GiB converted to GB).
- **σd** (`planning`): the standard deviation of the per-patient paired differences, recovered from the
  pooled 95% bootstrap confidence interval as (half-width / 1.96) × √n, with n = 1,350. Eq. (4) then
  gives the test patients for 80% power and the power for one replication (450) and for the pooled
  replications.
- **Clinical units** (`clinical`): mean absolute error per variable from each five-variable replication's
  `results_tuned/all_conditions_summary.csv`, averaged over L1–L3 (L1's LSTM from `tri_lean_exp3.4_lstm`).
