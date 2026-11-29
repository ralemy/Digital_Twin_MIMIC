# article_orchestration/

Code and configuration for the analyses that the article on multi-agent orchestration for ICU
vital-sign forecasting (JAMIA submission) adds to the experiment in this repository. These are the
analyses added at revision: the reproduction checks, the analyses of the review, the pipeline without
its critic (R1) and the deep forecasting baselines (R2: N-BEATS, PatchTST, TiDE and TFT).

The experiment itself (the cohort, the agents, the baselines, tuning, calibration and the run of every
condition in three replications) is the code at the root of this repository (`src/`, `config/`,
`jobs/`). The top-level [README](../README.md) explains how to run it.

This folder holds code and configuration only. Patient-level data are not in the repository.
MIMIC-IV 3.1 is available to credentialed researchers through PhysioNet under its data use agreement.

## What reproduces what

| Article | How | Code |
|---|---|---|
| Five-variable panel, replications 1–3 (L1–L3, seeds 42–44) | The experiment | `config/config_alliance_lean.yaml` (with `config_alliance_lean_exp3.4_lstm.yaml` for the L1 LSTM), `config_alliance_lean_exp4.yaml`, `config_alliance_lean_exp5.yaml` |
| Nineteen-variable panel (F1–F3, seeds 43–45) | The experiment | `config/config_alliance_full_v3_s43.yaml`, `_s44.yaml`, `_s45.yaml` |
| Pooled comparisons (Table 2, Figure 2) | `src/pool_runs.py` | `config/pooled_lean.yaml`, `pooled_lean_rescored.yaml`, `pooled_full_v3.yaml`, `pooled_full_v3_rescored.yaml` |
| Pipeline without its critic in replication 3 (R1) | `r1/r1_job.sh` | `r1/config_alliance_lean_exp5_tuned_r1.yaml` |
| Analyses added at review (raw forecasts, thresholds, subgroups, R1 report) | `kuo1_analyses.sh` | `kuo1_analyses.py` (with the helpers in `kuo_analyses.py`) |
| Deep forecasting baselines (R2), five seeds, tuning and calibration | `r2/` (below) | `r2/config_r2.yaml` |
| Figures | `results_figures.py` | |

## Locations

The scripts were run on Alliance Canada clusters with Slurm. Every location is set by an environment
variable; the defaults are below. Set `--account` in each job script (`def-CHANGEME`) to your own
allocation.

| Variable | Default | What it is |
|---|---|---|
| `DT_REPO`, `EXP1_DIR` | this repository (`$HOME/Digital_Twin_MIMIC` in job scripts) | Experiment code (`src/`) and its `.venv` |
| `KUO1_ARCHIVE` | `$SCRATCH/output` | Run archive: one folder per run, `<run>/<cluster>/work/results_tuned` (read only) |
| `KUO1_HERE` | `$SCRATCH/kuo1_analyses` | Working folder of the review analyses: `out/` and `reference/` |
| `KUO1_R1_DIR` | `$SCRATCH/kuo1_r1` | Working folder of R1 |
| `R2_DATA`, `R2_OUT`, `R2_BASE` | `$SCRATCH/kuo1_r2/...` | R2 inputs, outputs and scoring folder |

The run-folder names (`tri_lean_exp3.4`, `tri_lean_exp4`, `ror_lean_exp5`, `tri_lean_exp3.4_lstm`,
`nibi_full_oct13`, `ror_full_oct13`, `tri_full_oct13`) are set in `kuo1_analyses.py` (`RUNDIR`,
`LABELS`), `r2/config_r2.yaml` and `results_figures.py`. Change them there if your archive uses
other names.

## Steps

1. Run the experiment for the six replications (top-level README, sections 5 and 6), then pool them
   with `src/pool_runs.py` and the four `config/pooled_*.yaml` files. Copy the four `pooled_*.json`
   into `$KUO1_HERE/reference/`: the `check` stage compares its own results with them.
2. R1: `sbatch article_orchestration/r1/r1_job.sh dryrun`, then `... full` (one H100, Llama3-Med42-70B
   served by Ollama, as the experiment).
3. Review analyses: `sbatch article_orchestration/kuo1_analyses.sh all` (CPU). It runs `check` first and
   stops if a reproduction check fails.
4. R2, deep baselines:
   - export the inputs from the run archive, with checks and a dry run:
     `sbatch article_orchestration/r2/jobs/nibi_prep.sh five` (and `nineteen`);
   - install the R2 packages (`requirements-r2.txt`, Alliance wheelhouse), then generate and submit the
     job scripts: `python article_orchestration/r2/make_jobs.py timing`, then
     `python article_orchestration/r2/make_jobs.py run --models nbeats,patchtst,tide --time HH:MM:SS`
     and `--models tft`. A resubmitted run resumes from its saved evaluations;
   - score: `sbatch article_orchestration/r2/jobs/nibi_score.sh five` (and `nineteen`).
     `r2/jobs/fir_score.sh` does the same with every location set by environment variables.
5. Figures: `python article_orchestration/results_figures.py --prepare`, then without `--prepare`.

Every script writes aggregates only (no stay identifiers, no per-patient values).

## Notes

- Comments cite the analysis plans the work followed (`nibi_analysis_plan.md`, `r2_plan.md`) by
  section. The plans are not in the repository; the code is the complete specification.
- Commits: the experiment code is commit `864e8e1` of this repository, and this folder was added in
  `c2b7eab`; the article cites the commit that added these notes, which follows it. `864e8e1` has the experiment code of the private development
  history at the commit the first submission cited (`8c8ab14`), with only the dissertation chapter
  numbers in docstrings changed.
- `kuo1_analyses.py` and `kuo_analyses.py` record `EXPERIMENT_COMMIT = "bc02034"` in their outputs. That
  is the commit of the experiment's checkout on the cluster where the analyses ran, not a commit of this
  repository. It is kept so the outputs match the run records.
