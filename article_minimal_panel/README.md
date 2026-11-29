# article_minimal_panel/

How to reproduce the results of the article comparing a **minimal five-variable panel** (heart rate,
respiratory rate, SpO2, mean arterial pressure, lactate) with an **extended nineteen-variable panel**
(the five plus systolic and diastolic pressure, temperature and eleven laboratory values) for 24-hour
forecasts of ICU physiology (Journal of Critical Care submission).

The article reports three things, and this folder reproduces each of them:

1. **Availability:** how many eligible ICU stays each panel covers, and how often lactate is measured.
2. **Same-patient comparison:** every method run once with five and once with nineteen input variables
   on the same 450 test patients, scored on the five shared variables (Table 2, Figure 1A).
3. **Computing cost:** generated tokens per forecast, time per batch of 32 patients and GPU-hours per
   replication (Section 3.3, Figure 1B).

Table 1 describes the test sets of six independent replications (three per panel).

The experiment itself is the code at the root of this repository: `src/`, `config/` and `jobs/`. The
[top-level README](../README.md) explains how to set it up and run it. This folder adds only the
analyses that turn the experiment's outputs into the article's numbers. Every script here writes
aggregates only: no stay identifiers and no per-patient values.

| File | What it does |
|---|---|
| `panel_analyses.py` | The analyses: `availability`, `testsets`, `paired`, `cost` (and `all` = the first three) |
| `panel_analyses.sh` | The same as a Slurm job, ending with a check that the output holds no stay identifiers |
| `make_figure.py` | Draws Figure 1 |

---

## 1. What you need

- **Data access.** MIMIC-IV version 3.1 from PhysioNet (https://doi.org/10.13026/kpb9-mt58). You need
  credentialed access, the CITI training and a signed data use agreement. The data cannot be shared with
  or by the authors.
- **Approval for both panels.** The nineteen-variable panel is a larger extraction than the five-variable
  one. Make sure your approval covers it; see "Before you start" in the top-level README.
- **Compute.** A Slurm cluster with NVIDIA H100 80 GB GPUs; the runs used Digital Research Alliance of
  Canada clusters (Fir, Nibi, Rorqual, Trillium). Steps 1–2 need a CPU node with about 192 GB of
  memory. In total, the eight runs below take roughly 250 GPU-hours, most of them for the nineteen-variable runs.
- **Language model.** `hf.co/mradermacher/Llama3-Med42-70B-GGUF:Q4_K_M` (about 42.5 GB), served
  locally by Ollama; nothing is sent to an external service. Some conditions also use
  `llama3:70b-instruct-q4_K_M`.
  Section 4 of the top-level README downloads the models, including on clusters without internet.
- **Software.** The experiment's environment (top-level README, sections 1–2, which create `.venv` from
  `requirements.txt`). `make_figure.py` also needs matplotlib: `pip install matplotlib` in that
  environment.

Use the repository at the commit cited in the article. Configurations changed between runs, and each
run's config file records the settings it used.

## 2. Run the experiment (eight runs)

Run each one with `jobs/run_all.sh` from the repository base, on a login node (top-level README,
section 6). Each run goes through resolve → extract → tune → calibrate → run → evaluate, and
`--run-name` sets the folder its results go in. Use the run names below so that the analyses find them
(or change the names in `../article_orchestration/kuo1_analyses.py`; see section 3).

| Run name | Role in the article | Config | Cohort seed | Scope |
|---|---|---|---|---|
| `tri_lean_exp3.4` | Five-variable replication L1 (Table 1) | `config/config_alliance_lean.yaml` | 42 | lean |
| `tri_lean_exp4` | Five-variable replication L2 (Table 1) | `config/config_alliance_lean_exp4.yaml` | 43 | lean |
| `ror_lean_exp5` | Five-variable replication L3 (Table 1) | `config/config_alliance_lean_exp5.yaml` | 44 | lean |
| `nibi_full_oct13` | Nineteen-variable replication F1 (Table 1) | `config/config_alliance_full_v3_s43.yaml` | 43 | full |
| `ror_full_oct13` | Nineteen-variable replication F2 (Table 1) | `config/config_alliance_full_v3_s44.yaml` | 44 | full |
| `tri_full_oct13` | Nineteen-variable replication F3 (Table 1) | `config/config_alliance_full_v3_s45.yaml` | 45 | full |
| `fir_full_v2` | Nineteen inputs, same-patient comparison (Table 2): the nineteen-variable tuning run | `config/config_alliance_full.yaml` | 42 | full |
| `ror_lean_fullcohort` | Five inputs on exactly `fir_full_v2`'s patients and split (Table 2) | `config/config_alliance_lean_fullcohort.yaml` | 42 (cohort copied) | lean |

Examples:

```bash
cd "$DT_REPO"
bash jobs/run_all.sh lean --config config/config_alliance_lean_exp4.yaml --run-name tri_lean_exp4 --unattended
bash jobs/run_all.sh full --config config/config_alliance_full_v3_s43.yaml --run-name nibi_full_oct13 --unattended
bash jobs/run_all.sh full --config config/config_alliance_full.yaml --run-name fir_full_v2
```

### The same-patient pair: `fir_full_v2` first, then `ror_lean_fullcohort`

`ror_lean_fullcohort` must forecast the same stays, with the same split, as `fir_full_v2`. It reuses
`fir_full_v2`'s cohort instead of drawing its own, and its prompt settings are fixed to the ones
`fir_full_v2` chose in tuning (written in the config; its `tuning_grid` is `tuning_grid_none.yaml`).
Run `fir_full_v2` to completion first. Then, **before** starting `ror_lean_fullcohort`, put four files in
its work folder (`$DT_RESULTS_DIR/mimic-iv-twin-work/ror_lean_fullcohort/`). The driver then skips
resolve and extract:

```bash
FIR=$DT_RESULTS_DIR/mimic-iv-twin-work-full/fir_full_v2
FC=$DT_RESULTS_DIR/mimic-iv-twin-work/ror_lean_fullcohort
mkdir -p "$FC/cache"
cp "$FIR/cohort.parquet" "$FC/"
cp "$FIR/cache/vasopressor_events_48h.parquet" "$FC/cache/"
cp "$DT_RESULTS_DIR/mimic-iv-twin-work/tri_lean_exp3.4/cache/item_mapping.json" "$FC/cache/"  # any lean run's mapping
python - "$FIR/panel_long.parquet" "$FC/panel_long.parquet" <<'PY'
import sys, pandas as pd
five = ["heart_rate", "resp_rate", "spo2", "map", "lactate"]      # defined identically in both configs
p = pd.read_parquet(sys.argv[1]); p[p["variable"].isin(five)].to_parquet(sys.argv[2], index=False)
PY
bash jobs/run_all.sh lean --config config/config_alliance_lean_fullcohort.yaml --run-name ror_lean_fullcohort
```

The header of `config/config_alliance_lean_fullcohort.yaml` describes the same procedure. These files
contain patient-level data, so keep them where your data use agreement allows.

### Notes on the runs

- The nineteen-variable replications (`config_alliance_full_v3_s4*.yaml`) have no tuning stage of their
  own. They use `fir_full_v2`'s tuned prompt settings, fixed in the config.
- The lean replications and `fir_full_v2` tune on 128 validation patients. All runs fit post-processing
  (level anchoring and damping) and interval factors on their own calibration patients, and score the
  test patients once.
- Keep each run's Slurm `.out` files, which the cost analysis reads. The driver writes them to
  `$DT_LOGS_ROOT/<run>/`, and `jobs/pack_run.sh` packs them.

## 3. Lay out the run archive

The analyses read the runs from one archive folder, laid out as `<archive>/<run>/<cluster>/work/`, where
`work/` is the run's work folder (the one holding `cohort.parquet` and `results_tuned/`). Pack each run on
the cluster where it ran with `jobs/pack_run.sh <run>`, then unpack it:

```bash
ARCH=$SCRATCH/output                      # becomes KUO1_ARCHIVE
unpack() {  # unpack <run> <cluster> <tar>
    mkdir -p "$ARCH/$1/$2" && tar -xf "$3" -C "$ARCH/$1/$2"
    mv "$ARCH/$1/$2"/mimic-iv-twin-work* "$ARCH/$1/$2/work"
}
unpack tri_lean_exp3.4     trillium tri_lean_exp3.4_results.tar
unpack tri_lean_exp4       trillium tri_lean_exp4_results.tar
unpack ror_lean_exp5       rorqual  ror_lean_exp5_results.tar
unpack nibi_full_oct13     nibi     nibi_full_oct13_results.tar
unpack ror_full_oct13      nibi     ror_full_oct13_results.tar
unpack tri_full_oct13      nibi     tri_full_oct13_results.tar
unpack fir_full_v2         fir      fir_full_v2_results.tar
unpack ror_lean_fullcohort rorqual  ror_lean_fullcohort_results.tar
```

The `<run>/<cluster>` paths are the ones in `../article_orchestration/kuo1_analyses.py` (`RUNDIR`,
`LABELS`, `FIR_RUN`, `FULLCOHORT_RUN`); the three nineteen-variable replications were archived under
`nibi`. If you use other names, change them there. Each tar also contains the run's `logs/`, which the
cost analysis reads.

## 4. Run the analyses

On the cluster, from the repository base. The job needs the experiment's environment and profile, as
the experiment's jobs do.

```bash
export KUO1_ARCHIVE=$SCRATCH/output              # the archive of section 3 (read only)
export PANEL_OUT=$SCRATCH/panel_analyses/out     # where the aggregates are written
bash jobs/submit.sh article_minimal_panel/panel_analyses.sh all
```

`all` runs `availability`, `testsets` and `paired`, then draws the figure into `$PANEL_OUT`. It ends with
a check that the output contains no 8-digit integers (stay identifiers) and that nothing in the archive
was written.

- **`availability`** repeats the experiment's step 2 over **every** eligible stay, keeping all of them
  instead of a 3,000-stay sample. It does this for one five-variable config and one nineteen-variable
  config (`--lean-config`, `--full-config`; defaults `config_alliance_lean.yaml` and
  `config_alliance_full_v3_s43.yaml`). It needs MIMIC-IV, the item mapping
  (`cache/item_mapping.json`, from step 1) and the raw panel caches that step 2 writes, at the paths in
  those configs. Point the configs at a run whose cache exists, or let it build the caches, which takes
  one step-2 extraction. That is why the job asks for step 2's memory (192 GB, 12 CPUs). The job log
  also prints the coverage-rule line of step 2: how many stays pass the vital-sign criterion and how many
  have every laboratory value.
- **`testsets`** and **`paired`** read only the archive: a few GB of memory and minutes of CPU. To run
  them alone:
  `bash jobs/submit.sh --mem=16G --time=0:30:00 article_minimal_panel/panel_analyses.sh paired`
- **`cost`** reads Slurm `.out` files and Slurm accounting. Give one or more `panel:folder` pairs, for
  example:

  ```bash
  python article_minimal_panel/panel_analyses.py cost --logs \
      five:$KUO1_ARCHIVE/tri_lean_exp4/trillium/logs five:$KUO1_ARCHIVE/ror_lean_exp5/rorqual/logs \
      nineteen:$KUO1_ARCHIVE/ror_full_oct13/nibi/logs nineteen:$KUO1_ARCHIVE/tri_full_oct13/nibi/logs
  ```

  Run it on the cluster where the jobs ran, because `sacct` only knows that cluster's jobs. Jobs older
  than the cluster's accounting retention are counted in `jobs_without_accounting`.
- **Tokens per forecast** are not in the run logs. Measure them with the experiment's output probe, which
  sends the forecasting prompt one request at a time and records the tokens generated per forecast. Run
  it once per panel, with each panel's tuned config:

  ```bash
  bash jobs/submit.sh --time=3:00:00 jobs/probe_output.sh tuned_configs/tri_lean_exp4/<tuned config>.yaml default --n-patients 16
  bash jobs/submit.sh --time=3:00:00 jobs/probe_output.sh tuned_configs/ror_full_oct13/<tuned config>.yaml default --n-patients 16
  ```

  Read the `schema` row of the summary table at the end of the job's `.out` (tokens, median and maximum).
  Its full output file (`probe_output/probe-<job>.jsonl`) contains model text derived from patients'
  data: keep it with the other patient-level files.

Outputs, in `$PANEL_OUT`: `panel_availability.json`, `panel_testsets.json`, `panel_paired.json`,
`panel_cost.json` and `fig1_panels.png`.

## 5. Where each number of the article comes from

The "Article" column gives the value from the authors' runs. Section 6 explains how closely a rerun
should match it.

| Article | Value | Output: key |
|---|---|---|
| Stays meeting age, first-stay and length criteria | 36,132 | `panel_availability.json`: `five.stays_age_first_stay_length` |
| Eligible, five-variable panel | 35,390 (97.9%) | `five.eligible`, `five.eligible_pct` |
| Eligible, nineteen-variable panel | 11,833 (32.7%) | `nineteen.eligible`, `nineteen.eligible_pct` |
| Vital signs recorded, share of hours (48 h) | 93–96% | `five.share_of_hours_observed` (four vital signs) |
| Lactate: stays with at least one value in 48 h; share of hours | about 69%; about 6% | `five.stays_with_any_lactate_48h_pct`; `five.share_of_hours_observed.lactate` |
| Table 1: test patients | 1,350 per panel | `panel_testsets.json`: `<panel>.test_patients` |
| Table 1: age, mean (SD) | 64.4 (16.6); 62.7 (16.6) | `<panel>.age_mean`, `age_sd` |
| Table 1: ICU length of stay, h, median (IQR) | 93 (65–155); 119 (72–218) | `<panel>.los_hours_median`, `los_hours_iqr` |
| Table 1: started a vasopressor in the forecast horizon | 378 (28.0%); 512 (37.9%) | `<panel>.vasopressor_start`, `vasopressor_start_pct` |
| Table 1: forecast-horizon cells observed | 81%; 49% | `<panel>.per_replication.<L1..F3>.observed_horizon_cells` |
| Table 1: lactate observed, share of horizon hours | 8–10%; 17–21% | `<panel>.per_replication.<L1..F3>.lactate_observed_share_of_hours` |
| Same 450 patients: age, vasopressor share | 62.4 (16.4); 41% | `panel_paired.json`: `population` |
| Table 2: sMAPE with five / nineteen inputs, Wilcoxon p | e.g. pipeline 0.1126 / 0.1124, p = 0.86 | `five_minus_nineteen.<method>`: `five_mean`, `nineteen_mean`, `wilcoxon_p` |
| Pipeline difference, 95% bootstrap CI; share of patients better with five | +0.0002 (−0.0008 to 0.0013); 49% | `five_minus_nineteen.full_pipeline`: `mean`, `ci95`, `share_a_better` |
| CI as a share of the pipeline's error ("about 1.2%") | 0.0013 / 0.1124 | `ci95` divided by `mean_b` |
| Figure 1A: MAE of each core variable, pipeline | e.g. heart rate 9.40 vs 9.39 beats/min | `mae_core.<variable>.five`, `.nineteen` |
| Five-input pipeline vs single model, trees, recent mean, LSTM (p) | 9 × 10⁻⁴, 1 × 10⁻⁴, 6 × 10⁻¹¹, 0.07 | `five_input_pipeline_minus.<method>.wilcoxon_p` |
| Seconds per batch of 32 (Med42 conditions) | about 230 vs 850 | `panel_cost.json`: `<panel>.<run>.seconds_per_batch.<condition>` |
| GPU-hours per replication | 12–16 vs 29–33 | `<panel>.<run>.gpu_hours` |
| Tokens per patient forecast | about 750–950 vs 2,800 | `jobs/probe_output.sh` summary (section 4) |
| Figure 1 | | `make_figure.py`: draws the article's values, which are written in the script; check them against the outputs above |

Methods in Table 2 are `naive`, `gbm`, `lstm`, `single_model_llm` and `full_pipeline`. All values are of
forecasts after post-processing. sMAPE is averaged over each patient's observed forecast hours and core
variables, then over patients. MAE is pooled over all observed cells. The bootstrap uses 2,000
patient-level resamples with seed 42. These are the scoring helpers of `../article_orchestration/`
(`kuo1_analyses.py`, `kuo_analyses.py`), so the numbers are computed the same way as in the companion
analyses.

## 6. How closely a rerun will match

- **From the same run outputs**, the analyses are deterministic and reproduce the article's values
  exactly. They only read saved forecasts and cohort files, and the bootstrap seed is fixed.
- **`availability`** depends only on MIMIC-IV 3.1 and the eligibility code. It should give the same counts
  on any copy of the data.
- **A rerun of the experiment** will be close but not identical:
  - The language models sample at temperature 0.2, so the LLM forecasts vary from run to run.
  - Cohort sampling changed on 2026-10-10 (`docs/evaluation.md`, section 7). Since then, eligible stays
    are sorted before the seeded 3,000-stay draw. Runs extracted earlier, including `tri_lean_exp3.4`,
    drew a cohort that the same seed no longer draws, so their Table 1 rows describe a slightly
    different sample.
  - What should hold in a rerun is the article's finding: on the same patients, every method gives about
    the same core-variable error with five as with nineteen inputs.
- **LSTM.** The LSTM in Table 2 is the network as originally specified: it predicts absolute levels. With
  sparse laboratory values it was worse with nineteen inputs. A variant that predicts change from the
  last measurement (`src/lstm_variants.py`) was adopted later and was not run on these patients.

## 7. Data governance

Patient-level files (the runs' work folders, the panel caches, `probe_output` files and the tars of
`jobs/pack_run.sh`) stay where the MIMIC-IV data use agreement allows, on the cluster's project storage.
Only the aggregate JSON files and the figure in `$PANEL_OUT` may leave it. `panel_analyses.sh` checks
them before you copy them.
