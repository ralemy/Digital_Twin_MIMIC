# article_shadow_dt/

How to reproduce the results of the article on a **shadow digital twin** for detecting deterioration in
intensive care: *A Shadow Digital Twin for Intensive Care Deterioration: Development and External
Validation* (AJRCCM submission).

The article builds a data-driven twin in four layers and asks which layer carries the warning signal:

| Layer | What it is | Code |
|---|---|---|
| 1. Expected trajectory | Forecasters of 7 core vital signs/labs, 1–6 h ahead (last value, recent mean, GBM, stable-course GBM) | `mon/forecasters.py`, `mon/origins.py` |
| 2. Deviation | Conformal-scaled forecast residuals with a CUSUM, 4 forecasters × 4 leads | `mon/residuals.py`, `mon/run_nonllm.py` |
| 3. State risk | Supervised early-warning model (XGBoost + isotonic calibration) | `mon/run_nonllm.py` |
| 4. Reasoning | Med42-70B as a direct risk assessor, served locally by Ollama | `mon/llm_risk.py`, `mon/llm_pilot_eval.py` |

Comparators (NEWS2, MEWS, threshold and trend rules) are in `mon/comparators.py`. The twin is developed
in MIMIC-IV 3.1 and then run **frozen** ("shadow deployment") over eICU-CRD 2.0 and HiRID 1.1.1.

The base experiment (`src/`, `config/`, `jobs/` at the repository root) supplies the environment, the
MIMIC-IV download, the Ollama setup and the local LLM client; the [top-level README](../README.md)
explains how to set them up. This folder adds the study itself. Every script writes **aggregates only**
(counts below 11 suppressed); patient-level caches stay in the private work directories
(`$SCRATCH/mon-work*`, mode 700).

## Contents

| Path | What it is |
|---|---|
| `mon/` | The study package (30 modules): extraction, outcomes, forecasters, residual monitors, comparators, supervised EWS, evaluation, LLM pilot, eICU-CRD and HiRID mapping/validation, diagnostics, figure data, confidence intervals |
| `config/mon/` | `monitor.yaml` (evaluation settings), `items_mimic.yaml` / `items_eicu.yaml` / `items_hirid.yaml` (variable and outcome mappings), `llm_risk.yaml` / `llm_risk_v3.yaml` (LLM arms) |
| `jobs/mon/` | Slurm jobs (25), one per step below |
| `docs/summary.md` | Every step of the study, in order, with its analysis label and aggregate result; use it to check a reproduction |
| `figures/make_figures.py` | Draws the article's figures from the aggregate figure data |
| `install_into_repo.sh` | Copies `mon/`, `config/mon/` and `jobs/mon/` to the repository root, where the code expects them |

## 0. Install and set up

1. Set up the base experiment as in the [top-level README](../README.md) (profile, `jobs/setup_bash.sh`,
   virtual environment, MIMIC-IV 3.1 under `~/physionet.org/files/mimiciv/3.1`, Ollama with Med42-70B).
2. From the repository root:

   ```bash
   bash article_shadow_dt/install_into_repo.sh
   git checkout -b shadow-dt
   git add mon config/mon jobs/mon
   git commit -m "shadow digital twin study code"
   ```

3. Download the other PhysioNet datasets (credentialed access and the data use agreements are required
   for each):

   ```bash
   sbatch --account=$DT_ACCOUNT jobs/mon/download_physionet.sh mimic-iv-note 2.2 '^note/radiology'
   sbatch --account=$DT_ACCOUNT jobs/mon/download_physionet.sh eicu-crd 2.0
   sbatch --account=$DT_ACCOUNT jobs/mon/download_physionet.sh hirid 1.1.1
   ```

   HiRID is about 17 GB (about 10 h on one core). The HiRID jobs read it from `$HIRID_DIR`; set
   `export HIRID_DIR=$HOME/physionet.org/files/hirid/1.1.1` (their default is `$SCRATCH/hirid`).

## Freeze tags

The external-validation jobs refuse to score a new site unless the code is frozen:
- `mon/eicu_validate.py` requires HEAD to carry the tag `mon-freeze-ext-v1`, with `mon/` and `config/` clean.
- `mon/hirid_validate.py` requires the tag `mon-freeze-ext-v2` to exist, be an ancestor of HEAD, and
  match `mon/` and `config/` with a clean tree.

In the original study these tags were set before any eICU-CRD or HiRID outcome was scored. To reproduce, tag your commit of this code once the
MIMIC-IV steps are done, before steps 7 and 9:

```bash
git tag mon-freeze-ext-v1      # before step 7c
git tag mon-freeze-ext-v2      # before step 9c (same commit is fine)
```

Their `synthetic` sub-step runs on generated data with `--allow-unfrozen` and needs no tag.

## Steps

Run every job from the repository root. Most jobs (13 of 25) start with a self-test on synthetic data
and stop if it fails. CPU jobs need no GPU; only `llm_run.sh` uses one H100.

| Step | Job(s) | What it produces | Article |
|---|---|---|---|
| 1 | `phase0_counts.sh` | Cohort funnel and event counts (MIMIC-IV) | Cohort, Table 2 |
| 2 | `extract.sh` → `outcomes.sh` | Hourly panel, composite outcome, patient-level splits (train/calibration/tune/test) | Methods |
| 3 | `run_nonllm.sh` | **Pre-specified primary analysis (v1):** forecasters, 16 residual monitors, comparators, supervised EWS, thresholds on tune, test once, bootstrap CIs | Table 3 (MIMIC-IV), Tables S3–S4 |
| 4 | `diagnose_residuals.sh`, `incremental_ews.sh` | Deviation D1 (calibration/tune only): scaling diagnostic, pre-event profiles, incremental value of residuals | Tables S5–S6 |
| 5 | `rescore_ties.sh` | Deviation D2: tie-broken integer scores | Table 3 notes, Table S16 |
| 6 | `llm_prepare.sh` → `llm_run.sh R2 0..3` and `llm_run.sh R3 0..3` → `llm_pilot_eval.sh`; then `llm_prepare_v3.sh` → `llm_run.sh R2L/R2E 0..3` (with `MON_LLM_CONFIG=config/mon/llm_risk_v3.yaml`) → `llm_pilot_eval.sh` | LLM pilot (phase 2) and exploratory iteration (phase 2b) | Table S14 |
| 7a–b | `eicu_explore.sh` → `eicu_extract.sh` | eICU-CRD survey and mapping to the MIMIC-IV hourly schema | Table S13 |
| 7c–d | *(tag `mon-freeze-ext-v1`)* `eicu_validate.sh` → `eicu_sensitivity.sh` | Shadow deployment in eICU-CRD: frozen and rate-matched thresholds, calibration, per-hospital AUROC; sensitivity analyses S1/S2 | Tables 3–4, Figure 3 |
| 8 | `figure_data.sh`, `manuscript_extras.sh`, `ci_extras.sh` | Figure curves (MIMIC-IV, eICU-CRD); Table 1 data, temporal check, variants, secondary outcomes, SHAP, subgroups; 2,000-resample AUROC/AUPRC CIs | Figures 1–4, Tables S7–S12 |
| 9a–b | `hirid_explore.sh` → `hirid_extract.sh` → `hirid_diagnose.sh` | HiRID survey, mapping, event-rate checks, circulatory-failure outcome | Table S19 |
| 9c–e | *(tag `mon-freeze-ext-v2`)* `hirid_validate.sh` → `hirid_figures.sh` → `hirid_subgroups.sh` | Shadow deployment in HiRID: primary, H1 (no KRT), H2 (circulatory failure); HiRID Table 1 column and figure curves; post hoc subgroups | Tables 2–4, S20–S21 |
| 10 | `FIGURE_DATA=$SCRATCH/mon-work/results/figure_data_v1 python article_shadow_dt/figures/make_figures.py` | The article's figures (MIMIC-IV, eICU-CRD and HiRID panels) | Figures 1–4, S1–S2 |

`docs/summary.md` gives the result of each step; the figure-data folders each contain a `check.json`
that reproduces the reported AUROCs and sensitivities exactly. `figures/FIGURES.md` describes the figure-data files.

## Notes

- **Seeds.** The bootstrap uses seed 42 (`config/mon/monitor.yaml`), and the splits, model training and
  tie-breaking are seeded too, so a rerun on the same data versions should reproduce the reported values;
  compare with `docs/summary.md` and the `check.json` files.
- **Not reproduced here.** The LLM prompts and answers, per-patient scores and model weights are not
  shared (PhysioNet data use agreements); rerunning steps 3 and 6 regenerates them in the private work
  directory.
- **Planned but not done** (stated in the article): the safety-net analysis, weaning as an outcome, a
  train-early/test-late split, the LLM forecaster arms, the 8B ablation and vLLM benchmark, and the LSTM
  forecaster.
