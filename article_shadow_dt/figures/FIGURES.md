# Figure data (aggregate)

Produced by `mon/figure_data.py` (MIMIC-IV test, eICU-CRD) and `mon/hirid_figures.py` (HiRID), in `$SCRATCH/mon-work/results/figure_data_v1/`. The scripts re-expresses analyses that were already reported; there is no new model and no new tuning.

- **`mimic_test/`:** MIMIC-IV test split. Alert thresholds are chosen on tune and applied once to test, with D2 tie-breaking for integer scores.
- **`eicu/`:** eICU-CRD 2.0 with the frozen MIMIC models. Thresholds are rate-matched (alert counts only).
- **`hirid/`:** HiRID 1.1.1 with the frozen MIMIC models. Rate-matched thresholds, as for eICU. No per-hospital file (one centre).

Each folder has a `check.json` that reproduces the reported values. MIMIC test hourly AUROC: EWS 0.8641, NEWS2 0.7059. D2 sensitivity at 0.5 alerts per patient-day: EWS 0.6895, NEWS2 0.3704. eICU hourly AUROC: EWS 0.7469, NEWS2 0.6571. EWS ahead of NEWS2 in 94.3% of 123 hospitals. HiRID hourly AUROC: EWS 0.7492, NEWS2 0.6355; rate-matched sensitivity EWS 0.4227, NEWS2 0.2921.

The detectors are:
- `supervised_ews` (XGBoost);
- `news2`, `mews`;
- `thresholds` and `trends` (rule-based);
- `resid_gbm_stable_l6`, the best residual monitor.

Hourly labels mean "event within 6 h" at at-risk decision times from hour 25.

| file | columns | suggested figure |
|---|---|---|
| `roc.csv` | detector, fpr, tpr (FPR grid, step 0.005) | Fig: hourly ROC curves, MIMIC test, eICU and HiRID side by side; put the AUROCs from check.json in the legend. |
| `pr.csv` | detector, recall, precision (interpolated), prevalence | PR curves with a prevalence baseline. Shows the low-PPV regime clearly. |
| `budget_curve.csv` | detector, budget, alerts_per_patient_day, sensitivity, ppv | **Key figure:** sensitivity vs achieved alerts per patient-day (budgets 0.1–3), with a vertical line at the primary budget of 0.5. The PPV vs budget curve can be a second panel. |
| `lead_time.csv` | detector, measure (lead_window = within 6 h; lead_24 = first alert in 24 h look-back), bin, patients | Histogram or stacked bars of warning time for detected events at 0.5 per patient-day. Bins under 11 patients are blank (`suppressed`). |
| `calibration.csv` | 20 quantile bins of EWS isotonic risk: rows, events, mean_predicted, observed, Wilson 95% CI | Calibration plot, MIMIC test vs eICU vs HiRID, on log-log axes; shows eICU under-prediction (about half), HiRID close in the large but over-confident at the top. |
| `eicu/per_hospital_auroc.csv` | stays, events, EWS and NEWS2 hourly AUROC per hospital (≥ 20 events; no hospital IDs) | Paired dot plot or scatter (EWS vs NEWS2 with the identity line): 116 of 123 hospitals lie above it. |

Suggested main figures:
1. Study design and timeline: decision times from hour 25, 6-h window, refractory period. Draw it by hand from `docs/summary.md`.
2. Cohort flow: counts in `docs/summary.md` (steps 1, 7 and 10).
3. Sensitivity vs alert budget, MIMIC test, eICU and HiRID.
4. ROC curves, MIMIC test, eICU and HiRID.
5. Per-hospital EWS vs NEWS2 AUROC in eICU.

Supplementary: PR curves, lead times, calibration.
