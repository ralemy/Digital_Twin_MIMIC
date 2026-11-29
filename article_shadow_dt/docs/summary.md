# Study summary: steps and results

A shadow digital twin for intensive care deterioration, built in MIMIC-IV 3.1 and run frozen over
eICU-CRD 2.0 and HiRID 1.1.1. Each step below lists what was done, how the analysis is labeled
(pre-specified, deviation, exploratory or post hoc) and its result. All results are aggregate; counts
from 1 to 10 are suppressed. The job for each step is given in the [README](../README.md).

**Common design.**
- *Cohort:* adults, first ICU stay, length of stay ≥ 30 h.
- *Monitoring:* hourly decisions from hour 25 to discharge, first event or day 14.
- *Outcome:* the first of a new vasopressor, a vasopressor escalation of ≥ 0.1 µg/kg/min
  norepinephrine-equivalent, new invasive ventilation, new renal replacement therapy (RRT; not in
  end-stage renal disease) or ICU death. First events in hour 24–25 are excluded by design.
- *Alerting:* an alert detects an event if it falls within the 6 h before it; 6-h refractory period after
  each alert; primary budget 0.5 alerts per patient-day (also 0.25, 1 and 2).
- *Uncertainty:* patient-level bootstrap, percentile CIs, seed 42.

---

## 1. Cohort and outcome counts (MIMIC-IV; pre-specified)

Built the cohort, counted events by component and checked the precision achievable on the test set.

**Result.**
- 94,458 ICU stays → 65,366 adult first stays → **44,573 stays ≥ 30 h**.
- Patient-level splits (60/10/10/20, stratified by event status): train 26,744, calibration 4,458, tune
  4,456, test 8,915.
- 8,090 composite events in the analysis (18.2%); test set 1,617 events, hourly prevalence 1.84%.
- First component: new vasopressor 3,138, new ventilation 1,728, escalation 1,524, death 1,416, new RRT 284.

## 2. Primary analysis (pre-specified, v1)

Trained four forecasters (layer 1), sixteen forecast-residual monitors (layer 2), the comparators
(NEWS2, MEWS, threshold and trend rules) and the supervised early-warning model (EWS, layer 3). Thresholds
were set on tune and applied once to test.

**Result.**
- The GBM forecasters had the lowest error for every core variable; the stable-course GBM lost almost no
  accuracy.
- **All 16 residual monitors detected fewer events than NEWS2.** Best (stable-course GBM, lead 6):
  sensitivity 0.272 [0.251, 0.292] at 0.49 alerts/patient-day, against 0.320 [0.297, 0.343] for NEWS2 at
  0.39. Hourly AUROC 0.576 against 0.706 (difference −0.130 [−0.145, −0.116]).
- **The EWS detected 0.690 [0.668, 0.712]** at 0.50 alerts/patient-day, PPV 0.112. Hourly AUROC 0.864
  against 0.706 (difference +0.158 [0.147, 0.170]); hourly AUPRC 0.185 against 0.050; patient AUROC 0.877
  against 0.736.
- Median lead time (first alert in the 24 h before the event): 9.5 h for the EWS, 8.7 h for NEWS2.

## 3. Why residual monitoring fails (deviation D1; calibration and tune sets only)

Tested other residual scalings, pre-event profiles of residuals and variability, and the incremental value
of residual features added to the EWS (cross-fitted).

**Result.**
- Rescaling barely helped: best tune sensitivity 0.31, against 0.30 under v1 scaling and 0.32 for NEWS2.
- Patient variability did not rise before events (MAP 24-h SD 1 h before an event: 0.87 × baseline).
- Residuals barely moved before events; only MAP shifted modestly in the last 3 h.
- **Residual features added +0.003 [0.000, 0.006] hourly AUROC to the EWS**, so a better forecaster
  cannot help through residuals. The planned LSTM and LLM forecasters were therefore not run.

## 4. Tie-breaking for integer scores (deviation D2; v1 remains primary)

Integer scores cannot meet an alert budget exactly. Re-scored the test set with seeded tie-breaking.

**Result.** NEWS2 sensitivity rose to 0.370 [0.347, 0.394] at 0.51 alerts/patient-day (MEWS 0.375,
threshold rules 0.361). The best residual monitor stayed below NEWS2 (difference −0.129 to −0.070); the
EWS stayed above it (+0.291 to +0.347).

## 5. LLM as a direct risk assessor (pre-specified pilot, plan v2)

Med42-70B (GGUF Q4_K_M, local Ollama, one H100) estimated the 6-h risk every 3 h for 296 tune patients
(71 events, 4,826 decision times per arm). Arms: structured data (R2) and structured data plus radiology
reports (R3). Gate: EWS + LLM ≥ +0.01 hourly AUROC over the EWS, or LLM ≥ +0.05 over NEWS2.

**Result.** Gate **not passed**. R2 hourly AUROC 0.715 against 0.693 for NEWS2 and 0.873 for the EWS;
radiology added nothing (R3 0.716); EWS + LLM changed AUROC by −0.002 [−0.005, 0.001]. Answers used only
12–14 distinct values.

## 6. LLM iteration (exploratory, plan v3)

Same patients: risk scored from token log-probabilities (R2L), and R2L with the EWS risk in the prompt
(R2E).

**Result.** R2L reached 0.723. R2E reached 0.845, still below the EWS it was shown (−0.027
[−0.051, −0.006]). No EWS + LLM combination moved hourly AUROC by more than 0.005.

## 7. Shadow deployment in eICU-CRD 2.0 (external; frozen models)

Mapped eICU-CRD to the MIMIC-IV hourly schema and rebuilt the outcome, with the mapping fixed before any
model was scored. Then froze the code (tag `mon-freeze-ext-v1`) and scored every eligible stay at two
operating points: the MIMIC-IV thresholds unchanged, and thresholds rate-matched to 0.5 alerts/patient-day
from alert counts only.

**Result.**
- 82,598 stays from 208 hospitals; 13,526 events in the analysis; hourly prevalence 1.76%; lactate
  charted in 1.1% of hours (MIMIC-IV 3.9%).
- **EWS: sensitivity 0.474 [0.466, 0.482] against 0.316 for NEWS2**; hourly AUROC 0.747 against 0.657
  (+0.090 [0.085, 0.095]); higher in 116 of 123 hospitals with ≥ 20 events.
- Residual monitor: hourly AUROC 0.576, below NEWS2 (−0.081 [−0.087, −0.076]).
- The frozen EWS threshold fired only 0.15 alerts/patient-day; predicted risk was about half the observed
  rate (0.85% against 1.76%), calibration slope 0.75.

## 8. eICU-CRD sensitivity analyses (pre-specified before any result)

S1: the outcome without escalation. S2: the 60 hospitals with complete vasopressor dose charting.

**Result.** The ordering held: EWS − NEWS2 hourly AUROC +0.084 [0.079, 0.088] (S1) and +0.088
[0.080, 0.095] (S2); the EWS AUROC was 0.740 and 0.744, so the vasopressor mapping does not explain the
loss on transfer.

## 9. Further MIMIC-IV checks (pre-specified unless stated)

Anchor-year groups, escalation thresholds 0.05 and 0.2, comfort-care exclusion, secondary outcomes
(vasopressor start; approximate SOFA rise), EWS feature importance (SHAP), subgroups (post hoc), and
2,000-resample CIs for all AUROC/AUPRC values.

**Result.**
- EWS − NEWS2 hourly AUROC: +0.137 to +0.173 across anchor-year groups; +0.171 and +0.147 for escalation
  0.05 and 0.2; +0.159 with comfort-care exclusion; +0.146 for vasopressor start; +0.051 for the SOFA rise
  (smallest, partly circular).
- Post hoc subgroups: +0.103 to +0.258 in MIMIC-IV and +0.063 to +0.124 in eICU-CRD, every CI above 0.
- Leading EWS variables: systolic pressure, heart rate, crystalloid volume, PaO2, MAP; several leading
  features are "hours since last measurement".
- 2,000-resample CIs agreed with the earlier 200-resample ones to within about 0.004.

## 10. Shadow deployment in HiRID 1.1.1 (external; frozen models)

Mapped HiRID (Bern University Hospital; high-resolution charting) to the same schema; checked the higher
event rate component by component; pre-specified H1 (composite without RRT, because chronic dialysis
cannot be excluded) and H2 (circulatory failure, Hyland et al. 2020). Then froze the code (tag
`mon-freeze-ext-v2`) and scored as for eICU-CRD.

**Result.**
- 13,008 stays; 3,605 events in the analysis (27.7%); hourly prevalence 3.13%. The higher event rate was
  judged genuine (e.g. 89% of new ventilation starts have an intubation or tracheostomy code within 2 h).
- **EWS: sensitivity 0.423 [0.407, 0.438] against 0.292 for NEWS2**; hourly AUROC 0.749 against 0.636
  (+0.114 [0.106, 0.122]).
- **EWS AUROC equal to eICU-CRD (0.749 vs 0.747)**, so sparse measurement does not explain the loss on
  transfer.
- Residual monitor: hourly AUROC 0.566, below NEWS2 (−0.069 [−0.080, −0.059]); high resolution did not
  rescue it.
- H1: +0.107 [0.098, 0.116]. H2: +0.137 [0.123, 0.149].
- The frozen EWS threshold over-alerted (1.21 alerts/patient-day, sensitivity 0.65). Calibration close in
  the large (3.45% predicted against 3.13% observed), slope 0.73.
- Post hoc subgroups (sex, age band, surgical vs non-surgical): +0.106 to +0.131, every CI above 0.
- HiRID AUROC differences use 200 bootstrap resamples; sensitivity and PPV use 2,000.

## 11. Figures

Aggregate curve data (ROC, precision–recall, sensitivity and PPV across budgets, lead times, calibration
bins, eICU-CRD per-hospital AUROC) for all three databases, drawn by `figures/make_figures.py`.

---

## Conclusions

- **Layer 2 (forecast deviations) carries little warning signal** for treatment-defined deterioration at a
  6-h horizon: below NEWS2 in all three databases and at high data resolution.
- **Layer 3 (state risk) carries the signal**: about twice NEWS2's sensitivity internally, and a clear
  lead in both external health systems.
- **Its alert threshold and calibration do not transfer** (under-alerting in eICU-CRD, over-alerting in
  HiRID); each new site needs a shadow phase to set them locally.
- **Layer 4 (a zero-shot medical LLM) adds nothing** to layer 3.

## Planned but not done

The safety-net analysis (whether alerts precede the first clinician action); weaning as an "improving"
outcome; a train-early/test-late split; the LLM forecaster arms, the 8B ablation and the vLLM benchmark;
the LSTM forecaster.
