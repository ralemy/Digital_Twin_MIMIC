#!/usr/bin/env python3
"""Figure 1 of the planning article, drawn from the outputs of planning_analyses.py.

(A) GPU-hours for the calibration and test forecasts of one replication against the number of variables
    forecast: Eqs. (1) and (3) for K = 6 and K = 5 language-model conditions (N = 772, R = 110 tokens/s,
    gamma = 1.1), with the measured replications from gpu_hours.json (L2, L3, F1-F3; L1 is omitted because
    it also ran the six-model comparison).
(B) Test patients needed for 80% power (two-sided alpha = 0.05, Wilcoxon signed-rank) against the true mean
    difference in per-patient sMAPE (Eq. 4), for three of the study's paired standard deviations (0.0086, 0.0135,
    0.0153), with the study's
    comparisons from planning.json marked at their own sigma_d.

    python make_figure.py            # reads and writes $PLANNING_OUT (default ./out)
Needs matplotlib (pip install matplotlib). All inputs are aggregates.
"""
import json
import os
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from planning_analyses import OUT, gpu_hours_eq3, n_eq4  # noqa: E402

planning = json.loads((OUT / "planning.json").read_text())
table4 = {r["panel"]: r for r in planning["table4"]}

plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
C1, C2, C3 = "#2a78d6", "#eb6834", "#4a9e5c"
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.7))

ax = axes[0]
V = np.arange(1, 26)
ax.plot(V, [gpu_hours_eq3(6, 772, v, R=110) for v in V], color=C1, label="Predicted, K = 6 conditions")
ax.plot(V, [gpu_hours_eq3(5, 772, v, R=110) for v in V], color=C2, ls="--", label="Predicted, K = 5 conditions")
five = table4["Five variables"].get("measured_calibration_plus_test", [])
nineteen = table4["Nineteen variables"].get("measured_calibration_plus_test", [])
ax.scatter([5] * len(five), five, color=C1, zorder=3, label="Measured, five-variable (K = 6)")
ax.scatter([19] * len(nineteen), nineteen, color=C2, marker="s", zorder=3, label="Measured, nineteen-variable (K = 5)")
ax.set_xlabel("Variables forecast hourly for 24 h (V)")
ax.set_ylabel("GPU-hours per replication\n(calibration + test, N = 772)")
ax.set_title("A. Compute: predicted and measured", fontsize=9, loc="left")
ax.legend(fontsize=7, frameon=False, loc="upper left")
ax.set_xlim(0, 26)
ax.set_ylim(0, 45)

ax = axes[1]
d = np.linspace(0.0008, 0.006, 200)
sds = sorted({r["sigma_d"] for r in planning["table5"]} - {0.0143})   # the study's values (0.0143 is close to 0.0135)
for s, c, ls in zip(sds, [C3, C1, C2], [":", "-", "--"]):
    ax.plot(d, [n_eq4(x, s) for x in d], color=c, ls=ls, label=f"$\\sigma_d$ = {s}")
for n, lab in [(450, "one replication (450)"), (1350, "three pooled (1,350)")]:
    ax.axhline(n, color="grey", lw=0.7)
    ax.text(0.0059, n * 1.08, lab, ha="right", fontsize=7, color="grey")
short = {"Pipeline vs single model, 5 var.": "Pipeline vs single model", "Similarity ablation, 5 var.": "Similarity ablation",
         "Pipeline vs LSTM, 5 var.": "Pipeline vs LSTM", "Pipeline vs single model, 19 var.": "Pipeline vs single, 19 var."}
for r in planning["table5"]:
    ax.scatter(r["delta"], r["n_80"], color="black", s=14, zorder=3)
    ax.annotate(short[r["comparison"]], (r["delta"], r["n_80"]), xytext=(6, 4), textcoords="offset points", fontsize=7)
ax.set_yscale("log")
ax.set_xlabel("True mean difference in per-patient sMAPE ($\\Delta$)")
ax.set_ylabel("Test patients for 80% power")
ax.set_title("B. Sample size: required test patients", fontsize=9, loc="left")
ax.legend(fontsize=7, frameon=False, loc="upper right")
ax.set_ylim(30, 30000)

fig.tight_layout()
out = Path(os.environ.get("PLANNING_FIG", OUT / "fig1_planning.png"))
fig.savefig(out, dpi=300)
print("wrote", out)
