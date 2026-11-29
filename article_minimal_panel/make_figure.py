"""Figure 1 of the minimal-panel article (five versus nineteen input variables).

(A) Mean absolute error of each core variable on the same 450 test patients, forecast by the
    multi-agent pipeline from a five-variable or a nineteen-variable panel (aggregates from
    all_conditions_summary.csv of runs ror_lean_fullcohort and fir_full_v2; reproduced by
    panel_analyses.py paired, "mae_core").
(B) Practicality of the two panels: share of eligible stays, tokens generated per patient,
    time per batch of 32 patients and GPU-hours per replication (midpoints of the ranges in the
    step-3 logs and job records; see README.md).
    python article_minimal_panel/make_figure.py [output folder]
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
C5, C19 = "#2a78d6", "#eb6834"

vars_ = ["Heart rate\n(beats/min)", "Resp. rate\n(breaths/min)", "SpO$_2$\n(%)", "MAP\n(mmHg)", "Lactate\n(mmol/L)"]
mae5 = [9.40, 3.63, 1.83, 8.85, 0.82]
mae19 = [9.39, 3.65, 1.79, 8.82, 0.80]

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), gridspec_kw={"width_ratios": [1.25, 1]})
ax = axes[0]
x = range(len(vars_))
ax.bar([i - 0.18 for i in x], [m / m5 for m, m5 in zip(mae5, mae5)], width=0.36, color=C5, label="Five-variable input")
ax.bar([i + 0.18 for i in x], [m19 / m5 for m19, m5 in zip(mae19, mae5)], width=0.36, color=C19, label="Nineteen-variable input")
for i, (a, b) in enumerate(zip(mae5, mae19)):
    ax.text(i - 0.18, 1.02, f"{a:.2f}", ha="center", fontsize=7)
    ax.text(i + 0.18, 1.02, f"{b:.2f}", ha="center", fontsize=7)
ax.set_xticks(list(x)); ax.set_xticklabels(vars_, fontsize=7.8)
ax.set_ylim(0, 1.25); ax.set_ylabel("Mean absolute error\n(relative to five-variable input)")
ax.set_title("A. Same 450 patients: error of each core variable", fontsize=9, loc="left")


ax = axes[1]
rows = ["Eligible stays (%)", "Tokens per patient", "Seconds per 32 patients", "GPU-hours per replication"]
v5 = [97.9, 850, 230, 14]
v19 = [32.7, 2800, 850, 31]
y = range(len(rows))
ax.barh([i + 0.18 for i in y], [1] * 4, height=0.36, color=C5)
ax.barh([i - 0.18 for i in y], [b / a for a, b in zip(v5, v19)], height=0.36, color=C19)
for i, (a, b) in enumerate(zip(v5, v19)):
    ax.text(1.03, i + 0.18, f"{a:,g}", va="center", fontsize=7.5)
    ax.text(b / a + 0.03, i - 0.18, f"{b:,g}", va="center", fontsize=7.5)
ax.set_yticks(list(y)); ax.set_yticklabels(rows, fontsize=7.8); ax.invert_yaxis()
ax.set_xlim(0, 4.6); ax.set_xlabel("Relative to five-variable panel")
ax.set_title("B. Practicality of the two panels", fontsize=9, loc="left")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(OUT / "fig1_panels.png", dpi=300, facecolor="white")
print("written", OUT / "fig1_panels.png")
