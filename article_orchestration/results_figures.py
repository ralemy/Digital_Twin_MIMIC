"""Figures for the results chapter (PNG, 300 dpi), same style as figures.py.

    python results_figures.py --prepare   # aggregates from the run output (needs $SCRATCH/output)
    python results_figures.py             # figures from results_data/*.json only

results_data/ holds aggregate numbers only (no patient-level data):
  pooled_lean.json, pooled_lean_rescored.json, pooled_full_v3.json,
  pooled_full_v3_rescored.json, pooled_lean_lstm_seeds.json  (src/pool_runs.py output)
  curves.json  (sMAPE by forecast hour; per-variable sMAPE), written by --prepare.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
OUT = HERE / "fig"
DATA = HERE / "results_data"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#6b7480", "axes.labelcolor": "#1f2a36",
                     "xtick.color": "#4a5360", "ytick.color": "#4a5360"})
INK, MUTED, GRID = "#1f2a36", "#6b7480", "#e3e6ea"
# Categorical slots in fixed order (validated: CVD and normal-vision separation pass on white).
C1, C2, C3, C4, C5 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"

O = Path(os.environ.get("KUO1_ARCHIVE", os.path.expandvars("$SCRATCH/output")))
LEAN = {"s42": O / "tri_lean_exp3.4/trillium/work/results_tuned",
        "s43": O / "tri_lean_exp4/trillium/work/results_tuned",
        "s44": O / "ror_lean_exp5/rorqual/work/results_tuned"}
LEAN_LSTM = {"s42": O / "tri_lean_exp3.4_lstm/trillium/work/results_tuned"}
FULL = {"s43": O / "nibi_full_oct13/nibi/work/results_tuned",
        "s44": O / "ror_full_oct13/nibi/work/results_tuned",
        "s45": O / "tri_full_oct13/nibi/work/results_tuned"}
FULL_VARS = ["heart_rate", "resp_rate", "spo2", "map", "lactate", "sbp", "dbp", "temperature", "creatinine",
             "bun", "sodium", "potassium", "wbc", "platelet", "hemoglobin", "bicarbonate", "glucose",
             "bilirubin_total", "ph"]
CURVE_CONDS = ["naive", "gbm", "lstm", "single_model_llm", "full_pipeline"]


def _cells(path):
    with np.load(path) as z:
        yt, yp = z["y_true"].astype(float), z["y_pred"].astype(float)
    s = 2 * np.abs(yt - yp) / (np.abs(yt) + np.abs(yp) + 1e-8)
    return np.where(np.isnan(yt) | np.isnan(yp), np.nan, s)


def prepare():
    out = {"lean_by_hour": {}, "full_by_hour": {}, "full_by_variable": {}}
    for c in CURVE_CONDS:
        cl = np.concatenate([_cells((LEAN_LSTM.get(s, d) if c == "lstm" else d) / f"{c}_raw.npz")
                             for s, d in LEAN.items()])
        out["lean_by_hour"][c] = [float(np.nanmean(cl[:, h, :])) for h in range(24)]
        cl = np.concatenate([_cells(d / f"{c}_raw.npz") for d in FULL.values()])
        out["full_by_hour"][c] = [float(np.nanmean(cl[:, h, :])) for h in range(24)]
        out["full_by_variable"][c] = {v: float(np.nanmean(cl[:, :, j])) for j, v in enumerate(FULL_VARS)}
    DATA.mkdir(exist_ok=True)
    (DATA / "curves.json").write_text(json.dumps(out, indent=1))
    print("wrote", DATA / "curves.json")


def save(fig, name):
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def pooled(name):
    d = json.loads((DATA / name).read_text())
    return {c["comparison"]: c["pooled"] for c in d["comparisons"]}


# 6.1 Pooled paired differences (forest plot) ---------------------------------
ROWS = [("full_pipeline_vs_single_model_llm", "Single-model LLM (RQ1)"),
        ("full_pipeline_vs_full_pipeline_no_similarity", "Pipeline without similarity"),
        ("full_pipeline_vs_full_pipeline@llama3_70b", "Pipeline, Llama-3-70B"),
        ("full_pipeline_vs_lstm", "LSTM"),
        ("full_pipeline_vs_gbm", "GBM"),
        ("full_pipeline_vs_recent_mean", "Recent 6-h mean"),
        ("full_pipeline_vs_persistence_blend", "Persistence blend"),
        ("full_pipeline_vs_naive", "Naive (LOCF)")]


def forest():
    panels = [("A. Five-variable panel (n = 1,350)", [("pooled_lean.json", "As specified", C1),
                                                      ("pooled_lean_rescored.json", "Vital/lab refit", C2)], (-0.019, 0.003)),
              ("B. 19-variable panel (n = 1,350)", [("pooled_full_v3.json", "As specified", C1),
                                                    ("pooled_full_v3_rescored.json", "Vital/lab refit", C2)], (-0.016, 0.004))]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.9), sharey=True)
    for ax, (title, series, xlim) in zip(axes, panels):
        y = np.arange(len(ROWS))[::-1]
        ax.axvline(0, color=MUTED, lw=0.9)
        ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
        for k, (fn, label, col) in enumerate(series):
            P = pooled(fn)
            off = 0.17 if k == 0 else -0.17
            for yi, (key, _) in zip(y, ROWS):
                p = P[key]; m = p["mean_diff"]; lo, hi = p["mean_diff_ci95"]
                sig = p["wilcoxon_pvalue"] is not None and p["wilcoxon_pvalue"] < 0.05
                if m < xlim[0]:   # off-scale (the unfixed 19-variable LSTM)
                    ax.annotate(f"{m:+.4f}", xy=(xlim[0], yi + off), xytext=(xlim[0] + 0.0045, yi + off),
                                va="center", fontsize=7, color=INK,
                                arrowprops=dict(arrowstyle="-|>", color=col, lw=1.2))
                    continue
                ax.plot([lo, hi], [yi + off] * 2, color=col, lw=2, solid_capstyle="round")
                ax.plot(m, yi + off, "o", ms=5.5, mfc=col if sig else "white", mec=col, mew=1.4)
        ax.set_xlim(*xlim); ax.set_title(title, fontsize=9.5, loc="left", color=INK)
        ax.set_yticks(y); ax.set_yticklabels([r[1] for r in ROWS])
        ax.tick_params(axis="y", length=0)
    fig.supxlabel("Difference in mean per-patient sMAPE, pipeline − comparator (negative: pipeline better)", fontsize=9, y=0.04)
    h = [plt.Line2D([], [], color=C1, lw=2, marker="o", mfc=C1, label="As specified (primary)"),
         plt.Line2D([], [], color=C2, lw=2, marker="o", mfc=C2, label="Vital/lab post-processing refit"),
         plt.Line2D([], [], color=MUTED, lw=0, marker="o", mfc="white", mec=MUTED, label="Hollow: Wilcoxon p ≥ 0.05")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04), fontsize=8)
    fig.tight_layout()
    save(fig, "fig6_1_pooled_differences.png")


# 6.2 Error by forecast hour --------------------------------------------------
LABELS = {"naive": ("Naive (LOCF)", MUTED), "gbm": ("GBM", C4), "lstm": ("LSTM", C3),
          "single_model_llm": ("Single-model LLM", C2), "full_pipeline": ("Full pipeline", C1)}


def by_hour():
    cv = json.loads((DATA / "curves.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
    for ax, key, title in [(axes[0], "lean_by_hour", "A. Five-variable panel"),
                           (axes[1], "full_by_hour", "B. 19-variable panel")]:
        hours = np.arange(1, 25)
        ends = []
        for c in CURVE_CONDS:
            lab, col = LABELS[c]
            v = np.array(cv[key][c])
            ax.plot(hours, v, color=col, lw=2 if c == "full_pipeline" else 1.5,
                    ls="--" if c == "naive" else "-")
            ends.append([v[-1], lab, col])
        ends.sort(key=lambda e: e[0])          # spread end labels so they don't collide
        lo_, hi_ = ax.get_ylim(); gap = 0.055 * (hi_ - lo_)
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
        for yv, lab, col in ends:
            ax.plot([24.4, 25.3], [yv, yv], color=col, lw=2, clip_on=False,
                    ls="--" if lab.startswith("Naive") else "-")
            ax.text(25.6, yv, lab, fontsize=7, color=INK, va="center")
        ax.set_xlim(1, 24); ax.set_xticks([1, 6, 12, 18, 24])
        ax.set_xlabel("Forecast hour"); ax.set_title(title, fontsize=9.5, loc="left", color=INK)
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    axes[0].set_ylabel("sMAPE (all observed cells)")
    fig.tight_layout(w_pad=6)
    save(fig, "fig6_2_error_by_hour.png")


# 6.3 Per-variable comparison with persistence, 19-variable panel -------------
NICE = {"heart_rate": "Heart rate", "resp_rate": "Resp. rate", "spo2": "SpO₂", "map": "MAP", "sbp": "SBP",
        "dbp": "DBP", "temperature": "Temperature", "lactate": "Lactate", "creatinine": "Creatinine",
        "bun": "Urea nitrogen", "sodium": "Sodium", "potassium": "Potassium", "wbc": "WBC",
        "platelet": "Platelets", "hemoglobin": "Haemoglobin", "bicarbonate": "Bicarbonate",
        "glucose": "Glucose", "bilirubin_total": "Bilirubin", "ph": "pH"}
VITALS = ["heart_rate", "resp_rate", "spo2", "map", "sbp", "dbp", "temperature"]


def per_variable():
    cv = json.loads((DATA / "curves.json").read_text())["full_by_variable"]
    labs = [v for v in FULL_VARS if v not in VITALS]
    order = VITALS + labs
    rel = [100 * (cv["full_pipeline"][v] / cv["naive"][v] - 1) for v in order]
    # 95% patient-bootstrap CIs (kuo_B_fig1_ci.json, computed on Nibi; aggregates only)
    ci_path = DATA / "kuo_B_fig1_ci.json"
    ci = {r["variable"]: r for r in json.loads(ci_path.read_text())["variables"]} if ci_path.exists() else {}
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    y = np.arange(len(order))[::-1]
    ax.axvline(0, color=MUTED, lw=0.9)
    ax.barh(y, rel, height=0.62, color=[C1 if r < 0 else C2 for r in rel], edgecolor="white", lw=1)
    for yi, r, v in zip(y, rel, order):
        end = r
        if v in ci:
            lo, hi = ci[v]["rel_pct_ci95"]
            ax.plot([lo, hi], [yi, yi], color=INK, lw=0.9, solid_capstyle="butt")
            for x in (lo, hi):
                ax.plot([x, x], [yi - 0.14, yi + 0.14], color=INK, lw=0.9)
            end = hi if r >= 0 else lo
        ax.text(end + (0.8 if r >= 0 else -0.8), yi, (f"{r:+.0f}%" if abs(r) >= 0.5 else f"{r:+.1f}%"), va="center", fontsize=7,
                ha="left" if r >= 0 else "right", color=INK)
    ax.axhline(y[len(VITALS) - 1] - 0.5, color=GRID, lw=1)
    ax.text(29, y[0], "Vital signs", fontsize=8, color=MUTED, va="center", ha="right")
    ax.text(29, y[len(VITALS)], "Laboratory values", fontsize=8, color=MUTED, va="center", ha="right")
    ax.set_yticks(y); ax.set_yticklabels([NICE[v] for v in order]); ax.tick_params(axis="y", length=0)
    ax.set_xlim(-24, 29)
    ax.set_xlabel("Full-pipeline sMAPE relative to naive persistence (%; negative = pipeline better)")
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "fig6_3_variables_vs_naive.png")


if __name__ == "__main__":
    if "--prepare" in sys.argv:
        prepare()
    else:
        forest(); by_hour(); per_variable()
        print("figures written to", OUT)
