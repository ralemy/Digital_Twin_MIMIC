"""Manuscript figures from the aggregate figure data in the results package.

Reads only the aggregate curve files written by mon/figure_data.py (MIMIC-IV test, eICU-CRD) and
mon/hirid_figures.py (HiRID): <figure_data>/{mimic_test,eicu,hirid}/*.csv and check.json. No patient-level data.
<figure_data> defaults to $SCRATCH/mon-work/results/figure_data_v1 (override with FIGURE_DATA=...).
Writes PNG (300 dpi) and PDF next to this script.

Run:  FIGURE_DATA=/path/to/figure_data_v1 python make_figures.py
Needs: matplotlib, pandas.

Colours: Okabe-Ito palette (colour-blind safe), plus distinct line styles so the
figures also read in greyscale.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd

HERE = Path(__file__).resolve().parent
import os
PKG = Path(os.environ.get("FIGURE_DATA", Path(os.environ.get("SCRATCH", ".")) / "mon-work/results/figure_data_v1"))
SETS = {"mimic_test": "MIMIC-IV test split", "eicu": "eICU-CRD 2.0 (shadow, external)",
        "hirid": "HiRID 1.1.1 (shadow, external)"}
N = len(SETS)

# Okabe-Ito
STYLE = {
    "supervised_ews": ("Supervised EWS", "#0072B2", "-"),
    "news2": ("NEWS2", "#D55E00", "--"),
    "mews": ("MEWS", "#CC79A7", "-."),
    "thresholds": ("Threshold rules", "#009E73", ":"),
    "resid_gbm_stable_l6": ("Residual monitor (stable GBM, lead 6)", "#E69F00", (0, (5, 1, 1, 1))),
    "trends": ("Trend rules", "#56B4E9", (0, (1, 1))),
}
ORDER = list(STYLE)

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight",
})


def r3(x: float) -> str:
    """Round half-up to 3 decimals, as in the numbers ledger (0.6355 -> 0.636)."""
    from decimal import Decimal, ROUND_HALF_UP
    return str(Decimal(str(x)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def load(ds: str, name: str) -> pd.DataFrame:
    return pd.read_csv(PKG / ds / name)


def check(ds: str) -> dict:
    return json.loads((PKG / ds / "check.json").read_text())


def save(fig, stem: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"{stem}.{ext}", dpi=300)
    plt.close(fig)


def fig_roc() -> None:
    fig, axes = plt.subplots(1, N, figsize=(10.2, 3.9), sharey=True)
    for ax, (ds, title) in zip(axes, SETS.items()):
        roc = load(ds, "roc.csv")
        c = check(ds)
        auc = c.get("hourly_auroc_test") or c.get("hourly_auroc")
        for d in ORDER:
            g = roc[roc.detector == d]
            if g.empty:
                continue
            lab, col, ls = STYLE[d]
            ax.plot(g.fpr, g.tpr, color=col, ls=ls, lw=1.4, label=f"{lab} ({r3(auc[d])})")
        ax.plot([0, 1], [0, 1], color="0.6", lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("False-positive rate (hourly)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), title="Hourly AUROC",
                  title_fontsize=7.5, frameon=False)
    axes[0].set_ylabel("Sensitivity (hourly)")
    fig.suptitle("Hourly ROC curves, event within 6 h", y=1.0)
    save(fig, "fig_roc")


def fig_budget() -> None:
    fig, axes = plt.subplots(2, N, figsize=(10.2, 5.8), sharex=True)
    for j, (ds, title) in enumerate(SETS.items()):
        b = load(ds, "budget_curve.csv")
        for d in ORDER:
            g = b[b.detector == d].sort_values("budget")
            if g.empty:
                continue
            lab, col, ls = STYLE[d]
            axes[0, j].plot(g.alerts_per_patient_day, g.sensitivity, color=col, ls=ls, lw=1.4, marker="o",
                            ms=2.5, label=lab)
            axes[1, j].plot(g.alerts_per_patient_day, g.ppv, color=col, ls=ls, lw=1.4, marker="o", ms=2.5)
        for i in range(2):
            axes[i, j].axvline(0.5, color="0.4", lw=0.8, ls=":")
        axes[0, j].set_title(title)
        axes[0, j].set_ylim(0, 1)
        axes[1, j].set_xlabel("Achieved alerts per patient-day")
    axes[0, 0].set_ylabel("Event sensitivity (6-h window)")
    axes[1, 0].set_ylabel("Positive predictive value")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Sensitivity and PPV across alert budgets (dotted line: primary budget, 0.5)", y=1.0)
    save(fig, "fig_budget")


def fig_lead_time() -> None:
    dets = ["supervised_ews", "news2", "resid_gbm_stable_l6"]
    measures = {"lead_window": "Alert within the 6 h before the event",
                "lead_24": "First alert in the 24 h before the event"}
    fig, axes = plt.subplots(2, N, figsize=(10.2, 5.4))
    for j, (ds, title) in enumerate(SETS.items()):
        lt = load(ds, "lead_time.csv")
        for i, (m, mlab) in enumerate(measures.items()):
            ax = axes[i, j]
            w = 0.8 / len(dets)
            for k, d in enumerate(dets):
                g = lt[(lt.detector == d) & (lt.measure == m)].sort_values("bin_lo_h")
                lab, col, _ = STYLE[d]
                width = (g.bin_hi_h - g.bin_lo_h)
                share = g.patients / g.events_total  # share of all events in analysis
                x = g.bin_lo_h + width * (0.1 + w * k)
                ax.bar(x, share.fillna(0), width=width * w, align="edge", color=col,
                       label=lab, edgecolor="none")
                sup = g[g.suppressed.astype(str) == "True"]
                if not sup.empty:
                    ax.bar(sup.bin_lo_h + (sup.bin_hi_h - sup.bin_lo_h) * (0.1 + w * k), 0.004,
                           width=(sup.bin_hi_h - sup.bin_lo_h) * w, align="edge", color="none",
                           edgecolor=col, hatch="////", lw=0.5)
            ax.set_title(f"{title}\n{mlab}", fontsize=8.5)
            ax.set_xlabel("Hours before the event")
            ax.set_ylabel("Share of events")
    fig.suptitle("Warning time for detected events at 0.5 alerts per patient-day", y=1.01)
    fig.tight_layout()
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h[:len(dets)], l[:len(dets)], loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.05))
    save(fig, "fig_lead_time")


def fig_calibration() -> None:
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    cols = {"mimic_test": ("#0072B2", "o"), "eicu": ("#D55E00", "s"), "hirid": ("#009E73", "^")}
    lo_all, hi_all = [], []
    for ds, title in SETS.items():
        c = load(ds, "calibration.csv")
        col, mk = cols[ds]
        yerr = [c.observed - c.observed_lo, c.observed_hi - c.observed]
        ax.errorbar(c.mean_predicted, c.observed, yerr=yerr, fmt=mk, ms=3.5, color=col, lw=0.8,
                    capsize=1.5, label=title)
        lo_all += [c.mean_predicted.min(), c.observed_lo.min()]
        hi_all += [c.mean_predicted.max(), c.observed_hi.max()]
    lo, hi = max(min(lo_all) * 0.7, 1e-5), max(hi_all) * 1.3
    ax.plot([lo, hi], [lo, hi], color="0.5", lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Mean predicted risk (isotonic, fitted on MIMIC calib)")
    ax.set_ylabel("Observed event rate within 6 h (Wilson 95% CI)")
    ax.set_title("Supervised EWS calibration, 20 quantile bins")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "fig_calibration")


def fig_hospital() -> None:
    h = load("eicu", "per_hospital_auroc.csv")
    diff = h.supervised_ews_hourly_auroc - h.news2_hourly_auroc
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5), gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axes[0]
    ax.scatter(h.news2_hourly_auroc, h.supervised_ews_hourly_auroc, s=8 + h.events / 25, color="#0072B2",
               alpha=0.6, edgecolor="none")
    lo, hi = 0.4, 1.0
    ax.plot([lo, hi], [lo, hi], color="0.5", lw=0.8)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("NEWS2 hourly AUROC")
    ax.set_ylabel("Supervised EWS hourly AUROC")
    ax.set_title("Per hospital (marker area ~ events)")
    ax = axes[1]
    ax.hist(diff, bins=24, color="#0072B2", alpha=0.85, edgecolor="white", lw=0.4)
    ax.axvline(0, color="#D55E00", lw=1.2, ls="--")
    ax.set_xlabel("EWS − NEWS2 hourly AUROC")
    ax.set_ylabel("Hospitals")
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_title("Difference per hospital")
    fig.suptitle("eICU-CRD: hospitals with at least 20 events", y=1.02)
    fig.tight_layout()
    save(fig, "fig_per_hospital")


def fig_pr() -> None:
    fig, axes = plt.subplots(1, N, figsize=(10.2, 3.4), sharey=True)
    for ax, (ds, title) in zip(axes, SETS.items()):
        pr = load(ds, "pr.csv")
        for d in ORDER:
            g = pr[pr.detector == d]
            if g.empty:
                continue
            lab, col, ls = STYLE[d]
            ax.plot(g.recall, g.precision, color=col, ls=ls, lw=1.3, label=lab)
        prev = pr.prevalence.iloc[0]
        ax.axhline(prev, color="0.5", lw=0.8)
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("Recall (hourly)")
    axes[0].set_ylabel("Precision (log scale); grey line = prevalence")
    axes[0].legend(frameon=False, loc="upper right")
    save(fig, "figS_pr")


if __name__ == "__main__":
    fig_roc()
    fig_budget()
    fig_lead_time()
    fig_calibration()
    fig_hospital()
    fig_pr()
    print("written to", HERE)
