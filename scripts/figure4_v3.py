#!/usr/bin/env python3
"""
figure4_v3.py — Figure 4 with Beta(n_b+1-k, k) reference curve.

Panel A: LR/CIC-2017 holdout, α=0.05, full benign pool, x=n_b
  - Conformal (observed)
  - Validation-tuned (observed)
  - Eq. 9 prediction (dashed grey)

Panel B: RL hardened/CIC-IDS2018, n_b=25, x=α
  - Conformal, Validation-tuned bars
  - Eq. 9 prediction (dashed marker above each group)

Usage:
    python experiments/Q2_revision/figure4_v3.py \
        --repo-root .
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =========================================================================
# Style (exact match to figure4_v2_full_benign)
# =========================================================================
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7,
    "figure.dpi": 600,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})

DOUBLE_COL = 7.0
C_CONFORMAL = "#0072B2"
C_VALTUNE = "#E69F00"
C_BETA = "#888888"


def beta_pred(n_b: int, alpha: float) -> float:
    k = math.ceil((1 - alpha) * (n_b + 1))
    if k > n_b:
        return float("nan")
    a_param = n_b + 1 - k
    b_param = k
    return 1.0 - sp_stats.beta.cdf(alpha, a_param, b_param)


def main():
    parser = argparse.ArgumentParser(description="T7 — Figure 4 v3")
    parser.add_argument("--repo-root", default=None)
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()

    ROOT = Path(args.repo_root) if args.repo_root else Path(__file__).resolve().parent.parent.parent
    RESULTS = ROOT / args.results_dir

    t5_path = RESULTS / "paper_tables/table5_v2_full_benign.csv"
    if not t5_path.exists():
        print(f"FATAL: {t5_path} not found"); sys.exit(1)

    t5 = pd.read_csv(t5_path)

    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL, 2.6))

    # =================================================================
    # Panel A: LR/CIC-2017, α=0.05, n_b sweep
    # =================================================================
    ax = axes[0]
    sub_a = t5[(t5["context"] == "LR/CIC-IDS2017-holdout") & (t5["alpha"] == 0.05)]

    # Conformal
    conf = sub_a[sub_a["method"] == "conformal"].sort_values("n_cal")
    conf_valid = conf.dropna(subset=["cond_overshoot"])
    if len(conf_valid) > 0:
        ax.plot(conf_valid["n_cal"], conf_valid["cond_overshoot"],
                marker="o", ms=4, lw=1.5, color=C_CONFORMAL, label="Conformal", zorder=3)

    # Validation-tuned
    vt = sub_a[sub_a["method"] == "validation_tuned"].sort_values("n_cal")
    vt_valid = vt.dropna(subset=["cond_overshoot"])
    if len(vt_valid) > 0:
        ax.plot(vt_valid["n_cal"], vt_valid["cond_overshoot"],
                marker="o", ms=4, lw=1.5, color=C_VALTUNE, label="Validation-tuned", zorder=3)

    # Beta reference
    n_bs = sorted(sub_a["n_cal"].unique())
    beta_vals = [(nb, beta_pred(nb, 0.05)) for nb in n_bs]
    beta_valid = [(nb, v) for nb, v in beta_vals if not np.isnan(v)]
    if beta_valid:
        bx, by = zip(*beta_valid)
        ax.plot(bx, by, ls="--", lw=1.2, color=C_BETA, marker="",
                label=r"$\mathrm{Beta}(n_b\!+\!1\!-\!k,\, k)$ prediction", zorder=2)

    ax.set_xlabel("Calibration set size ($n_{b}$)")
    ax.set_ylabel("Cond. overshoot (pass-rate > α)")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(frameon=False, fontsize=6)
    ax.grid(alpha=0.15)
    ax.text(0.02, 0.98, "A", transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="top")

    # =================================================================
    # Panel B: RL hardened CIC, n_b=25, α sweep (bars + Beta markers)
    # =================================================================
    ax = axes[1]
    sub_b = t5[(t5["context"] == "RL/hardened/CIC-IDS2018") & (t5["n_cal"] == 25)]
    alphas = [0.05, 0.10, 0.15, 0.20]

    method_map = {
        "conformal": (C_CONFORMAL, "Conformal"),
        "validation_tuned": (C_VALTUNE, "Validation-tuned"),
    }
    n_methods = len(method_map)
    x = np.arange(len(alphas))
    bar_w = 0.75 / max(n_methods, 1)
    offsets = np.linspace(-(n_methods - 1) * bar_w / 2,
                          (n_methods - 1) * bar_w / 2, n_methods)

    for j, (method, (color, label)) in enumerate(method_map.items()):
        vals = []
        for a in alphas:
            row = sub_b[(sub_b["method"] == method) & (sub_b["alpha"] == a)]
            if len(row) > 0:
                v = row.iloc[0]["cond_overshoot"]
                vals.append(float(v) if not pd.isna(v) else 0)
            else:
                vals.append(0)
        ax.bar(x + offsets[j], vals, bar_w,
               color=color, alpha=0.85, label=label)

    # Beta reference markers: horizontal ticks centered on each α group
    beta_ref_plotted = False
    for i, a in enumerate(alphas):
        bp = beta_pred(25, a)
        if not np.isnan(bp):
            lbl = r"$\mathrm{Beta}$ prediction" if not beta_ref_plotted else None
            ax.plot([x[i] - 0.22, x[i] + 0.22], [bp, bp],
                    ls="--", lw=1.5, color=C_BETA, zorder=4, label=lbl)
            beta_ref_plotted = True

    ax.set_xticks(x)
    ax.set_xticklabels([f"α={a}" for a in alphas])
    ax.set_ylabel("Cond. overshoot")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(frameon=False, fontsize=6)
    ax.grid(alpha=0.15, axis="y")
    ax.text(0.02, 0.98, "B", transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="top")

    fig.tight_layout()

    out_dir = RESULTS / "paper_figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "figure4_v3.pdf", dpi=600, bbox_inches="tight")
    fig.savefig(out_dir / "figure4_v3.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ figure4_v3.pdf/png saved to {out_dir}")


if __name__ == "__main__":
    main()
