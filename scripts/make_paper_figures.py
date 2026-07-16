#!/usr/bin/env python3
"""
make_paper_figures.py — Generate all paper figures from existing results.

No experiment re-running. Reads only from results/ csv/parquet files.

Outputs → results/paper_figures/
    Fig2_score_band.pdf/.png
    Fig3_selection_effect.pdf/.png
    Fig4_calibration_reliability.pdf/.png
    Fig5_band_inflation.pdf/.png
    Fig6_operator_dial.pdf/.png

Run:
    python experiments/Q2_revision/make_paper_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ensure_dir, get_project_root, set_seed

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =========================================================================
# Global style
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

SINGLE_COL = 3.5
DOUBLE_COL = 7.0

# Colorblind-safe palette (consistent across all figures)
C_BENIGN      = "#0072B2"   # blue
C_THREAT      = "#D55E00"   # vermillion
C_BENIGN_ESC  = "#CC79A7"   # reddish-purple
C_BAND_FILL   = "#999999"   # grey
C_CONFORMAL   = "#0072B2"   # blue
C_VALTUNE     = "#E69F00"   # orange
C_PLATT       = "#009E73"   # green

ROOT = get_project_root()


def _save(fig, name: str, out_dir: Path) -> None:
    """Save figure as PDF + PNG at 600 dpi."""
    fig.savefig(out_dir / f"{name}.pdf", dpi=600, bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {name}.pdf/png")


def _require(path: Path) -> Path:
    """Assert file exists, exit with message otherwise."""
    if not path.exists():
        print(f"  ✗ MISSING: {path}")
        sys.exit(1)
    return path


# =========================================================================
# Fig 2 — Score distributions with deferral band
# =========================================================================

def make_fig2(out_dir: Path) -> None:
    print("\n[Fig2] Score Band (RL hardened, α=β=0.01)")

    scores_path = _require(ROOT / "results/E0_score_dump/scores.parquet")
    e11_path = _require(ROOT / "results/E11_deferral_band/deferral_band_table.csv")

    scores = pd.read_parquet(scores_path)
    e11 = pd.read_csv(e11_path)
    hardened = scores[scores["regime"] == "hardened"]

    # Get mean thresholds from E11 (α=0.01, β=0.01, hardened)
    e11_h = e11[(e11["source"] == "RL") & (e11["subset"] == "hardened") &
                (e11["alpha"] == 0.01) & (e11["beta"] == 0.01)]
    if len(e11_h) == 0:
        print("  ✗ E11 row for RL/hardened α=β=0.01 not found"); return
    theta_h = float(e11_h.iloc[0]["theta_high_mean"])
    theta_l = float(e11_h.iloc[0]["theta_low_mean"])

    datasets = ["CIC-IDS2018", "UNSW-NB15"]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL, 2.6))

    for ax, ds, panel in zip(axes, datasets, ["A", "B"]):
        sub = hardened[hardened["dataset"] == ds]
        benign = sub.loc[sub["y_true"] == 0, "terminal_confidence"].values
        threat = sub.loc[sub["y_true"] == 1, "terminal_confidence"].values
        bins = np.linspace(0, 1, 51)

        ax.hist(benign, bins=bins, density=True, alpha=0.55,
                color=C_BENIGN, label=f"Benign (n={len(benign)})")
        ax.hist(threat, bins=bins, density=True, alpha=0.55,
                color=C_THREAT, label=f"Threat (n={len(threat)})")

        # θ lines
        ax.axvline(theta_h, color="black", ls="--", lw=1.2, label=f"θ_high={theta_h:.3f}")
        ax.axvline(theta_l, color="black", ls=":", lw=1.2, label=f"θ_low={theta_l:.3f}")

        # Band shading
        if theta_l < theta_h:
            ax.axvspan(theta_l, theta_h, alpha=0.18, color=C_BAND_FILL, zorder=0)
            # Band stats
            band_mask = (sub["terminal_confidence"] >= theta_l) & \
                        (sub["terminal_confidence"] <= theta_h)
            n_band = int(band_mask.sum())
            band_threat = int((band_mask & (sub["y_true"] == 1)).sum())
            pct_band = n_band / max(len(sub), 1) * 100
            pct_threat = band_threat / max(n_band, 1) * 100
            y_top = ax.get_ylim()[1]
            ax.text((theta_l + theta_h) / 2, y_top * 0.85,
                    f"deferred: {pct_band:.0f}%\n(threat {pct_threat:.0f}%)",
                    ha="center", va="top", fontsize=6,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray",
                              alpha=0.85))

        ax.set_xlabel("Terminal confidence")
        ax.set_ylabel("Density")
        ax.set_xlim(-0.02, 1.02)
        ax.legend(frameon=False, fontsize=6, loc="upper left")
        ax.text(0.02, 0.98, panel, transform=ax.transAxes, fontsize=10,
                fontweight="bold", va="top")

        print(f"  Panel {panel} ({ds}): benign={len(benign)}, threat={len(threat)}")
        print(f"    Source: {scores_path}")

    fig.tight_layout()
    _save(fig, "Fig2_score_band", out_dir)


# =========================================================================
# Fig 3 — Selection effect
# =========================================================================

def make_fig3(out_dir: Path) -> None:
    print("\n[Fig3] Selection Effect")

    scores_path = _require(ROOT / "results/E0_score_dump/scores.parquet")
    e4_se_path = _require(ROOT / "results/E4_distribution/selection_effect.csv")
    e8_scores_path = _require(ROOT / "results/E8_classifiers/E8_scores.parquet")
    a2_ov_path = _require(ROOT / "results/A2_real_scores/e4_overlap_stats.csv")
    a2_se_path = _require(ROOT / "results/A2_real_scores/e4_selection_effect.csv")

    scores = pd.read_parquet(scores_path)
    e4_se = pd.read_csv(e4_se_path)
    e8_scores = pd.read_parquet(e8_scores_path)
    a2_ov = pd.read_csv(a2_ov_path)
    a2_se = pd.read_csv(a2_se_path)

    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL, 2.6))
    bins = np.linspace(0, 1, 51)

    # Panel A: RL hardened CIC
    ax = axes[0]
    rl_h_cic = scores[(scores["regime"] == "hardened") &
                      (scores["dataset"] == "CIC-IDS2018")]
    benign_all = rl_h_cic.loc[rl_h_cic["y_true"] == 0, "terminal_confidence"].values
    benign_esc = rl_h_cic.loc[(rl_h_cic["y_true"] == 0) &
                              (rl_h_cic["base_action"] == "escalate"),
                              "terminal_confidence"].values
    threat = rl_h_cic.loc[rl_h_cic["y_true"] == 1, "terminal_confidence"].values

    ax.hist(benign_all, bins=bins, density=True, alpha=0.4,
            color=C_BENIGN, label=f"Benign-all ({len(benign_all)})")
    ax.hist(benign_esc, bins=bins, density=True, alpha=0.65,
            color=C_BENIGN_ESC, label=f"Benign-esc ({len(benign_esc)})")
    ax.hist(threat, bins=bins, density=True, alpha=0.4,
            color=C_THREAT, label=f"Threat ({len(threat)})")

    # Overlap from E4
    row_rl = e4_se[(e4_se["regime"] == "hardened") &
                   (e4_se["dataset"] == "CIC-IDS2018")]
    if len(row_rl) > 0:
        ov = row_rl.iloc[0]["overlap_be_vs_threat"]
        ax.text(0.97, 0.97, f"OVL(BE,T)={ov:.3f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=6,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray",
                          alpha=0.85))

    ax.set_xlabel("Terminal confidence")
    ax.set_ylabel("Density")
    ax.set_xlim(-0.02, 1.02)
    ax.legend(frameon=False, fontsize=5.5, loc="upper left")
    ax.text(0.02, 0.98, "A", transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="top")
    print(f"  Panel A (RL hardened CIC): benign_all={len(benign_all)}, "
          f"benign_esc={len(benign_esc)}, threat={len(threat)}")

    # Panel B: real data — logistic_regression / CIC-IDS2017-holdout
    ax = axes[1]
    e8_lr = e8_scores[(e8_scores["model"] == "logistic_regression") &
                      (e8_scores["test_set"] == "CIC-IDS2017-holdout")]
    b_all = e8_lr.loc[e8_lr["y_true"] == 0, "terminal_confidence"].values
    b_esc = e8_lr.loc[(e8_lr["y_true"] == 0) &
                      (e8_lr["base_action"] == "escalate"),
                      "terminal_confidence"].values
    t_all = e8_lr.loc[e8_lr["y_true"] == 1, "terminal_confidence"].values

    ax.hist(b_all, bins=bins, density=True, alpha=0.4,
            color=C_BENIGN, label=f"Benign-all ({len(b_all)})")
    ax.hist(b_esc, bins=bins, density=True, alpha=0.65,
            color=C_BENIGN_ESC, label=f"Benign-esc ({len(b_esc)})")
    ax.hist(t_all, bins=bins, density=True, alpha=0.4,
            color=C_THREAT, label=f"Threat ({len(t_all)})")

    # Overlap from A2
    row_a2 = a2_se[(a2_se["model"] == "logistic_regression") &
                   (a2_se["test_set"] == "CIC-IDS2017-holdout") &
                   (a2_se["seen_filter"] == "all")]
    if len(row_a2) > 0 and "overlap_be_vs_threat" in row_a2.columns:
        ov = row_a2.iloc[0]["overlap_be_vs_threat"]
        ax.text(0.97, 0.97, f"OVL(BE,T)={ov:.3f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=6,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray",
                          alpha=0.85))

    ax.set_xlabel("Terminal confidence")
    ax.set_ylabel("Density")
    ax.set_xlim(-0.02, 1.02)
    ax.legend(frameon=False, fontsize=5.5, loc="upper left")
    ax.text(0.02, 0.98, "B", transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="top")
    print(f"  Panel B (LR/CIC2017-holdout): benign_all={len(b_all)}, "
          f"benign_esc={len(b_esc)}, threat={len(t_all)}")

    fig.tight_layout()
    _save(fig, "Fig3_selection_effect", out_dir)


# =========================================================================
# Fig 4 — Calibration reliability (cond_overshoot)
# =========================================================================

def make_fig4(out_dir: Path) -> None:
    print("\n[Fig4] Calibration Reliability")

    a2e3_path = _require(ROOT / "results/A2_real_scores/e3_sensitivity_table.csv")
    e3_path = _require(ROOT / "results/E3_sensitivity/sensitivity_table.csv")

    a2e3 = pd.read_csv(a2e3_path)
    e3 = pd.read_csv(e3_path)

    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL, 2.6))

    # Panel A: real data (LR / CIC2017-holdout), n_cal sweep, α=0.05
    ax = axes[0]
    sub_all = a2e3[(a2e3["model"] == "logistic_regression") &
                   (a2e3["test_set"] == "CIC-IDS2017-holdout") &
                   (a2e3["seen_filter"] == "all") &
                   (a2e3["alpha"] == 0.05)]

    # --- Diagnostic: n_cal=500 availability ---
    all_ncals = sorted(sub_all["n_cal"].unique())
    print(f"  [diag] A2 LR/CIC2017-holdout α=0.05 available n_cal: {all_ncals}")
    if 500 not in all_ncals:
        print(f"  [diag] n_cal=500 NOT in data — A2 experiment was run with "
              f"n_cal ∈ {{{', '.join(map(str, all_ncals))}}} only.")
    else:
        print(f"  [diag] n_cal=500 present — will be included.")

    # --- Diagnostic: Platt availability ---
    all_methods = sorted(sub_all["method"].unique())
    print(f"  [diag] Available methods: {all_methods}")
    has_platt = "platt" in all_methods
    if not has_platt:
        print(f"  [diag] Platt NOT in A2 real-data sensitivity table "
              f"(A2 only ran: {all_methods}). Omitted by design — "
              f"Platt calibration was evaluated only on RL data (E3).")
    else:
        print(f"  [diag] Platt present — will be included.")

    method_map = {
        "conformal": (C_CONFORMAL, "Conformal"),
        "validation_tuned": (C_VALTUNE, "Validation-tuned"),
    }
    if has_platt:
        method_map["platt"] = (C_PLATT, "Platt")

    for method, (color, label) in method_map.items():
        ms = sub_all[sub_all["method"] == method].sort_values("n_cal")
        if len(ms) > 0:
            ax.plot(ms["n_cal"], ms["cond_overshoot"],
                    marker="o", ms=4, lw=1.5, color=color, label=label)
            print(f"  Panel A: {label} — {len(ms)} n_cal points "
                  f"({sorted(ms['n_cal'].tolist())})")

    ax.set_xlabel("Calibration set size ($n_{cal}$)")
    ax.set_ylabel("Cond. overshoot (pass-rate > α)")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(frameon=False, fontsize=6)
    ax.grid(alpha=0.15)
    ax.text(0.02, 0.98, "A", transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="top")

    # Panel B: RL hardened CIC, n_cal=25, α sweep, grouped bar
    ax = axes[1]
    rl_sub = e3[(e3["regime"] == "hardened") &
                (e3["dataset"] == "CIC-IDS2018") &
                (e3["n_cal"] == 25)]
    alphas = [0.05, 0.10, 0.15, 0.20]
    # Build bar method list matching method_map; include platt if E3 has it
    rl_methods_avail = set(rl_sub["method"].unique())
    bar_method_map = {m: v for m, v in method_map.items()
                      if m in rl_methods_avail}
    # Ensure platt is included from E3 even if Panel A didn't have it
    if "platt" not in bar_method_map and "platt" in rl_methods_avail:
        bar_method_map["platt"] = (C_PLATT, "Platt")
    n_methods = len(bar_method_map)
    x = np.arange(len(alphas))
    bar_w = 0.75 / max(n_methods, 1)
    offsets = np.linspace(-(n_methods - 1) * bar_w / 2,
                          (n_methods - 1) * bar_w / 2, n_methods)

    for j, (method, (color, label)) in enumerate(bar_method_map.items()):
        vals = []
        for a in alphas:
            row = rl_sub[(rl_sub["method"] == method) & (rl_sub["alpha"] == a)]
            vals.append(float(row.iloc[0]["cond_overshoot"]) if len(row) > 0 else 0)
        ax.bar(x + offsets[j], vals, bar_w,
               color=color, alpha=0.85, label=label)

    ax.set_xticks(x)
    ax.set_xticklabels([f"α={a}" for a in alphas])
    ax.set_ylabel("Cond. overshoot")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(frameon=False, fontsize=6)
    ax.grid(alpha=0.15, axis="y")
    ax.text(0.02, 0.98, "B", transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="top")
    print(f"  Panel B: RL hardened CIC, n_cal=25, {len(alphas)} α values, "
          f"{n_methods} methods: {list(bar_method_map.keys())}")

    fig.tight_layout()
    _save(fig, "Fig4_calibration_reliability", out_dir)


# =========================================================================
# Fig 5 — Band inflation (4 models, in-dist vs cross)
# =========================================================================

def make_fig5(out_dir: Path) -> None:
    print("\n[Fig5] Band Inflation")

    e11_path = _require(ROOT / "results/E11_deferral_band/deferral_band_table.csv")
    e11 = pd.read_csv(e11_path)

    # α=β=0.01
    e11_ab = e11[(e11["alpha"] == 0.01) & (e11["beta"] == 0.01)]

    models = ["logistic_regression", "mlp", "random_forest", "xgboost"]
    model_labels = ["LR", "MLP", "RF", "XGB"]

    id_vals, cross_vals = [], []
    for m in models:
        # in-dist
        row_id = e11_ab[(e11_ab["source"] == "E8") &
                        (e11_ab["subset"] == f"{m}/CIC-IDS2017-holdout")]
        id_vals.append(float(row_id.iloc[0]["pct_band"] * 100) if len(row_id) > 0 else 0)
        # cross
        row_cd = e11_ab[(e11_ab["source"] == "E8") &
                        (e11_ab["subset"] == f"{m}/CIC-IDS2018-cross")]
        cross_vals.append(float(row_cd.iloc[0]["pct_band"] * 100) if len(row_cd) > 0 else 0)

    # RL hardened reference
    rl_row = e11_ab[(e11_ab["source"] == "RL") & (e11_ab["subset"] == "hardened")]
    rl_band = float(rl_row.iloc[0]["pct_band"] * 100) if len(rl_row) > 0 else 0

    fig, ax = plt.subplots(figsize=(SINGLE_COL, 2.8))
    x = np.arange(len(models))
    bar_w = 0.35

    bars_id = ax.bar(x - bar_w / 2, id_vals, bar_w, color=C_BENIGN, alpha=0.85,
                     label="In-dist (2017)")
    bars_cr = ax.bar(x + bar_w / 2, cross_vals, bar_w, color=C_THREAT, alpha=0.85,
                     label="Cross (2018)")
    ax.axhline(rl_band, color="black", ls="--", lw=1.0, alpha=0.6,
               label=f"RL hardened ({rl_band:.1f}%)")

    # Annotate zero in-dist bars
    for i, val in enumerate(id_vals):
        if val < 0.1:  # effectively zero
            ax.text(x[i] - bar_w / 2, 1.5, "0%\n(full auto.)",
                    ha="center", va="bottom", fontsize=5.5,
                    color=C_BENIGN, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(model_labels)
    ax.set_ylabel("Deferral band (%)")
    # Legend outside axes (top)
    ax.legend(frameon=False, fontsize=6, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), ncol=3)
    ax.grid(alpha=0.15, axis="y")

    for i in range(len(models)):
        print(f"  {model_labels[i]}: in-dist={id_vals[i]:.1f}%, "
              f"cross={cross_vals[i]:.1f}%")
    print(f"  RL hardened ref: {rl_band:.1f}%")

    fig.tight_layout()
    _save(fig, "Fig5_band_inflation", out_dir)


# =========================================================================
# Fig 6 — Operator dial (stacked bar)
# =========================================================================

def make_fig6(out_dir: Path) -> None:
    print("\n[Fig6] Operator Dial")

    e11_path = _require(ROOT / "results/E11_deferral_band/deferral_band_table.csv")
    e11 = pd.read_csv(e11_path)

    rl_h = e11[(e11["source"] == "RL") & (e11["subset"] == "hardened")]

    configs = [
        (0.01, 0.01), (0.01, 0.05), (0.05, 0.01), (0.05, 0.05), (0.10, 0.01),
    ]
    labels = [f"({a},{b})" for a, b in configs]

    auto_cls, deferred, auto_esc = [], [], []
    r_alpha, r_beta = [], []

    for a, b in configs:
        row = rl_h[(rl_h["alpha"] == a) & (rl_h["beta"] == b)]
        if len(row) == 0:
            auto_cls.append(0); deferred.append(0); auto_esc.append(0)
            r_alpha.append(np.nan); r_beta.append(np.nan)
            continue
        r = row.iloc[0]
        ac = r["pct_auto_cls"] * 100
        ae = r["pct_auto_esc"] * 100
        df = r["pct_band"] * 100
        auto_cls.append(ac)
        deferred.append(df)
        auto_esc.append(ae)
        r_alpha.append(r["realized_alpha_mean"])
        r_beta.append(r["realized_beta_mean"])

    fig, ax = plt.subplots(figsize=(DOUBLE_COL, 2.8))
    x = np.arange(len(configs))

    ax.bar(x, auto_cls, color=C_BENIGN, alpha=0.85, label="Auto-close")
    ax.bar(x, deferred, bottom=auto_cls, color=C_BAND_FILL, alpha=0.4,
           label="Deferred")
    bottoms = [ac + df for ac, df in zip(auto_cls, deferred)]
    ax.bar(x, auto_esc, bottom=bottoms, color=C_THREAT, alpha=0.85,
           label="Auto-escalate")

    # Labels inside deferred segment
    for i in range(len(configs)):
        a_real = r_alpha[i]
        b_real = r_beta[i]
        if not np.isnan(a_real):
            mid_y = auto_cls[i] + deferred[i] / 2
            ax.text(i, mid_y, f"α̂={a_real:.3f}\nβ̂={b_real:.3f}",
                    ha="center", va="center", fontsize=5,
                    color="black", style="italic")

    ax.set_xticks(x)
    ax.set_xticklabels([f"(α={a},\nβ={b})" for a, b in configs], fontsize=7)
    ax.set_ylabel("Allocation (%)")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=6, loc="upper left")
    ax.grid(alpha=0.15, axis="y")

    for i, (a, b) in enumerate(configs):
        print(f"  (α={a},β={b}): close={auto_cls[i]:.1f}%, "
              f"band={deferred[i]:.1f}%, esc={auto_esc[i]:.1f}%")

    fig.tight_layout()
    _save(fig, "Fig6_operator_dial", out_dir)


# =========================================================================
# Main
# =========================================================================

if __name__ == "__main__":
    set_seed(42)
    out_dir = ensure_dir(ROOT / "results" / "paper_figures")
    print(f"Output: {out_dir}/\n")

    make_fig2(out_dir)
    make_fig3(out_dir)
    make_fig4(out_dir)
    make_fig5(out_dir)
    make_fig6(out_dir)

    print(f"\n{'='*60}")
    print(f"All figures saved to {out_dir}/")
