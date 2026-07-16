#!/usr/bin/env python3
"""
E4 — Score-Distribution Analysis (regime-aware).

Per (regime, dataset):
  a) Histogram panel: benign vs threat terminal_confidence (2×2 grid)
  b) Overlap table: overlap_coeff, KS, Wasserstein, mean/std per class
  c) Selection effect (hardened only): benign-all vs benign-escalated vs threat
  d) Cross-dataset distance (CIC vs UNSW), per regime, class-separated
  e) Ceiling accumulation: fraction at ==0.98 and ==0.02 per class/subset
  f) Reliability diagram per (regime, dataset)

Expected input:
    results/E0_score_dump/scores.parquet

Run:
    python experiments/Q2_revision/E4_score_distribution.py
"""

from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (
    IEEE_DOUBLE_COL,
    IEEE_SINGLE_COL,
    ensure_dir,
    get_project_root,
    load_scores,
    save_figure,
    save_table,
    set_seed,
)
import matplotlib.pyplot as plt


# =========================================================================
# Helpers
# =========================================================================

def wasserstein_1d(a: np.ndarray, b: np.ndarray) -> float:
    return float(sp_stats.wasserstein_distance(a, b))

def ks_distance(a: np.ndarray, b: np.ndarray) -> float:
    stat, _ = sp_stats.ks_2samp(a, b)
    return float(stat)

def overlap_coefficient(a: np.ndarray, b: np.ndarray, bins: int = 100) -> float:
    lo = min(a.min(), b.min())
    hi = max(a.max(), b.max())
    edges = np.linspace(lo, hi, bins + 1)
    ha, _ = np.histogram(a, bins=edges, density=True)
    hb, _ = np.histogram(b, bins=edges, density=True)
    width = edges[1] - edges[0]
    return float(np.sum(np.minimum(ha, hb)) * width)

def reliability_curve(conf, y, n_bins=10):
    edges = np.linspace(0, 1, n_bins + 1)
    mids, probs, counts = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf >= lo) & (conf < hi) if hi < 1.0 else (conf >= lo) & (conf <= hi)
        cnt = mask.sum()
        if cnt == 0:
            continue
        mids.append((lo + hi) / 2)
        probs.append(y[mask].mean())
        counts.append(cnt)
    return np.array(mids), np.array(probs), np.array(counts)


# =========================================================================
# Main
# =========================================================================

def run_e4(scores_path: str, output_dir: Path) -> None:
    set_seed(42)
    full_df = load_scores(scores_path, regime=None)  # all regimes
    regimes = sorted(full_df["regime"].unique())
    datasets = sorted(full_df["dataset"].unique())

    # =================================================================
    # A) Histogram panel: regime × dataset (2×2 grid per regime)
    # =================================================================
    for regime in regimes:
        df = full_df[full_df["regime"] == regime]
        ncols = len(datasets)
        fig, axes = plt.subplots(2, ncols, figsize=(IEEE_DOUBLE_COL, 3.5),
                                 sharex=True, sharey="row")
        if ncols == 1:
            axes = axes.reshape(2, 1)

        for j, ds in enumerate(datasets):
            sub = df[df["dataset"] == ds]
            benign = sub[sub["y_true"] == 0]["terminal_confidence"].values
            threat = sub[sub["y_true"] == 1]["terminal_confidence"].values
            bins = np.linspace(0, 1, 41)

            ax_b = axes[0, j]
            ax_b.hist(benign, bins=bins, alpha=0.7, color="#0072B2",
                      density=True, label="Benign", edgecolor="white", linewidth=0.3)
            ax_b.set_title(f"{ds}\nBenign (n={len(benign)})", fontsize=7)
            ax_b.legend(fontsize=6)

            ax_t = axes[1, j]
            ax_t.hist(threat, bins=bins, alpha=0.7, color="#D55E00",
                      density=True, label="Threat", edgecolor="white", linewidth=0.3)
            ax_t.set_title(f"Threat (n={len(threat)})", fontsize=7)
            ax_t.set_xlabel("Terminal Confidence")
            ax_t.legend(fontsize=6)

        axes[0, 0].set_ylabel("Density")
        axes[1, 0].set_ylabel("Density")
        fig.suptitle(f"Score Distributions [{regime}]", fontsize=9, y=1.02)
        fig.tight_layout()
        save_figure(fig, output_dir / f"histogram_panel_{regime}")
        print(f"[E4] histogram_panel_{regime} saved.")

    # =================================================================
    # B) Overlap table: per (regime, dataset)
    # =================================================================
    overlap_rows: List[Dict] = []
    for regime in regimes:
        df = full_df[full_df["regime"] == regime]
        for ds in datasets:
            sub = df[df["dataset"] == ds]
            benign = sub[sub["y_true"] == 0]["terminal_confidence"].values
            threat = sub[sub["y_true"] == 1]["terminal_confidence"].values
            if len(benign) == 0 or len(threat) == 0:
                continue
            overlap_rows.append({
                "regime": regime,
                "dataset": ds,
                "overlap_coeff": overlap_coefficient(benign, threat),
                "KS_benign_vs_threat": ks_distance(benign, threat),
                "W1_benign_vs_threat": wasserstein_1d(benign, threat),
                "benign_mean": benign.mean(),
                "benign_std": benign.std(),
                "threat_mean": threat.mean(),
                "threat_std": threat.std(),
                "n_benign": len(benign),
                "n_threat": len(threat),
            })

    overlap_df = pd.DataFrame(overlap_rows)
    save_table(overlap_df, output_dir / "overlap_stats")
    print("\n[E4] overlap_stats:")
    print(overlap_df.to_string(index=False, float_format="%.4f"))

    # =================================================================
    # C) SELECTION EFFECT (hardened only): benign-all vs benign-escalated vs threat
    # =================================================================
    sel_rows: List[Dict] = []
    for regime in regimes:
        df = full_df[full_df["regime"] == regime]
        for ds in datasets:
            sub = df[df["dataset"] == ds]
            benign_all = sub[sub["y_true"] == 0]["terminal_confidence"].values
            benign_esc = sub[(sub["y_true"] == 0) &
                            (sub["base_action"] == "escalate")]["terminal_confidence"].values
            threat = sub[sub["y_true"] == 1]["terminal_confidence"].values

            if len(benign_all) == 0 or len(threat) == 0:
                continue

            row = {
                "regime": regime,
                "dataset": ds,
                "n_benign_all": len(benign_all),
                "n_benign_escalated": len(benign_esc),
                "n_threat": len(threat),
                "benign_all_mean": benign_all.mean(),
                "benign_all_std": benign_all.std(),
                "threat_mean": threat.mean(),
                "threat_std": threat.std(),
            }

            if len(benign_esc) >= 2:
                row["benign_esc_mean"] = benign_esc.mean()
                row["benign_esc_std"] = benign_esc.std()
                row["overlap_be_vs_threat"] = overlap_coefficient(benign_esc, threat)
                row["KS_be_vs_threat"] = ks_distance(benign_esc, threat)
                row["W1_be_vs_threat"] = wasserstein_1d(benign_esc, threat)
                row["overlap_benign_all_vs_threat"] = overlap_coefficient(benign_all, threat)
            else:
                row["benign_esc_mean"] = np.nan
                row["benign_esc_std"] = np.nan
                row["overlap_be_vs_threat"] = np.nan
                row["KS_be_vs_threat"] = np.nan
                row["W1_be_vs_threat"] = np.nan
                row["overlap_benign_all_vs_threat"] = overlap_coefficient(benign_all, threat) if len(benign_all) >= 2 else np.nan

            sel_rows.append(row)

    sel_df = pd.DataFrame(sel_rows)
    save_table(sel_df, output_dir / "selection_effect")
    print("\n[E4] selection_effect:")
    print(sel_df.to_string(index=False, float_format="%.4f"))

    # --- Selection effect figure (hardened only) ---
    for ds in datasets:
        for regime in regimes:
            sub = full_df[(full_df["regime"] == regime) & (full_df["dataset"] == ds)]
            benign_all = sub[sub["y_true"] == 0]["terminal_confidence"].values
            benign_esc = sub[(sub["y_true"] == 0) &
                            (sub["base_action"] == "escalate")]["terminal_confidence"].values
            threat = sub[sub["y_true"] == 1]["terminal_confidence"].values

            if len(benign_esc) < 5:
                continue  # not enough for meaningful histogram

            fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL, 3.0))
            bins = np.linspace(0, 1, 41)
            ax.hist(benign_all, bins=bins, density=True, alpha=0.4,
                    color="#0072B2", label=f"Benign-all (n={len(benign_all)})")
            ax.hist(benign_esc, bins=bins, density=True, alpha=0.6,
                    color="#E69F00", label=f"Benign-escalated (n={len(benign_esc)})")
            ax.hist(threat, bins=bins, density=True, alpha=0.4,
                    color="#D55E00", label=f"Threat (n={len(threat)})")
            ax.set_xlabel("Terminal Confidence")
            ax.set_ylabel("Density")
            ax.set_title(f"{ds} [{regime}] — Selection Effect")
            ax.legend(fontsize=6)
            ax.grid(alpha=0.2)
            fig.tight_layout()
            fname = f"selection_effect_{regime}_{ds.replace('-', '_')}"
            save_figure(fig, output_dir / fname)
            print(f"[E4] {fname} saved.")

    # =================================================================
    # D) Cross-dataset distance table (per regime)
    # =================================================================
    dist_rows: List[Dict] = []
    for regime in regimes:
        df = full_df[full_df["regime"] == regime]
        for ds_a, ds_b in combinations(datasets, 2):
            for label_class, class_val in [("benign", 0), ("threat", 1)]:
                a = df[(df["dataset"] == ds_a) & (df["y_true"] == class_val)]["terminal_confidence"].values
                b = df[(df["dataset"] == ds_b) & (df["y_true"] == class_val)]["terminal_confidence"].values
                if len(a) == 0 or len(b) == 0:
                    continue
                dist_rows.append({
                    "regime": regime,
                    "dataset_A": ds_a,
                    "dataset_B": ds_b,
                    "class": label_class,
                    "KS_distance": ks_distance(a, b),
                    "Wasserstein_1": wasserstein_1d(a, b),
                    "n_A": len(a),
                    "n_B": len(b),
                })

    dist_df = pd.DataFrame(dist_rows)
    save_table(dist_df, output_dir / "distance_table")
    print("\n[E4] distance_table:")
    print(dist_df.to_string(index=False, float_format="%.4f"))

    # =================================================================
    # E) Ceiling accumulation report
    # =================================================================
    ceil_rows: List[Dict] = []
    for regime in regimes:
        df = full_df[full_df["regime"] == regime]
        for ds in datasets:
            sub = df[df["dataset"] == ds]
            for subset_name, subset_mask in [
                ("benign", sub["y_true"] == 0),
                ("threat", sub["y_true"] == 1),
                ("benign_escalated", (sub["y_true"] == 0) & (sub["base_action"] == "escalate")),
            ]:
                vals = sub.loc[subset_mask, "terminal_confidence"].values
                n = len(vals)
                if n == 0:
                    continue
                ceil_rows.append({
                    "regime": regime,
                    "dataset": ds,
                    "subset": subset_name,
                    "n": n,
                    "frac_eq_098": (vals == 0.98).sum() / n,
                    "frac_eq_002": (vals == 0.02).sum() / n,
                    "frac_ge_095": (vals >= 0.95).sum() / n,
                    "frac_le_005": (vals <= 0.05).sum() / n,
                    "mean": vals.mean(),
                    "std": vals.std(),
                })

    ceil_df = pd.DataFrame(ceil_rows)
    save_table(ceil_df, output_dir / "ceiling_accumulation")
    print("\n[E4] ceiling_accumulation:")
    print(ceil_df.to_string(index=False, float_format="%.4f"))

    # =================================================================
    # F) Reliability diagrams (per regime × dataset)
    # =================================================================
    for regime in regimes:
        df = full_df[full_df["regime"] == regime]
        ncols = len(datasets)
        fig, axes2 = plt.subplots(1, ncols, figsize=(IEEE_DOUBLE_COL, 2.5), sharey=True)
        if ncols == 1:
            axes2 = [axes2]

        for j, ds in enumerate(datasets):
            sub = df[df["dataset"] == ds]
            conf = sub["terminal_confidence"].values
            y = sub["y_true"].values
            mids, probs, counts = reliability_curve(conf, y)

            ax = axes2[j]
            ax.bar(mids, probs, width=0.08, alpha=0.7, color="#0072B2",
                   edgecolor="white", linewidth=0.5)
            ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
            ax.set_xlabel("Mean predicted confidence")
            ax.set_title(f"{ds} [{regime}]", fontsize=8)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)

        axes2[0].set_ylabel("Fraction positive")
        fig.suptitle(f"Reliability Diagrams [{regime}]", fontsize=9, y=1.02)
        fig.tight_layout()
        save_figure(fig, output_dir / f"reliability_diagram_{regime}")
        print(f"[E4] reliability_diagram_{regime} saved.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="E4 — Score-Distribution Analysis"
    )
    parser.add_argument("--scores", default=None)
    parser.add_argument("--output-dir", default="results/E4_distribution")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = get_project_root()
    out = ensure_dir(root / args.output_dir)
    scores = args.scores or str(root / "results/E0_score_dump/scores.parquet")

    if args.dry_run:
        print("=== DRY RUN: E4 ===")
        print(f"  Input:   {scores}")
        print(f"  Output:  {out}/")
        sys.exit(0)

    run_e4(scores, out)
    print(f"\n[E4] Done. Results in {out}/")
