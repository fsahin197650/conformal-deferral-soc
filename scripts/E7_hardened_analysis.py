#!/usr/bin/env python3
"""
E7 — Hardened Regime Conformal Gate Analysis (10 seeds, POOLED calibration).

METHODOLOGICAL NOTE — POOLED CALIBRATION:
    Per-seed calibration is infeasible in the hardened regime because each
    seed produces too few benign-escalated episodes for reliable threshold
    estimation.  Instead, benign-escalated scores are POOLED across all
    seeds WITHIN each dataset, then a single conformal threshold θ̂ is
    computed on the pooled calibration set and applied to every seed's
    test episodes.  This is documented as a limitation in the paper.

    The evaluation loop is:
        For each (dataset, α):
            1. Pool ALL benign-escalated scores across 10 seeds → compute θ̂
            2. For each seed: apply θ̂ to that seed's episodes → per-seed FPR/TPR/F1
            3. Report mean ± std over 10 seeds

Expected input:
    results/E0_score_dump/scores.parquet   — must contain regime='hardened'

Expected output:
    results/E7_hardened/table_IX.csv/.tex
    results/E7_hardened/table_IX_raw.csv
    results/E7_hardened/tradeoff_hardened_{dataset}.pdf/.png

Run:
    python experiments/Q2_revision/E7_hardened_analysis.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (
    ALPHA_SWEEP,
    IEEE_SINGLE_COL,
    METHOD_COLORS,
    SEEDS,
    apply_gate,
    compute_conformal_threshold,
    compute_metrics,
    ensure_dir,
    get_benign_escalated_scores,
    get_project_root,
    load_scores,
    save_figure,
    save_table,
    set_seed,
)
import matplotlib.pyplot as plt

THETA_GRID = np.round(np.arange(0.0, 1.005, 0.01), 4)


def run_e7(scores_path: str, output_dir: Path) -> None:
    set_seed(42)

    df = load_scores(scores_path, regime="hardened")
    if len(df) == 0:
        print("[E7] ERROR: No hardened regime data in scores.parquet.")
        sys.exit(1)

    datasets = sorted(df["dataset"].unique())
    available_seeds = sorted(df["seed"].unique())
    print(f"[E7] Hardened data: {len(df)} rows, "
          f"datasets={datasets}, seeds={available_seeds}")

    # =====================================================================
    # Table IX: base vs conformal (pooled calibration)
    # α ∈ {0.01, 0.05, 0.10, 0.15, 0.20}
    # =====================================================================
    table_rows: List[Dict] = []

    for ds in datasets:
        ds_df = df[df["dataset"] == ds]

        # --- Ungated (base) per seed ---
        for seed in available_seeds:
            seed_df = ds_df[ds_df["seed"] == seed]
            if len(seed_df) == 0:
                continue
            m = compute_metrics(seed_df["y_true"].values, seed_df["base_action"].values)
            table_rows.append({
                "dataset": ds, "method": "base", "alpha": "-",
                "seed": seed, "FPR": m["fpr"], "TPR": m["tpr"], "F1": m["f1"],
                "theta": np.nan, "n_cal_pooled": 0,
            })

        # --- Conformal gate: POOLED calibration ---
        # Pool all benign-escalated scores across seeds for this dataset
        be_pooled = get_benign_escalated_scores(ds_df)
        print(f"[E7] {ds}: pooled benign-escalated = {len(be_pooled)}")

        for alpha in ALPHA_SWEEP:
            theta_hat = compute_conformal_threshold(be_pooled, alpha)
            is_inf = np.isinf(theta_hat)

            for seed in available_seeds:
                seed_df = ds_df[ds_df["seed"] == seed]
                if len(seed_df) == 0:
                    continue

                if is_inf:
                    # All escalations blocked
                    table_rows.append({
                        "dataset": ds, "method": "conformal", "alpha": alpha,
                        "seed": seed, "FPR": 0.0, "TPR": 0.0, "F1": 0.0,
                        "theta": float("inf"), "n_cal_pooled": len(be_pooled),
                    })
                else:
                    final = apply_gate(
                        seed_df["base_action"].values,
                        seed_df["terminal_confidence"].values,
                        theta_hat,
                    )
                    m = compute_metrics(seed_df["y_true"].values, final)
                    table_rows.append({
                        "dataset": ds, "method": "conformal", "alpha": alpha,
                        "seed": seed, "FPR": m["fpr"], "TPR": m["tpr"], "F1": m["f1"],
                        "theta": theta_hat, "n_cal_pooled": len(be_pooled),
                    })

    raw_df = pd.DataFrame(table_rows)

    # Aggregate: mean ± std per (dataset, method, alpha)
    agg_rows: List[Dict] = []
    for (ds, method, alpha), grp in raw_df.groupby(["dataset", "method", "alpha"]):
        agg_rows.append({
            "dataset": ds, "method": method, "alpha": alpha,
            "FPR_mean": grp["FPR"].mean(), "FPR_std": grp["FPR"].std(),
            "TPR_mean": grp["TPR"].mean(), "TPR_std": grp["TPR"].std(),
            "F1_mean": grp["F1"].mean(), "F1_std": grp["F1"].std(),
            "n_seeds": len(grp),
            "theta": grp["theta"].iloc[0] if method == "conformal" else np.nan,
            "n_cal_pooled": int(grp["n_cal_pooled"].iloc[0]) if method == "conformal" else 0,
        })

    agg_df = pd.DataFrame(agg_rows)
    save_table(agg_df, output_dir / "table_IX")
    print("\n=== E7 — Hardened Table IX (pooled calibration) ===")
    print(agg_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    raw_df.to_csv(output_dir / "table_IX_raw.csv", index=False)

    # =====================================================================
    # Trade-off curves
    # =====================================================================
    for ds in datasets:
        ds_df = df[df["dataset"] == ds]
        if len(ds_df) == 0:
            continue

        sweep_fpr, sweep_tpr = [], []
        for theta in THETA_GRID:
            final = apply_gate(
                ds_df["base_action"].values,
                ds_df["terminal_confidence"].values,
                theta,
            )
            m = compute_metrics(ds_df["y_true"].values, final)
            sweep_fpr.append(m["fpr"])
            sweep_tpr.append(m["tpr"])

        fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL, 3.0))
        ax.plot(sweep_fpr, sweep_tpr, "-", color="#333333",
                linewidth=1.2, alpha=0.6, label="Threshold sweep")

        be_all = get_benign_escalated_scores(ds_df)
        colors = {0.01: "#D55E00", 0.05: "#0072B2", 0.10: "#56B4E9",
                  0.15: "#009E73", 0.20: "#E69F00"}
        for alpha in ALPHA_SWEEP:
            theta_c = compute_conformal_threshold(be_all, alpha)
            if np.isinf(theta_c):
                continue
            final_c = apply_gate(
                ds_df["base_action"].values,
                ds_df["terminal_confidence"].values,
                theta_c,
            )
            m_c = compute_metrics(ds_df["y_true"].values, final_c)
            ax.plot(m_c["fpr"], m_c["tpr"], "D",
                    color=colors.get(alpha, "#333333"), markersize=7,
                    markeredgecolor="black", markeredgewidth=0.5,
                    label=f"Conformal α={alpha}", zorder=5)

        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
        ax.set_title(f"{ds} [hardened, pooled cal]")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=5)
        ax.grid(alpha=0.3)
        ax.set_aspect("equal")

        fname = f"tradeoff_hardened_{ds.replace('-', '_')}"
        save_figure(fig, output_dir / fname)
        print(f"[E7] Figure: {fname}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="E7 — Hardened Regime Conformal Gate Analysis (pooled cal)"
    )
    parser.add_argument("--scores", default=None)
    parser.add_argument("--output-dir", default="results/E7_hardened")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = get_project_root()
    out = ensure_dir(root / args.output_dir)
    scores = args.scores or str(root / "results/E0_score_dump/scores.parquet")

    if args.dry_run:
        print("=== DRY RUN: E7 ===")
        print(f"  Input:  {scores}")
        print(f"  Output: {out}/")
        sys.exit(0)

    run_e7(scores, out)
    print(f"\n[E7] Done. Results in {out}/")
