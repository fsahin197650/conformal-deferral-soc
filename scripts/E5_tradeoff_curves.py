#!/usr/bin/env python3
"""
E5 — FPR–TPR Trade-off Curves.

Closes the critique: Showing only a single operating point is not enough.
Sweeping the full threshold range proves the result is not from a lucky θ.

For each (dataset, regime):
  - Sweep threshold θ ∈ [0, 1] in 0.01 steps
  - Compute realized (FPR, TPR) per threshold
  - Mark operating points for each method (fixed, val-tuned, conformal at α=0.05/0.10)

Expected input:
    results/E0_score_dump/scores.parquet

Expected output:
    results/E5_tradeoff/
        tradeoff_{dataset}.pdf/.png
        operating_points.csv/.tex

Run:
    python experiments/Q2_revision/E5_tradeoff_curves.py
    python experiments/Q2_revision/E5_tradeoff_curves.py --dry-run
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
    METHOD_LABELS,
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

V1_FIXED_THRESHOLD = 0.65
THETA_GRID = np.round(np.arange(0.0, 1.005, 0.01), 4)


def run_e5(scores_path: str, output_dir: Path) -> None:
    set_seed(42)
    df = load_scores(scores_path, regime=None)  # all regimes
    regimes = sorted(df["regime"].unique())
    datasets = sorted(df["dataset"].unique())

    op_rows: List[Dict] = []

    for regime in regimes:
        reg_df = df[df["regime"] == regime]

        for ds in datasets:
            ds_df = reg_df[reg_df["dataset"] == ds]
            if len(ds_df) == 0:
                continue

            # ----- Threshold sweep → (FPR, TPR) curve -----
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

            sweep_fpr = np.array(sweep_fpr)
            sweep_tpr = np.array(sweep_tpr)

            # ----- Operating points -----
            markers = {}

            # Fixed θ=0.65
            final_fix = apply_gate(
                ds_df["base_action"].values,
                ds_df["terminal_confidence"].values,
                V1_FIXED_THRESHOLD,
            )
            m_fix = compute_metrics(ds_df["y_true"].values, final_fix)
            markers["fixed"] = (m_fix["fpr"], m_fix["tpr"], V1_FIXED_THRESHOLD)

            # Conformal + validation-tuned at specific alphas
            cal_seeds = SEEDS[:5]
            cal_df = ds_df[ds_df["seed"].isin(cal_seeds)]
            be_scores = get_benign_escalated_scores(cal_df)

            for alpha in [0.05, 0.10]:
                # Conformal
                theta_conf = compute_conformal_threshold(be_scores, alpha)
                final_conf = apply_gate(
                    ds_df["base_action"].values,
                    ds_df["terminal_confidence"].values,
                    theta_conf,
                )
                m_conf = compute_metrics(ds_df["y_true"].values, final_conf)
                markers[f"conformal_a{alpha}"] = (m_conf["fpr"], m_conf["tpr"], theta_conf)

                # Validation-tuned
                if len(be_scores) > 0:
                    theta_vt = float(np.quantile(be_scores, 1 - alpha))
                else:
                    theta_vt = 0.0
                final_vt = apply_gate(
                    ds_df["base_action"].values,
                    ds_df["terminal_confidence"].values,
                    theta_vt,
                )
                m_vt = compute_metrics(ds_df["y_true"].values, final_vt)
                markers[f"val_tuned_a{alpha}"] = (m_vt["fpr"], m_vt["tpr"], theta_vt)

            # Save operating points
            for mk_name, (fpr, tpr, theta) in markers.items():
                op_rows.append({
                    "regime": regime,
                    "dataset": ds,
                    "method": mk_name,
                    "theta": theta,
                    "FPR": fpr,
                    "TPR": tpr,
                })

            # ----- Figure -----
            fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL, 3.0))
            ax.plot(sweep_fpr, sweep_tpr, "-", color="#333333",
                    linewidth=1.2, alpha=0.6, label="Threshold sweep")

            marker_styles = {
                "fixed": ("s", METHOD_COLORS["fixed"], "Fixed θ=0.65"),
                "conformal_a0.05": ("D", "#0072B2", "Conformal α=0.05"),
                "conformal_a0.1":  ("D", "#56B4E9", "Conformal α=0.10"),
                "val_tuned_a0.05": ("^", "#E69F00", "Val-tuned α=0.05"),
                "val_tuned_a0.1":  ("^", "#F0E442", "Val-tuned α=0.10"),
            }

            for mk_name, (fpr, tpr, theta) in markers.items():
                style = marker_styles.get(mk_name, ("o", "#333333", mk_name))
                ax.plot(fpr, tpr, style[0], color=style[1], markersize=7,
                        markeredgecolor="black", markeredgewidth=0.5,
                        label=style[2], zorder=5)

            ax.set_xlabel("False Positive Rate (FPR)")
            ax.set_ylabel("True Positive Rate (TPR)")
            title_regime = f" [{regime}]" if regime != "standard" else ""
            ax.set_title(f"{ds}{title_regime}")
            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(-0.02, 1.02)
            ax.legend(fontsize=6, loc="lower right")
            ax.grid(alpha=0.3)
            ax.set_aspect("equal")

            fname = f"tradeoff_{ds.replace('-', '_')}_{regime}"
            save_figure(fig, output_dir / fname)
            print(f"[E5] Figure saved: {fname}")

    op_df = pd.DataFrame(op_rows)
    save_table(op_df, output_dir / "operating_points")
    print("\n=== E5 — Operating Points ===")
    print(op_df.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="E5 — FPR–TPR Trade-off Curves"
    )
    parser.add_argument("--scores", default=None)
    parser.add_argument("--output-dir", default="results/E5_tradeoff")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = get_project_root()
    out = ensure_dir(root / args.output_dir)
    scores = args.scores or str(root / "results/E0_score_dump/scores.parquet")

    if args.dry_run:
        print("=== DRY RUN: E5 — FPR-TPR Trade-off ===")
        print(f"  Input:   {scores}")
        print(f"  Output:  {out}/")
        print(f"  Sweep:   θ ∈ [0, 1] step 0.01")
        print(f"  Figures: tradeoff_{{dataset}}_{{regime}}.pdf/.png")
        sys.exit(0)

    run_e5(scores, out)
    print(f"\n[E5] Done. Results in {out}/")
