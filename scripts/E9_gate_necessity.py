#!/usr/bin/env python3
"""
E9 — Gate Necessity Analysis.

Demonstrates WHEN the conformal gate is necessary vs unnecessary:
  - Standard regime: base policy FPR already below all α targets →
    gate is unnecessary; applying it harms TPR with no FPR benefit.
  - Hardened regime: base policy FPR > α → gate provides genuine
    FPR control at a measurable TPR cost.

This supports the paper's thesis: conformal gates are operationally
valuable only when the base policy over-escalates.

Expected input:
    results/E0_score_dump/scores.parquet

Expected output:
    results/E9_gate_necessity/gate_necessity.csv/.tex
    results/E9_gate_necessity/tpr_cost_of_unnecessary_gate.csv/.tex

Run:
    python experiments/Q2_revision/E9_gate_necessity.py
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (
    ALPHA_SWEEP,
    apply_gate,
    compute_conformal_threshold,
    compute_metrics,
    ensure_dir,
    get_benign_escalated_scores,
    get_project_root,
    load_scores,
    save_table,
    set_seed,
)


def run_e9(scores_path: str, output_dir: Path) -> None:
    set_seed(42)

    rows: List[Dict] = []
    cost_rows: List[Dict] = []

    for regime in ["standard", "hardened"]:
        df = load_scores(scores_path, regime=regime)
        if len(df) == 0:
            print(f"[E9] No data for regime={regime}, skipping.")
            continue

        datasets = sorted(df["dataset"].unique())
        seeds = sorted(df["seed"].unique())

        for ds in datasets:
            ds_df = df[df["dataset"] == ds]
            n_benign = len(ds_df[ds_df["y_true"] == 0])
            n_threat = len(ds_df[ds_df["y_true"] == 1])

            # Base policy metrics (pooled over seeds)
            m_base = compute_metrics(
                ds_df["y_true"].values,
                ds_df["base_action"].values,
            )

            # Benign-escalated count
            be_scores = get_benign_escalated_scores(ds_df)
            n_be = len(be_scores)

            for alpha in ALPHA_SWEEP:
                gate_needed = m_base["fpr"] > alpha

                # Conformal gate
                n_cal = len(be_scores)
                k = math.ceil((1 - alpha) * (n_cal + 1)) if n_cal > 0 else 0
                infeasible = k > n_cal or n_cal == 0
                theta_hat = compute_conformal_threshold(be_scores, alpha)

                if not infeasible:
                    final = apply_gate(
                        ds_df["base_action"].values,
                        ds_df["terminal_confidence"].values,
                        theta_hat,
                    )
                    m_gated = compute_metrics(ds_df["y_true"].values, final)
                    tpr_cost = m_base["tpr"] - m_gated["tpr"]
                    fpr_reduction = m_base["fpr"] - m_gated["fpr"]
                else:
                    m_gated = {"fpr": 0.0, "tpr": 0.0, "f1": 0.0}
                    tpr_cost = m_base["tpr"]
                    fpr_reduction = m_base["fpr"]

                rows.append({
                    "regime": regime,
                    "dataset": ds,
                    "alpha": alpha,
                    "base_FPR": m_base["fpr"],
                    "base_TPR": m_base["tpr"],
                    "base_F1": m_base["f1"],
                    "gate_needed": gate_needed,
                    "n_benign_escalated": n_be,
                    "conformal_feasible": not infeasible,
                    "theta_hat": theta_hat if not infeasible else np.nan,
                    "gated_FPR": m_gated["fpr"],
                    "gated_TPR": m_gated["tpr"],
                    "gated_F1": m_gated["f1"],
                    "TPR_cost": tpr_cost,
                    "FPR_reduction": fpr_reduction,
                })

                # For standard regime: highlight the cost of unnecessary gating
                if not gate_needed:
                    cost_rows.append({
                        "regime": regime,
                        "dataset": ds,
                        "alpha": alpha,
                        "base_FPR": m_base["fpr"],
                        "base_already_below_alpha": True,
                        "gated_TPR": m_gated["tpr"],
                        "base_TPR": m_base["tpr"],
                        "TPR_cost": tpr_cost,
                        "conformal_feasible": not infeasible,
                    })

    result_df = pd.DataFrame(rows)
    save_table(result_df, output_dir / "gate_necessity")
    print("\n=== E9 — Gate Necessity Analysis ===")
    print(result_df.to_string(index=False, float_format="%.4f"))

    if cost_rows:
        cost_df = pd.DataFrame(cost_rows)
        save_table(cost_df, output_dir / "tpr_cost_of_unnecessary_gate")
        print("\n=== TPR Cost of Applying Gate When Unnecessary ===")
        print(cost_df.to_string(index=False, float_format="%.4f"))

    # Summary
    print("\n" + "=" * 60)
    print("E9 — Summary")
    print("=" * 60)
    for regime in result_df["regime"].unique():
        r = result_df[result_df["regime"] == regime]
        print(f"\n  {regime.upper()}:")
        for ds in r["dataset"].unique():
            rd = r[(r["dataset"] == ds) & (r["alpha"] == 0.05)]
            if len(rd) == 0:
                continue
            row = rd.iloc[0]
            print(f"    {ds}:")
            print(f"      Base FPR = {row['base_FPR']:.4f}  (vs α=0.05)")
            print(f"      Gate needed: {'YES' if row['gate_needed'] else 'NO'}")
            if row["conformal_feasible"]:
                print(f"      Gated FPR = {row['gated_FPR']:.4f}, "
                      f"TPR cost = {row['TPR_cost']:.4f}")
            else:
                print(f"      Conformal INFEASIBLE (n_be={int(row['n_benign_escalated'])})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="E9 — Gate Necessity Analysis"
    )
    parser.add_argument("--scores", default=None)
    parser.add_argument("--output-dir", default="results/E9_gate_necessity")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = get_project_root()
    out = ensure_dir(root / args.output_dir)
    scores = args.scores or str(root / "results/E0_score_dump/scores.parquet")

    if args.dry_run:
        print("=== DRY RUN: E9 ===")
        sys.exit(0)

    run_e9(scores, out)
    print(f"\n[E9] Done. Results in {out}/")
