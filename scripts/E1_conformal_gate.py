#!/usr/bin/env python3
"""
E1 — LLM-Free Conformal Gate + LLM Bound-Violation Proof.

Processes BOTH regimes (standard, hardened) SEPARATELY.  When the
conformal threshold is infeasible (ceil((1-α)(n+1)) > n, i.e. too few
benign-escalated calibration samples), the split is reported as
INFEASIBLE rather than silently zeroed.

Expected input:
    results/E0_score_dump/scores.parquet      — from E0

Expected output:
    results/E1_main_pipeline/table_VII_{regime}.csv/.tex
    results/E1_main_pipeline/infeasible_summary.csv
    results/E1_main_pipeline/llm_bound_violation_{regime}.csv/.tex

Run:
    python experiments/Q2_revision/E1_conformal_gate.py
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
    SEEDS,
    apply_gate,
    compute_conformal_threshold,
    compute_metrics,
    ensure_dir,
    get_benign_escalated_scores,
    get_project_root,
    load_scores,
    save_table,
    seed_permutation_splits,
    set_seed,
)


def _is_infeasible(be_scores: np.ndarray, alpha: float) -> bool:
    """Check if conformal threshold is infeasible (k > n)."""
    n = len(be_scores)
    if n == 0:
        return True
    k = math.ceil((1 - alpha) * (n + 1))
    return k > n


def run_e1_regime(
    df: pd.DataFrame,
    regime: str,
    output_dir: Path,
) -> pd.DataFrame:
    """Run E1 for a single regime. Returns infeasible summary rows."""
    datasets = sorted(df["dataset"].unique())
    table_rows: List[Dict] = []
    infeasible_rows: List[Dict] = []

    for ds in datasets:
        ds_df = df[df["dataset"] == ds]

        for alpha in ALPHA_SWEEP:
            perm_results = {
                method: {"fpr": [], "tpr": [], "f1": []}
                for method in ["ungated", "llm_in_loop", "conformal"]
            }
            n_infeasible = 0
            n_total_splits = 0

            for cal_seeds, test_seeds in seed_permutation_splits():
                cal = ds_df[ds_df["seed"].isin(cal_seeds)]
                test = ds_df[ds_df["seed"].isin(test_seeds)]
                if len(cal) == 0 or len(test) == 0:
                    continue
                n_total_splits += 1

                # --- Ungated ---
                m_ung = compute_metrics(
                    test["y_true"].values,
                    test["base_action"].values,
                )
                perm_results["ungated"]["fpr"].append(m_ung["fpr"])
                perm_results["ungated"]["tpr"].append(m_ung["tpr"])
                perm_results["ungated"]["f1"].append(m_ung["f1"])

                # --- LLM-in-loop ---
                m_llm = compute_metrics(
                    test["y_true"].values,
                    test["llm_final_decision"].values,
                )
                perm_results["llm_in_loop"]["fpr"].append(m_llm["fpr"])
                perm_results["llm_in_loop"]["tpr"].append(m_llm["tpr"])
                perm_results["llm_in_loop"]["f1"].append(m_llm["f1"])

                # --- Conformal gate ---
                be_scores = get_benign_escalated_scores(cal)
                if _is_infeasible(be_scores, alpha):
                    n_infeasible += 1
                    continue  # skip this split for conformal

                theta_hat = compute_conformal_threshold(be_scores, alpha)
                final = apply_gate(
                    test["base_action"].values,
                    test["terminal_confidence"].values,
                    theta_hat,
                )
                m_conf = compute_metrics(test["y_true"].values, final)
                perm_results["conformal"]["fpr"].append(m_conf["fpr"])
                perm_results["conformal"]["tpr"].append(m_conf["tpr"])
                perm_results["conformal"]["f1"].append(m_conf["f1"])

            # Record infeasibility
            infeasible_rows.append({
                "regime": regime,
                "dataset": ds,
                "alpha": alpha,
                "n_total_splits": n_total_splits,
                "n_infeasible": n_infeasible,
                "infeasible_rate": n_infeasible / max(n_total_splits, 1),
            })

            # Aggregate
            for method, res in perm_results.items():
                if not res["fpr"]:
                    # All infeasible — report as INFEASIBLE
                    table_rows.append({
                        "regime": regime, "dataset": ds, "alpha": alpha,
                        "method": method,
                        "FPR_mean": np.nan, "FPR_std": np.nan,
                        "TPR_mean": np.nan, "TPR_std": np.nan,
                        "F1_mean": np.nan, "F1_std": np.nan,
                        "status": "INFEASIBLE" if method == "conformal" else "NO_DATA",
                        "n_feasible_splits": 0,
                    })
                    continue
                table_rows.append({
                    "regime": regime, "dataset": ds, "alpha": alpha,
                    "method": method,
                    "FPR_mean": np.mean(res["fpr"]),
                    "FPR_std": np.std(res["fpr"]),
                    "TPR_mean": np.mean(res["tpr"]),
                    "TPR_std": np.std(res["tpr"]),
                    "F1_mean": np.mean(res["f1"]),
                    "F1_std": np.std(res["f1"]),
                    "status": "OK",
                    "n_feasible_splits": len(res["fpr"]),
                })

    table_df = pd.DataFrame(table_rows)
    save_table(table_df, output_dir / f"table_VII_{regime}")
    print(f"\n=== Table VII — {regime.upper()} ===")
    print(table_df.to_string(index=False, float_format="%.4f"))

    return pd.DataFrame(infeasible_rows)


def run_e1(scores_path: str, output_dir: Path) -> None:
    set_seed(42)

    all_infeasible: List[pd.DataFrame] = []

    for regime in ["standard", "hardened"]:
        df = load_scores(scores_path, regime=regime)
        if len(df) == 0:
            print(f"[E1] No data for regime={regime}, skipping.")
            continue
        print(f"\n[E1] Processing regime={regime} ({len(df)} rows)")
        inf_df = run_e1_regime(df, regime, output_dir)
        all_infeasible.append(inf_df)

    # Infeasible summary
    if all_infeasible:
        inf_all = pd.concat(all_infeasible, ignore_index=True)
        inf_all.to_csv(output_dir / "infeasible_summary.csv", index=False)
        print("\n=== Infeasible Summary ===")
        print(inf_all.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="E1 — LLM-Free Conformal Gate + Bound Violation Proof"
    )
    parser.add_argument("--scores", default=None)
    parser.add_argument("--output-dir", default="results/E1_main_pipeline")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = get_project_root()
    out = ensure_dir(root / args.output_dir)
    scores = args.scores or str(root / "results/E0_score_dump/scores.parquet")

    if args.dry_run:
        print("=== DRY RUN: E1 ===")
        print(f"  Input:   {scores}")
        print(f"  Output:  {out}/")
        sys.exit(0)

    run_e1(scores, out)
    print(f"\n[E1] Done. Results in {out}/")
