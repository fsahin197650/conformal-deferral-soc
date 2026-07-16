#!/usr/bin/env python3
"""
E6 — Conditional vs Unconditional FPR Formalization.

Closes the critique: The calibrated risk is
  P(pass | benign, base-escalated)              [conditional]
but the measured/claimed FPR is
  P(escalate | benign)                           [unconditional]
These are NOT the same.  Within-dataset FPRs "below target" are a tautology,
not experimental evidence, because:
  unconditional FPR ≈ α × P(base escalates | benign)

This experiment numerically verifies the identity and clarifies reporting.

Expected input:
    results/E0_score_dump/scores.parquet

Expected output:
    results/E6_conditional/conditional_vs_unconditional.csv/.tex
    results/E6_conditional/analysis_summary.txt

Run:
    python experiments/Q2_revision/E6_conditional_fpr.py
    python experiments/Q2_revision/E6_conditional_fpr.py --dry-run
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
    SEEDS,
    apply_gate,
    compute_conformal_threshold,
    ensure_dir,
    get_benign_escalated_scores,
    get_project_root,
    load_scores,
    save_table,
    seed_permutation_splits,
    set_seed,
)


def run_e6(scores_path: str, output_dir: Path) -> None:
    set_seed(42)
    rows: List[Dict] = []

    for regime in ["standard", "hardened"]:
        df = load_scores(scores_path, regime=regime)
        if len(df) == 0:
            print(f"[E6] No data for regime={regime}, skipping.")
            continue
        datasets = sorted(df["dataset"].unique())

        for ds in datasets:
            ds_df = df[df["dataset"] == ds]

            for alpha in ALPHA_SWEEP:
                perm_cond_fpr = []
                perm_uncond_fpr = []
                perm_base_esc = []
                perm_predicted = []

                for cal_seeds, test_seeds in seed_permutation_splits():
                    cal = ds_df[ds_df["seed"].isin(cal_seeds)]
                    test = ds_df[ds_df["seed"].isin(test_seeds)]
                    if len(cal) == 0 or len(test) == 0:
                        continue

                    be_scores = get_benign_escalated_scores(cal)
                    theta_hat = compute_conformal_threshold(be_scores, alpha)

                    final = apply_gate(
                        test["base_action"].values,
                        test["terminal_confidence"].values,
                        theta_hat,
                    )

                    benign_mask = test["y_true"].values == 0
                    benign_final = final[benign_mask]
                    benign_base = test["base_action"].values[benign_mask]
                    n_benign = benign_mask.sum()

                    if n_benign == 0:
                        continue

                    uncond = (benign_final == "escalate").sum() / n_benign
                    base_esc_rate = (benign_base == "escalate").sum() / n_benign

                    be_mask = benign_base == "escalate"
                    n_be = be_mask.sum()
                    if n_be > 0:
                        cond = (benign_final[be_mask] == "escalate").sum() / n_be
                    else:
                        cond = 0.0

                    predicted = alpha * base_esc_rate

                    perm_cond_fpr.append(cond)
                    perm_uncond_fpr.append(uncond)
                    perm_base_esc.append(base_esc_rate)
                    perm_predicted.append(predicted)

                if not perm_cond_fpr:
                    continue

                rows.append({
                    "regime": regime,
                    "dataset": ds,
                    "alpha": alpha,
                    "cond_FPR_mean": np.mean(perm_cond_fpr),
                    "cond_FPR_std": np.std(perm_cond_fpr),
                    "uncond_FPR_mean": np.mean(perm_uncond_fpr),
                    "uncond_FPR_std": np.std(perm_uncond_fpr),
                    "base_esc_rate_mean": np.mean(perm_base_esc),
                    "predicted_uncond_mean": np.mean(perm_predicted),
                    "ratio_uncond_to_predicted": (
                        np.mean(perm_uncond_fpr) / max(np.mean(perm_predicted), 1e-12)
                    ),
                })

    result_df = pd.DataFrame(rows)
    save_table(result_df, output_dir / "conditional_vs_unconditional")

    print("\n=== E6 — Conditional vs Unconditional FPR ===")
    print(result_df.to_string(index=False, float_format="%.4f"))

    # Analysis summary
    summary = [
        "=" * 70,
        "E6 — Analysis Summary",
        "=" * 70,
        "",
        "The conformal gate controls the CONDITIONAL risk:",
        "  P(final=escalate | benign, base=escalate) ≤ α",
        "",
        "The DEPLOYMENT (unconditional) FPR is:",
        "  P(final=escalate | benign) = P(cond) × P(base=escalate | benign)",
        "",
        "Since P(base=escalate | benign) < 1, the unconditional FPR is",
        "always BELOW α. This is expected, not a bonus.",
        "",
        "Key column: ratio_uncond_to_predicted ≈ 1.0 confirms the identity.",
        "",
    ]

    for _, row in result_df.iterrows():
        summary.append(
            f"  {row['dataset']} α={row['alpha']:.2f}: "
            f"cond={row['cond_FPR_mean']:.4f}, "
            f"uncond={row['uncond_FPR_mean']:.4f}, "
            f"predicted={row['predicted_uncond_mean']:.4f}, "
            f"ratio={row['ratio_uncond_to_predicted']:.3f}"
        )

    summary_text = "\n".join(summary)
    print(summary_text)
    with open(output_dir / "analysis_summary.txt", "w") as f:
        f.write(summary_text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="E6 — Conditional vs Unconditional FPR Formalization"
    )
    parser.add_argument("--scores", default=None)
    parser.add_argument("--output-dir", default="results/E6_conditional")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = get_project_root()
    out = ensure_dir(root / args.output_dir)
    scores = args.scores or str(root / "results/E0_score_dump/scores.parquet")

    if args.dry_run:
        print("=== DRY RUN: E6 — Conditional vs Unconditional FPR ===")
        print(f"  Input:  {scores}")
        print(f"  Output: {out}/")
        print(f"  Verifies: uncond_FPR ≈ α × P(base_esc | benign)")
        sys.exit(0)

    run_e6(scores, out)
    print(f"\n[E6] Done. Results in {out}/")
