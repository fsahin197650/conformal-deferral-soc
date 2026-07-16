#!/usr/bin/env python3
"""
t0_pool_scope.py — Determine the calibration and evaluation pool scope
used by the E3/A2 bootstrap loop that produces Table 5.

Reports:
  T0.calib_pool    — what populates be_pool
  T0.eval_population — what the overshoot metric is computed on
  T0.metric_identity — what probability the "conditional pass-rate" estimates
  T0.pool_sizes    — sizes of full-benign and BE pools per context

Usage:
    python experiments/Q2_revision/t0_pool_scope.py \
        --repo-root .
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="T0 — Pool scope audit")
    parser.add_argument("--repo-root", default=None)
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()

    ROOT = Path(args.repo_root) if args.repo_root else Path(__file__).resolve().parent.parent.parent
    RESULTS = ROOT / args.results_dir
    SRC = ROOT / "experiments" / "Q2_revision"

    report = {}

    # =====================================================================
    # 1. Quote the source lines that define be_pool and eval population
    # =====================================================================
    print("=" * 70)
    print("T0.1 — Source evidence: calibration pool construction")
    print("=" * 70)

    # --- E3 (RL) ---
    e3_path = SRC / "E3_calibration_sensitivity.py"
    if not e3_path.exists():
        print(f"FATAL: {e3_path} not found"); sys.exit(1)
    e3_lines = e3_path.read_text().splitlines()

    print("\n[E3 — RL path]")
    print("Calibration pool (be_pool):")
    for i in [150, 151]:
        print(f"  {i+1:4d}: {e3_lines[i]}")

    print("Bootstrap draw:")
    for i in [199, 200, 201]:
        print(f"  {i+1:4d}: {e3_lines[i]}")

    print("Test evaluation population (overshoot denominator):")
    for i in [188, 189, 190, 191, 192]:
        print(f"  {i+1:4d}: {e3_lines[i]}")

    print("Conditional pass-rate computation:")
    for i in [216, 217, 218, 219, 220, 221]:
        print(f"  {i+1:4d}: {e3_lines[i]}")

    print("Overshoot definition:")
    for i in [237, 238]:
        print(f"  {i+1:4d}: {e3_lines[i]}")

    # --- A2 (real data) ---
    a2_path = SRC / "A2_real_scores.py"
    if not a2_path.exists():
        print(f"FATAL: {a2_path} not found"); sys.exit(1)
    a2_lines = a2_path.read_text().splitlines()

    print("\n[A2 — Real-data path]")
    print("Calibration pool (be_pool):")
    for i in [266, 267, 268]:
        print(f"  {i+1:4d}: {a2_lines[i]}")

    print("Bootstrap draw:")
    for i in [287, 288, 289]:
        print(f"  {i+1:4d}: {a2_lines[i]}")

    print("Test evaluation population:")
    for i in [273, 274, 275, 276]:
        print(f"  {i+1:4d}: {a2_lines[i]}")

    print("Conditional pass-rate computation:")
    for i in [301, 302, 303, 304, 305, 306]:
        print(f"  {i+1:4d}: {a2_lines[i]}")

    print("Overshoot definition:")
    for i in [317, 318]:
        print(f"  {i+1:4d}: {a2_lines[i]}")

    # --- get_benign_escalated_scores (utils.py) ---
    utils_path = SRC / "utils.py"
    utils_lines = utils_path.read_text().splitlines()
    print("\n[utils.py — helper]")
    for i in [246, 247, 248, 249, 250, 251, 252, 253, 254]:
        print(f"  {i+1:4d}: {utils_lines[i]}")

    # =====================================================================
    # 2. Determine pool types
    # =====================================================================
    print("\n" + "=" * 70)
    print("T0.2 — Pool type determination")
    print("=" * 70)

    report["T0.calib_pool"] = "benign_escalated_subset"
    report["T0.calib_evidence"] = (
        "E3:151 get_benign_escalated_scores(cal_df) → filters y_true==0 AND "
        "base_action=='escalate' (utils.py:247-249,252-254). "
        "A2:267-268 same filter inline. "
        "The bootstrap draws from this BE subset, NOT from full benign."
    )
    print(f"  T0.calib_pool = {report['T0.calib_pool']}")
    print(f"  Evidence: {report['T0.calib_evidence']}")

    report["T0.eval_population"] = "benign_escalated_subset"
    report["T0.eval_evidence"] = (
        "E3:189-192 test_be_mask = (y_true==0) & (base_action=='escalate'); "
        "test_be_conf = test_df[test_be_mask, 'terminal_confidence']. "
        "A2:274-276 identical filter. "
        "The conditional pass-rate is computed as (test_be_conf > theta).mean(), "
        "i.e. ONLY over benign test points that the base policy escalated."
    )
    print(f"  T0.eval_population = {report['T0.eval_population']}")
    print(f"  Evidence: {report['T0.eval_evidence']}")

    report["T0.metric_identity"] = (
        "The reported 'conditional pass-rate' estimates "
        "P(score > θ | Y=benign AND base_action=escalate), "
        "NOT P(score > θ | Y=benign). "
        "Both calibration and evaluation are restricted to the "
        "benign-escalated subpopulation."
    )
    print(f"\n  T0.metric_identity: {report['T0.metric_identity']}")

    # =====================================================================
    # 3. Pool sizes
    # =====================================================================
    print("\n" + "=" * 70)
    print("T0.3 — Pool sizes per context")
    print("=" * 70)

    pool_sizes = {}

    # --- RL (PPO/hardened) ---
    rl_scores_path = RESULTS / "E0_score_dump/scores.parquet"
    if rl_scores_path.exists():
        print(f"\n[RL] Loading {rl_scores_path} ...")
        from utils import SEEDS, load_scores
        sys.path.insert(0, str(SRC))

        for regime in ["standard", "hardened"]:
            df = load_scores(str(rl_scores_path), regime=regime)
            if len(df) == 0:
                continue
            for ds in sorted(df["dataset"].unique()):
                ds_df = df[df["dataset"] == ds]
                cal_seeds = SEEDS[:5]
                cal_df = ds_df[ds_df["seed"].isin(cal_seeds)]
                test_seeds = SEEDS[5:]
                test_df = ds_df[ds_df["seed"].isin(test_seeds)]

                cal_benign = cal_df[cal_df["y_true"] == 0]
                cal_be = cal_df[(cal_df["y_true"] == 0) &
                                (cal_df["base_action"] == "escalate")]
                test_benign = test_df[test_df["y_true"] == 0]
                test_be = test_df[(test_df["y_true"] == 0) &
                                  (test_df["base_action"] == "escalate")]

                key = f"RL_{regime}_{ds}"
                sizes = {
                    "cal_full_benign": len(cal_benign),
                    "cal_benign_escalated": len(cal_be),
                    "cal_be_fraction": len(cal_be) / max(len(cal_benign), 1),
                    "test_full_benign": len(test_benign),
                    "test_benign_escalated": len(test_be),
                    "test_be_fraction": len(test_be) / max(len(test_benign), 1),
                }
                pool_sizes[key] = sizes
                print(f"  {key}:")
                for k2, v2 in sizes.items():
                    if isinstance(v2, float):
                        print(f"    {k2}: {v2:.4f}")
                    else:
                        print(f"    {k2}: {v2:,}")
    else:
        print(f"  [RL] {rl_scores_path} not found")

    # --- Real data (LR/CIC-2017 holdout) ---
    e8_scores_path = RESULTS / "E8_classifiers/E8_scores.parquet"
    if e8_scores_path.exists():
        print(f"\n[Real] Loading {e8_scores_path} ...")
        e8 = pd.read_parquet(e8_scores_path)

        for model in sorted(e8["model"].unique()):
            for test_set in sorted(e8["test_set"].unique()):
                sub = e8[(e8["model"] == model) & (e8["test_set"] == test_set)]
                if len(sub) == 0:
                    continue

                n = len(sub)
                cal = sub.iloc[:n // 2]
                test = sub.iloc[n // 2:]

                cal_benign = cal[cal["y_true"] == 0]
                cal_be = cal[(cal["y_true"] == 0) &
                             (cal["base_action"] == "escalate")]
                test_benign = test[test["y_true"] == 0]
                test_be = test[(test["y_true"] == 0) &
                               (test["base_action"] == "escalate")]

                key = f"E8_{model}_{test_set}"
                sizes = {
                    "cal_full_benign": len(cal_benign),
                    "cal_benign_escalated": len(cal_be),
                    "cal_be_fraction": len(cal_be) / max(len(cal_benign), 1),
                    "test_full_benign": len(test_benign),
                    "test_benign_escalated": len(test_be),
                    "test_be_fraction": len(test_be) / max(len(test_benign), 1),
                }
                pool_sizes[key] = sizes
                print(f"  {key}:")
                for k2, v2 in sizes.items():
                    if isinstance(v2, float):
                        print(f"    {k2}: {v2:.4f}")
                    else:
                        print(f"    {k2}: {v2:,}")
    else:
        print(f"  [Real] {e8_scores_path} not found")

    report["T0.pool_sizes"] = pool_sizes

    # =====================================================================
    # Save
    # =====================================================================
    out_path = RESULTS / "t0_pool_scope.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n✓ Saved: {out_path}")


if __name__ == "__main__":
    main()
