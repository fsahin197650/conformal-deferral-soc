#!/usr/bin/env python3
"""
A2_add_platt.py — Add Platt method rows to A2 e3_sensitivity_table.csv.

Only for: logistic_regression / CIC-IDS2017-holdout / seen_filter=all
n_cal ∈ {25, 50, 100, 250}, α from ALPHA_SWEEP, 1000 bootstrap resamples.

Uses the same Platt implementation as E3 (RL) and A2's _threshold_platt.

Run:
    python experiments/Q2_revision/A2_add_platt.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Dict

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (
    ALPHA_SWEEP,
    apply_gate,
    compute_metrics,
    ensure_dir,
    get_project_root,
    set_seed,
)

try:
    from sklearn.linear_model import LogisticRegression
    SKLEARN_OK = True
except ImportError:
    SKLEARN_OK = False
    print("ERROR: scikit-learn required for Platt scaling")
    sys.exit(1)

ROOT = get_project_root()

N_CAL_SWEEP = [25, 50, 100, 250]
B_BOOTSTRAP = 1000
MODEL = "logistic_regression"
TEST_SET = "CIC-IDS2017-holdout"
SEEN_FILTER = "all"


def _threshold_platt(be_scores, alpha, platt_model):
    """Platt threshold: reorder BE scores by Platt-calibrated probability."""
    proba = platt_model.predict_proba(be_scores.reshape(-1, 1))[:, 1]
    order = np.argsort(proba)
    sorted_raw = be_scores[order]
    n = len(sorted_raw)
    k = min(int(np.ceil((1 - alpha) * n)), n)
    return float(sorted_raw[max(k - 1, 0)])


def main() -> None:
    set_seed(42)

    # --- Load E8 scores ---
    e8_path = ROOT / "results/E8_classifiers/E8_scores.parquet"
    if not e8_path.exists():
        print(f"✗ MISSING: {e8_path}")
        sys.exit(1)

    e8 = pd.read_parquet(e8_path)
    df = e8[(e8["model"] == MODEL) & (e8["test_set"] == TEST_SET)].copy()
    print(f"[A2-Platt] {MODEL}/{TEST_SET}: {len(df)} rows")

    # --- Split: cal = first half, test = second half (same as A2) ---
    n = len(df)
    cal = df.iloc[:n // 2]
    test = df.iloc[n // 2:]

    # --- BE pool from cal ---
    be_mask = (cal["y_true"] == 0) & (cal["base_action"] == "escalate")
    be_pool = cal.loc[be_mask, "terminal_confidence"].values
    print(f"  BE pool size: {len(be_pool)}")

    # --- Test BE for conditional metric ---
    test_be_mask = ((test["y_true"].values == 0) &
                    (test["base_action"].values == "escalate"))
    test_be_conf = test.loc[test_be_mask, "terminal_confidence"].values
    print(f"  Test BE size: {len(test_be_conf)}")

    # --- Fit Platt model on full cal set ---
    cal_conf = cal["terminal_confidence"].values.reshape(-1, 1)
    cal_y = cal["y_true"].values
    if len(np.unique(cal_y)) < 2:
        print("ERROR: cal set has only one class")
        sys.exit(1)

    platt_model = LogisticRegression(max_iter=2000, solver="lbfgs")
    platt_model.fit(cal_conf, cal_y)
    print(f"  Platt model fitted on {len(cal_y)} cal samples")

    # --- Bootstrap sweep ---
    rng = np.random.default_rng(42)
    rows: List[Dict] = []

    for n_cal in N_CAL_SWEEP:
        if n_cal > len(be_pool):
            print(f"  n_cal={n_cal} > pool={len(be_pool)} — skipping")
            continue
        for alpha in ALPHA_SWEEP:
            boot_fprs, boot_cond_fprs, boot_thetas = [], [], []
            for _ in range(B_BOOTSTRAP):
                idx = rng.choice(len(be_pool), size=n_cal, replace=True)
                be_sub = be_pool[idx]
                theta = _threshold_platt(be_sub, alpha, platt_model)
                if np.isinf(theta) or np.isnan(theta):
                    continue
                final = apply_gate(
                    test["base_action"].values,
                    test["terminal_confidence"].values,
                    theta)
                m = compute_metrics(test["y_true"].values, final)
                boot_fprs.append(m["fpr"])
                boot_thetas.append(theta)

                # Conditional pass-rate
                if len(test_be_conf) > 0:
                    cond = float((test_be_conf > theta).mean())
                else:
                    cond = 0.0
                boot_cond_fprs.append(cond)

            if not boot_fprs:
                print(f"  WARNING: n_cal={n_cal}, α={alpha} — no valid bootstraps")
                continue

            fpr_arr = np.array(boot_fprs)
            cond_arr = np.array(boot_cond_fprs)
            theta_arr = np.array(boot_thetas)

            rows.append({
                "model": MODEL, "test_set": TEST_SET,
                "seen_filter": SEEN_FILTER,
                "n_cal": n_cal, "alpha": alpha, "method": "platt",
                "mean_FPR": fpr_arr.mean(), "std_FPR": fpr_arr.std(),
                "cond_overshoot": (cond_arr > alpha).mean(),
                "uncond_overshoot": (fpr_arr > alpha).mean(),
                "theta_mean": theta_arr.mean(), "theta_std": theta_arr.std(),
            })
            print(f"  n_cal={n_cal}, α={alpha}: cond_os={rows[-1]['cond_overshoot']:.3f}, "
                  f"θ_std={rows[-1]['theta_std']:.4f}")

    if not rows:
        print("ERROR: No Platt rows generated")
        sys.exit(1)

    platt_df = pd.DataFrame(rows)
    print(f"\n[A2-Platt] Generated {len(platt_df)} Platt rows")

    # --- Append to existing CSV ---
    existing_path = ROOT / "results/A2_real_scores/e3_sensitivity_table.csv"
    existing = pd.read_csv(existing_path)

    # Remove any old platt rows for this model/test_set (idempotent)
    mask = ~((existing["model"] == MODEL) &
             (existing["test_set"] == TEST_SET) &
             (existing["method"] == "platt"))
    cleaned = existing[mask]

    combined = pd.concat([cleaned, platt_df], ignore_index=True)
    combined.to_csv(existing_path, index=False)
    print(f"  ✓ Appended to {existing_path}")
    print(f"    Total rows now: {len(combined)} (was {len(existing)})")

    # --- Also save .tex ---
    tex_path = existing_path.with_suffix(".tex")
    combined.to_latex(tex_path, index=False, float_format="%.4f")
    print(f"  ✓ Updated {tex_path.name}")


if __name__ == "__main__":
    main()
