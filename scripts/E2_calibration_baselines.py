#!/usr/bin/env python3
"""
E2 — Strong Calibration Baselines (most critical gap in current paper).

Closes the critique: only comparison is fixed θ=0.65.  Real question is
whether conformal beats a threshold TUNED to the same α on the same data.

Methods compared (all on the SAME logged confidence scores):
  1. Fixed threshold (θ=0.65)
  2. Validation-tuned threshold — (1-α) quantile of cal benign-escalated
  3. Platt scaling + threshold — σ(a·c + b) fit on cal, threshold on calibrated
  4. Isotonic regression + threshold — isotonic c→p, threshold
  5. Conformal gate (ours) — θ̂ = ceil((1-α)(n+1))-th order stat, strict >

Temperature scaling is SKIPPED because logits are unavailable (as noted in plan).

Expected input:
    results/E0_score_dump/scores.parquet

Expected output:
    results/E2_baselines/calibration_comparison.csv
    results/E2_baselines/calibration_comparison.tex

Run:
    python experiments/Q2_revision/E2_calibration_baselines.py
    python experiments/Q2_revision/E2_calibration_baselines.py --dry-run
"""

from __future__ import annotations

import argparse
import sys
import warnings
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
    get_benign_escalated,
    get_benign_escalated_scores,
    get_project_root,
    load_scores,
    save_table,
    seed_permutation_splits,
    set_seed,
)

# sklearn imports (graceful fallback)
try:
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    SKLEARN_OK = True
except ImportError:
    SKLEARN_OK = False
    warnings.warn("scikit-learn not found — Platt / Isotonic baselines will be skipped.")

V1_FIXED_THRESHOLD = 0.65


# =========================================================================
# Threshold selection strategies
# =========================================================================

def threshold_fixed(
    cal_df: pd.DataFrame, alpha: float
) -> float:
    """Fixed threshold — ignores alpha entirely."""
    return V1_FIXED_THRESHOLD


def threshold_validation_tuned(
    cal_df: pd.DataFrame, alpha: float
) -> float:
    """Validation-tuned: (1-α) quantile of cal benign-escalated scores.

    No finite-sample correction.  Uses np.quantile, which interpolates.
    """
    be_scores = get_benign_escalated_scores(cal_df)
    if len(be_scores) == 0:
        return 0.0
    return float(np.quantile(be_scores, 1 - alpha))


def threshold_conformal(
    cal_df: pd.DataFrame, alpha: float
) -> float:
    """Conformal: ceil((1-α)(n+1))-th order stat of benign-escalated, strict >."""
    be_scores = get_benign_escalated_scores(cal_df)
    return compute_conformal_threshold(be_scores, alpha)


def threshold_platt(
    cal_df: pd.DataFrame, alpha: float
) -> float:
    """Platt scaling + threshold.

    1. Fit p = σ(a·c + b) on ALL cal episodes (needs both classes).
    2. Transform cal benign-escalated → calibrated p.
    3. Return (1-α) quantile of calibrated benign-escalated scores,
       then invert to raw confidence (since Platt is monotone).
    """
    if not SKLEARN_OK:
        return np.nan

    c_all = cal_df["terminal_confidence"].values.reshape(-1, 1)
    y_all = cal_df["y_true"].values

    if len(np.unique(y_all)) < 2:
        # Only one class → can't fit; fall back to validation-tuned
        return threshold_validation_tuned(cal_df, alpha)

    lr = LogisticRegression(max_iter=2000, solver="lbfgs")
    lr.fit(c_all, y_all)

    be = get_benign_escalated(cal_df)
    if len(be) == 0:
        return 0.0

    be_conf = be["terminal_confidence"].values
    # Calibrated probability of being threat
    be_proba = lr.predict_proba(be_conf.reshape(-1, 1))[:, 1]

    # Threshold on calibrated: (1-α) quantile
    tau = np.quantile(be_proba, 1 - alpha)

    # Invert to raw: since Platt is monotone, find raw θ that corresponds
    # to fraction α of benign-escalated above it.
    # Equivalently: sort by calibrated, find the raw conf at the cutoff.
    order = np.argsort(be_proba)
    sorted_raw = be_conf[order]
    n = len(sorted_raw)
    k = int(np.ceil((1 - alpha) * n))
    k = min(k, n)
    if k < 1:
        k = 1
    return float(sorted_raw[k - 1])


def threshold_isotonic(
    cal_df: pd.DataFrame, alpha: float
) -> float:
    """Isotonic regression + threshold.

    1. Fit isotonic c → p on ALL cal episodes.
    2. Transform cal benign-escalated → calibrated p.
    3. Invert to raw threshold (same logic as Platt).
    """
    if not SKLEARN_OK:
        return np.nan

    c_all = cal_df["terminal_confidence"].values
    y_all = cal_df["y_true"].values

    if len(np.unique(y_all)) < 2:
        return threshold_validation_tuned(cal_df, alpha)

    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(c_all, y_all)

    be = get_benign_escalated(cal_df)
    if len(be) == 0:
        return 0.0

    be_conf = be["terminal_confidence"].values
    be_proba = iso.predict(be_conf)

    order = np.argsort(be_proba)
    sorted_raw = be_conf[order]
    n = len(sorted_raw)
    k = int(np.ceil((1 - alpha) * n))
    k = min(k, n)
    if k < 1:
        k = 1
    return float(sorted_raw[k - 1])


# Registry
METHODS = {
    "fixed":            threshold_fixed,
    "validation_tuned": threshold_validation_tuned,
    "platt":            threshold_platt,
    "isotonic":         threshold_isotonic,
    "conformal":        threshold_conformal,
}


# =========================================================================
# Main experiment
# =========================================================================

def run_e2(scores_path: str, output_dir: Path) -> None:
    set_seed(42)
    rows: List[Dict] = []

    for regime in ["standard", "hardened"]:
        df = load_scores(scores_path, regime=regime)
        if len(df) == 0:
            print(f"[E2] No data for regime={regime}, skipping.")
            continue
        datasets = sorted(df["dataset"].unique())
        print(f"[E2] Processing regime={regime}")

        for ds in datasets:
            ds_df = df[df["dataset"] == ds]

            for alpha in ALPHA_SWEEP:
                for method_name, method_fn in METHODS.items():
                    perm_fpr, perm_tpr, perm_f1, perm_theta = [], [], [], []
                    perm_n_cal = []  # benign-escalated count per split
                    n_infeasible = 0
                    n_total_splits = 0

                    for cal_seeds, test_seeds in seed_permutation_splits():
                        cal = ds_df[ds_df["seed"].isin(cal_seeds)]
                        test = ds_df[ds_df["seed"].isin(test_seeds)]
                        if len(cal) == 0 or len(test) == 0:
                            continue
                        n_total_splits += 1

                        # Track calibration pool size
                        be_scores = get_benign_escalated_scores(cal)
                        n_cal_be = len(be_scores)

                        theta = method_fn(cal, alpha)
                        if np.isnan(theta):
                            continue
                        if np.isinf(theta):
                            n_infeasible += 1
                            continue

                        final = apply_gate(
                            test["base_action"].values,
                            test["terminal_confidence"].values,
                            theta,
                        )
                        m = compute_metrics(test["y_true"].values, final)
                        perm_fpr.append(m["fpr"])
                        perm_tpr.append(m["tpr"])
                        perm_f1.append(m["f1"])
                        perm_theta.append(theta)
                        perm_n_cal.append(n_cal_be)

                    n_feasible = len(perm_fpr)

                    if n_feasible == 0:
                        status = "INFEASIBLE" if n_infeasible > 0 else "NO_DATA"
                        rows.append({
                            "regime": regime, "dataset": ds, "alpha": alpha,
                            "method": method_name,
                            "theta_mean": np.nan, "theta_std": np.nan,
                            "FPR_mean": np.nan, "FPR_std": np.nan,
                            "TPR_mean": np.nan, "TPR_std": np.nan,
                            "F1_mean": np.nan, "F1_std": np.nan,
                            "guarantee_holds": np.nan,
                            "status": status,
                            "n_feasible": 0, "n_total_splits": n_total_splits,
                            "n_infeasible": n_infeasible,
                            "n_cal_be_mean": np.nan,
                        })
                        continue

                    # Mark with † if n_feasible < 10
                    status = "OK" if n_feasible >= 10 else f"OK†({n_feasible})"

                    rows.append({
                        "regime": regime, "dataset": ds, "alpha": alpha,
                        "method": method_name,
                        "theta_mean": np.mean(perm_theta),
                        "theta_std": np.std(perm_theta),
                        "FPR_mean": np.mean(perm_fpr),
                        "FPR_std": np.std(perm_fpr),
                        "TPR_mean": np.mean(perm_tpr),
                        "TPR_std": np.std(perm_tpr),
                        "F1_mean": np.mean(perm_f1),
                        "F1_std": np.std(perm_f1),
                        "guarantee_holds": np.mean(np.array(perm_fpr) <= alpha),
                        "status": status,
                        "n_feasible": n_feasible, "n_total_splits": n_total_splits,
                        "n_infeasible": n_infeasible,
                        "n_cal_be_mean": np.mean(perm_n_cal) if perm_n_cal else np.nan,
                    })

    result_df = pd.DataFrame(rows)
    save_table(result_df, output_dir / "calibration_comparison")

    print("\n=== E2 — Calibration Baselines ===")
    print(result_df.to_string(index=False, float_format="%.4f"))
    print("\nKey: 'guarantee_holds' = fraction of feasible permutations where FPR ≤ α")
    print("     † = computed over < 10 feasible splits (small-sample caveat)")

    # =================================================================
    # E1–E2 consistency check: conformal FPR/TPR should agree within 0.02
    # =================================================================
    e1_standard = output_dir.parent / "E1_main_pipeline" / "table_VII_standard.csv"
    e1_hardened = output_dir.parent / "E1_main_pipeline" / "table_VII_hardened.csv"

    for e1_path, regime_name in [(e1_standard, "standard"), (e1_hardened, "hardened")]:
        if not e1_path.exists():
            continue
        e1 = pd.read_csv(e1_path)
        e1_conf = e1[e1["method"] == "conformal"]
        e2_conf = result_df[(result_df["method"] == "conformal") &
                            (result_df["regime"] == regime_name)]

        for _, e1_row in e1_conf.iterrows():
            ds = e1_row.get("dataset")
            alpha = e1_row.get("alpha")
            e2_match = e2_conf[(e2_conf["dataset"] == ds) &
                               (e2_conf["alpha"] == alpha)]
            if len(e2_match) == 0:
                continue
            e2_row = e2_match.iloc[0]

            # Skip if either is INFEASIBLE/NaN
            if pd.isna(e1_row.get("FPR_mean")) or pd.isna(e2_row["FPR_mean"]):
                continue

            fpr_diff = abs(e1_row["FPR_mean"] - e2_row["FPR_mean"])
            tpr_diff = abs(e1_row["TPR_mean"] - e2_row["TPR_mean"])
            if fpr_diff > 0.02 or tpr_diff > 0.02:
                print(f"  ⚠ E1-E2 MISMATCH [{regime_name}] {ds} α={alpha}: "
                      f"FPR diff={fpr_diff:.4f}, TPR diff={tpr_diff:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="E2 — Calibration Baselines (Fixed / Val-tuned / Platt / Isotonic / Conformal)"
    )
    parser.add_argument("--scores", default=None)
    parser.add_argument("--output-dir", default="results/E2_baselines")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = get_project_root()
    out = ensure_dir(root / args.output_dir)
    scores = args.scores or str(root / "results/E0_score_dump/scores.parquet")

    if args.dry_run:
        methods_list = list(METHODS.keys())
        print("=== DRY RUN: E2 — Calibration Baselines ===")
        print(f"  Input:     {scores}")
        print(f"  Output:    {out}/")
        print(f"  Methods:   {methods_list}")
        print(f"  α sweep:   {ALPHA_SWEEP}")
        print(f"  Note:      Temperature scaling SKIPPED (no logits)")
        print(f"  sklearn:   {'available' if SKLEARN_OK else 'NOT available'}")
        sys.exit(0)

    run_e2(scores, out)
    print(f"\n[E2] Done. Results in {out}/")
