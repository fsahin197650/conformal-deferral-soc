#!/usr/bin/env python3
"""
E3 — Calibration-Size Sensitivity (the paper's intellectual core).

Closes the critique: If TPR ≈ 1.0 everywhere, any threshold sweep also works.
Conformal's sole defensible value is: guaranteed FPR control with a SMALL,
benign-only calibration set, without manual tuning.  This experiment
quantifies that advantage via bootstrap subsampling.

For each n_cal ∈ {25, 50, 100, 250, 500}:
  - B = 1000 bootstrap subsamples of size n_cal from benign-escalated cal pool
  - Each subsample → threshold via each method (E2's methods)
  - Evaluate on fixed test split

Metrics per (n_cal, α, method):
  - mean realized FPR
  - overshoot rate = P(realized FPR > α)   ← key plot
  - threshold variance across bootstrap samples

Expected input:
    results/E0_score_dump/scores.parquet

Expected output:
    results/E3_sensitivity/sensitivity_table.csv/.tex
    results/E3_sensitivity/overshoot_rate.pdf/.png

Run:
    python experiments/Q2_revision/E3_calibration_sensitivity.py
    python experiments/Q2_revision/E3_calibration_sensitivity.py --dry-run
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
    IEEE_SINGLE_COL,
    METHOD_COLORS,
    METHOD_LABELS,
    SEEDS,
    apply_gate,
    compute_conformal_threshold,
    compute_metrics,
    ensure_dir,
    get_benign_escalated,
    get_benign_escalated_scores,
    get_project_root,
    load_scores,
    save_figure,
    save_table,
    set_seed,
)
import matplotlib.pyplot as plt

try:
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    SKLEARN_OK = True
except ImportError:
    SKLEARN_OK = False

N_CAL_SWEEP = [25, 50, 100, 250, 500]
B_BOOTSTRAP = 1000


# =========================================================================
# Threshold selectors (operate on benign-escalated scores only, except
# Platt/Isotonic which receive the full cal_df for fitting).
# =========================================================================

def _conformal_from_be(be_scores: np.ndarray, alpha: float) -> float:
    return compute_conformal_threshold(be_scores, alpha)


def _validation_tuned_from_be(be_scores: np.ndarray, alpha: float) -> float:
    if len(be_scores) == 0:
        return 0.0
    return float(np.quantile(be_scores, 1 - alpha))


def _platt_from_be(
    be_scores: np.ndarray, alpha: float,
    platt_model=None,
) -> float:
    """Platt threshold: uses pre-fitted model to calibrate, then quantile."""
    if platt_model is None or len(be_scores) == 0:
        return _validation_tuned_from_be(be_scores, alpha)
    proba = platt_model.predict_proba(be_scores.reshape(-1, 1))[:, 1]
    order = np.argsort(proba)
    sorted_raw = be_scores[order]
    n = len(sorted_raw)
    k = min(int(np.ceil((1 - alpha) * n)), n)
    return float(sorted_raw[max(k - 1, 0)])


def _isotonic_from_be(
    be_scores: np.ndarray, alpha: float,
    iso_model=None,
) -> float:
    """Isotonic threshold: uses pre-fitted model."""
    if iso_model is None or len(be_scores) == 0:
        return _validation_tuned_from_be(be_scores, alpha)
    proba = iso_model.predict(be_scores)
    order = np.argsort(proba)
    sorted_raw = be_scores[order]
    n = len(sorted_raw)
    k = min(int(np.ceil((1 - alpha) * n)), n)
    return float(sorted_raw[max(k - 1, 0)])


# =========================================================================
# Main experiment
# =========================================================================

def run_e3(scores_path: str, output_dir: Path) -> None:
    set_seed(42)
    rng = np.random.default_rng(42)
    rows: List[Dict] = []
    all_datasets = set()

    for regime in ["standard", "hardened"]:
        df = load_scores(scores_path, regime=regime)
        if len(df) == 0:
            print(f"[E3] No data for regime={regime}, skipping.")
            continue

        datasets = sorted(df["dataset"].unique())

        for ds in datasets:
            ds_df = df[df["dataset"] == ds]

            # Fixed seed split: first 5 cal, last 5 test
            cal_seeds = SEEDS[:5]
            test_seeds = SEEDS[5:]
            cal_df = ds_df[ds_df["seed"].isin(cal_seeds)]
            test_df = ds_df[ds_df["seed"].isin(test_seeds)]

            if len(cal_df) == 0 or len(test_df) == 0:
                continue

            # Full benign-escalated pool for subsampling
            be_pool = get_benign_escalated_scores(cal_df)
            if len(be_pool) < N_CAL_SWEEP[0]:
                print(f"[E3] WARNING: {regime}/{ds} has only {len(be_pool)} "
                      f"benign-escalated cal scores — need at least "
                      f"{N_CAL_SWEEP[0]}. Skipping.")
                continue

            all_datasets.add(ds)

            # Pre-fit Platt and Isotonic on full cal
            platt_model = None
            iso_model = None
            if SKLEARN_OK and len(np.unique(cal_df["y_true"])) >= 2:
                c_all = cal_df["terminal_confidence"].values.reshape(-1, 1)
                y_all = cal_df["y_true"].values
                platt_model = LogisticRegression(max_iter=2000, solver="lbfgs")
                platt_model.fit(c_all, y_all)
                iso_model = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
                iso_model.fit(cal_df["terminal_confidence"].values, y_all)

            method_fns = {
                "conformal": lambda s, a: _conformal_from_be(s, a),
                "validation_tuned": lambda s, a: _validation_tuned_from_be(s, a),
            }
            if SKLEARN_OK and platt_model is not None:
                method_fns["platt"] = lambda s, a: _platt_from_be(s, a, platt_model)
                method_fns["isotonic"] = lambda s, a: _isotonic_from_be(s, a, iso_model)

            print(f"[E3] {regime}/{ds} | Pool size: {len(be_pool)} | "
                  f"Methods: {list(method_fns.keys())}")

            for n_cal in N_CAL_SWEEP:
                if n_cal > len(be_pool):
                    print(f"  n_cal={n_cal} > pool size {len(be_pool)} — skipping")
                    continue

                for alpha in ALPHA_SWEEP:
                    # Pre-compute test benign-escalated mask (fixed across bootstrap)
                    test_be_mask = ((test_df["y_true"].values == 0) &
                                    (test_df["base_action"].values == "escalate"))
                    test_be_conf = test_df.loc[test_be_mask,
                                               "terminal_confidence"].values

                    for method_name, method_fn in method_fns.items():
                        boot_fprs = []
                        boot_cond_fprs = []
                        boot_thetas = []

                        for _ in range(B_BOOTSTRAP):
                            idx = rng.choice(len(be_pool), size=n_cal, replace=True)
                            be_sub = be_pool[idx]

                            theta = method_fn(be_sub, alpha)
                            if np.isinf(theta) or np.isnan(theta):
                                continue

                            final = apply_gate(
                                test_df["base_action"].values,
                                test_df["terminal_confidence"].values,
                                theta,
                            )
                            m = compute_metrics(test_df["y_true"].values, final)
                            boot_fprs.append(m["fpr"])
                            boot_thetas.append(theta)

                            # Conditional pass-rate: P(pass | benign, base-escalated)
                            if len(test_be_conf) > 0:
                                cond_pass = float((test_be_conf > theta).mean())
                            else:
                                cond_pass = 0.0
                            boot_cond_fprs.append(cond_pass)

                        if not boot_fprs:
                            continue

                        fpr_arr = np.array(boot_fprs)
                        cond_arr = np.array(boot_cond_fprs)
                        theta_arr = np.array(boot_thetas)

                        rows.append({
                            "regime": regime,
                            "dataset": ds,
                            "n_cal": n_cal,
                            "alpha": alpha,
                            "method": method_name,
                            "mean_FPR": fpr_arr.mean(),
                            "std_FPR": fpr_arr.std(),
                            "cond_overshoot": (cond_arr > alpha).mean(),
                            "uncond_overshoot": (fpr_arr > alpha).mean(),
                            "theta_mean": theta_arr.mean(),
                            "theta_std": theta_arr.std(),
                            "theta_variance": theta_arr.var(),
                        })

            print(f"  [E3] {regime}/{ds} done.")

    result_df = pd.DataFrame(rows)
    save_table(result_df, output_dir / "sensitivity_table")

    print("\n=== E3 — Calibration-Size Sensitivity ===")
    if len(result_df) > 0:
        print(result_df.to_string(index=False, float_format="%.4f"))
    else:
        print("  No feasible results (insufficient benign-escalated samples).")

    # ----- Plot: overshoot rate vs n_cal, one curve per method -----
    alphas_to_plot = [0.05, 0.10]
    if len(result_df) == 0:
        return
    for regime in result_df["regime"].unique():
        regime_df = result_df[result_df["regime"] == regime]
        for ds in regime_df["dataset"].unique():
            for alpha in alphas_to_plot:
                sub = regime_df[(regime_df["dataset"] == ds) & (regime_df["alpha"] == alpha)]
                if len(sub) == 0:
                    continue

                fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL, 2.5))
                for method in sub["method"].unique():
                    ms = sub[sub["method"] == method].sort_values("n_cal")
                    color = METHOD_COLORS.get(method, "#333333")
                    label = METHOD_LABELS.get(method, method)
                    col = "cond_overshoot" if "cond_overshoot" in ms.columns \
                          else "overshoot_rate"
                    ax.plot(ms["n_cal"], ms[col],
                            marker="o", markersize=4, linewidth=1.5,
                            color=color, label=label)

                ax.set_xlabel("Calibration set size ($n_{cal}$)")
                ax.set_ylabel(f"Cond. overshoot (pass-rate > α={alpha})")
                ax.set_title(f"{ds} [{regime}] — α = {alpha}")
                ax.set_ylim(-0.02, 1.02)
                ax.axhline(y=0, color="black", linewidth=0.5, linestyle="--")
                ax.legend(loc="upper right", framealpha=0.8)
                ax.grid(axis="y", alpha=0.3)

                fname = f"overshoot_rate_{regime}_{ds.replace('-', '_')}_alpha{alpha}"
                save_figure(fig, output_dir / fname)
                print(f"  Figure saved: {fname}.pdf/.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="E3 — Calibration-Size Sensitivity (bootstrap subsampling)"
    )
    parser.add_argument("--scores", default=None)
    parser.add_argument("--output-dir", default="results/E3_sensitivity")
    parser.add_argument("--bootstrap", type=int, default=B_BOOTSTRAP,
                        help=f"Number of bootstrap repeats (default: {B_BOOTSTRAP})")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = get_project_root()
    out = ensure_dir(root / args.output_dir)
    scores = args.scores or str(root / "results/E0_score_dump/scores.parquet")
    B_BOOTSTRAP = args.bootstrap

    if args.dry_run:
        print("=== DRY RUN: E3 — Calibration-Size Sensitivity ===")
        print(f"  Input:       {scores}")
        print(f"  Output:      {out}/")
        print(f"  n_cal sweep: {N_CAL_SWEEP}")
        print(f"  B bootstrap: {B_BOOTSTRAP}")
        print(f"  α sweep:     {ALPHA_SWEEP}")
        print(f"  sklearn:     {'available' if SKLEARN_OK else 'NOT available'}")
        sys.exit(0)

    run_e3(scores, out)
    print(f"\n[E3] Done. Results in {out}/")
