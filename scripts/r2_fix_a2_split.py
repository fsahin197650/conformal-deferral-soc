#!/usr/bin/env python3
"""
r2_fix_a2_split.py — R2: Test whether fixing the A2 positional split
to a stratified shuffle changes Table 6 overshoot numbers.

If numbers match to 3 decimals → option (a): the fix is safe.
If they move → STOP, report, choose option (b).

Usage:
    python experiments/Q2_revision/r2_fix_a2_split.py \
        --repo-root .
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def compute_conformal_threshold(be_scores: np.ndarray, alpha: float) -> float:
    scores = np.sort(np.asarray(be_scores, dtype=float))
    n = len(scores)
    if n == 0:
        return float("inf")
    k = math.ceil((1 - alpha) * (n + 1))
    if k > n:
        return float("inf")
    if k < 1:
        k = 1
    return float(scores[k - 1])


def validation_tuned_threshold(be_scores: np.ndarray, alpha: float) -> float:
    if len(be_scores) == 0:
        return 0.0
    return float(np.quantile(be_scores, 1 - alpha))


B_BOOTSTRAP = 1000
N_CAL_SWEEP = [25, 50, 100, 250, 500]
ALPHA_SWEEP = [0.01, 0.05, 0.10, 0.15, 0.20]
RNG_SEED = 42


def run_sweep(cal_pool, eval_scores, rng):
    """Run bootstrap sweep, return {(n_cal, alpha, method): overshoot}."""
    results = {}
    pool_size = len(cal_pool)

    for n_cal in N_CAL_SWEEP:
        if n_cal > pool_size:
            continue
        for alpha in ALPHA_SWEEP:
            for method_name, method_fn in [
                ("conformal", compute_conformal_threshold),
                ("validation_tuned", validation_tuned_threshold),
            ]:
                overshoot_count = 0
                valid = 0
                for _ in range(B_BOOTSTRAP):
                    idx = rng.choice(pool_size, size=n_cal, replace=True)
                    sub = cal_pool[idx]
                    theta = method_fn(sub, alpha)
                    if np.isinf(theta) or np.isnan(theta):
                        continue
                    valid += 1
                    if len(eval_scores) > 0 and (eval_scores > theta).mean() > alpha:
                        overshoot_count += 1
                if valid > 0:
                    results[(n_cal, alpha, method_name)] = overshoot_count / valid
                else:
                    results[(n_cal, alpha, method_name)] = float("nan")
    return results


def main():
    parser = argparse.ArgumentParser(description="R2 — Test A2 split fix")
    parser.add_argument("--repo-root", default=None)
    args = parser.parse_args()

    ROOT = Path(args.repo_root) if args.repo_root else Path(__file__).resolve().parent.parent.parent
    RESULTS = ROOT / "results"

    sys.path.insert(0, str(ROOT / "experiments" / "Q2_revision"))

    # Load E8 scores
    e8_path = RESULTS / "E8_classifiers/E8_scores.parquet"
    if not e8_path.exists():
        print(f"FATAL: {e8_path} not found"); sys.exit(1)

    e8 = pd.read_parquet(e8_path)
    lr = e8[(e8["model"] == "logistic_regression") &
            (e8["test_set"] == "CIC-IDS2017-holdout")].copy()
    n = len(lr)

    print(f"LR holdout: {n} rows, {lr['y_true'].sum()} threat, "
          f"{(lr['y_true']==0).sum()} benign")

    # =====================================================================
    # OLD split (positional, threat-first bug)
    # =====================================================================
    print("\n" + "=" * 70)
    print("OLD split: iloc[:n//2] (positional, threat-first)")
    print("=" * 70)

    cal_old = lr.iloc[:n // 2]
    test_old = lr.iloc[n // 2:]
    print(f"  cal: {len(cal_old)} rows, threat={cal_old['y_true'].sum()}, "
          f"benign={(cal_old['y_true']==0).sum()}")
    print(f"  test: {len(test_old)} rows, threat={test_old['y_true'].sum()}, "
          f"benign={(test_old['y_true']==0).sum()}")

    cal_fb_old = cal_old[cal_old["y_true"] == 0]["terminal_confidence"].values
    test_fb_old = test_old[test_old["y_true"] == 0]["terminal_confidence"].values

    rng_old = np.random.default_rng(RNG_SEED)
    old_results = run_sweep(cal_fb_old, test_fb_old, rng_old)

    # =====================================================================
    # NEW split (stratified shuffle)
    # =====================================================================
    print("\n" + "=" * 70)
    print("NEW split: stratified shuffle (50/50, preserving threat ratio)")
    print("=" * 70)

    rng_split = np.random.default_rng(RNG_SEED)
    threat_idx = lr.index[lr["y_true"] == 1].values
    benign_idx = lr.index[lr["y_true"] == 0].values

    rng_split.shuffle(threat_idx)
    rng_split.shuffle(benign_idx)

    n_t_cal = len(threat_idx) // 2
    n_b_cal = len(benign_idx) // 2

    cal_idx = np.concatenate([threat_idx[:n_t_cal], benign_idx[:n_b_cal]])
    test_idx = np.concatenate([threat_idx[n_t_cal:], benign_idx[n_b_cal:]])

    cal_new = lr.loc[cal_idx]
    test_new = lr.loc[test_idx]
    print(f"  cal: {len(cal_new)} rows, threat={cal_new['y_true'].sum()}, "
          f"benign={(cal_new['y_true']==0).sum()}")
    print(f"  test: {len(test_new)} rows, threat={test_new['y_true'].sum()}, "
          f"benign={(test_new['y_true']==0).sum()}")

    cal_fb_new = cal_new[cal_new["y_true"] == 0]["terminal_confidence"].values
    test_fb_new = test_new[test_new["y_true"] == 0]["terminal_confidence"].values

    rng_new = np.random.default_rng(RNG_SEED)
    new_results = run_sweep(cal_fb_new, test_fb_new, rng_new)

    # =====================================================================
    # Compare
    # =====================================================================
    print("\n" + "=" * 70)
    print("Comparison: old vs new overshoot")
    print("=" * 70)

    print(f"\n  {'method':20s} {'n_cal':>5s} {'alpha':>5s} {'OLD':>8s} {'NEW':>8s} {'DELTA':>8s} {'OK?':>5s}")
    max_delta = 0
    all_ok = True
    for key in sorted(old_results.keys()):
        n_cal, alpha, method = key
        old_v = old_results[key]
        new_v = new_results.get(key, float("nan"))
        delta = abs(old_v - new_v) if not (np.isnan(old_v) or np.isnan(new_v)) else float("nan")
        ok = delta < 0.001 if not np.isnan(delta) else True  # 3 decimals
        if not np.isnan(delta):
            max_delta = max(max_delta, delta)
        if not ok:
            all_ok = False
        print(f"  {method:20s} {n_cal:5d} {alpha:5.2f} {old_v:8.3f} {new_v:8.3f} "
              f"{delta:8.4f} {'✓' if ok else '✗'}")

    print(f"\n  Max delta: {max_delta:.4f}")
    if all_ok:
        print("  ✓ ALL CELLS MATCH TO 3 DECIMALS — option (a) is safe")
    else:
        print("  ✗ CELLS MOVED — option (a) is NOT safe, use option (b)")
        print("  STOP: Numbers moved. This contradicts T4. Do not fix the split.")

    print(f"\n  Pool sizes:")
    print(f"    OLD cal full-benign: {len(cal_fb_old)}")
    print(f"    NEW cal full-benign: {len(cal_fb_new)}")
    print(f"    OLD test full-benign: {len(test_fb_old)}")
    print(f"    NEW test full-benign: {len(test_fb_new)}")

    print("\nDone.")


if __name__ == "__main__":
    main()
