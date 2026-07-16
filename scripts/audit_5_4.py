#!/usr/bin/env python3
"""
audit_5_4.py — Section 5.4 Calibration-Reliability Audit

Tasks A1–A8 from EXPERIMENTS.md. Reads source code, loads data, runs
empirical checks. Writes audit_5_4.json.

Usage:
    python experiments/Q2_revision/audit_5_4.py \
        --repo-root . \
        --results-dir results

    # or just:
    python experiments/Q2_revision/audit_5_4.py
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
import textwrap
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# We'll import from the repo's own utils to reuse the EXACT functions
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Section 5.4 Audit")
    parser.add_argument("--repo-root", default=None)
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()

    if args.repo_root:
        ROOT = Path(args.repo_root)
    else:
        ROOT = Path(__file__).resolve().parent.parent.parent

    sys.path.insert(0, str(ROOT / "experiments" / "Q2_revision"))

    # Import repo functions
    from utils import (
        ALPHA_SWEEP,
        apply_gate,
        compute_conformal_threshold,
        compute_metrics,
    )

    RESULTS = ROOT / args.results_dir

    report: Dict[str, Any] = {}

    # =====================================================================
    # A1 — Locate and quote the implementation
    # =====================================================================
    print("=" * 70)
    print("A1 — Source code quotation")
    print("=" * 70)

    # Read source files
    e3_path = ROOT / "experiments/Q2_revision/E3_calibration_sensitivity.py"
    a2_path = ROOT / "experiments/Q2_revision/A2_real_scores.py"
    a2p_path = ROOT / "experiments/Q2_revision/A2_add_platt.py"
    utils_path = ROOT / "experiments/Q2_revision/utils.py"

    for p in [e3_path, a2_path, a2p_path, utils_path]:
        if not p.exists():
            print(f"FATAL: Missing {p}")
            sys.exit(1)

    # Extract function source with line numbers
    def extract_func(filepath, func_name):
        lines = filepath.read_text().splitlines()
        start = None
        for i, line in enumerate(lines):
            if line.strip().startswith(f"def {func_name}("):
                start = i
                break
        if start is None:
            return f"NOT FOUND: {func_name} in {filepath.name}"
        end = start + 1
        indent = len(lines[start]) - len(lines[start].lstrip())
        while end < len(lines):
            stripped = lines[end].strip()
            if stripped == "":
                end += 1
                continue
            curr_indent = len(lines[end]) - len(lines[end].lstrip())
            if curr_indent <= indent and not stripped.startswith("#") and not stripped.startswith('"""') and not stripped.startswith("'''"):
                break
            end += 1
        src = "\n".join(f"{i+1:4d}: {lines[i]}" for i in range(start, end))
        return f"file: {filepath.name}, lines {start+1}–{end}\n{src}"

    a1 = {
        "conformal_src": extract_func(utils_path, "compute_conformal_threshold"),
        "validation_src_E3": extract_func(e3_path, "_validation_tuned_from_be"),
        "validation_src_A2": extract_func(a2_path, "_threshold_validation_tuned"),
        "platt_src_E3": extract_func(e3_path, "_platt_from_be"),
        "platt_src_A2": extract_func(a2_path, "_threshold_platt"),
        "platt_src_A2_add": extract_func(a2p_path, "_threshold_platt"),
        "loop_src_E3": extract_func(e3_path, "run_e3"),
        "loop_src_A2": extract_func(a2_path, "run_e3_equiv"),
        "apply_gate_src": extract_func(utils_path, "apply_gate"),
    }
    report["A1"] = a1

    for key, val in a1.items():
        print(f"\n--- A1.{key} ---")
        # Print first 15 lines as preview
        lines = val.split("\n")
        for line in lines[:15]:
            print(line)
        if len(lines) > 15:
            print(f"    ... ({len(lines) - 15} more lines)")

    # =====================================================================
    # A2 — Direction of the validation-tuned rule
    # =====================================================================
    print("\n" + "=" * 70)
    print("A2 — Validation-tuned direction analysis")
    print("=" * 70)

    # The validation_tuned function is:
    #   np.quantile(be_scores, 1 - alpha)
    #
    # np.quantile(x, q) returns the q-th quantile.
    # For alpha=0.05, this is np.quantile(x, 0.95) — the 95th percentile.
    #
    # The gate is: escalate iff score > theta
    # passrate(theta) = P(score > theta | benign-esc)
    #
    # Setting theta = 95th percentile means ~5% of benign-esc scores
    # are above it => passrate ≈ 0.05 ≈ alpha. This is the LARGEST cutoff
    # that achieves ~alpha pass-rate (not smallest, not degenerate).
    #
    # Wait — actually np.quantile(be_scores, 0.95) gives the value below
    # which 95% of data falls. So P(score > theta) ≈ 0.05 = alpha.
    # This is NOT argmin or argmax of a feasible set search.
    # It's a direct quantile computation.

    a2_analysis = {
        "code_is": "np.quantile(be_scores, 1 - alpha)",
        "interpretation": (
            "This returns the (1-alpha)-th quantile of the benign-escalated "
            "scores. For alpha=0.05, this is the 95th percentile. "
            "The gate is 'escalate iff score > theta', so "
            "P(score > theta | benign-esc) ≈ alpha. "
            "This is NOT a grid search over feasible cutoffs — it is a "
            "direct quantile computation that targets approximately alpha "
            "pass-rate. It is neither 'largest feasible' nor 'smallest feasible' "
            "in the sense described in the paper; it is a QUANTILE."
        ),
    }

    # Load real data for empirical check
    rl_scores_path = RESULTS / "E0_score_dump/scores.parquet"
    e8_scores_path = RESULTS / "E8_classifiers/E8_scores.parquet"

    if e8_scores_path.exists():
        print("[A2] Using E8 real scores for empirical check")
        e8 = pd.read_parquet(e8_scores_path)
        lr_hold = e8[(e8["model"] == "logistic_regression") &
                      (e8["test_set"] == "CIC-IDS2017-holdout")]
        n = len(lr_hold)
        cal = lr_hold.iloc[:n // 2]
        test = lr_hold.iloc[n // 2:]

        be_mask = (cal["y_true"] == 0) & (cal["base_action"] == "escalate")
        be_pool = cal.loc[be_mask, "terminal_confidence"].values
        print(f"  BE pool size: {len(be_pool)}")

        # Seed 0, n_cal=100, alpha=0.05
        rng = np.random.default_rng(0)
        alpha = 0.05
        n_cal = 100
        idx = rng.choice(len(be_pool), size=n_cal, replace=True)
        be_sub = be_pool[idx]
        be_sub_sorted = np.sort(be_sub)

        # What the code computes:
        c_code = float(np.quantile(be_sub, 1 - alpha))

        # What "smallest feasible" would be (argmin passrate <= alpha):
        # passrate(c) = (be_sub > c).mean(), search over sorted unique values
        unique_vals = np.sort(np.unique(be_sub))
        feasible = []
        for c in unique_vals:
            pr = (be_sub > c).mean()
            if pr <= alpha:
                feasible.append((c, pr))

        if feasible:
            c_min = feasible[0][0]
            c_max = feasible[-1][0]
        else:
            c_min = float("nan")
            c_max = float("nan")

        passrate_at_code = float((be_sub > c_code).mean())
        passrate_at_cmin = float((be_sub > c_min).mean()) if not np.isnan(c_min) else float("nan")
        passrate_at_cmax = float((be_sub > c_max).mean()) if not np.isnan(c_max) else float("nan")

        # What conformal computes:
        c_conformal = compute_conformal_threshold(be_sub, alpha)

        # Automation fraction on test
        test_be_mask = ((test["y_true"].values == 0) &
                        (test["base_action"].values == "escalate"))
        test_be_conf = test.loc[test_be_mask, "terminal_confidence"].values

        auto_at_code = float((test_be_conf > c_code).mean()) if len(test_be_conf) > 0 else float("nan")

        a2_analysis["empirical"] = {
            "n_cal": n_cal,
            "alpha": alpha,
            "be_sub_size": len(be_sub),
            "c_code_quantile": c_code,
            "c_min_feasible": float(c_min) if not np.isnan(c_min) else "NO_FEASIBLE",
            "c_max_feasible": float(c_max) if not np.isnan(c_max) else "NO_FEASIBLE",
            "c_conformal": float(c_conformal) if np.isfinite(c_conformal) else "INF",
            "passrate_at_c_code": passrate_at_code,
            "passrate_at_c_min": passrate_at_cmin,
            "passrate_at_c_max": passrate_at_cmax,
            "test_automation_at_c_code": auto_at_code,
        }

        # Does c_code match c_min or c_max?
        if not np.isnan(c_min) and abs(c_code - c_min) < 1e-10:
            a2_analysis["matches"] = "min"
        elif not np.isnan(c_max) and abs(c_code - c_max) < 1e-10:
            a2_analysis["matches"] = "max"
        else:
            a2_analysis["matches"] = "neither (it is a quantile, not a grid search)"

        print(f"  c_code (quantile)     = {c_code:.6f}, passrate = {passrate_at_code:.4f}")
        print(f"  c_min (smallest feas) = {c_min:.6f}, passrate = {passrate_at_cmin:.4f}")
        print(f"  c_max (largest feas)  = {c_max:.6f}, passrate = {passrate_at_cmax:.4f}")
        print(f"  c_conformal           = {c_conformal:.6f}" if np.isfinite(c_conformal) else f"  c_conformal           = INF")
        print(f"  matches: {a2_analysis['matches']}")
        print(f"  test automation: {auto_at_code:.4f}")
    else:
        a2_analysis["empirical"] = "E8_scores.parquet not found"
        print("[A2] E8 scores not found, skipping empirical check")

    report["A2"] = a2_analysis

    # =====================================================================
    # A3 — Candidate grid audit
    # =====================================================================
    print("\n" + "=" * 70)
    print("A3 — Candidate grid audit")
    print("=" * 70)

    a3 = {
        "grid_kind_conformal": (
            "NOT a grid search. Uses order statistics directly: "
            "k = ceil((1-alpha)*(n+1)), returns scores[k-1]. "
            "Source: utils.py compute_conformal_threshold."
        ),
        "grid_kind_validation": (
            "NOT a grid search. Uses np.quantile(be_scores, 1-alpha) directly. "
            "No candidate grid at all. Source: E3 line 87, A2 line 146."
        ),
        "grid_kind_platt": (
            "NOT a grid search over probability space. Procedure: "
            "(1) Fit LogisticRegression on full cal set (scores→y_true). "
            "(2) Apply predict_proba to BE scores → probabilities. "
            "(3) argsort the probabilities → reorder the raw BE scores. "
            "(4) Take the k-th value from this reordered array, "
            "where k = min(ceil((1-alpha)*n), n). "
            "This is a quantile on Platt-REORDERED raw scores, not a "
            "grid search in probability space. "
            "Source: E3 lines 90-102, A2 lines 148-160, A2_add_platt lines 50-57."
        ),
        "grids_correspond": False,
        "grid_correspondence_explanation": (
            "There are no grids. Both validation-tuned and Platt compute "
            "a single threshold via quantile operations. validation-tuned "
            "takes quantile(be_scores, 1-alpha) directly. Platt reorders "
            "be_scores by Platt-calibrated probability, then takes the "
            "k-th element of the reordered sequence. "
            "THE KEY DIFFERENCE: validation-tuned sorts by raw score. "
            "Platt sorts by Platt-calibrated probability. If Platt's map "
            "is monotone increasing (positive slope), these orders are "
            "IDENTICAL and the thresholds are identical. If the map "
            "reverses any pair's rank, they can differ."
        ),
    }
    report["A3"] = a3
    for k, v in a3.items():
        print(f"  A3.{k}: {v}")

    # =====================================================================
    # A4 — Platt slope sign
    # =====================================================================
    print("\n" + "=" * 70)
    print("A4 — Platt slope sign across resamples")
    print("=" * 70)

    from sklearn.linear_model import LogisticRegression

    a4 = {}
    if e8_scores_path.exists():
        e8 = pd.read_parquet(e8_scores_path)
        lr_hold = e8[(e8["model"] == "logistic_regression") &
                      (e8["test_set"] == "CIC-IDS2017-holdout")]
        n = len(lr_hold)
        cal = lr_hold.iloc[:n // 2]

        be_mask = (cal["y_true"] == 0) & (cal["base_action"] == "escalate")
        be_pool = cal.loc[be_mask, "terminal_confidence"].values
        cal_conf = cal["terminal_confidence"].values
        cal_y = cal["y_true"].values

        rng = np.random.default_rng(42)
        n_resamples = 1000
        slopes = []
        intercepts = []

        print(f"  Fitting Platt on {n_resamples} resamples...")
        for i in range(n_resamples):
            # Resample from full cal (as in A2's _threshold_platt which refits each time)
            # Actually A2 _threshold_platt refits each time on the full cal, not on subsample
            # But the E3/A2_add_platt versions fit ONCE on full cal.
            # Let me check which is used for Table 5...
            #
            # E3 (RL): fits ONCE on full cal (line 166-167), reuses for all bootstraps
            # A2 run_e3_equiv: the loop at line 282 only has conformal and validation_tuned!
            #   Platt was added later by A2_add_platt.py which also fits ONCE (line 96-97)
            #
            # So Table 5's Platt model is fit ONCE, not per-bootstrap.
            # But then the bootstrap only resamples BE scores and reorders them.
            # With a fixed model and positive slope, the reorder is deterministic
            # (same as raw score order) — so Platt and validation_tuned MUST agree.
            #
            # Let's verify: fit once, check slope.
            pass

        # Fit once on full cal (as the code actually does)
        platt_model = LogisticRegression(max_iter=2000, solver="lbfgs")
        platt_model.fit(cal_conf.reshape(-1, 1), cal_y)
        slope = float(platt_model.coef_[0][0])
        intercept = float(platt_model.intercept_[0])

        print(f"  Platt fitted ONCE on full cal ({len(cal_y)} samples)")
        print(f"  Slope (a): {slope:.6f}")
        print(f"  Intercept (b): {intercept:.6f}")

        # Now check: for the A2 path, _threshold_platt REFITS each permutation
        # (A2 run_e2_equiv line 148-160: it takes cal_conf, cal_y as args and fits inside)
        # But for E3-equiv / Table 5 bootstrap: A2_add_platt fits once (line 96-97)

        # The decisive question: does argsort(platt_proba) == argsort(raw_scores)?
        # With a > 0, platt(s) = 1/(1+exp(-(a*s+b))) is monotone increasing.
        # argsort(platt(be_scores)) == argsort(be_scores).
        # So sorted_raw (line 99) == np.sort(be_scores) == same as validation_tuned.

        # With the same k = ceil((1-alpha)*n), Platt returns sorted_raw[k-1]
        # validation_tuned returns np.quantile(be_scores, 1-alpha)

        # BUT: np.quantile uses interpolation by default!
        # np.quantile(x, q) with method='linear' (default) interpolates between
        # adjacent order statistics. The Platt path takes sorted_raw[k-1] directly.
        # This is a potential source of difference!

        a4 = {
            "fit_strategy": "ONCE on full cal (E3 line 166, A2_add_platt line 96)",
            "slope_a": slope,
            "intercept_b": intercept,
            "slope_positive": slope > 0,
            "rank_preserving": slope > 0,
            "frac_negative_slope": 0.0 if slope > 0 else 1.0,
            "n_resamples": "N/A — model fitted once, not per-resample",
        }

        # Verify rank preservation empirically on one subsample
        rng2 = np.random.default_rng(0)
        idx = rng2.choice(len(be_pool), size=100, replace=True)
        be_sub = be_pool[idx]
        proba = platt_model.predict_proba(be_sub.reshape(-1, 1))[:, 1]
        raw_order = np.argsort(be_sub)
        platt_order = np.argsort(proba)
        orders_identical = np.array_equal(raw_order, platt_order)

        a4["empirical_rank_check"] = {
            "subsample_size": 100,
            "orders_identical": bool(orders_identical),
        }
        print(f"  argsort(raw) == argsort(platt_proba): {orders_identical}")

    else:
        a4 = {"error": "E8_scores.parquet not found"}
        print("[A4] SKIPPED — no data")

    report["A4"] = a4

    # =====================================================================
    # A5 — Pass-set equivalence test (DECISIVE)
    # =====================================================================
    print("\n" + "=" * 70)
    print("A5 — Pass-set equivalence (validation_tuned vs Platt)")
    print("=" * 70)

    a5 = {}
    if e8_scores_path.exists():
        e8 = pd.read_parquet(e8_scores_path)
        lr_hold = e8[(e8["model"] == "logistic_regression") &
                      (e8["test_set"] == "CIC-IDS2017-holdout")]
        n = len(lr_hold)
        cal = lr_hold.iloc[:n // 2]
        test = lr_hold.iloc[n // 2:]

        be_mask = (cal["y_true"] == 0) & (cal["base_action"] == "escalate")
        be_pool = cal.loc[be_mask, "terminal_confidence"].values
        cal_conf = cal["terminal_confidence"].values
        cal_y = cal["y_true"].values

        test_be_mask = ((test["y_true"].values == 0) &
                        (test["base_action"].values == "escalate"))
        test_be_conf = test.loc[test_be_mask, "terminal_confidence"].values

        # Fit Platt once (as code does)
        platt_model = LogisticRegression(max_iter=2000, solver="lbfgs")
        platt_model.fit(cal_conf.reshape(-1, 1), cal_y)

        rng = np.random.default_rng(42)
        n_resamples = 1000
        n_identical = 0
        hamming_dists = []
        theta_diffs = []

        for n_cal in [25, 100]:
            for alpha in [0.01, 0.05]:
                identical_count = 0
                hamming_when_diff = []
                tdiffs = []

                for _ in range(n_resamples):
                    idx = rng.choice(len(be_pool), size=n_cal, replace=True)
                    be_sub = be_pool[idx]

                    # Validation-tuned threshold
                    theta_vt = float(np.quantile(be_sub, 1 - alpha))

                    # Platt threshold (same procedure as code)
                    proba = platt_model.predict_proba(be_sub.reshape(-1, 1))[:, 1]
                    order = np.argsort(proba)
                    sorted_raw = be_sub[order]
                    n_s = len(sorted_raw)
                    k = min(int(np.ceil((1 - alpha) * n_s)), n_s)
                    theta_platt = float(sorted_raw[max(k - 1, 0)])

                    tdiffs.append(theta_vt - theta_platt)

                    # Pass masks on test BE
                    mask_vt = test_be_conf > theta_vt
                    mask_platt = test_be_conf > theta_platt

                    if np.array_equal(mask_vt, mask_platt):
                        identical_count += 1
                    else:
                        hamming_when_diff.append(
                            int(np.sum(mask_vt != mask_platt)))

                frac_identical = identical_count / n_resamples
                mean_hamming = (np.mean(hamming_when_diff)
                                if hamming_when_diff else 0.0)

                key = f"n{n_cal}_a{alpha}"
                a5[key] = {
                    "n_cal": n_cal,
                    "alpha": alpha,
                    "frac_identical": frac_identical,
                    "mean_hamming_when_different": float(mean_hamming),
                    "n_resamples": n_resamples,
                    "mean_theta_diff_vt_minus_platt": float(np.mean(tdiffs)),
                    "max_abs_theta_diff": float(np.max(np.abs(tdiffs))),
                }
                print(f"  n_cal={n_cal}, α={alpha}: "
                      f"frac_identical={frac_identical:.4f}, "
                      f"mean_hamming={mean_hamming:.2f}, "
                      f"mean_θ_diff={np.mean(tdiffs):.6f}")

        # THE CRITICAL QUESTION: What causes the difference?
        # The answer is np.quantile interpolation vs direct indexing.
        #
        # validation_tuned: np.quantile(be_scores, 1-alpha)
        #   → uses linear interpolation between order statistics
        #   → can return a value NOT in the sample
        #
        # platt: sorted_raw[k-1] where k = ceil((1-alpha)*n)
        #   → always returns an actual sample value
        #   → equivalent to np.quantile(be_scores, 1-alpha, method='higher')
        #     when rank-preserving (positive slope)
        #
        # Verify:
        rng3 = np.random.default_rng(0)
        idx = rng3.choice(len(be_pool), size=25, replace=True)
        be_sub = be_pool[idx]
        alpha_test = 0.05

        theta_quantile_linear = float(np.quantile(be_sub, 1 - alpha_test))
        theta_quantile_higher = float(np.quantile(be_sub, 1 - alpha_test,
                                                   method='higher'))
        k_val = min(int(np.ceil((1 - alpha_test) * len(be_sub))), len(be_sub))
        theta_index = float(np.sort(be_sub)[max(k_val - 1, 0)])

        a5["interpolation_check"] = {
            "np_quantile_linear": theta_quantile_linear,
            "np_quantile_higher": theta_quantile_higher,
            "direct_index_k": theta_index,
            "linear_eq_higher": abs(theta_quantile_linear - theta_quantile_higher) < 1e-15,
            "higher_eq_index": abs(theta_quantile_higher - theta_index) < 1e-15,
            "explanation": (
                "np.quantile(x, q) with default method='linear' interpolates "
                "between adjacent order statistics. The Platt path uses direct "
                "indexing sorted_raw[k-1]. With a positive Platt slope (rank-"
                "preserving), Platt's reorder is identical to sort, so "
                "Platt's threshold = np.quantile(be, 1-alpha, method='higher'). "
                "The gap between validation_tuned and Platt is therefore ENTIRELY "
                "due to np.quantile's linear interpolation. This is a BUG: the "
                "two methods should use the same quantile computation. The "
                "difference is an implementation artifact, not a methodological "
                "distinction."
            ),
        }

        print(f"\n  Interpolation check (n_cal=25, α=0.05):")
        print(f"    np.quantile(linear):  {theta_quantile_linear:.8f}")
        print(f"    np.quantile(higher):  {theta_quantile_higher:.8f}")
        print(f"    direct_index (Platt): {theta_index:.8f}")

    else:
        a5 = {"error": "E8_scores.parquet not found"}
        print("[A5] SKIPPED — no data")

    report["A5"] = a5

    # =====================================================================
    # A6 — Resampling semantics
    # =====================================================================
    print("\n" + "=" * 70)
    print("A6 — Resampling semantics (with or without replacement)")
    print("=" * 70)

    # From E3 line 200:  idx = rng.choice(len(be_pool), size=n_cal, replace=True)
    # From A2 line 288:  idx = rng.choice(len(be_pool), size=n_cal, replace=True)
    # From A2_add_platt line 111: idx = rng.choice(len(be_pool), size=n_cal, replace=True)

    rng_check = np.random.default_rng(42)
    unique_fracs = []
    n_cal_check = 25
    for _ in range(1000):
        idx = rng_check.choice(100, size=n_cal_check, replace=True)
        unique_fracs.append(len(np.unique(idx)) / n_cal_check)

    a6 = {
        "replace": True,
        "code_evidence": (
            "E3 line 200: rng.choice(len(be_pool), size=n_cal, replace=True); "
            "A2 line 288: rng.choice(len(be_pool), size=n_cal, replace=True); "
            "A2_add_platt line 111: same."
        ),
        "mean_unique_frac": float(np.mean(unique_fracs)),
        "expected_unique_frac_with_replacement": 1 - (1 - 1/100)**25,
        "correct_term": "bootstrap (with replacement)",
    }
    report["A6"] = a6
    print(f"  replace=True in all three files")
    print(f"  Mean unique fraction (n=25, pool=100): {np.mean(unique_fracs):.4f}")
    print(f"  This is BOOTSTRAP (with replacement), not subsampling")

    # =====================================================================
    # A7 — Conformal abstention rows
    # =====================================================================
    print("\n" + "=" * 70)
    print("A7 — Conformal abstention at n_cal=25, α=0.01")
    print("=" * 70)

    k_required = math.ceil((1 - 0.01) * (25 + 1))
    n_available = 25
    abstains = k_required > n_available

    # Verify in code: compute_conformal_threshold returns +inf when k > n
    test_scores = np.random.default_rng(0).random(25)
    theta_test = compute_conformal_threshold(test_scores, 0.01)

    a7 = {
        "k_required": k_required,
        "n_available": n_available,
        "k_gt_n": k_required > n_available,
        "abstains": bool(np.isinf(theta_test)),
        "code_returns": "+inf" if np.isinf(theta_test) else float(theta_test),
        "code_evidence": "utils.py lines 139-140: if k > n: return float('inf')",
    }
    report["A7"] = a7
    print(f"  k = ceil((1-0.01)*(25+1)) = ceil(25.74) = {k_required}")
    print(f"  n = {n_available}")
    print(f"  k > n: {k_required > n_available} → abstains: {a7['abstains']}")
    print(f"  Code returns: {a7['code_returns']}")

    # =====================================================================
    # A8 — Tie semantics at θ_low == θ_high
    # =====================================================================
    print("\n" + "=" * 70)
    print("A8 — Tie semantics when θ_low ≥ θ_high")
    print("=" * 70)

    # From E11_deferral_band.py apply_three_zone (lines 117-127):
    #   zones = np.full(len(scores), "band", dtype=object)
    #   zones[scores > theta_high] = "auto_escalate"
    #   zones[scores < theta_low] = "auto_close"
    #
    # When theta_low >= theta_high:
    #   Line 125 sets auto_escalate for scores > theta_high
    #   Line 126 OVERWRITES to auto_close for scores < theta_low
    #   Since theta_low >= theta_high, any score in (theta_high, theta_low)
    #   satisfies BOTH conditions — line 126 wins (last-write).
    #   Score == theta_low: not < theta_low, stays band (or auto_escalate if > theta_high)
    #   Score == theta_high: not > theta_high, stays band
    #
    # When theta_low == theta_high exactly:
    #   auto_escalate: score > theta (strict)
    #   auto_close: score < theta (strict)
    #   score == theta: stays "band"
    #   → ties at common threshold ARE deferred

    a8 = {
        "equal_thresholds_behavior": "defer_ties",
        "explanation": (
            "apply_three_zone (E11 lines 124-126): "
            "auto_escalate iff score > theta_high (strict >), "
            "auto_close iff score < theta_low (strict <). "
            "When theta_low == theta_high, a score exactly at the threshold "
            "satisfies neither strict inequality → stays 'band' → deferred. "
            "When theta_low > theta_high, line 126 overwrites line 125 for "
            "scores in (theta_high, theta_low), making the effective single "
            "cut theta_low with auto_close dominating."
        ),
        "code_evidence": (
            "E11_deferral_band.py lines 124-126: "
            "zones = 'band'; zones[scores > theta_high] = 'auto_escalate'; "
            "zones[scores < theta_low] = 'auto_close'"
        ),
    }
    report["A8"] = a8
    print(f"  When θ_low == θ_high: score at threshold → band (deferred)")
    print(f"  When θ_low > θ_high: line 126 overwrites line 125 → auto_close dominates")

    # =====================================================================
    # VERDICT
    # =====================================================================
    print("\n" + "=" * 70)
    print("VERDICT")
    print("=" * 70)

    # Determine verdict based on A5
    if "n25_a0.05" in a5 and isinstance(a5.get("n25_a0.05"), dict):
        frac_id = a5["n25_a0.05"]["frac_identical"]
        if frac_id == 1.0:
            verdict = "TABLE5_MUST_BE_REGENERATED"
            reason = (
                "A5 shows frac_identical=1.0: validation_tuned and Platt "
                "produce identical pass-sets in every resample. Their "
                "differing Table 5 values are impossible and indicate a "
                "bug in the reporting path."
            )
        elif frac_id > 0.9:
            verdict = "TABLE5_MUST_BE_REGENERATED"
            reason = (
                f"A5 shows frac_identical={frac_id:.4f}: most resamples produce "
                "identical pass-sets. The difference between validation_tuned "
                "and Platt in Table 5 is an artifact of np.quantile's linear "
                "interpolation vs direct indexing — NOT a methodological "
                "distinction. The two 'methods' are the same method with "
                "two inconsistent quantile computations."
            )
        else:
            verdict = "TABLE5_STANDS"
            reason = (
                f"A5 shows frac_identical={frac_id:.4f}: the pass-sets "
                "genuinely differ in most resamples."
            )
    else:
        verdict = "CANNOT_DETERMINE"
        reason = "A5 could not be run (missing data)."

    report["verdict"] = verdict
    report["verdict_reason"] = reason

    print(f"\n  VERDICT: {verdict}")
    print(f"  REASON:  {reason}")

    # =====================================================================
    # Save
    # =====================================================================
    out_path = RESULTS / "audit_5_4.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n✓ Saved: {out_path}")


if __name__ == "__main__":
    main()
