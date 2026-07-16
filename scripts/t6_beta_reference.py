#!/usr/bin/env python3
"""
t6_beta_reference.py — Reproduce the Beta(n_b+1-k, k) reference for Eq. 9.

Reads table5_v2_full_benign.csv, computes beta_pred for each cell,
emits table6_final.csv and summary statistics.

Also runs a synthetic exchangeability check: draw from a known continuous
distribution, apply conformal threshold, verify empirical P(U > α) matches
the Beta law.

Usage:
    python experiments/Q2_revision/t6_beta_reference.py \
        --repo-root .
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sp_stats


# =========================================================================
# Conformal threshold (exact copy from utils.py — no import dependency)
# =========================================================================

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


# =========================================================================
# Main
# =========================================================================

def main():
    parser = argparse.ArgumentParser(description="T6 — Beta reference")
    parser.add_argument("--repo-root", default=None)
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()

    ROOT = Path(args.repo_root) if args.repo_root else Path(__file__).resolve().parent.parent.parent
    RESULTS = ROOT / args.results_dir

    # =================================================================
    # 1. Load table5_v2_full_benign.csv
    # =================================================================
    t5_path = RESULTS / "paper_tables/table5_v2_full_benign.csv"
    if not t5_path.exists():
        print(f"FATAL: {t5_path} not found"); sys.exit(1)

    t5 = pd.read_csv(t5_path)
    print(f"[T6] Loaded {len(t5)} rows from {t5_path}")
    print(f"  Contexts: {sorted(t5['context'].unique())}")
    print(f"  Methods: {sorted(t5['method'].unique())}")

    # =================================================================
    # 2. Compute Beta reference for each cell
    # =================================================================
    print("\n" + "=" * 70)
    print("T6.1 — Beta reference per cell")
    print("=" * 70)

    rows = []
    for _, row in t5.iterrows():
        n_b = int(row["n_cal"])
        alpha = row["alpha"]
        method = row["method"]
        context = row["context"]

        k = math.ceil((1 - alpha) * (n_b + 1))

        if k > n_b:
            beta_pred = float("nan")  # ABSTAIN
        else:
            # P(U > α) = 1 - Beta_CDF(α; n_b+1-k, k)
            a_param = n_b + 1 - k
            b_param = k
            beta_pred = 1.0 - sp_stats.beta.cdf(alpha, a_param, b_param)

        obs = row["cond_overshoot"]
        if pd.isna(obs) or obs == "":
            obs = float("nan")
        else:
            obs = float(obs)

        dev = obs - beta_pred if not (np.isnan(obs) or np.isnan(beta_pred)) else float("nan")
        abs_dev = abs(dev) if not np.isnan(dev) else float("nan")

        # Get the other method's obs for this (context, n_b, alpha)
        other_method = "validation_tuned" if method == "conformal" else "conformal"
        other_row = t5[(t5["context"] == context) &
                       (t5["n_cal"] == n_b) &
                       (t5["alpha"] == alpha) &
                       (t5["method"] == other_method)]
        if method == "conformal":
            conformal_obs = obs
            validation_obs = float(other_row.iloc[0]["cond_overshoot"]) if len(other_row) > 0 and not pd.isna(other_row.iloc[0]["cond_overshoot"]) else float("nan")
        else:
            validation_obs = obs
            conformal_obs = float(other_row.iloc[0]["cond_overshoot"]) if len(other_row) > 0 and not pd.isna(other_row.iloc[0]["cond_overshoot"]) else float("nan")

        if method == "conformal":
            rows.append({
                "context": context,
                "n_b": n_b,
                "alpha": alpha,
                "k": k,
                "beta_pred": round(beta_pred, 6) if not np.isnan(beta_pred) else "ABSTAIN",
                "conformal_obs": round(conformal_obs, 6) if not np.isnan(conformal_obs) else "ABSTAIN",
                "validation_obs": round(validation_obs, 6) if not np.isnan(validation_obs) else float("nan"),
                "dev_conformal": round(dev, 6) if not np.isnan(dev) else "ABSTAIN",
                "abs_dev_conformal": round(abs_dev, 6) if not np.isnan(abs_dev) else "ABSTAIN",
            })

    t6_df = pd.DataFrame(rows)

    # Print table
    print("\n  Table 6:")
    print(t6_df.to_string(index=False))

    # Save
    out_dir = RESULTS / "paper_tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    t6_df.to_csv(out_dir / "table6_final.csv", index=False)
    print(f"\n✓ Saved: {out_dir / 'table6_final.csv'}")

    # =================================================================
    # 3. Summary statistics
    # =================================================================
    print("\n" + "=" * 70)
    print("T6.2 — Summary statistics")
    print("=" * 70)

    # Filter to numeric abs_dev cells
    t6_numeric = t6_df[t6_df["abs_dev_conformal"] != "ABSTAIN"].copy()
    t6_numeric["abs_dev_conformal"] = t6_numeric["abs_dev_conformal"].astype(float)
    t6_numeric["dev_conformal"] = t6_numeric["dev_conformal"].astype(float)

    rd = t6_numeric[t6_numeric["context"] == "LR/CIC-IDS2017-holdout"]
    rl = t6_numeric[t6_numeric["context"] == "RL/hardened/CIC-IDS2018"]

    mad_rd = rd["abs_dev_conformal"].mean() if len(rd) > 0 else float("nan")
    mad_rl = rl["abs_dev_conformal"].mean() if len(rl) > 0 else float("nan")

    print(f"\n  T6.mad_realdata = {mad_rd:.6f}")
    print(f"  T6.mad_rl       = {mad_rl:.6f}")

    # Check against manuscript claims (0.042 and 0.223)
    if abs(mad_rd - 0.042) > 0.005:
        print(f"\n  *** STOP: mad_realdata = {mad_rd:.6f}, manuscript says 0.042, "
              f"delta = {abs(mad_rd - 0.042):.6f} > 0.005 ***")
    else:
        print(f"  ✓ mad_realdata within 0.005 of manuscript's 0.042")

    if abs(mad_rl - 0.223) > 0.005:
        print(f"\n  *** STOP: mad_rl = {mad_rl:.6f}, manuscript says 0.223, "
              f"delta = {abs(mad_rl - 0.223):.6f} > 0.005 ***")
    else:
        print(f"  ✓ mad_rl within 0.005 of manuscript's 0.223")

    # Max deviation on RL line
    if len(rl) > 0:
        max_idx = rl["abs_dev_conformal"].idxmax()
        max_row = rl.loc[max_idx]
        print(f"\n  T6.max_dev_rl = {max_row['abs_dev_conformal']:.6f} "
              f"at n_b={max_row['n_b']}, α={max_row['alpha']}")
    else:
        print("  T6.max_dev_rl = NOT_MEASURED (no RL cells)")

    # Monotonicity of |deviation| with n_b on RL line at fixed α
    print("\n  T6.rl_monotone — does |dev| increase with n_b at fixed α?")
    mono_results = {}
    for alpha_val in sorted(rl["alpha"].unique()):
        sub = rl[rl["alpha"] == alpha_val].sort_values("n_b")
        series = list(zip(sub["n_b"].astype(int), sub["abs_dev_conformal"].round(6)))
        # Check strict monotonicity
        vals = [v for _, v in series]
        is_mono = all(vals[i] <= vals[i+1] for i in range(len(vals)-1))
        mono_results[alpha_val] = {"monotone": is_mono, "series": series}
        print(f"    α={alpha_val}: {series} → {'MONOTONE' if is_mono else 'NOT MONOTONE'}")

    # =================================================================
    # 4. Synthetic exchangeability check
    # =================================================================
    print("\n" + "=" * 70)
    print("T6.3 — Synthetic exchangeability check")
    print("=" * 70)

    N_TRIALS = 10_000
    rng = np.random.default_rng(42)

    # Use a Beta(2, 5) distribution — continuous, supported on [0,1]
    dist = sp_stats.beta(2, 5)

    synth_results = []
    for alpha_val in [0.05, 0.10]:
        for n_b in [25, 100]:
            k = math.ceil((1 - alpha_val) * (n_b + 1))

            if k > n_b:
                synth_results.append({
                    "alpha": alpha_val, "n_b": n_b,
                    "empirical": "ABSTAIN", "predicted": "ABSTAIN", "diff": "ABSTAIN",
                })
                continue

            # Theoretical prediction
            a_param = n_b + 1 - k
            b_param = k
            predicted = 1.0 - sp_stats.beta.cdf(alpha_val, a_param, b_param)

            # Empirical: draw cal + eval from the same distribution
            n_eval = 5000
            overshoot_count = 0
            for _ in range(N_TRIALS):
                cal_scores = dist.rvs(n_b, random_state=rng)
                eval_scores = dist.rvs(n_eval, random_state=rng)

                theta = compute_conformal_threshold(cal_scores, alpha_val)
                if np.isinf(theta):
                    continue

                # Realized pass-rate = P(s > theta | benign) on eval
                pass_rate = (eval_scores > theta).mean()
                if pass_rate > alpha_val:
                    overshoot_count += 1

            empirical = overshoot_count / N_TRIALS
            diff = empirical - predicted

            synth_results.append({
                "alpha": alpha_val, "n_b": n_b,
                "empirical": round(empirical, 6),
                "predicted": round(predicted, 6),
                "diff": round(diff, 6),
            })
            print(f"  α={alpha_val}, n_b={n_b}: empirical={empirical:.4f}, "
                  f"predicted={predicted:.4f}, diff={diff:+.4f}")

    synth_df = pd.DataFrame(synth_results)
    print(f"\n  Synthetic check table:")
    print(synth_df.to_string(index=False))

    # Check if synthetic passes (all diffs < 0.02)
    numeric_synth = synth_df[synth_df["diff"] != "ABSTAIN"].copy()
    numeric_synth["diff"] = numeric_synth["diff"].astype(float)
    max_synth_diff = numeric_synth["diff"].abs().max()
    synth_passes = max_synth_diff < 0.02

    print(f"\n  Max |diff| in synthetic check: {max_synth_diff:.6f}")
    if synth_passes:
        print("  ✓ SYNTHETIC CHECK PASSES — Eq. 9 correctly describes our implementation")
    else:
        print("  *** SYNTHETIC CHECK FAILS — Eq. 9 does NOT describe our implementation ***")
        print("  *** STOP: Do not proceed to Figure 4 v3 ***")

    # =================================================================
    # 5. Print final summary
    # =================================================================
    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    print(f"  T6.synthetic_check: {'PASS' if synth_passes else 'FAIL'}")
    print(f"  T6.mad_realdata:    {mad_rd:.6f}")
    print(f"  T6.mad_rl:          {mad_rl:.6f}")
    if len(rl) > 0:
        print(f"  T6.max_dev_rl:      {max_row['abs_dev_conformal']:.6f} "
              f"(n_b={int(max_row['n_b'])}, α={max_row['alpha']})")
    for alpha_val, res in mono_results.items():
        print(f"  T6.rl_monotone α={alpha_val}: {res['monotone']}")

    print("\nDone.")


if __name__ == "__main__":
    main()
