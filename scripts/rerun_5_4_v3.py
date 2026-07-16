#!/usr/bin/env python3
"""
rerun_5_4_v3.py — Section 5.4 real-data rerun with proper outer splits.

Fixes the positional-split bug: benign score pool is randomly and
independently split into calibration/evaluation halves across
OUTER_SPLITS=20 different seeds. For each outer split, the inner
bootstrap (B=1000) draws n_b scores with replacement from the cal half
and evaluates conditional pass-rate on the independent eval half.

Final output: mean ± 95% CI of cond_overshoot across outer splits,
plus Beta(n_b+1-k, k) reference.

RL column is NOT touched — it uses seed-based splits by design.

Deliverables:
    results/paper_tables/table6_v3.csv
    results/paper_figures/figure4_v4.{png,pdf}

Usage:
    python experiments/Q2_revision/rerun_5_4_v3.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import get_project_root

# =========================================================================
# Config
# =========================================================================
N_CAL_SWEEP = [25, 50, 100, 250, 500]
ALPHA_SWEEP = [0.01, 0.05, 0.10, 0.15, 0.20]
B_BOOTSTRAP = 1000
OUTER_SPLITS = 20
OUTER_SEED_BASE = 7700  # seeds: 7700..7719

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7,
    "figure.dpi": 600,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})

SINGLE_COL = 3.5
DOUBLE_COL = 7.0
C_CONFORMAL = "#0072B2"
C_VALTUNE = "#E69F00"
C_BETA = "#CC79A7"


# =========================================================================
# Threshold selectors (unchanged from E3/A2/utils)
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


def validation_tuned_threshold(be_scores: np.ndarray, alpha: float) -> float:
    if len(be_scores) == 0:
        return 0.0
    return float(np.quantile(be_scores, 1 - alpha))


def beta_reference(n_b: int, alpha: float) -> float:
    """P(U > α) under Beta(n_b+1-k, k), Eq. 9."""
    k = math.ceil((1 - alpha) * (n_b + 1))
    if k > n_b:
        return float("nan")  # ABSTAIN
    a_param = n_b + 1 - k
    b_param = k
    return 1.0 - sp_stats.beta.cdf(alpha, a_param, b_param)


# =========================================================================
# Single outer split sweep
# =========================================================================

def sweep_one_split(
    cal_pool: np.ndarray,
    eval_pool: np.ndarray,
    rng: np.random.Generator,
) -> list[dict]:
    """Run bootstrap sweep on one (cal, eval) split pair."""
    rows = []
    cal_size = len(cal_pool)

    for n_cal in N_CAL_SWEEP:
        if n_cal > cal_size:
            continue
        for alpha in ALPHA_SWEEP:
            for method_name, method_fn in [
                ("conformal", compute_conformal_threshold),
                ("validation_tuned", validation_tuned_threshold),
            ]:
                overshoot_count = 0
                valid = 0

                for _ in range(B_BOOTSTRAP):
                    idx = rng.choice(cal_size, size=n_cal, replace=True)
                    sub = cal_pool[idx]
                    theta = method_fn(sub, alpha)

                    if np.isinf(theta) or np.isnan(theta):
                        continue
                    valid += 1
                    cond_pass = (eval_pool > theta).mean()
                    if cond_pass > alpha:
                        overshoot_count += 1

                if valid > 0:
                    cond_overshoot = overshoot_count / valid
                else:
                    cond_overshoot = float("nan")

                rows.append({
                    "n_cal": n_cal,
                    "alpha": alpha,
                    "method": method_name,
                    "cond_overshoot": cond_overshoot,
                    "n_valid": valid,
                    "cal_pool_size": cal_size,
                    "eval_pool_size": len(eval_pool),
                })
    return rows


# =========================================================================
# Main
# =========================================================================

def main():
    ROOT = get_project_root()
    RESULTS = ROOT / "results"

    # =================================================================
    # 1. Load LR benign scores (ALL benign from full holdout)
    # =================================================================
    e8_path = RESULTS / "E8_classifiers/E8_scores.parquet"
    if not e8_path.exists():
        print(f"FATAL: {e8_path} not found"); sys.exit(1)

    e8 = pd.read_parquet(e8_path)
    lr = e8[(e8["model"] == "logistic_regression") &
            (e8["test_set"] == "CIC-IDS2017-holdout")].copy()

    all_benign = lr[lr["y_true"] == 0]["terminal_confidence"].values
    n_total = len(all_benign)

    print(f"LR/CIC-IDS2017-holdout total: {len(lr)} rows")
    print(f"  threat: {lr['y_true'].sum()}, benign: {(lr['y_true']==0).sum()}")
    print(f"  ALL benign scores: {n_total}")
    print(f"  Outer splits: {OUTER_SPLITS}")
    print(f"  Inner bootstrap: {B_BOOTSTRAP}")

    # =================================================================
    # 2. Run OUTER_SPLITS × inner bootstrap
    # =================================================================
    print(f"\n{'='*70}")
    print("Running outer splits...")
    print("="*70)

    all_outer_rows = []  # list of (outer_seed, [{row}, ...])

    for outer_idx in range(OUTER_SPLITS):
        outer_seed = OUTER_SEED_BASE + outer_idx
        rng_split = np.random.default_rng(outer_seed)

        # Random 50/50 split of ALL benign scores
        perm = rng_split.permutation(n_total)
        half = n_total // 2
        cal_pool = all_benign[perm[:half]]
        eval_pool = all_benign[perm[half:]]

        rng_inner = np.random.default_rng(outer_seed * 1000 + 1)
        rows = sweep_one_split(cal_pool, eval_pool, rng_inner)

        for r in rows:
            r["outer_seed"] = outer_seed
            r["outer_idx"] = outer_idx

        all_outer_rows.extend(rows)

        if (outer_idx + 1) % 5 == 0:
            print(f"  Completed {outer_idx + 1}/{OUTER_SPLITS} outer splits")

    raw_df = pd.DataFrame(all_outer_rows)
    print(f"\nRaw results: {len(raw_df)} rows "
          f"({OUTER_SPLITS} splits × {len(N_CAL_SWEEP)} n_cal × "
          f"{len(ALPHA_SWEEP)} α × 2 methods)")

    # =================================================================
    # 3. Aggregate: mean ± 95% CI across outer splits
    # =================================================================
    print(f"\n{'='*70}")
    print("Aggregating across outer splits...")
    print("="*70)

    agg_rows = []

    for n_cal in N_CAL_SWEEP:
        for alpha in ALPHA_SWEEP:
            beta_ref = beta_reference(n_cal, alpha)

            for method in ["conformal", "validation_tuned"]:
                sub = raw_df[(raw_df["n_cal"] == n_cal) &
                             (raw_df["alpha"] == alpha) &
                             (raw_df["method"] == method)]

                vals = sub["cond_overshoot"].dropna().values
                n_outer = len(vals)

                if n_outer == 0:
                    agg_rows.append({
                        "context": "LR/CIC-IDS2017-holdout",
                        "n_cal": n_cal,
                        "alpha": alpha,
                        "method": method,
                        "mean_overshoot": float("nan"),
                        "ci_low": float("nan"),
                        "ci_high": float("nan"),
                        "std_overshoot": float("nan"),
                        "beta_ref": round(beta_ref, 6) if not np.isnan(beta_ref) else "ABSTAIN",
                        "n_outer": 0,
                    })
                    continue

                mean_os = vals.mean()
                std_os = vals.std(ddof=1)

                # 95% CI via t-distribution
                if n_outer > 1:
                    t_crit = sp_stats.t.ppf(0.975, df=n_outer - 1)
                    margin = t_crit * std_os / np.sqrt(n_outer)
                    ci_low = mean_os - margin
                    ci_high = mean_os + margin
                else:
                    ci_low = ci_high = mean_os

                dev = mean_os - beta_ref if not np.isnan(beta_ref) else float("nan")

                agg_rows.append({
                    "context": "LR/CIC-IDS2017-holdout",
                    "n_cal": n_cal,
                    "alpha": alpha,
                    "method": method,
                    "mean_overshoot": round(mean_os, 6),
                    "ci_low": round(ci_low, 6),
                    "ci_high": round(ci_high, 6),
                    "std_overshoot": round(std_os, 6),
                    "beta_ref": round(beta_ref, 6) if not np.isnan(beta_ref) else "ABSTAIN",
                    "dev_from_beta": round(dev, 6) if not np.isnan(dev) else "ABSTAIN",
                    "n_outer": n_outer,
                })

    agg_df = pd.DataFrame(agg_rows)

    # Save
    out_tbl = RESULTS / "paper_tables"
    out_tbl.mkdir(parents=True, exist_ok=True)
    agg_df.to_csv(out_tbl / "table6_v3.csv", index=False)
    print(f"✓ Saved: {out_tbl / 'table6_v3.csv'}")

    # Also save raw per-split data
    raw_df.to_csv(out_tbl / "table6_v3_raw_splits.csv", index=False)
    print(f"✓ Saved: {out_tbl / 'table6_v3_raw_splits.csv'}")

    # =================================================================
    # 4. Summary: MAD for conformal
    # =================================================================
    print(f"\n{'='*70}")
    print("MAD Summary (conformal only)")
    print("="*70)

    conf_df = agg_df[(agg_df["method"] == "conformal") &
                     (agg_df["dev_from_beta"] != "ABSTAIN")].copy()
    conf_df["abs_dev"] = conf_df["dev_from_beta"].astype(float).abs()

    mad_v3 = conf_df["abs_dev"].mean()
    mad_min = conf_df["abs_dev"].min()
    mad_max = conf_df["abs_dev"].max()
    mad_median = conf_df["abs_dev"].median()

    print(f"\n  MAD(conformal, v3, mean across outer splits) = {mad_v3:.6f}")
    print(f"  MAD range: [{mad_min:.6f}, {mad_max:.6f}]")
    print(f"  MAD median: {mad_median:.6f}")
    print(f"  Old single-split MAD (manuscript): 0.037")
    print(f"  Delta from old: {mad_v3 - 0.037:+.6f}")

    if abs(mad_v3 - 0.037) > 0.02:
        print(f"\n  *** STOP: MAD moved by {abs(mad_v3 - 0.037):.4f} from manuscript's 0.037 ***")
        print(f"  *** The old claim IS dependent on the fixed split ***")
    else:
        print(f"\n  ✓ MAD within 0.02 of manuscript's 0.037 — claim appears robust to split choice")

    # Per-cell comparison
    print(f"\n  Per-cell detail (conformal):")
    print(f"  {'n_cal':>5s} {'alpha':>5s} {'mean_os':>10s} {'beta_ref':>10s} "
          f"{'dev':>10s} {'CI_low':>10s} {'CI_high':>10s}")
    for _, row in conf_df.iterrows():
        br = row['beta_ref']
        dv = row['dev_from_beta']
        if isinstance(br, str) or isinstance(dv, str):
            continue  # skip ABSTAIN cells
        print(f"  {int(row['n_cal']):5d} {row['alpha']:5.2f} "
              f"{row['mean_overshoot']:10.4f} {float(br):10.4f} "
              f"{float(dv):+10.4f} "
              f"{row['ci_low']:10.4f} {row['ci_high']:10.4f}")

    # =================================================================
    # 5. Figure 4 v4 — Panel A: LR real-data with CI bands
    # =================================================================
    print(f"\n{'='*70}")
    print("Generating Figure 4 v4...")
    print("="*70)

    out_fig = RESULTS / "paper_figures"
    out_fig.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, len(N_CAL_SWEEP), figsize=(DOUBLE_COL, 2.2),
                             sharey=True)
    if len(N_CAL_SWEEP) == 1:
        axes = [axes]

    for i, n_cal in enumerate(N_CAL_SWEEP):
        ax = axes[i]

        # Conformal
        conf_sub = agg_df[(agg_df["n_cal"] == n_cal) &
                          (agg_df["method"] == "conformal")].sort_values("alpha")
        # Validation-tuned
        vt_sub = agg_df[(agg_df["n_cal"] == n_cal) &
                        (agg_df["method"] == "validation_tuned")].sort_values("alpha")
        # Beta reference
        beta_vals = [beta_reference(n_cal, a) for a in ALPHA_SWEEP]

        alphas = conf_sub["alpha"].values

        # Beta reference line
        ax.plot(alphas, beta_vals, "--", color=C_BETA, linewidth=1.2,
                label="Beta ref", zorder=3)

        # Conformal: mean + CI band
        conf_mean = conf_sub["mean_overshoot"].values
        conf_lo = conf_sub["ci_low"].values
        conf_hi = conf_sub["ci_high"].values
        ax.plot(alphas, conf_mean, "o-", color=C_CONFORMAL, markersize=3,
                linewidth=1.0, label="Conformal", zorder=4)
        ax.fill_between(alphas, conf_lo, conf_hi, color=C_CONFORMAL,
                        alpha=0.15, zorder=2)

        # Validation-tuned: mean + CI band
        vt_mean = vt_sub["mean_overshoot"].values
        vt_lo = vt_sub["ci_low"].values
        vt_hi = vt_sub["ci_high"].values
        ax.plot(alphas, vt_mean, "s-", color=C_VALTUNE, markersize=3,
                linewidth=1.0, label="Val-tuned", zorder=4)
        ax.fill_between(alphas, vt_lo, vt_hi, color=C_VALTUNE,
                        alpha=0.15, zorder=2)

        ax.set_title(f"$n_b = {n_cal}$")
        ax.set_xlabel(r"$\alpha$")
        ax.set_xticks(ALPHA_SWEEP)
        ax.set_xticklabels([f"{a:.2f}" for a in ALPHA_SWEEP], fontsize=6)
        ax.grid(alpha=0.15)

        if i == 0:
            ax.set_ylabel("Conditional overshoot")
            ax.legend(loc="upper right", fontsize=5)

    fig.suptitle("Panel A: LR / CIC-IDS2017 (real-data, 20 outer splits, mean ± 95% CI)",
                 fontsize=8, y=1.03)
    fig.tight_layout()

    for ext in ["png", "pdf"]:
        fig.savefig(out_fig / f"figure4_v4.{ext}")
    plt.close(fig)
    print(f"✓ Saved: {out_fig / 'figure4_v4.png'}")
    print(f"✓ Saved: {out_fig / 'figure4_v4.pdf'}")

    # =================================================================
    # 6. Final verdict
    # =================================================================
    print(f"\n{'='*70}")
    print("FINAL VERDICT")
    print("="*70)
    print(f"  MAD(v3, 20 outer splits): {mad_v3:.6f}")
    print(f"  MAD(v2, old single split): 0.037")
    print(f"  Delta: {mad_v3 - 0.037:+.6f}")
    print(f"  Outer split variability (std of per-cell overshoot):")

    # Show per-cell std across outer splits
    cell_stds = []
    for n_cal in N_CAL_SWEEP:
        for alpha in ALPHA_SWEEP:
            sub = raw_df[(raw_df["n_cal"] == n_cal) &
                         (raw_df["alpha"] == alpha) &
                         (raw_df["method"] == "conformal")]
            vals = sub["cond_overshoot"].dropna().values
            if len(vals) > 1:
                cell_stds.append(vals.std(ddof=1))
    if cell_stds:
        print(f"    mean cell std: {np.mean(cell_stds):.4f}")
        print(f"    max cell std:  {np.max(cell_stds):.4f}")
        print(f"    min cell std:  {np.min(cell_stds):.4f}")

    print(f"\nDone.")


if __name__ == "__main__":
    main()
