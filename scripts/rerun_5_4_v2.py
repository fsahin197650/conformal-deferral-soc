#!/usr/bin/env python3
"""
rerun_5_4_v2.py — T1 + T2: Rerun Section 5.4 on BOTH pool definitions,
drop Platt, produce Table 5 v2 CSVs and Figure 4 v2 PNGs/PDFs.

Variant A: benign-escalated subset (reproduces current Table 5)
Variant B: full benign pool

Deliverables:
    table5_v2_be_subset.csv
    table5_v2_full_benign.csv
    figure4_v2_be_subset.{png,pdf}
    figure4_v2_full_benign.{png,pdf}

Usage:
    python experiments/Q2_revision/rerun_5_4_v2.py \
        --repo-root .
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =========================================================================
# Config (must match original E3/A2 exactly for Variant A regression)
# =========================================================================
N_CAL_SWEEP = [25, 50, 100, 250, 500]
B_BOOTSTRAP = 1000
ALPHA_SWEEP = [0.01, 0.05, 0.10, 0.15, 0.20]
RNG_SEED = 42

# Styling (from make_paper_figures.py)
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


# =========================================================================
# Threshold selectors (exact copies from E3/A2/utils — no changes)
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


# =========================================================================
# Pool health metrics (EK-1)
# =========================================================================

def pool_health(pool_size: int, n_cal: int) -> Dict:
    if pool_size == 0:
        return {"pool_size": 0, "ratio": float("inf"), "mean_unique": 0,
                "flag": "DEGENERATE"}
    ratio = n_cal / pool_size
    # Expected unique with replacement: pool * (1 - (1-1/pool)^n_cal)
    if pool_size > 0:
        mean_unique = pool_size * (1 - (1 - 1/pool_size)**n_cal)
    else:
        mean_unique = 0
    if n_cal > pool_size:
        flag = "DEGENERATE"
    elif n_cal > 0.5 * pool_size:
        flag = "OVERSAMPLED"
    else:
        flag = "OK"
    return {
        "pool_size": pool_size,
        "n_cal_over_pool": round(ratio, 3),
        "mean_unique_per_resample": round(mean_unique, 1),
        "flag": flag,
    }


# =========================================================================
# Core bootstrap sweep
# =========================================================================

def run_bootstrap_sweep(
    cal_pool: np.ndarray,   # the pool to bootstrap from (BE or full-benign)
    eval_scores: np.ndarray,  # the eval population scores (BE or full-benign)
    context: str,
    variant: str,
    rng: np.random.Generator,
) -> List[Dict]:
    """Run the bootstrap sweep for all (n_cal, alpha, method) combinations."""
    rows = []
    pool_size = len(cal_pool)

    for n_cal in N_CAL_SWEEP:
        if n_cal > pool_size:
            print(f"    n_cal={n_cal} > pool={pool_size} — skipping")
            continue

        ph = pool_health(pool_size, n_cal)

        for alpha in ALPHA_SWEEP:
            for method_name, method_fn in [
                ("conformal", compute_conformal_threshold),
                ("validation_tuned", validation_tuned_threshold),
            ]:
                boot_thetas = []
                boot_cond_fprs = []

                for _ in range(B_BOOTSTRAP):
                    idx = rng.choice(pool_size, size=n_cal, replace=True)
                    sub = cal_pool[idx]

                    theta = method_fn(sub, alpha)
                    if np.isinf(theta) or np.isnan(theta):
                        continue

                    # Conditional pass-rate on eval population
                    if len(eval_scores) > 0:
                        cond_pass = float((eval_scores > theta).mean())
                    else:
                        cond_pass = 0.0

                    boot_thetas.append(theta)
                    boot_cond_fprs.append(cond_pass)

                if not boot_thetas:
                    rows.append({
                        "context": context,
                        "variant": variant,
                        "n_cal": n_cal,
                        "alpha": alpha,
                        "method": method_name,
                        "cond_overshoot": float("nan"),
                        "theta_mean": float("nan"),
                        "theta_std": float("nan"),
                        "n_valid_bootstraps": 0,
                        **ph,
                    })
                    continue

                cond_arr = np.array(boot_cond_fprs)
                theta_arr = np.array(boot_thetas)

                rows.append({
                    "context": context,
                    "variant": variant,
                    "n_cal": n_cal,
                    "alpha": alpha,
                    "method": method_name,
                    "cond_overshoot": float((cond_arr > alpha).mean()),
                    "theta_mean": float(theta_arr.mean()),
                    "theta_std": float(theta_arr.std()),
                    "n_valid_bootstraps": len(boot_thetas),
                    **ph,
                })

    return rows


# =========================================================================
# Figure 4 v2 generation
# =========================================================================

def make_figure4_v2(df: pd.DataFrame, variant_label: str, out_path: Path):
    """Two-panel figure. Panel A: n_cal sweep (LR/holdout, α=0.05).
    Panel B: α sweep (RL hardened CIC, n_cal=25)."""

    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL, 2.6))

    method_map = {
        "conformal": (C_CONFORMAL, "Conformal"),
        "validation_tuned": (C_VALTUNE, "Validation-tuned"),
    }

    # Panel A: LR/CIC-2017-holdout, α=0.05, n_cal sweep
    ax = axes[0]
    sub_a = df[(df["context"] == "LR/CIC-IDS2017-holdout") &
               (df["alpha"] == 0.05)]

    for method, (color, label) in method_map.items():
        ms = sub_a[sub_a["method"] == method].sort_values("n_cal")
        if len(ms) > 0:
            ax.plot(ms["n_cal"], ms["cond_overshoot"],
                    marker="o", ms=4, lw=1.5, color=color, label=label)

    ax.set_xlabel("Calibration set size ($n_{cal}$)")
    ax.set_ylabel("Cond. overshoot (pass-rate > α)")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(frameon=False, fontsize=6)
    ax.grid(alpha=0.15)
    ax.text(0.02, 0.98, "A", transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="top")

    # Panel B: RL hardened CIC, n_cal=25, α sweep (grouped bar)
    ax = axes[1]
    sub_b = df[(df["context"] == "RL/hardened/CIC-IDS2018") &
               (df["n_cal"] == 25)]
    alphas = [0.05, 0.10, 0.15, 0.20]

    n_methods = len(method_map)
    x = np.arange(len(alphas))
    bar_w = 0.75 / max(n_methods, 1)
    offsets = np.linspace(-(n_methods - 1) * bar_w / 2,
                          (n_methods - 1) * bar_w / 2, n_methods)

    for j, (method, (color, label)) in enumerate(method_map.items()):
        vals = []
        for a in alphas:
            row = sub_b[(sub_b["method"] == method) & (sub_b["alpha"] == a)]
            if len(row) > 0:
                v = row.iloc[0]["cond_overshoot"]
                vals.append(float(v) if not np.isnan(v) else 0)
            else:
                vals.append(0)
        ax.bar(x + offsets[j], vals, bar_w,
               color=color, alpha=0.85, label=label)

    ax.set_xticks(x)
    ax.set_xticklabels([f"α={a}" for a in alphas])
    ax.set_ylabel("Cond. overshoot")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(frameon=False, fontsize=6)
    ax.grid(alpha=0.15, axis="y")
    ax.text(0.02, 0.98, "B", transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="top")

    fig.tight_layout()
    fig.savefig(out_path.with_suffix(".pdf"), dpi=600, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {out_path.stem}.pdf/png")


# =========================================================================
# Main
# =========================================================================

def main():
    parser = argparse.ArgumentParser(description="T1+T2: Rerun 5.4 dual-pool")
    parser.add_argument("--repo-root", default=None)
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()

    ROOT = Path(args.repo_root) if args.repo_root else Path(__file__).resolve().parent.parent.parent
    RESULTS = ROOT / args.results_dir

    sys.path.insert(0, str(ROOT / "experiments" / "Q2_revision"))
    from utils import SEEDS, load_scores

    all_rows_be = []
    all_rows_fb = []

    # =================================================================
    # Context 1: LR / CIC-IDS2017-holdout (real data, A2 path)
    # =================================================================
    print("=" * 70)
    print("Context: LR / CIC-IDS2017-holdout")
    print("=" * 70)

    e8_path = RESULTS / "E8_classifiers/E8_scores.parquet"
    if not e8_path.exists():
        print(f"FATAL: {e8_path} not found"); sys.exit(1)

    e8 = pd.read_parquet(e8_path)
    lr_hold = e8[(e8["model"] == "logistic_regression") &
                  (e8["test_set"] == "CIC-IDS2017-holdout")]
    n = len(lr_hold)
    cal = lr_hold.iloc[:n // 2]
    test = lr_hold.iloc[n // 2:]

    # Variant A: BE subset
    cal_be = cal[(cal["y_true"] == 0) & (cal["base_action"] == "escalate")][
        "terminal_confidence"].values
    test_be = test[(test["y_true"] == 0) & (test["base_action"] == "escalate")][
        "terminal_confidence"].values

    # Variant B: full benign
    cal_fb = cal[cal["y_true"] == 0]["terminal_confidence"].values
    test_fb = test[test["y_true"] == 0]["terminal_confidence"].values

    print(f"  Cal BE pool: {len(cal_be)}, Cal full-benign pool: {len(cal_fb)}")
    print(f"  Test BE: {len(test_be)}, Test full-benign: {len(test_fb)}")

    ctx = "LR/CIC-IDS2017-holdout"

    rng_a = np.random.default_rng(RNG_SEED)
    print(f"\n  Variant A (BE subset, pool={len(cal_be)}):")
    rows_a = run_bootstrap_sweep(cal_be, test_be, ctx, "be_subset", rng_a)
    all_rows_be.extend(rows_a)

    rng_b = np.random.default_rng(RNG_SEED)
    print(f"\n  Variant B (full benign, pool={len(cal_fb)}):")
    rows_b = run_bootstrap_sweep(cal_fb, test_fb, ctx, "full_benign", rng_b)
    all_rows_fb.extend(rows_b)

    # =================================================================
    # Context 2: RL / hardened / CIC-IDS2018
    # =================================================================
    print("\n" + "=" * 70)
    print("Context: RL / hardened / CIC-IDS2018")
    print("=" * 70)

    rl_path = RESULTS / "E0_score_dump/scores.parquet"
    if not rl_path.exists():
        print(f"FATAL: {rl_path} not found"); sys.exit(1)

    rl_df = load_scores(str(rl_path), regime="hardened")
    rl_cic = rl_df[rl_df["dataset"] == "CIC-IDS2018"]

    cal_seeds = SEEDS[:5]
    test_seeds = SEEDS[5:]
    rl_cal = rl_cic[rl_cic["seed"].isin(cal_seeds)]
    rl_test = rl_cic[rl_cic["seed"].isin(test_seeds)]

    # Variant A: BE subset
    rl_cal_be = rl_cal[(rl_cal["y_true"] == 0) &
                        (rl_cal["base_action"] == "escalate")][
        "terminal_confidence"].values
    rl_test_be = rl_test[(rl_test["y_true"] == 0) &
                          (rl_test["base_action"] == "escalate")][
        "terminal_confidence"].values

    # Variant B: full benign
    rl_cal_fb = rl_cal[rl_cal["y_true"] == 0]["terminal_confidence"].values
    rl_test_fb = rl_test[rl_test["y_true"] == 0]["terminal_confidence"].values

    print(f"  Cal BE pool: {len(rl_cal_be)}, Cal full-benign pool: {len(rl_cal_fb)}")
    print(f"  Test BE: {len(rl_test_be)}, Test full-benign: {len(rl_test_fb)}")

    ctx2 = "RL/hardened/CIC-IDS2018"

    rng_a2 = np.random.default_rng(RNG_SEED)
    print(f"\n  Variant A (BE subset, pool={len(rl_cal_be)}):")
    rows_a2 = run_bootstrap_sweep(rl_cal_be, rl_test_be, ctx2, "be_subset", rng_a2)
    all_rows_be.extend(rows_a2)

    rng_b2 = np.random.default_rng(RNG_SEED)
    print(f"\n  Variant B (full benign, pool={len(rl_cal_fb)}):")
    rows_b2 = run_bootstrap_sweep(rl_cal_fb, rl_test_fb, ctx2, "full_benign", rng_b2)
    all_rows_fb.extend(rows_b2)

    # =================================================================
    # Regression check: Variant A vs existing Table 5
    # =================================================================
    print("\n" + "=" * 70)
    print("Regression check: Variant A vs existing Table 5 values")
    print("=" * 70)

    # Load existing
    existing_a2 = pd.read_csv(RESULTS / "A2_real_scores/e3_sensitivity_table.csv")
    existing_e3 = pd.read_csv(RESULTS / "E3_sensitivity/sensitivity_table.csv")

    df_be = pd.DataFrame(all_rows_be)

    # Check LR/holdout against existing A2
    for _, erow in existing_a2[
        (existing_a2["model"] == "logistic_regression") &
        (existing_a2["test_set"] == "CIC-IDS2017-holdout") &
        (existing_a2["seen_filter"] == "all") &
        (existing_a2["method"].isin(["conformal", "validation_tuned"]))
    ].iterrows():
        new_row = df_be[
            (df_be["context"] == "LR/CIC-IDS2017-holdout") &
            (df_be["n_cal"] == erow["n_cal"]) &
            (df_be["alpha"] == erow["alpha"]) &
            (df_be["method"] == erow["method"])
        ]
        if len(new_row) == 0:
            print(f"  MISSING: {erow['method']} n_cal={erow['n_cal']} α={erow['alpha']}")
            continue
        old_v = erow["cond_overshoot"]
        new_v = new_row.iloc[0]["cond_overshoot"]
        delta = abs(old_v - new_v)
        match = "✓" if delta < 0.002 else "✗ MISMATCH"
        print(f"  {erow['method']:20s} n_cal={int(erow['n_cal']):3d} α={erow['alpha']:.2f}: "
              f"old={old_v:.3f} new={new_v:.3f} Δ={delta:.4f} {match}")

    # Check RL hardened against existing E3
    for _, erow in existing_e3[
        (existing_e3["regime"] == "hardened") &
        (existing_e3["dataset"] == "CIC-IDS2018") &
        (existing_e3["method"].isin(["conformal", "validation_tuned"]))
    ].iterrows():
        new_row = df_be[
            (df_be["context"] == "RL/hardened/CIC-IDS2018") &
            (df_be["n_cal"] == erow["n_cal"]) &
            (df_be["alpha"] == erow["alpha"]) &
            (df_be["method"] == erow["method"])
        ]
        if len(new_row) == 0:
            continue
        old_v = erow["cond_overshoot"]
        new_v = new_row.iloc[0]["cond_overshoot"]
        delta = abs(old_v - new_v)
        match = "✓" if delta < 0.002 else "✗ MISMATCH"
        print(f"  {erow['method']:20s} n_cal={int(erow['n_cal']):3d} α={erow['alpha']:.2f}: "
              f"old={old_v:.3f} new={new_v:.3f} Δ={delta:.4f} {match}")

    # =================================================================
    # A vs B comparison: biggest delta
    # =================================================================
    print("\n" + "=" * 70)
    print("Variant A vs B: per-cell delta (conformal advantage)")
    print("=" * 70)

    df_fb = pd.DataFrame(all_rows_fb)

    for ctx_name in ["LR/CIC-IDS2017-holdout", "RL/hardened/CIC-IDS2018"]:
        print(f"\n  {ctx_name}:")
        print(f"  {'method':20s} {'n_cal':>5s} {'alpha':>5s} {'A(BE)':>8s} "
              f"{'B(FB)':>8s} {'A-B':>8s}")
        for _, row_a in df_be[df_be["context"] == ctx_name].iterrows():
            row_b = df_fb[
                (df_fb["context"] == ctx_name) &
                (df_fb["n_cal"] == row_a["n_cal"]) &
                (df_fb["alpha"] == row_a["alpha"]) &
                (df_fb["method"] == row_a["method"])
            ]
            if len(row_b) == 0:
                continue
            va = row_a["cond_overshoot"]
            vb = row_b.iloc[0]["cond_overshoot"]
            if np.isnan(va) or np.isnan(vb):
                continue
            delta = va - vb
            print(f"  {row_a['method']:20s} {int(row_a['n_cal']):5d} "
                  f"{row_a['alpha']:5.2f} {va:8.3f} {vb:8.3f} {delta:+8.3f}")

    # Conformal advantage summary
    print("\n  Conformal advantage (validation_tuned - conformal):")
    for ctx_name in ["LR/CIC-IDS2017-holdout", "RL/hardened/CIC-IDS2018"]:
        print(f"\n  {ctx_name}:")
        print(f"  {'n_cal':>5s} {'alpha':>5s} {'A_adv':>8s} {'B_adv':>8s}")
        for n_cal in N_CAL_SWEEP:
            for alpha in ALPHA_SWEEP:
                conf_a = df_be[(df_be["context"] == ctx_name) &
                               (df_be["n_cal"] == n_cal) &
                               (df_be["alpha"] == alpha) &
                               (df_be["method"] == "conformal")]
                vt_a = df_be[(df_be["context"] == ctx_name) &
                              (df_be["n_cal"] == n_cal) &
                              (df_be["alpha"] == alpha) &
                              (df_be["method"] == "validation_tuned")]
                conf_b = df_fb[(df_fb["context"] == ctx_name) &
                                (df_fb["n_cal"] == n_cal) &
                                (df_fb["alpha"] == alpha) &
                                (df_fb["method"] == "conformal")]
                vt_b = df_fb[(df_fb["context"] == ctx_name) &
                              (df_fb["n_cal"] == n_cal) &
                              (df_fb["alpha"] == alpha) &
                              (df_fb["method"] == "validation_tuned")]

                if len(conf_a) == 0 or len(vt_a) == 0:
                    continue

                adv_a = float(vt_a.iloc[0]["cond_overshoot"]) - float(conf_a.iloc[0]["cond_overshoot"])
                if len(conf_b) > 0 and len(vt_b) > 0:
                    ca = conf_b.iloc[0]["cond_overshoot"]
                    va = vt_b.iloc[0]["cond_overshoot"]
                    if not np.isnan(ca) and not np.isnan(va):
                        adv_b = float(va) - float(ca)
                    else:
                        adv_b = float("nan")
                else:
                    adv_b = float("nan")

                print(f"  {n_cal:5d} {alpha:5.2f} {adv_a:+8.3f} "
                      f"{'N/A' if np.isnan(adv_b) else f'{adv_b:+8.3f}':>8s}")

    # =================================================================
    # Save CSVs
    # =================================================================
    out_dir = RESULTS / "paper_tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_be.to_csv(out_dir / "table5_v2_be_subset.csv", index=False)
    print(f"\n✓ {out_dir / 'table5_v2_be_subset.csv'}")

    df_fb.to_csv(out_dir / "table5_v2_full_benign.csv", index=False)
    print(f"✓ {out_dir / 'table5_v2_full_benign.csv'}")

    # =================================================================
    # Figure 4 v2
    # =================================================================
    print("\n" + "=" * 70)
    print("Figure 4 v2")
    print("=" * 70)

    fig_dir = RESULTS / "paper_figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    make_figure4_v2(df_be, "BE subset", fig_dir / "figure4_v2_be_subset")
    make_figure4_v2(df_fb, "Full benign", fig_dir / "figure4_v2_full_benign")

    print("\nDone.")


if __name__ == "__main__":
    main()
