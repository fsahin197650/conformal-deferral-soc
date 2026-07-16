#!/usr/bin/env python3
"""
rerun_5_4_v3_rl.py — Section 5.4 RL column with 20 outer seed-partitions.

Partitions 10 seeds into 5-cal / 5-eval. Samples 20 of C(10,5)=252
possible partitions. For each partition, runs bootstrap sweep on the
pooled benign scores from the 5 cal seeds, evaluates on the 5 eval seeds.

Appends RL rows to table6_v3.csv and generates figure4_v5 (two-row panel).

Usage:
    python experiments/Q2_revision/rerun_5_4_v3_rl.py
"""

from __future__ import annotations

import itertools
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
N_OUTER = 20
PARTITION_SEED = 9999  # for selecting 20 of 252 partitions

ALL_SEEDS = [42, 123, 256, 789, 1024, 2048, 3333, 4096, 5555, 7777]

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
# Threshold selectors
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
    k = math.ceil((1 - alpha) * (n_b + 1))
    if k > n_b:
        return float("nan")
    a_param = n_b + 1 - k
    b_param = k
    return 1.0 - sp_stats.beta.cdf(alpha, a_param, b_param)


# =========================================================================
# Single partition sweep
# =========================================================================

def sweep_one_partition(
    cal_pool: np.ndarray,
    eval_pool: np.ndarray,
    rng: np.random.Generator,
) -> list[dict]:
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
    # 1. Load RL hardened/CIC-IDS2018 benign scores per seed
    # =================================================================
    e0_path = RESULTS / "E0_score_dump/scores.parquet"
    if not e0_path.exists():
        print(f"FATAL: {e0_path} not found"); sys.exit(1)

    e0 = pd.read_parquet(e0_path)
    h18 = e0[(e0["regime"] == "hardened") & (e0["dataset"] == "CIC-IDS2018")].copy()

    benign_by_seed = {}
    for s in ALL_SEEDS:
        sub = h18[(h18["seed"] == s) & (h18["y_true"] == 0)]
        benign_by_seed[s] = sub["terminal_confidence"].values
        print(f"  seed {s}: {len(sub)} benign scores")

    total_benign = sum(len(v) for v in benign_by_seed.values())
    print(f"\nTotal benign: {total_benign}")

    # =================================================================
    # 2. Generate 20 partitions of 10 seeds into 5-cal / 5-eval
    # =================================================================
    all_combos = list(itertools.combinations(ALL_SEEDS, 5))
    print(f"C(10,5) = {len(all_combos)} possible partitions")

    rng_part = np.random.default_rng(PARTITION_SEED)
    chosen_idx = rng_part.choice(len(all_combos), size=N_OUTER, replace=False)
    partitions = [(list(all_combos[i]),
                    [s for s in ALL_SEEDS if s not in all_combos[i]])
                   for i in chosen_idx]

    print(f"Selected {N_OUTER} partitions")
    for i, (cal_seeds, eval_seeds) in enumerate(partitions):
        cal_n = sum(len(benign_by_seed[s]) for s in cal_seeds)
        eval_n = sum(len(benign_by_seed[s]) for s in eval_seeds)
        print(f"  partition {i}: cal_seeds={cal_seeds} ({cal_n} benign), "
              f"eval_seeds={eval_seeds} ({eval_n} benign)")

    # =================================================================
    # 3. Run outer partitions × inner bootstrap
    # =================================================================
    print(f"\n{'='*70}")
    print("Running RL outer partitions...")
    print("="*70)

    all_outer_rows = []

    for part_idx, (cal_seeds, eval_seeds) in enumerate(partitions):
        cal_pool = np.concatenate([benign_by_seed[s] for s in cal_seeds])
        eval_pool = np.concatenate([benign_by_seed[s] for s in eval_seeds])

        rng_inner = np.random.default_rng(PARTITION_SEED * 1000 + part_idx)
        rows = sweep_one_partition(cal_pool, eval_pool, rng_inner)

        for r in rows:
            r["outer_idx"] = part_idx
            r["cal_seeds"] = str(cal_seeds)
            r["eval_seeds"] = str(eval_seeds)

        all_outer_rows.extend(rows)

        if (part_idx + 1) % 5 == 0:
            print(f"  Completed {part_idx + 1}/{N_OUTER} partitions")

    raw_df = pd.DataFrame(all_outer_rows)
    print(f"\nRL raw results: {len(raw_df)} rows")

    # =================================================================
    # 4. Aggregate across partitions
    # =================================================================
    print(f"\n{'='*70}")
    print("Aggregating RL across partitions...")
    print("="*70)

    rl_agg_rows = []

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
                    rl_agg_rows.append({
                        "context": "RL/hardened/CIC-IDS2018",
                        "n_cal": n_cal, "alpha": alpha, "method": method,
                        "mean_overshoot": float("nan"),
                        "ci_low": float("nan"), "ci_high": float("nan"),
                        "std_overshoot": float("nan"),
                        "beta_ref": round(beta_ref, 6) if not np.isnan(beta_ref) else "ABSTAIN",
                        "dev_from_beta": "ABSTAIN",
                        "n_outer": 0,
                    })
                    continue

                mean_os = vals.mean()
                std_os = vals.std(ddof=1)

                if n_outer > 1:
                    t_crit = sp_stats.t.ppf(0.975, df=n_outer - 1)
                    margin = t_crit * std_os / np.sqrt(n_outer)
                    ci_low = mean_os - margin
                    ci_high = mean_os + margin
                else:
                    ci_low = ci_high = mean_os

                dev = mean_os - beta_ref if not np.isnan(beta_ref) else float("nan")

                rl_agg_rows.append({
                    "context": "RL/hardened/CIC-IDS2018",
                    "n_cal": n_cal, "alpha": alpha, "method": method,
                    "mean_overshoot": round(mean_os, 6),
                    "ci_low": round(ci_low, 6),
                    "ci_high": round(ci_high, 6),
                    "std_overshoot": round(std_os, 6),
                    "beta_ref": round(beta_ref, 6) if not np.isnan(beta_ref) else "ABSTAIN",
                    "dev_from_beta": round(dev, 6) if not np.isnan(dev) else "ABSTAIN",
                    "n_outer": n_outer,
                })

    rl_agg_df = pd.DataFrame(rl_agg_rows)

    # =================================================================
    # 5. Merge with existing LR table6_v3.csv
    # =================================================================
    out_tbl = RESULTS / "paper_tables"

    lr_path = out_tbl / "table6_v3.csv"
    if lr_path.exists():
        lr_df = pd.read_csv(lr_path)
        # Remove any old RL rows
        lr_df = lr_df[lr_df["context"] != "RL/hardened/CIC-IDS2018"]
        merged = pd.concat([lr_df, rl_agg_df], ignore_index=True)
    else:
        merged = rl_agg_df

    merged.to_csv(out_tbl / "table6_v3.csv", index=False)
    print(f"✓ Saved: {out_tbl / 'table6_v3.csv'} ({len(merged)} rows)")

    # Save raw RL splits
    raw_df.to_csv(out_tbl / "table6_v3_rl_raw_splits.csv", index=False)
    print(f"✓ Saved: {out_tbl / 'table6_v3_rl_raw_splits.csv'}")

    # =================================================================
    # 6. RL MAD summary
    # =================================================================
    print(f"\n{'='*70}")
    print("RL MAD Summary (conformal only)")
    print("="*70)

    rl_conf = rl_agg_df[(rl_agg_df["method"] == "conformal") &
                        (rl_agg_df["dev_from_beta"] != "ABSTAIN")].copy()
    rl_conf["abs_dev"] = rl_conf["dev_from_beta"].astype(float).abs()

    mad_rl = rl_conf["abs_dev"].mean()
    mad_rl_min = rl_conf["abs_dev"].min()
    mad_rl_max = rl_conf["abs_dev"].max()

    print(f"\n  MAD(RL, 20 partitions): {mad_rl:.6f}")
    print(f"  MAD range: [{mad_rl_min:.6f}, {mad_rl_max:.6f}]")
    print(f"  Old single-split MAD (manuscript): 0.223")
    print(f"  Delta from old: {mad_rl - 0.223:+.6f}")

    # Direction of deviation
    rl_conf_devs = rl_conf["dev_from_beta"].astype(float)
    n_pos = (rl_conf_devs > 0).sum()
    n_neg = (rl_conf_devs < 0).sum()
    print(f"\n  Deviation direction: {n_pos} positive, {n_neg} negative")

    print(f"\n  Per-cell detail (RL conformal):")
    print(f"  {'n_cal':>5s} {'alpha':>5s} {'mean_os':>10s} {'beta_ref':>10s} "
          f"{'dev':>10s} {'CI_low':>10s} {'CI_high':>10s}")
    for _, row in rl_conf.iterrows():
        br = row['beta_ref']
        dv = row['dev_from_beta']
        if isinstance(br, str) or isinstance(dv, str):
            continue
        print(f"  {int(row['n_cal']):5d} {row['alpha']:5.2f} "
              f"{row['mean_overshoot']:10.4f} {float(br):10.4f} "
              f"{float(dv):+10.4f} "
              f"{row['ci_low']:10.4f} {row['ci_high']:10.4f}")

    # =================================================================
    # 7. Figure 4 v5 — two-row panel
    # =================================================================
    print(f"\n{'='*70}")
    print("Generating Figure 4 v5 (two-row panel)...")
    print("="*70)

    out_fig = RESULTS / "paper_figures"
    out_fig.mkdir(parents=True, exist_ok=True)

    # Reload merged for plotting
    merged = pd.read_csv(out_tbl / "table6_v3.csv")

    fig, axes = plt.subplots(2, len(N_CAL_SWEEP),
                             figsize=(DOUBLE_COL, 4.0),
                             sharey=True, sharex=True)

    contexts = [
        ("LR/CIC-IDS2017-holdout", "Panel A: LR / CIC-IDS2017 (real-data)"),
        ("RL/hardened/CIC-IDS2018", "Panel B: RL / hardened CIC-IDS2018"),
    ]

    for row_idx, (ctx, panel_title) in enumerate(contexts):
        ctx_df = merged[merged["context"] == ctx]

        for col_idx, n_cal in enumerate(N_CAL_SWEEP):
            ax = axes[row_idx, col_idx]

            # Conformal
            conf_sub = ctx_df[(ctx_df["n_cal"] == n_cal) &
                              (ctx_df["method"] == "conformal")].sort_values("alpha")
            # Validation-tuned
            vt_sub = ctx_df[(ctx_df["n_cal"] == n_cal) &
                            (ctx_df["method"] == "validation_tuned")].sort_values("alpha")
            # Beta reference
            beta_vals = [beta_reference(n_cal, a) for a in ALPHA_SWEEP]

            alphas = np.array(ALPHA_SWEEP)

            # Beta ref line
            valid_beta = [(a, b) for a, b in zip(alphas, beta_vals) if not np.isnan(b)]
            if valid_beta:
                ba, bb = zip(*valid_beta)
                ax.plot(ba, bb, "--", color=C_BETA, linewidth=1.2,
                        label="Beta ref" if col_idx == 0 and row_idx == 0 else "", zorder=3)

            # Conformal
            if len(conf_sub) > 0:
                ca = conf_sub["alpha"].values
                cm = conf_sub["mean_overshoot"].values
                cl = conf_sub["ci_low"].values
                ch = conf_sub["ci_high"].values
                ax.plot(ca, cm, "o-", color=C_CONFORMAL, markersize=3,
                        linewidth=1.0,
                        label="Conformal" if col_idx == 0 and row_idx == 0 else "",
                        zorder=4)
                ax.fill_between(ca, cl, ch, color=C_CONFORMAL, alpha=0.15, zorder=2)

            # Validation-tuned
            if len(vt_sub) > 0:
                va = vt_sub["alpha"].values
                vm = vt_sub["mean_overshoot"].values
                vl = vt_sub["ci_low"].values
                vh = vt_sub["ci_high"].values
                ax.plot(va, vm, "s-", color=C_VALTUNE, markersize=3,
                        linewidth=1.0,
                        label="Val-tuned" if col_idx == 0 and row_idx == 0 else "",
                        zorder=4)
                ax.fill_between(va, vl, vh, color=C_VALTUNE, alpha=0.15, zorder=2)

            if row_idx == 0:
                ax.set_title(f"$n_b = {n_cal}$")
            if row_idx == 1:
                ax.set_xlabel(r"$\alpha$")
                ax.set_xticks(ALPHA_SWEEP)
                ax.set_xticklabels([f"{a:.2f}" for a in ALPHA_SWEEP], fontsize=6)
            if col_idx == 0:
                ax.set_ylabel("Cond. overshoot")

            ax.grid(alpha=0.15)

        # Row label
        axes[row_idx, 0].annotate(
            panel_title, xy=(0, 0.5),
            xytext=(-0.55, 0.5), textcoords="axes fraction",
            xycoords="axes fraction",
            fontsize=7, rotation=90, va="center", ha="center",
            fontweight="bold",
        )

    # Legend
    axes[0, 0].legend(loc="upper right", fontsize=5)

    fig.suptitle("Figure 4: Conditional overshoot vs Beta reference "
                 "(20 outer splits, mean ± 95% CI)",
                 fontsize=8, y=1.02)
    fig.tight_layout()

    for ext in ["png", "pdf"]:
        fig.savefig(out_fig / f"figure4_v5.{ext}")
    plt.close(fig)
    print(f"✓ Saved: {out_fig / 'figure4_v5.png'}")
    print(f"✓ Saved: {out_fig / 'figure4_v5.pdf'}")

    # =================================================================
    # 8. Final verdict
    # =================================================================
    # Load LR MAD from merged
    lr_conf = merged[(merged["context"] == "LR/CIC-IDS2017-holdout") &
                     (merged["method"] == "conformal") &
                     (merged["dev_from_beta"] != "ABSTAIN")].copy()
    lr_conf["abs_dev"] = lr_conf["dev_from_beta"].astype(float).abs()
    mad_lr = lr_conf["abs_dev"].mean() if len(lr_conf) > 0 else float("nan")

    print(f"\n{'='*70}")
    print("FINAL VERDICT")
    print("="*70)
    print(f"  MAD(LR, 20 splits):      {mad_lr:.6f}")
    print(f"  MAD(RL, 20 partitions):   {mad_rl:.6f}")
    print(f"  Old MAD(LR):              0.037")
    print(f"  Old MAD(RL):              0.223")
    print(f"  LR delta:                 {mad_lr - 0.037:+.6f}")
    print(f"  RL delta:                 {mad_rl - 0.223:+.6f}")
    print(f"\n  Contrast preserved?       ", end="")
    if mad_rl > mad_lr * 2:
        print(f"YES — RL MAD ({mad_rl:.3f}) >> LR MAD ({mad_lr:.3f})")
    else:
        print(f"WEAKENED — RL MAD ({mad_rl:.3f}) is no longer >> LR MAD ({mad_lr:.3f})")

    print(f"\nDone.")


if __name__ == "__main__":
    main()
