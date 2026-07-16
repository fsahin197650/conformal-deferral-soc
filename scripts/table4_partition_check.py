#!/usr/bin/env python3
"""
table4_partition_check.py — Check sensitivity of Table 4 (dual-threshold
deferral band, RL hardened) to the seed partition.

Exhaustively enumerates all 252 = C(10,5) partitions of 10 seeds into
5-cal / 5-eval. For each partition:
  - Pools cal-seed benign scores → θ_high via Eq. (2)
  - Pools cal-seed threat scores → θ_low via Eq. (3)
  - Evaluates on the pooled eval-seed scores
  - Reports: auto-esc%, auto-close%, defer%, α̂, β̂, band threat prev

No bootstrap, no tuning. Pure enumeration.

Usage:
    python experiments/Q2_revision/table4_partition_check.py
"""

from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import get_project_root

# =========================================================================
# Thresholds (exact copies from E11)
# =========================================================================

def compute_theta_high(benign_scores: np.ndarray, alpha: float) -> float:
    scores = np.sort(np.asarray(benign_scores, dtype=float))
    n = len(scores)
    if n == 0:
        return float("inf")
    k = math.ceil((1 - alpha) * (n + 1))
    if k > n:
        return float("inf")
    if k < 1:
        k = 1
    return float(scores[k - 1])


def compute_theta_low(threat_scores: np.ndarray, beta: float) -> float:
    scores = np.sort(np.asarray(threat_scores, dtype=float))
    n = len(scores)
    if n == 0:
        return float("-inf")
    k = math.floor(beta * (n + 1))
    if k < 1:
        return float("-inf")
    if k > n:
        k = n
    return float(scores[k - 1])


# =========================================================================
# Config
# =========================================================================

ALL_SEEDS = [42, 123, 256, 789, 1024, 2048, 3333, 4096, 5555, 7777]
ALPHA_BETA_PAIRS = [(0.01, 0.01), (0.01, 0.05), (0.01, 0.10),
                    (0.05, 0.01), (0.05, 0.05), (0.05, 0.10),
                    (0.10, 0.01), (0.10, 0.05), (0.10, 0.10)]

# E11 uses index-based permutation splits WITHIN the pooled data,
# but the paper partition pools ALL 10 seeds and splits indices.
# We are testing seed-level partitions instead: pool 5 seeds for cal,
# 5 for eval, no index splitting.

PAPER_CAL_SEEDS = None  # Will determine from E11 code


# =========================================================================
# Main
# =========================================================================

def main():
    ROOT = get_project_root()
    RESULTS = ROOT / "results"

    # =================================================================
    # 1. Load E0 scores
    # =================================================================
    e0 = pd.read_parquet(RESULTS / "E0_score_dump/scores.parquet")

    out_rows = []

    for dataset in ["CIC-IDS2018", "UNSW-NB15"]:
        h = e0[(e0["regime"] == "hardened") & (e0["dataset"] == dataset)].copy()

        if len(h) == 0:
            print(f"No data for hardened/{dataset}")
            continue

        total = len(h)
        total_benign = int((h["y_true"] == 0).sum())
        total_threat = int(h["y_true"].sum())
        print(f"\n{'='*70}")
        print(f"Dataset: hardened/{dataset}")
        print(f"  Total: {total}, benign: {total_benign}, threat: {total_threat}")

        # Pre-extract per-seed data
        seed_data = {}
        for s in ALL_SEEDS:
            sub = h[h["seed"] == s]
            seed_data[s] = {
                "scores": sub["terminal_confidence"].values,
                "y_true": sub["y_true"].values,
                "n": len(sub),
                "n_benign": int((sub["y_true"] == 0).sum()),
                "n_threat": int(sub["y_true"].sum()),
            }
            print(f"    seed {s}: {seed_data[s]['n']} eps, "
                  f"benign={seed_data[s]['n_benign']}, "
                  f"threat={seed_data[s]['n_threat']}")

        # =============================================================
        # 2. Enumerate ALL C(10,5)=252 partitions
        # =============================================================
        all_combos = list(itertools.combinations(ALL_SEEDS, 5))
        print(f"\n  Enumerating {len(all_combos)} partitions...")

        for part_id, cal_seeds in enumerate(all_combos):
            cal_seeds = list(cal_seeds)
            eval_seeds = [s for s in ALL_SEEDS if s not in cal_seeds]

            # Pool cal and eval
            cal_scores = np.concatenate([seed_data[s]["scores"] for s in cal_seeds])
            cal_y = np.concatenate([seed_data[s]["y_true"] for s in cal_seeds])
            eval_scores = np.concatenate([seed_data[s]["scores"] for s in eval_seeds])
            eval_y = np.concatenate([seed_data[s]["y_true"] for s in eval_seeds])

            cal_benign = cal_scores[cal_y == 0]
            cal_threat = cal_scores[cal_y == 1]
            n_eval = len(eval_y)
            n_eval_benign = int((eval_y == 0).sum())
            n_eval_threat = int((eval_y == 1).sum())

            for alpha, beta in ALPHA_BETA_PAIRS:
                theta_h = compute_theta_high(cal_benign, alpha)
                theta_l = compute_theta_low(cal_threat, beta)

                feas_h = np.isfinite(theta_h)
                feas_l = np.isfinite(theta_l)

                # Zones on eval
                zones = np.full(n_eval, "band", dtype=object)
                if feas_h:
                    zones[eval_scores > theta_h] = "auto_escalate"
                if feas_l:
                    zones[eval_scores < theta_l] = "auto_close"

                n_esc = int((zones == "auto_escalate").sum())
                n_cls = int((zones == "auto_close").sum())
                n_band = int((zones == "band").sum())

                # Realized rates
                benign_esc = int(((zones == "auto_escalate") & (eval_y == 0)).sum())
                threat_cls = int(((zones == "auto_close") & (eval_y == 1)).sum())
                alpha_hat = benign_esc / max(n_eval_benign, 1)
                beta_hat = threat_cls / max(n_eval_threat, 1)

                # Band composition
                band_mask = (zones == "band")
                band_threat = int((band_mask & (eval_y == 1)).sum())
                band_total = int(band_mask.sum())
                band_threat_prev = band_threat / max(band_total, 1)

                out_rows.append({
                    "dataset": dataset,
                    "partition_id": part_id,
                    "cal_seeds": str(cal_seeds),
                    "eval_seeds": str(eval_seeds),
                    "alpha": alpha,
                    "beta": beta,
                    "theta_high": theta_h if feas_h else float("nan"),
                    "theta_low": theta_l if feas_l else float("nan"),
                    "auto_esc_pct": round(n_esc / max(n_eval, 1), 6),
                    "auto_close_pct": round(n_cls / max(n_eval, 1), 6),
                    "defer_pct": round(n_band / max(n_eval, 1), 6),
                    "alpha_hat": round(alpha_hat, 6),
                    "beta_hat": round(beta_hat, 6),
                    "band_threat_prev": round(band_threat_prev, 6),
                    "n_cal": len(cal_scores),
                    "n_cal_benign": len(cal_benign),
                    "n_cal_threat": len(cal_threat),
                    "n_eval": n_eval,
                })

        print(f"  Done.")

    df = pd.DataFrame(out_rows)

    # =================================================================
    # 3. Identify "paper partition"
    # =================================================================
    # E11 uses index_permutation_splits (not seed-based), so there's no
    # exact "paper partition" as cal=SEEDS[:5]/eval=SEEDS[5:].
    # However, the user expects cal=[:5]=[42,123,256,789,1024],
    # eval=[5:]=[2048,3333,4096,5555,7777].
    paper_cal = [42, 123, 256, 789, 1024]
    paper_cal_str = str(paper_cal)
    df["is_paper_partition"] = (df["cal_seeds"] == paper_cal_str)

    # Save
    out_tbl = RESULTS / "paper_tables"
    out_tbl.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_tbl / "table4_partitions.csv", index=False)
    print(f"\n✓ Saved: {out_tbl / 'table4_partitions.csv'} ({len(df)} rows)")

    # =================================================================
    # 4. Summary per (dataset, alpha, beta)
    # =================================================================
    print(f"\n{'='*70}")
    print("PARTITION SENSITIVITY SUMMARY")
    print("="*70)

    for dataset in df["dataset"].unique():
        print(f"\n  Dataset: {dataset}")
        print(f"  {'α':>5s} {'β':>5s} | {'metric':>15s} | {'mean':>8s} {'std':>8s} "
              f"{'min':>8s} {'max':>8s} {'paper':>8s} {'pctl':>6s}")
        print("  " + "-" * 80)

        for alpha, beta in ALPHA_BETA_PAIRS:
            sub = df[(df["dataset"] == dataset) &
                     (df["alpha"] == alpha) &
                     (df["beta"] == beta)]

            paper_row = sub[sub["is_paper_partition"]]

            for metric in ["auto_esc_pct", "auto_close_pct", "defer_pct",
                           "alpha_hat", "beta_hat", "band_threat_prev"]:
                vals = sub[metric].dropna().values
                mean_v = vals.mean()
                std_v = vals.std(ddof=1) if len(vals) > 1 else 0
                min_v = vals.min()
                max_v = vals.max()

                if len(paper_row) > 0:
                    paper_v = paper_row.iloc[0][metric]
                    # Percentile rank
                    pctl = (vals < paper_v).sum() / len(vals) * 100
                    pctl_str = f"{pctl:.0f}%"
                    paper_str = f"{paper_v:.4f}"
                else:
                    paper_str = "N/A"
                    pctl_str = "N/A"

                print(f"  {alpha:5.2f} {beta:5.2f} | {metric:>15s} | "
                      f"{mean_v:8.4f} {std_v:8.4f} {min_v:8.4f} {max_v:8.4f} "
                      f"{paper_str:>8s} {pctl_str:>6s}")
            print("  " + "-" * 80)

    # =================================================================
    # 5. Key question: are abstract numbers typical?
    # =================================================================
    print(f"\n{'='*70}")
    print("ABSTRACT NUMBERS CHECK (α=β=0.01, hardened, CIC-IDS2018)")
    print("="*70)

    key = df[(df["dataset"] == "CIC-IDS2018") &
             (df["alpha"] == 0.01) &
             (df["beta"] == 0.01)]

    paper = key[key["is_paper_partition"]]

    for metric, paper_claim, label in [
        ("auto_esc_pct", None, "Auto-esc %"),
        ("auto_close_pct", None, "Auto-close %"),
        ("defer_pct", 0.263, "Defer %"),
        ("alpha_hat", 0.0099, "α̂"),
        ("beta_hat", 0.0101, "β̂"),
    ]:
        vals = key[metric].dropna().values
        mean_v = vals.mean()
        std_v = vals.std(ddof=1)
        ci_lo = mean_v - 1.96 * std_v
        ci_hi = mean_v + 1.96 * std_v

        if len(paper) > 0:
            pv = paper.iloc[0][metric]
            pctl = sp_stats.percentileofscore(vals, pv, kind="rank")
        else:
            pv = float("nan")
            pctl = float("nan")

        automated = None
        if metric == "defer_pct" and len(paper) > 0:
            automated = 1 - pv

        print(f"\n  {label}:")
        print(f"    252-partition: mean={mean_v:.4f}, std={std_v:.4f}, "
              f"95% range=[{ci_lo:.4f}, {ci_hi:.4f}]")
        print(f"    min={vals.min():.4f}, max={vals.max():.4f}")
        print(f"    Paper partition value: {pv:.4f}")
        print(f"    Percentile rank: {pctl:.1f}%")
        if automated is not None:
            auto_vals = 1 - vals
            print(f"    Automated total: paper={automated:.3f}, "
                  f"mean={auto_vals.mean():.3f}, "
                  f"range=[{auto_vals.min():.3f}, {auto_vals.max():.3f}]")

    # =================================================================
    # 6. E11 uses index permutation, not seed partition!
    # =================================================================
    print(f"\n{'='*70}")
    print("IMPORTANT NOTE ON E11 METHODOLOGY")
    print("="*70)
    print("""
  E11_deferral_band.py does NOT partition by seed. It pools ALL 10 seeds
  (2000 episodes total), then does 10 random 50/50 INDEX permutation
  splits (index_permutation_splits, seed=42). Each split has ~1000 rows
  for cal, ~1000 for eval, mixing episodes from ALL seeds.

  The "paper partition" (cal=seeds[:5], eval=seeds[5:]) was NOT used by
  E11. This seed-level partition check is a STRICTER test: it measures
  how much the thresholds change when entire training runs (seeds) are
  held out, not just individual episodes.

  If seed-level partitions show high variance, it means inter-seed score
  distribution differences matter. If they show low variance, the index
  permutation approach is justified.
""")

    print("Done.")


if __name__ == "__main__":
    main()
