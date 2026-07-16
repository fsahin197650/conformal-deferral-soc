#!/usr/bin/env python3
"""
E11 — Dual-Threshold Conformal Deferral Band Analysis (offline).

Three-zone architecture:
    score > θ_high  → AUTO-ESCALATE
    score < θ_low   → AUTO-CLOSE
    θ_low ≤ score ≤ θ_high → DEFERRAL BAND (LLM/analyst handoff)

Calibration (both on FULL benign / threat pools, NOT escalated-only):
    θ_high: ceil((1−α)(n_benign+1))-th order statistic of ALL benign scores.
            Guarantee: P(auto-escalate | benign) ≤ α.
    θ_low:  floor(β(n_threat+1))-th order statistic of ALL threat scores.
            Guarantee: P(auto-close | threat) ≤ β.

Inputs:
    results/E0_score_dump/scores.parquet   (RL, 2 regimes)
    results/E8_classifiers/E8_scores.parquet (4 models × 2 test sets)

Outputs → results/E11_deferral_band/:
    deferral_band_table.csv        — main results (all combos)
    band_composition.csv           — threat ratio & stats inside band
    naive_baselines.csv            — FPR/TPR if band all-esc / all-close / base
    E11_band_episodes.csv          — LLM-pilot candidate episodes (hardened, α=β=0.05)
    histogram_*.pdf/png            — score histogram with thresholds

Run:
    python experiments/Q2_revision/E11_deferral_band.py
    python experiments/Q2_revision/E11_deferral_band.py --dry-run
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (
    ALPHA_SWEEP,
    IEEE_SINGLE_COL,
    IEEE_DOUBLE_COL,
    ensure_dir,
    get_project_root,
    save_figure,
    save_table,
    set_seed,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =========================================================================
# Parameters
# =========================================================================
ALPHA_VALUES = [0.01, 0.05, 0.10]
BETA_VALUES  = [0.01, 0.05, 0.10]
N_PERM       = 10
SEED         = 42

# Pilot config for LLM candidate episode list
PILOT_ALPHA = 0.01
PILOT_BETA  = 0.01


# =========================================================================
# Dual-threshold calibration
# =========================================================================

def compute_theta_high(benign_scores: np.ndarray, alpha: float) -> float:
    """Upper conformal threshold on ALL benign scores.

    θ_high = ceil((1−α)(n+1))-th order statistic (ascending, 1-indexed).
    Gate: auto-escalate iff score > θ_high.
    Guarantee: P(auto-escalate | benign) ≤ α.

    Returns +inf if infeasible (k > n or n == 0).
    """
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
    """Lower conformal threshold on ALL threat scores.

    θ_low = floor(β(n+1))-th order statistic (ascending, 1-indexed).
    Gate: auto-close iff score < θ_low.
    Guarantee: P(auto-close | threat) ≤ β.

    Returns -inf if infeasible (k < 1 or n == 0).
    """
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


def apply_three_zone(
    scores: np.ndarray, theta_high: float, theta_low: float,
) -> np.ndarray:
    """Assign each sample to a zone.

    Returns array of strings: 'auto_escalate', 'auto_close', 'band'.
    """
    zones = np.full(len(scores), "band", dtype=object)
    zones[scores > theta_high] = "auto_escalate"
    zones[scores < theta_low] = "auto_close"
    return zones


# =========================================================================
# Index-based permutation splits
# =========================================================================

def index_permutation_splits(n: int, n_perm: int = 10, rng_seed: int = 42):
    """Yield (cal_idx, test_idx) from permuted 50/50 index splits."""
    rng = np.random.default_rng(rng_seed)
    indices = np.arange(n)
    n_cal = n // 2
    for _ in range(n_perm):
        perm = rng.permutation(indices)
        yield perm[:n_cal], perm[n_cal:]


# =========================================================================
# Core analysis for one (source, subset) combination
# =========================================================================

def analyze_one_subset(
    df: pd.DataFrame,
    source: str,
    subset: str,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Run deferral-band analysis over all (α, β) × 10 permutations.

    Returns (main_rows, comp_rows, naive_rows).
    """
    main_rows: List[Dict] = []
    comp_rows: List[Dict] = []
    naive_rows: List[Dict] = []

    for alpha in ALPHA_VALUES:
        for beta in BETA_VALUES:
            perm_results: List[Dict] = []

            for cal_idx, test_idx in index_permutation_splits(
                len(df), N_PERM, SEED
            ):
                cal = df.iloc[cal_idx]
                test = df.iloc[test_idx]

                # --- Calibrate on cal set ---
                cal_benign = cal.loc[cal["y_true"] == 0,
                                     "terminal_confidence"].values
                cal_threat = cal.loc[cal["y_true"] == 1,
                                     "terminal_confidence"].values

                theta_h = compute_theta_high(cal_benign, alpha)
                theta_l = compute_theta_low(cal_threat, beta)

                feas_high = np.isfinite(theta_h)
                feas_low  = np.isfinite(theta_l)
                negative_band = (feas_high and feas_low and theta_l >= theta_h)

                # --- Evaluate on test set ---
                test_scores = test["terminal_confidence"].values
                test_y = test["y_true"].values
                n_test = len(test_y)
                n_benign_test = int((test_y == 0).sum())
                n_threat_test = int((test_y == 1).sum())

                zones = apply_three_zone(
                    test_scores,
                    theta_h if feas_high else float("inf"),
                    theta_l if feas_low else float("-inf"),
                )

                # Zone volumes
                n_auto_esc = int((zones == "auto_escalate").sum())
                n_auto_cls = int((zones == "auto_close").sum())
                n_band = int((zones == "band").sum())

                # Guarantee verification
                benign_auto_esc = int(
                    ((zones == "auto_escalate") & (test_y == 0)).sum())
                threat_auto_cls = int(
                    ((zones == "auto_close") & (test_y == 1)).sum())
                realized_alpha = (benign_auto_esc / max(n_benign_test, 1))
                realized_beta = (threat_auto_cls / max(n_threat_test, 1))

                # Band composition
                band_mask = zones == "band"
                band_y = test_y[band_mask]
                band_scores = test_scores[band_mask]
                band_threat_ratio = (band_y.sum() / max(len(band_y), 1)
                                     if len(band_y) > 0 else np.nan)
                band_score_mean = (band_scores.mean()
                                   if len(band_scores) > 0 else np.nan)
                band_score_std = (band_scores.std()
                                  if len(band_scores) > 0 else np.nan)

                # Naive band baselines: treat band as all-esc / all-close / base
                base_actions = test["base_action"].values if "base_action" in test.columns else None

                for naive_rule in ["all_escalate", "all_close", "base_decision"]:
                    final = zones.copy()
                    if naive_rule == "all_escalate":
                        final[band_mask] = "auto_escalate"
                    elif naive_rule == "all_close":
                        final[band_mask] = "auto_close"
                    elif naive_rule == "base_decision":
                        if base_actions is not None:
                            final[band_mask] = np.where(
                                base_actions[band_mask] == "escalate",
                                "auto_escalate", "auto_close")
                        else:
                            final[band_mask] = "auto_escalate"

                    pred = (final == "auto_escalate")
                    tp = int((pred & (test_y == 1)).sum())
                    fp = int((pred & (test_y == 0)).sum())
                    tn = int((~pred & (test_y == 0)).sum())
                    fn = int((~pred & (test_y == 1)).sum())
                    naive_fpr = fp / max(fp + tn, 1)
                    naive_tpr = tp / max(tp + fn, 1)

                    naive_rows.append({
                        "source": source, "subset": subset,
                        "alpha": alpha, "beta": beta,
                        "naive_rule": naive_rule,
                        "FPR": naive_fpr, "TPR": naive_tpr,
                        "n_band": n_band,
                    })

                perm_results.append({
                    "theta_high": theta_h if feas_high else np.nan,
                    "theta_low": theta_l if feas_low else np.nan,
                    "feas_high": feas_high,
                    "feas_low": feas_low,
                    "negative_band": negative_band,
                    "pct_auto_esc": n_auto_esc / max(n_test, 1),
                    "pct_auto_cls": n_auto_cls / max(n_test, 1),
                    "pct_band": n_band / max(n_test, 1),
                    "realized_alpha": realized_alpha,
                    "realized_beta": realized_beta,
                    "band_threat_ratio": band_threat_ratio,
                    "band_score_mean": band_score_mean,
                    "band_score_std": band_score_std,
                    "n_band": n_band,
                })

            # Aggregate permutations
            if not perm_results:
                continue

            pr = pd.DataFrame(perm_results)
            main_rows.append({
                "source": source, "subset": subset,
                "alpha": alpha, "beta": beta,
                "theta_high_mean": pr["theta_high"].mean(),
                "theta_low_mean": pr["theta_low"].mean(),
                "feas_high_rate": pr["feas_high"].mean(),
                "feas_low_rate": pr["feas_low"].mean(),
                "negative_band_rate": pr["negative_band"].mean(),
                "pct_auto_esc": pr["pct_auto_esc"].mean(),
                "pct_auto_cls": pr["pct_auto_cls"].mean(),
                "pct_band": pr["pct_band"].mean(),
                "realized_alpha_mean": pr["realized_alpha"].mean(),
                "realized_beta_mean": pr["realized_beta"].mean(),
                "alpha_holds": (pr["realized_alpha"] <= alpha).mean(),
                "beta_holds": (pr["realized_beta"] <= beta).mean(),
            })

            comp_rows.append({
                "source": source, "subset": subset,
                "alpha": alpha, "beta": beta,
                "band_threat_ratio_mean": pr["band_threat_ratio"].mean(),
                "band_score_mean": pr["band_score_mean"].mean(),
                "band_score_std_mean": pr["band_score_std"].mean(),
                "n_band_mean": pr["n_band"].mean(),
            })

    return main_rows, comp_rows, naive_rows


# =========================================================================
# LLM-pilot candidate episode list
# =========================================================================

def extract_pilot_episodes(
    df: pd.DataFrame, output_dir: Path,
) -> None:
    """Extract band episodes for LLM pilot (hardened, α=β=0.05).

    Uses a single calibration on all data (no split) since this is
    an episode LIST, not a statistical evaluation.
    """
    benign_scores = df.loc[df["y_true"] == 0, "terminal_confidence"].values
    threat_scores = df.loc[df["y_true"] == 1, "terminal_confidence"].values

    theta_h = compute_theta_high(benign_scores, PILOT_ALPHA)
    theta_l = compute_theta_low(threat_scores, PILOT_BETA)

    fh = np.isfinite(theta_h)
    fl = np.isfinite(theta_l)

    print(f"[E11] Pilot thresholds: θ_high={theta_h:.4f} (feas={fh}), "
          f"θ_low={theta_l:.4f} (feas={fl})")

    scores = df["terminal_confidence"].values
    zones = apply_three_zone(
        scores,
        theta_h if fh else float("inf"),
        theta_l if fl else float("-inf"),
    )

    band_mask = zones == "band"
    band_df = df[band_mask].copy()
    band_df["theta_high"] = theta_h if fh else np.nan
    band_df["theta_low"] = theta_l if fl else np.nan

    # Keep relevant columns
    keep = ["episode_id", "seed", "dataset", "y_true", "base_action",
            "terminal_confidence", "theta_high", "theta_low"]
    keep = [c for c in keep if c in band_df.columns]
    band_df = band_df[keep]

    band_df.to_csv(output_dir / "E11_band_episodes.csv", index=False)
    n_threat = int(band_df["y_true"].sum()) if "y_true" in band_df.columns else 0
    print(f"[E11] Band episodes: {len(band_df)} total "
          f"(threat={n_threat}, benign={len(band_df)-n_threat})")
    print(f"  → E11_band_episodes.csv")


# =========================================================================
# Figures
# =========================================================================

def plot_score_histogram_with_band(
    df: pd.DataFrame,
    source: str,
    subset: str,
    alpha: float,
    beta: float,
    output_dir: Path,
) -> None:
    """Score histogram with θ_high, θ_low, and band region marked."""
    benign_scores = df.loc[df["y_true"] == 0, "terminal_confidence"].values
    threat_scores = df.loc[df["y_true"] == 1, "terminal_confidence"].values

    theta_h = compute_theta_high(benign_scores, alpha)
    theta_l = compute_theta_low(threat_scores, beta)
    fh = np.isfinite(theta_h)
    fl = np.isfinite(theta_l)

    fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL, 2.8))
    bins = np.linspace(0, 1, 51)

    ax.hist(benign_scores, bins=bins, density=True, alpha=0.5,
            color="#0072B2", label=f"Benign (n={len(benign_scores)})")
    ax.hist(threat_scores, bins=bins, density=True, alpha=0.5,
            color="#D55E00", label=f"Threat (n={len(threat_scores)})")

    # θ_high line
    if fh:
        ax.axvline(theta_h, color="#CC79A7", linewidth=1.5, linestyle="--",
                   label=f"θ_high={theta_h:.3f}")
    # θ_low line
    if fl:
        ax.axvline(theta_l, color="#009E73", linewidth=1.5, linestyle=":",
                   label=f"θ_low={theta_l:.3f}")

    # Shade band region
    if fh and fl and theta_l < theta_h:
        ax.axvspan(theta_l, theta_h, alpha=0.12, color="#F0E442",
                   label="Deferral band")

    # Shade auto zones
    if fl:
        ax.axvspan(0, theta_l, alpha=0.06, color="#009E73")
        ax.text(max(0.01, theta_l / 2), ax.get_ylim()[1] * 0.95,
                "AUTO\nCLOSE", fontsize=5, ha="center", va="top",
                color="#009E73", fontweight="bold")
    if fh:
        ax.axvspan(theta_h, 1, alpha=0.06, color="#CC79A7")
        ax.text(min(0.99, (1 + theta_h) / 2), ax.get_ylim()[1] * 0.95,
                "AUTO\nESC", fontsize=5, ha="center", va="top",
                color="#CC79A7", fontweight="bold")

    ax.set_xlabel("Score (threat probability)")
    ax.set_ylabel("Density")
    safe = lambda s: s.replace("-", "_").replace(" ", "_").replace("/", "_")
    ax.set_title(f"{source}/{subset} — α={alpha}, β={beta}")
    ax.legend(fontsize=5, loc="upper center")
    ax.set_xlim(-0.02, 1.02)
    ax.grid(alpha=0.15)
    fig.tight_layout()

    fname = f"histogram_{safe(source)}_{safe(subset)}_a{alpha}_b{beta}"
    save_figure(fig, output_dir / fname)
    plt.close(fig)


# =========================================================================
# Main
# =========================================================================

def run_e11(output_dir: Path) -> None:
    set_seed(SEED)
    root = get_project_root()

    all_main: List[Dict] = []
    all_comp: List[Dict] = []
    all_naive: List[Dict] = []

    # --- RL scores ---
    rl_path = root / "results" / "E0_score_dump" / "scores.parquet"
    if rl_path.exists():
        rl_df = pd.read_parquet(rl_path)
        print(f"[E11] RL scores: {len(rl_df)} rows")

        for regime in sorted(rl_df["regime"].unique()):
            sub = rl_df[rl_df["regime"] == regime].copy()
            print(f"\n[E11] RL/{regime}: {len(sub)} rows, "
                  f"benign={int((sub.y_true==0).sum())}, "
                  f"threat={int((sub.y_true==1).sum())}")

            m, c, n = analyze_one_subset(sub, "RL", regime)
            all_main.extend(m)
            all_comp.extend(c)
            all_naive.extend(n)

            # Figure for α=0.05, β=0.05
            plot_score_histogram_with_band(
                sub, "RL", regime, 0.05, 0.05, output_dir)

        # LLM pilot episodes (hardened only)
        hardened = rl_df[rl_df["regime"] == "hardened"].copy()
        if len(hardened) > 0:
            extract_pilot_episodes(hardened, output_dir)
    else:
        print(f"[E11] RL scores not found: {rl_path}")

    # --- E8 scores ---
    e8_path = root / "results" / "E8_classifiers" / "E8_scores.parquet"
    if e8_path.exists():
        e8_df = pd.read_parquet(e8_path)
        print(f"\n[E11] E8 scores: {len(e8_df)} rows")

        for model in sorted(e8_df["model"].unique()):
            for test_set in sorted(e8_df["test_set"].unique()):
                sub = e8_df[(e8_df["model"] == model) &
                            (e8_df["test_set"] == test_set)].copy()
                if len(sub) == 0:
                    continue
                subset_label = f"{model}/{test_set}"
                print(f"\n[E11] E8/{subset_label}: {len(sub)} rows, "
                      f"benign={int((sub.y_true==0).sum())}, "
                      f"threat={int((sub.y_true==1).sum())}")

                m, c, n = analyze_one_subset(sub, "E8", subset_label)
                all_main.extend(m)
                all_comp.extend(c)
                all_naive.extend(n)

                # Figure for α=0.05, β=0.05
                plot_score_histogram_with_band(
                    sub, "E8", subset_label, 0.05, 0.05, output_dir)
    else:
        print(f"[E11] E8 scores not found: {e8_path}")

    # --- Save tables ---
    if all_main:
        main_df = pd.DataFrame(all_main)
        save_table(main_df, output_dir / "deferral_band_table")
        print("\n" + "=" * 70)
        print("=== Deferral Band Table ===")
        print(main_df.to_string(index=False, float_format="%.4f"))

    if all_comp:
        comp_df = pd.DataFrame(all_comp)
        save_table(comp_df, output_dir / "band_composition")
        print("\n=== Band Composition ===")
        print(comp_df.to_string(index=False, float_format="%.4f"))

    if all_naive:
        naive_df = pd.DataFrame(all_naive)
        # Aggregate naive baselines (mean over permutations)
        agg = naive_df.groupby(
            ["source", "subset", "alpha", "beta", "naive_rule"],
            as_index=False,
        ).agg(FPR_mean=("FPR", "mean"), TPR_mean=("TPR", "mean"),
              n_band_mean=("n_band", "mean"))
        save_table(agg, output_dir / "naive_baselines")
        print("\n=== Naive Band Baselines (aggregated) ===")
        print(agg.to_string(index=False, float_format="%.4f"))

    print(f"\n[E11] Done. Results in {output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="E11 — Dual-Threshold Conformal Deferral Band Analysis"
    )
    parser.add_argument("--output-dir", default="results/E11_deferral_band")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = get_project_root()
    out = ensure_dir(root / args.output_dir)

    if args.dry_run:
        print("=== DRY RUN: E11 ===")
        print(f"  Output: {out}/")
        print(f"  α sweep: {ALPHA_VALUES}")
        print(f"  β sweep: {BETA_VALUES}")
        print(f"  Permutations: {N_PERM}")
        print(f"  Pilot config: α={PILOT_ALPHA}, β={PILOT_BETA}")
        sys.exit(0)

    run_e11(out)
