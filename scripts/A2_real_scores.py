#!/usr/bin/env python3
"""
A2 — Conformal Gate Analysis on Real Classifier Scores (E8 output).

Adapts the existing E2/E3/E4/E6 analysis logic to work on E8_scores.parquet
instead of RL episode logs. No analysis logic is changed — only the input
adapter differs.

For each (model, test_set) combination:
  - E2-equivalent: conformal vs validation_tuned vs platt, α sweep,
    10 permutation splits within the test set.
  - E3-equivalent: n_cal bootstrap sweep (cond_overshoot + uncond_overshoot).
  - E4-equivalent: score distributions, selection effect, ceiling report.
  - E6-equivalent: conditional vs unconditional FPR identity.
  - Summary comparison: RL-simulator vs real-data findings.
  - Seen/unseen kırılım: gate metrics broken down by whether the
    attack type was seen during training (from seen_in_train column).

Expected input:
    results/E8_classifiers/E8_scores.parquet

Expected output:
    results/A2_real_scores/
        e2_calibration_comparison.csv
        e3_sensitivity_table.csv
        e4_overlap_stats.csv
        e4_selection_effect.csv
        e4_ceiling_accumulation.csv
        e6_conditional_vs_unconditional.csv
        summary_comparison.csv
        histogram_{model}_{test_set}.pdf
        selection_effect_{model}_{test_set}.pdf

Run:
    python experiments/Q2_revision/A2_real_scores.py
"""

from __future__ import annotations

import argparse
import math
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (
    ALPHA_SWEEP,
    IEEE_DOUBLE_COL,
    IEEE_SINGLE_COL,
    METHOD_COLORS,
    METHOD_LABELS,
    apply_gate,
    compute_conformal_threshold,
    compute_metrics,
    ensure_dir,
    get_benign_escalated_scores,
    get_project_root,
    save_figure,
    save_table,
    set_seed,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    SKLEARN_OK = True
except ImportError:
    SKLEARN_OK = False

# =========================================================================
# Helpers (same as E4)
# =========================================================================

def wasserstein_1d(a, b):
    return float(sp_stats.wasserstein_distance(a, b))

def ks_distance(a, b):
    stat, _ = sp_stats.ks_2samp(a, b)
    return float(stat)

def overlap_coefficient(a, b, bins=100):
    lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
    edges = np.linspace(lo, hi, bins + 1)
    ha, _ = np.histogram(a, bins=edges, density=True)
    hb, _ = np.histogram(b, bins=edges, density=True)
    w = edges[1] - edges[0]
    return float(np.sum(np.minimum(ha, hb)) * w)


# =========================================================================
# Seen/unseen filter helper
# =========================================================================

def _apply_seen_filter(
    df: pd.DataFrame, seen_filter: str
) -> pd.DataFrame:
    """Filter dataframe by seen_in_train status.

    Args:
        seen_filter: 'all', 'seen_only', or 'unseen_only'.
    """
    if seen_filter == "all" or "seen_in_train" not in df.columns:
        return df
    elif seen_filter == "seen_only":
        return df[df["seen_in_train"] == True].copy()
    elif seen_filter == "unseen_only":
        return df[df["seen_in_train"] == False].copy()
    return df


# =========================================================================
# Permutation splits within a test set (index-based)
# =========================================================================

def index_permutation_splits(
    n: int, n_cal_frac: float = 0.5, n_perm: int = 10, rng_seed: int = 42,
):
    """Yield (cal_idx, test_idx) from permuted index splits."""
    rng = np.random.default_rng(rng_seed)
    indices = np.arange(n)
    n_cal = int(n * n_cal_frac)
    for _ in range(n_perm):
        perm = rng.permutation(indices)
        yield perm[:n_cal], perm[n_cal:]


# =========================================================================
# E2-equivalent: calibration baselines
# =========================================================================

def _threshold_conformal(be_scores, alpha):
    return compute_conformal_threshold(be_scores, alpha)

def _threshold_validation_tuned(be_scores, alpha):
    if len(be_scores) == 0:
        return 0.0
    return float(np.quantile(be_scores, 1 - alpha))

def _threshold_platt(be_scores, alpha, cal_conf, cal_y):
    if not SKLEARN_OK or len(be_scores) == 0:
        return _threshold_validation_tuned(be_scores, alpha)
    if len(np.unique(cal_y)) < 2:
        return _threshold_validation_tuned(be_scores, alpha)
    lr = LogisticRegression(max_iter=2000, solver="lbfgs")
    lr.fit(cal_conf.reshape(-1, 1), cal_y)
    proba = lr.predict_proba(be_scores.reshape(-1, 1))[:, 1]
    order = np.argsort(proba)
    sorted_raw = be_scores[order]
    n = len(sorted_raw)
    k = min(int(np.ceil((1 - alpha) * n)), n)
    return float(sorted_raw[max(k - 1, 0)])


def run_e2_equiv(
    df: pd.DataFrame, model: str, test_set: str, seen_filter: str = "all",
) -> List[Dict]:
    df = _apply_seen_filter(df, seen_filter)
    if len(df) == 0:
        return []

    rows = []
    for alpha in ALPHA_SWEEP:
        for method_name in ["conformal", "validation_tuned", "platt"]:
            perm_fpr, perm_tpr, perm_f1, perm_theta = [], [], [], []
            perm_n_cal = []
            n_infeasible = 0
            n_total = 0

            for cal_idx, test_idx in index_permutation_splits(len(df)):
                cal = df.iloc[cal_idx]
                test = df.iloc[test_idx]
                n_total += 1

                be_mask = (cal["y_true"] == 0) & (cal["base_action"] == "escalate")
                be_scores = cal.loc[be_mask, "terminal_confidence"].values
                n_cal_be = len(be_scores)

                if method_name == "conformal":
                    theta = _threshold_conformal(be_scores, alpha)
                elif method_name == "validation_tuned":
                    theta = _threshold_validation_tuned(be_scores, alpha)
                elif method_name == "platt":
                    theta = _threshold_platt(
                        be_scores, alpha,
                        cal["terminal_confidence"].values,
                        cal["y_true"].values)

                if np.isinf(theta) or np.isnan(theta):
                    n_infeasible += 1
                    continue

                final = apply_gate(
                    test["base_action"].values,
                    test["terminal_confidence"].values,
                    theta)
                m = compute_metrics(test["y_true"].values, final)
                perm_fpr.append(m["fpr"])
                perm_tpr.append(m["tpr"])
                perm_f1.append(m["f1"])
                perm_theta.append(theta)
                perm_n_cal.append(n_cal_be)

            n_feasible = len(perm_fpr)
            base = {
                "model": model, "test_set": test_set,
                "seen_filter": seen_filter,
                "alpha": alpha, "method": method_name,
            }
            if n_feasible == 0:
                status = "INFEASIBLE" if n_infeasible > 0 else "NO_DATA"
                rows.append({**base,
                    "FPR_mean": np.nan, "TPR_mean": np.nan, "F1_mean": np.nan,
                    "FPR_std": np.nan, "TPR_std": np.nan, "F1_std": np.nan,
                    "theta_mean": np.nan,
                    "status": status, "n_feasible": 0,
                    "n_infeasible": n_infeasible,
                    "n_cal_be_mean": np.nan, "guarantee_holds": np.nan,
                })
            else:
                status = "OK" if n_feasible >= 10 else f"OK†({n_feasible})"
                rows.append({**base,
                    "FPR_mean": np.mean(perm_fpr),
                    "TPR_mean": np.mean(perm_tpr),
                    "F1_mean": np.mean(perm_f1),
                    "FPR_std": np.std(perm_fpr),
                    "TPR_std": np.std(perm_tpr),
                    "F1_std": np.std(perm_f1),
                    "theta_mean": np.mean(perm_theta),
                    "status": status, "n_feasible": n_feasible,
                    "n_infeasible": n_infeasible,
                    "n_cal_be_mean": np.mean(perm_n_cal),
                    "guarantee_holds": np.mean(np.array(perm_fpr) <= alpha),
                })
    return rows


# =========================================================================
# E3-equivalent: calibration-size sensitivity (with cond_overshoot)
# =========================================================================

N_CAL_SWEEP = [25, 50, 100, 250, 500]
B_BOOTSTRAP = 500

def run_e3_equiv(
    df: pd.DataFrame, model: str, test_set: str, seen_filter: str = "all",
) -> List[Dict]:
    df = _apply_seen_filter(df, seen_filter)
    if len(df) == 0:
        return []

    rows = []
    rng = np.random.default_rng(42)

    n = len(df)
    cal = df.iloc[:n // 2]
    test = df.iloc[n // 2:]

    be_mask = (cal["y_true"] == 0) & (cal["base_action"] == "escalate")
    be_pool = cal.loc[be_mask, "terminal_confidence"].values

    if len(be_pool) < N_CAL_SWEEP[0]:
        return rows

    # Pre-compute test benign-escalated for conditional metric
    test_be_mask = ((test["y_true"].values == 0) &
                    (test["base_action"].values == "escalate"))
    test_be_conf = test.loc[test_be_mask, "terminal_confidence"].values

    for n_cal in N_CAL_SWEEP:
        if n_cal > len(be_pool):
            continue
        for alpha in ALPHA_SWEEP:
            for method_name, method_fn in [
                ("conformal", _threshold_conformal),
                ("validation_tuned", _threshold_validation_tuned),
            ]:
                boot_fprs, boot_cond_fprs, boot_thetas = [], [], []
                for _ in range(B_BOOTSTRAP):
                    idx = rng.choice(len(be_pool), size=n_cal, replace=True)
                    be_sub = be_pool[idx]
                    theta = method_fn(be_sub, alpha)
                    if np.isinf(theta) or np.isnan(theta):
                        continue
                    final = apply_gate(
                        test["base_action"].values,
                        test["terminal_confidence"].values,
                        theta)
                    m = compute_metrics(test["y_true"].values, final)
                    boot_fprs.append(m["fpr"])
                    boot_thetas.append(theta)

                    # Conditional pass-rate
                    if len(test_be_conf) > 0:
                        cond = float((test_be_conf > theta).mean())
                    else:
                        cond = 0.0
                    boot_cond_fprs.append(cond)

                if not boot_fprs:
                    continue
                fpr_arr = np.array(boot_fprs)
                cond_arr = np.array(boot_cond_fprs)
                theta_arr = np.array(boot_thetas)
                rows.append({
                    "model": model, "test_set": test_set,
                    "seen_filter": seen_filter,
                    "n_cal": n_cal, "alpha": alpha, "method": method_name,
                    "mean_FPR": fpr_arr.mean(), "std_FPR": fpr_arr.std(),
                    "cond_overshoot": (cond_arr > alpha).mean(),
                    "uncond_overshoot": (fpr_arr > alpha).mean(),
                    "theta_mean": theta_arr.mean(), "theta_std": theta_arr.std(),
                })
    return rows


# =========================================================================
# E4-equivalent: score distributions
# =========================================================================

def run_e4_equiv(
    df: pd.DataFrame, model: str, test_set: str, output_dir: Path,
    seen_filter: str = "all",
) -> Tuple[List[Dict], List[Dict], List[Dict]]:

    df = _apply_seen_filter(df, seen_filter)
    if len(df) == 0:
        return [], [], []

    benign = df[df["y_true"] == 0]["terminal_confidence"].values
    threat = df[df["y_true"] == 1]["terminal_confidence"].values
    benign_esc = df[(df["y_true"] == 0) &
                    (df["base_action"] == "escalate")]["terminal_confidence"].values

    base = {"model": model, "test_set": test_set, "seen_filter": seen_filter}

    # Overlap stats
    ov_rows = []
    if len(benign) >= 2 and len(threat) >= 2:
        ov_rows.append({**base,
            "overlap_coeff": overlap_coefficient(benign, threat),
            "KS_benign_vs_threat": ks_distance(benign, threat),
            "W1_benign_vs_threat": wasserstein_1d(benign, threat),
            "benign_mean": benign.mean(), "benign_std": benign.std(),
            "threat_mean": threat.mean(), "threat_std": threat.std(),
            "n_benign": len(benign), "n_threat": len(threat),
        })

    # Selection effect
    sel_rows = []
    row = {**base,
        "n_benign_all": len(benign), "n_benign_escalated": len(benign_esc),
        "n_threat": len(threat),
    }
    if len(benign_esc) >= 2 and len(threat) >= 2:
        row["overlap_be_vs_threat"] = overlap_coefficient(benign_esc, threat)
        row["KS_be_vs_threat"] = ks_distance(benign_esc, threat)
        row["W1_be_vs_threat"] = wasserstein_1d(benign_esc, threat)
        row["benign_esc_mean"] = benign_esc.mean()
        row["benign_esc_std"] = benign_esc.std()
    sel_rows.append(row)

    # Ceiling accumulation
    ceil_rows = []
    for subset_name, vals in [
        ("benign", benign), ("threat", threat), ("benign_escalated", benign_esc)
    ]:
        if len(vals) == 0:
            continue
        ceil_rows.append({**base, "subset": subset_name,
            "n": len(vals),
            "frac_eq_098": (vals == 0.98).sum() / len(vals),
            "frac_eq_002": (vals == 0.02).sum() / len(vals),
            "frac_ge_095": (vals >= 0.95).sum() / len(vals),
            "frac_le_005": (vals <= 0.05).sum() / len(vals),
            "mean": vals.mean(), "std": vals.std(),
        })

    # Figures (only for seen_filter == "all")
    if seen_filter == "all":
        sfx = f"_{seen_filter}" if seen_filter != "all" else ""
        safe = lambda s: s.replace("-", "_").replace(" ", "_")
        if len(benign) > 0 and len(threat) > 0:
            fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL, 2.5))
            bins = np.linspace(0, 1, 41)
            ax.hist(benign, bins=bins, density=True, alpha=0.5,
                    color="#0072B2", label=f"Benign (n={len(benign)})")
            if len(benign_esc) >= 5:
                ax.hist(benign_esc, bins=bins, density=True, alpha=0.6,
                        color="#E69F00", label=f"Benign-esc (n={len(benign_esc)})")
            ax.hist(threat, bins=bins, density=True, alpha=0.5,
                    color="#D55E00", label=f"Threat (n={len(threat)})")
            ax.set_xlabel("Score (threat probability)")
            ax.set_ylabel("Density")
            ax.set_title(f"{model} → {test_set}")
            ax.legend(fontsize=5)
            ax.grid(alpha=0.2)
            fig.tight_layout()
            save_figure(fig, output_dir / f"histogram_{model}_{safe(test_set)}{sfx}")
            plt.close(fig)

        if len(benign_esc) >= 5 and len(benign) > 0 and len(threat) > 0:
            fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL, 3.0))
            bins = np.linspace(0, 1, 41)
            ax.hist(benign, bins=bins, density=True, alpha=0.4,
                    color="#0072B2", label=f"Benign-all (n={len(benign)})")
            ax.hist(benign_esc, bins=bins, density=True, alpha=0.6,
                    color="#E69F00", label=f"Benign-escalated (n={len(benign_esc)})")
            ax.hist(threat, bins=bins, density=True, alpha=0.4,
                    color="#D55E00", label=f"Threat (n={len(threat)})")
            ax.set_xlabel("Score")
            ax.set_ylabel("Density")
            ax.set_title(f"{model} → {test_set} — Selection Effect")
            ax.legend(fontsize=5)
            fig.tight_layout()
            save_figure(fig, output_dir / f"selection_effect_{model}_{safe(test_set)}{sfx}")
            plt.close(fig)

    return ov_rows, sel_rows, ceil_rows


# =========================================================================
# E6-equivalent: conditional vs unconditional FPR
# =========================================================================

def run_e6_equiv(
    df: pd.DataFrame, model: str, test_set: str, seen_filter: str = "all",
) -> List[Dict]:
    df = _apply_seen_filter(df, seen_filter)
    if len(df) == 0:
        return []

    rows = []
    for alpha in ALPHA_SWEEP:
        perm_cond, perm_uncond, perm_base_esc, perm_predicted = [], [], [], []

        for cal_idx, test_idx in index_permutation_splits(len(df)):
            cal = df.iloc[cal_idx]
            test = df.iloc[test_idx]

            be_scores = cal.loc[
                (cal["y_true"] == 0) & (cal["base_action"] == "escalate"),
                "terminal_confidence"].values
            theta_hat = compute_conformal_threshold(be_scores, alpha)

            final = apply_gate(
                test["base_action"].values,
                test["terminal_confidence"].values,
                theta_hat)

            benign_mask = test["y_true"].values == 0
            benign_final = final[benign_mask]
            benign_base = test["base_action"].values[benign_mask]
            n_benign = benign_mask.sum()
            if n_benign == 0:
                continue

            uncond = (benign_final == "escalate").sum() / n_benign
            base_esc_rate = (benign_base == "escalate").sum() / n_benign
            be_mask = benign_base == "escalate"
            n_be = be_mask.sum()
            cond = ((benign_final[be_mask] == "escalate").sum() / n_be
                    if n_be > 0 else 0.0)
            predicted = alpha * base_esc_rate

            perm_cond.append(cond)
            perm_uncond.append(uncond)
            perm_base_esc.append(base_esc_rate)
            perm_predicted.append(predicted)

        if not perm_cond:
            continue
        rows.append({
            "model": model, "test_set": test_set,
            "seen_filter": seen_filter,
            "alpha": alpha,
            "cond_FPR_mean": np.mean(perm_cond),
            "uncond_FPR_mean": np.mean(perm_uncond),
            "base_esc_rate_mean": np.mean(perm_base_esc),
            "predicted_uncond_mean": np.mean(perm_predicted),
            "ratio_uncond_to_predicted": (
                np.mean(perm_uncond) / max(np.mean(perm_predicted), 1e-12)),
        })
    return rows


# =========================================================================
# Main
# =========================================================================

SEEN_FILTERS = ["all", "seen_only", "unseen_only"]

def run_a2(scores_path: str, output_dir: Path) -> None:
    set_seed(42)
    df_all = pd.read_parquet(scores_path)
    print(f"[A2] Loaded {len(df_all)} rows from {scores_path}")
    print(f"  Columns: {list(df_all.columns)}")
    print(f"  Models: {sorted(df_all['model'].unique())}")
    print(f"  Test sets: {sorted(df_all['test_set'].unique())}")

    has_seen = "seen_in_train" in df_all.columns
    if has_seen:
        print(f"  seen_in_train distribution: "
              f"{df_all['seen_in_train'].value_counts().to_dict()}")
    else:
        print("  NOTE: seen_in_train column not found — "
              "skipping seen/unseen kırılım")

    filters = SEEN_FILTERS if has_seen else ["all"]

    all_e2, all_e3, all_e6 = [], [], []
    all_ov, all_sel, all_ceil = [], [], []

    for model in sorted(df_all["model"].unique()):
        for test_set in sorted(df_all["test_set"].unique()):
            sub = df_all[(df_all["model"] == model) &
                         (df_all["test_set"] == test_set)].copy()
            if len(sub) == 0:
                continue
            n_be = ((sub["y_true"] == 0) &
                    (sub["base_action"] == "escalate")).sum()
            print(f"\n[A2] {model} → {test_set}: {len(sub)} rows, "
                  f"threat={sub['y_true'].sum()}, benign-esc={n_be}")

            for sf in filters:
                sf_sub = _apply_seen_filter(sub, sf)
                if len(sf_sub) == 0:
                    print(f"  [{sf}] empty, skipping")
                    continue
                if sf != "all":
                    print(f"  [{sf}] {len(sf_sub)} rows")

                # E2
                all_e2.extend(run_e2_equiv(sub, model, test_set, sf))

                # E3
                all_e3.extend(run_e3_equiv(sub, model, test_set, sf))

                # E4 (figures only for "all")
                ov, sel, ceil_r = run_e4_equiv(
                    sub, model, test_set, output_dir, sf)
                all_ov.extend(ov)
                all_sel.extend(sel)
                all_ceil.extend(ceil_r)

                # E6
                all_e6.extend(run_e6_equiv(sub, model, test_set, sf))

    # Save all tables
    if all_e2:
        e2_df = pd.DataFrame(all_e2)
        save_table(e2_df, output_dir / "e2_calibration_comparison")
        print("\n=== A2/E2 — Calibration Baselines (sample) ===")
        print(e2_df[e2_df["seen_filter"] == "all"].head(20).to_string(
            index=False, float_format="%.4f"))

    if all_e3:
        e3_df = pd.DataFrame(all_e3)
        save_table(e3_df, output_dir / "e3_sensitivity_table")
        print("\n=== A2/E3 — Sensitivity (sample) ===")
        print(e3_df[e3_df["seen_filter"] == "all"].head(20).to_string(
            index=False, float_format="%.4f"))

    if all_ov:
        ov_df = pd.DataFrame(all_ov)
        save_table(ov_df, output_dir / "e4_overlap_stats")

    if all_sel:
        sel_df = pd.DataFrame(all_sel)
        save_table(sel_df, output_dir / "e4_selection_effect")

    if all_ceil:
        ceil_df = pd.DataFrame(all_ceil)
        save_table(ceil_df, output_dir / "e4_ceiling_accumulation")

    if all_e6:
        e6_df = pd.DataFrame(all_e6)
        save_table(e6_df, output_dir / "e6_conditional_vs_unconditional")
        print("\n=== A2/E6 — Conditional FPR (sample) ===")
        print(e6_df[e6_df["seen_filter"] == "all"].head(20).to_string(
            index=False, float_format="%.4f"))

    # Summary comparison
    rl_scores_path = get_project_root() / "results" / "E0_score_dump" / "scores.parquet"
    if rl_scores_path.exists() and all_e2:
        _build_summary(pd.DataFrame(all_e2), rl_scores_path, output_dir)


def _build_summary(
    real_e2: pd.DataFrame, rl_scores_path: Path, output_dir: Path
) -> None:
    """Build RL vs real-data summary comparison table."""
    rl_e2_path = (get_project_root() / "results" / "E2_baselines"
                  / "calibration_comparison.csv")
    if not rl_e2_path.exists():
        print("[A2] RL E2 results not found, skipping summary.")
        return

    rl_e2 = pd.read_csv(rl_e2_path)
    rows = []
    alpha = 0.05

    for regime in (rl_e2["regime"].unique()
                   if "regime" in rl_e2.columns else []):
        rl_conf = rl_e2[(rl_e2["method"] == "conformal") &
                        (rl_e2["regime"] == regime) &
                        (rl_e2["alpha"] == alpha)]
        for _, r in rl_conf.iterrows():
            rows.append({
                "source": f"RL-{regime}",
                "context": r.get("dataset", "all"),
                "alpha": alpha,
                "conformal_FPR": r.get("FPR_mean", np.nan),
                "conformal_TPR": r.get("TPR_mean", np.nan),
                "status": r.get("status", ""),
                "n_infeasible": r.get("n_infeasible", 0),
            })

    real_conf = real_e2[(real_e2["method"] == "conformal") &
                        (real_e2["alpha"] == alpha) &
                        (real_e2["seen_filter"] == "all")]
    for _, r in real_conf.iterrows():
        rows.append({
            "source": f"Real-{r['model']}",
            "context": r["test_set"],
            "alpha": alpha,
            "conformal_FPR": r["FPR_mean"],
            "conformal_TPR": r["TPR_mean"],
            "status": r["status"],
            "n_infeasible": r.get("n_infeasible", 0),
        })

    if rows:
        summary_df = pd.DataFrame(rows)
        save_table(summary_df, output_dir / "summary_comparison")
        print("\n=== RL vs Real — Summary ===")
        print(summary_df.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="A2 — Conformal Gate on Real Classifier Scores"
    )
    parser.add_argument("--scores", default=None,
                        help="Path to E8_scores.parquet")
    parser.add_argument("--output-dir", default="results/A2_real_scores")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = get_project_root()
    out = ensure_dir(root / args.output_dir)
    scores = args.scores or str(root / "results/E8_classifiers/E8_scores.parquet")

    if args.dry_run:
        print("=== DRY RUN: A2 ===")
        print(f"  Input:  {scores}")
        print(f"  Output: {out}/")
        sys.exit(0)

    run_a2(scores, out)
    print(f"\n[A2] Done. Results in {out}/")
