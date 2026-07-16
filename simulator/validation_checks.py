#!/usr/bin/env python3
"""
validation_checks.py — §4.1 Oracle-Leakage Validation (three checks).

Reads a scored episode dump (scores.parquet or CSV) and runs:

  Check (i)   Label-conditional monotonicity:
              E[conf | threat] > E[conf | benign], per (regime, dataset).

  Check (ii)  Stochastic non-determinism:
              Neither class has 100% mass at the ceiling/floor. Reports
              frac_eq_098 (threat ceiling) and frac_eq_002 (benign floor).
              A deterministic oracle would have frac == 1.0 for at least
              one class.

  Check (iii) Separability upper bound / overlap > 0:
              The histogram overlap between benign and threat is strictly
              positive. Perfect separation (overlap ≈ 0) would indicate
              that confidence is a proxy label, not a noisy signal.

Outputs:
    Table 2 format (terminal_conf_table.csv):
        regime, dataset, n_benign, n_threat,
        benign_mean, benign_std, threat_mean, threat_std,
        ceiling_mass_threat (frac ≥ 0.95), floor_mass_benign (frac ≤ 0.05),
        overlap_coeff, check_i_pass, check_ii_pass, check_iii_pass

    validation_results.txt — human-readable summary

Usage:
    python release/simulator/validation_checks.py \\
        --scores results/E0_score_dump/scores.parquet \\
        --output-dir results/validation_checks
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sp_stats


# =========================================================================
# Helpers (self-contained, no imports from utils.py)
# =========================================================================

def overlap_coefficient(a: np.ndarray, b: np.ndarray, bins: int = 100) -> float:
    """Histogram-based overlap coefficient."""
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    lo = min(a.min(), b.min())
    hi = max(a.max(), b.max())
    edges = np.linspace(lo, hi, bins + 1)
    ha, _ = np.histogram(a, bins=edges, density=True)
    hb, _ = np.histogram(b, bins=edges, density=True)
    width = edges[1] - edges[0]
    return float(np.sum(np.minimum(ha, hb)) * width)


# =========================================================================
# Main
# =========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="§4.1 Oracle-Leakage Validation — three checks"
    )
    parser.add_argument("--scores", required=True,
                        help="Path to scored episode dump (.parquet or .csv)")
    parser.add_argument("--output-dir", default="results/validation_checks",
                        help="Output directory")
    args = parser.parse_args()

    scores_path = Path(args.scores)
    if not scores_path.exists():
        print(f"FATAL: {scores_path} not found"); sys.exit(1)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Load scores
    if scores_path.suffix == ".parquet":
        df = pd.read_parquet(scores_path)
    else:
        df = pd.read_csv(scores_path)

    required = {"terminal_confidence", "y_true", "regime", "dataset"}
    if not required.issubset(df.columns):
        missing = required - set(df.columns)
        print(f"FATAL: missing columns: {missing}"); sys.exit(1)

    print(f"Loaded {len(df)} episodes from {scores_path}")
    print(f"Regimes: {sorted(df['regime'].unique())}")
    print(f"Datasets: {sorted(df['dataset'].unique())}")
    print()

    # =====================================================================
    # Run checks per (regime, dataset)
    # =====================================================================
    rows = []
    summary_lines = []
    all_pass = True

    for regime in sorted(df["regime"].unique()):
        for dataset in sorted(df["dataset"].unique()):
            sub = df[(df["regime"] == regime) & (df["dataset"] == dataset)]
            if len(sub) < 10:
                continue

            benign = sub[sub["y_true"] == 0]["terminal_confidence"].values
            threat = sub[sub["y_true"] == 1]["terminal_confidence"].values

            if len(benign) < 2 or len(threat) < 2:
                continue

            b_mean, b_std = benign.mean(), benign.std()
            t_mean, t_std = threat.mean(), threat.std()

            # Ceiling / floor mass
            ceil_threat = (threat >= 0.95).sum() / len(threat)
            floor_benign = (benign <= 0.05).sum() / len(benign)
            frac_eq_098_threat = (threat == 0.98).sum() / len(threat)
            frac_eq_002_benign = (benign == 0.02).sum() / len(benign)

            # Overlap
            ovl = overlap_coefficient(benign, threat)

            # ─── Check (i): label-conditional monotonicity ───
            check_i = t_mean > b_mean

            # ─── Check (ii): stochastic, not deterministic ───
            # Neither class has ALL mass at ceiling/floor
            check_ii = (frac_eq_098_threat < 1.0) and (frac_eq_002_benign < 1.0)

            # ─── Check (iii): separability < 1 (overlap > 0) ───
            check_iii = ovl > 0.01  # non-trivial overlap

            row = {
                "regime": regime,
                "dataset": dataset,
                "n_benign": len(benign),
                "n_threat": len(threat),
                "benign_mean": round(b_mean, 4),
                "benign_std": round(b_std, 4),
                "threat_mean": round(t_mean, 4),
                "threat_std": round(t_std, 4),
                "ceiling_mass_threat": round(ceil_threat, 4),
                "floor_mass_benign": round(floor_benign, 4),
                "frac_eq_098_threat": round(frac_eq_098_threat, 4),
                "frac_eq_002_benign": round(frac_eq_002_benign, 4),
                "overlap_coeff": round(ovl, 4),
                "check_i_pass": check_i,
                "check_ii_pass": check_ii,
                "check_iii_pass": check_iii,
            }
            rows.append(row)

            cell_pass = check_i and check_ii and check_iii
            if not cell_pass:
                all_pass = False

            marker = "✓" if cell_pass else "✗"
            line = (f"  {marker} {regime}/{dataset}: "
                    f"threat μ={t_mean:.3f}±{t_std:.3f}, "
                    f"benign μ={b_mean:.3f}±{b_std:.3f}, "
                    f"ceiling={ceil_threat:.1%}, "
                    f"overlap={ovl:.3f}, "
                    f"checks=({check_i},{check_ii},{check_iii})")
            print(line)
            summary_lines.append(line)

    # Save table
    result_df = pd.DataFrame(rows)
    csv_path = out / "terminal_conf_table.csv"
    result_df.to_csv(csv_path, index=False)
    print(f"\n✓ Saved: {csv_path}")

    # Save summary
    txt_path = out / "validation_results.txt"
    with open(txt_path, "w") as f:
        f.write("§4.1 Oracle-Leakage Validation Results\n")
        f.write("=" * 50 + "\n\n")
        f.write("Check (i):   E[conf|threat] > E[conf|benign]\n")
        f.write("Check (ii):  No deterministic ceiling/floor saturation\n")
        f.write("Check (iii): Overlap > 0 (imperfect separation)\n\n")
        for line in summary_lines:
            f.write(line + "\n")
        f.write(f"\nOverall: {'ALL PASS' if all_pass else 'SOME FAILED'}\n")
    print(f"✓ Saved: {txt_path}")

    # Final verdict
    if all_pass:
        print("\n✓ ALL THREE CHECKS PASS for every (regime, dataset) cell.")
    else:
        print("\n✗ SOME CHECKS FAILED — see details above.")


if __name__ == "__main__":
    main()
