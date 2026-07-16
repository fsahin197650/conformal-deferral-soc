#!/usr/bin/env python3
"""
make_table5.py — Generate Table 5 (Calibration Reliability) from existing results.

No experiment re-running. Reads only from:
    results/E3_sensitivity/sensitivity_table.csv       (RL)
    results/A2_real_scores/e3_sensitivity_table.csv     (Real-data)

Outputs → results/paper_tables/
    Table5_calibration_reliability.csv
    Table5_calibration_reliability.txt
    Table5_provenance.txt

Run:
    python experiments/Q2_revision/make_table5.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ensure_dir, get_project_root, set_seed

ROOT = get_project_root()


def main() -> None:
    set_seed(42)
    out_dir = ensure_dir(ROOT / "results" / "paper_tables")

    # --- Source paths ---
    e3_path = ROOT / "results/E3_sensitivity/sensitivity_table.csv"
    a2e3_path = ROOT / "results/A2_real_scores/e3_sensitivity_table.csv"

    for p in [e3_path, a2e3_path]:
        if not p.exists():
            print(f"✗ MISSING: {p}")
            sys.exit(1)

    e3 = pd.read_csv(e3_path)
    a2e3 = pd.read_csv(a2e3_path)

    rows = []
    provenance = []

    # =================================================================
    # (a) Real-data / LR-holdout
    #     n_cal ∈ {25, 100}, α ∈ {0.01, 0.05}
    #     methods: conformal, validation_tuned, platt
    # =================================================================
    lr = a2e3[(a2e3["model"] == "logistic_regression") &
              (a2e3["test_set"] == "CIC-IDS2017-holdout") &
              (a2e3["seen_filter"] == "all")]

    a2_methods_available = sorted(lr["method"].unique())
    print(f"[Table5] A2 LR-holdout methods available: {a2_methods_available}")

    for n_cal in [25, 100]:
        for alpha in [0.01, 0.05]:
            for method in ["conformal", "validation_tuned", "platt"]:
                r = lr[(lr["n_cal"] == n_cal) &
                       (lr["alpha"] == alpha) &
                       (lr["method"] == method)]
                if len(r) > 0:
                    r = r.iloc[0]
                    rows.append({
                        "Evidence line": "Real-data",
                        "Context": "LR / CIC-2017 (in-dist)",
                        "n_cal": n_cal,
                        "α": alpha,
                        "Method": method,
                        "cond_overshoot": f"{r['cond_overshoot']:.3f}",
                        "θ std": f"{r['theta_std']:.4f}",
                    })
                    provenance.append(
                        f"Real-data / LR / n_cal={n_cal} / α={alpha} / {method}: "
                        f"from {a2e3_path.relative_to(ROOT)}"
                    )
                else:
                    # Method not available in A2
                    rows.append({
                        "Evidence line": "Real-data",
                        "Context": "LR / CIC-2017 (in-dist)",
                        "n_cal": n_cal,
                        "α": alpha,
                        "Method": method,
                        "cond_overshoot": "—",
                        "θ std": "—",
                    })
                    reason = ("not run in A2 (Platt evaluated on RL data only)"
                              if method == "platt"
                              else "n_cal too small for conformal at this α")
                    provenance.append(
                        f"Real-data / LR / n_cal={n_cal} / α={alpha} / {method}: "
                        f"MISSING — {reason}"
                    )

    # =================================================================
    # (b) RL / hardened-CIC
    #     n_cal=25, α ∈ {0.05, 0.10}
    #     methods: conformal, validation_tuned, platt
    # =================================================================
    rl_h = e3[(e3["regime"] == "hardened") &
              (e3["dataset"] == "CIC-IDS2018") &
              (e3["n_cal"] == 25)]

    rl_methods_available = sorted(rl_h["method"].unique())
    print(f"[Table5] E3 RL hardened-CIC n_cal=25 methods available: {rl_methods_available}")

    for alpha in [0.05, 0.10]:
        for method in ["conformal", "validation_tuned", "platt"]:
            r = rl_h[(rl_h["alpha"] == alpha) & (rl_h["method"] == method)]
            if len(r) > 0:
                r = r.iloc[0]
                rows.append({
                    "Evidence line": "RL",
                    "Context": "PPO / hardened–CIC",
                    "n_cal": 25,
                    "α": alpha,
                    "Method": method,
                    "cond_overshoot": f"{r['cond_overshoot']:.3f}",
                    "θ std": f"{r['theta_std']:.4f}",
                })
                provenance.append(
                    f"RL / hardened-CIC / n_cal=25 / α={alpha} / {method}: "
                    f"from {e3_path.relative_to(ROOT)}"
                )
            else:
                rows.append({
                    "Evidence line": "RL",
                    "Context": "PPO / hardened–CIC",
                    "n_cal": 25,
                    "α": alpha,
                    "Method": method,
                    "cond_overshoot": "—",
                    "θ std": "—",
                })
                provenance.append(
                    f"RL / hardened-CIC / n_cal=25 / α={alpha} / {method}: MISSING"
                )

    df = pd.DataFrame(rows)

    # =================================================================
    # Validation: Real n=25/α=0.05: conformal≈0.21, val_tuned≈0.68
    # =================================================================
    v_conf = df[(df["Evidence line"] == "Real-data") &
                (df["n_cal"] == 25) &
                (df["α"] == 0.05) &
                (df["Method"] == "conformal")]
    v_vt = df[(df["Evidence line"] == "Real-data") &
              (df["n_cal"] == 25) &
              (df["α"] == 0.05) &
              (df["Method"] == "validation_tuned")]

    if len(v_conf) > 0 and v_conf.iloc[0]["cond_overshoot"] != "—":
        co_conf = float(v_conf.iloc[0]["cond_overshoot"])
        ok_conf = abs(co_conf - 0.21) < 0.01
        print(f"\n[VALIDATION] Real n=25/α=0.05 conformal: {co_conf:.3f} "
              f"(expect ≈0.21) → {'✓' if ok_conf else '✗'}")
    if len(v_vt) > 0 and v_vt.iloc[0]["cond_overshoot"] != "—":
        co_vt = float(v_vt.iloc[0]["cond_overshoot"])
        ok_vt = abs(co_vt - 0.68) < 0.01
        print(f"[VALIDATION] Real n=25/α=0.05 val_tuned: {co_vt:.3f} "
              f"(expect ≈0.68) → {'✓' if ok_vt else '✗'}")

    # =================================================================
    # Output
    # =================================================================

    # CSV
    csv_path = out_dir / "Table5_calibration_reliability.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n  ✓ {csv_path.name}")

    # Plain text
    txt_path = out_dir / "Table5_calibration_reliability.txt"
    cols = list(df.columns)
    widths = {c: max(len(c), df[c].astype(str).str.len().max()) for c in cols}
    header = " | ".join(c.ljust(widths[c]) for c in cols)
    sep = "-+-".join("-" * widths[c] for c in cols)
    lines = [header, sep]
    for _, row in df.iterrows():
        lines.append(" | ".join(str(row[c]).ljust(widths[c]) for c in cols))
    txt_content = "\n".join(lines)
    txt_path.write_text(txt_content)
    print(f"  ✓ {txt_path.name}")

    # Provenance
    prov_path = out_dir / "Table5_provenance.txt"
    prov_lines = ["Table 5 — Provenance Audit", "=" * 60, ""]
    for i, (row_dict, prov) in enumerate(zip(rows, provenance), 1):
        prov_lines.append(
            f"Row {i}: {row_dict['Evidence line']} / "
            f"{row_dict['Context']} / n={row_dict['n_cal']} / "
            f"α={row_dict['α']} / {row_dict['Method']}"
        )
        prov_lines.append(f"  Source: {prov}")
        prov_lines.append("")
    prov_path.write_text("\n".join(prov_lines))
    print(f"  ✓ {prov_path.name}")

    # Console
    print(f"\n{'='*110}")
    print(txt_content)
    print(f"{'='*110}")
    print(f"\nSource files:")
    print(f"  {e3_path}")
    print(f"  {a2e3_path}")


if __name__ == "__main__":
    main()
