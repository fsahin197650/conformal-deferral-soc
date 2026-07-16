#!/usr/bin/env python3
"""
make_table7.py — Generate Table 7 (Deferral Band Summary, Real-Data, α=β=0.01).

No experiment re-running. Reads only from:
    results/E11_deferral_band/deferral_band_table.csv

Outputs → results/paper_tables/
    Table7_deferral_band.csv
    Table7_deferral_band.txt
    Table7_provenance.txt

Run:
    python experiments/Q2_revision/make_table7.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ensure_dir, get_project_root, set_seed

ROOT = get_project_root()

MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "mlp": "MLP",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}
MODEL_ORDER = ["logistic_regression", "mlp", "random_forest", "xgboost"]
CONTEXT_MAP = {
    "CIC-IDS2017-holdout": "in-dist",
    "CIC-IDS2018-cross": "cross",
}
CONTEXT_ORDER = ["CIC-IDS2017-holdout", "CIC-IDS2018-cross"]


def main() -> None:
    set_seed(42)
    out_dir = ensure_dir(ROOT / "results" / "paper_tables")

    e11_path = ROOT / "results/E11_deferral_band/deferral_band_table.csv"
    if not e11_path.exists():
        print(f"✗ MISSING: {e11_path}")
        sys.exit(1)

    e11 = pd.read_csv(e11_path)
    e8 = e11[(e11["source"] == "E8") & (e11["alpha"] == 0.01) & (e11["beta"] == 0.01)]
    print(f"[Table7] E8 α=β=0.01 rows: {len(e8)}")

    rows = []
    for model in MODEL_ORDER:
        for ctx in CONTEXT_ORDER:
            subset = f"{model}/{ctx}"
            r = e8[e8["subset"] == subset]
            if len(r) == 0:
                print(f"  ✗ Missing: {subset}")
                continue
            r = r.iloc[0]

            neg_band = r["negative_band_rate"]
            pct_band = r["pct_band"] * 100

            # Format deferred %: if band is empty (two-zone), note it
            if neg_band >= 1.0 or pct_band < 0.05:
                deferred_str = "0.0 (two-zone)"
            else:
                deferred_str = f"{pct_band:.1f}"

            rows.append({
                "Model": MODEL_LABELS[model],
                "Context": CONTEXT_MAP[ctx],
                "Auto-esc %": f"{r['pct_auto_esc'] * 100:.1f}",
                "Auto-close %": f"{r['pct_auto_cls'] * 100:.1f}",
                "Deferred %": deferred_str,
                "α̂": f"{r['realized_alpha_mean']:.4f}",
                "β̂": f"{r['realized_beta_mean']:.4f}",
            })

    df = pd.DataFrame(rows)

    # =====================================================================
    # Validation
    # =====================================================================
    lr_id = df[(df["Model"] == "Logistic Regression") & (df["Context"] == "in-dist")]
    rf_cr = df[(df["Model"] == "Random Forest") & (df["Context"] == "cross")]

    if len(lr_id) > 0:
        val = lr_id.iloc[0]["Deferred %"]
        val_f = float(val) if val != "0.0 (two-zone)" else 0.0
        ok = abs(val_f - 24) < 2
        print(f"\n[VALIDATION] LR in-dist deferred: {val} (expect ≈24) → "
              f"{'✓' if ok else '✗'}")

    if len(rf_cr) > 0:
        val = rf_cr.iloc[0]["Deferred %"]
        val_f = float(val) if val != "0.0 (two-zone)" else 0.0
        ok = abs(val_f - 99) < 2
        print(f"[VALIDATION] RF cross deferred: {val} (expect ≈99) → "
              f"{'✓' if ok else '✗'}")

    # Cross-check with Fig5 expectations
    print("\n[Fig5 cross-check]")
    for _, r in df.iterrows():
        print(f"  {r['Model']:20s} {r['Context']:7s}  deferred={r['Deferred %']}")

    # =====================================================================
    # Output
    # =====================================================================

    # CSV
    csv_path = out_dir / "Table7_deferral_band.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n  ✓ {csv_path.name}")

    # Plain text
    txt_path = out_dir / "Table7_deferral_band.txt"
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
    prov_path = out_dir / "Table7_provenance.txt"
    prov_lines = [
        "Table 7 — Provenance Audit",
        "=" * 60,
        "",
        f"Source: {e11_path}",
        f"Filter: source='E8', alpha=0.01, beta=0.01",
        "",
        "All values are 10-permutation means from E11 analysis.",
        "Auto-esc/Auto-close/Deferred are zone allocation percentages.",
        "α̂ = realized P(auto-escalate | benign) on test split.",
        "β̂ = realized P(auto-close | threat) on test split.",
        "'two-zone' indicates thresholds crossed (negative_band_rate=1.0).",
    ]
    prov_path.write_text("\n".join(prov_lines))
    print(f"  ✓ {prov_path.name}")

    # Console
    print(f"\n{'='*100}")
    print(txt_content)
    print(f"{'='*100}")


if __name__ == "__main__":
    main()
