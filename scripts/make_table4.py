#!/usr/bin/env python3
"""
make_table4.py — Generate Table 4 (Selection Effect Summary) from existing results.

No experiment re-running. Reads only from:
    results/E4_distribution/selection_effect.csv        (RL hardened rows)
    results/A2_real_scores/e4_selection_effect.csv       (real-data OVL(BE,T))
    results/A2_real_scores/e4_overlap_stats.csv          (real-data OVL(all-B,T))

Outputs → results/paper_tables/
    Table4_selection_effect.csv
    Table4_selection_effect.txt   (plain text)
    Table4_provenance.txt

Run:
    python experiments/Q2_revision/make_table4.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ensure_dir, get_project_root, set_seed

ROOT = get_project_root()

MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "mlp": "MLP",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}


def main() -> None:
    set_seed(42)
    out_dir = ensure_dir(ROOT / "results" / "paper_tables")

    # --- Source paths ---
    e4_path = ROOT / "results/E4_distribution/selection_effect.csv"
    a2_se_path = ROOT / "results/A2_real_scores/e4_selection_effect.csv"
    a2_ov_path = ROOT / "results/A2_real_scores/e4_overlap_stats.csv"

    for p in [e4_path, a2_se_path, a2_ov_path]:
        if not p.exists():
            print(f"✗ MISSING: {p}")
            sys.exit(1)

    e4 = pd.read_csv(e4_path)
    a2_se = pd.read_csv(a2_se_path)
    a2_ov = pd.read_csv(a2_ov_path)

    rows = []
    provenance = []

    # =====================================================================
    # RL hardened rows (CIC-IDS2018, UNSW-NB15) from E4
    # =====================================================================
    for ds in ["CIC-IDS2018", "UNSW-NB15"]:
        r = e4[(e4["regime"] == "hardened") & (e4["dataset"] == ds)]
        if len(r) == 0:
            print(f"  ✗ No E4 row for hardened/{ds}")
            continue
        r = r.iloc[0]
        rows.append({
            "Scoring model": "PPO (RL)",
            "Context": f"hardened–{ds}",
            "n benign-esc": int(r["n_benign_escalated"]),
            "OVL(all-B, T)": f"{r['overlap_benign_all_vs_threat']:.3f}",
            "OVL(BE, T)": f"{r['overlap_be_vs_threat']:.3f}",
            "BE mean": f"{r['benign_esc_mean']:.3f}",
            "Threat mean": f"{r['threat_mean']:.3f}",
        })
        provenance.append(
            f"PPO (RL) / hardened–{ds}: "
            f"All columns from {e4_path.relative_to(ROOT)}; "
            f"regime=hardened, dataset={ds}."
        )

    # =====================================================================
    # Real-data rows: 4 models × CIC-IDS2017-holdout only (NO cross)
    # =====================================================================
    model_order = ["logistic_regression", "mlp", "random_forest", "xgboost"]
    test_set = "CIC-IDS2017-holdout"

    for model in model_order:
        # --- a2_se: OVL(BE,T), n_benign_esc, BE mean/std ---
        se_row = a2_se[(a2_se["model"] == model) &
                       (a2_se["test_set"] == test_set) &
                       (a2_se["seen_filter"] == "all")]
        # --- a2_ov: OVL(all-B,T), threat mean ---
        ov_row = a2_ov[(a2_ov["model"] == model) &
                       (a2_ov["test_set"] == test_set) &
                       (a2_ov["seen_filter"] == "all")]

        if len(se_row) == 0 or len(ov_row) == 0:
            print(f"  ✗ Missing data for {model}/{test_set}")
            continue

        se = se_row.iloc[0]
        ov = ov_row.iloc[0]
        label = MODEL_LABELS.get(model, model)

        rows.append({
            "Scoring model": label,
            "Context": "CIC-IDS2017 (in-dist)",
            "n benign-esc": int(se["n_benign_escalated"]),
            "OVL(all-B, T)": f"{ov['overlap_coeff']:.3f}",
            "OVL(BE, T)": f"{se['overlap_be_vs_threat']:.3f}",
            "BE mean": f"{se['benign_esc_mean']:.3f}",
            "Threat mean": f"{ov['threat_mean']:.3f}",
        })
        provenance.append(
            f"{label} / CIC-IDS2017 (in-dist): "
            f"OVL(BE,T), n_benign_esc, BE_mean from {a2_se_path.relative_to(ROOT)}; "
            f"OVL(all-B,T), threat_mean from {a2_ov_path.relative_to(ROOT)}; "
            f"model={model}, test_set={test_set}, seen_filter=all."
        )

    df = pd.DataFrame(rows)

    # =====================================================================
    # Validation gate: LR-holdout must show n=1132 and OVL(BE,T)=0.273
    # =====================================================================
    lr_row = df[df["Scoring model"] == "Logistic Regression"]
    if len(lr_row) > 0:
        lr = lr_row.iloc[0]
        n_be = lr["n benign-esc"]
        ovl_be = float(lr["OVL(BE, T)"])
        ok_n = (n_be == 1132)
        ok_ovl = abs(ovl_be - 0.273) < 0.002
        print(f"\n[VALIDATION] LR-holdout: n_benign_esc={n_be} (expect 1132) → "
              f"{'✓' if ok_n else '✗'}")
        print(f"[VALIDATION] LR-holdout: OVL(BE,T)={ovl_be:.3f} (expect 0.273) → "
              f"{'✓' if ok_ovl else '✗'}")
        if not (ok_n and ok_ovl):
            print("  ✗ VALIDATION FAILED — check source files manually")
            print(f"    a2_se source: {a2_se_path}")
            print(f"    a2_ov source: {a2_ov_path}")
            sys.exit(1)
    else:
        print("  ✗ LR row not found in table")
        sys.exit(1)

    # =====================================================================
    # Output
    # =====================================================================

    # CSV
    csv_path = out_dir / "Table4_selection_effect.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n  ✓ {csv_path.name}")

    # Plain text
    txt_path = out_dir / "Table4_selection_effect.txt"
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
    prov_path = out_dir / "Table4_provenance.txt"
    prov_lines = ["Table 4 — Provenance Audit", "=" * 60, ""]
    for i, (row_dict, prov) in enumerate(zip(rows, provenance), 1):
        prov_lines.append(f"Row {i}: {row_dict['Scoring model']} / "
                          f"{row_dict['Context']}")
        prov_lines.append(f"  Source: {prov}")
        prov_lines.append("")
    prov_path.write_text("\n".join(prov_lines))
    print(f"  ✓ {prov_path.name}")

    # Console
    print(f"\n{'='*100}")
    print(txt_content)
    print(f"{'='*100}")
    print(f"\nSource files:")
    print(f"  {e4_path}")
    print(f"  {a2_se_path}")
    print(f"  {a2_ov_path}")


if __name__ == "__main__":
    main()
