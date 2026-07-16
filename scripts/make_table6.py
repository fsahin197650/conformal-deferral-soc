#!/usr/bin/env python3
"""
make_table6.py — Generate Table 6 (Attack-Type TPR, Full CIC-IDS2018) from existing results.

No experiment re-running. Reads only from:
    results/E8_classifiers/attack_type_tpr.csv
    results/E8_classifiers/attack_type_map.csv

Outputs → results/paper_tables/
    Table6_attack_type_tpr.csv
    Table6_attack_type_tpr.txt
    Table6_provenance.txt

Run:
    python experiments/Q2_revision/make_table6.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ensure_dir, get_project_root, set_seed

ROOT = get_project_root()

MODEL_ORDER = ["xgboost", "random_forest", "mlp", "logistic_regression"]
COL_LABELS = {"xgboost": "XGB TPR", "random_forest": "RF TPR",
              "mlp": "MLP TPR", "logistic_regression": "LR TPR"}


def main() -> None:
    set_seed(42)
    out_dir = ensure_dir(ROOT / "results" / "paper_tables")

    tpr_path = ROOT / "results/E8_classifiers/attack_type_tpr.csv"
    map_path = ROOT / "results/E8_classifiers/attack_type_map.csv"

    for p in [tpr_path, map_path]:
        if not p.exists():
            print(f"✗ MISSING: {p}")
            sys.exit(1)

    tpr = pd.read_csv(tpr_path)
    atk_map = pd.read_csv(map_path)

    # Filter to attack types only (exclude Benign)
    tpr_attacks = tpr[tpr["attack_type"] != "Benign"].copy()

    # Get unique attack types
    attack_types = sorted(tpr_attacks["attack_type"].unique())
    print(f"[Table6] {len(attack_types)} attack types found")

    # Build seen/unseen lookup from map
    seen_lookup = {}
    for _, r in atk_map.iterrows():
        seen_lookup[r["attack_type_2018"]] = {
            "seen_in_train": bool(r["seen_in_train"]),
            "match_2017": r["match_2017"],
        }

    rows = []
    for at in attack_types:
        at_tpr = tpr_attacks[tpr_attacks["attack_type"] == at]
        if len(at_tpr) == 0:
            continue

        n = int(at_tpr.iloc[0]["n"])
        seen_info = seen_lookup.get(at, {})
        seen = seen_info.get("seen_in_train", None)

        row = {
            "Attack type": at + (" †" if n < 50 else ""),
            "n (2018)": n,
            "Seen/Unseen": "seen" if seen else ("unseen" if seen is False else "?"),
        }

        for model in MODEL_ORDER:
            mr = at_tpr[at_tpr["model"] == model]
            if len(mr) > 0 and pd.notna(mr.iloc[0]["TPR"]):
                row[COL_LABELS[model]] = f"{mr.iloc[0]['TPR']:.3f}"
            else:
                row[COL_LABELS[model]] = "—"

        rows.append(row)

    df = pd.DataFrame(rows)

    # Sort by n descending
    df["_n"] = df["n (2018)"]
    df = df.sort_values("_n", ascending=False).drop(columns=["_n"]).reset_index(drop=True)

    # =====================================================================
    # Validation: DoS Hulk → LR≈0.945, XGB≈0.000
    # =====================================================================
    hulk = df[df["Attack type"].str.contains("Hulk")]
    if len(hulk) > 0:
        h = hulk.iloc[0]
        lr_val = float(h["LR TPR"])
        xgb_val = float(h["XGB TPR"])
        ok_lr = abs(lr_val - 0.945) < 0.002
        ok_xgb = xgb_val < 0.002
        print(f"\n[VALIDATION] DoS Hulk: LR={lr_val:.3f} (expect ≈0.945) → "
              f"{'✓' if ok_lr else '✗'}")
        print(f"[VALIDATION] DoS Hulk: XGB={xgb_val:.3f} (expect ≈0.000) → "
              f"{'✓' if ok_xgb else '✗'}")
        if not (ok_lr and ok_xgb):
            print("  ✗ VALIDATION FAILED")
            sys.exit(1)

    # Report seen/unseen
    all_seen = all(r["Seen/Unseen"] == "seen" for r in rows)
    print(f"\n[Table6] All types seen in training: {all_seen}")
    if all_seen:
        print("  NOTE: n_in_train counts not available in source data.")
        print("  Column shows 'seen/unseen' status from attack_type_map.csv.")
        print("  All 14 attack types are marked 'seen' (mapped to 2017 types).")

    # =====================================================================
    # Output
    # =====================================================================

    # CSV
    csv_path = out_dir / "Table6_attack_type_tpr.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n  ✓ {csv_path.name}")

    # Plain text
    txt_path = out_dir / "Table6_attack_type_tpr.txt"
    cols = list(df.columns)
    widths = {c: max(len(c), df[c].astype(str).str.len().max()) for c in cols}
    header = " | ".join(c.ljust(widths[c]) for c in cols)
    sep = "-+-".join("-" * widths[c] for c in cols)
    lines = [header, sep]
    lines.append(f"{'(† = n < 50)'}")
    lines.append(sep)
    for _, row in df.iterrows():
        lines.append(" | ".join(str(row[c]).ljust(widths[c]) for c in cols))
    txt_content = "\n".join(lines)
    txt_path.write_text(txt_content)
    print(f"  ✓ {txt_path.name}")

    # Provenance
    prov_path = out_dir / "Table6_provenance.txt"
    prov_lines = [
        "Table 6 — Provenance Audit",
        "=" * 60,
        "",
        f"TPR source: {tpr_path}",
        f"  Full CIC-IDS2018 corpus scored by 4 classifiers.",
        f"  Each row = one attack type scored on entire 2018 corpus (chunked).",
        "",
        f"Seen/Unseen source: {map_path}",
        f"  Maps 2018 attack labels to 2017 training labels.",
        f"  All 14 types are 'seen' (have a 2017 counterpart).",
        f"  Note: exact n_in_train counts are not stored; only seen/unseen flag.",
        "",
        f"† marks attack types with n < 50 in the 2018 corpus.",
        "",
        "Sorting: descending by n (2018 flow count).",
    ]
    prov_path.write_text("\n".join(prov_lines))
    print(f"  ✓ {prov_path.name}")

    # Console
    print(f"\n{'='*110}")
    print(txt_content)
    print(f"{'='*110}")


if __name__ == "__main__":
    main()
