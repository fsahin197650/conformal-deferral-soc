#!/usr/bin/env python3
"""
make_table6_v2.py — Update Table 6 with actual n_in_train counts from the
100k stratified CIC-IDS2017 training sample (same seed & code as E8).

Reproduces E8's exact train sample WITHOUT retraining. Counts attack types
in the 100k sample, maps them via attack_type_map.csv to 2018 types.

Outputs → results/paper_tables/
    Table6_attack_type_tpr.csv  (updated)
    Table6_attack_type_tpr.txt  (updated)
    Table6_provenance.txt       (updated)
    train_sample_audit.txt      (diagnostic)

Run:
    python experiments/Q2_revision/make_table6_v2.py
"""

from __future__ import annotations

import glob
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ensure_dir, get_project_root, set_seed

ROOT = get_project_root()

# ---- E8 constants (must match E8_cross_dataset.py exactly) ----
TRAIN_SIZE = 100_000
SEED = 42

MODEL_ORDER = ["xgboost", "random_forest", "mlp", "logistic_regression"]
COL_LABELS = {"xgboost": "XGB TPR", "random_forest": "RF TPR",
              "mlp": "MLP TPR", "logistic_regression": "LR TPR"}

# ---- E8's attack_type_map (2018→2017) ----
ATTACK_TYPE_MAP_2018_TO_2017 = {
    "Benign":                   {"match_2017": "BENIGN",                   "seen_in_train": True},
    "Bot":                      {"match_2017": "Bot",                      "seen_in_train": True},
    "FTP-BruteForce":           {"match_2017": "FTP-Patator",              "seen_in_train": True},
    "SSH-Bruteforce":           {"match_2017": "SSH-Patator",              "seen_in_train": True},
    "DoS attacks-GoldenEye":    {"match_2017": "DoS GoldenEye",            "seen_in_train": True},
    "DoS attacks-Slowloris":    {"match_2017": "DoS slowloris",            "seen_in_train": True},
    "DoS attacks-SlowHTTPTest": {"match_2017": "DoS Slowhttptest",         "seen_in_train": True},
    "DoS attacks-Hulk":         {"match_2017": "DoS Hulk",                 "seen_in_train": True},
    "DDoS attacks-LOIC-HTTP":   {"match_2017": "DDoS",                     "seen_in_train": True},
    "DDOS attack-HOIC":         {"match_2017": "DDoS",                     "seen_in_train": True},
    "DDOS attack-LOIC-UDP":     {"match_2017": "DDoS",                     "seen_in_train": True},
    "Brute Force -Web":         {"match_2017": "Web Attack ï¿½ Brute Force", "seen_in_train": True},
    "Brute Force -XSS":         {"match_2017": "Web Attack ï¿½ XSS",         "seen_in_train": True},
    "SQL Injection":            {"match_2017": "Web Attack ï¿½ Sql Injection","seen_in_train": True},
    "Infilteration":            {"match_2017": "Infiltration",             "seen_in_train": True},
}


# ---- Exact copy of E8's stratified_subsample ----
def stratified_subsample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Stratified subsample preserving benign/threat ratio."""
    rng = np.random.default_rng(seed)
    ratio = df["y_true"].mean()
    n_threat = min(int(round(ratio * n)), len(df[df["y_true"] == 1]))
    n_benign = min(n - n_threat, len(df[df["y_true"] == 0]))
    threat = df[df["y_true"] == 1]
    benign = df[df["y_true"] == 0]
    idx_t = rng.choice(len(threat), size=n_threat, replace=False)
    idx_b = rng.choice(len(benign), size=n_benign, replace=False)
    return pd.concat([threat.iloc[idx_t], benign.iloc[idx_b]], ignore_index=True)


# ---- Exact copy of E8's load_cic2017 ----
def load_cic2017(data_root: Path) -> pd.DataFrame:
    """Load and concatenate all CIC-IDS2017 CSV files."""
    files = sorted(glob.glob(str(data_root / "data" / "raw" / "*.csv")))
    dfs = []
    for f in files:
        df = pd.read_csv(f, encoding="latin-1", low_memory=False)
        dfs.append(df)
    combined = pd.concat(dfs, ignore_index=True)
    label_col = [c for c in combined.columns if "label" in c.lower()][0]
    combined["attack_type"] = combined[label_col].str.strip()
    combined["y_true"] = (combined["attack_type"] != "BENIGN").astype(int)
    return combined


def main() -> None:
    set_seed(SEED)
    out_dir = ensure_dir(ROOT / "results" / "paper_tables")

    # =====================================================================
    # Step 1: Load CIC-IDS2017 and reproduce E8's exact train sample
    # =====================================================================
    print("[Table6v2] Loading CIC-IDS2017...")
    df17 = load_cic2017(ROOT)
    print(f"  Total: {len(df17)} rows, threat={df17['y_true'].sum()}, "
          f"benign={(df17['y_true']==0).sum()}")

    # E8's split: shuffle with SEED, take first 3/4 as train_pool
    df17_shuf = df17.sample(frac=1, random_state=SEED).reset_index(drop=True)
    split = len(df17_shuf) * 3 // 4
    train_pool = df17_shuf.iloc[:split]
    print(f"  Train pool (3/4): {len(train_pool)} rows")

    # E8's stratified subsample
    df_train = stratified_subsample(train_pool, TRAIN_SIZE, SEED)
    print(f"  Train sample: {len(df_train)} rows, "
          f"threat={df_train['y_true'].sum()}, "
          f"benign={(df_train['y_true']==0).sum()}")

    # =====================================================================
    # Step 2: Count attack types in the 100k sample
    # =====================================================================
    train_counts = df_train["attack_type"].value_counts()
    print(f"\n[Table6v2] Attack type counts in 100k train sample:")
    for at, cnt in train_counts.items():
        print(f"  {at:30s}: {cnt:>6,}")

    # =====================================================================
    # Step 3: Map 2018 types to 2017 train counts
    # =====================================================================
    atk_map = pd.read_csv(ROOT / "results/E8_classifiers/attack_type_map.csv")

    # Build lookup from train sample — use actual strings as they appear
    train_count_dict = train_counts.to_dict()

    # Normalize helper: strip non-ascii, lowercase, collapse whitespace
    def _norm(s: str) -> str:
        return "".join(c if c.isascii() and c.isalnum() else " " for c in s).lower().split()

    # Build normalized→original map for train sample labels
    norm_to_train = {}
    for label in train_count_dict:
        norm_to_train[tuple(_norm(label))] = label

    n_in_train_map = {}
    match_basis_map = {}
    for _, row in atk_map.iterrows():
        t2018 = row["attack_type_2018"]
        if t2018 == "Benign":
            continue
        match_2017 = row["match_2017"]

        # Check if it's a category-level match
        matching_2018_types = [r["attack_type_2018"] for _, r in atk_map.iterrows()
                               if r["match_2017"] == match_2017 and r["attack_type_2018"] != "Benign"]
        is_category = len(matching_2018_types) > 1

        # Try exact match first
        count = train_count_dict.get(match_2017, None)
        if count is None:
            # Fuzzy: normalize both and compare
            norm_key = tuple(_norm(match_2017))
            actual_label = norm_to_train.get(norm_key)
            if actual_label is not None:
                count = train_count_dict[actual_label]
                print(f"  [fuzzy] '{match_2017}' → '{actual_label}' = {count}")
            else:
                count = 0
                print(f"  [miss]  '{match_2017}' → no match in train sample")

        n_in_train_map[t2018] = count
        match_basis_map[t2018] = "category" if is_category else "direct"

    # =====================================================================
    # Step 4: Build updated Table 6
    # =====================================================================
    tpr = pd.read_csv(ROOT / "results/E8_classifiers/attack_type_tpr.csv")
    tpr_attacks = tpr[tpr["attack_type"] != "Benign"].copy()
    attack_types = sorted(tpr_attacks["attack_type"].unique())

    rows = []
    for at in attack_types:
        at_tpr = tpr_attacks[tpr_attacks["attack_type"] == at]
        if len(at_tpr) == 0:
            continue
        n = int(at_tpr.iloc[0]["n"])
        n_train = n_in_train_map.get(at, 0)
        basis = match_basis_map.get(at, "?")

        # Format n_in_train: add * for category-level matches
        n_train_str = f"{n_train:,}" + ("*" if basis == "category" else "")

        row = {
            "Attack type": at + (" †" if n < 50 else ""),
            "n (2018)": n,
            "n_in_train (2017)": n_train_str,
        }
        for model in MODEL_ORDER:
            mr = at_tpr[at_tpr["model"] == model]
            if len(mr) > 0 and pd.notna(mr.iloc[0]["TPR"]):
                row[COL_LABELS[model]] = f"{mr.iloc[0]['TPR']:.3f}"
            else:
                row[COL_LABELS[model]] = "—"
        rows.append(row)

    df = pd.DataFrame(rows)
    df["_n"] = df["n (2018)"]
    df = df.sort_values("_n", ascending=False).drop(columns=["_n"]).reset_index(drop=True)

    # =====================================================================
    # Validation
    # =====================================================================
    # (a) Benign/threat ratio
    threat_ratio = df_train["y_true"].mean()
    print(f"\n[VALIDATION] Train sample benign/threat ratio: "
          f"{(1-threat_ratio)*100:.1f}% / {threat_ratio*100:.1f}%")
    print(f"  (E8 protocol: stratified to preserve corpus ratio)")

    # (b) Infiltration count
    infil_count = train_count_dict.get("Infiltration", 0)
    ok_infil = (0 <= infil_count <= 36)
    print(f"[VALIDATION] Infiltration in train sample: {infil_count} "
          f"(raw 2017 has 36; expect 0–5 in sample) → "
          f"{'✓' if infil_count <= 10 else '⚠ higher than expected'}")

    # (c) DoS Hulk validation
    hulk = df[df["Attack type"].str.contains("Hulk")]
    if len(hulk) > 0:
        h = hulk.iloc[0]
        lr_val = float(h["LR TPR"])
        xgb_val = float(h["XGB TPR"])
        print(f"[VALIDATION] DoS Hulk: LR={lr_val:.3f}, XGB={xgb_val:.3f} → "
              f"{'✓' if abs(lr_val - 0.945) < 0.002 and xgb_val < 0.002 else '✗'}")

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
    lines = [header, sep, "(† = n < 50; * = category-level match, count shared across 2018 subtypes)", sep]
    for _, row in df.iterrows():
        lines.append(" | ".join(str(row[c]).ljust(widths[c]) for c in cols))
    txt_content = "\n".join(lines)
    txt_path.write_text(txt_content)
    print(f"  ✓ {txt_path.name}")

    # Provenance
    prov_path = out_dir / "Table6_provenance.txt"
    prov_lines = [
        "Table 6 — Provenance Audit (v2: with n_in_train)",
        "=" * 60,
        "",
        f"TPR source: results/E8_classifiers/attack_type_tpr.csv",
        f"Attack map: results/E8_classifiers/attack_type_map.csv",
        "",
        f"n_in_train source: 100k stratified CIC-IDS2017 train sample,",
        f"  reproduced with E8's exact code (SEED={SEED}, TRAIN_SIZE={TRAIN_SIZE},",
        f"  stratified_subsample preserving benign/threat ratio).",
        f"  Pool: first 3/4 of shuffled CIC-IDS2017 (random_state={SEED}).",
        "",
        "* indicates category-level match: multiple 2018 subtypes map to",
        "  the same 2017 label (e.g., HOIC, LOIC-UDP, LOIC-HTTP → 'DDoS').",
        "  The n_in_train count is the SHARED total for that 2017 category.",
        "",
        "† marks attack types with n < 50 in the 2018 corpus.",
    ]
    prov_path.write_text("\n".join(prov_lines))
    print(f"  ✓ {prov_path.name}")

    # Train sample audit
    audit_path = out_dir / "train_sample_audit.txt"
    audit_lines = [
        "Train Sample Audit (100k stratified CIC-IDS2017)",
        "=" * 60,
        f"Total: {len(df_train):,}",
        f"Threat: {int(df_train['y_true'].sum()):,} ({threat_ratio*100:.1f}%)",
        f"Benign: {int((df_train['y_true']==0).sum()):,} ({(1-threat_ratio)*100:.1f}%)",
        "",
        "Attack type counts (raw 2017 labels):",
    ]
    for at, cnt in train_counts.items():
        audit_lines.append(f"  {at:30s}: {cnt:>6,}")
    audit_path.write_text("\n".join(audit_lines))
    print(f"  ✓ {audit_path.name}")

    # Console
    print(f"\n{'='*120}")
    print(txt_content)
    print(f"{'='*120}")


if __name__ == "__main__":
    main()
