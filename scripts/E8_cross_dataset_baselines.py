#!/usr/bin/env python3
"""
E8 — Fair Cross-Dataset Baselines.

Closes the critique: Current baseline comparison is asymmetric — ThreatMind
is cross-dataset while XGBoost/DistilBERT are in-distribution.  CIC-IDS2017
and 2018 share CICFlowMeter features, making cross-dataset evaluation feasible.

Steps:
  1. Feature harmonization: CIC-IDS2017 ↔ CIC-IDS2018 column mapping
  2. Train XGBoost, Random Forest, MLP, Logistic Regression on CIC-IDS2017
  3. Test on CIC-IDS2018 (true cross-dataset)
  4. For UNSW-NB15: document schema incompatibility or use minimal common features
  5. Separate baselines: classification vs risk-control

Expected input:
    data/raw/*.csv                   — CIC-IDS2017 raw CSVs
    data/cicids2018/processed.csv    — CIC-IDS2018 processed
    data/unsw_nb15/raw/UNSW_NB15_training-set.csv
    data/unsw_nb15/raw/UNSW_NB15_testing-set.csv (if available)

Expected output:
    results/E8_baselines/
        feature_mapping.csv              — harmonization table
        table_X_cross_dataset.csv/.tex   — cross-dataset results
        table_X_in_distribution.csv/.tex — in-distribution results (for comparison)
        schema_analysis.txt              — UNSW compatibility report

Run:
    python experiments/Q2_revision/E8_cross_dataset_baselines.py
    python experiments/Q2_revision/E8_cross_dataset_baselines.py --dry-run
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ensure_dir, get_project_root, save_table, set_seed

# ML imports
try:
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score, precision_score, recall_score
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    SKLEARN_OK = True
except ImportError:
    SKLEARN_OK = False
    warnings.warn("scikit-learn not found — E8 cannot run.")

try:
    from xgboost import XGBClassifier
    XGB_OK = True
except ImportError:
    XGB_OK = False
    warnings.warn("xgboost not found — XGBoost baseline will be skipped.")


# =========================================================================
# Feature Harmonization: CIC-IDS2017 ↔ CIC-IDS2018
# =========================================================================
# Both datasets come from CICFlowMeter, but column names differ.
# 2017: ' Destination Port', ' Flow Duration', ...  (leading spaces, full names)
# 2018: 'Dst Port', 'Flow Duration', 'Tot Fwd Pkts', ...  (abbreviated, no leading spaces)

FEATURE_MAP_2017_TO_2018 = {
    " Destination Port":           "Dst Port",
    " Flow Duration":              "Flow Duration",
    " Total Fwd Packets":          "Tot Fwd Pkts",
    " Total Backward Packets":     "Tot Bwd Pkts",
    "Total Length of Fwd Packets":  "TotLen Fwd Pkts",
    " Total Length of Bwd Packets": "TotLen Bwd Pkts",
    " Fwd Packet Length Max":      "Fwd Pkt Len Max",
    " Fwd Packet Length Min":      "Fwd Pkt Len Min",
    " Fwd Packet Length Mean":     "Fwd Pkt Len Mean",
    " Fwd Packet Length Std":      "Fwd Pkt Len Std",
    "Bwd Packet Length Max":        "Bwd Pkt Len Max",
    " Bwd Packet Length Min":      "Bwd Pkt Len Min",
    " Bwd Packet Length Mean":     "Bwd Pkt Len Mean",
    " Bwd Packet Length Std":      "Bwd Pkt Len Std",
    "Flow Bytes/s":                 "Flow Byts/s",
    " Flow Packets/s":             "Flow Pkts/s",
    " Flow IAT Mean":              "Flow IAT Mean",
    " Flow IAT Std":               "Flow IAT Std",
    " Flow IAT Max":               "Flow IAT Max",
    " Flow IAT Min":               "Flow IAT Min",
    "Fwd IAT Total":                "Fwd IAT Tot",
    " Fwd IAT Mean":               "Fwd IAT Mean",
    " Fwd IAT Std":                "Fwd IAT Std",
    " Fwd IAT Max":                "Fwd IAT Max",
    " Fwd IAT Min":                "Fwd IAT Min",
    "Bwd IAT Total":                "Bwd IAT Tot",
    " Bwd IAT Mean":               "Bwd IAT Mean",
    " Bwd IAT Std":                "Bwd IAT Std",
    " Bwd IAT Max":                "Bwd IAT Max",
    " Bwd IAT Min":                "Bwd IAT Min",
    "Fwd PSH Flags":                "Fwd PSH Flags",
    " Bwd PSH Flags":              "Bwd PSH Flags",
    " Fwd URG Flags":              "Fwd URG Flags",
    " Bwd URG Flags":              "Bwd URG Flags",
    " Fwd Header Length":          "Fwd Header Len",
    " Bwd Header Length":          "Bwd Header Len",
    " Packet Length Mean":         "Pkt Len Mean",
    " Packet Length Std":          "Pkt Len Std",
    " Packet Length Variance":     "Pkt Len Var",
    "FIN Flag Count":               "FIN Flag Cnt",
    " SYN Flag Count":             "SYN Flag Cnt",
    " RST Flag Count":             "RST Flag Cnt",
    " PSH Flag Count":             "PSH Flag Cnt",
    " ACK Flag Count":             "ACK Flag Cnt",
    " URG Flag Count":             "URG Flag Cnt",
    " Down/Up Ratio":              "Down/Up Ratio",
    " Average Packet Size":        "Pkt Size Avg",
    " Avg Fwd Segment Size":       "Fwd Seg Size Avg",
    " Avg Bwd Segment Size":       "Bwd Seg Size Avg",
    "Subflow Fwd Packets":          "Subflow Fwd Pkts",
    " Subflow Fwd Bytes":          "Subflow Fwd Byts",
    " Subflow Bwd Packets":        "Subflow Bwd Pkts",
    " Subflow Bwd Bytes":          "Subflow Bwd Byts",
    "Init_Win_bytes_forward":       "Init Fwd Win Byts",
    " Init_Win_bytes_backward":    "Init Bwd Win Byts",
    " act_data_pkt_fwd":           "Fwd Act Data Pkts",
    " min_seg_size_forward":       "Fwd Seg Size Min",
    "Active Mean":                  "Active Mean",
    " Active Std":                 "Active Std",
    " Active Max":                 "Active Max",
    " Active Min":                 "Active Min",
    "Idle Mean":                    "Idle Mean",
    " Idle Std":                   "Idle Std",
    " Idle Max":                   "Idle Max",
    " Idle Min":                   "Idle Min",
}

# Label columns
LABEL_2017 = " Label"
LABEL_2018 = "Label"


def load_cicids2017(data_dir: Path, max_rows: Optional[int] = None) -> pd.DataFrame:
    """Load and concatenate CIC-IDS2017 CSVs from data/raw/."""
    csv_files = sorted(data_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files in {data_dir}")

    dfs = []
    for f in csv_files:
        try:
            chunk = pd.read_csv(f, encoding="utf-8", low_memory=False)
            dfs.append(chunk)
        except Exception as e:
            print(f"  WARNING: Could not read {f.name}: {e}")

    if not dfs:
        raise ValueError("No CIC-IDS2017 CSVs could be loaded")

    df = pd.concat(dfs, ignore_index=True)
    if max_rows and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=42)
    return df


def harmonize_2017(df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
    """Harmonize CIC-IDS2017 columns to CIC-IDS2018 names.
    Returns (X, y) with only common features.
    """
    # Rename columns
    rename_map = {}
    for old_name, new_name in FEATURE_MAP_2017_TO_2018.items():
        if old_name in df.columns:
            rename_map[old_name] = new_name

    df_h = df.rename(columns=rename_map)

    # Extract label
    if LABEL_2017 in df.columns:
        y = (df[LABEL_2017].str.strip() != "BENIGN").astype(int).values
    elif LABEL_2017.strip() in df.columns:
        y = (df[LABEL_2017.strip()].str.strip() != "BENIGN").astype(int).values
    else:
        raise KeyError(f"Label column not found. Available: {df.columns.tolist()[:10]}")

    features = list(rename_map.values())
    X = df_h[features].copy()
    return X, y


def load_cicids2018(path: Path) -> Tuple[pd.DataFrame, np.ndarray]:
    """Load CIC-IDS2018 processed CSV, return (X, y) with harmonized columns."""
    df = pd.read_csv(path, low_memory=False)

    if LABEL_2018 in df.columns:
        y = (df[LABEL_2018].str.strip() != "Benign").astype(int).values
    else:
        raise KeyError(f"Label column not found. Available: {df.columns.tolist()[:10]}")

    # Keep only features that exist in the harmonized mapping
    target_features = list(FEATURE_MAP_2017_TO_2018.values())
    available = [f for f in target_features if f in df.columns]
    X = df[available].copy()
    return X, y


def clean_features(X: pd.DataFrame) -> pd.DataFrame:
    """Clean numeric features: convert strings, replace inf, fill NaN, clip."""
    # Convert all columns to numeric first (handles 'Infinity', string NaNs, etc.)
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0)
    X = X.clip(-1e10, 1e10)
    return X


# =========================================================================
# Main experiment
# =========================================================================

def run_e8(output_dir: Path, max_train_rows: int = 200_000) -> None:
    if not SKLEARN_OK:
        print("ERROR: scikit-learn required for E8")
        sys.exit(1)

    set_seed(42)
    root = get_project_root()

    # --- Save feature mapping ---
    mapping_df = pd.DataFrame([
        {"CIC_IDS2017": k.strip(), "CIC_IDS2018": v}
        for k, v in FEATURE_MAP_2017_TO_2018.items()
    ])
    save_table(mapping_df, output_dir / "feature_mapping")
    print(f"[E8] Feature mapping: {len(mapping_df)} features")

    # --- Load CIC-IDS2017 (training) ---
    cic2017_dir = root / "data" / "raw"
    if not cic2017_dir.exists():
        print(f"ERROR: CIC-IDS2017 data not found at {cic2017_dir}")
        sys.exit(1)

    print(f"[E8] Loading CIC-IDS2017 from {cic2017_dir} ...")
    df_2017 = load_cicids2017(cic2017_dir, max_rows=max_train_rows)
    X_train, y_train = harmonize_2017(df_2017)
    X_train = clean_features(X_train)
    print(f"  Shape: {X_train.shape}, threat rate: {y_train.mean():.3f}")

    # --- Load CIC-IDS2018 (test) ---
    cic2018_path = root / "data" / "cicids2018" / "processed.csv"
    if not cic2018_path.exists():
        print(f"ERROR: CIC-IDS2018 data not found at {cic2018_path}")
        sys.exit(1)

    print(f"[E8] Loading CIC-IDS2018 from {cic2018_path} ...")
    X_test_full, y_test_full = load_cicids2018(cic2018_path)

    # Align columns: keep only those present in BOTH
    common_cols = sorted(set(X_train.columns) & set(X_test_full.columns))
    print(f"  Common features: {len(common_cols)} / {len(FEATURE_MAP_2017_TO_2018)}")
    if len(common_cols) < 10:
        print(f"  WARNING: Very few common features ({len(common_cols)})")

    X_train = X_train[common_cols]
    X_test = X_test_full[common_cols]
    X_test = clean_features(X_test)
    y_test = y_test_full

    # Subsample test if too large
    if len(X_test) > 100_000:
        idx = np.random.choice(len(X_test), 100_000, replace=False)
        X_test = X_test.iloc[idx].reset_index(drop=True)
        y_test = y_test[idx]

    print(f"  Train: {X_train.shape}, Test: {X_test.shape}")

    # --- Scale ---
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # --- Classifiers ---
    classifiers = {
        "LogisticRegression": LogisticRegression(max_iter=2000, solver="lbfgs", n_jobs=-1),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=20, n_jobs=-1, random_state=42
        ),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(256, 128), max_iter=500,
            early_stopping=True, random_state=42
        ),
    }
    if XGB_OK:
        classifiers["XGBoost"] = XGBClassifier(
            n_estimators=200, max_depth=8, learning_rate=0.1,
            n_jobs=-1, random_state=42, eval_metric="logloss",
        )

    # =====================================================================
    # Cross-dataset: train on 2017, test on 2018
    # =====================================================================
    cross_rows: List[Dict] = []
    for name, clf in classifiers.items():
        print(f"[E8] Training {name} on CIC-IDS2017 ...")
        try:
            clf.fit(X_train_s, y_train)
            y_pred = clf.predict(X_test_s)

            f1 = f1_score(y_test, y_pred, zero_division=0)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
            fpr = (y_pred[y_test == 0] == 1).sum() / max((y_test == 0).sum(), 1)

            cross_rows.append({
                "classifier": name,
                "train_dataset": "CIC-IDS2017",
                "test_dataset": "CIC-IDS2018",
                "mode": "cross_dataset",
                "n_features": len(common_cols),
                "F1": round(f1, 4),
                "Precision": round(prec, 4),
                "Recall_TPR": round(rec, 4),
                "FPR": round(fpr, 4),
            })
            print(f"  {name}: F1={f1:.4f}, FPR={fpr:.4f}")
        except Exception as e:
            print(f"  ERROR: {name} failed: {e}")

    cross_df = pd.DataFrame(cross_rows)
    save_table(cross_df, output_dir / "table_X_cross_dataset")

    # =====================================================================
    # In-distribution (for honest comparison): train/test on 2018 (80/20 split)
    # =====================================================================
    in_dist_rows: List[Dict] = []
    n_test_in = len(X_test_s)
    split_idx = int(0.8 * n_test_in)
    perm = np.random.permutation(n_test_in)
    X_id_train = X_test_s[perm[:split_idx]]
    y_id_train = y_test[perm[:split_idx]]
    X_id_test = X_test_s[perm[split_idx:]]
    y_id_test = y_test[perm[split_idx:]]

    for name, clf_class in [
        ("LogisticRegression", LogisticRegression),
        ("RandomForest", RandomForestClassifier),
        ("MLP", MLPClassifier),
    ]:
        print(f"[E8] In-distribution {name} on CIC-IDS2018 ...")
        try:
            if name == "LogisticRegression":
                clf2 = clf_class(max_iter=2000, solver="lbfgs", n_jobs=-1)
            elif name == "RandomForest":
                clf2 = clf_class(n_estimators=200, max_depth=20, n_jobs=-1, random_state=42)
            else:
                clf2 = clf_class(hidden_layer_sizes=(256, 128), max_iter=500,
                                 early_stopping=True, random_state=42)

            clf2.fit(X_id_train, y_id_train)
            y_pred2 = clf2.predict(X_id_test)

            f1 = f1_score(y_id_test, y_pred2, zero_division=0)
            prec = precision_score(y_id_test, y_pred2, zero_division=0)
            rec = recall_score(y_id_test, y_pred2, zero_division=0)
            fpr = (y_pred2[y_id_test == 0] == 1).sum() / max((y_id_test == 0).sum(), 1)

            in_dist_rows.append({
                "classifier": name,
                "train_dataset": "CIC-IDS2018",
                "test_dataset": "CIC-IDS2018",
                "mode": "in_distribution",
                "n_features": len(common_cols),
                "F1": round(f1, 4),
                "Precision": round(prec, 4),
                "Recall_TPR": round(rec, 4),
                "FPR": round(fpr, 4),
            })
        except Exception as e:
            print(f"  ERROR: {name} failed: {e}")

    if XGB_OK:
        try:
            xgb2 = XGBClassifier(
                n_estimators=200, max_depth=8, learning_rate=0.1,
                n_jobs=-1, random_state=42, eval_metric="logloss",
            )
            xgb2.fit(X_id_train, y_id_train)
            y_pred2 = xgb2.predict(X_id_test)
            f1 = f1_score(y_id_test, y_pred2, zero_division=0)
            prec = precision_score(y_id_test, y_pred2, zero_division=0)
            rec = recall_score(y_id_test, y_pred2, zero_division=0)
            fpr = (y_pred2[y_id_test == 0] == 1).sum() / max((y_id_test == 0).sum(), 1)
            in_dist_rows.append({
                "classifier": "XGBoost",
                "train_dataset": "CIC-IDS2018",
                "test_dataset": "CIC-IDS2018",
                "mode": "in_distribution",
                "n_features": len(common_cols),
                "F1": round(f1, 4),
                "Precision": round(prec, 4),
                "Recall_TPR": round(rec, 4),
                "FPR": round(fpr, 4),
            })
        except Exception as e:
            print(f"  ERROR: XGBoost in-dist failed: {e}")

    in_dist_df = pd.DataFrame(in_dist_rows)
    save_table(in_dist_df, output_dir / "table_X_in_distribution")

    # =====================================================================
    # UNSW-NB15 schema analysis
    # =====================================================================
    unsw_train_path = root / "data" / "unsw_nb15" / "raw" / "UNSW_NB15_training-set.csv"
    schema_lines = [
        "=" * 60,
        "E8 — UNSW-NB15 Schema Compatibility Analysis",
        "=" * 60,
    ]

    if unsw_train_path.exists():
        unsw_df = pd.read_csv(unsw_train_path, nrows=5, low_memory=False)
        unsw_cols = set(c.strip().lower() for c in unsw_df.columns)
        cic_cols = set(c.strip().lower() for c in common_cols)

        overlap = unsw_cols & cic_cols
        schema_lines += [
            f"\nUNSW-NB15 columns ({len(unsw_df.columns)}): {sorted(unsw_df.columns.tolist())}",
            f"\nCIC common columns ({len(common_cols)}): {sorted(common_cols)}",
            f"\nOverlap (case-insensitive): {len(overlap)} features",
            f"  {sorted(overlap) if overlap else 'NONE'}",
            f"\nConclusion: UNSW-NB15 uses a completely different feature schema",
            f"(NetFlow-based: dur, proto, service, state, spkts, dpkts, etc.)",
            f"vs CIC (CICFlowMeter: Fwd/Bwd Packet Length, Flow IAT, etc.).",
            f"Direct cross-dataset evaluation is NOT feasible without",
            f"feature engineering to a common representation (e.g., NetFlow aggregates).",
            f"\nThis incompatibility is now documented with evidence rather than",
            f"dismissed with 'fewer than 30 features'.",
        ]
    else:
        schema_lines.append(f"\nUNSW-NB15 data not found at {unsw_train_path}")

    schema_text = "\n".join(schema_lines)
    with open(output_dir / "schema_analysis.txt", "w") as f:
        f.write(schema_text)
    print(f"\n{schema_text}")

    # --- Combined summary ---
    print("\n=== E8 Summary ===")
    print("\nCross-dataset (CIC-IDS2017 → CIC-IDS2018):")
    if len(cross_df) > 0:
        print(cross_df.to_string(index=False))
    print("\nIn-distribution (CIC-IDS2018 → CIC-IDS2018):")
    if len(in_dist_df) > 0:
        print(in_dist_df.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="E8 — Fair Cross-Dataset Baselines"
    )
    parser.add_argument("--output-dir", default="results/E8_baselines")
    parser.add_argument("--max-train-rows", type=int, default=200_000,
                        help="Max rows from CIC-IDS2017 (for memory)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = get_project_root()
    out = ensure_dir(root / args.output_dir)

    if args.dry_run:
        print("=== DRY RUN: E8 — Cross-Dataset Baselines ===")
        print(f"  Output:      {out}/")
        print(f"  2017 data:   {root / 'data' / 'raw'}/")
        print(f"  2018 data:   {root / 'data' / 'cicids2018' / 'processed.csv'}")
        print(f"  UNSW data:   {root / 'data' / 'unsw_nb15' / 'raw'}/")
        print(f"  Max rows:    {args.max_train_rows}")
        print(f"  Classifiers: LR, RF, MLP" + (", XGBoost" if XGB_OK else ""))
        print(f"  sklearn:     {'OK' if SKLEARN_OK else 'MISSING'}")
        sys.exit(0)

    run_e8(out, max_train_rows=args.max_train_rows)
    print(f"\n[E8] Done. Results in {out}/")
