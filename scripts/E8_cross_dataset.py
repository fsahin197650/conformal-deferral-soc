#!/usr/bin/env python3
"""
E8 — Cross-Dataset Classical Classifier Baselines.

Feature harmonization between CIC-IDS2017 and CIC-IDS2018 (both CICFlowMeter
outputs).  Trains XGBoost, Random Forest, MLP, Logistic Regression on 2017
and evaluates in-distribution (2017 holdout) and cross-dataset (2018).
Also attempts UNSW-NB15 harmonization and documents incompatibility if any.

Outputs:
    results/E8_classifiers/harmonization_map.csv
    results/E8_classifiers/dead_features.txt
    results/E8_classifiers/attack_type_map.csv
    results/E8_classifiers/dst_port_report.txt
    results/E8_classifiers/unsw_incompatibility.txt
    results/E8_classifiers/classic_metrics.csv/.tex
    results/E8_classifiers/attack_type_tpr.csv/.tex
    results/E8_classifiers/seen_unseen_tpr.csv/.tex
    results/E8_classifiers/E8_scores.parquet

Run:
    python experiments/Q2_revision/E8_cross_dataset.py
    python experiments/Q2_revision/E8_cross_dataset.py --dry-run
"""

from __future__ import annotations

import argparse
import glob
import re
import sys
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ensure_dir, get_project_root, save_table, set_seed

# =========================================================================
# Parameters (all at top for transparency)
# =========================================================================
TRAIN_SIZE   = 100_000   # stratified subsample from CIC-IDS2017
ID_TEST_SIZE = 25_000    # in-distribution test (2017 holdout)
CD_TEST_SIZE = 25_000    # cross-dataset test (2018) for conformal analysis
SEED         = 42
CHUNK_SIZE   = 500_000   # rows per chunk for full-2018 scoring

MODELS_CONFIG = {
    "xgboost": {
        "class": "xgboost.XGBClassifier",
        "params": {
            "n_estimators": 200, "max_depth": 6, "learning_rate": 0.1,
            "use_label_encoder": False, "eval_metric": "logloss",
            "random_state": SEED, "n_jobs": -1, "verbosity": 0,
        },
    },
    "random_forest": {
        "class": "sklearn.ensemble.RandomForestClassifier",
        "params": {
            "n_estimators": 200, "max_depth": None,
            "random_state": SEED, "n_jobs": -1,
        },
    },
    "mlp": {
        "class": "sklearn.neural_network.MLPClassifier",
        "params": {
            "hidden_layer_sizes": (128, 64), "max_iter": 300,
            "early_stopping": True, "random_state": SEED,
        },
    },
    "logistic_regression": {
        "class": "sklearn.linear_model.LogisticRegression",
        "params": {
            "max_iter": 1000, "solver": "lbfgs",
            "random_state": SEED, "n_jobs": -1,
        },
    },
}


# =========================================================================
# Attack-type mapping: CIC-IDS2018 → CIC-IDS2017
# =========================================================================
ATTACK_TYPE_MAP_2018_TO_2017 = {
    "Benign":                   {"match_2017": "BENIGN",                  "seen_in_train": True},
    "Bot":                      {"match_2017": "Bot",                     "seen_in_train": True},
    "FTP-BruteForce":           {"match_2017": "FTP-Patator",             "seen_in_train": True},
    "SSH-Bruteforce":           {"match_2017": "SSH-Patator",             "seen_in_train": True},
    "DoS attacks-GoldenEye":    {"match_2017": "DoS GoldenEye",           "seen_in_train": True},
    "DoS attacks-Slowloris":    {"match_2017": "DoS slowloris",           "seen_in_train": True},
    "DoS attacks-SlowHTTPTest": {"match_2017": "DoS Slowhttptest",        "seen_in_train": True},
    "DoS attacks-Hulk":         {"match_2017": "DoS Hulk",                "seen_in_train": True},
    "DDoS attacks-LOIC-HTTP":   {"match_2017": "DDoS",                    "seen_in_train": True},
    "DDOS attack-HOIC":         {"match_2017": "DDoS",                    "seen_in_train": True},
    "DDOS attack-LOIC-UDP":     {"match_2017": "DDoS",                    "seen_in_train": True},
    "Brute Force -Web":         {"match_2017": "Web Attack - Brute Force","seen_in_train": True},
    "Brute Force -XSS":         {"match_2017": "Web Attack - XSS",        "seen_in_train": True},
    "SQL Injection":            {"match_2017": "Web Attack - Sql Injection","seen_in_train": True},
    "Infilteration":            {"match_2017": "Infiltration",            "seen_in_train": True},
}


# =========================================================================
# Feature Harmonization
# =========================================================================

def _normalize_col(name: str) -> str:
    """Normalize a CICFlowMeter column name to a canonical form.

    Steps:
      1. Lower-case + strip.
      2. Convert underscores/whitespace to single spaces (BEFORE
         abbreviation expansion so word-boundaries work on tokens
         joined by underscores, e.g. ``act_data_pkt_fwd``).
      3. Remove trailing ``.N`` pandas-duplicate suffix.
      4. Expand CICFlowMeter abbreviations via word-boundary regex.
      5. Singularize ``packets`` → ``packet`` for consistent matching.
      6. Sort tokens alphabetically so word-order differences
         (e.g. *Average Packet Size* vs *Pkt Size Avg*) collapse.
    """
    s = name.strip().lower()
    # Normalize underscores/whitespace to spaces FIRST
    s = re.sub(r'[_\s]+', ' ', s).strip()
    # Remove trailing .N pandas duplicate suffix
    s = re.sub(r'\.\d+$', '', s).strip()
    # Abbreviation expansions (2018 short → canonical)
    replacements = [
        (r'\bpkt\b',    'packet'),
        (r'\bpkts\b',   'packets'),
        (r'\btot\b',    'total'),
        (r'\btotlen\b', 'total length of'),
        (r'\blen\b',    'length'),
        (r'\bbwd\b',    'backward'),
        (r'\bfwd\b',    'forward'),
        (r'\bbyts\b',   'bytes'),
        (r'\bblk\b',    'bulk'),
        (r'\bcnt\b',    'count'),
        (r'\bavg\b',    'average'),
        (r'\bseg\b',    'segment'),
        (r'\bmin\b',    'min'),
        (r'\bmax\b',    'max'),
        (r'\bstd\b',    'std'),
        (r'\bvar\b',    'variance'),
        (r'\biat\b',    'iat'),
        (r'\bdst\b',    'destination'),
        (r'\binit\b',   'init'),
        (r'\bwin\b',    'win'),
        (r'\bact\b',    'active'),
        # Singularize for consistent matching across datasets
        (r'\bpackets\b', 'packet'),
    ]
    for pattern, repl in replacements:
        s = re.sub(pattern, repl, s)
    # Re-normalize whitespace (expansions may have introduced extras)
    s = re.sub(r'\s+', ' ', s).strip()
    # Sort tokens alphabetically for order-invariant matching
    tokens = s.split()
    tokens.sort()
    return ' '.join(tokens)


def build_harmonization_map(
    cols_2017: List[str], cols_2018: List[str]
) -> pd.DataFrame:
    """Build feature harmonization map between CIC-IDS2017 and 2018.

    When multiple original columns map to the same canonical name
    (e.g. ``Fwd Header Length`` and ``Fwd Header Length.1``), the
    column WITHOUT a ``.N`` suffix is preferred.
    """
    def _build_norm_dict(cols: List[str]) -> Dict[str, str]:
        d: Dict[str, str] = {}
        for c in cols:
            nc = _normalize_col(c)
            if nc not in d or re.search(r'\.\d+$', d[nc].strip()):
                d[nc] = c
        return d

    norm_17 = _build_norm_dict(cols_2017)
    norm_18 = _build_norm_dict(cols_2018)

    common_norm = set(norm_17.keys()) & set(norm_18.keys())
    rows = []
    for cn in sorted(common_norm):
        rows.append({
            "canonical": cn,
            "cic2017_original": norm_17[cn],
            "cic2018_original": norm_18[cn],
        })
    return pd.DataFrame(rows)


def check_unsw_compatibility(
    cic_features: List[str], unsw_cols: List[str]
) -> Tuple[List[str], str]:
    """Check UNSW-NB15 feature compatibility with CIC features."""
    cic_norm = {_normalize_col(c) for c in cic_features}
    unsw_norm = {_normalize_col(c) for c in unsw_cols}

    overlap = cic_norm & unsw_norm
    cic_only = cic_norm - unsw_norm
    unsw_only = unsw_norm - cic_norm

    report_lines = [
        "UNSW-NB15 ↔ CIC-IDS Feature Compatibility Report",
        "=" * 55, "",
        f"CIC features (normalized): {len(cic_norm)}",
        f"UNSW features (normalized): {len(unsw_norm)}",
        f"Overlapping: {len(overlap)}", "",
        "FINDING: UNSW-NB15 uses Argus/Bro-based feature extraction, while",
        "CIC-IDS2017/2018 use CICFlowMeter. The feature spaces are fundamentally",
        "different — flow-level statistics (IAT, packet lengths, flag counts) in",
        "CIC vs connection-level features (dur, spkts, dpkts, sttl, jitter) in UNSW.",
        "",
    ]
    if overlap:
        report_lines.append(f"Matching features ({len(overlap)}):")
        for f in sorted(overlap):
            report_lines.append(f"  - {f}")
    else:
        report_lines.append("No features match after normalization.")

    report_lines.extend(["", f"CIC-only features ({len(cic_only)}):"])
    for f in sorted(list(cic_only)[:15]):
        report_lines.append(f"  - {f}")
    if len(cic_only) > 15:
        report_lines.append(f"  ... and {len(cic_only) - 15} more")

    report_lines.extend(["", f"UNSW-only features ({len(unsw_only)}):"])
    for f in sorted(list(unsw_only)[:15]):
        report_lines.append(f"  - {f}")
    if len(unsw_only) > 15:
        report_lines.append(f"  ... and {len(unsw_only) - 15} more")

    report_lines.extend([
        "", "CONCLUSION: Cross-dataset transfer between CIC-IDS and UNSW-NB15",
        "is not feasible via feature alignment. A shared representation",
        "(e.g. embeddings) would be required.",
    ])
    return list(overlap), "\n".join(report_lines)


# =========================================================================
# Data Loading & Preprocessing
# =========================================================================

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
    print(f"[E8] CIC-IDS2017: {len(combined)} rows, "
          f"threat={combined['y_true'].sum()}, "
          f"benign={(combined['y_true'] == 0).sum()}")
    print("[E8] CIC-IDS2017 attack types:")
    for atype, count in combined["attack_type"].value_counts().items():
        print(f"    {atype}: {count:,}")
    return combined


def load_cic2018(data_root: Path) -> pd.DataFrame:
    """Load ALL CIC-IDS2018 CSV files with diagnostics.

    Handles:
    - Files with extra columns (Flow ID, Src IP, etc. in 20-02 file)
    - Repeated header rows embedded in data
    - Non-numeric values via to_numeric coerce (with report)
    """
    files = sorted(glob.glob(
        str(data_root / "data" / "cicids2018" / "raw" / "*.csv")))

    if len(files) == 0:
        print("[E8] ERROR: No CSV files in data/cicids2018/raw/")
        sys.exit(1)
    if len(files) < 7:
        print(f"[E8] WARNING: Only {len(files)} CSV files found. "
              "Full CSE-CIC-IDS2018 has 10 daily CSVs.")

    print(f"[E8] Found {len(files)} CIC-IDS2018 CSV files:")
    dfs = []
    for f in files:
        fname = Path(f).name
        df = pd.read_csv(f, encoding="latin-1", low_memory=False)
        n_raw = len(df)
        n_cols = len(df.columns)

        label_cols = [c for c in df.columns if c.strip().lower() == "label"]
        if not label_cols:
            print(f"    {fname}: {n_raw:,} rows, {n_cols} cols — "
                  "NO Label column, SKIPPED")
            continue
        label_col = label_cols[0]

        # Remove repeated header rows
        header_mask = df[label_col].astype(str).str.strip() == "Label"
        n_headers = int(header_mask.sum())
        if n_headers > 0:
            df = df[~header_mask].copy()

        print(f"    {fname}: {n_raw:,} rows ({n_headers} header-rows removed), "
              f"{n_cols} cols")
        dfs.append(df)

    combined = pd.concat(dfs, ignore_index=True)

    # --- Label / attack_type ---
    label_col = [c for c in combined.columns
                 if c.strip().lower() == "label"][0]
    combined["attack_type"] = combined[label_col].astype(str).str.strip()
    combined["y_true"] = (
        combined["attack_type"].str.lower() != "benign"
    ).astype(int)

    # --- to_numeric coercion report ---
    skip_cols = {"y_true", "attack_type", label_col}
    skip_lower = {"label", "timestamp", "flow id", "src ip", "dst ip",
                  "src port", "protocol"}
    feature_cols = [c for c in combined.columns
                    if c not in skip_cols
                    and c.strip().lower() not in skip_lower]

    n_coerced_total = 0
    coerce_report: List[str] = []
    for col in feature_cols:
        if combined[col].dtype == object:
            notna_before = combined[col].notna().sum()
            combined[col] = pd.to_numeric(combined[col], errors="coerce")
            lost = notna_before - combined[col].notna().sum()
            if lost > 0:
                n_coerced_total += lost
                coerce_report.append(f"    {col}: {lost:,} values → NaN")

    if coerce_report:
        print(f"[E8] to_numeric coercion ({n_coerced_total:,} total):")
        for line in coerce_report:
            print(line)
    else:
        print("[E8] to_numeric: all feature values already numeric ✓")

    # --- Distribution report ---
    print(f"\n[E8] CIC-IDS2018 combined: {len(combined):,} rows, "
          f"threat={combined['y_true'].sum():,}, "
          f"benign={(combined['y_true'] == 0).sum():,}")
    print("[E8] CIC-IDS2018 attack types:")
    for atype, count in combined["attack_type"].value_counts().items():
        print(f"    {atype}: {count:,}")

    return combined


def dst_port_check(data_root: Path, output_dir: Path) -> None:
    """Check Dst Port distribution in the 20-02 file vs a standard file."""
    lines = ["Dst Port Distribution Check — Thuesday-20-02-2018",
             "=" * 55, ""]

    file_20 = (data_root / "data" / "cicids2018" / "raw"
               / "Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv")
    file_ref = (data_root / "data" / "cicids2018" / "raw"
                / "Thursday-15-02-2018_TrafficForML_CICFlowMeter.csv")

    if not file_20.exists():
        lines.append("20-02 file not found, skipping.")
        (output_dir / "dst_port_report.txt").write_text("\n".join(lines))
        return

    lines.append("20-02 has 84 cols (+Flow ID, Src IP, Src Port, Dst IP).")
    lines.append("Other files have 80 cols (start at Dst Port).")
    lines.append("Pandas reads columns by NAME → Dst Port should align.\n")

    for tag, path in [("20-02", file_20), ("15-02 (ref)", file_ref)]:
        if not path.exists():
            lines.append(f"{tag}: file not found"); continue
        port = pd.to_numeric(
            pd.read_csv(path, usecols=["Dst Port"], nrows=200_000,
                        low_memory=False)["Dst Port"],
            errors="coerce")
        valid = ((port >= 0) & (port <= 65535)).mean()
        lines.append(f"{tag} Dst Port (first 200k rows):")
        lines.append(f"  range [{port.min()}, {port.max()}], "
                     f"mean={port.mean():.1f}, NaN={port.isna().sum()}")
        lines.append(f"  valid-port-range fraction: {valid*100:.2f}%")
        lines.append(f"  top-5: {port.value_counts().head(5).to_dict()}\n")

    lines.append("RESULT: If both fractions ≈ 100%, column is aligned.")
    (output_dir / "dst_port_report.txt").write_text("\n".join(lines))
    print("[E8] Dst Port report saved.")


# =========================================================================
# Harmonize + dead-feature detection
# =========================================================================

def harmonize_features(
    df_2017: pd.DataFrame,
    df_2018: pd.DataFrame,
    harm_map: pd.DataFrame,
    output_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str]]:
    """Align features, detect and remove dead features.

    Returns (df17, df18, common_features, dead_features).
    """
    rename_17 = {row["cic2017_original"]: row["canonical"]
                 for _, row in harm_map.iterrows()}
    rename_18 = {row["cic2018_original"]: row["canonical"]
                 for _, row in harm_map.iterrows()}
    canonical = sorted(harm_map["canonical"].tolist())

    exclude = {"label", "timestamp", "protocol", "flow", "ip", "port"}
    canonical = [f for f in canonical
                 if not any(p in f for p in exclude)]

    df17 = df_2017.rename(columns=rename_17)
    df18 = df_2018.rename(columns=rename_18)

    avail_17 = [c for c in canonical if c in df17.columns]
    avail_18 = [c for c in canonical if c in df18.columns]
    common = sorted(set(avail_17) & set(avail_18))
    print(f"[E8] Harmonized features (pre dead-drop): {len(common)}")

    # --- Dead-feature detection (std ≈ 0 in 2017 training pool) ---
    vals = df17[common].apply(pd.to_numeric, errors="coerce")
    col_std = vals.std()
    dead = col_std[col_std < 1e-12].index.tolist()

    if dead:
        print(f"[E8] Dead features (std=0 in 2017): {len(dead)}")
        for d in dead:
            print(f"    {d}")
        common = [c for c in common if c not in dead]
        if output_dir:
            with open(output_dir / "dead_features.txt", "w") as fp:
                fp.write("Features with std=0 in CIC-IDS2017 training data\n")
                fp.write("=" * 50 + "\n\n")
                for d in dead:
                    fp.write(d + "\n")
    else:
        print("[E8] No dead features found.")

    print(f"[E8] Final harmonized features: {len(common)}")

    extra_17 = [c for c in ("y_true", "attack_type") if c in df17.columns]
    extra_18 = [c for c in ("y_true", "attack_type") if c in df18.columns]
    return (df17[common + extra_17].copy(),
            df18[common + extra_18].copy(),
            common, dead)


# =========================================================================
# Cleaning & standardization
# =========================================================================

def clean_and_standardize(
    X_train: np.ndarray, X_test_list: List[np.ndarray]
) -> Tuple[np.ndarray, List[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """Replace inf/nan, standardize using ONLY train statistics.

    Returns (X_train, cleaned_tests, col_median, mean, std).
    """
    X_train = np.where(np.isinf(X_train), np.nan, X_train)
    col_median = np.nanmedian(X_train, axis=0)
    col_median = np.where(np.isnan(col_median), 0.0, col_median)

    for j in range(X_train.shape[1]):
        mask = np.isnan(X_train[:, j])
        X_train[mask, j] = col_median[j]

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std < 1e-12] = 1.0

    X_train = (X_train - mean) / std

    cleaned = []
    for X_t in X_test_list:
        X_t = np.where(np.isinf(X_t), np.nan, X_t)
        for j in range(X_t.shape[1]):
            m = np.isnan(X_t[:, j])
            X_t[m, j] = col_median[j]
        cleaned.append((X_t - mean) / std)

    return X_train, cleaned, col_median, mean, std


def _standardize_chunk(
    X: np.ndarray,
    col_median: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Apply train-derived standardization to a chunk."""
    X = np.where(np.isinf(X), np.nan, X)
    for j in range(X.shape[1]):
        m = np.isnan(X[:, j])
        X[m, j] = col_median[j]
    return (X - mean) / std


# =========================================================================
# Stratified subsampling
# =========================================================================

def stratified_subsample(
    df: pd.DataFrame, n: int, seed: int
) -> pd.DataFrame:
    """Stratified subsample preserving benign/threat ratio."""
    rng = np.random.default_rng(seed)
    ratio = df["y_true"].mean()
    n_threat = min(int(round(ratio * n)), len(df[df["y_true"] == 1]))
    n_benign = min(n - n_threat, len(df[df["y_true"] == 0]))

    threat = df[df["y_true"] == 1]
    benign = df[df["y_true"] == 0]
    idx_t = rng.choice(len(threat), size=n_threat, replace=False)
    idx_b = rng.choice(len(benign), size=n_benign, replace=False)
    return pd.concat([threat.iloc[idx_t], benign.iloc[idx_b]],
                     ignore_index=True)


def stratified_subsample_by_type(
    df: pd.DataFrame, n: int, seed: int,
    type_col: str = "attack_type",
) -> pd.DataFrame:
    """Stratified subsample preserving attack-type proportions."""
    rng = np.random.default_rng(seed)
    counts = df[type_col].value_counts()
    total = len(df)

    parts: List[pd.DataFrame] = []
    remaining = n
    items = list(counts.items())
    for i, (atype, cnt) in enumerate(items):
        if i == len(items) - 1:
            take = remaining
        else:
            take = max(1, int(round(cnt / total * n)))
        take = min(take, cnt, remaining)
        remaining -= take
        if take <= 0:
            continue
        grp = df[df[type_col] == atype]
        idx = rng.choice(len(grp), size=take, replace=False)
        parts.append(grp.iloc[idx])

    return pd.concat(parts, ignore_index=True)


# =========================================================================
# Model instantiation
# =========================================================================

def _make_model(config: dict):
    """Instantiate a model from config dict."""
    class_path = config["class"]
    parts = class_path.rsplit(".", 1)
    if parts[0] == "xgboost":
        import xgboost
        cls = getattr(xgboost, parts[1])
    else:
        import importlib
        mod = importlib.import_module(parts[0])
        cls = getattr(mod, parts[1])
    return cls(**config["params"])


# =========================================================================
# Chunked scoring for type-level TPR
# =========================================================================

def _score_full_2018_chunked(
    model, df18: pd.DataFrame, features: List[str],
    col_median: np.ndarray, train_mean: np.ndarray, train_std: np.ndarray,
    model_name: str,
) -> List[Dict]:
    """Score full CIC-IDS2018 in chunks, return per-type TPR rows."""
    type_tp: Dict[str, int] = defaultdict(int)
    type_total_threat: Dict[str, int] = defaultdict(int)
    type_n: Dict[str, int] = defaultdict(int)

    n = len(df18)
    for start in range(0, n, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, n)
        chunk = df18.iloc[start:end]
        X = chunk[features].values.astype(float)
        X = _standardize_chunk(X, col_median, train_mean, train_std)

        if hasattr(model, "predict_proba"):
            pred = (model.predict_proba(X)[:, 1] >= 0.5).astype(int)
        else:
            dec = model.decision_function(X)
            pred = (1 / (1 + np.exp(-dec)) >= 0.5).astype(int)

        types = chunk["attack_type"].values
        y = chunk["y_true"].values
        for atype in np.unique(types):
            mask = types == atype
            type_n[atype] += int(mask.sum())
            type_total_threat[atype] += int(y[mask].sum())
            type_tp[atype] += int(((pred[mask] == 1) & (y[mask] == 1)).sum())
        del X

    rows: List[Dict] = []
    for atype in sorted(type_n.keys()):
        nt = type_total_threat[atype]
        tpr = type_tp[atype] / nt if nt > 0 else np.nan
        info = ATTACK_TYPE_MAP_2018_TO_2017.get(atype, {})
        rows.append({
            "model": model_name,
            "attack_type": atype,
            "n": type_n[atype],
            "n_threat": nt,
            "TPR": tpr,
            "seen_in_train": info.get("seen_in_train", False),
            "flag": "†" if type_n[atype] < 50 else "",
        })
    return rows


# =========================================================================
# Main
# =========================================================================

def run_e8(output_dir: Path) -> None:
    set_seed(SEED)
    root = get_project_root()

    # ----- Load datasets -----
    print("=" * 60)
    print("[E8] Loading CIC-IDS2017 ...")
    df_2017_raw = load_cic2017(root)
    print("\n[E8] Loading CIC-IDS2018 ...")
    df_2018_raw = load_cic2018(root)

    # ----- Dst Port check (20-02 file) -----
    dst_port_check(root, output_dir)

    # ----- Feature harmonization -----
    cols_17 = [c for c in df_2017_raw.columns
               if c not in ("y_true", "attack_type")]
    cols_18 = [c for c in df_2018_raw.columns
               if c not in ("y_true", "attack_type")]

    harm_map = build_harmonization_map(cols_17, cols_18)
    harm_map.to_csv(output_dir / "harmonization_map.csv", index=False)
    print(f"\n[E8] Harmonization map: {len(harm_map)} feature pairs saved.")

    # ----- UNSW-NB15 -----
    unsw_path = root / "data" / "unsw_nb15" / "raw" / "UNSW_NB15_training-set.csv"
    if unsw_path.exists():
        unsw_df = pd.read_csv(unsw_path, nrows=5)
        unsw_cols = [c for c in unsw_df.columns
                     if c not in ("id", "label", "attack_cat")]
        _, unsw_report = check_unsw_compatibility(
            harm_map["canonical"].tolist(), unsw_cols)
        (output_dir / "unsw_incompatibility.txt").write_text(unsw_report)
        print("[E8] UNSW incompatibility report written.")
    else:
        print("[E8] UNSW-NB15 data not found, skipping.")

    # ----- Harmonize + dead features -----
    df17, df18, features, dead_feats = harmonize_features(
        df_2017_raw, df_2018_raw, harm_map, output_dir)
    del df_2017_raw, df_2018_raw

    # ----- Attack-type map -----
    types_2018 = sorted(df18["attack_type"].unique())
    atk_rows = []
    for t in types_2018:
        info = ATTACK_TYPE_MAP_2018_TO_2017.get(t, {})
        atk_rows.append({
            "attack_type_2018": t,
            "match_2017": info.get("match_2017", "UNKNOWN"),
            "seen_in_train": info.get("seen_in_train", False),
            "n_samples_2018": int((df18["attack_type"] == t).sum()),
        })
    atk_map_df = pd.DataFrame(atk_rows)
    atk_map_df.to_csv(output_dir / "attack_type_map.csv", index=False)
    print(f"\n[E8] Attack type map ({len(atk_map_df)} types):")
    print(atk_map_df.to_string(index=False))

    # ----- Splits -----
    df17_shuf = df17.sample(frac=1, random_state=SEED).reset_index(drop=True)
    split = len(df17_shuf) * 3 // 4
    train_pool = df17_shuf.iloc[:split]
    id_pool = df17_shuf.iloc[split:]

    df_train = stratified_subsample(train_pool, TRAIN_SIZE, SEED)
    df_id_test = stratified_subsample(id_pool, ID_TEST_SIZE, SEED + 1)
    df_cd_test = stratified_subsample_by_type(df18, CD_TEST_SIZE, SEED + 2)

    print(f"\n[E8] Train: {len(df_train):,} "
          f"(threat={df_train['y_true'].sum():,})")
    print(f"[E8] ID test: {len(df_id_test):,} "
          f"(threat={df_id_test['y_true'].sum():,})")
    print(f"[E8] CD test (25k subsample): {len(df_cd_test):,} "
          f"(threat={df_cd_test['y_true'].sum():,})")
    print("[E8] CD test attack-type distribution:")
    for at, cnt in df_cd_test["attack_type"].value_counts().items():
        print(f"    {at}: {cnt:,}")

    # ----- Prepare arrays -----
    X_train = df_train[features].values.astype(float)
    y_train = df_train["y_true"].values
    X_id = df_id_test[features].values.astype(float)
    y_id = df_id_test["y_true"].values
    X_cd = df_cd_test[features].values.astype(float)
    y_cd = df_cd_test["y_true"].values

    X_train, [X_id, X_cd], col_median, tr_mean, tr_std = \
        clean_and_standardize(X_train, [X_id, X_cd])

    # ----- Train & evaluate -----
    from sklearn.metrics import roc_auc_score, f1_score

    metric_rows: List[Dict] = []
    score_rows: List[Dict] = []
    all_type_tpr: List[Dict] = []

    for mname, mcfg in MODELS_CONFIG.items():
        print(f"\n{'='*60}\n[E8] Training {mname} ...")
        try:
            model = _make_model(mcfg)
            model.fit(X_train, y_train)
        except Exception as e:
            print(f"  ERROR: {e}")
            continue

        # --- Evaluate on ID and CD 25k subsets ---
        for tname, X_t, y_t, stype, t_df in [
            ("CIC-IDS2017-holdout", X_id, y_id, "in_dist", df_id_test),
            ("CIC-IDS2018-cross",   X_cd, y_cd, "cross",   df_cd_test),
        ]:
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X_t)[:, 1]
            else:
                dec = model.decision_function(X_t)
                proba = 1 / (1 + np.exp(-dec))

            base_action = np.where(proba >= 0.5, "escalate", "close_fp")
            pred = (proba >= 0.5).astype(int)

            auc = roc_auc_score(y_t, proba)
            f1 = f1_score(y_t, pred)
            tp = int(((pred == 1) & (y_t == 1)).sum())
            fp = int(((pred == 1) & (y_t == 0)).sum())
            tn = int(((pred == 0) & (y_t == 0)).sum())
            fn = int(((pred == 0) & (y_t == 1)).sum())
            fpr = fp / max(fp + tn, 1)
            tpr = tp / max(tp + fn, 1)

            metric_rows.append({
                "model": mname, "test_set": tname, "split_type": stype,
                "AUC": auc, "F1": f1, "FPR": fpr, "TPR": tpr,
                "n_test": len(y_t),
                "n_threat": int(y_t.sum()),
                "n_benign": int((y_t == 0).sum()),
            })
            print(f"  {tname}: AUC={auc:.4f}  F1={f1:.4f}  "
                  f"FPR={fpr:.4f}  TPR={tpr:.4f}")

            # Score dump (for conformal gate analysis)
            atypes = t_df["attack_type"].values
            for i in range(len(y_t)):
                at = atypes[i]
                seen = ATTACK_TYPE_MAP_2018_TO_2017.get(
                    at, {}).get("seen_in_train", True)
                # For 2017 holdout, all types are "seen" by definition
                if stype == "in_dist":
                    seen = True
                score_rows.append({
                    "model": mname,
                    "train_set": "CIC-IDS2017",
                    "test_set": tname,
                    "split_type": stype,
                    "y_true": int(y_t[i]),
                    "terminal_confidence": float(proba[i]),
                    "base_action": base_action[i],
                    "attack_type": at,
                    "seen_in_train": bool(seen),
                })

        # --- Type-level TPR on full 2018 (chunked) ---
        print(f"  [E8] Scoring full CIC-IDS2018 ({len(df18):,} rows) "
              f"for type-level TPR ...")
        type_rows = _score_full_2018_chunked(
            model, df18, features, col_median, tr_mean, tr_std, mname)
        all_type_tpr.extend(type_rows)

        # Print type TPR for this model
        for r in type_rows:
            if r["n_threat"] > 0:
                flag = r["flag"]
                print(f"    {r['attack_type']:30s}  n={r['n']:>10,}  "
                      f"TPR={r['TPR']:.4f} {flag}")

    # ----- Save results -----
    metric_df = pd.DataFrame(metric_rows)
    save_table(metric_df, output_dir / "classic_metrics")
    print("\n=== Classic Metrics ===")
    print(metric_df.to_string(index=False, float_format="%.4f"))

    score_df = pd.DataFrame(score_rows)
    score_df.to_parquet(output_dir / "E8_scores.parquet", index=False)
    print(f"\n[E8] Score dump: {len(score_df):,} rows → E8_scores.parquet")
    print(f"  Columns: {list(score_df.columns)}")

    # --- Type-level TPR table ---
    if all_type_tpr:
        tpr_df = pd.DataFrame(all_type_tpr)
        save_table(tpr_df, output_dir / "attack_type_tpr")
        print("\n=== Attack Type TPR (full 2018) ===")
        print(tpr_df.to_string(index=False, float_format="%.4f"))

        # --- Seen / unseen summary ---
        su_rows: List[Dict] = []
        for mn in tpr_df["model"].unique():
            mdf = tpr_df[(tpr_df["model"] == mn) & (tpr_df["n_threat"] > 0)]
            for label, sub in [
                ("seen",   mdf[mdf["seen_in_train"] == True]),
                ("unseen", mdf[mdf["seen_in_train"] == False]),
                ("all",    mdf),
            ]:
                if len(sub) == 0:
                    su_rows.append({"model": mn, "group": label,
                                    "n_types": 0, "n_total": 0,
                                    "weighted_TPR": np.nan,
                                    "macro_TPR": np.nan})
                    continue
                tot_tp = sum(r["TPR"] * r["n_threat"]
                             for _, r in sub.iterrows()
                             if not np.isnan(r["TPR"]))
                tot_thr = sub["n_threat"].sum()
                su_rows.append({
                    "model": mn, "group": label,
                    "n_types": len(sub),
                    "n_total": int(tot_thr),
                    "weighted_TPR": tot_tp / tot_thr if tot_thr > 0 else np.nan,
                    "macro_TPR": sub["TPR"].dropna().mean(),
                })

        su_df = pd.DataFrame(su_rows)
        save_table(su_df, output_dir / "seen_unseen_tpr")
        print("\n=== Seen / Unseen TPR Summary ===")
        print(su_df.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="E8 — Cross-Dataset Classical Classifier Baselines"
    )
    parser.add_argument("--output-dir", default="results/E8_classifiers")
    parser.add_argument("--train-size", type=int, default=TRAIN_SIZE)
    parser.add_argument("--id-test-size", type=int, default=ID_TEST_SIZE)
    parser.add_argument("--cd-test-size", type=int, default=CD_TEST_SIZE)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    TRAIN_SIZE = args.train_size
    ID_TEST_SIZE = args.id_test_size
    CD_TEST_SIZE = args.cd_test_size

    root = get_project_root()
    out = ensure_dir(root / args.output_dir)

    if args.dry_run:
        print("=== DRY RUN: E8 ===")
        print(f"  Output:      {out}/")
        print(f"  Train size:  {TRAIN_SIZE}")
        print(f"  ID test:     {ID_TEST_SIZE}")
        print(f"  CD test:     {CD_TEST_SIZE}")
        print(f"  Models:      {list(MODELS_CONFIG.keys())}")
        sys.exit(0)

    run_e8(out)
    print(f"\n[E8] Done. Results in {out}/")
