#!/usr/bin/env python3
"""
make_table1.py — Generate Table 1 (Setup Summary) from existing results.

No experiment re-running. Reads only from:
    results/E0_score_dump/scores.parquet   (RL evidence line)
    results/E8_classifiers/classic_metrics.csv  (Real-data evidence line)

Outputs → results/paper_tables/
    Table1_setup_summary.csv
    Table1_setup_summary.tex   (booktabs LaTeX)
    Table1_setup_summary.txt   (plain text)
    Table1_provenance.txt      (per-row source audit)

Run:
    python experiments/Q2_revision/make_table1.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ensure_dir, get_project_root, set_seed

ROOT = get_project_root()


# =========================================================================
# Helper: format value ± std
# =========================================================================

def _fmt_val(mean: float, std: float | None = None, decimals: int = 3) -> str:
    """Format as 'mean±std' or just 'mean'."""
    if std is not None and not np.isnan(std):
        return f"{mean:.{decimals}f}±{std:.{decimals}f}"
    return f"{mean:.{decimals}f}"


# =========================================================================
# RL evidence line (4 rows)
# =========================================================================

def build_rl_rows() -> tuple[list[dict], list[str]]:
    """Build 4 RL rows from E0 score dump (per-seed FPR/TPR)."""
    scores_path = ROOT / "results/E0_score_dump/scores.parquet"
    if not scores_path.exists():
        print(f"  ✗ MISSING: {scores_path}")
        sys.exit(1)

    scores = pd.read_parquet(scores_path)
    provenance = []
    rows = []

    for regime in ["standard", "hardened"]:
        for ds in ["CIC-IDS2018", "UNSW-NB15"]:
            sub = scores[(scores["regime"] == regime) & (scores["dataset"] == ds)]
            n_eval = len(sub)
            threat_pct = int(round((sub["y_true"] == 1).sum() / len(sub) * 100))

            # Per-seed FPR/TPR from base_action
            seed_metrics = []
            for seed in sorted(sub["seed"].unique()):
                ss = sub[sub["seed"] == seed]
                tp = ((ss["y_true"] == 1) & (ss["base_action"] == "escalate")).sum()
                fp = ((ss["y_true"] == 0) & (ss["base_action"] == "escalate")).sum()
                fn = ((ss["y_true"] == 1) & (ss["base_action"] == "close_fp")).sum()
                tn = ((ss["y_true"] == 0) & (ss["base_action"] == "close_fp")).sum()
                tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
                seed_metrics.append({"fpr": fpr, "tpr": tpr})

            sdf = pd.DataFrame(seed_metrics)
            fpr_mean, fpr_std = sdf["fpr"].mean(), sdf["fpr"].std()
            tpr_mean, tpr_std = sdf["tpr"].mean(), sdf["tpr"].std()

            eval_ctx = f"{regime}–{ds}"
            rows.append({
                "Evidence line": "RL",
                "Scoring model": "PPO (SB3 1.8.0)",
                "Train source": "CIC-IDS2017",
                "Eval context": eval_ctx,
                "n_eval": n_eval,
                "Threat %": f"{threat_pct}",
                "Base FPR": _fmt_val(fpr_mean, fpr_std),
                "Base TPR": _fmt_val(tpr_mean, tpr_std),
            })
            provenance.append(
                f"RL/{eval_ctx}: n_eval from E0 row count "
                f"({scores_path.name}); Threat% from y_true column; "
                f"Base FPR/TPR = per-seed escalate-decision rates "
                f"(10 seeds, mean±std) from base_action in E0 dump."
            )

    return rows, provenance


# =========================================================================
# Real-data evidence line (8 rows)
# =========================================================================

MODEL_LABELS = {
    "xgboost": "XGBoost",
    "random_forest": "Random Forest",
    "mlp": "MLP",
    "logistic_regression": "Logistic Regression",
}

TESTSET_MAP = {
    "CIC-IDS2017-holdout": "CIC-IDS2017 (in-dist)",
    "CIC-IDS2018-cross": "CIC-IDS2018 (cross)",
}


def build_real_rows() -> tuple[list[dict], list[str]]:
    """Build 8 real-data rows from E8 classic_metrics.csv."""
    e8_path = ROOT / "results/E8_classifiers/classic_metrics.csv"
    if not e8_path.exists():
        print(f"  ✗ MISSING: {e8_path}")
        sys.exit(1)

    e8 = pd.read_csv(e8_path)
    provenance = []
    rows = []

    model_order = ["xgboost", "random_forest", "mlp", "logistic_regression"]
    test_order = ["CIC-IDS2017-holdout", "CIC-IDS2018-cross"]

    for model in model_order:
        for test_set in test_order:
            row = e8[(e8["model"] == model) & (e8["test_set"] == test_set)]
            if len(row) == 0:
                print(f"  ✗ No E8 row for {model}/{test_set}")
                continue
            r = row.iloc[0]
            n_eval = int(r["n_test"])
            n_threat = int(r["n_threat"])
            threat_pct = int(round(n_threat / n_eval * 100))
            fpr = float(r["FPR"])
            tpr = float(r["TPR"])

            eval_ctx = TESTSET_MAP.get(test_set, test_set)
            rows.append({
                "Evidence line": "Real-data",
                "Scoring model": MODEL_LABELS.get(model, model),
                "Train source": "CIC-IDS2017",
                "Eval context": eval_ctx,
                "n_eval": n_eval,
                "Threat %": f"{threat_pct}",
                "Base FPR": f"{fpr:.3f}",
                "Base TPR": f"{tpr:.3f}",
            })
            provenance.append(
                f"Real-data/{MODEL_LABELS.get(model, model)}/{eval_ctx}: "
                f"All columns from {e8_path.name} "
                f"(model={model}, test_set={test_set}). "
                f"FPR/TPR at default 0.5 threshold."
            )

    return rows, provenance


# =========================================================================
# LaTeX output (booktabs)
# =========================================================================

def to_booktabs(df: pd.DataFrame) -> str:
    """Convert DataFrame to booktabs LaTeX table."""
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Experimental setup and base-model operating points.}",
        r"\label{tab:setup_summary}",
        r"\small",
        r"\begin{tabular}{llllrrlll}",
        r"\toprule",
    ]
    # Header
    header = " & ".join([
        r"\textbf{Evidence}",
        r"\textbf{Scoring model}",
        r"\textbf{Train source}",
        r"\textbf{Eval context}",
        r"\textbf{$n_{\text{eval}}$}",
        r"\textbf{Threat\%}",
        r"\textbf{Base FPR}",
        r"\textbf{Base TPR}",
    ])
    lines.append(header + r" \\")
    lines.append(r"\midrule")

    prev_evidence = None
    for _, row in df.iterrows():
        ev = row["Evidence line"]
        # Add separator between evidence lines
        if prev_evidence is not None and ev != prev_evidence:
            lines.append(r"\midrule")
        prev_evidence = ev

        vals = [
            ev,
            row["Scoring model"],
            row["Train source"],
            row["Eval context"],
            f'{row["n_eval"]:,}',
            str(row["Threat %"]),
            row["Base FPR"].replace("±", r"$\pm$"),
            row["Base TPR"].replace("±", r"$\pm$"),
        ]
        lines.append(" & ".join(vals) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")
    return "\n".join(lines)


# =========================================================================
# Plain text output
# =========================================================================

def to_plain_text(df: pd.DataFrame) -> str:
    """Pretty-print table as aligned plain text."""
    cols = list(df.columns)
    # Compute column widths
    widths = {c: max(len(c), df[c].astype(str).str.len().max()) for c in cols}

    header = " | ".join(c.ljust(widths[c]) for c in cols)
    sep = "-+-".join("-" * widths[c] for c in cols)

    lines = [header, sep]
    for _, row in df.iterrows():
        line = " | ".join(str(row[c]).ljust(widths[c]) for c in cols)
        lines.append(line)

    return "\n".join(lines)


# =========================================================================
# Main
# =========================================================================

def main() -> None:
    set_seed(42)
    out_dir = ensure_dir(ROOT / "results" / "paper_tables")
    print(f"Output: {out_dir}/\n")

    # Build rows
    print("[Table1] Building RL rows from E0 score dump...")
    rl_rows, rl_prov = build_rl_rows()
    print(f"  → {len(rl_rows)} RL rows\n")

    print("[Table1] Building Real-data rows from E8 classic_metrics...")
    real_rows, real_prov = build_real_rows()
    print(f"  → {len(real_rows)} Real-data rows\n")

    all_rows = rl_rows + real_rows
    all_prov = rl_prov + real_prov
    df = pd.DataFrame(all_rows)

    # --- CSV ---
    csv_path = out_dir / "Table1_setup_summary.csv"
    df.to_csv(csv_path, index=False)
    print(f"  ✓ {csv_path.name}")

    # --- LaTeX ---
    tex_path = out_dir / "Table1_setup_summary.tex"
    tex_content = to_booktabs(df)
    tex_path.write_text(tex_content)
    print(f"  ✓ {tex_path.name}")

    # --- Plain text ---
    txt_path = out_dir / "Table1_setup_summary.txt"
    txt_content = to_plain_text(df)
    txt_path.write_text(txt_content)
    print(f"  ✓ {txt_path.name}")

    # --- Provenance audit ---
    prov_path = out_dir / "Table1_provenance.txt"
    prov_lines = ["Table 1 — Provenance Audit", "=" * 60, ""]
    for i, (row_dict, prov) in enumerate(zip(all_rows, all_prov), 1):
        prov_lines.append(f"Row {i}: {row_dict['Evidence line']} / "
                          f"{row_dict['Scoring model']} / "
                          f"{row_dict['Eval context']}")
        prov_lines.append(f"  Source: {prov}")
        prov_lines.append("")
    prov_path.write_text("\n".join(prov_lines))
    print(f"  ✓ {prov_path.name}")

    # --- Console summary ---
    print(f"\n{'='*80}")
    print(txt_content)
    print(f"{'='*80}")
    print(f"\nAll files saved to {out_dir}/")


if __name__ == "__main__":
    main()
