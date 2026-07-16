#!/usr/bin/env python3
"""
E0 — Episode-Level Score Dump (prerequisite for all other experiments).

Merges existing evaluation logs into a single scores.parquet that all
offline experiments (E1–E6) consume.

Expected input:
    results/makaleA/episode_logs.csv           — C1 + C2, 10 seeds, standard regime
    results/makaleA/hard/episode_logs.csv       — C1 (+ C3), seed 42 only, hardened (optional)

Expected output:
    results/E0_score_dump/scores.parquet
    results/E0_score_dump/scores.csv            — human-readable fallback
    results/E0_score_dump/summary.txt           — quick sanity-check stats

Required columns in output (per plan §E0):
    seed (int), dataset (str), regime (str), episode_id (int),
    y_true (int: 0=benign, 1=threat),
    base_action (str: escalate/close_fp),
    terminal_confidence (float [0,1]),
    llm_invoked (bool),
    llm_final_decision (str: escalate/close_fp)

Run:
    python experiments/Q2_revision/E0_score_dump.py
    python experiments/Q2_revision/E0_score_dump.py --dry-run
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# -- local utils --
sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (
    SCORE_COLUMNS,
    ensure_dir,
    get_project_root,
    set_seed,
)

V1_FIXED_THRESHOLD = 0.65   # θ used in v1/C2 gate


def build_standard_scores(logs_path: Path) -> pd.DataFrame:
    """Build standard-regime score dump from episode_logs.csv.

    Strategy:
      - C1 rows = base policy decisions (no gate) → base_action.
      - C2 rows = LLM/gate pipeline decisions → llm_final_decision.
      - Merge on (seed, dataset, episode_id) to get both in one row.
      - If C2 is missing for some episodes, reconstruct the gated decision
        by applying the v1 fixed threshold to C1 data.
    """
    logs = pd.read_csv(logs_path)
    logs.columns = logs.columns.str.strip()

    c1 = logs[logs["condition"] == "C1"].copy()
    c2 = logs[logs["condition"] == "C2"].copy()

    # --- Base rows from C1 (ungated) ---
    base = c1[["seed", "dataset", "episode_id", "y_true",
               "decision", "terminal_confidence"]].copy()
    # Carry through logit columns if present
    for col in ["action_logits", "escalate_prob", "value_estimate"]:
        if col in c1.columns:
            base[col] = c1[col].values
        else:
            base[col] = np.nan
    base["base_action"] = base["decision"].str.lower()
    base["regime"] = "standard"

    # --- LLM / gate decisions from C2 ---
    if len(c2) > 0:
        c2_info = c2[["seed", "dataset", "episode_id",
                       "decision", "llm_called"]].copy()
        c2_info = c2_info.rename(columns={
            "decision": "llm_final_decision",
            "llm_called": "llm_invoked",
        })
        c2_info["llm_final_decision"] = c2_info["llm_final_decision"].str.lower()

        merged = base.merge(
            c2_info, on=["seed", "dataset", "episode_id"], how="left",
        )
    else:
        merged = base.copy()
        merged["llm_invoked"] = np.nan
        merged["llm_final_decision"] = np.nan

    # --- Fill missing C2 data by retroactively applying v1 gate ---
    miss = merged["llm_final_decision"].isna()
    if miss.any():
        merged.loc[miss, "llm_invoked"] = (
            (merged.loc[miss, "base_action"] == "escalate")
            & (merged.loc[miss, "terminal_confidence"] < V1_FIXED_THRESHOLD)
        )
        # Reconstruct v1 gated decision
        gated = np.where(
            (merged.loc[miss, "base_action"] == "escalate")
            & (merged.loc[miss, "terminal_confidence"] >= V1_FIXED_THRESHOLD),
            "escalate",
            np.where(
                merged.loc[miss, "base_action"] == "escalate",
                "close_fp",      # overridden by gate
                merged.loc[miss, "base_action"],
            ),
        )
        merged.loc[miss, "llm_final_decision"] = gated

    merged["llm_invoked"] = merged["llm_invoked"].astype(bool)
    merged = merged.drop(columns=["decision"], errors="ignore")
    return merged[SCORE_COLUMNS]


def build_hardened_scores(logs_path: Path) -> pd.DataFrame:
    """Build hardened-regime score dump from hard/episode_logs.csv.

    Only C1 condition is used (base policy, no gate).
    LLM fields default to no-invocation since hardened C2 was not run.
    """
    logs = pd.read_csv(logs_path)
    logs.columns = logs.columns.str.strip()

    c1 = logs[logs["condition"] == "C1"].copy()
    if len(c1) == 0:
        # Fallback: use whatever condition exists (e.g. C3)
        c1 = logs.copy()

    hard = c1[["seed", "dataset", "episode_id", "y_true",
               "decision", "terminal_confidence"]].copy()
    # Carry through logit columns if present
    for col in ["action_logits", "escalate_prob", "value_estimate"]:
        if col in c1.columns:
            hard[col] = c1[col].values
        else:
            hard[col] = np.nan
    hard["base_action"] = hard["decision"].str.lower()
    hard["regime"] = "hardened"
    hard["llm_invoked"] = False
    hard["llm_final_decision"] = hard["base_action"]
    hard = hard.drop(columns=["decision"], errors="ignore")
    return hard[SCORE_COLUMNS]


def main(args: argparse.Namespace) -> None:
    set_seed(42)
    root = get_project_root()
    out_dir = ensure_dir(root / args.output_dir)

    # --- Standard regime ---
    std_path = root / args.episode_logs
    if not std_path.exists():
        print(f"ERROR: Standard episode logs not found: {std_path}")
        sys.exit(1)

    print(f"[E0] Reading standard logs: {std_path}")
    scores = build_standard_scores(std_path)
    print(f"     Standard rows: {len(scores)}")

    # --- Hardened regime (optional) ---
    hard_path = root / args.hard_logs
    if hard_path.exists():
        print(f"[E0] Reading hardened logs: {hard_path}")
        hard_scores = build_hardened_scores(hard_path)
        print(f"     Hardened rows: {len(hard_scores)}")
        scores = pd.concat([scores, hard_scores], ignore_index=True)
    else:
        print(f"[E0] No hardened logs found at {hard_path} — skipping.")

    # --- Sanity checks ---
    assert set(scores.columns) == set(SCORE_COLUMNS), (
        f"Column mismatch: {set(scores.columns)} vs {set(SCORE_COLUMNS)}"
    )
    assert scores["terminal_confidence"].between(0, 1).all(), "Confidence out of [0,1]"
    assert scores["y_true"].isin([0, 1]).all(), "y_true not binary"
    assert scores["base_action"].isin(["escalate", "close_fp"]).all(), "Unknown base_action"

    # --- Write ---
    scores.to_parquet(out_dir / "scores.parquet", index=False, engine="pyarrow")
    scores.to_csv(out_dir / "scores.csv", index=False)

    # --- Summary ---
    summary_lines = [
        "=" * 60,
        "E0 — Score Dump Summary",
        "=" * 60,
        f"Total rows:           {len(scores)}",
        f"Regimes:              {sorted(scores['regime'].unique())}",
        f"Datasets:             {sorted(scores['dataset'].unique())}",
        f"Seeds (standard):     {sorted(scores.loc[scores['regime']=='standard', 'seed'].unique())}",
    ]
    for regime in sorted(scores["regime"].unique()):
        sub = scores[scores["regime"] == regime]
        be = sub[(sub["y_true"] == 0) & (sub["base_action"] == "escalate")]
        summary_lines += [
            f"\n--- Regime: {regime} ---",
            f"  Rows:                 {len(sub)}",
            f"  Benign-escalated:     {len(be)}",
            f"  Threat-escalated:     {len(sub[(sub['y_true']==1) & (sub['base_action']=='escalate')])}",
            f"  Benign-closed:        {len(sub[(sub['y_true']==0) & (sub['base_action']=='close_fp')])}",
            f"  Threat-closed (FN):   {len(sub[(sub['y_true']==1) & (sub['base_action']=='close_fp')])}",
            f"  Confidence stats:",
            f"    mean={sub['terminal_confidence'].mean():.4f}  "
            f"std={sub['terminal_confidence'].std():.4f}  "
            f"min={sub['terminal_confidence'].min():.4f}  "
            f"max={sub['terminal_confidence'].max():.4f}",
        ]

    summary = "\n".join(summary_lines)
    print(summary)
    with open(out_dir / "summary.txt", "w") as f:
        f.write(summary)

    print(f"\n[E0] Written to {out_dir}/")
    print(f"     scores.parquet  ({(out_dir / 'scores.parquet').stat().st_size:,} bytes)")
    print(f"     scores.csv")
    print(f"     summary.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="E0 — Episode-Level Score Dump (prerequisite for E1–E6)"
    )
    parser.add_argument(
        "--episode-logs", default="results/makaleA/episode_logs.csv",
        help="Path to standard episode_logs.csv (relative to project root)",
    )
    parser.add_argument(
        "--hard-logs", default="results/makaleA/hard/episode_logs.csv",
        help="Path to hardened episode_logs.csv (relative to project root)",
    )
    parser.add_argument(
        "--output-dir", default="results/E0_score_dump",
        help="Output directory (relative to project root)",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        root = get_project_root()
        print("=== DRY RUN: E0 — Score Dump ===")
        print(f"  Project root:     {root}")
        print(f"  Standard logs:    {root / args.episode_logs}")
        print(f"  Hardened logs:    {root / args.hard_logs}")
        print(f"  Output:           {root / args.output_dir}/scores.parquet")
        print(f"  Columns:          {SCORE_COLUMNS}")
        sys.exit(0)

    main(args)
