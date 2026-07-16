#!/usr/bin/env python3
"""
Q2 Revision — Shared Utilities.

All experiments (E0–E8) import from this module.
Key contract:
  - Conformal gate uses **strict >** (not >=).
  - θ̂ = ceil((1-α)(n_cal+1))-th order statistic (1-indexed, ascending).
  - Action strings are lowercase: 'escalate' / 'close_fp'.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Generator, List, Optional, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# matplotlib — non-interactive backend, IEEE-compatible defaults
# ---------------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SEEDS: List[int] = [42, 123, 256, 789, 1024, 2048, 3333, 4096, 5555, 7777]
ALPHA_SWEEP: List[float] = [0.01, 0.05, 0.10, 0.15, 0.20]

IEEE_SINGLE_COL: float = 3.5   # inches
IEEE_DOUBLE_COL: float = 7.0
FIG_DPI: int = 300

# Default paths (relative to project root)
DEFAULT_EPISODE_LOGS = "results/makaleA/episode_logs.csv"
DEFAULT_HARD_LOGS    = "results/makaleA/hard/episode_logs.csv"
DEFAULT_SCORES_PATH  = "results/E0_score_dump/scores.parquet"

SCORE_COLUMNS = [
    "seed", "dataset", "regime", "episode_id", "y_true",
    "base_action", "terminal_confidence",
    "llm_invoked", "llm_final_decision",
    "action_logits", "escalate_prob", "value_estimate",
]

# Colorblind-safe palette (Wong 2011 + custom picks)
METHOD_COLORS = {
    "conformal":        "#0072B2",   # blue
    "validation_tuned": "#E69F00",   # orange
    "fixed":            "#999999",   # grey
    "platt":            "#009E73",   # green
    "isotonic":         "#CC79A7",   # pink
    "temperature":      "#56B4E9",   # light blue
    "ungated":          "#D55E00",   # vermillion
    "llm_in_loop":      "#F0E442",   # yellow
}

METHOD_LABELS = {
    "conformal":        "Conformal (ours)",
    "validation_tuned": "Validation-tuned",
    "fixed":            "Fixed θ=0.65",
    "platt":            "Platt + threshold",
    "isotonic":         "Isotonic + threshold",
    "temperature":      "Temperature + threshold",
    "ungated":          "Ungated (base)",
    "llm_in_loop":      "LLM-in-loop (old)",
}


# ---------------------------------------------------------------------------
# Project root resolution
# ---------------------------------------------------------------------------

def get_project_root() -> Path:
    """Return the ThreatMind project root (two levels above this file)."""
    return Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Seed management
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    """Fix NumPy random seed for reproducibility."""
    np.random.seed(seed)


# ---------------------------------------------------------------------------
# Conformal threshold — THE core function
# ---------------------------------------------------------------------------

def compute_conformal_threshold(
    benign_escalated_scores: np.ndarray,
    alpha: float,
) -> float:
    """Compute conformal threshold θ̂.

    θ̂ = k-th order statistic (1-indexed, ascending) of benign-escalated
    confidence scores, where k = ceil((1 - α)(n + 1)).

    Gate applies **strict >**:
        final = ESCALATE  iff  base_action == escalate  AND  c > θ̂

    Guarantee:  P(X_{n+1} > θ̂) ≤ α   by exchangeability.
    Using strict > (not >=) avoids the +1/(n+1) relaxation from ties.

    Args:
        benign_escalated_scores: Confidence scores of benign episodes where
            the base policy decided ESCALATE. Shape (n,).
        alpha: Target FPR bound, e.g. 0.05.

    Returns:
        θ̂ (float).  Returns +inf if no benign-escalated scores exist
        Returns +inf if k > n (calibration set too small for this α).
    """
    scores = np.sort(np.asarray(benign_escalated_scores, dtype=float))
    n = len(scores)
    if n == 0:
        return float("inf")
    k = math.ceil((1 - alpha) * (n + 1))
    if k > n:
        return float("inf")
    if k < 1:
        k = 1
    return float(scores[k - 1])          # 0-indexed


# ---------------------------------------------------------------------------
# Gate application
# ---------------------------------------------------------------------------

def apply_gate(
    base_action: np.ndarray,
    confidence: np.ndarray,
    theta: float,
) -> np.ndarray:
    """Apply conformal gate with **strict >**.

    final = 'escalate'  iff  base_action == 'escalate'  AND  confidence > θ
    Otherwise 'close_fp'.

    Args:
        base_action: Array of 'escalate'/'close_fp' strings.
        confidence:  Array of float confidence scores, same length.
        theta:       Threshold.

    Returns:
        Array of final decisions ('escalate' / 'close_fp').
    """
    base_action = np.asarray(base_action)
    confidence  = np.asarray(confidence, dtype=float)
    return np.where(
        (base_action == "escalate") & (confidence > theta),
        "escalate",
        "close_fp",
    )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    y_true: np.ndarray,
    final_decision: np.ndarray,
) -> Dict[str, float]:
    """Compute FPR, TPR, F1, precision from final decisions.

    Args:
        y_true:          0 = benign, 1 = threat.
        final_decision:  'escalate' or 'close_fp'.

    Returns:
        Dict with keys: fpr, tpr, f1, precision, tp, fp, tn, fn.
    """
    y_true = np.asarray(y_true, dtype=int)
    pred   = np.asarray(final_decision) == "escalate"

    tp = int(np.sum(pred & (y_true == 1)))
    fp = int(np.sum(pred & (y_true == 0)))
    tn = int(np.sum(~pred & (y_true == 0)))
    fn = int(np.sum(~pred & (y_true == 1)))

    fpr       = fp / max(fp + tn, 1)
    tpr       = tp / max(tp + fn, 1)
    precision = tp / max(tp + fp, 1)
    recall    = tpr
    f1        = 2 * precision * recall / max(precision + recall, 1e-12)

    return {
        "fpr": fpr, "tpr": tpr, "f1": f1, "precision": precision,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


# ---------------------------------------------------------------------------
# Seed-based splitting (10-fold permutation)
# ---------------------------------------------------------------------------

def seed_permutation_splits(
    seeds: Optional[List[int]] = None,
    n_cal: int = 5,
    n_perm: int = 10,
    rng_seed: int = 42,
) -> Generator[Tuple[List[int], List[int]], None, None]:
    """Yield (cal_seeds, test_seeds) from permuted seed splits.

    Args:
        seeds:    List of seeds (default: SEEDS).
        n_cal:    Number of seeds in calibration set (default 5).
        n_perm:   Number of permutations (default 10).
        rng_seed: Seed for the permutation RNG (default 42).

    Yields:
        (cal_seeds, test_seeds) tuples.
    """
    if seeds is None:
        seeds = SEEDS
    rng = np.random.default_rng(rng_seed)
    for _ in range(n_perm):
        perm = rng.permutation(seeds).tolist()
        yield perm[:n_cal], perm[n_cal:]


# ---------------------------------------------------------------------------
# Filtering helpers
# ---------------------------------------------------------------------------

def get_benign_escalated(df: pd.DataFrame) -> pd.DataFrame:
    """Filter to benign episodes where base policy escalated."""
    return df[(df["y_true"] == 0) & (df["base_action"] == "escalate")]


def get_benign_escalated_scores(df: pd.DataFrame) -> np.ndarray:
    """Return confidence scores of benign-escalated episodes."""
    return get_benign_escalated(df)["terminal_confidence"].values


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_scores(
    scores_path: Optional[str] = None,
    regime: Optional[str] = "standard",
) -> pd.DataFrame:
    """Load scores.parquet, optionally filtered by regime.

    Args:
        scores_path: Path to scores.parquet. Defaults to
                     PROJECT_ROOT / DEFAULT_SCORES_PATH.
        regime:      Filter to this regime ('standard'/'hardened'). None=all.

    Returns:
        DataFrame with SCORE_COLUMNS.
    """
    if scores_path is None:
        scores_path = str(get_project_root() / DEFAULT_SCORES_PATH)
    p = Path(scores_path)
    if p.suffix == ".parquet":
        df = pd.read_parquet(p)
    else:
        df = pd.read_csv(p)
    if regime is not None:
        df = df[df["regime"] == regime].copy()
    return df


def ensure_dir(path: str | Path) -> Path:
    """Create directory (and parents) if needed, return Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_table(
    df: pd.DataFrame,
    path: str | Path,
    latex: bool = True,
    float_fmt: str = "%.4f",
) -> None:
    """Save DataFrame as CSV and optionally LaTeX (booktabs).

    Args:
        df:        DataFrame to save.
        path:      Output path (extension is replaced for csv/tex).
        latex:     If True, also write .tex with booktabs formatting.
        float_fmt: Float format string for LaTeX.
    """
    path = Path(path)
    ensure_dir(path.parent)

    # CSV
    df.to_csv(path.with_suffix(".csv"), index=False)

    # LaTeX with booktabs
    if latex:
        try:
            tex = df.to_latex(
                index=False,
                float_format=float_fmt,
                column_format="l" * len(df.columns),
            )
            # Manual booktabs: replace \hline → \midrule, add \toprule/\bottomrule
            lines = tex.split("\n")
            out = []
            hline_count = 0
            for line in lines:
                if "\\hline" in line:
                    hline_count += 1
                    if hline_count == 1:
                        out.append("\\toprule")
                    elif hline_count == 2:
                        out.append("\\midrule")
                    else:
                        out.append("\\bottomrule")
                else:
                    out.append(line)
            with open(path.with_suffix(".tex"), "w") as f:
                f.write("\n".join(out))
        except Exception:
            pass  # LaTeX export is best-effort


def save_figure(
    fig: matplotlib.figure.Figure,
    path: str | Path,
    dpi: int = FIG_DPI,
) -> None:
    """Save figure as both PDF and PNG, then close it.

    Args:
        fig:  Matplotlib figure.
        path: Output path (extension is replaced).
        dpi:  Resolution.
    """
    path = Path(path)
    ensure_dir(path.parent)
    fig.savefig(path.with_suffix(".pdf"), dpi=dpi, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def fmt_mean_std(values, fmt: str = ".4f") -> str:
    """Format a list of floats as 'mean ± std'."""
    arr = np.asarray(values, dtype=float)
    return f"{arr.mean():{fmt}} ± {arr.std():{fmt}}"
