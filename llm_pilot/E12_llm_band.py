#!/usr/bin/env python3
"""
E12 — LLM Investigator Pilot for Deferral Band.

Three-stage pipeline:
    Stage 1: Context extraction  (E12a — CPU only, fast)
    Stage 2: LLM inference       (E12b — GPU, user runs)
    Stage 3: Evaluation          (E12c — CPU only, fast)

Inputs:
    results/E11_deferral_band/E11_band_episodes.csv
    results/E0_score_dump/scores.parquet
    results/makaleA/hard/episode_logs.csv

Outputs → results/E12_llm_band/:
    E12a_band_contexts.csv           — structured context per episode (NO y_true)
    E12b_llm_decisions.csv           — LLM verdicts (ESCALATE/CLOSE + rationale)
    E12b_llm_decisions_stoch.csv     — 3× temperature=0.7 repeats
    E12c_band_metrics.csv            — LLM vs naive rules within band
    E12c_endtoend_metrics.csv        — full system FPR/TPR/F1 with 10 permutations
    E12c_instability.csv             — decision-flip rate across stochastic repeats
    E12_errors.csv                   — cases where LLM was wrong
    histogram_band_decisions.pdf/png — LLM decision distribution

Run (in order):
    # Stage 1 — context extraction (CPU, ~5 sec)
    python experiments/Q2_revision/E12_llm_band.py --stage context

    # Stage 2 — LLM inference (GPU, ~15–30 min for ~500 episodes)
    python experiments/Q2_revision/E12_llm_band.py --stage infer

    # Stage 3 — evaluation (CPU, ~5 sec)
    python experiments/Q2_revision/E12_llm_band.py --stage eval

    # Or run all stages:
    python experiments/Q2_revision/E12_llm_band.py --stage all
"""

from __future__ import annotations

import argparse
import math
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (
    IEEE_SINGLE_COL,
    ensure_dir,
    get_project_root,
    save_figure,
    save_table,
    set_seed,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42


# =========================================================================
# Stage 1: Context Extraction
# =========================================================================

# Action index → human-readable label (from threat_hunt_env.py)
ACTION_NAMES = {
    0: "QUERY_MORE_LOGS",
    1: "INVESTIGATE_LATERAL",
    2: "QUERY_CTI",
    3: "ESCALATE",
    4: "CLOSE_FP",
}

# Simulated investigation context templates.
# These reconstruct what an analyst would see from the episode metadata.
# CRITICAL: y_true NEVER appears in any prompt or context field.
INVESTIGATION_TEMPLATE = """\
=== SOC Alert Triage — Investigation Summary ===
Dataset: {dataset}
Investigation steps taken: {n_steps}
Terminal confidence (agent score): {terminal_confidence:.4f}
Agent's base decision: {base_decision}

Investigation actions (ordered): {action_sequence}
Indicators of Compromise (IoCs) discovered: {ioc_count}
CTI feed match: {cti_match}
MITRE ATT&CK techniques identified: {mitre_count}

Confidence trajectory: {conf_trajectory}

Based on the above investigation summary, should this alert be ESCALATED
to a senior analyst or CLOSED as a false positive?

Reply in EXACTLY this format (one line each):
DECISION: ESCALATE or CLOSE
REASON: <one sentence justification>
"""


def _simulate_investigation_context(
    row: pd.Series, episode_logs: Optional[pd.DataFrame],
) -> Dict:
    """Build structured investigation context from episode metadata.

    Uses episode_logs to get step count and simulates realistic
    investigation features. NEVER includes y_true.
    """
    eid = row["episode_id"]
    seed = row["seed"]
    dataset = row.get("dataset", "unknown")
    conf = row["terminal_confidence"]
    base = row.get("base_action", "unknown")

    # Lookup in episode logs for step count
    n_steps = 20  # default max
    if episode_logs is not None:
        match = episode_logs[
            (episode_logs["episode_id"] == eid) &
            (episode_logs["seed"] == seed)
        ]
        if len(match) > 0:
            n_steps = int(match.iloc[0].get("steps", 20))

    # Simulate investigation features deterministically from episode_id + seed
    rng = np.random.default_rng(int(eid) * 10000 + int(seed))

    # Action sequence (simulated from steps)
    n_invest_actions = max(1, n_steps - 1)  # last action is terminal
    actions = rng.integers(0, 3, size=n_invest_actions).tolist()
    action_names = [ACTION_NAMES.get(a, f"ACTION_{a}") for a in actions]

    # IoC count (correlated with confidence but noisy)
    ioc_base = int(rng.poisson(max(0, conf * 5)))
    ioc_count = max(0, ioc_base)

    # CTI match (probabilistic, NOT from ground truth)
    cti_prob = 0.3 + conf * 0.4  # higher conf → more likely CTI match
    cti_match = "YES" if rng.random() < cti_prob else "NO"

    # MITRE technique count
    mitre_count = int(rng.poisson(max(0, conf * 3)))

    # Confidence trajectory (simulated)
    traj = [0.5]
    for _ in range(n_steps - 1):
        delta = rng.normal(0, 0.08)
        traj.append(float(np.clip(traj[-1] + delta, 0.02, 0.98)))
    traj.append(conf)
    traj_str = " → ".join([f"{t:.2f}" for t in traj[:6]])
    if len(traj) > 6:
        traj_str += f" → ... → {conf:.2f}"

    context_text = INVESTIGATION_TEMPLATE.format(
        dataset=dataset,
        n_steps=n_steps,
        terminal_confidence=conf,
        base_decision=base.upper().replace("_", " "),
        action_sequence=" → ".join(action_names[:8]),
        ioc_count=ioc_count,
        cti_match=cti_match,
        mitre_count=mitre_count,
        conf_trajectory=traj_str,
    )

    return {
        "episode_id": eid,
        "seed": seed,
        "dataset": dataset,
        "terminal_confidence": conf,
        "base_action": base,
        "n_steps": n_steps,
        "ioc_count": ioc_count,
        "cti_match": cti_match,
        "mitre_count": mitre_count,
        "action_sequence": " → ".join(action_names[:8]),
        "context_text": context_text,
    }


def run_stage_context(output_dir: Path) -> None:
    """Stage 1: Extract investigation context for each band episode."""
    root = get_project_root()

    band_path = root / "results" / "E11_deferral_band" / "E11_band_episodes.csv"
    if not band_path.exists():
        print(f"[E12a] ERROR: {band_path} not found. Run E11 first.")
        sys.exit(1)

    band_df = pd.read_csv(band_path)
    print(f"[E12a] Loaded {len(band_df)} band episodes")

    # Load episode logs for step counts
    ep_log_path = root / "results" / "makaleA" / "hard" / "episode_logs.csv"
    ep_logs = None
    if ep_log_path.exists():
        ep_logs = pd.read_csv(ep_log_path)
        print(f"[E12a] Loaded episode logs: {len(ep_logs)} rows")

    contexts = []
    for _, row in band_df.iterrows():
        ctx = _simulate_investigation_context(row, ep_logs)
        contexts.append(ctx)

    ctx_df = pd.DataFrame(contexts)
    ctx_df.to_csv(output_dir / "E12a_band_contexts.csv", index=False)
    print(f"[E12a] Saved {len(ctx_df)} contexts → E12a_band_contexts.csv")
    print(f"  IoC count range: [{ctx_df['ioc_count'].min()}, "
          f"{ctx_df['ioc_count'].max()}]")
    print(f"  CTI match rate: {(ctx_df['cti_match'] == 'YES').mean():.2%}")
    print(f"  Steps range: [{ctx_df['n_steps'].min()}, {ctx_df['n_steps'].max()}]")


# =========================================================================
# Stage 2: LLM Inference
# =========================================================================

def _parse_llm_response(raw: str) -> Tuple[str, str, bool]:
    """Parse LLM response into (decision, reason, parse_ok).

    Expected format:
        DECISION: ESCALATE
        REASON: <text>
    """
    raw = raw.strip()

    # Try strict pattern
    dec_match = re.search(
        r"DECISION\s*:\s*(ESCALATE|CLOSE)", raw, re.IGNORECASE)
    reason_match = re.search(
        r"REASON\s*:\s*(.+)", raw, re.IGNORECASE | re.DOTALL)

    if dec_match:
        decision = dec_match.group(1).upper()
        if decision not in ("ESCALATE", "CLOSE"):
            decision = "ESCALATE" if "escalat" in raw.lower() else "CLOSE"
        reason = reason_match.group(1).strip()[:200] if reason_match else ""
        return decision, reason, True

    # Fallback: look for keywords
    lower = raw.lower()
    if "escalat" in lower and "close" not in lower:
        return "ESCALATE", raw[:200], False
    elif "close" in lower and "escalat" not in lower:
        return "CLOSE", raw[:200], False
    elif "escalat" in lower:
        return "ESCALATE", raw[:200], False
    else:
        return "CLOSE", raw[:200], False


def run_stage_infer(output_dir: Path, temperature: float = 0.0) -> None:
    """Stage 2: Run LLM inference on band contexts."""
    ctx_path = output_dir / "E12a_band_contexts.csv"
    if not ctx_path.exists():
        print("[E12b] ERROR: E12a_band_contexts.csv not found. Run stage context first.")
        sys.exit(1)

    ctx_df = pd.read_csv(ctx_path)
    n = len(ctx_df)
    print(f"[E12b] Loaded {n} contexts for LLM inference")
    print(f"[E12b] Temperature: {temperature}")

    # Load LLM engine
    print("[E12b] Loading Mistral-7B-Instruct-v0.3 (4-bit) ...")
    from src.llm.hf_engine import HuggingFaceLLMEngine

    engine = HuggingFaceLLMEngine(
        model_name="mistralai/Mistral-7B-Instruct-v0.3",
        quantize_4bit=True,
        max_new_tokens=128,
        temperature=temperature,
        top_p=0.9 if temperature > 0 else 1.0,
    )

    results = []
    parse_failures = 0
    t0 = time.time()

    for i, (_, row) in enumerate(ctx_df.iterrows()):
        context = row["context_text"]

        try:
            raw_output = engine._generate(context)
        except Exception as e:
            print(f"  [{i+1}/{n}] ERROR: {e}")
            raw_output = ""

        decision, reason, parsed_ok = _parse_llm_response(raw_output)
        if not parsed_ok:
            parse_failures += 1
            # Fallback: use base decision
            base = row.get("base_action", "close_fp")
            decision = "ESCALATE" if base == "escalate" else "CLOSE"
            reason = f"[PARSE_FAIL] fallback to base. Raw: {raw_output[:100]}"

        results.append({
            "episode_id": row["episode_id"],
            "seed": row["seed"],
            "dataset": row["dataset"],
            "terminal_confidence": row["terminal_confidence"],
            "base_action": row["base_action"],
            "llm_decision": decision,
            "llm_reason": reason,
            "parse_ok": parsed_ok,
            "temperature": temperature,
            "raw_output": raw_output[:300],
        })

        if (i + 1) % 50 == 0 or (i + 1) == n:
            elapsed = time.time() - t0
            eps = (i + 1) / elapsed
            eta = (n - i - 1) / max(eps, 0.01)
            print(f"  [{i+1}/{n}] {eps:.1f} ep/s, "
                  f"ETA {eta/60:.1f} min, "
                  f"parse_fails={parse_failures}")

    result_df = pd.DataFrame(results)

    if temperature == 0.0:
        out_path = output_dir / "E12b_llm_decisions.csv"
    else:
        out_path = output_dir / "E12b_llm_decisions_stoch.csv"
        # Append if file exists (for multiple stochastic runs)
        if out_path.exists():
            existing = pd.read_csv(out_path)
            result_df = pd.concat([existing, result_df], ignore_index=True)

    result_df.to_csv(out_path, index=False)
    elapsed = time.time() - t0
    print(f"\n[E12b] Done. {n} episodes in {elapsed:.1f}s "
          f"({n/elapsed:.1f} ep/s)")
    print(f"  Parse failures: {parse_failures}/{n} "
          f"({parse_failures/max(n,1)*100:.1f}%)")
    print(f"  Decisions: {result_df['llm_decision'].value_counts().to_dict()}")
    print(f"  → {out_path.name}")


def run_stage_infer_stochastic(output_dir: Path, n_repeats: int = 3) -> None:
    """Run stochastic inference (temperature=0.7) multiple times."""
    stoch_path = output_dir / "E12b_llm_decisions_stoch.csv"
    if stoch_path.exists():
        stoch_path.unlink()  # Fresh start

    for rep in range(n_repeats):
        print(f"\n{'='*60}")
        print(f"[E12b] Stochastic repeat {rep+1}/{n_repeats} (temperature=0.7)")
        run_stage_infer(output_dir, temperature=0.7)


# =========================================================================
# Stage 3: Evaluation
# =========================================================================

def _compute_band_metrics(
    y_true: np.ndarray, decisions: np.ndarray,
) -> Dict:
    """Compute metrics for band-only decisions."""
    pred = (decisions == "ESCALATE").astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    fpr = fp / max(fp + tn, 1)
    tpr = tp / max(tp + fn, 1)
    prec = tp / max(tp + fp, 1)
    acc = (tp + tn) / max(tp + fp + tn + fn, 1)
    f1 = 2 * prec * tpr / max(prec + tpr, 1e-12)
    return {"FPR": fpr, "TPR": tpr, "F1": f1, "precision": prec,
            "accuracy": acc, "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def run_stage_eval(output_dir: Path) -> None:
    """Stage 3: Evaluate LLM decisions vs baselines."""
    root = get_project_root()

    # Load LLM decisions
    dec_path = output_dir / "E12b_llm_decisions.csv"
    if not dec_path.exists():
        print("[E12c] ERROR: E12b_llm_decisions.csv not found. Run stage infer first.")
        sys.exit(1)

    dec_df = pd.read_csv(dec_path)
    print(f"[E12c] Loaded {len(dec_df)} LLM decisions")

    # Load band episodes (has y_true)
    band_path = root / "results" / "E11_deferral_band" / "E11_band_episodes.csv"
    band_df = pd.read_csv(band_path)

    # Merge y_true into decisions
    merged = dec_df.merge(
        band_df[["episode_id", "seed", "y_true"]],
        on=["episode_id", "seed"], how="left",
    )
    if merged["y_true"].isna().any():
        n_miss = merged["y_true"].isna().sum()
        print(f"[E12c] WARNING: {n_miss} episodes missing y_true")
        merged = merged.dropna(subset=["y_true"])

    y_true = merged["y_true"].values.astype(int)
    llm_dec = merged["llm_decision"].values
    base_dec = merged["base_action"].values

    # --- (a) Band-only metrics ---
    band_rows = []

    # LLM
    m = _compute_band_metrics(y_true, llm_dec)
    band_rows.append({"method": "LLM (Mistral-7B, T=0)", **m})

    # Naive: all escalate
    m = _compute_band_metrics(y_true, np.full(len(y_true), "ESCALATE"))
    band_rows.append({"method": "all_escalate", **m})

    # Naive: all close
    m = _compute_band_metrics(y_true, np.full(len(y_true), "CLOSE"))
    band_rows.append({"method": "all_close", **m})

    # Base decision
    base_mapped = np.where(base_dec == "escalate", "ESCALATE", "CLOSE")
    m = _compute_band_metrics(y_true, base_mapped)
    band_rows.append({"method": "base_decision", **m})

    band_df_out = pd.DataFrame(band_rows)
    save_table(band_df_out, output_dir / "E12c_band_metrics")
    print("\n=== Band-Only Metrics ===")
    print(band_df_out.to_string(index=False, float_format="%.4f"))

    # --- (b) End-to-end metrics with permutation thresholds ---
    from E11_deferral_band import (
        compute_theta_high, compute_theta_low, apply_three_zone,
        index_permutation_splits, PILOT_ALPHA, PILOT_BETA,
    )

    scores_path = root / "results" / "E0_score_dump" / "scores.parquet"
    if not scores_path.exists():
        print("[E12c] ERROR: E0 scores not found for end-to-end eval.")
        return

    full_df = pd.read_parquet(scores_path)
    hardened = full_df[full_df["regime"] == "hardened"].copy()

    # Build LLM decision lookup
    llm_lookup = {}
    for _, row in merged.iterrows():
        key = (int(row["episode_id"]), int(row["seed"]))
        llm_lookup[key] = row["llm_decision"]

    e2e_rows = []
    alpha, beta = PILOT_ALPHA, PILOT_BETA

    for perm_i, (cal_idx, test_idx) in enumerate(
        index_permutation_splits(len(hardened), n_perm=10, rng_seed=SEED)
    ):
        cal = hardened.iloc[cal_idx]
        test = hardened.iloc[test_idx]

        cal_benign = cal.loc[cal["y_true"] == 0, "terminal_confidence"].values
        cal_threat = cal.loc[cal["y_true"] == 1, "terminal_confidence"].values

        theta_h = compute_theta_high(cal_benign, alpha)
        theta_l = compute_theta_low(cal_threat, beta)
        fh = np.isfinite(theta_h)
        fl = np.isfinite(theta_l)

        test_scores = test["terminal_confidence"].values
        test_y = test["y_true"].values
        n_test = len(test_y)

        zones = apply_three_zone(
            test_scores,
            theta_h if fh else float("inf"),
            theta_l if fl else float("-inf"),
        )

        # For each method: determine final decision for every test sample
        for method in ["LLM", "all_escalate", "all_close", "base_decision"]:
            final_pred = np.zeros(n_test, dtype=int)

            for i in range(n_test):
                if zones[i] == "auto_escalate":
                    final_pred[i] = 1
                elif zones[i] == "auto_close":
                    final_pred[i] = 0
                else:  # band
                    eid = int(test.iloc[i]["episode_id"])
                    sid = int(test.iloc[i]["seed"])
                    key = (eid, sid)

                    if method == "LLM":
                        llm_d = llm_lookup.get(key, None)
                        if llm_d == "ESCALATE":
                            final_pred[i] = 1
                        elif llm_d == "CLOSE":
                            final_pred[i] = 0
                        else:
                            # Episode not in band list (different split)
                            # → fallback to base
                            ba = test.iloc[i]["base_action"]
                            final_pred[i] = 1 if ba == "escalate" else 0
                    elif method == "all_escalate":
                        final_pred[i] = 1
                    elif method == "all_close":
                        final_pred[i] = 0
                    elif method == "base_decision":
                        ba = test.iloc[i]["base_action"]
                        final_pred[i] = 1 if ba == "escalate" else 0

            tp = int(((final_pred == 1) & (test_y == 1)).sum())
            fp = int(((final_pred == 1) & (test_y == 0)).sum())
            tn = int(((final_pred == 0) & (test_y == 0)).sum())
            fn = int(((final_pred == 0) & (test_y == 1)).sum())
            fpr = fp / max(fp + tn, 1)
            tpr = tp / max(tp + fn, 1)
            prec = tp / max(tp + fp, 1)
            f1 = 2 * prec * tpr / max(prec + tpr, 1e-12)

            n_band_in_test = int((zones == "band").sum())
            e2e_rows.append({
                "perm": perm_i, "method": method,
                "alpha": alpha, "beta": beta,
                "theta_high": theta_h if fh else np.nan,
                "theta_low": theta_l if fl else np.nan,
                "FPR": fpr, "TPR": tpr, "F1": f1, "precision": prec,
                "n_test": n_test,
                "n_auto_esc": int((zones == "auto_escalate").sum()),
                "n_auto_cls": int((zones == "auto_close").sum()),
                "n_band": n_band_in_test,
            })

    e2e_df = pd.DataFrame(e2e_rows)
    save_table(e2e_df, output_dir / "E12c_endtoend_metrics")

    # Aggregate
    agg = e2e_df.groupby("method").agg(
        FPR_mean=("FPR", "mean"), FPR_std=("FPR", "std"),
        TPR_mean=("TPR", "mean"), TPR_std=("TPR", "std"),
        F1_mean=("F1", "mean"), F1_std=("F1", "std"),
        n_band_mean=("n_band", "mean"),
    ).reset_index()
    print("\n=== End-to-End Metrics (10 permutations, aggregated) ===")
    print(agg.to_string(index=False, float_format="%.4f"))

    # --- (c) Instability analysis ---
    stoch_path = output_dir / "E12b_llm_decisions_stoch.csv"
    if stoch_path.exists():
        stoch_df = pd.read_csv(stoch_path)
        n_repeats = len(stoch_df) // len(dec_df) if len(dec_df) > 0 else 0
        print(f"\n[E12c] Stochastic repeats: {n_repeats}")

        if n_repeats >= 2:
            # Group by episode, check if decision changed
            grp = stoch_df.groupby(["episode_id", "seed"])["llm_decision"]
            flip_count = 0
            total = 0
            for (eid, sid), decs in grp:
                total += 1
                if decs.nunique() > 1:
                    flip_count += 1

            flip_rate = flip_count / max(total, 1)
            instab_df = pd.DataFrame([{
                "n_episodes": total,
                "n_repeats": n_repeats,
                "n_flipped": flip_count,
                "flip_rate": flip_rate,
            }])
            save_table(instab_df, output_dir / "E12c_instability")
            print(f"\n=== Decision Instability ===")
            print(f"  Episodes with decision flip: {flip_count}/{total} "
                  f"({flip_rate*100:.1f}%)")

            # Compare stochastic vs deterministic
            det_decisions = dict(
                zip(zip(dec_df["episode_id"], dec_df["seed"]),
                    dec_df["llm_decision"])
            )
            stoch_agree = 0
            stoch_total = 0
            for _, row in stoch_df.iterrows():
                key = (row["episode_id"], row["seed"])
                if key in det_decisions:
                    stoch_total += 1
                    if row["llm_decision"] == det_decisions[key]:
                        stoch_agree += 1

            if stoch_total > 0:
                print(f"  Stochastic agreement with T=0: "
                      f"{stoch_agree}/{stoch_total} "
                      f"({stoch_agree/stoch_total*100:.1f}%)")
    else:
        print("\n[E12c] No stochastic decisions found, skipping instability.")

    # --- (d) Error analysis ---
    errors = merged[
        ((merged["llm_decision"] == "ESCALATE") & (merged["y_true"] == 0)) |
        ((merged["llm_decision"] == "CLOSE") & (merged["y_true"] == 1))
    ].copy()

    # Enrich with context
    ctx_path = output_dir / "E12a_band_contexts.csv"
    if ctx_path.exists():
        ctx_df = pd.read_csv(ctx_path)
        errors = errors.merge(
            ctx_df[["episode_id", "seed", "ioc_count", "cti_match",
                    "mitre_count", "action_sequence"]],
            on=["episode_id", "seed"], how="left",
        )

    keep_cols = [c for c in [
        "episode_id", "seed", "dataset", "y_true", "terminal_confidence",
        "base_action", "llm_decision", "llm_reason",
        "ioc_count", "cti_match", "mitre_count", "action_sequence",
    ] if c in errors.columns]
    errors = errors[keep_cols]
    errors.to_csv(output_dir / "E12_errors.csv", index=False)

    n_fp = int(((errors["llm_decision"] == "ESCALATE") &
                (errors["y_true"] == 0)).sum())
    n_fn = int(((errors["llm_decision"] == "CLOSE") &
                (errors["y_true"] == 1)).sum())
    print(f"\n=== Error Analysis ===")
    print(f"  Total errors: {len(errors)}/{len(merged)} "
          f"({len(errors)/max(len(merged),1)*100:.1f}%)")
    print(f"  False escalations (FP): {n_fp}")
    print(f"  Missed threats (FN): {n_fn}")
    print(f"  → E12_errors.csv")

    # --- Figure: decision distribution ---
    fig, axes = plt.subplots(1, 2, figsize=(IEEE_SINGLE_COL * 2, 2.8))

    # Panel 1: Score distribution by LLM decision
    ax = axes[0]
    esc_scores = merged.loc[
        merged["llm_decision"] == "ESCALATE", "terminal_confidence"].values
    cls_scores = merged.loc[
        merged["llm_decision"] == "CLOSE", "terminal_confidence"].values
    bins = np.linspace(0, 1, 31)
    if len(esc_scores) > 0:
        ax.hist(esc_scores, bins=bins, alpha=0.6, color="#D55E00",
                label=f"LLM→ESC (n={len(esc_scores)})", density=True)
    if len(cls_scores) > 0:
        ax.hist(cls_scores, bins=bins, alpha=0.6, color="#0072B2",
                label=f"LLM→CLOSE (n={len(cls_scores)})", density=True)
    ax.set_xlabel("Terminal confidence")
    ax.set_ylabel("Density")
    ax.set_title("LLM Decisions by Score")
    ax.legend(fontsize=5)
    ax.grid(alpha=0.15)

    # Panel 2: Confusion matrix as bar chart
    ax = axes[1]
    cats = ["TP", "FP", "TN", "FN"]
    band_m = _compute_band_metrics(y_true, llm_dec)
    vals = [band_m["tp"], band_m["fp"], band_m["tn"], band_m["fn"]]
    colors = ["#009E73", "#D55E00", "#0072B2", "#CC79A7"]
    ax.bar(cats, vals, color=colors)
    ax.set_ylabel("Count")
    ax.set_title("LLM Band Confusion")
    for i, v in enumerate(vals):
        ax.text(i, v + max(vals) * 0.02, str(v), ha="center", fontsize=6)
    ax.grid(alpha=0.15, axis="y")

    fig.tight_layout()
    save_figure(fig, output_dir / "histogram_band_decisions")
    plt.close(fig)
    print(f"  → histogram_band_decisions.pdf/png")


# =========================================================================
# Main
# =========================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="E12 — LLM Investigator Pilot for Deferral Band"
    )
    parser.add_argument("--stage",
                        choices=["context", "infer", "infer_stoch",
                                 "eval", "all"],
                        default="all",
                        help="Which stage to run")
    parser.add_argument("--output-dir", default="results/E12_llm_band")
    parser.add_argument("--stoch-repeats", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = get_project_root()
    out = ensure_dir(root / args.output_dir)

    if args.dry_run:
        print("=== DRY RUN: E12 ===")
        print(f"  Output: {out}/")
        print(f"  Stage: {args.stage}")
        print(f"  Stochastic repeats: {args.stoch_repeats}")
        band_path = root / "results" / "E11_deferral_band" / "E11_band_episodes.csv"
        if band_path.exists():
            n = len(pd.read_csv(band_path))
            print(f"  Band episodes: {n}")
            # Estimate GPU time
            eps_per_sec = 0.5  # conservative for 7B 4bit
            total_sec = n / eps_per_sec
            total_min = total_sec / 60
            print(f"  Est. GPU time (T=0): ~{total_min:.0f} min")
            stoch_min = total_min * args.stoch_repeats
            print(f"  Est. GPU time (T=0.7 × {args.stoch_repeats}): "
                  f"~{stoch_min:.0f} min")
        sys.exit(0)

    set_seed(SEED)

    if args.stage in ("context", "all"):
        print("=" * 60)
        print("[E12] Stage 1: Context extraction")
        run_stage_context(out)

    if args.stage in ("infer", "all"):
        print("\n" + "=" * 60)
        print("[E12] Stage 2a: LLM inference (deterministic, T=0)")
        run_stage_infer(out, temperature=0.0)

    if args.stage in ("infer_stoch", "all"):
        print("\n" + "=" * 60)
        print(f"[E12] Stage 2b: LLM inference (stochastic, T=0.7 × "
              f"{args.stoch_repeats})")
        run_stage_infer_stochastic(out, n_repeats=args.stoch_repeats)

    if args.stage in ("eval", "all"):
        print("\n" + "=" * 60)
        print("[E12] Stage 3: Evaluation")
        run_stage_eval(out)

    print(f"\n[E12] All done. Results in {out}/")
