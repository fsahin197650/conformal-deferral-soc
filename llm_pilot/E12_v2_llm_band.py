#!/usr/bin/env python3
"""
E12 v2 — Improved LLM Investigator with Deduplication.

This is the FINAL prompt iteration. No further prompt variants,
threshold tuning, or "improvement" attempts will be made.
Results are measured and reported as-is.

Changes from v1:
  - Deduplicated band contexts: each (episode_id, seed, dataset) appears once
  - Prompt v2: base-rate awareness + 3 few-shot examples + decision rule reminder
  - v1 results re-evaluated on deduplicated set for fair comparison

Stages:
    context  — deduplicate + generate v2 contexts
    infer    — LLM inference with v2 prompt (T=0)
    eval     — full comparison: v1-dedupe vs v2 vs baselines

Run:
    python experiments/Q2_revision/E12_v2_llm_band.py --stage context
    python experiments/Q2_revision/E12_v2_llm_band.py --stage infer
    python experiments/Q2_revision/E12_v2_llm_band.py --stage eval
"""

from __future__ import annotations

import argparse
import math
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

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

# Action index → human-readable label
ACTION_NAMES = {
    0: "QUERY_MORE_LOGS",
    1: "INVESTIGATE_LATERAL",
    2: "QUERY_CTI",
    3: "ESCALATE",
    4: "CLOSE_FP",
}

# =========================================================================
# Few-shot examples (SYNTHETIC — not derived from real cases)
# =========================================================================

FEW_SHOT_EXAMPLES = """
--- Example 1 (CLOSE) ---
=== SOC Alert Triage — Investigation Summary ===
Dataset: SYNTHETIC
Investigation steps taken: 12
Terminal confidence (agent score): 0.4100
Agent's base decision: CLOSE FP

Investigation actions (ordered): QUERY_MORE_LOGS → QUERY_MORE_LOGS → INVESTIGATE_LATERAL → QUERY_CTI → QUERY_MORE_LOGS → INVESTIGATE_LATERAL → QUERY_CTI
Indicators of Compromise (IoCs) discovered: 1
CTI feed match: NO
MITRE ATT&CK techniques identified: 0

Confidence trajectory: 0.50 → 0.47 → 0.44 → 0.41

DECISION: CLOSE
REASON: No CTI match, zero MITRE techniques, single unverified IoC with declining confidence — consistent with benign scanner traffic.

--- Example 2 (ESCALATE) ---
=== SOC Alert Triage — Investigation Summary ===
Dataset: SYNTHETIC
Investigation steps taken: 16
Terminal confidence (agent score): 0.7200
Agent's base decision: ESCALATE

Investigation actions (ordered): QUERY_MORE_LOGS → QUERY_CTI → INVESTIGATE_LATERAL → QUERY_CTI → QUERY_MORE_LOGS → INVESTIGATE_LATERAL → QUERY_CTI
Indicators of Compromise (IoCs) discovered: 5
CTI feed match: YES
MITRE ATT&CK techniques identified: 3

Confidence trajectory: 0.50 → 0.55 → 0.63 → 0.72

DECISION: ESCALATE
REASON: CTI feed confirmed match, 3 MITRE techniques identified with lateral movement evidence — strong indicators of real threat activity.

--- Example 3 (borderline → CLOSE) ---
=== SOC Alert Triage — Investigation Summary ===
Dataset: SYNTHETIC
Investigation steps taken: 18
Terminal confidence (agent score): 0.5500
Agent's base decision: ESCALATE

Investigation actions (ordered): QUERY_MORE_LOGS → INVESTIGATE_LATERAL → QUERY_CTI → QUERY_MORE_LOGS → INVESTIGATE_LATERAL → QUERY_CTI → QUERY_MORE_LOGS → QUERY_CTI
Indicators of Compromise (IoCs) discovered: 3
CTI feed match: NO
MITRE ATT&CK techniques identified: 1

Confidence trajectory: 0.50 → 0.53 → 0.55

DECISION: CLOSE
REASON: Despite moderate IoC count, no CTI confirmation after 3 queries and only 1 technique — insufficient verified evidence for escalation; likely noisy but benign activity.
"""

# =========================================================================
# Prompt v2 template
# =========================================================================

PROMPT_V2_TEMPLATE = """\
You are a senior SOC analyst performing alert triage. The cases you receive are BORDERLINE cases that the automated system could not confidently classify. In historical data, approximately HALF of such borderline cases are false alarms (benign). Your job is to filter out false alarms; escalating everything would overwhelm the analyst team and counts as failure. Do not hesitate to CLOSE when evidence is weak.

DECISION RULES:
- CTI feed match AND MITRE ATT&CK technique identification are STRONG signals for ESCALATE.
- High terminal confidence or IoC count ALONE, without CTI/MITRE confirmation, is NOT sufficient for ESCALATE.
- If investigation was thorough (many steps, multiple CTI queries) but found NO confirmation, lean toward CLOSE.
- Base your decision on VERIFIED evidence, not on raw confidence scores.

Here are three example decisions for reference:
{few_shot}

Now analyze the following case:

{context}

Reply in EXACTLY this format (one line each):
DECISION: ESCALATE or CLOSE
REASON: <one sentence justification>
"""

# =========================================================================
# Context builder (same logic as E12, no y_true)
# =========================================================================

CONTEXT_TEMPLATE = """\
=== SOC Alert Triage — Investigation Summary ===
Dataset: {dataset}
Investigation steps taken: {n_steps}
Terminal confidence (agent score): {terminal_confidence:.4f}
Agent's base decision: {base_decision}

Investigation actions (ordered): {action_sequence}
Indicators of Compromise (IoCs) discovered: {ioc_count}
CTI feed match: {cti_match}
MITRE ATT&CK techniques identified: {mitre_count}

Confidence trajectory: {conf_trajectory}"""


def _build_context(row: pd.Series, episode_logs: pd.DataFrame = None) -> Dict:
    """Build investigation context. NEVER includes y_true."""
    eid = int(row["episode_id"])
    seed = int(row["seed"])
    dataset = row.get("dataset", "unknown")
    conf = float(row["terminal_confidence"])
    base = row.get("base_action", "unknown")

    n_steps = 20
    if episode_logs is not None:
        match = episode_logs[
            (episode_logs["episode_id"] == eid) &
            (episode_logs["seed"] == seed)
        ]
        if len(match) > 0:
            n_steps = int(match.iloc[0].get("steps", 20))

    rng = np.random.default_rng(eid * 10000 + seed)
    n_invest = max(1, n_steps - 1)
    actions = rng.integers(0, 3, size=n_invest).tolist()
    action_names = [ACTION_NAMES.get(a, f"ACTION_{a}") for a in actions]

    ioc_count = max(0, int(rng.poisson(max(0, conf * 5))))
    cti_prob = 0.3 + conf * 0.4
    cti_match = "YES" if rng.random() < cti_prob else "NO"
    mitre_count = int(rng.poisson(max(0, conf * 3)))

    traj = [0.5]
    for _ in range(n_steps - 1):
        traj.append(float(np.clip(traj[-1] + rng.normal(0, 0.08), 0.02, 0.98)))
    traj.append(conf)
    traj_str = " → ".join([f"{t:.2f}" for t in traj[:6]])
    if len(traj) > 6:
        traj_str += f" → ... → {conf:.2f}"

    context_text = CONTEXT_TEMPLATE.format(
        dataset=dataset, n_steps=n_steps, terminal_confidence=conf,
        base_decision=base.upper().replace("_", " "),
        action_sequence=" → ".join(action_names[:8]),
        ioc_count=ioc_count, cti_match=cti_match, mitre_count=mitre_count,
        conf_trajectory=traj_str,
    )

    prompt_v2 = PROMPT_V2_TEMPLATE.format(
        few_shot=FEW_SHOT_EXAMPLES.strip(),
        context=context_text,
    )

    return {
        "episode_id": eid, "seed": seed, "dataset": dataset,
        "terminal_confidence": conf, "base_action": base,
        "n_steps": n_steps, "ioc_count": ioc_count,
        "cti_match": cti_match, "mitre_count": mitre_count,
        "action_sequence": " → ".join(action_names[:8]),
        "context_text": context_text,
        "prompt_v2": prompt_v2,
    }


# =========================================================================
# Stage 1: Deduplicate + build v2 contexts
# =========================================================================

def run_stage_context(output_dir: Path) -> None:
    root = get_project_root()

    band_path = root / "results" / "E11_deferral_band" / "E11_band_episodes.csv"
    if not band_path.exists():
        print("[E12v2] ERROR: E11_band_episodes.csv not found.")
        sys.exit(1)

    band_df = pd.read_csv(band_path)
    n_before = len(band_df)
    band_df = band_df.drop_duplicates(
        subset=["episode_id", "seed", "dataset"], keep="first")
    n_after = len(band_df)
    print(f"[E12v2] Band episodes: {n_before} → {n_after} after dedupe "
          f"(removed {n_before - n_after})")

    # Save deduplicated band list
    band_df.to_csv(output_dir / "E12v2_band_episodes_deduped.csv", index=False)

    # Load episode logs
    ep_log_path = root / "results" / "makaleA" / "hard" / "episode_logs.csv"
    ep_logs = pd.read_csv(ep_log_path) if ep_log_path.exists() else None

    contexts = []
    for _, row in band_df.iterrows():
        ctx = _build_context(row, ep_logs)
        contexts.append(ctx)

    ctx_df = pd.DataFrame(contexts)
    ctx_df.to_csv(output_dir / "E12v2_contexts.csv", index=False)
    print(f"[E12v2] Saved {len(ctx_df)} deduplicated v2 contexts")
    print(f"  IoC range: [{ctx_df['ioc_count'].min()}, {ctx_df['ioc_count'].max()}]")
    print(f"  CTI match rate: {(ctx_df['cti_match'] == 'YES').mean():.1%}")

    # Also deduplicate v1 decisions for fair comparison
    v1_path = root / "results" / "E12_llm_band" / "E12b_llm_decisions.csv"
    if v1_path.exists():
        v1 = pd.read_csv(v1_path)
        v1_dedup = v1.drop_duplicates(
            subset=["episode_id", "seed"], keep="first")
        # Keep only episodes in deduplicated band
        band_keys = set(zip(band_df["episode_id"], band_df["seed"]))
        v1_dedup = v1_dedup[v1_dedup.apply(
            lambda r: (r["episode_id"], r["seed"]) in band_keys, axis=1)]
        v1_dedup.to_csv(output_dir / "E12v1_decisions_deduped.csv", index=False)
        print(f"[E12v2] v1 deduplicated: {len(v1)} → {len(v1_dedup)} decisions")
    else:
        print("[E12v2] v1 decisions not found, skipping v1 dedupe")


# =========================================================================
# Stage 2: LLM inference with v2 prompt
# =========================================================================

def _parse_llm_response(raw: str) -> Tuple[str, str, bool]:
    raw = raw.strip()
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

    lower = raw.lower()
    if "escalat" in lower and "close" not in lower:
        return "ESCALATE", raw[:200], False
    elif "close" in lower and "escalat" not in lower:
        return "CLOSE", raw[:200], False
    elif "escalat" in lower:
        return "ESCALATE", raw[:200], False
    else:
        return "CLOSE", raw[:200], False


def run_stage_infer(output_dir: Path) -> None:
    ctx_path = output_dir / "E12v2_contexts.csv"
    if not ctx_path.exists():
        print("[E12v2] ERROR: Run stage context first.")
        sys.exit(1)

    ctx_df = pd.read_csv(ctx_path)
    n = len(ctx_df)
    print(f"[E12v2] Loaded {n} v2 contexts")
    print("[E12v2] Loading Mistral-7B-Instruct-v0.3 (4-bit) ...")

    from src.llm.hf_engine import HuggingFaceLLMEngine
    engine = HuggingFaceLLMEngine(
        model_name="mistralai/Mistral-7B-Instruct-v0.3",
        quantize_4bit=True,
        max_new_tokens=128,
        temperature=0.0,
        top_p=1.0,
    )

    results = []
    parse_failures = 0
    t0 = time.time()

    for i, (_, row) in enumerate(ctx_df.iterrows()):
        prompt = row["prompt_v2"]

        try:
            raw_output = engine._generate(prompt)
        except Exception as e:
            print(f"  [{i+1}/{n}] ERROR: {e}")
            raw_output = ""

        decision, reason, parsed_ok = _parse_llm_response(raw_output)
        if not parsed_ok:
            parse_failures += 1
            base = row.get("base_action", "close_fp")
            decision = "ESCALATE" if base == "escalate" else "CLOSE"
            reason = f"[PARSE_FAIL] fallback to base. Raw: {raw_output[:100]}"

        results.append({
            "episode_id": int(row["episode_id"]),
            "seed": int(row["seed"]),
            "dataset": row["dataset"],
            "terminal_confidence": row["terminal_confidence"],
            "base_action": row["base_action"],
            "llm_decision": decision,
            "llm_reason": reason,
            "parse_ok": parsed_ok,
            "prompt_version": "v2",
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
    result_df.to_csv(output_dir / "E12v2_decisions.csv", index=False)
    elapsed = time.time() - t0
    print(f"\n[E12v2] Done. {n} episodes in {elapsed:.1f}s ({n/elapsed:.1f} ep/s)")
    print(f"  Parse failures: {parse_failures}/{n} ({parse_failures/max(n,1)*100:.1f}%)")
    print(f"  Decisions: {result_df['llm_decision'].value_counts().to_dict()}")


# =========================================================================
# Stage 3: Evaluation — v1-dedupe vs v2 vs baselines
# =========================================================================

def _band_metrics(y_true, decisions):
    pred = (np.asarray(decisions) == "ESCALATE").astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    fpr = fp / max(fp + tn, 1)
    tpr = tp / max(tp + fn, 1)
    prec = tp / max(tp + fp, 1)
    acc = (tp + tn) / max(tp + fp + tn + fn, 1)
    f1 = 2 * prec * tpr / max(prec + tpr, 1e-12)
    esc_rate = pred.sum() / max(len(pred), 1)
    return {"accuracy": acc, "TPR": tpr, "FPR": fpr, "precision": prec,
            "F1": f1, "esc_rate": esc_rate,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def run_stage_eval(output_dir: Path) -> None:
    root = get_project_root()

    # Load deduplicated band (ground truth)
    band_path = output_dir / "E12v2_band_episodes_deduped.csv"
    if not band_path.exists():
        print("[E12v2] ERROR: Run stage context first.")
        sys.exit(1)
    band_df = pd.read_csv(band_path)
    band_keys = set(zip(band_df["episode_id"], band_df["seed"]))

    # Load v2 decisions
    v2_path = output_dir / "E12v2_decisions.csv"
    if not v2_path.exists():
        print("[E12v2] ERROR: Run stage infer first.")
        sys.exit(1)
    v2_df = pd.read_csv(v2_path)

    # Load v1 deduplicated decisions
    v1_path = output_dir / "E12v1_decisions_deduped.csv"
    v1_df = pd.read_csv(v1_path) if v1_path.exists() else None

    # Merge with ground truth
    v2_m = v2_df.merge(
        band_df[["episode_id", "seed", "y_true"]],
        on=["episode_id", "seed"], how="inner")
    v2_m = v2_m.drop_duplicates(subset=["episode_id", "seed"], keep="first")
    print(f"[E12v2] v2 merged: {len(v2_m)} unique episodes")

    if v1_df is not None:
        v1_m = v1_df.merge(
            band_df[["episode_id", "seed", "y_true"]],
            on=["episode_id", "seed"], how="inner")
        v1_m = v1_m.drop_duplicates(subset=["episode_id", "seed"], keep="first")
        print(f"[E12v2] v1-dedup merged: {len(v1_m)} unique episodes")
    else:
        v1_m = None

    # ----- (a) Band-only metrics -----
    y2 = v2_m["y_true"].values.astype(int)
    band_rows = []

    # v2
    m = _band_metrics(y2, v2_m["llm_decision"].values)
    band_rows.append({"method": "LLM v2 (T=0)", **m})

    # v1 deduplicated
    if v1_m is not None:
        # Align v1 to same episodes as v2
        common_keys = set(zip(v2_m["episode_id"], v2_m["seed"]))
        v1_common = v1_m[v1_m.apply(
            lambda r: (r["episode_id"], r["seed"]) in common_keys, axis=1)]
        v1_common = v1_common.sort_values(["episode_id", "seed"]).reset_index(drop=True)
        v2_aligned = v2_m[v2_m.apply(
            lambda r: (r["episode_id"], r["seed"]) in set(zip(v1_common["episode_id"], v1_common["seed"])), axis=1)]
        v2_aligned = v2_aligned.sort_values(["episode_id", "seed"]).reset_index(drop=True)

        if len(v1_common) > 0:
            y1 = v1_common["y_true"].values.astype(int)
            m1 = _band_metrics(y1, v1_common["llm_decision"].values)
            band_rows.append({"method": "LLM v1 (T=0, dedup)", **m1})

    # Baselines on v2 episodes
    base_mapped = np.where(v2_m["base_action"].values == "escalate", "ESCALATE", "CLOSE")
    m = _band_metrics(y2, base_mapped)
    band_rows.append({"method": "base_decision", **m})

    m = _band_metrics(y2, np.full(len(y2), "ESCALATE"))
    band_rows.append({"method": "all_escalate", **m})

    m = _band_metrics(y2, np.full(len(y2), "CLOSE"))
    band_rows.append({"method": "all_close", **m})

    band_out = pd.DataFrame(band_rows)
    save_table(band_out, output_dir / "E12v2_band_metrics")
    print("\n=== Band-Only Metrics ===")
    print(band_out.to_string(index=False, float_format="%.4f"))

    # ----- (b) End-to-end metrics (10 permutations) -----
    from E11_deferral_band import (
        compute_theta_high, compute_theta_low, apply_three_zone,
        index_permutation_splits, PILOT_ALPHA, PILOT_BETA,
    )

    scores_path = root / "results" / "E0_score_dump" / "scores.parquet"
    if not scores_path.exists():
        print("[E12v2] E0 scores not found, skipping end-to-end.")
        return

    full_df = pd.read_parquet(scores_path)
    hardened = full_df[full_df["regime"] == "hardened"].copy()
    alpha, beta = PILOT_ALPHA, PILOT_BETA

    # Build decision lookups
    v2_lookup = dict(zip(
        zip(v2_m["episode_id"].astype(int), v2_m["seed"].astype(int)),
        v2_m["llm_decision"]))
    v1_lookup = {}
    if v1_m is not None and len(v1_common) > 0:
        v1_lookup = dict(zip(
            zip(v1_common["episode_id"].astype(int), v1_common["seed"].astype(int)),
            v1_common["llm_decision"]))

    methods = ["LLM_v2", "base_decision", "all_escalate", "all_close"]
    if v1_lookup:
        methods.insert(1, "LLM_v1")

    e2e_rows = []
    for perm_i, (cal_idx, test_idx) in enumerate(
        index_permutation_splits(len(hardened), n_perm=10, rng_seed=SEED)
    ):
        cal = hardened.iloc[cal_idx]
        test = hardened.iloc[test_idx]

        theta_h = compute_theta_high(
            cal.loc[cal["y_true"] == 0, "terminal_confidence"].values, alpha)
        theta_l = compute_theta_low(
            cal.loc[cal["y_true"] == 1, "terminal_confidence"].values, beta)
        fh, fl = np.isfinite(theta_h), np.isfinite(theta_l)

        test_scores = test["terminal_confidence"].values
        test_y = test["y_true"].values
        n_test = len(test_y)

        zones = apply_three_zone(
            test_scores,
            theta_h if fh else float("inf"),
            theta_l if fl else float("-inf"))

        for method in methods:
            final_pred = np.zeros(n_test, dtype=int)
            for i in range(n_test):
                if zones[i] == "auto_escalate":
                    final_pred[i] = 1
                elif zones[i] == "auto_close":
                    final_pred[i] = 0
                else:
                    eid = int(test.iloc[i]["episode_id"])
                    sid = int(test.iloc[i]["seed"])
                    if method == "LLM_v2":
                        d = v2_lookup.get((eid, sid))
                        if d == "ESCALATE": final_pred[i] = 1
                        elif d == "CLOSE": final_pred[i] = 0
                        else:
                            ba = test.iloc[i]["base_action"]
                            final_pred[i] = 1 if ba == "escalate" else 0
                    elif method == "LLM_v1":
                        d = v1_lookup.get((eid, sid))
                        if d == "ESCALATE": final_pred[i] = 1
                        elif d == "CLOSE": final_pred[i] = 0
                        else:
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

            e2e_rows.append({
                "perm": perm_i, "method": method,
                "alpha": alpha, "beta": beta,
                "FPR": fpr, "TPR": tpr, "F1": f1,
                "n_auto_esc": int((zones == "auto_escalate").sum()),
                "n_auto_cls": int((zones == "auto_close").sum()),
                "n_band": int((zones == "band").sum()),
            })

    e2e_df = pd.DataFrame(e2e_rows)
    save_table(e2e_df, output_dir / "E12v2_endtoend_all")

    agg = e2e_df.groupby("method").agg(
        FPR_mean=("FPR", "mean"), FPR_std=("FPR", "std"),
        TPR_mean=("TPR", "mean"), TPR_std=("TPR", "std"),
        F1_mean=("F1", "mean"), F1_std=("F1", "std"),
        n_band_mean=("n_band", "mean"),
    ).reset_index()
    save_table(agg, output_dir / "E12v2_endtoend_metrics")
    print("\n=== End-to-End (10 perms, mean±std) ===")
    print(agg.to_string(index=False, float_format="%.4f"))

    # ----- (c) v1→v2 decision shifts -----
    if v1_m is not None and len(v1_common) > 0:
        shift_df = v1_common[["episode_id", "seed", "llm_decision"]].rename(
            columns={"llm_decision": "v1_decision"})
        shift_df = shift_df.merge(
            v2_aligned[["episode_id", "seed", "llm_decision", "y_true"]].rename(
                columns={"llm_decision": "v2_decision"}),
            on=["episode_id", "seed"], how="inner")

        n_total = len(shift_df)
        esc_to_close = shift_df[
            (shift_df["v1_decision"] == "ESCALATE") &
            (shift_df["v2_decision"] == "CLOSE")]
        close_to_esc = shift_df[
            (shift_df["v1_decision"] == "CLOSE") &
            (shift_df["v2_decision"] == "ESCALATE")]

        n_e2c = len(esc_to_close)
        n_c2e = len(close_to_esc)
        # Correct direction: ESC→CLOSE when y_true=0 (was FP, now correct)
        #                     CLOSE→ESC when y_true=1 (was FN, now correct)
        e2c_correct = int((esc_to_close["y_true"] == 0).sum())
        c2e_correct = int((close_to_esc["y_true"] == 1).sum())

        print(f"\n=== v1→v2 Decision Shifts ===")
        print(f"  Total comparable: {n_total}")
        print(f"  No change: {n_total - n_e2c - n_c2e}")
        print(f"  ESCALATE→CLOSE: {n_e2c} "
              f"({e2c_correct} correct = was FP)")
        print(f"  CLOSE→ESCALATE: {n_c2e} "
              f"({c2e_correct} correct = was FN)")

        shift_summary = pd.DataFrame([{
            "total_compared": n_total,
            "no_change": n_total - n_e2c - n_c2e,
            "esc_to_close": n_e2c,
            "esc_to_close_correct": e2c_correct,
            "close_to_esc": n_c2e,
            "close_to_esc_correct": c2e_correct,
        }])
        save_table(shift_summary, output_dir / "E12v2_decision_shifts")

    # ----- (d) Error analysis -----
    errors = v2_m[
        ((v2_m["llm_decision"] == "ESCALATE") & (v2_m["y_true"] == 0)) |
        ((v2_m["llm_decision"] == "CLOSE") & (v2_m["y_true"] == 1))
    ].copy()

    # Enrich
    ctx_path = output_dir / "E12v2_contexts.csv"
    if ctx_path.exists():
        ctx_df = pd.read_csv(ctx_path)
        errors = errors.merge(
            ctx_df[["episode_id", "seed", "ioc_count", "cti_match",
                    "mitre_count", "action_sequence"]],
            on=["episode_id", "seed"], how="left")

    keep = [c for c in [
        "episode_id", "seed", "dataset", "y_true", "terminal_confidence",
        "base_action", "llm_decision", "llm_reason",
        "ioc_count", "cti_match", "mitre_count", "action_sequence",
    ] if c in errors.columns]
    errors[keep].to_csv(output_dir / "E12_v2_errors.csv", index=False)

    n_fp = int(((errors["llm_decision"] == "ESCALATE") & (errors["y_true"] == 0)).sum())
    n_fn = int(((errors["llm_decision"] == "CLOSE") & (errors["y_true"] == 1)).sum())
    print(f"\n=== v2 Error Analysis ===")
    print(f"  Total errors: {len(errors)}/{len(v2_m)} "
          f"({len(errors)/max(len(v2_m),1)*100:.1f}%)")
    print(f"  False escalations (FP): {n_fp}")
    print(f"  Missed threats (FN): {n_fn}")

    # Parse fail
    pf = (~v2_m["parse_ok"]).sum() if "parse_ok" in v2_m.columns else 0
    print(f"\n  v2 parse failures: {pf}/{len(v2_m)} "
          f"({pf/max(len(v2_m),1)*100:.1f}%)")

    # ----- Figure -----
    fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL, 3.0))
    methods_plot = ["LLM v2 (T=0)"]
    if "LLM v1 (T=0, dedup)" in band_out["method"].values:
        methods_plot.append("LLM v1 (T=0, dedup)")
    methods_plot += ["base_decision", "all_escalate", "all_close"]

    x = np.arange(len(methods_plot))
    for i, mname in enumerate(methods_plot):
        row = band_out[band_out["method"] == mname]
        if len(row) == 0:
            continue
        row = row.iloc[0]
        ax.bar(i - 0.15, row["TPR"], width=0.3, color="#009E73", alpha=0.8,
               label="TPR" if i == 0 else "")
        ax.bar(i + 0.15, row["FPR"], width=0.3, color="#D55E00", alpha=0.8,
               label="FPR" if i == 0 else "")
    ax.set_xticks(x)
    ax.set_xticklabels(methods_plot, rotation=30, ha="right", fontsize=6)
    ax.set_ylabel("Rate")
    ax.set_title("Band-Only: TPR/FPR Comparison")
    ax.legend(fontsize=6)
    ax.grid(alpha=0.15, axis="y")
    fig.tight_layout()
    save_figure(fig, output_dir / "E12v2_comparison")
    plt.close(fig)


# =========================================================================
# Main
# =========================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="E12 v2 — Improved LLM Investigator (final iteration)")
    parser.add_argument("--stage",
                        choices=["context", "infer", "eval", "all"],
                        default="all")
    parser.add_argument("--output-dir", default="results/E12_llm_band/v2")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = get_project_root()
    out = ensure_dir(root / args.output_dir)

    if args.dry_run:
        print("=== DRY RUN: E12 v2 ===")
        print(f"  Output: {out}/")
        print(f"  Stage: {args.stage}")
        band_path = root / "results" / "E11_deferral_band" / "E11_band_episodes.csv"
        if band_path.exists():
            b = pd.read_csv(band_path)
            n = b.drop_duplicates(["episode_id", "seed", "dataset"]).shape[0]
            print(f"  Unique band episodes: {n}")
            print(f"  Est. GPU time (T=0): ~{n / 0.7 / 60:.0f} min")
        sys.exit(0)

    set_seed(SEED)

    if args.stage in ("context", "all"):
        print("=" * 60)
        run_stage_context(out)

    if args.stage in ("infer", "all"):
        print("\n" + "=" * 60)
        print("[E12v2] Stage 2: LLM inference (v2 prompt, T=0)")
        run_stage_infer(out)

    if args.stage in ("eval", "all"):
        print("\n" + "=" * 60)
        print("[E12v2] Stage 3: Evaluation")
        run_stage_eval(out)

    print(f"\n[E12v2] Done. Results in {out}/")
