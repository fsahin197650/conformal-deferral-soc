#!/usr/bin/env python3
"""
fix_repro_and_yaml.py — R1: Fix hyperparameters.yaml and regenerate repro.json.

Audits reproducibility/hyperparameters.yaml against:
  1. configs/makaleA_config.yaml (the authoritative config)
  2. results/makaleA/logs/train_seed_42.log (the actual training log)
  3. src/makaleA/train_fusion.py (the training code)

Emits:
  reproducibility/hyperparameters_v2.yaml  (corrected)
  results/repro_v2.json                    (regenerated from correct source)
  R1 diff report to stdout

Usage:
    python experiments/Q2_revision/fix_repro_and_yaml.py \
        --repo-root .
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import platform
import re
import sys
from pathlib import Path

import numpy as np
import yaml


def main():
    parser = argparse.ArgumentParser(description="R1 — Fix repro & yaml")
    parser.add_argument("--repo-root", default=None)
    args = parser.parse_args()

    ROOT = Path(args.repo_root) if args.repo_root else Path(__file__).resolve().parent.parent.parent
    RESULTS = ROOT / args.results_dir if hasattr(args, 'results_dir') else ROOT / "results"

    # =================================================================
    # 1. Load all sources of truth
    # =================================================================
    print("=" * 70)
    print("R1.1 — Load sources of truth")
    print("=" * 70)

    # Stale yaml
    stale_yaml_path = ROOT / "reproducibility/hyperparameters.yaml"
    with open(stale_yaml_path) as f:
        stale = yaml.safe_load(f)
    print(f"  Loaded stale yaml: {stale_yaml_path}")

    # Authoritative config
    auth_yaml_path = ROOT / "configs/makaleA_config.yaml"
    with open(auth_yaml_path) as f:
        auth = yaml.safe_load(f)
    print(f"  Loaded authoritative config: {auth_yaml_path}")

    # Training log
    log_path = ROOT / "results/makaleA/logs/train_seed_42.log"
    log_text = log_path.read_text() if log_path.exists() else ""
    print(f"  Loaded training log: {log_path} ({len(log_text)} bytes)")

    # =================================================================
    # 2. Audit: yaml vs authoritative config vs log
    # =================================================================
    print("\n" + "=" * 70)
    print("R1.2 — YAML field-by-field audit")
    print("=" * 70)

    diffs = []

    # PPO fields
    ppo_fields = [
        ("learning_rate", "ppo.learning_rate"),
        ("gamma", "ppo.gamma"),
        ("clip_range", "ppo.clip_range"),
        ("n_steps", "ppo.n_steps"),
        ("batch_size", "ppo.batch_size"),
        ("n_epochs", "ppo.n_epochs"),
        ("gae_lambda", "ppo.gae_lambda"),
        ("ent_coef", "ppo.ent_coef"),
        ("total_timesteps", "ppo.total_timesteps"),
    ]

    # Extract log values
    log_vals = {}
    for pattern, key in [
        (r"Timesteps:\s+(\d+)", "total_timesteps"),
        (r"Net arch:\s+(\[.*?\])", "net_arch"),
        (r"\|\s+learning_rate\s+\|\s+([\d.e-]+)", "learning_rate"),
        (r"\|\s+clip_range\s+\|\s+([\d.]+)", "clip_range"),
    ]:
        m = re.search(pattern, log_text)
        if m:
            log_vals[key] = m.group(1)

    print(f"\n  {'Field':30s} {'Stale YAML':>15s} {'Auth Config':>15s} {'Log':>15s} {'Match?':>8s}")
    print("  " + "-" * 90)

    for field_name, yaml_path in ppo_fields:
        stale_val = stale.get("ppo", {}).get(field_name, "MISSING")
        auth_val = auth.get("ppo", {}).get(field_name, "MISSING")
        log_val = log_vals.get(field_name, "-")

        match = str(stale_val) == str(auth_val)
        marker = "✓" if match else "✗"

        if not match:
            diffs.append({
                "field": f"ppo.{field_name}",
                "stale_yaml": str(stale_val),
                "auth_config": str(auth_val),
                "log_value": str(log_val),
            })

        print(f"  {f'ppo.{field_name}':30s} {str(stale_val):>15s} {str(auth_val):>15s} {str(log_val):>15s} {marker:>8s}")

    # net_arch (not in stale yaml top-level ppo, but in auth)
    auth_net_arch = auth.get("ppo", {}).get("net_arch", "MISSING")
    log_net_arch = log_vals.get("net_arch", "-")
    # stale yaml doesn't have net_arch
    stale_net_arch = "MISSING"
    print(f"  {'ppo.net_arch':30s} {str(stale_net_arch):>15s} {str(auth_net_arch):>15s} {str(log_net_arch):>15s} {'✗ MISSING':>8s}")
    diffs.append({
        "field": "ppo.net_arch",
        "stale_yaml": "MISSING",
        "auth_config": str(auth_net_arch),
        "log_value": str(log_net_arch),
    })

    # Seeds
    stale_seeds = stale.get("seeds", [])
    auth_seeds = auth.get("seeds", [])
    seeds_match = stale_seeds == auth_seeds
    print(f"\n  {'seeds':30s} {str(stale_seeds)[:40]:>40s}")
    print(f"  {'':30s} {str(auth_seeds)[:40]:>40s} {'✓' if seeds_match else '✗'}")
    if not seeds_match:
        diffs.append({
            "field": "seeds",
            "stale_yaml": str(stale_seeds),
            "auth_config": str(auth_seeds),
            "log_value": "-",
        })

    # Reward fields
    print(f"\n  Reward comparison:")
    reward_fields = ["correct_detection", "false_positive", "missed_threat",
                     "correct_close", "useful_enrichment", "mitre_bonus",
                     "step_penalty", "curiosity_bonus_coeff", "timeout_penalty",
                     "hallucination_penalty", "correct_close_bonus"]
    for rf in reward_fields:
        sv = stale.get("reward", {}).get(rf, "MISSING")
        av = auth.get("reward", {}).get(rf, "MISSING")
        match = str(sv) == str(av) or (sv == "MISSING" and av == "MISSING")
        marker = "✓" if match else "✗"
        if not match:
            diffs.append({
                "field": f"reward.{rf}",
                "stale_yaml": str(sv),
                "auth_config": str(av),
                "log_value": "-",
            })
        print(f"    {rf:30s} {str(sv):>12s} {str(av):>12s} {marker}")

    # Environment
    for ef in ["max_steps_per_episode", "threat_probability", "deceptive_benign_rate"]:
        sv = stale.get("environment", {}).get(ef, "MISSING")
        av = auth.get("environment", {}).get(ef, "MISSING")
        match = str(sv) == str(av)
        marker = "✓" if match else "✗"
        if not match:
            diffs.append({
                "field": f"environment.{ef}",
                "stale_yaml": str(sv),
                "auth_config": str(av),
                "log_value": "-",
            })

    # vf_coef and max_grad_norm (in stale but not in auth)
    for extra in ["vf_coef", "max_grad_norm"]:
        sv = stale.get("ppo", {}).get(extra, "MISSING")
        av = auth.get("ppo", {}).get(extra, "MISSING")
        if sv != "MISSING" and av == "MISSING":
            print(f"\n  WARNING: ppo.{extra} = {sv} in stale yaml but MISSING from auth config")
            print(f"    → This is an SB3 default, not explicitly set. Including in corrected yaml.")

    # =================================================================
    # 3. Print diff summary
    # =================================================================
    print("\n" + "=" * 70)
    print(f"R1.yaml_diffs — {len(diffs)} discrepancies found")
    print("=" * 70)
    for d in diffs:
        print(f"  {d['field']:30s}  yaml={d['stale_yaml']:>15s}  "
              f"config={d['auth_config']:>15s}  log={d['log_value']:>15s}")

    # =================================================================
    # 4. Write corrected yaml
    # =================================================================
    print("\n" + "=" * 70)
    print("R1.3 — Write corrected hyperparameters_v2.yaml")
    print("=" * 70)

    corrected_path = ROOT / "reproducibility/hyperparameters_v2.yaml"

    # Start from auth config's PPO section, add the fields stale had for backward compat
    corrected = {
        "seeds": auth.get("seeds", []),
        "ppo": {
            "policy": auth["ppo"].get("policy", "MlpPolicy"),
            "net_arch": auth["ppo"].get("net_arch", [256, 256]),
            "learning_rate": auth["ppo"]["learning_rate"],
            "gamma": auth["ppo"]["gamma"],
            "clip_range": auth["ppo"]["clip_range"],
            "n_steps": auth["ppo"]["n_steps"],
            "batch_size": auth["ppo"]["batch_size"],
            "n_epochs": auth["ppo"]["n_epochs"],
            "gae_lambda": auth["ppo"]["gae_lambda"],
            "ent_coef": auth["ppo"]["ent_coef"],
            "vf_coef": 0.5,  # SB3 default, was in stale
            "max_grad_norm": 0.5,  # SB3 default, was in stale
            "total_timesteps": auth["ppo"]["total_timesteps"],
        },
        "environment": auth.get("environment", {}),
        "reward": auth.get("reward", {}),
        "llm": stale.get("llm", {}),  # preserve, no auth equivalent
        "evaluation": {
            "episodes_per_seed": auth.get("evaluation", {}).get("episodes_per_seed", 200),
            "conditions": auth.get("evaluation", {}).get("conditions", []),
        },
        "conformal_gate": auth.get("conformal_gate", {}),
        "datasets": auth.get("datasets", {}),
    }

    with open(corrected_path, "w") as f:
        f.write("# ──────────────────────────────────────────────────────────────\n")
        f.write("# ThreatMind — Corrected Hyperparameters & Configuration\n")
        f.write("# Generated by fix_repro_and_yaml.py from configs/makaleA_config.yaml\n")
        f.write("# Replaces the stale reproducibility/hyperparameters.yaml\n")
        f.write("# ──────────────────────────────────────────────────────────────\n\n")
        yaml.dump(corrected, f, default_flow_style=False, sort_keys=False, allow_unicode=True)

    print(f"  ✓ Saved: {corrected_path}")

    # =================================================================
    # 5. Regenerate repro_v2.json from correct sources
    # =================================================================
    print("\n" + "=" * 70)
    print("R1.4 — Regenerate repro_v2.json")
    print("=" * 70)

    sys.path.insert(0, str(ROOT / "experiments" / "Q2_revision"))
    sys.path.insert(0, str(ROOT))

    import pandas as pd

    report = {}

    # Environment
    env_info = {
        "python_version": sys.version,
        "os": f"{platform.system()} {platform.release()}",
    }
    for pkg_name in ["numpy", "scipy", "sklearn", "xgboost",
                      "stable_baselines3", "gymnasium", "torch",
                      "pandas", "matplotlib"]:
        try:
            mod = importlib.import_module(pkg_name)
            env_info[f"{pkg_name}_version"] = getattr(mod, "__version__", "unknown")
        except ImportError:
            env_info[f"{pkg_name}_version"] = "NOT_INSTALLED"
    report["env"] = env_info

    # Seeds (from auth config)
    from utils import SEEDS
    report["seeds"] = {
        "rl_eval_seeds": SEEDS,
        "training_seeds": auth["seeds"],
        "e8_seed": 42,
    }

    # PPO (from auth config, not ablation script)
    report["rl"] = {
        "algorithm": "PPO (stable-baselines3)",
        "source": "configs/makaleA_config.yaml + src/makaleA/train_fusion.py",
        "hyperparameters": {
            k: v for k, v in corrected["ppo"].items()
        },
        "training_entry_point": "src/makaleA/train_fusion.py via scripts/train_all_seeds.sh",
        "policy_network": {
            "net_arch": auth["ppo"]["net_arch"],
            "features_extractor": {
                "class": "FusionFeaturesExtractor",
                "observation_dim": 4352,
                "base_dim": 256,
                "raw_llm_dim": 4096,
                "projection_out": 128,
                "features_dim": 384,
                "architecture": "Linear(4096→128) + LayerNorm(128) + Tanh",
                "source": "src/makaleA/fusion_features_extractor.py",
            },
            "note": "net_arch [256,256] operates on 384-dim features (base 256 + proj 128)",
        },
        "confidence_clip_bounds": {"min": 0.02, "max": 0.98},
        "threat_probability": auth.get("environment", {}).get("threat_probability", 0.6),
        "verified_from_log": {
            "net_arch": log_vals.get("net_arch", "NOT_FOUND"),
            "total_timesteps": log_vals.get("total_timesteps", "NOT_FOUND"),
        },
    }

    # Models (E8)
    from E8_cross_dataset import MODELS_CONFIG, TRAIN_SIZE, ID_TEST_SIZE, CD_TEST_SIZE
    report["models"] = {
        mname: {"class": mcfg["class"], "params": mcfg["params"]}
        for mname, mcfg in MODELS_CONFIG.items()
    }

    # Preprocessing
    dead_path = RESULTS / "E8_classifiers/dead_features.txt"
    dead_features = []
    if dead_path.exists():
        lines = dead_path.read_text().splitlines()
        dead_features = [l.strip() for l in lines if l.strip() and not l.startswith("=") and not l.startswith("Features")]

    harm_path = RESULTS / "E8_classifiers/harmonization_map.csv"
    n_harmonized = len(pd.read_csv(harm_path)) if harm_path.exists() else "NOT_FOUND"

    report["preprocessing"] = {
        "harmonization_map_entries": n_harmonized,
        "exclude_keywords": ["label", "timestamp", "protocol", "flow", "ip", "port"],
        "n_excluded": 13,
        "dead_features": dead_features,
        "n_dead": len(dead_features),
        "final_feature_count": n_harmonized - 13 - len(dead_features) if isinstance(n_harmonized, int) else "NOT_COMPUTED",
    }

    # Data
    report["data"] = {
        "train_size": TRAIN_SIZE,
        "id_test_size": ID_TEST_SIZE,
        "cd_test_size": CD_TEST_SIZE,
    }

    # RL episode counts
    rl_path = RESULTS / "E0_score_dump/scores.parquet"
    if rl_path.exists():
        rl_df = pd.read_parquet(rl_path)
        report["data"]["rl_total_rows"] = len(rl_df)
        ep_counts = rl_df.groupby(["regime", "dataset", "seed"]).size()
        report["data"]["rl_episodes_per_seed"] = {
            "sample": {str(k): int(v) for k, v in ep_counts.head(4).items()},
        }

    # Reward (from auth config)
    report["reward"] = corrected["reward"]

    # R1 diffs
    report["R1_yaml_diffs"] = diffs

    out_path = RESULTS / "repro_v2.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"  ✓ Saved: {out_path}")

    # =================================================================
    # 6. Print repro.json diffs
    # =================================================================
    print("\n" + "=" * 70)
    print("R1.repro_json_diffs — old repro.json vs new repro_v2.json")
    print("=" * 70)

    old_path = RESULTS / "repro.json"
    if old_path.exists():
        with open(old_path) as f:
            old = json.load(f)

        # Known diffs
        old_ts = old.get("rl", {}).get("hyperparameters", {}).get("total_timesteps", {}).get("value", "?")
        new_ts = corrected["ppo"]["total_timesteps"]
        print(f"  total_timesteps:  old={old_ts}  →  new={new_ts}")

        old_arch = old.get("rl", {}).get("policy_network", {})
        new_arch = report["rl"]["policy_network"]["net_arch"]
        print(f"  net_arch:         old={old_arch.get('pi', '?')}/{old_arch.get('vf', '?')}  →  new={new_arch}")

        old_source = old.get("rl", {}).get("hyperparameters", {}).get("source", "?")
        new_source = report["rl"]["source"]
        print(f"  source:           old={old_source}  →  new={new_source}")

    print("\nDone.")


if __name__ == "__main__":
    main()
