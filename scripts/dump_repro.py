#!/usr/bin/env python3
"""
dump_repro.py — T3: Reproducibility dump.

Extracts actual parameter values from code, fitted objects where available,
and the environment. Writes repro.json.

Usage:
    python experiments/Q2_revision/dump_repro.py \
        --repo-root .
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="T3 — Reproducibility dump")
    parser.add_argument("--repo-root", default=None)
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()

    ROOT = Path(args.repo_root) if args.repo_root else Path(__file__).resolve().parent.parent.parent
    RESULTS = ROOT / args.results_dir

    sys.path.insert(0, str(ROOT / "experiments" / "Q2_revision"))
    sys.path.insert(0, str(ROOT))

    report = {}

    # =====================================================================
    # env: versions
    # =====================================================================
    print("=" * 60)
    print("Environment")
    print("=" * 60)

    env_info = {
        "python_version": sys.version,
        "os": f"{platform.system()} {platform.release()}",
        "os_full": platform.platform(),
    }

    for pkg_name in ["numpy", "scipy", "sklearn", "xgboost",
                      "stable_baselines3", "gymnasium", "gym", "torch",
                      "pandas", "matplotlib"]:
        try:
            mod = importlib.import_module(pkg_name)
            env_info[f"{pkg_name}_version"] = getattr(mod, "__version__", "unknown")
        except ImportError:
            env_info[f"{pkg_name}_version"] = "NOT_INSTALLED"

    report["env"] = env_info
    for k, v in env_info.items():
        print(f"  {k}: {v}")

    # =====================================================================
    # seeds
    # =====================================================================
    print("\n" + "=" * 60)
    print("Seeds")
    print("=" * 60)

    from utils import SEEDS
    from E8_cross_dataset import SEED as E8_SEED

    seeds_info = {
        "rl_eval_seeds": SEEDS,
        "e8_seed": E8_SEED,
        "e8_train_subsample_seed": E8_SEED,
        "e8_id_test_seed": E8_SEED + 1,
        "e8_cd_test_seed": E8_SEED + 2,
        "bootstrap_rng_seed": 42,
        "source": {
            "rl_eval_seeds": "utils.py:45",
            "e8_seed": "E8_cross_dataset.py:49",
        }
    }
    report["seeds"] = seeds_info
    print(f"  RL eval seeds: {SEEDS}")
    print(f"  E8 seed: {E8_SEED}")

    # =====================================================================
    # preprocessing
    # =====================================================================
    print("\n" + "=" * 60)
    print("Preprocessing")
    print("=" * 60)

    # Read dead features and harmonization info
    dead_path = RESULTS / "E8_classifiers/dead_features.txt"
    dead_features = []
    if dead_path.exists():
        lines = dead_path.read_text().splitlines()
        dead_features = [l.strip() for l in lines if l.strip() and not l.startswith("=") and not l.startswith("Features")]

    harm_path = RESULTS / "E8_classifiers/harmonization_map.csv"
    import pandas as pd
    harm_map = pd.read_csv(harm_path) if harm_path.exists() else None
    n_harmonized = len(harm_map) if harm_map is not None else "NOT_FOUND"

    # Read exclude filter from code
    from E8_cross_dataset import MODELS_CONFIG, TRAIN_SIZE, ID_TEST_SIZE, CD_TEST_SIZE

    preproc = {
        "nan_inf_handling": {
            "method": "Replace inf with NaN, then NaN with column median (from train)",
            "source": "E8_cross_dataset.py:470-476",
        },
        "feature_scaling": {
            "scaler": "Manual z-score: (X - mean) / std, fitted on X_train only",
            "std_floor": "std < 1e-12 set to 1.0",
            "source": "E8_cross_dataset.py:478-482",
        },
        "class_weighting": "None (no class_weight parameter set in any model)",
        "harmonization_map_entries": n_harmonized,
        "exclude_filter": {
            "keywords": ["label", "timestamp", "protocol", "flow", "ip", "port"],
            "n_dropped": 13,
            "source": "E8_cross_dataset.py:419-421",
        },
        "dead_features": {
            "list": dead_features,
            "n_dropped": len(dead_features),
            "criterion": "std < 1e-12 in CIC-IDS2017 training data",
            "source": "E8_cross_dataset.py:431-440",
        },
        "final_feature_count": n_harmonized - 13 - len(dead_features) if isinstance(n_harmonized, int) else "NOT_COMPUTED",
        "pipeline": f"{n_harmonized} harmonized → -13 (exclude) → -{len(dead_features)} (dead) → {n_harmonized - 13 - len(dead_features) if isinstance(n_harmonized, int) else '?'} final",
    }
    report["preprocessing"] = preproc
    print(f"  Features: {preproc['pipeline']}")
    print(f"  Dead: {dead_features}")

    # =====================================================================
    # models
    # =====================================================================
    print("\n" + "=" * 60)
    print("Model configurations (from code)")
    print("=" * 60)

    models_info = {}
    for mname, mcfg in MODELS_CONFIG.items():
        info = {
            "class": mcfg["class"],
            "explicit_params": mcfg["params"],
            "probability_extraction": "predict_proba(X)[:, 1]",
            "source": f"E8_cross_dataset.py:52-82",
        }

        # MLP-specific
        if mname == "mlp":
            info["architecture"] = mcfg["params"].get("hidden_layer_sizes", "NOT_SET")
            info["early_stopping"] = mcfg["params"].get("early_stopping", False)
            info["convergence_note"] = (
                "ConvergenceWarning may be raised if max_iter=300 is insufficient. "
                "Cannot verify without re-fitting; check training logs."
            )

        # LR-specific
        if mname == "logistic_regression":
            info["solver"] = mcfg["params"].get("solver", "NOT_SET")
            info["max_iter"] = mcfg["params"].get("max_iter", "NOT_SET")

        models_info[mname] = info
        print(f"  {mname}: {mcfg['class']} | params: {mcfg['params']}")

    report["models"] = models_info

    # =====================================================================
    # rl
    # =====================================================================
    print("\n" + "=" * 60)
    print("RL configuration (from train_ablations.py)")
    print("=" * 60)

    rl_info = {
        "algorithm": "PPO (stable-baselines3)",
        "hyperparameters": {
            "policy": "MlpPolicy",
            "learning_rate": 3e-4,
            "n_steps": 2048,
            "batch_size": 64,
            "n_epochs": 10,
            "gamma": 0.99,
            "clip_range": 0.2,
            "ent_coef": 0.01,
            "verbose": 0,
            "source": "scripts/train_ablations.py:120-135",
        },
        "policy_network": {
            "pi": [256, 128],
            "vf": [256, 128],
            "source": "scripts/train_ablations.py:132-133",
        },
        "total_timesteps": {
            "value": "100,000 (default, configurable via --timesteps)",
            "source": "scripts/train_ablations.py:157",
        },
        "n_seeds": len(SEEDS),
        "episodes_per_seed_per_dataset": "NOT_MEASURED — requires reading E0 score dump generation code",
        "confidence_clip_bounds": {
            "min": 0.02,
            "max": 0.98,
            "source": "src/rl/threat_hunt_env.py:318,449",
        },
        "threat_probability": {
            "value": 0.6,
            "source": "src/rl/threat_hunt_env.py:89,113",
        },
        "hardened_regime": {
            "note": "NOT_MEASURED — hardened regime parameters need "
                    "inspection of E0 score dump configuration or evaluation script",
        },
        "reward_constants": {
            "correct_close_bonus": 1.5,
            "source": "src/rl/reward.py:117",
            "note": "Other reward values need full RewardCalculator inspection",
        },
        "n_envs": {
            "value": 4,
            "source": "scripts/train_ablations.py:161",
        },
    }
    report["rl"] = rl_info
    print(f"  PPO: lr={3e-4}, n_steps=2048, batch=64, epochs=10")
    print(f"  Policy: pi=[256,128], vf=[256,128]")
    print(f"  Confidence clip: [0.02, 0.98]")

    # =====================================================================
    # data
    # =====================================================================
    print("\n" + "=" * 60)
    print("Data configuration")
    print("=" * 60)

    data_info = {
        "train_size": TRAIN_SIZE,
        "id_test_size": ID_TEST_SIZE,
        "cd_test_size": CD_TEST_SIZE,
        "stratified_subsample": {
            "method": "stratified_subsample: preserves benign/threat ratio, "
                      "replace=False, pd.concat([threat.iloc[idx_t], benign.iloc[idx_b]])",
            "ordering": "THREAT-FIRST (threats concatenated before benign → "
                        "non-shuffled output; critical for downstream splits)",
            "source": "E8_cross_dataset.py:513-527",
        },
        "a2_split": {
            "method": "cal = sub.iloc[:n//2], test = sub.iloc[n//2:]",
            "consequence": (
                "Because stratified_subsample outputs threat-first, "
                "cal gets ALL threats + some benign, test gets only benign. "
                "E.g. for LR/holdout: cal = 4916 threat + 7584 benign, "
                "test = 12500 benign, 0 threat."
            ),
            "source": "A2_real_scores.py:263-265",
        },
        "source": "E8_cross_dataset.py:46-50",
    }
    report["data"] = data_info
    print(f"  Train: {TRAIN_SIZE:,}")
    print(f"  ID test: {ID_TEST_SIZE:,}")
    print(f"  CD test: {CD_TEST_SIZE:,}")

    # Also count episodes per seed from RL scores
    rl_path = RESULTS / "E0_score_dump/scores.parquet"
    if rl_path.exists():
        rl_df = pd.read_parquet(rl_path)
        ep_counts = rl_df.groupby(["regime", "dataset", "seed"]).size()
        data_info["rl_episodes_per_seed"] = {
            "description": "Episodes per (regime, dataset, seed)",
            "sample": {str(k): int(v) for k, v in ep_counts.head(10).items()},
            "total_rows": len(rl_df),
        }
        print(f"  RL total rows: {len(rl_df):,}")
        print(f"  Sample per-seed counts: {ep_counts.head(4).to_dict()}")

    # =====================================================================
    # Save
    # =====================================================================
    out_path = RESULTS / "repro.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n✓ Saved: {out_path}")


if __name__ == "__main__":
    main()
