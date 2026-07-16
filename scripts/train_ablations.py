#!/usr/bin/env python3
"""
ThreatMind — Real Ablation Training Script.

Trains separate PPO models with different component configurations
for rigorous ablation study. Each model learns a genuinely different
policy because it receives different reward signals during training.

Variants:
    1. full:          All components (curiosity + halluc penalty + CTI)
    2. no-curiosity:  disable_curiosity → no curiosity bonus in reward
    3. no-hp-ppo:     disable_halluc_penalty → no hallucination penalty
    4. no-cti:        disable_cti → CTI queries degraded
    5. rl-only:       All 3 disabled → pure RL baseline

Usage:
    python scripts/train_ablations.py --timesteps 100000
    python scripts/train_ablations.py --variant no-curiosity --timesteps 50000
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from src.rl.threat_hunt_env import ThreatHuntEnv

logger = logging.getLogger("threatmind.ablation_train")

# Ablation configurations: (name, enable_curiosity, enable_halluc_penalty, enable_cti)
ABLATION_CONFIGS = {
    "full":          (True,  True,  True),
    "no-curiosity":  (False, True,  True),
    "no-hp-ppo":     (True,  False, True),
    "no-cti":        (True,  True,  False),
    "rl-only":       (False, False, False),
}


class ProgressCallback(BaseCallback):
    """Logs training progress."""

    def __init__(self, log_interval: int = 2000, verbose: int = 0):
        super().__init__(verbose)
        self.log_interval = log_interval
        self._ep_rewards: list[float] = []
        self._ep_lengths: list[int] = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self._ep_rewards.append(info["episode"]["r"])
                self._ep_lengths.append(info["episode"]["l"])

        if self.num_timesteps % self.log_interval == 0 and self._ep_rewards:
            recent = self._ep_rewards[-50:]
            logger.info(
                "  Step %d | Episodes: %d | Reward: %.3f ± %.3f | Length: %.1f",
                self.num_timesteps, len(self._ep_rewards),
                np.mean(recent), np.std(recent), np.mean(self._ep_lengths[-50:]),
            )
        return True


def make_ablation_env(
    enable_curiosity: bool,
    enable_halluc_penalty: bool,
    enable_cti: bool,
    seed: int = 0,
) -> ThreatHuntEnv:
    """Create ThreatHuntEnv with ablation flags."""
    return ThreatHuntEnv(
        max_steps=20,
        threat_probability=0.6,
        enable_curiosity=enable_curiosity,
        enable_halluc_penalty=enable_halluc_penalty,
        enable_cti=enable_cti,
    )


def train_variant(
    name: str,
    enable_curiosity: bool,
    enable_halluc_penalty: bool,
    enable_cti: bool,
    timesteps: int,
    seed: int,
    output_dir: Path,
    n_envs: int = 4,
) -> Path:
    """Train a single ablation variant."""
    logger.info("=" * 60)
    logger.info("Training: %s", name)
    logger.info("  curiosity=%s, halluc_penalty=%s, cti=%s",
                enable_curiosity, enable_halluc_penalty, enable_cti)
    logger.info("  timesteps=%d, seed=%d, n_envs=%d", timesteps, seed, n_envs)
    logger.info("=" * 60)

    # Suppress noisy internal logs
    for noisy in [
        "src.core.investigation_fsm", "src.rl.threat_hunt_env",
        "src.tools.orchestrator", "src.core.langgraph_react",
    ]:
        logging.getLogger(noisy).setLevel(logging.WARNING)

    env = DummyVecEnv([
        lambda ec=enable_curiosity, eh=enable_halluc_penalty, ect=enable_cti, s=i: make_ablation_env(ec, eh, ect, s)
        for i in range(n_envs)
    ])

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=0,
        seed=seed,
        policy_kwargs=dict(
            net_arch=dict(pi=[256, 128], vf=[256, 128]),
        ),
    )

    callback = ProgressCallback(log_interval=2000, verbose=1)
    model.learn(total_timesteps=timesteps, callback=callback, progress_bar=True)

    # Save model
    model_path = output_dir / f"ppo_ablation_{name}"
    model.save(str(model_path))
    env.close()

    logger.info("Saved: %s", model_path)
    return model_path


def main():
    parser = argparse.ArgumentParser(
        description="ThreatMind Ablation Training",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--variant", type=str, default="all",
                        choices=["all"] + list(ABLATION_CONFIGS.keys()),
                        help="Which variant to train")
    parser.add_argument("--timesteps", type=int, default=100_000,
                        help="Total training timesteps per variant")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--n-envs", type=int, default=4,
                        help="Number of parallel environments")
    parser.add_argument("--output-dir", type=str, default="models/ablation",
                        help="Where to save trained models")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.variant == "all":
        variants = ABLATION_CONFIGS
    else:
        variants = {args.variant: ABLATION_CONFIGS[args.variant]}

    results = {}
    for name, (ec, eh, ect) in variants.items():
        model_path = train_variant(
            name=name,
            enable_curiosity=ec,
            enable_halluc_penalty=eh,
            enable_cti=ect,
            timesteps=args.timesteps,
            seed=args.seed,
            output_dir=output_dir,
            n_envs=args.n_envs,
        )
        results[name] = str(model_path)

    logger.info("")
    logger.info("=" * 60)
    logger.info("ABLATION TRAINING COMPLETE")
    logger.info("=" * 60)
    for name, path in results.items():
        logger.info("  %s → %s", name, path)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    main()
