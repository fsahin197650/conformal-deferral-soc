"""
Makale A — Hardened Evaluation Environment.

File: src/makaleA/hardened_env.py
RUNBOOK step: Faz 6–8 (hard regime training + evaluation)

Provides operationally-realistic investigation environments by adding:
  - Stealthy/evasive threats with low-confidence signals (rho_mimicry)
  - Noisy benign alerts with high-confidence false signals (rho_noisy_benign)
  - Gaussian feature noise on base R^256 state (feature_noise_sigma)
  - Borderline label noise simulating annotation error (borderline_fraction)

Two concrete classes:
  HardenedThreatHuntEnv  — for C1/C2 (R^256 obs, no LLM embedding)
  HardenedFusionEnvA     — for C3/C4 (R^4352 obs, preserves LLM embedding)

Regime "easy" reproduces original behavior exactly (backward-compatible).
Reward, action space, H=20, γ=0.99 are UNCHANGED.

Input:  regime config from makaleA_config.yaml
Output: Gymnasium environments with hardened episode generation
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np

from src.rl.threat_hunt_env import ThreatHuntEnv
from src.makaleA.fusion_env import FusionEnvA, make_fusion_env_a

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Default hardening parameters
# ---------------------------------------------------------------------------

# DECISION: Values chosen for operational realism, NOT to target specific F1/FPR.
# See implementation_plan.md "Hard preset parametreleri" for justification.
HARD_DEFAULTS = {
    "rho_mimicry": 0.15,          # 15% of threats get stealthy low-confidence signals
    "rho_noisy_benign": 0.20,     # 20% of benign alerts get high-confidence false signals
    "feature_noise_sigma": 0.10,  # Gaussian σ on base R^256 state features
    "borderline_fraction": 0.05,  # 5% label noise (annotation error simulation)
}

EASY_DEFAULTS = {
    "rho_mimicry": 0.0,
    "rho_noisy_benign": 0.0,
    "feature_noise_sigma": 0.0,
    "borderline_fraction": 0.0,
}


def get_regime_params(config: dict[str, Any], regime: str = "easy") -> dict[str, float]:
    """Get hardening parameters for the specified regime.

    Args:
        config: Full makaleA config dict.
        regime: "easy" or "hard".

    Returns:
        Dict with hardening parameter values.
    """
    if regime == "easy":
        return EASY_DEFAULTS.copy()
    elif regime == "hard":
        hardened_cfg = config.get("hardened", {})
        params = HARD_DEFAULTS.copy()
        # Override defaults with config values if present
        for key in params:
            if key in hardened_cfg:
                params[key] = float(hardened_cfg[key])
        return params
    else:
        raise ValueError(f"Unknown regime: {regime!r}. Must be 'easy' or 'hard'.")


# ---------------------------------------------------------------------------
# Hardening Mixin
# ---------------------------------------------------------------------------

class HardeningMixin:
    """Mixin that adds operationally-realistic difficulty to investigation environments.

    Applied to both base ThreatHuntEnv (C1/C2) and FusionEnvA (C3/C4).
    All hardening is controlled by regime parameters; regime="easy" is a no-op.

    This mixin expects the host class to have:
        - self._rng: np.random.Generator
        - self._ground_truth_is_threat: bool
        - self._confidence: float
    """

    def _init_hardening(
        self,
        rho_mimicry: float = 0.0,
        rho_noisy_benign: float = 0.0,
        feature_noise_sigma: float = 0.0,
        borderline_fraction: float = 0.0,
    ) -> None:
        """Store hardening parameters. Called from __init__."""
        self._rho_mimicry = rho_mimicry
        self._rho_noisy_benign = rho_noisy_benign
        self._feature_noise_sigma = feature_noise_sigma
        self._borderline_fraction = borderline_fraction
        self._is_stealthy = False     # set per-episode in reset
        self._is_noisy_benign = False  # set per-episode in reset
        self._hardening_active = any([
            rho_mimicry > 0, rho_noisy_benign > 0,
            feature_noise_sigma > 0, borderline_fraction > 0,
        ])
        if self._hardening_active:
            logger.info(
                "Hardening ACTIVE: mimicry=%.2f, noisy_benign=%.2f, "
                "noise_sigma=%.3f, borderline=%.2f",
                rho_mimicry, rho_noisy_benign,
                feature_noise_sigma, borderline_fraction,
            )

    def _apply_hardened_reset(self) -> None:
        """Apply hardening adjustments after base reset(). Modifies in-place.

        Must be called AFTER super().reset() has set:
            self._ground_truth_is_threat, self._confidence, self._rng
        """
        if not self._hardening_active:
            return

        rng = self._rng

        # --- Borderline label noise ---
        # DECISION: Label flip simulates real-world annotation error (~5%).
        # Affects ground truth BEFORE confidence adjustment.
        if self._borderline_fraction > 0 and rng.random() < self._borderline_fraction:
            self._ground_truth_is_threat = not self._ground_truth_is_threat
            logger.debug("Borderline flip: is_threat → %s", self._ground_truth_is_threat)

        # --- Stealthy threat (mimicry) ---
        # Real APTs use evasion techniques (MITRE T1036, T1027) that produce
        # low-confidence IDS alerts. These threats slip into the defer band
        # or below, creating genuine false-negative risk.
        self._is_stealthy = False
        if self._ground_truth_is_threat and rng.random() < self._rho_mimicry:
            self._is_stealthy = True
            # Override initial confidence to low range
            self._confidence = float(rng.uniform(0.30, 0.55))
            logger.debug("Stealthy threat: conf=%.2f", self._confidence)

        # --- Noisy benign (high-confidence false positive) ---
        # Real SIEM systems generate high-severity false alarms from
        # misconfigured rules, scanner traffic, or behavioral anomalies.
        # These create FP pressure that the gate must handle.
        self._is_noisy_benign = False
        if not self._ground_truth_is_threat and rng.random() < self._rho_noisy_benign:
            self._is_noisy_benign = True
            # Override initial confidence to high range
            self._confidence = float(rng.uniform(0.70, 0.92))
            logger.debug("Noisy benign: conf=%.2f", self._confidence)

    def _apply_hardened_observation(self, obs: np.ndarray) -> np.ndarray:
        """Add Gaussian feature noise to base R^256 state dimensions.

        Args:
            obs: Observation array (R^256 or R^4352).

        Returns:
            Observation with noise applied to base [0:256] dimensions only.
        """
        if self._feature_noise_sigma <= 0:
            return obs

        noised = obs.copy()
        # Only add noise to base state [0:256], never to LLM embedding [256:]
        base_dim = min(256, len(noised))
        noise = self._rng.normal(0.0, self._feature_noise_sigma, size=base_dim)
        noised[:base_dim] += noise.astype(np.float32)
        return noised

    def _apply_hardened_action_effects(self, effects: dict[str, Any]) -> dict[str, Any]:
        """Modify action effects for stealthy threats.

        Stealthy threats produce weaker confidence boosts, making it harder
        for the agent to reach high terminal confidence.
        """
        if not self._hardening_active:
            return effects

        if self._is_stealthy and self._ground_truth_is_threat:
            # DECISION: Stealthy threats get 50% of the normal confidence boost.
            # This prevents terminal confidence from reaching escalation threshold
            # as easily, creating genuine FN risk addressed by deferral.
            if "new_confidence" in effects:
                current = self._confidence
                delta = effects["new_confidence"] - current
                if delta > 0:
                    effects["new_confidence"] = current + delta * 0.5

        if self._is_noisy_benign and not self._ground_truth_is_threat:
            # DECISION: Noisy benign alerts get 50% dampened confidence drops.
            # CTI/investigation doesn't reduce confidence as fast,
            # so these stay in the defer band longer.
            if "new_confidence" in effects:
                current = self._confidence
                delta = effects["new_confidence"] - current
                if delta < 0:
                    effects["new_confidence"] = current + delta * 0.5

        return effects


# ---------------------------------------------------------------------------
# Concrete classes
# ---------------------------------------------------------------------------

class HardenedThreatHuntEnv(HardeningMixin, ThreatHuntEnv):
    """Hardened ThreatHuntEnv for base C1/C2 evaluation and training.

    When regime="easy", behavior is identical to ThreatHuntEnv.
    When regime="hard", applies stealthy threats, noisy benign alerts,
    feature noise, and borderline label flips.

    Reward, action space, H=20, γ=0.99 are UNCHANGED.
    """

    def __init__(
        self,
        rho_mimicry: float = 0.0,
        rho_noisy_benign: float = 0.0,
        feature_noise_sigma: float = 0.0,
        borderline_fraction: float = 0.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._init_hardening(
            rho_mimicry=rho_mimicry,
            rho_noisy_benign=rho_noisy_benign,
            feature_noise_sigma=feature_noise_sigma,
            borderline_fraction=borderline_fraction,
        )

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = super().reset(seed=seed, options=options)
        self._apply_hardened_reset()
        # Re-encode observation after confidence/label changes
        obs = self._get_observation()
        obs = self._apply_hardened_observation(obs)
        info["hardened"] = {
            "is_stealthy": self._is_stealthy,
            "is_noisy_benign": self._is_noisy_benign,
            "confidence_after_hardening": self._confidence,
        }
        return obs, info

    def _get_observation(self) -> np.ndarray:
        obs = super()._get_observation()
        return self._apply_hardened_observation(obs)

    def _simulate_action_effects(self, action) -> dict[str, Any]:
        effects = super()._simulate_action_effects(action)
        return self._apply_hardened_action_effects(effects)


class HardenedFusionEnvA(HardeningMixin, FusionEnvA):
    """Hardened FusionEnvA for fusion C3/C4 evaluation and training.

    Applies the same hardening as HardenedThreatHuntEnv but preserves
    the R^4096 LLM embedding untouched. Feature noise is applied ONLY
    to the base R^256 portion of the observation.

    Reward, action space, H=20, γ=0.99 are UNCHANGED.
    """

    def __init__(
        self,
        rho_mimicry: float = 0.0,
        rho_noisy_benign: float = 0.0,
        feature_noise_sigma: float = 0.0,
        borderline_fraction: float = 0.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._init_hardening(
            rho_mimicry=rho_mimicry,
            rho_noisy_benign=rho_noisy_benign,
            feature_noise_sigma=feature_noise_sigma,
            borderline_fraction=borderline_fraction,
        )

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        fused_obs, info = super().reset(seed=seed, options=options)
        self._apply_hardened_reset()
        # Re-extract base observation after confidence/label changes,
        # then re-fuse with (unchanged) LLM embedding
        base_obs = super(FusionEnvA, self)._get_observation()
        base_obs = self._apply_hardened_observation(base_obs)
        fused_obs = self._fuse_observation(base_obs)
        info["hardened"] = {
            "is_stealthy": self._is_stealthy,
            "is_noisy_benign": self._is_noisy_benign,
            "confidence_after_hardening": self._confidence,
        }
        return fused_obs, info

    def _fuse_observation(self, base_obs: np.ndarray) -> np.ndarray:
        """Override: apply feature noise to base portion before fusion."""
        noised_base = self._apply_hardened_observation(base_obs)
        return super()._fuse_observation(noised_base)

    def _simulate_action_effects(self, action) -> dict[str, Any]:
        effects = super()._simulate_action_effects(action)
        return self._apply_hardened_action_effects(effects)


# ---------------------------------------------------------------------------
# Factory functions
# ---------------------------------------------------------------------------

def make_hardened_base_env(
    regime_params: dict[str, float],
    episode_generator: Any = None,
    seed: Optional[int] = None,
    **kwargs: Any,
) -> HardenedThreatHuntEnv:
    """Factory for creating HardenedThreatHuntEnv (C1/C2).

    Args:
        regime_params: Dict from get_regime_params().
        episode_generator: Optional EpisodeGenerator for real data.
        seed: Random seed.

    Returns:
        HardenedThreatHuntEnv instance.
    """
    return HardenedThreatHuntEnv(
        rho_mimicry=regime_params.get("rho_mimicry", 0.0),
        rho_noisy_benign=regime_params.get("rho_noisy_benign", 0.0),
        feature_noise_sigma=regime_params.get("feature_noise_sigma", 0.0),
        borderline_fraction=regime_params.get("borderline_fraction", 0.0),
        max_steps=kwargs.pop("max_steps", 20),
        state_dim=kwargs.pop("state_dim", 256),
        threat_probability=kwargs.pop("threat_probability", 0.6),
        episode_generator=episode_generator,
        **kwargs,
    )


def make_hardened_fusion_env(
    regime_params: dict[str, float],
    llm_embedder: Any = None,
    dataset: str = "CIC-IDS2017",
    seed: Optional[int] = None,
    episode_generator: Any = None,
    **kwargs: Any,
) -> HardenedFusionEnvA:
    """Factory for creating HardenedFusionEnvA (C3/C4).

    Args:
        regime_params: Dict from get_regime_params().
        llm_embedder: LLM embedder instance.
        dataset: Dataset name.
        seed: Random seed.
        episode_generator: Optional EpisodeGenerator for real data.

    Returns:
        HardenedFusionEnvA instance.
    """
    return HardenedFusionEnvA(
        rho_mimicry=regime_params.get("rho_mimicry", 0.0),
        rho_noisy_benign=regime_params.get("rho_noisy_benign", 0.0),
        feature_noise_sigma=regime_params.get("feature_noise_sigma", 0.0),
        borderline_fraction=regime_params.get("borderline_fraction", 0.0),
        llm_embedder=llm_embedder,
        dataset=dataset,
        seed=seed,
        episode_generator=episode_generator,
        **kwargs,
    )
