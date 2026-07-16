"""
Makale A — Fusion Features Extractor (EN KRİTİK MODÜL).

File: src/makaleA/fusion_features_extractor.py
RUNBOOK step: Faz 2 — C3 Training (used as policy_kwargs)

SB3 BaseFeaturesExtractor subclass that contains the trainable projection
layer. This is the ONLY way for PPO gradients to flow into the projection
because environment observations are numpy arrays (no gradient).

Architecture:
    Input:  R^4352  = [base_state R^256 ‖ raw_llm_embedding R^4096]
    Inside:
        base   = obs[:, :256]                          # passthrough
        raw    = obs[:, 256:]                          # (B, 4096)
        proj   = Linear(4096 → 128) + LayerNorm + Tanh  # TRAINABLE
        out    = concat([base, proj(raw)])             # (B, 384)
    features_dim = 384
    Policy net_arch = [256, 256]  (same width as v1 for fair comparison)

LayerNorm is mandatory: 4096-dim LLM hidden states have incompatible
scale with the base_state features.

Ablation flag: --freeze-projection freezes the projection weights so
it becomes a random (Johnson–Lindenstrauss) projection for comparison.

Input:  Observation of shape (B, 4352)
Output: Feature tensor of shape (B, 384) for PPO policy network
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

try:
    import gym
except ImportError:
    import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

logger = logging.getLogger(__name__)


class FusionFeaturesExtractor(BaseFeaturesExtractor):
    """
    SB3-compatible features extractor with trainable LLM projection.

    The projection layer (Linear → LayerNorm → Tanh) compresses the raw
    R^4096 LLM embedding to R^128 inside the policy network, enabling
    end-to-end PPO gradient training.

    The base state (R^256) is passed through unchanged and concatenated
    with the projected embedding to form R^384 policy input.

    Args:
        observation_space: gym.spaces.Box with shape (4352,)
        base_dim: Dimension of base state (256)
        raw_llm_dim: Dimension of raw LLM embedding (4096)
        projection_out: Output dim of projection (128)
        freeze_projection: If True, projection weights are frozen (ablation)

    Example:
        >>> import gymnasium as gym
        >>> obs_space = gym.spaces.Box(-np.inf, np.inf, shape=(4352,))
        >>> extractor = FusionFeaturesExtractor(obs_space)
        >>> x = torch.randn(8, 4352)
        >>> out = extractor(x)
        >>> out.shape
        torch.Size([8, 384])
    """

    def __init__(
        self,
        observation_space: gym.spaces.Box,
        base_dim: int = 256,
        raw_llm_dim: int = 4096,
        projection_out: int = 128,
        freeze_projection: bool = False,
    ) -> None:
        features_dim = base_dim + projection_out  # 256 + 128 = 384
        super().__init__(observation_space, features_dim=features_dim)

        self.base_dim = base_dim
        self.raw_llm_dim = raw_llm_dim
        self.projection_out = projection_out

        expected_obs_dim = base_dim + raw_llm_dim
        actual_obs_dim = observation_space.shape[0]
        if actual_obs_dim != expected_obs_dim:
            raise ValueError(
                f"Observation space dim {actual_obs_dim} != "
                f"expected {expected_obs_dim} (base={base_dim} + llm={raw_llm_dim})"
            )

        # Trainable projection: Linear(4096 → 128) + LayerNorm(128) + Tanh
        self.projection = nn.Sequential(
            nn.Linear(raw_llm_dim, projection_out),
            nn.LayerNorm(projection_out),
            nn.Tanh(),
        )

        if freeze_projection:
            for param in self.projection.parameters():
                param.requires_grad = False
            logger.info(
                "FusionFeaturesExtractor: projection FROZEN (random JL projection)"
            )
        else:
            logger.info(
                "FusionFeaturesExtractor: projection TRAINABLE "
                "(Linear(%d→%d) + LayerNorm + Tanh)",
                raw_llm_dim, projection_out,
            )

        logger.info(
            "FusionFeaturesExtractor: obs_dim=%d → features_dim=%d "
            "(base=%d + proj=%d)",
            actual_obs_dim, features_dim, base_dim, projection_out,
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """
        Extract features from fused observations.

        Args:
            observations: (B, 4352) tensor containing
                [:, :256]  = base state
                [:, 256:]  = raw LLM embedding R^4096

        Returns:
            (B, 384) tensor: [base_state, projected_embedding]
        """
        base = observations[:, : self.base_dim]           # (B, 256)
        raw_llm = observations[:, self.base_dim :]        # (B, 4096)

        projected = self.projection(raw_llm)              # (B, 128)
        features = torch.cat([base, projected], dim=-1)   # (B, 384)

        return features


def get_policy_kwargs(
    freeze_projection: bool = False,
) -> Dict[str, object]:
    """
    Build SB3 policy_kwargs dict for PPO with FusionFeaturesExtractor.

    Returns dict suitable for:
        PPO("MlpPolicy", env, policy_kwargs=get_policy_kwargs())

    The net_arch is [256, 256] to match v1 for fair comparison.
    """
    return {
        "features_extractor_class": FusionFeaturesExtractor,
        "features_extractor_kwargs": {
            "base_dim": 256,
            "raw_llm_dim": 4096,
            "projection_out": 128,
            "freeze_projection": freeze_projection,
        },
        "net_arch": [256, 256],
    }
