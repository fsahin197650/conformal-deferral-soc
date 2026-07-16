"""
ThreatMind Confidence-Gated LLM-RL Fusion.

File: src/rl/confidence_gate.py
Dependencies: torch, numpy
Phase: ML Novelty — Contribution 1

Implements a learnable gate mechanism that modulates the flow of
LLM-derived features into the RL agent's observation space based
on the estimated reliability of the LLM output.

When hallucination is detected or LLM confidence is low, the gate
suppresses LLM features and forces the agent to rely on raw
observation features. This prevents the RL policy from being
corrupted by unreliable LLM outputs.

Key insight: Unlike SayCan/Inner Monologue which blindly trust LLM,
CG-Fusion learns WHEN to trust vs. ignore LLM guidance.

Architecture:
    g_t = σ(W_g · [h_llm, conf, halluc_flag, step_ratio])
    s̃_t = g_t ⊙ f_llm(x_t) + (1 - g_t) ⊙ f_raw(x_t)
    π(a|s̃_t) = PPO(s̃_t)
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not available. ConfidenceGate will use bypass mode.")


class ConfidenceGateNetwork(nn.Module if TORCH_AVAILABLE else object):
    """
    Learnable gate that modulates LLM feature flow based on confidence.

    The gate takes LLM embedding, scalar confidence, hallucination flag,
    and step progress as inputs, producing a 128-dim gate vector in [0,1].

    When gate ≈ 1: Trust LLM features (high confidence, no hallucination)
    When gate ≈ 0: Ignore LLM, rely on raw observation features

    Example:
        >>> gate = ConfidenceGateNetwork(llm_dim=128)
        >>> gate_vec = gate(llm_embedding, confidence=0.9, halluc=False, step_ratio=0.3)
        >>> gated_state = gate_vec * llm_features + (1 - gate_vec) * raw_features
    """

    def __init__(
        self,
        llm_dim: int = 128,
        hidden_dim: int = 64,
        context_dim: int = 3,  # confidence + halluc_flag + step_ratio
    ) -> None:
        """
        Initialize ConfidenceGateNetwork.

        Args:
            llm_dim: Dimension of LLM embedding (default: 128).
            hidden_dim: Hidden layer size for gate network.
            context_dim: Number of scalar context features.
        """
        if not TORCH_AVAILABLE:
            self.llm_dim = llm_dim
            self.bypass = True
            logger.warning("ConfidenceGate in bypass mode (no PyTorch).")
            return

        super().__init__()
        self.llm_dim = llm_dim
        self.bypass = False

        # Gate network: [llm_summary, confidence, halluc, step_ratio] → gate
        # We compress the LLM embedding to a small summary first
        self.llm_compressor = nn.Sequential(
            nn.Linear(llm_dim, hidden_dim),
            nn.ReLU(),
        )

        # Main gate: compressed_llm (hidden_dim) + context (3) → gate (llm_dim)
        self.gate_network = nn.Sequential(
            nn.Linear(hidden_dim + context_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, llm_dim),
            nn.Sigmoid(),  # Output in [0, 1]
        )

        # Learnable bias toward trusting LLM (initially gate ≈ 0.7)
        # This ensures the gate starts by mostly trusting LLM
        nn.init.constant_(self.gate_network[-2].bias, 0.85)

        logger.info(
            "ConfidenceGateNetwork initialized: llm_dim=%d, hidden=%d",
            llm_dim, hidden_dim,
        )

    def forward(
        self,
        llm_embedding: torch.Tensor,
        confidence: torch.Tensor,
        halluc_flag: torch.Tensor,
        step_ratio: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute gate vector.

        Args:
            llm_embedding: LLM embedding tensor (batch, llm_dim).
            confidence: LLM confidence scalar (batch, 1).
            halluc_flag: Hallucination flag 0/1 (batch, 1).
            step_ratio: Investigation progress 0-1 (batch, 1).

        Returns:
            Gate vector (batch, llm_dim) with values in [0, 1].
        """
        # Compress LLM embedding
        llm_summary = self.llm_compressor(llm_embedding)

        # Concatenate with context scalars
        context = torch.cat([confidence, halluc_flag, step_ratio], dim=-1)
        gate_input = torch.cat([llm_summary, context], dim=-1)

        # Compute gate
        gate = self.gate_network(gate_input)

        return gate

    def compute_gate_numpy(
        self,
        llm_embedding: np.ndarray,
        confidence: float,
        halluc_flag: bool,
        step_ratio: float,
    ) -> np.ndarray:
        """
        Compute gate vector from numpy inputs (for inference).

        Args:
            llm_embedding: LLM embedding (llm_dim,).
            confidence: LLM confidence [0, 1].
            halluc_flag: Whether hallucination was detected.
            step_ratio: step / max_steps [0, 1].

        Returns:
            Gate vector (llm_dim,) with values in [0, 1].
        """
        if self.bypass:
            # Bypass: simple heuristic gate
            gate_val = confidence * (0.3 if halluc_flag else 1.0)
            return np.full(self.llm_dim, gate_val, dtype=np.float32)

        with torch.no_grad():
            llm_t = torch.FloatTensor(llm_embedding).unsqueeze(0)
            conf_t = torch.FloatTensor([[confidence]])
            halluc_t = torch.FloatTensor([[1.0 if halluc_flag else 0.0]])
            step_t = torch.FloatTensor([[step_ratio]])

            gate = self.forward(llm_t, conf_t, halluc_t, step_t)

        return gate.squeeze(0).numpy()


def apply_confidence_gate(
    full_state: np.ndarray,
    gate: ConfidenceGateNetwork,
    confidence: float,
    halluc_flag: bool,
    step_ratio: float,
) -> np.ndarray:
    """
    Apply confidence gate to a 256-dim state vector.

    The gate modulates the LLM embedding portion [0:128] of the state.
    Non-LLM features [128:256] pass through unchanged.

    Args:
        full_state: Full 256-dim state vector.
        gate: ConfidenceGateNetwork instance.
        confidence: LLM confidence [0, 1].
        halluc_flag: Whether hallucination was detected.
        step_ratio: step / max_steps [0, 1].

    Returns:
        Gated 256-dim state vector.
    """
    gated_state = full_state.copy()

    # Extract LLM embedding portion
    llm_features = full_state[:128]

    # Compute gate
    gate_vec = gate.compute_gate_numpy(
        llm_features, confidence, halluc_flag, step_ratio,
    )

    # Apply gate: gated = gate * llm + (1 - gate) * zero-centered
    # When gate→0, LLM features are replaced with neutral values (0)
    gated_state[:128] = gate_vec * llm_features

    return gated_state
