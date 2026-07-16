"""
ThreatMind Intrinsic Curiosity Module (ICM).

File: src/rl/curiosity.py
Dependencies: torch, numpy
Phase: 2 — RL Training

Implements Intrinsic Curiosity Module (ICM) from Pathak et al. 2017.
Provides curiosity-driven exploration bonus to encourage the agent
to investigate novel states rather than repeating safe actions.

Architecture:
    Forward Model: φ(s_t) + a_t → φ̂(s_{t+1})
    Inverse Model: φ(s_t) + φ(s_{t+1}) → â_t
    Curiosity Bonus: β * ||φ̂(s_{t+1}) - φ(s_{t+1})||²

The ICM provides intrinsic reward that helps the agent explore
diverse investigation strategies during early training.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not available. ICM will use numpy fallback.")


class ICMModule:
    """
    Intrinsic Curiosity Module for exploration bonus.

    When PyTorch is available, uses neural network forward/inverse models.
    Falls back to numpy-based distance measure when torch is unavailable.

    Example:
        >>> icm = ICMModule(state_dim=256, action_dim=5)
        >>> bonus = icm.compute_bonus(obs, next_obs, action)
        >>> total_reward = extrinsic_reward + 0.1 * bonus
    """

    def __init__(
        self,
        state_dim: int = 256,
        action_dim: int = 5,
        feature_dim: int = 64,
        lr: float = 1e-3,
        beta: float = 0.2,
        eta: float = 0.1,
    ) -> None:
        """
        Initialize ICM.

        Args:
            state_dim: Observation dimension.
            action_dim: Number of discrete actions.
            feature_dim: Encoded feature dimension.
            lr: Learning rate for ICM networks.
            beta: Weight for forward vs inverse loss (β).
            eta: Curiosity bonus scaling factor (η).
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.feature_dim = feature_dim
        self.beta = beta
        self.eta = eta

        if TORCH_AVAILABLE:
            self._init_torch(lr)
        else:
            self._prev_states: list[np.ndarray] = []

        self._total_bonus = 0.0
        self._call_count = 0
        logger.info(
            "ICM initialized: state_dim=%d, feature_dim=%d, beta=%.2f, eta=%.2f, torch=%s",
            state_dim, feature_dim, beta, eta, TORCH_AVAILABLE,
        )

    def _init_torch(self, lr: float) -> None:
        """Initialize PyTorch models."""
        # Feature encoder: s → φ(s)
        self.feature_encoder = nn.Sequential(
            nn.Linear(self.state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, self.feature_dim),
            nn.ReLU(),
        )

        # Forward model: φ(s_t) + a_t → φ̂(s_{t+1})
        self.forward_model = nn.Sequential(
            nn.Linear(self.feature_dim + self.action_dim, 128),
            nn.ReLU(),
            nn.Linear(128, self.feature_dim),
        )

        # Inverse model: φ(s_t) + φ(s_{t+1}) → â_t
        self.inverse_model = nn.Sequential(
            nn.Linear(self.feature_dim * 2, 128),
            nn.ReLU(),
            nn.Linear(128, self.action_dim),
        )

        self.optimizer = optim.Adam(
            list(self.feature_encoder.parameters())
            + list(self.forward_model.parameters())
            + list(self.inverse_model.parameters()),
            lr=lr,
        )

    def compute_bonus(
        self,
        obs: np.ndarray,
        next_obs: np.ndarray,
        action: int,
    ) -> float:
        """
        Compute intrinsic curiosity bonus.

        Args:
            obs: Current observation (state_dim,).
            next_obs: Next observation (state_dim,).
            action: Action taken (integer).

        Returns:
            Curiosity bonus (float, always ≥ 0).
        """
        self._call_count += 1

        if TORCH_AVAILABLE:
            bonus = self._compute_torch(obs, next_obs, action)
        else:
            bonus = self._compute_numpy(obs, next_obs, action)

        self._total_bonus += bonus
        return bonus

    def _compute_torch(
        self,
        obs: np.ndarray,
        next_obs: np.ndarray,
        action: int,
    ) -> float:
        """Compute curiosity bonus using PyTorch forward model."""
        with torch.no_grad():
            s = torch.FloatTensor(obs).unsqueeze(0)
            s_next = torch.FloatTensor(next_obs).unsqueeze(0)

            # Encode states
            phi_s = self.feature_encoder(s)
            phi_s_next = self.feature_encoder(s_next)

            # One-hot action
            a_onehot = torch.zeros(1, self.action_dim)
            a_onehot[0, action] = 1.0

            # Forward prediction
            fwd_input = torch.cat([phi_s, a_onehot], dim=1)
            phi_s_next_pred = self.forward_model(fwd_input)

            # Prediction error = curiosity
            error = torch.mean((phi_s_next_pred - phi_s_next) ** 2).item()

        return float(self.eta * error)

    def _compute_numpy(
        self,
        obs: np.ndarray,
        next_obs: np.ndarray,
        action: int,
    ) -> float:
        """Fallback: simple state-distance curiosity."""
        distance = float(np.mean((obs - next_obs) ** 2))
        return self.eta * distance

    def train_step(
        self,
        obs_batch: np.ndarray,
        next_obs_batch: np.ndarray,
        action_batch: np.ndarray,
    ) -> dict[str, float]:
        """
        Train the ICM on a batch of transitions.

        Args:
            obs_batch: Batch of observations (N, state_dim).
            next_obs_batch: Batch of next observations (N, state_dim).
            action_batch: Batch of actions (N,) integers.

        Returns:
            Dict with 'forward_loss', 'inverse_loss', 'total_loss'.
        """
        if not TORCH_AVAILABLE:
            return {"forward_loss": 0.0, "inverse_loss": 0.0, "total_loss": 0.0}

        s = torch.FloatTensor(obs_batch)
        s_next = torch.FloatTensor(next_obs_batch)
        a = torch.LongTensor(action_batch)

        # Encode
        phi_s = self.feature_encoder(s)
        phi_s_next = self.feature_encoder(s_next)

        # Forward model loss
        a_onehot = torch.zeros(len(a), self.action_dim)
        a_onehot.scatter_(1, a.unsqueeze(1), 1.0)
        fwd_input = torch.cat([phi_s, a_onehot], dim=1)
        phi_pred = self.forward_model(fwd_input)
        forward_loss = torch.mean((phi_pred - phi_s_next.detach()) ** 2)

        # Inverse model loss
        inv_input = torch.cat([phi_s, phi_s_next], dim=1)
        action_pred = self.inverse_model(inv_input)
        inverse_loss = nn.CrossEntropyLoss()(action_pred, a)

        # Combined loss
        total_loss = self.beta * forward_loss + (1 - self.beta) * inverse_loss

        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()

        return {
            "forward_loss": forward_loss.item(),
            "inverse_loss": inverse_loss.item(),
            "total_loss": total_loss.item(),
        }

    @property
    def avg_bonus(self) -> float:
        """Average curiosity bonus across all calls."""
        if self._call_count == 0:
            return 0.0
        return self._total_bonus / self._call_count

    def reset_stats(self) -> None:
        """Reset running statistics."""
        self._total_bonus = 0.0
        self._call_count = 0


class SemanticICMModule:
    """
    Semantic Intrinsic Curiosity Module (SCM).

    Extends Pathak et al. 2017 ICM to operate in LLM embedding space.
    Instead of computing curiosity from raw observation prediction error,
    SCM computes it from semantic embedding prediction error:

        φ_LLM(s_t) = SentenceEncoder(reasoning_t)
        φ̂_LLM(s_{t+1}) = ForwardModel(φ_LLM(s_t), a_t)
        r_curiosity = η · ||φ̂_LLM(s_{t+1}) - φ_LLM(s_{t+1})||²

    This drives the agent to explore semantically novel investigation
    paths — e.g., investigating lateral movement after only seeing
    brute force, rather than repeating the same queries.

    Key difference from standard ICM:
    - Standard ICM: curiosity in pixel/raw observation space
    - SCM: curiosity in semantic/language space (LLM embeddings)

    Example:
        >>> scm = SemanticICMModule(embedding_dim=128, action_dim=5)
        >>> bonus = scm.compute_bonus(llm_emb_t, llm_emb_t1, action)
        >>> total_reward = extrinsic + 0.1 * bonus
    """

    def __init__(
        self,
        embedding_dim: int = 128,
        action_dim: int = 5,
        feature_dim: int = 64,
        lr: float = 1e-3,
        beta: float = 0.2,
        eta: float = 0.1,
    ) -> None:
        """
        Initialize Semantic Curiosity Module.

        Args:
            embedding_dim: LLM embedding dimension (default 128).
            action_dim: Number of discrete actions.
            feature_dim: Internal feature dimension for forward/inverse models.
            lr: Learning rate.
            beta: Weight for forward vs inverse loss.
            eta: Curiosity bonus scaling factor.
        """
        self.embedding_dim = embedding_dim
        self.action_dim = action_dim
        self.feature_dim = feature_dim
        self.beta = beta
        self.eta = eta

        self._total_bonus = 0.0
        self._call_count = 0
        self._novelty_scores: list[float] = []

        if TORCH_AVAILABLE:
            self._init_torch(lr)
        else:
            logger.warning("SCM: PyTorch unavailable, using cosine fallback.")

        logger.info(
            "SemanticICM initialized: emb_dim=%d, feat_dim=%d, eta=%.2f, torch=%s",
            embedding_dim, feature_dim, eta, TORCH_AVAILABLE,
        )

    def _init_torch(self, lr: float) -> None:
        """Initialize PyTorch forward/inverse models for semantic space."""
        import torch.nn as nn
        import torch.optim as optim

        # Semantic feature encoder: φ(e_LLM) → φ_semantic
        self.semantic_encoder = nn.Sequential(
            nn.Linear(self.embedding_dim, self.feature_dim),
            nn.LayerNorm(self.feature_dim),
            nn.ReLU(),
        )

        # Forward model: φ(e_t) + a_t → φ̂(e_{t+1})
        self.forward_model = nn.Sequential(
            nn.Linear(self.feature_dim + self.action_dim, self.feature_dim * 2),
            nn.ReLU(),
            nn.Linear(self.feature_dim * 2, self.feature_dim),
        )

        # Inverse model: φ(e_t) + φ(e_{t+1}) → â_t
        self.inverse_model = nn.Sequential(
            nn.Linear(self.feature_dim * 2, self.feature_dim),
            nn.ReLU(),
            nn.Linear(self.feature_dim, self.action_dim),
        )

        self.optimizer = optim.Adam(
            list(self.semantic_encoder.parameters())
            + list(self.forward_model.parameters())
            + list(self.inverse_model.parameters()),
            lr=lr,
        )

    def compute_bonus(
        self,
        llm_embedding: np.ndarray,
        next_llm_embedding: np.ndarray,
        action: int,
    ) -> float:
        """
        Compute semantic curiosity bonus.

        Args:
            llm_embedding: Current step's LLM embedding (embedding_dim,).
            next_llm_embedding: Next step's LLM embedding (embedding_dim,).
            action: Action taken (integer index).

        Returns:
            Semantic curiosity bonus (float, ≥ 0).
        """
        self._call_count += 1

        if TORCH_AVAILABLE:
            bonus = self._compute_torch(llm_embedding, next_llm_embedding, action)
        else:
            bonus = self._compute_cosine(llm_embedding, next_llm_embedding)

        self._total_bonus += bonus
        self._novelty_scores.append(bonus)
        return bonus

    def _compute_torch(
        self,
        emb: np.ndarray,
        next_emb: np.ndarray,
        action: int,
    ) -> float:
        """Compute curiosity using semantic forward model prediction error."""
        import torch

        with torch.no_grad():
            e_t = torch.FloatTensor(emb).unsqueeze(0)
            e_t1 = torch.FloatTensor(next_emb).unsqueeze(0)

            # Encode to semantic feature space
            phi_t = self.semantic_encoder(e_t)
            phi_t1 = self.semantic_encoder(e_t1)

            # One-hot action
            a_onehot = torch.zeros(1, self.action_dim)
            a_onehot[0, action] = 1.0

            # Forward prediction in semantic space
            fwd_input = torch.cat([phi_t, a_onehot], dim=1)
            phi_t1_pred = self.forward_model(fwd_input)

            # Semantic prediction error = semantic curiosity
            error = torch.mean((phi_t1_pred - phi_t1) ** 2).item()

        return float(self.eta * error)

    def _compute_cosine(
        self,
        emb: np.ndarray,
        next_emb: np.ndarray,
    ) -> float:
        """Fallback: cosine distance as semantic curiosity."""
        norm_a = np.linalg.norm(emb)
        norm_b = np.linalg.norm(next_emb)
        if norm_a < 1e-8 or norm_b < 1e-8:
            return self.eta
        cosine_sim = np.dot(emb, next_emb) / (norm_a * norm_b)
        # Higher distance → higher curiosity
        return float(self.eta * (1.0 - cosine_sim))

    def train_step(
        self,
        emb_batch: np.ndarray,
        next_emb_batch: np.ndarray,
        action_batch: np.ndarray,
    ) -> dict[str, float]:
        """
        Train SCM on a batch of (embedding, next_embedding, action) tuples.

        Returns:
            Dict with forward_loss, inverse_loss, total_loss.
        """
        if not TORCH_AVAILABLE:
            return {"forward_loss": 0.0, "inverse_loss": 0.0, "total_loss": 0.0}

        import torch
        import torch.nn as nn

        e_t = torch.FloatTensor(emb_batch)
        e_t1 = torch.FloatTensor(next_emb_batch)
        a = torch.LongTensor(action_batch)

        # Encode
        phi_t = self.semantic_encoder(e_t)
        phi_t1 = self.semantic_encoder(e_t1)

        # Forward model loss (in semantic space)
        a_onehot = torch.zeros(len(a), self.action_dim)
        a_onehot.scatter_(1, a.unsqueeze(1), 1.0)
        fwd_input = torch.cat([phi_t, a_onehot], dim=1)
        phi_pred = self.forward_model(fwd_input)
        forward_loss = torch.mean((phi_pred - phi_t1.detach()) ** 2)

        # Inverse model loss
        inv_input = torch.cat([phi_t, phi_t1], dim=1)
        action_pred = self.inverse_model(inv_input)
        inverse_loss = nn.CrossEntropyLoss()(action_pred, a)

        # Combined
        total_loss = self.beta * forward_loss + (1 - self.beta) * inverse_loss

        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()

        return {
            "forward_loss": forward_loss.item(),
            "inverse_loss": inverse_loss.item(),
            "total_loss": total_loss.item(),
        }

    @property
    def avg_bonus(self) -> float:
        """Average semantic curiosity bonus."""
        if self._call_count == 0:
            return 0.0
        return self._total_bonus / self._call_count

    @property
    def novelty_trend(self) -> float:
        """Trend of novelty scores (positive = increasing novelty)."""
        if len(self._novelty_scores) < 2:
            return 0.0
        recent = self._novelty_scores[-10:]
        return (recent[-1] - recent[0]) / len(recent)

    def reset_stats(self) -> None:
        """Reset running statistics."""
        self._total_bonus = 0.0
        self._call_count = 0
        self._novelty_scores.clear()

