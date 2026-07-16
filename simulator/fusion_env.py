"""
Makale A — Fusion Environment (R^4352 observation space).

File: src/makaleA/fusion_env.py
RUNBOOK step: Faz 2 — C3 Training (environment wrapper)

Wraps the existing ThreatHuntEnv to produce R^4352 observations by
concatenating the raw R^4096 LLM embedding with the base R^256 state.

Key differences from src/fusion/fusion_env.py (v2):
    1. Observation space: Box(4352,) instead of Box(384,)
    2. Concatenates RAW R^4096 (not projected R^128)
    3. Uses LLMEmbedderA (last-token pooling, content-hash cache)
    4. Reward, action space, H=20, γ=0.99 → IDENTICAL to v1

The projection from R^4096 → R^128 happens INSIDE the policy network
(FusionFeaturesExtractor), NOT in the environment.

Input:  Standard ThreatHuntEnv signals
Output: R^4352 = [base_state R^256 ‖ raw_llm_embedding R^4096]
"""

from __future__ import annotations

import logging
from typing import Any, Optional

try:
    import gym
    from gym import spaces
except ImportError:
    import gymnasium as gym
    from gymnasium import spaces
import numpy as np

from src.rl.threat_hunt_env import ThreatHuntEnv
from src.models.investigation import ACTION_MAP

logger = logging.getLogger(__name__)

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class FusionEnvA(ThreatHuntEnv):
    """
    Gymnasium environment with R^4352 observation space for Makale A.

    Wraps ThreatHuntEnv and extends every observation with a raw 4096-dim
    LLM embedding extracted via last-token pooling.

    Observation layout:
        [0:256]    — Base state from StateEncoder (same as v1)
        [256:4352] — Raw LLM embedding from Mistral-7B (R^4096)

    Reward, action space, H=20, γ=0.99 are IDENTICAL to v1.

    Args:
        llm_embedder: LLMEmbedderA or MockLLMEmbedderA instance
        dataset: Dataset name for logging
        seed: Random seed
        **kwargs: Forwarded to ThreatHuntEnv

    Example:
        >>> from src.makaleA.llm_embedder import MockLLMEmbedderA
        >>> embedder = MockLLMEmbedderA(seed=42)
        >>> env = FusionEnvA(llm_embedder=embedder, seed=42)
        >>> obs, info = env.reset()
        >>> obs.shape
        (4352,)
    """

    RAW_LLM_DIM = 4096
    BASE_DIM = 256
    FUSED_DIM = BASE_DIM + RAW_LLM_DIM  # 4352

    def __init__(
        self,
        llm_embedder: Any = None,
        dataset: str = "CIC-IDS2017",
        seed: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        # Force base env to state_dim=256
        kwargs["state_dim"] = self.BASE_DIM
        super().__init__(**kwargs)

        self.llm_embedder = llm_embedder
        self.dataset_name = dataset

        # Override observation space to R^4352
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.FUSED_DIM,),
            dtype=np.float32,
        )

        # Current raw LLM embedding
        self._current_llm_embedding: Optional[np.ndarray] = None

        # Investigation text context
        self._evidence_text: str = ""
        self._alert_context: str = ""

        self._init_seed = seed

        logger.info(
            "FusionEnvA: fused_dim=%d (base=%d + llm=%d), dataset=%s, embedder=%s",
            self.FUSED_DIM, self.BASE_DIM, self.RAW_LLM_DIM,
            dataset, type(llm_embedder).__name__ if llm_embedder else "None",
        )

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset environment and extract initial LLM embedding."""
        base_obs, info = super().reset(seed=seed, options=options)

        # Build alert context text
        if self._current_alert:
            self._alert_context = (
                f"{self._current_alert.attack_type.value} "
                f"severity={self._current_alert.severity.value} "
                f"src={self._current_alert.src_ip}:{self._current_alert.src_port} "
                f"dst={self._current_alert.dst_ip}:{self._current_alert.dst_port} "
                f"confidence={self._current_alert.confidence:.2f}"
            )
        else:
            self._alert_context = "Unknown alert"

        self._evidence_text = ""

        # Extract initial LLM embedding
        self._current_llm_embedding = self._extract_llm_embedding()

        # Fuse
        fused_obs = self._fuse_observation(base_obs)
        info["fusion"] = {
            "llm_embedding_norm": float(np.linalg.norm(self._current_llm_embedding)),
            "fused_dim": self.FUSED_DIM,
        }

        return fused_obs, info

    def step(
        self, action: int,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Execute one step with LLM embedding re-extraction."""
        base_obs, reward, terminated, truncated, info = super().step(action)

        # Update evidence text
        action_effects = info.get("action_effects", {})
        self._update_evidence_text(action, action_effects)

        # Re-extract LLM embedding
        self._current_llm_embedding = self._extract_llm_embedding()

        fused_obs = self._fuse_observation(base_obs)
        info["fusion"] = {
            "llm_embedding_norm": float(np.linalg.norm(self._current_llm_embedding)),
            "evidence_length": len(self._evidence_text),
        }

        return fused_obs, reward, terminated, truncated, info

    def _extract_llm_embedding(self) -> np.ndarray:
        """Extract R^4096 embedding for current investigation state."""
        if self.llm_embedder is None:
            return np.zeros(self.RAW_LLM_DIM, dtype=np.float32)

        try:
            embedding = self.llm_embedder.get_embedding(
                alert_context=self._alert_context,
                evidence=self._evidence_text,
            )

            # Ensure correct shape
            if isinstance(embedding, np.ndarray):
                emb_np = embedding.astype(np.float32)
            elif TORCH_AVAILABLE and isinstance(embedding, torch.Tensor):
                emb_np = embedding.detach().cpu().numpy().astype(np.float32)
            else:
                emb_np = np.asarray(embedding, dtype=np.float32)

            if emb_np.shape != (self.RAW_LLM_DIM,):
                logger.warning(
                    "LLM embedding shape %s != (%d,), zero-padding",
                    emb_np.shape, self.RAW_LLM_DIM,
                )
                result = np.zeros(self.RAW_LLM_DIM, dtype=np.float32)
                length = min(len(emb_np.flatten()), self.RAW_LLM_DIM)
                result[:length] = emb_np.flatten()[:length]
                return result

            return emb_np

        except Exception as e:
            logger.warning("LLM embedding extraction failed: %s", e)
            return np.zeros(self.RAW_LLM_DIM, dtype=np.float32)

    def _fuse_observation(self, base_obs: np.ndarray) -> np.ndarray:
        """Concatenate base R^256 with raw LLM R^4096."""
        assert base_obs.shape == (self.BASE_DIM,), f"Base obs shape: {base_obs.shape}"
        assert self._current_llm_embedding.shape == (self.RAW_LLM_DIM,)

        fused = np.concatenate([
            base_obs,
            self._current_llm_embedding,
        ]).astype(np.float32)

        assert fused.shape == (self.FUSED_DIM,), f"Fused shape: {fused.shape}"
        return fused

    def _update_evidence_text(
        self, action: int, effects: dict[str, Any],
    ) -> None:
        """Update accumulated evidence text after an action."""
        action_name = ACTION_MAP[action].value
        new_iocs = effects.get("new_iocs", 0)
        verified = effects.get("verified_iocs", 0)
        new_mitre = effects.get("new_mitre", 0)
        confidence = effects.get("new_confidence", self._confidence)

        step_text = (
            f"Step {self._step_count}: {action_name} → "
            f"iocs={new_iocs} verified={verified} "
            f"mitre={new_mitre} conf={confidence:.2f}"
        )

        self._evidence_text += f" | {step_text}"
        if len(self._evidence_text) > 2000:
            self._evidence_text = self._evidence_text[-1500:]


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def make_fusion_env_a(
    llm_embedder: Any = None,
    dataset: str = "CIC-IDS2017",
    seed: Optional[int] = None,
    episode_generator: Any = None,
    enable_curiosity: bool = True,
    enable_halluc_penalty: bool = True,
    enable_cti: bool = True,
    **kwargs: Any,
) -> FusionEnvA:
    """Factory for creating FusionEnvA instances."""
    return FusionEnvA(
        llm_embedder=llm_embedder,
        dataset=dataset,
        seed=seed,
        episode_generator=episode_generator,
        enable_curiosity=enable_curiosity,
        enable_halluc_penalty=enable_halluc_penalty,
        enable_cti=enable_cti,
        **kwargs,
    )


if __name__ == "__main__":
    # Run manually — see RUNBOOK.md
    from src.makaleA.llm_embedder import MockLLMEmbedderA

    print("=== FusionEnvA Smoke Test ===")
    embedder = MockLLMEmbedderA(seed=42)
    env = FusionEnvA(llm_embedder=embedder, seed=42)

    obs, info = env.reset(seed=42)
    print(f"Reset observation shape: {obs.shape}")
    print(f"Fusion info: {info.get('fusion', {})}")

    total_reward = 0.0
    for step in range(5):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        print(f"  Step {step + 1}: action={action}, reward={reward:.3f}, obs_shape={obs.shape}")
        if terminated or truncated:
            break

    print(f"\nTotal reward: {total_reward:.3f}")
    print(f"Base state [0:5]:   {obs[:5]}")
    print(f"LLM embed [256:260]: {obs[256:260]}")
