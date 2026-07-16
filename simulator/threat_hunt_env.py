"""
ThreatMind Gymnasium RL Environment: ThreatHuntEnv-v1.

File: src/rl/threat_hunt_env.py
Dependencies: gymnasium, numpy
Phase: 1 — Foundation

A custom Gymnasium environment that simulates multi-step threat
investigation episodes. The RL agent navigates through investigation
states by choosing actions, receiving rewards based on investigation
quality, and learning to optimize investigation strategies.

Specification:
    Observation: Box(256,) — encoded investigation context
    Actions:     Discrete(5) — investigation actions
    Max Steps:   20 per episode
    Reward:      Composite (detection, enrichment, penalties)
"""

from __future__ import annotations

import logging
import uuid
from typing import TYPE_CHECKING, Any, Optional

try:
    import gym
    from gym import spaces
except ImportError:
    import gymnasium as gym
    from gymnasium import spaces
import numpy as np

from src.core.investigation_fsm import InvestigationFSM
from src.models.alert import Alert, AlertSeverity, AttackType
from src.models.investigation import (
    ACTION_MAP,
    FSMState,
    InvestigationAction,
    InvestigationState,
)
from src.rl.reward import RewardCalculator
from src.rl.state_encoder import StateEncoder

if TYPE_CHECKING:
    from src.data.episode_generator import Episode, EpisodeGenerator

logger = logging.getLogger(__name__)

# Action constants for readability
QUERY_MORE_LOGS = 0
INVESTIGATE_LATERAL = 1
QUERY_CTI = 2
ESCALATE = 3
CLOSE_FP = 4


class ThreatHuntEnv(gym.Env):
    """
    Gymnasium environment for autonomous threat hunting.

    The agent receives an alert and must investigate it by choosing
    actions that gather evidence, enrich context, and ultimately
    make a verdict (escalate or close as false positive).

    Each episode represents one investigation, starting from an
    alert and ending when the agent makes a terminal decision
    or reaches the maximum step limit.

    Attributes:
        observation_space: Box(256,) float32
        action_space: Discrete(5)
        metadata: Environment metadata for Gymnasium registration

    Example:
        >>> env = ThreatHuntEnv()
        >>> obs, info = env.reset()
        >>> obs.shape
        (256,)
        >>> obs, reward, terminated, truncated, info = env.step(0)
    """

    metadata = {"render_modes": ["human", "ansi"], "render_fps": 1}

    def __init__(
        self,
        max_steps: int = 20,
        state_dim: int = 256,
        threat_probability: float = 0.6,
        render_mode: Optional[str] = None,
        episode_generator: Optional["EpisodeGenerator"] = None,
        embedding_fn: Optional[callable] = None,
        # Ablation toggles for real ablation training
        enable_curiosity: bool = True,
        enable_halluc_penalty: bool = True,
        enable_cti: bool = True,
    ) -> None:
        """
        Initialize ThreatHuntEnv.

        Args:
            max_steps: Maximum steps per episode before truncation.
            state_dim: Dimension of observation vector.
            threat_probability: Probability that an alert is a true threat.
            render_mode: Rendering mode ('human', 'ansi', or None).
            episode_generator: Optional EpisodeGenerator for real data.
                               If None, uses synthetic mock data (Phase 1).
        """
        super().__init__()

        self.max_steps = max_steps
        self.state_dim = state_dim
        self.threat_probability = threat_probability
        self.render_mode = render_mode
        self._episode_generator = episode_generator
        self._embedding_fn = embedding_fn  # Optional: (str) -> np.ndarray[128]

        # Ablation flags (for real ablation training)
        self.enable_curiosity = enable_curiosity
        self.enable_halluc_penalty = enable_halluc_penalty
        self.enable_cti = enable_cti

        # Spaces
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(state_dim,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(5)

        # Components
        self.state_encoder = StateEncoder(state_dim)
        self.reward_calculator = RewardCalculator()

        # Episode state (initialized on reset)
        self._fsm: Optional[InvestigationFSM] = None
        self._investigation: Optional[InvestigationState] = None
        self._ground_truth_is_threat: bool = True
        self._step_count: int = 0
        self._ioc_count: int = 0
        self._verified_ioc_count: int = 0
        self._mitre_technique_count: int = 0
        self._confidence: float = 0.5
        self._confidence_trajectory: list[float] = []
        self._hallucination_count: int = 0
        self._episode_reward: float = 0.0
        self._current_alert: Optional[Alert] = None
        self._rng: np.random.Generator = np.random.default_rng()

        # Episode-specific simulation params (from data or defaults)
        self._ioc_discovery_rate: float = 0.3
        self._cti_match_probability: float = 0.5
        self._lateral_probability: float = 0.2
        self._mitre_techniques: list[str] = []
        self._episode_features: Optional[np.ndarray] = None

        mode = "real_data" if episode_generator else "mock"
        logger.info(
            "ThreatHuntEnv initialized: state_dim=%d, max_steps=%d, mode=%s",
            state_dim, max_steps, mode,
        )

    # Detect if we're on old gym (0.21.x) vs gymnasium
    _OLD_GYM = not hasattr(gym.Env, '__init_subclass__') or gym.__version__.startswith('0.')

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """
        Reset the environment for a new investigation episode.

        Args:
            seed: Random seed for reproducibility.
            options: Additional options (e.g., specific alert to investigate).

        Returns:
            Tuple of (observation, info_dict).
        """
        # Note: gym 0.21 Env.reset() is abstract, gymnasium uses it for seeding.
        # We handle seeding ourselves via self._rng, so skip super().reset().
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        # Generate episode from real data or synthetic
        if self._episode_generator is not None:
            episode = self._episode_generator.generate()
            self._ground_truth_is_threat = episode.is_threat
            self._is_deceptive = bool(
                not self._ground_truth_is_threat and self._rng.random() < 0.40
            )
            self._current_alert = episode.alert
            self._ioc_discovery_rate = episode.ioc_discovery_rate
            self._cti_match_probability = episode.cti_match_probability
            self._lateral_probability = episode.lateral_movement_probability
            self._mitre_techniques = episode.mitre_techniques
            self._episode_features = episode.features
        else:
            self._ground_truth_is_threat = self._rng.random() < self.threat_probability
            # Set deceptive flag BEFORE alert generation (alert reads it)
            self._is_deceptive = bool(
                not self._ground_truth_is_threat and self._rng.random() < 0.40
            )
            self._current_alert = self._generate_synthetic_alert()
            self._ioc_discovery_rate = 0.3
            self._cti_match_probability = 0.5
            self._lateral_probability = 0.2
            self._mitre_techniques = []
            self._episode_features = None

        # Reset FSM
        self._fsm = InvestigationFSM()

        # Reset investigation state
        self._investigation = InvestigationState(
            investigation_id=str(uuid.uuid4()),
            max_steps=self.max_steps,
        )

        # Reset counters
        self._step_count = 0
        self._ioc_count = 0
        self._verified_ioc_count = 0
        self._mitre_technique_count = 0
        self._confidence = 0.5
        self._confidence_trajectory = [0.5]
        self._hallucination_count = 0
        self._episode_reward = 0.0
        self._last_action = None
        self._same_action_count = 0

        obs = self._get_observation()
        info = self._get_info()

        logger.debug(
            "Episode reset: investigation=%s, is_threat=%s, attack=%s",
            self._investigation.investigation_id[:8],
            self._ground_truth_is_threat,
            self._current_alert.attack_type.value,
        )
        return obs, info

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """
        Execute one investigation step.

        Args:
            action: Integer action (0-4) from the RL agent.

        Returns:
            Tuple of (observation, reward, terminated, truncated, info).
        """
        assert self._fsm is not None, "Must call reset() before step()"
        assert self.action_space.contains(action), f"Invalid action: {action}"

        self._step_count += 1
        inv_action = ACTION_MAP[action]

        # --- Apply action to FSM ---
        terminated = False
        truncated = False

        # Check if action is valid in current FSM state
        if self._fsm.can_apply_action(inv_action):
            new_state = self._fsm.apply_action(inv_action)
        else:
            # Invalid action — apply penalty but don't crash
            new_state = self._fsm.current_state
            logger.debug(
                "Invalid action %s in state %s — penalized",
                inv_action.value, self._fsm.current_state.value,
            )

        # --- Simulate action effects ---
        action_effects = self._simulate_action_effects(inv_action)

        # --- Calculate reward ---
        is_terminal_action = inv_action in {
            InvestigationAction.ESCALATE,
            InvestigationAction.CLOSE_FP,
        }
        at_terminal_fsm = self._fsm.current_state == FSMState.REPORT

        # Check termination BEFORE reward (needed for timeout penalty)
        if at_terminal_fsm:
            terminated = True
        elif self._step_count >= self.max_steps:
            truncated = True

        reward_breakdown = self.reward_calculator.compute_step_reward(
            is_terminal=(is_terminal_action and at_terminal_fsm),
            is_timeout=truncated,
            action_was_close=(inv_action == InvestigationAction.CLOSE_FP),
            action_was_escalate=(inv_action == InvestigationAction.ESCALATE),
            new_iocs_found=action_effects.get("new_iocs", 0),
            new_mitre_mappings=action_effects.get("new_mitre", 0),
            curiosity_score=action_effects.get("curiosity", 0.0) if self.enable_curiosity else 0.0,
            ground_truth_is_threat=self._ground_truth_is_threat,
            step_number=self._step_count,
            max_steps=self.max_steps,
            total_iocs_so_far=self._ioc_count,
            verified_iocs_so_far=self._verified_ioc_count,
            hallucination_severity=action_effects.get("halluc_severity", 0.0) if self.enable_halluc_penalty else 0.0,
        )
        reward = reward_breakdown.total
        self._episode_reward += reward

        # --- Update state ---
        self._ioc_count += action_effects.get("new_iocs", 0)
        self._verified_ioc_count += action_effects.get("verified_iocs", 0)
        self._mitre_technique_count += action_effects.get("new_mitre", 0)
        self._confidence = float(np.clip(
            action_effects.get("new_confidence", self._confidence), 0.02, 0.98
        ))
        self._confidence_trajectory.append(self._confidence)

        # Record in investigation state
        self._investigation.record_step(inv_action, self._confidence)

        obs = self._get_observation()
        info = self._get_info()
        info["reward_breakdown"] = reward_breakdown.to_dict()
        info["action_effects"] = action_effects

        logger.debug(
            "Step %d: action=%s, state=%s, reward=%.3f, term=%s, trunc=%s",
            self._step_count, inv_action.value,
            self._fsm.current_state.value, reward,
            terminated, truncated,
        )
        return obs, reward, terminated, truncated, info

    def render(self) -> Optional[str]:
        """Render the current environment state."""
        if self.render_mode == "ansi":
            return self._render_ansi()
        elif self.render_mode == "human":
            print(self._render_ansi())
            return None
        return None

    def _render_ansi(self) -> str:
        """Generate ANSI text representation of the environment."""
        if self._fsm is None:
            return "Environment not initialized. Call reset()."

        lines = [
            "=" * 60,
            f"ThreatHuntEnv | Step: {self._step_count}/{self.max_steps}",
            f"FSM State: {self._fsm.current_state.value}",
            f"Ground Truth: {'THREAT' if self._ground_truth_is_threat else 'BENIGN'}",
            f"Confidence: {self._confidence:.3f}",
            f"IoCs: {self._ioc_count} (verified: {self._verified_ioc_count})",
            f"MITRE Techniques: {self._mitre_technique_count}",
            f"Episode Reward: {self._episode_reward:.3f}",
            f"Valid Actions: {[a.value for a in self._fsm.get_valid_actions()]}",
            "=" * 60,
        ]
        return "\n".join(lines)

    def _get_observation(self) -> np.ndarray:
        """Encode the current investigation state as an observation vector."""
        # Build LLM embedding from alert context if embedding_fn is available
        llm_embedding = None
        if self._embedding_fn is not None and self._current_alert is not None:
            context = (
                f"{self._current_alert.attack_type.value} "
                f"severity={self._current_alert.severity.value} "
                f"confidence={self._confidence:.2f} "
                f"iocs={self._ioc_count} mitre={self._mitre_technique_count} "
                f"step={self._step_count}/{self.max_steps}"
            )
            try:
                raw = self._embedding_fn(context)
                llm_embedding = np.zeros(128, dtype=np.float32)
                emb_len = min(len(raw), 128)
                llm_embedding[:emb_len] = np.array(raw[:emb_len], dtype=np.float32)
            except Exception:
                llm_embedding = None

        return self.state_encoder.encode(
            llm_embedding=llm_embedding,
            ioc_count=self._ioc_count,
            verified_ioc_count=self._verified_ioc_count,
            step_count=self._step_count,
            max_steps=self.max_steps,
            fsm_state=self._fsm.current_state if self._fsm else FSMState.INIT,
            current_confidence=self._confidence,
            confidence_trajectory=self._confidence_trajectory,
            hallucination_count=self._hallucination_count,
            total_steps_so_far=max(self._step_count, 1),
            mitre_technique_count=self._mitre_technique_count,
        )

    def _get_info(self) -> dict[str, Any]:
        """Get additional information about the current state."""
        return {
            "investigation_id": (
                self._investigation.investigation_id if self._investigation else ""
            ),
            "fsm_state": self._fsm.current_state.value if self._fsm else "NONE",
            "step_count": self._step_count,
            "is_threat": self._ground_truth_is_threat,
            "confidence": self._confidence,
            "ioc_count": self._ioc_count,
            "mitre_count": self._mitre_technique_count,
            "episode_reward": self._episode_reward,
        }

    def _simulate_action_effects(
        self, action: InvestigationAction
    ) -> dict[str, Any]:
        """
        Simulate the effects of an investigation action.

        Stochastic evidence generation: ground-truth conditions the
        DISTRIBUTION of evidence signals (threats leave more traces),
        but every branch can produce both positive and negative
        confidence deltas via Gaussian sampling.  This prevents
        confidence from becoming a deterministic oracle of is_threat.

        Key design principles:
          - No branch has a deterministic sign (all sample from N(μ,σ)).
          - Threat deltas are BIASED positive (E[Δ]>0), benign BIASED
            negative (E[Δ]<0), but both tails overlap.
          - Final confidence is clipped to [0.02, 0.98] so exact 0 / 1
            are unreachable.
        """
        effects: dict[str, Any] = {
            "new_iocs": 0,
            "verified_iocs": 0,
            "new_mitre": 0,
            "curiosity": 0.0,
            "new_confidence": self._confidence,
        }

        is_threat = self._ground_truth_is_threat
        early_phase = self._step_count <= 7
        benign_mimics = (not is_threat and self._is_deceptive and early_phase)

        # Helper: sample delta, clip result to [0.02, 0.98]
        def _delta(mu: float, sigma: float) -> float:
            d = float(self._rng.normal(mu, sigma))
            return float(np.clip(self._confidence + d, 0.02, 0.98))

        if action == InvestigationAction.QUERY_MORE_LOGS:
            if is_threat:
                # Logs contain traces p=0.75; encrypted/absent p=0.25
                if self._rng.random() < 0.75:
                    effects["new_confidence"] = _delta(0.07, 0.04)
                    # IoC production is probabilistic, no deterministic +1 base
                    if self._rng.random() < 0.70:
                        effects["new_iocs"] = int(self._rng.binomial(3, self._ioc_discovery_rate))
                else:
                    effects["new_confidence"] = _delta(-0.03, 0.03)
            elif benign_mimics:
                if self._rng.random() < 0.30:
                    effects["new_confidence"] = _delta(0.05, 0.03)
                    effects["new_iocs"] = 1 + int(self._rng.integers(0, 2))
                else:
                    effects["new_confidence"] = _delta(-0.03, 0.04)
                    effects["new_iocs"] = int(self._rng.integers(0, 2))
            else:
                # Normal benign: mostly noise-down
                if self._rng.random() < 0.10:
                    effects["new_confidence"] = _delta(0.04, 0.03)
                    effects["new_iocs"] = int(self._rng.integers(0, 2))
                else:
                    effects["new_confidence"] = _delta(-0.04, 0.04)
                    effects["new_iocs"] = int(self._rng.integers(0, 2))
            effects["curiosity"] = float(self._rng.uniform(0.1, 0.3))

        elif action == InvestigationAction.INVESTIGATE_LATERAL:
            if is_threat and self._rng.random() < self._lateral_probability:
                # Lateral movement found
                effects["new_confidence"] = _delta(0.10, 0.05)
                if self._rng.random() < 0.70:
                    effects["new_iocs"] = int(self._rng.integers(1, 4))
                effects["new_mitre"] = int(self._rng.integers(0, 2))
            elif is_threat:
                # No lateral movement found → confidence DROPS
                effects["new_confidence"] = _delta(-0.02, 0.04)
            elif self._rng.random() < 0.08:
                # Benign: suspicious but innocent traffic
                effects["new_confidence"] = _delta(0.05, 0.03)
                effects["new_iocs"] = int(self._rng.integers(0, 2))
            else:
                effects["new_confidence"] = _delta(-0.05, 0.04)
            effects["curiosity"] = float(self._rng.uniform(0.2, 0.5))

        elif action == InvestigationAction.QUERY_CTI:
            if not self.enable_cti:
                # CTI disabled ablation — small neutral effect
                if is_threat:
                    effects["new_confidence"] = _delta(0.02, 0.03)
                    effects["new_iocs"] = int(self._rng.integers(0, 2))
                else:
                    effects["new_confidence"] = _delta(-0.02, 0.03)
            elif is_threat and self._rng.random() < 0.55:
                # CTI match (p=0.55)
                effects["new_confidence"] = _delta(0.11, 0.05)
                effects["verified_iocs"] = min(
                    int(self._rng.integers(1, 4)),
                    max(0, self._ioc_count - self._verified_ioc_count),
                )
                remaining_mitre = max(
                    0, len(self._mitre_techniques) - self._mitre_technique_count
                )
                effects["new_mitre"] = (
                    min(int(self._rng.integers(1, 3)), remaining_mitre)
                    if remaining_mitre > 0
                    else int(self._rng.integers(0, 2))
                )
            elif is_threat:
                # No CTI match → confidence DROPS
                effects["new_confidence"] = _delta(-0.03, 0.04)
            elif self._rng.random() < 0.08:
                # Benign false CTI match (raised from 3% → 8%)
                effects["new_confidence"] = _delta(0.09, 0.04)
                effects["verified_iocs"] = 1
            else:
                # Benign no match
                effects["new_confidence"] = _delta(-0.09, 0.05)
            effects["curiosity"] = float(self._rng.uniform(0.05, 0.2))

        elif action in {InvestigationAction.ESCALATE, InvestigationAction.CLOSE_FP}:
            effects["curiosity"] = 0.0

        return effects

    def _generate_synthetic_alert(self) -> Alert:
        """Generate a synthetic alert for training episodes.

        Benign alerts get REAL attack type labels (false positive scenario).
        40% of benign are deceptive: high confidence + elevated severity.
        This eliminates the attack_type label shortcut entirely.
        """
        attack_types = [
            AttackType.DDOS, AttackType.DOS_HULK, AttackType.PORTSCAN,
            AttackType.BOT, AttackType.SSH_PATATOR, AttackType.INFILTRATION,
            AttackType.WEB_ATTACK_BRUTE_FORCE,
        ]

        if self._ground_truth_is_threat:
            attack_type = attack_types[int(self._rng.integers(0, len(attack_types)))]
            confidence = float(self._rng.uniform(0.55, 0.95))
            severity_options = [AlertSeverity.HIGH, AlertSeverity.CRITICAL]
        else:
            # False positive: looks like a real attack but isn't
            attack_type = attack_types[int(self._rng.integers(0, len(attack_types)))]
            if self._is_deceptive:
                confidence = float(self._rng.uniform(0.60, 0.90))
                severity_options = [AlertSeverity.MEDIUM, AlertSeverity.HIGH, AlertSeverity.CRITICAL]
            else:
                confidence = float(self._rng.uniform(0.35, 0.70))
                severity_options = [AlertSeverity.LOW, AlertSeverity.MEDIUM, AlertSeverity.HIGH]
        severity = severity_options[int(self._rng.integers(0, len(severity_options)))]

        dst_port_options = [22, 80, 443, 445, 3389, 8080, 8443]
        dst_port = dst_port_options[int(self._rng.integers(0, len(dst_port_options)))]

        return Alert(
            src_ip=f"192.168.{self._rng.integers(1, 255)}.{self._rng.integers(1, 255)}",
            dst_ip=f"10.0.{self._rng.integers(0, 10)}.{self._rng.integers(1, 255)}",
            src_port=int(self._rng.integers(1024, 65535)),
            dst_port=dst_port,
            attack_type=attack_type,
            confidence=confidence,
            severity=severity,
        )
