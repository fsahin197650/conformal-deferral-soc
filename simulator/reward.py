"""
ThreatMind RL Reward Function Module.

File: src/rl/reward.py
Dependencies: pydantic, logging
Phase: 2 — Rebalanced

Implements the structured reward function for the ThreatHuntEnv
RL environment. Each reward component maps to a specific investigation
outcome, enabling the agent to learn optimal investigation strategies.

Reward specification (v2 — rebalanced):
    correct_detection:    +1.0
    false_positive:       -1.5
    missed_threat:        -2.0
    correct_close:        +0.5
    decision_bonus:       +0.3  (any terminal decision)
    timeout_penalty:      -1.5  (episode truncation)
    useful_enrichment:    +0.3  (diminishing after 5 total IoCs)
    mitre_bonus:          +0.3
    step_penalty:         -0.05 * (1 + step/max_steps)  (progressive)
    curiosity_bonus:      ICM * 0.1
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from src.config.settings import get_settings

logger = logging.getLogger(__name__)


class RewardEvent(str, Enum):
    """Types of reward events in the investigation."""
    CORRECT_DETECTION = "correct_detection"
    FALSE_POSITIVE = "false_positive"
    MISSED_THREAT = "missed_threat"
    CORRECT_CLOSE = "correct_close"
    DECISION_BONUS = "decision_bonus"
    TIMEOUT_PENALTY = "timeout_penalty"
    USEFUL_ENRICHMENT = "useful_enrichment"
    MITRE_BONUS = "mitre_bonus"
    STEP_PENALTY = "step_penalty"
    CURIOSITY_BONUS = "curiosity_bonus"
    HALLUCINATION_PENALTY = "hallucination_penalty"


@dataclass
class RewardBreakdown:
    """Detailed breakdown of reward components for a single step."""
    events: list[RewardEvent] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    total: float = 0.0
    curiosity_raw: float = 0.0

    def add(self, event: RewardEvent, value: float) -> None:
        """Add a reward component."""
        self.events.append(event)
        self.values.append(value)
        self.total += value

    def to_dict(self) -> dict:
        """Convert to dictionary for logging."""
        return {
            "events": [e.value for e in self.events],
            "values": self.values,
            "total": self.total,
            "curiosity_raw": self.curiosity_raw,
        }


class RewardCalculator:
    """
    Calculates RL rewards for investigation actions.

    The reward function is designed to:
    - Heavily penalize missed threats (safety-critical)
    - Penalize false positives (SOC analyst fatigue)
    - Reward correct detections and useful enrichment
    - Apply progressive step penalty that grows over time
    - Penalize timeout (no verdict) to prevent enrichment farming
    - Provide a small bonus for making any terminal decision
    - Provide curiosity bonuses for novel exploration

    Example:
        >>> calc = RewardCalculator()
        >>> breakdown = calc.compute_step_reward(
        ...     is_terminal=False,
        ...     new_iocs_found=2,
        ...     new_mitre_mappings=1,
        ...     curiosity_score=0.5,
        ... )
        >>> print(f"Reward: {breakdown.total:.2f}")
    """

    def __init__(self) -> None:
        settings = get_settings()
        rc = settings.reward
        self.correct_detection = rc.correct_detection
        self.false_positive = rc.false_positive
        self.missed_threat = rc.missed_threat
        self.correct_close = rc.correct_close
        self.useful_enrichment = rc.useful_enrichment
        self.mitre_bonus = rc.mitre_bonus
        self.step_penalty = rc.step_penalty
        self.curiosity_coeff = rc.curiosity_bonus_coeff

        # New v3 parameters — rebalanced for lower FPR
        self.decision_bonus = 0.3      # Bonus for any terminal action
        self.timeout_penalty = -2.5    # Penalty for not making a decision
        self.enrichment_decay_after = 5  # Diminishing returns after N total IoCs
        self.unverified_ioc_penalty = -0.15  # Penalty per unverified IOC (noise signal)
        self.correct_close_bonus = 1.5  # Higher reward for correctly closing benign

        # HP-PPO: Hallucination-Penalized PPO (ML Contribution 3)
        self.hallucination_penalty = -0.5  # Base penalty for hallucination

    def compute_step_reward(
        self,
        is_terminal: bool = False,
        is_timeout: bool = False,
        is_true_positive: Optional[bool] = None,
        action_was_close: bool = False,
        action_was_escalate: bool = False,
        new_iocs_found: int = 0,
        new_mitre_mappings: int = 0,
        curiosity_score: float = 0.0,
        ground_truth_is_threat: bool = True,
        step_number: int = 1,
        max_steps: int = 20,
        total_iocs_so_far: int = 0,
        verified_iocs_so_far: int = 0,
        hallucination_severity: float = 0.0,
    ) -> RewardBreakdown:
        """
        Compute the reward for a single investigation step.

        Args:
            is_terminal: Whether this step ends the episode (verdict reached).
            is_timeout: Whether the episode was truncated (max steps).
            is_true_positive: Whether the ground truth confirms a threat.
            action_was_close: Whether the agent chose CLOSE_FP.
            action_was_escalate: Whether the agent chose ESCALATE.
            new_iocs_found: Number of new IoCs discovered this step.
            new_mitre_mappings: Number of new MITRE technique mappings.
            curiosity_score: ICM curiosity module output (0-1).
            ground_truth_is_threat: Whether this alert is actually a threat.
            step_number: Current step number (1-indexed).
            max_steps: Maximum steps per episode.
            total_iocs_so_far: Total IoCs already found before this step.

        Returns:
            RewardBreakdown with detailed component information.
        """
        breakdown = RewardBreakdown(curiosity_raw=curiosity_score)

        # --- Progressive step penalty (grows with time) ---
        progress = step_number / max_steps  # 0.05 → 1.0
        scaled_penalty = self.step_penalty * (1.0 + progress)
        breakdown.add(RewardEvent.STEP_PENALTY, scaled_penalty)

        # --- Timeout penalty (truncation without verdict) ---
        if is_timeout:
            breakdown.add(RewardEvent.TIMEOUT_PENALTY, self.timeout_penalty)
            logger.debug("Timeout penalty applied: %.2f", self.timeout_penalty)
            return breakdown  # No enrichment on timeout

        # --- Terminal rewards ---
        if is_terminal:
            # Bonus for making any decision (encourages terminal actions)
            breakdown.add(RewardEvent.DECISION_BONUS, self.decision_bonus)

            if action_was_escalate and ground_truth_is_threat:
                breakdown.add(RewardEvent.CORRECT_DETECTION, self.correct_detection)
            elif action_was_escalate and not ground_truth_is_threat:
                breakdown.add(RewardEvent.FALSE_POSITIVE, -2.5)  # v3: heavier FP penalty
            elif action_was_close and not ground_truth_is_threat:
                # Correct close MORE valuable than detection → incentivize FP filtering
                breakdown.add(RewardEvent.CORRECT_CLOSE, self.correct_close_bonus)
            elif action_was_close and ground_truth_is_threat:
                breakdown.add(RewardEvent.MISSED_THREAT, self.missed_threat)

            # Unverified IoC signal: many IOCs but none verified = likely FP
            unverified = total_iocs_so_far - verified_iocs_so_far
            if unverified > 2 and verified_iocs_so_far == 0:
                noise_penalty = self.unverified_ioc_penalty * unverified
                breakdown.add(RewardEvent.STEP_PENALTY, noise_penalty)

        # --- Enrichment rewards (with diminishing returns) ---
        if new_iocs_found > 0:
            capped = min(new_iocs_found, 3)
            # Diminish enrichment after threshold
            if total_iocs_so_far >= self.enrichment_decay_after:
                decay = 0.3  # 70% reduction after threshold
            else:
                decay = 1.0
            enrichment_reward = self.useful_enrichment * capped * decay
            breakdown.add(RewardEvent.USEFUL_ENRICHMENT, enrichment_reward)

        if new_mitre_mappings > 0:
            mitre_reward = self.mitre_bonus * min(new_mitre_mappings, 3)
            breakdown.add(RewardEvent.MITRE_BONUS, mitre_reward)

        # --- Curiosity bonus ---
        if curiosity_score > 0:
            curiosity_reward = self.curiosity_coeff * curiosity_score
            breakdown.add(RewardEvent.CURIOSITY_BONUS, curiosity_reward)

        # --- HP-PPO: Hallucination penalty ---
        # Penalizes RL agent when LLM output is hallucinated.
        # Unlike RLHF (human feedback), this uses automated detection.
        # Severity: 0.0 (no halluc) to 1.0 (severe halluc)
        if hallucination_severity > 0:
            halluc_penalty = self.hallucination_penalty * hallucination_severity
            breakdown.add(RewardEvent.HALLUCINATION_PENALTY, halluc_penalty)

        logger.debug("Reward breakdown: %s", breakdown.to_dict())
        return breakdown
