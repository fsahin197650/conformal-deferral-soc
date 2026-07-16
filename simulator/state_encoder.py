"""
ThreatMind RL State Encoder.

File: src/rl/state_encoder.py
Dependencies: numpy
Phase: 1 — Foundation

Encodes investigation context into a 256-dimensional state vector
for the RL agent. The vector is composed of semantically meaningful
sub-vectors:

    [0:128]   — LLM context embedding (from investigation summary)
    [128:160] — IoC features (counts, types, verification status)
    [160:192] — Progress indicators (step ratio, FSM state one-hot, action history)
    [192:216] — MITRE coverage (tactic coverage vector, technique count)
    [216:240] — Confidence metrics (current, trajectory stats, halluc rate)
    [240:256] — Temporal features (time elapsed, step intervals)
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from src.models.investigation import FSMState, InvestigationAction

logger = logging.getLogger(__name__)

# Dimension allocation
DIM_LLM_CONTEXT = 128
DIM_IOC_FEATURES = 32
DIM_PROGRESS = 32
DIM_MITRE_COVERAGE = 24
DIM_CONFIDENCE = 24
DIM_TEMPORAL = 16
TOTAL_DIM = (
    DIM_LLM_CONTEXT + DIM_IOC_FEATURES + DIM_PROGRESS
    + DIM_MITRE_COVERAGE + DIM_CONFIDENCE + DIM_TEMPORAL
)
assert TOTAL_DIM == 256, f"Total dimension must be 256, got {TOTAL_DIM}"

# FSM state to index mapping for one-hot encoding
FSM_STATE_TO_IDX: dict[FSMState, int] = {
    FSMState.INIT: 0,
    FSMState.TRIAGE: 1,
    FSMState.ENRICHMENT: 2,
    FSMState.CORRELATION: 3,
    FSMState.VERDICT: 4,
    FSMState.REPORT: 5,
}

# Number of MITRE ATT&CK tactics for coverage vector
NUM_MITRE_TACTICS = 14  # Enterprise ATT&CK has 14 tactics


class StateEncoder:
    """
    Encodes investigation context into a 256-dimensional observation vector.

    The encoder normalizes and structures the investigation state into
    a fixed-size vector suitable for the RL agent's policy network.

    Example:
        >>> encoder = StateEncoder()
        >>> state = encoder.encode(
        ...     llm_embedding=np.zeros(128),
        ...     ioc_count=3,
        ...     verified_ioc_count=1,
        ...     step_count=5,
        ...     max_steps=20,
        ...     fsm_state=FSMState.ENRICHMENT,
        ...     current_confidence=0.75,
        ... )
        >>> state.shape
        (256,)
    """

    def __init__(self, state_dim: int = 256) -> None:
        assert state_dim == TOTAL_DIM, f"State dim must be {TOTAL_DIM}"
        self.state_dim = state_dim

    def encode(
        self,
        llm_embedding: Optional[np.ndarray] = None,
        ioc_count: int = 0,
        verified_ioc_count: int = 0,
        ioc_type_counts: Optional[dict[str, int]] = None,
        step_count: int = 0,
        max_steps: int = 20,
        fsm_state: FSMState = FSMState.INIT,
        actions_taken: Optional[list[InvestigationAction]] = None,
        mitre_tactic_coverage: Optional[dict[str, float]] = None,
        mitre_technique_count: int = 0,
        current_confidence: float = 0.5,
        confidence_trajectory: Optional[list[float]] = None,
        hallucination_count: int = 0,
        total_steps_so_far: int = 0,
        time_elapsed_seconds: float = 0.0,
        step_durations: Optional[list[float]] = None,
        log_entries_count: int = 0,
        cti_reports_count: int = 0,
    ) -> np.ndarray:
        """
        Encode all investigation features into a 256-dim vector.

        Returns:
            np.ndarray of shape (256,) with dtype float32
        """
        parts = []

        # 1. LLM Context Embedding [0:128]
        if llm_embedding is not None and len(llm_embedding) >= DIM_LLM_CONTEXT:
            emb = np.asarray(llm_embedding, dtype=np.float32)
            parts.append(emb[:DIM_LLM_CONTEXT])
        else:
            parts.append(np.zeros(DIM_LLM_CONTEXT, dtype=np.float32))

        # 2. IoC Features [128:160]
        ioc_vec = np.zeros(DIM_IOC_FEATURES, dtype=np.float32)
        ioc_vec[0] = min(ioc_count / 20.0, 1.0)       # Normalized IoC count
        ioc_vec[1] = min(verified_ioc_count / 10.0, 1.0)  # Verified ratio
        ioc_vec[2] = (verified_ioc_count / max(ioc_count, 1))  # Verification rate
        ioc_vec[3] = min(log_entries_count / 100.0, 1.0)
        ioc_vec[4] = min(cti_reports_count / 10.0, 1.0)
        if ioc_type_counts:
            for i, ioc_type in enumerate(["ip", "domain", "md5", "sha256", "url", "cve"]):
                if i + 5 < DIM_IOC_FEATURES:
                    ioc_vec[i + 5] = min(ioc_type_counts.get(ioc_type, 0) / 5.0, 1.0)
        parts.append(ioc_vec)

        # 3. Progress Indicators [160:192]
        progress_vec = np.zeros(DIM_PROGRESS, dtype=np.float32)
        progress_vec[0] = step_count / max(max_steps, 1)  # Step progress ratio
        # FSM state one-hot [1:7]
        fsm_idx = FSM_STATE_TO_IDX.get(fsm_state, 0)
        progress_vec[1 + fsm_idx] = 1.0
        # Action history distribution [7:12]
        if actions_taken:
            action_counts = np.zeros(5, dtype=np.float32)
            for a in actions_taken:
                a_idx = list(InvestigationAction).index(a)
                action_counts[a_idx] += 1
            if action_counts.sum() > 0:
                progress_vec[7:12] = action_counts / action_counts.sum()
        # Remaining steps ratio
        progress_vec[12] = max(0.0, 1.0 - step_count / max(max_steps, 1))
        parts.append(progress_vec)

        # 4. MITRE Coverage [192:216]
        mitre_vec = np.zeros(DIM_MITRE_COVERAGE, dtype=np.float32)
        if mitre_tactic_coverage:
            # 14 tactics coverage
            tactic_order = [
                "TA0001", "TA0002", "TA0003", "TA0004", "TA0005",
                "TA0006", "TA0007", "TA0008", "TA0009", "TA0010",
                "TA0011", "TA0040", "TA0042", "TA0043",
            ]
            for i, tid in enumerate(tactic_order):
                if i < NUM_MITRE_TACTICS:
                    mitre_vec[i] = mitre_tactic_coverage.get(tid, 0.0)
        # Technique count normalized
        mitre_vec[NUM_MITRE_TACTICS] = min(mitre_technique_count / 20.0, 1.0)
        # Overall MITRE coverage ratio
        if mitre_tactic_coverage:
            mitre_vec[NUM_MITRE_TACTICS + 1] = (
                sum(1 for v in mitre_tactic_coverage.values() if v > 0.5)
                / NUM_MITRE_TACTICS
            )
        parts.append(mitre_vec)

        # 5. Confidence Metrics [216:240]
        conf_vec = np.zeros(DIM_CONFIDENCE, dtype=np.float32)
        conf_vec[0] = current_confidence  # Current confidence
        if confidence_trajectory and len(confidence_trajectory) >= 2:
            conf_vec[1] = np.mean(confidence_trajectory)      # Mean
            conf_vec[2] = np.std(confidence_trajectory)        # Std
            conf_vec[3] = np.min(confidence_trajectory)        # Min
            conf_vec[4] = np.max(confidence_trajectory)        # Max
            conf_vec[5] = confidence_trajectory[-1] - confidence_trajectory[0]  # Delta
            # Trend (slope of last 5 steps)
            recent = confidence_trajectory[-5:]
            if len(recent) >= 2:
                conf_vec[6] = (recent[-1] - recent[0]) / len(recent)
        elif confidence_trajectory:
            conf_vec[1] = confidence_trajectory[0]
        # Hallucination rate
        if total_steps_so_far > 0:
            conf_vec[7] = hallucination_count / total_steps_so_far
        conf_vec[8] = min(hallucination_count / 5.0, 1.0)
        parts.append(conf_vec)

        # 6. Temporal Features [240:256]
        temporal_vec = np.zeros(DIM_TEMPORAL, dtype=np.float32)
        temporal_vec[0] = min(time_elapsed_seconds / 180.0, 1.0)  # Normalized to 3min target
        if step_durations and len(step_durations) > 0:
            temporal_vec[1] = np.mean(step_durations) / 30.0  # Avg step duration (norm to 30s)
            temporal_vec[2] = np.std(step_durations) / 10.0
            temporal_vec[3] = np.max(step_durations) / 60.0
        # Steps per minute
        if time_elapsed_seconds > 0:
            temporal_vec[4] = (step_count / time_elapsed_seconds) * 60.0 / 20.0
        parts.append(temporal_vec)

        # Concatenate all parts
        state_vector = np.concatenate(parts)
        assert state_vector.shape == (self.state_dim,), (
            f"State vector shape mismatch: {state_vector.shape} != ({self.state_dim},)"
        )

        return state_vector

    def get_component_ranges(self) -> dict[str, tuple[int, int]]:
        """Get the index ranges for each component of the state vector."""
        offset = 0
        ranges = {}
        for name, dim in [
            ("llm_context", DIM_LLM_CONTEXT),
            ("ioc_features", DIM_IOC_FEATURES),
            ("progress", DIM_PROGRESS),
            ("mitre_coverage", DIM_MITRE_COVERAGE),
            ("confidence", DIM_CONFIDENCE),
            ("temporal", DIM_TEMPORAL),
        ]:
            ranges[name] = (offset, offset + dim)
            offset += dim
        return ranges

    def encode_gated(
        self,
        confidence_gate,
        confidence: float = 0.5,
        halluc_flag: bool = False,
        step_ratio: float = 0.0,
        **kwargs,
    ) -> np.ndarray:
        """
        Encode with Confidence-Gated LLM-RL Fusion (CG-Fusion).

        First encodes the raw state, then applies the confidence gate
        to modulate LLM features based on estimated reliability.

        Args:
            confidence_gate: ConfidenceGateNetwork instance.
            confidence: LLM confidence [0, 1].
            halluc_flag: Whether hallucination was detected.
            step_ratio: step / max_steps [0, 1].
            **kwargs: All arguments accepted by encode().

        Returns:
            Gated 256-dim state vector.
        """
        from src.rl.confidence_gate import apply_confidence_gate

        # First get the raw encoding
        raw_state = self.encode(**kwargs)

        # Apply confidence gate to modulate LLM features
        gated_state = apply_confidence_gate(
            full_state=raw_state,
            gate=confidence_gate,
            confidence=confidence,
            halluc_flag=halluc_flag,
            step_ratio=step_ratio,
        )

        return gated_state

