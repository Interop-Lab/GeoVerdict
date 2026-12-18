"""Graph-external coordination for pending actions and issue accounting.

Paper mapping:
  - Sec. 3.3 and Algorithm 1: connects deterministic planning to worker task
    payloads while keeping graph mutation in the steward/environment boundary.
"""

from osint_agents.steward.coordinator import Coordinator, must_criticize
from osint_agents.steward.steward import CSGSteward
from osint_agents.steward.payloads import (  # noqa: F401
    geo_worker_mode_from_pending,
    select_segments_for_slice_task,
    segment_slice_id,
    sync_viable_candidates_to_hypotheses,
    compose_slice_message,
    compose_geo_message,
    compose_critic_message,
    compose_task_for_decision,
    slice_tag_from_pending,
)

__all__ = [
    "Coordinator",
    "must_criticize",
    "CSGSteward",
    "compose_slice_message",
    "compose_geo_message",
    "compose_critic_message",
    "compose_task_for_decision",
    "slice_tag_from_pending",
    "geo_worker_mode_from_pending",
    "select_segments_for_slice_task",
    "segment_slice_id",
    "sync_viable_candidates_to_hypotheses",
]
