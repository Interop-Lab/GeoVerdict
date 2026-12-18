"""
Supervisor <-> worker message contracts.

The Supervisor owns the CSG and communicates with the worker agents
(locator / scout / critic) by *messages*:

  - TaskMessage      : supervisor -> worker  (an assignment derived from the CSG)
  - ResultMessage    : worker -> supervisor  (findings; the worker never writes the CSG)
  - SupervisorDecision: the supervisor's own per-round routing choice

Plain dataclasses are used (no pydantic dependency) so these contracts can be
serialized into result JSON and unit-tested without a model runtime.

Paper mapping:
  - Sec. 3.2: messages carry compact CSG context to worker roles.
  - Sec. 3.3 and Algorithm 1: task and decision messages represent bounded
    dispatch actions without allowing workers to mutate the graph directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


# Stable action names used by the supervisor dispatch contract.
ACTION_VISION = "vision"            # bootstrap: segment the image into slices
ACTION_GEO_BOOTSTRAP = "geo_bootstrap"  # generator (initial): coarse region hypotheses
ACTION_ASK_SLICE = "ask_slice"      # executor: per-slice tool + semanticization
ACTION_GEO_SYNTHESIS = "geo_synthesis"  # generator (incremental): refine to city
ACTION_ASK_CRITIC = "ask_critic"    # critic: factual attack + domination (optional)
ACTION_COMMIT_DECISION = "commit_decision"  # agent: commit a non-worker graph decision
ACTION_FINALIZE = "finalize"        # finalizer: validation explains the top hypothesis
ACTION_ACCEPT_AMBIGUITY = "accept_ambiguity"  # ambiguity-acceptance phase
ACTION_ACCEPT_DEPTH_SHORTFALL = "accept_depth_shortfall"  # resolution-acceptance phase


@dataclass
class SliceCtx:
    """Compact Slice context extracted from the CSG for a worker."""

    slice_id: str
    bbox: List[int] = field(default_factory=list)
    save_path: str = ""
    keyword: str = ""
    applied_tools: List[str] = field(default_factory=list)


@dataclass
class HypoCtx:
    """Compact Hypothesis context used to scope a worker task."""

    hyp_id: str
    geo_path: List[str] = field(default_factory=list)
    status: str = ""
    support_count: int = 0
    refute_count: int = 0


@dataclass
class IssueCtx:
    """Serializable description of one graph issue requiring resolution."""

    issue_id: str
    description: str = ""
    issue_kind: str = "factual"  # factual | resolution | peer_tie
    target_hyp_id: Optional[str] = None
    refute_obs_id: Optional[str] = None
    segment_id: Optional[str] = None


@dataclass
class TaskMessage:
    """Supervisor-to-worker assignment derived from the current CSG state.

    Workers receive a bounded task and report findings; they do not write graph
    nodes or edges directly.
    """

    task_id: str
    to: str                                   # "geo" | "slice" | "critic"
    intent: str = ""                          # natural-language sub-goal for the worker LLM
    image_path: str = ""
    round: int = 0
    capability: str = ""                        # execute | generate | criticize
    mode: str = ""                            # generate: initial | refine
    phase: str = ""
    success_criteria: str = ""
    parent_hyp_id: Optional[str] = None
    criticize_pairs: List[tuple] = field(default_factory=list)
    triggered_by: str = ""
    related_issue_ids: List[str] = field(default_factory=list)
    missing_cue_types: List[str] = field(default_factory=list)
    action_value: Optional[float] = None
    target_slices: List[SliceCtx] = field(default_factory=list)
    focus_hypotheses: List[HypoCtx] = field(default_factory=list)
    open_issues: List[IssueCtx] = field(default_factory=list)
    open_conflicts: List[IssueCtx] = field(default_factory=list)
    constraints: Dict[str, Any] = field(default_factory=lambda: {"max_tools": 3})
    input_mode: str = "image_slice"
    prior_clues: List[Dict[str, Any]] = field(default_factory=list)
    exploration_goal: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ResultMessage:
    """Worker-to-supervisor report that is later converted into CSG edits."""

    task_id: str
    from_: str                                # "geo" | "slice" | "critic"
    findings: Dict[str, Any] = field(default_factory=dict)
    used_tools: List[str] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["from"] = d.pop("from_")
        return d


@dataclass
class SupervisorDecision:
    """The Supervisor's routing choice for one reasoning-loop iteration."""

    action: str                               # one of ACTION_*
    rationale: str = ""
    target_slice_ids: List[str] = field(default_factory=list)
    target_hyp_ids: List[str] = field(default_factory=list)
    stop: bool = False
    peer_key: Optional[str] = None
    alternatives: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
