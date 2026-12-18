"""
Cognitive State Graph (CSG) package — PO-GEAR v10.1.

Modules:
- csg.py        : NetworkX-backed CognitiveStateGraph (Slice / Observation / Hypothesis).
- domination.py : Dominates transitive closure.
- engine.py     : Deterministic analyze (status, ranking, conflicts, convergence).
- planner.py    : Conflict-driven plan() → PendingAction.
- adapters.py   : Worker findings → GraphEditOps; CSG → TaskMessage contexts.
- edits.py      : GraphEditOp dataclasses + apply_ops.
- migrate.py    : Legacy v2 → v3 CSG migration.
- ced.py        : CED / Φ potentials (Phase B).
- messages.py   : Supervisor ↔ worker message contracts.
"""

from osint_agents.graph.csg import (
    CognitiveStateGraph,
    GraphValidationIssue,
    NodeType,
    EdgeType,
    DominanceType,
)
from osint_agents.graph.messages import (
    TaskMessage,
    ResultMessage,
    SupervisorDecision,
    ACTION_GEO_BOOTSTRAP,
    ACTION_ASK_SLICE,
    ACTION_GEO_SYNTHESIS,
    ACTION_ASK_CRITIC,
    ACTION_FINALIZE,
)
from osint_agents.graph.engine import GraphSnapshot, HypothesisAnalysis, analyze
from osint_agents.graph.domination import DominanceClosure, DominanceTrace
from osint_agents.graph.planner import PendingAction, plan
from osint_agents.graph.edits import (
    GraphEditOp,
    AddSlice,
    AddHypothesis,
    AddObservation,
    LinkSupports,
    LinkRefutes,
    LinkDominates,
    LinkHypDominates,
    DeactivateDominance,
    SetHypothesisStatus,
    MarkIncomparable,
    AcceptAmbiguity,
    AcceptDepthShortfall,
    apply_ops,
)

__all__ = [
    "CognitiveStateGraph",
    "GraphValidationIssue",
    "NodeType",
    "EdgeType",
    "DominanceType",
    "TaskMessage",
    "ResultMessage",
    "SupervisorDecision",
    "ACTION_GEO_BOOTSTRAP",
    "ACTION_ASK_SLICE",
    "ACTION_GEO_SYNTHESIS",
    "ACTION_ASK_CRITIC",
    "ACTION_FINALIZE",
    "GraphSnapshot",
    "HypothesisAnalysis",
    "DominanceClosure",
    "DominanceTrace",
    "analyze",
    "PendingAction",
    "plan",
    "GraphEditOp",
    "AddSlice",
    "AddHypothesis",
    "AddObservation",
    "LinkSupports",
    "LinkRefutes",
    "LinkDominates",
    "LinkHypDominates",
    "DeactivateDominance",
    "SetHypothesisStatus",
    "MarkIncomparable",
    "AcceptAmbiguity",
    "AcceptDepthShortfall",
    "apply_ops",
]
