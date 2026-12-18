"""
Project worker state into GraphEditOps.

Paper mapping:
  - Sec. 3.3 and Algorithm 1: worker findings become local graph updates only
    after projection into typed edits.

This module performs format conversion only; validation and mutation are owned
by the CSG environment/steward path.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List

from osint_agents.graph.edits import GraphEditOp, AddSlice
from osint_agents.graph.adapters import (
    hypothesis_ops_from_state,
    ops_from_state,
    bootstrap_ops_from_state,
)


def _legacy_project_enabled() -> bool:
    """Return whether to use the compatibility full-state projection path."""
    return os.getenv("OSINT_CSG_LEGACY_PROJECT", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def ops_from_worker_state(state: Dict[str, Any], *, worker: str) -> List[GraphEditOp]:
    """Project a worker AgentState delta into GraphEditOps.

    Default mode skips AddSlice ops because slices already live in the CSG.
    Compatibility mode uses full-state projection for older trajectories.
    """
    if _legacy_project_enabled():
        return ops_from_state(state)

    if worker == "geo":
        # Bootstrap observations + hypothesis nodes (without re-projecting all slices).
        ops = list(hypothesis_ops_from_state(state))
        ops.extend(bootstrap_ops_from_state(state))
        return ops

    # Slice/other workers: full projection minus AddSlice and minus bootstrap ops.
    # Bootstrap ops are owned by the geo worker; re-projecting them here would just
    # re-emit audit-tombstoned Supports/Refutes each round (no-op noise).
    ops = list(ops_from_state(state, include_bootstrap=False))
    return [op for op in ops if not isinstance(op, AddSlice)]
