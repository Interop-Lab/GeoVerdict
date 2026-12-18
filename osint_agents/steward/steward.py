"""
Facade for graph-primary supervisor coordination and CSG mutation.

Paper mapping:
  - Sec. 3.3 and Algorithm 1: graph updates are committed through one typed
    apply_ops path after worker findings are projected into GraphEditOps.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from osint_agents.graph.csg import CognitiveStateGraph
from osint_agents.graph.edits import GraphEditOp, apply_ops, ops_to_dicts
from osint_agents.steward.coordinator import Coordinator

_logger = logging.getLogger(__name__)


@dataclass
class CSGSteward:
    """Single facade for analysis coordination and exclusive edit commits."""

    csg: CognitiveStateGraph
    coord: Optional[Coordinator] = None
    edit_log: List[Dict[str, Any]] = field(default_factory=list)
    on_csg_update: Optional[Callable[[CognitiveStateGraph, str], None]] = None

    def __post_init__(self) -> None:
        """Attach or retarget the coordinator to the current CSG."""
        if self.coord is None:
            self.coord = Coordinator(self.csg)
        else:
            self.coord.csg = self.csg

    def apply_ops(self, ops: List[GraphEditOp], *, origin: str) -> int:
        """Apply typed edits, append audit-log entries, and notify callbacks."""
        if not ops:
            return 0
        n = apply_ops(self.csg, ops)
        try:
            for d in ops_to_dicts(ops):
                d["_origin"] = origin
                self.edit_log.append(d)
        except Exception:
            pass
        _logger.info("[CSG] %s: applied %s ops -> %s", origin, n, self.csg.stats())
        if n and self.on_csg_update:
            try:
                self.on_csg_update(self.csg, origin)
            except Exception as exc:
                _logger.warning("[CSG] visualization callback failed: %s", exc)
        return n

    def apply_worker_ops(self, state: Dict[str, Any], *, worker: str, origin: str) -> int:
        """Project worker state into edits and commit them through apply_ops."""
        from osint_agents.steward.ops_builders import ops_from_worker_state

        ops = ops_from_worker_state(state, worker=worker)
        return self.apply_ops(ops, origin=origin)
