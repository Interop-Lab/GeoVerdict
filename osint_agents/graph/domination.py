"""
Typed priority closure for CSG Dominates relations.

The closure is derived from active CSG edges and returned to GraphSnapshot.
It is never persisted back into the CSG as synthetic edges.

Paper mapping:
  - Sec. 3.2: priority relations between observations and between hypotheses.
  - Sec. 3.3: closure reachability is used to suppress refutations, compare
    peer hypotheses, and detect Cycle issues.
  - Computes the transitive closures denoted by the paper's ``+`` superscript;
    keeping closure edges out of the stored CSG preserves the distinction
    between an asserted judgment and a logically implied comparison.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import networkx as nx

from osint_agents.graph.csg import CognitiveStateGraph, EdgeType, NodeType


DOM_OBS = "obs"
DOM_HYP = "hyp"


@dataclass(frozen=True)
class DominanceTrace:
    """One derived reachability relation with its source path."""

    source: str
    target: str
    edge_type: str
    path: Tuple[str, ...] = ()
    induced_by_obs: Optional[str] = None
    edge_keys: Tuple[Any, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DominanceClosure:
    """Reachability and provenance for one typed Dominates relation."""

    edge_type: str
    reachable: Dict[str, Set[str]] = field(default_factory=dict)
    traces: Dict[Tuple[str, str], List[DominanceTrace]] = field(default_factory=dict)
    cycles: List[Dict[str, Any]] = field(default_factory=list)

    def reaches(self, source: str, target: str) -> bool:
        if source == target:
            return False
        return target in self.reachable.get(source, set())

    def trace_dicts(self, source: str, target: str) -> List[Dict[str, Any]]:
        return [t.to_dict() for t in self.traces.get((source, target), [])]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "edge_type": self.edge_type,
            "reachable": {k: sorted(v) for k, v in self.reachable.items()},
            "traces": {
                f"{u}->{v}": [t.to_dict() for t in traces]
                for (u, v), traces in self.traces.items()
            },
            "cycles": self.cycles,
        }


def _is_active_edge(data: Dict[str, Any]) -> bool:
    return CognitiveStateGraph.edge_is_computationally_present(data)


def _dominance_edge_type(data: Dict[str, Any]) -> str:
    raw = data.get("dominance_type") or data.get("dom_type") or data.get("type")
    if raw in (DOM_OBS, DOM_HYP):
        return str(raw)
    return DOM_HYP if data.get("induced_by_obs") else DOM_OBS


def _typed_dominance_edges(
    csg: CognitiveStateGraph, edge_type: str
) -> Iterable[Tuple[str, str, Any, Dict[str, Any]]]:
    for u, v, key, data in csg.iter_edges(keys=True, data=True):
        if data.get("etype") != EdgeType.DOMINATES:
            continue
        if _dominance_edge_type(data) != edge_type:
            continue
        if edge_type == DOM_OBS:
            if (
                csg.g.nodes.get(u, {}).get("ntype") != NodeType.OBSERVATION
                or csg.g.nodes.get(v, {}).get("ntype") != NodeType.OBSERVATION
            ):
                continue
        elif edge_type == DOM_HYP:
            if (
                csg.g.nodes.get(u, {}).get("ntype") != NodeType.HYPOTHESIS
                or csg.g.nodes.get(v, {}).get("ntype") != NodeType.HYPOTHESIS
            ):
                continue
        yield u, v, key, data


def build_dominance_closure(
    csg: CognitiveStateGraph,
    edge_type: str,
) -> DominanceClosure:
    """Build transitive closure and cycle traces for one priority type."""

    closure = DominanceClosure(edge_type=edge_type)

    if edge_type == DOM_OBS:
        # Observation priorities live in one global evidence order.
        adjacency: Dict[str, Set[str]] = defaultdict(set)
        edge_meta: Dict[Tuple[str, str], List[Tuple[Any, Dict[str, Any]]]] = defaultdict(list)
        graph = nx.DiGraph()

        for u, v, key, data in _typed_dominance_edges(csg, edge_type):
            adjacency[u].add(v)
            edge_meta[(u, v)].append((key, data))
            graph.add_edge(u, v)

        nodes = set(graph.nodes())
        for source in nodes:
            queue: deque[Tuple[str, Tuple[str, ...], Tuple[Any, ...]]] = deque()
            for target in sorted(adjacency.get(source, ())):
                metas = edge_meta.get((source, target), [])
                edge_key = metas[0][0] if metas else None
                queue.append((target, (source, target), (edge_key,)))
            seen: Set[str] = set()
            while queue:
                cur, path, edge_keys = queue.popleft()
                if cur in seen:
                    continue
                seen.add(cur)
                if cur != source:
                    closure.reachable.setdefault(source, set()).add(cur)
                    trace = DominanceTrace(
                        source=source,
                        target=cur,
                        edge_type=edge_type,
                        path=path,
                        induced_by_obs=None,
                        edge_keys=edge_keys,
                    )
                    closure.traces.setdefault((source, cur), []).append(trace)
                for nxt in sorted(adjacency.get(cur, ())):
                    if nxt in path and nxt != source:
                        continue
                    metas = edge_meta.get((cur, nxt), [])
                    edge_key = metas[0][0] if metas else None
                    queue.append((nxt, path + (nxt,), edge_keys + (edge_key,)))

        for component in nx.strongly_connected_components(graph):
            if len(component) <= 1:
                continue
            node_ids = sorted(component)
            cycle_traces: List[Dict[str, Any]] = []
            for u in node_ids:
                for v in node_ids:
                    if u == v:
                        continue
                    cycle_traces.extend(closure.trace_dicts(u, v)[:1])
            closure.cycles.append(
                {
                    "kind": "cycle",
                    "node_type": "observation",
                    "edge_type": edge_type,
                    "node_ids": node_ids,
                    "traces": cycle_traces,
                }
            )

    else:
        # Hypothesis priorities are local to the observation that induced the
        # comparison, so contexts are not merged before closure.
        edges_by_obs: Dict[Optional[str], List[Tuple[str, str, Any, Dict[str, Any]]]] = defaultdict(list)
        for u, v, key, data in _typed_dominance_edges(csg, edge_type):
            obs_id = data.get("induced_by_obs")
            edges_by_obs[obs_id].append((u, v, key, data))

        # Compute reachability independently for each inducing observation.
        for obs_id, edge_list in edges_by_obs.items():
            adjacency = defaultdict(set)
            edge_meta = defaultdict(list)
            graph = nx.DiGraph()

            for u, v, key, data in edge_list:
                adjacency[u].add(v)
                edge_meta[(u, v)].append((key, data))
                graph.add_edge(u, v)

            nodes = set(graph.nodes())
            for source in nodes:
                queue: deque[Tuple[str, Tuple[str, ...], Tuple[Any, ...]]] = deque()
                for target in sorted(adjacency.get(source, ())):
                    metas = edge_meta.get((source, target), [])
                    edge_key = metas[0][0] if metas else None
                    queue.append((target, (source, target), (edge_key,)))
                seen: Set[str] = set()
                while queue:
                    cur, path, edge_keys = queue.popleft()
                    if cur in seen:
                        continue
                    seen.add(cur)
                    if cur != source:
                        closure.reachable.setdefault(source, set()).add(cur)
                        trace = DominanceTrace(
                            source=source,
                            target=cur,
                            edge_type=edge_type,
                            path=path,
                            induced_by_obs=obs_id,
                            edge_keys=edge_keys,
                        )
                        closure.traces.setdefault((source, cur), []).append(trace)
                    for nxt in sorted(adjacency.get(cur, ())):
                        if nxt in path and nxt != source:
                            continue
                        metas = edge_meta.get((cur, nxt), [])
                        edge_key = metas[0][0] if metas else None
                        queue.append((nxt, path + (nxt,), edge_keys + (edge_key,)))

            for component in nx.strongly_connected_components(graph):
                if len(component) <= 1:
                    continue
                node_ids = sorted(component)
                cycle_traces: List[Dict[str, Any]] = []
                for u in node_ids:
                    for v in node_ids:
                        if u == v:
                            continue
                        cycle_traces.extend([
                            t.to_dict() for t in closure.traces.get((u, v), [])
                            if t.induced_by_obs == obs_id
                        ][:1])
                closure.cycles.append(
                    {
                        "kind": "cycle",
                        "node_type": "hypothesis",
                        "edge_type": edge_type,
                        "node_ids": node_ids,
                        "traces": cycle_traces,
                    }
                )

    return closure


def _trace_induced_by(
    edge_type: str,
    path: Tuple[str, ...],
    edge_meta: Dict[Tuple[str, str], List[Tuple[Any, Dict[str, Any]]]],
) -> Optional[str]:
    """Return a shared inducing observation only if every edge in the path agrees."""
    if edge_type != DOM_HYP or len(path) < 2:
        return None
    induced: Optional[str] = None
    for u, v in zip(path, path[1:]):
        metas = edge_meta.get((u, v), [])
        obs_id = metas[0][1].get("induced_by_obs") if metas else None
        if induced is None:
            induced = obs_id
        elif obs_id != induced:
            return None
    return induced


def build_all_closures(csg: CognitiveStateGraph) -> Tuple[DominanceClosure, DominanceClosure]:
    """Build observation and hypothesis priority closures for one snapshot."""
    return (
        build_dominance_closure(csg, DOM_OBS),
        build_dominance_closure(csg, DOM_HYP),
    )


def dominates_reachable(
    csg: CognitiveStateGraph,
    source: str,
    target: str,
    closure: Optional[DominanceClosure] = None,
    edge_type: str = DOM_OBS,
) -> bool:
    """Compatibility helper for reachability queries."""
    if source == target:
        return False
    if closure is None:
        closure = build_dominance_closure(csg, edge_type)
    return closure.reaches(source, target)


def obs_dominates_any(
    csg: CognitiveStateGraph,
    dominator: str,
    targets: List[str],
    closure: Optional[DominanceClosure] = None,
) -> bool:
    """Return True if an observation priority reaches any target."""
    return any(dominates_reachable(csg, dominator, t, closure, DOM_OBS) for t in targets)


def obs_dominates_all(
    csg: CognitiveStateGraph,
    dominator: str,
    targets: List[str],
    closure: Optional[DominanceClosure] = None,
) -> bool:
    """Return True if an observation priority reaches every target."""
    if not targets:
        return False
    return all(dominates_reachable(csg, dominator, t, closure, DOM_OBS) for t in targets)


def update_domination_closure(csg: CognitiveStateGraph) -> int:
    """Compatibility shim for callers that expect closure materialization.

    Closures stay out of the CSG, so this function intentionally does not
    mutate the graph and always returns 0.
    """

    build_all_closures(csg)
    return 0
