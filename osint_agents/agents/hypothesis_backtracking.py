"""Policy and audit state for revocable hierarchical CSG descent.

The policy never edits evidence or graph ranking.  It only constrains which
hypothesis subtree may be refined or presented to final validation.

Paper mapping:
  - Sec. 3.3: champions are provisional, and new counter-evidence can reopen
    an earlier branch.
  - Sec. 4 ablation: ``NO_BACKTRACKING`` disables cross-branch refinement to
    measure the contribution of hierarchical hypothesis backtracking.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Set

from osint_agents.utils.geo_hierarchy import admin_chain_from_geo_path


REVOCABLE = "revocable"
NO_BACKTRACKING = "no_backtracking"


@dataclass
class BacktrackingGuardResult:
    """Decision returned when a planned geo-refinement target is checked."""

    allowed: bool
    force_finalize: bool = False
    reason: str = ""


class HypothesisBacktrackingPolicy:
    """Track branch commitments and guard cross-branch refinement actions.

    The graph-analysis engine still computes the champion and ranking. This
    policy records whether the active refinement frontier may move when a later
    snapshot favors a different branch.
    """

    def __init__(self, mode: str = REVOCABLE, payload: Optional[Dict[str, Any]] = None):
        self.mode = str(mode or REVOCABLE)
        self.frontier_id: Optional[str] = None
        self.ledger: List[Dict[str, Any]] = []
        self.next_seq = 1
        self.last_champion_id: Optional[str] = None
        self.champion_switches = 0
        self.backtracking_opportunities = 0
        self.frontier_advances = 0
        self.late_refutes = 0
        self.off_lineage_output_rejections = 0
        self.archive_hits = 0
        self.archive_misses = 0
        self._event_keys: Set[str] = set()
        self._frontier_refutes: Set[str] = set()
        if payload:
            self._restore(payload)

    def _restore(self, payload: Dict[str, Any]) -> None:
        """Restore serialized policy state from a previous run."""
        stored_mode = str(payload.get("mode") or self.mode)
        if stored_mode != self.mode:
            raise ValueError(
                f"Backtracking policy mode mismatch: stored={stored_mode!r}, requested={self.mode!r}"
            )
        self.frontier_id = str(payload.get("frontier_id") or "") or None
        self.ledger = [dict(item) for item in (payload.get("ledger") or []) if isinstance(item, dict)]
        self.next_seq = max(
            int(payload.get("next_seq", 1) or 1),
            1 + max((int(item.get("seq", 0) or 0) for item in self.ledger), default=0),
        )
        self.last_champion_id = str(payload.get("last_champion_id") or "") or None
        counters = payload.get("counters") or {}
        self.champion_switches = int(counters.get("champion_switches", 0) or 0)
        self.backtracking_opportunities = int(counters.get("backtracking_opportunities", 0) or 0)
        self.frontier_advances = int(counters.get("frontier_advances", 0) or 0)
        self.late_refutes = int(counters.get("late_refutes", 0) or 0)
        self.off_lineage_output_rejections = int(counters.get("off_lineage_output_rejections", 0) or 0)
        self.archive_hits = int(counters.get("archive_hits", 0) or 0)
        self.archive_misses = int(counters.get("archive_misses", 0) or 0)
        self._event_keys = {str(x) for x in (payload.get("event_keys") or []) if x}
        self._frontier_refutes = {str(x) for x in (payload.get("frontier_refutes") or []) if x}

    def _append(self, event_type: str, round_no: int, **payload: Any) -> Dict[str, Any]:
        """Append an audit event to the backtracking ledger."""
        item = {
            "seq": self.next_seq,
            "round": int(round_no),
            "event_type": event_type,
            **payload,
        }
        self.next_seq += 1
        self.ledger.append(item)
        return item

    @staticmethod
    def _semantic_chain(csg: Any, hyp_id: str) -> List[str]:
        if not hyp_id or not csg.has_node(hyp_id):
            return []
        out: List[str] = []
        for item in admin_chain_from_geo_path(csg.node(hyp_id).get("geo_path") or []):
            name = str(item.get("name") or "").strip()
            if name:
                out.append(name.casefold())
        return out

    def is_same_or_descendant(self, csg: Any, candidate_id: str, ancestor_id: Optional[str] = None) -> bool:
        """Return whether a candidate stays within the committed frontier branch."""
        ancestor_id = str(ancestor_id or self.frontier_id or "")
        candidate_id = str(candidate_id or "")
        if not ancestor_id or not candidate_id:
            return False
        if candidate_id == ancestor_id:
            return True
        seen: Set[str] = set()
        current = candidate_id
        while current and current not in seen and csg.has_node(current):
            seen.add(current)
            parent = csg.node(current).get("parent_hyp_id")
            if parent and str(parent) == ancestor_id:
                return True
            current = str(parent or "")
        ancestor_chain = self._semantic_chain(csg, ancestor_id)
        candidate_chain = self._semantic_chain(csg, candidate_id)
        return bool(
            ancestor_chain
            and len(candidate_chain) >= len(ancestor_chain)
            and candidate_chain[: len(ancestor_chain)] == ancestor_chain
        )

    def in_scope(self, csg: Any, candidate_id: str) -> bool:
        """Return True if a hypothesis is allowed by the current frontier."""
        return not self.frontier_id or self.is_same_or_descendant(csg, candidate_id)

    @staticmethod
    def _active_competitors(csg: Any, target_id: str) -> List[str]:
        if not csg.has_node(target_id):
            return []
        competitors: List[str] = []
        for peer_id in csg.peer_group(target_id):
            if peer_id == target_id or not csg.has_node(peer_id):
                continue
            node = csg.node(peer_id)
            if node.get("retired", False) or node.get("active_in_competition") is False:
                continue
            competitors.append(peer_id)
        return competitors

    def observe(self, csg: Any, snapshot: Any, round_no: int) -> None:
        """Record champion switches and late refutations after each analysis."""
        ranking = list(getattr(snapshot, "ranking", []) or [])
        champion = str(ranking[0]) if ranking else None
        if champion and self.last_champion_id and champion != self.last_champion_id:
            self.champion_switches += 1
            self._append(
                "champion_switch",
                round_no,
                from_hyp_id=self.last_champion_id,
                to_hyp_id=champion,
                frontier_id=self.frontier_id,
            )
        self.last_champion_id = champion

        if self.frontier_id and champion and not self.in_scope(csg, champion):
            key = f"opportunity:{self.frontier_id}:{champion}:{round_no}"
            if key not in self._event_keys:
                self._event_keys.add(key)
                self.backtracking_opportunities += 1
                self._append(
                    "backtracking_opportunity",
                    round_no,
                    frontier_id=self.frontier_id,
                    unconstrained_champion_id=champion,
                )

        if self.frontier_id and csg.has_node(self.frontier_id):
            analysis = (getattr(snapshot, "per_hypothesis", {}) or {}).get(
                self.frontier_id
            )
            current_refutes = set(
                getattr(analysis, "unsuppressed_refutes", None)
                or csg.refutes_of(self.frontier_id)
            )
            for obs_id in sorted(current_refutes - self._frontier_refutes):
                self.late_refutes += 1
                self._append(
                    "late_refute",
                    round_no,
                    frontier_id=self.frontier_id,
                    observation_id=obs_id,
                )
            self._frontier_refutes = current_refutes

    def guard_geo_targets(self, csg: Any, target_ids: Iterable[str], round_no: int) -> BacktrackingGuardResult:
        """Allow, redirect, or block refinement targets under the policy mode."""
        targets = list(dict.fromkeys(str(x) for x in target_ids if x))
        if not targets:
            return BacktrackingGuardResult(True)
        missing = [target for target in targets if not csg.has_node(target)]
        if missing:
            return BacktrackingGuardResult(False, False, f"Unknown hypothesis target(s): {missing}")

        if not self.frontier_id:
            if len(targets) == 1 and self._active_competitors(csg, targets[0]):
                self.frontier_id = targets[0]
                self._frontier_refutes = set(csg.refutes_of(self.frontier_id))
                self._append(
                    "commit",
                    round_no,
                    frontier_id=self.frontier_id,
                    peer_key=csg.peer_key(self.frontier_id),
                    geo_path=list(csg.node(self.frontier_id).get("geo_path") or []),
                    trigger="single_target_geo_synthesis",
                )
            return BacktrackingGuardResult(True)

        outside = [target for target in targets if not self.in_scope(csg, target)]
        if outside:
            event = {
                "from_frontier_id": self.frontier_id,
                "requested_target_ids": targets,
                "outside_target_ids": outside,
            }
            if self.mode == NO_BACKTRACKING:
                self._append("blocked_backtrack", round_no, **event)
                return BacktrackingGuardResult(
                    False,
                    True,
                    "Cross-branch refinement is disabled after hierarchical commitment",
                )
            if len(targets) == 1:
                old_frontier = self.frontier_id
                self.frontier_id = targets[0]
                self._frontier_refutes = set(csg.refutes_of(self.frontier_id))
                self._append(
                    "backtrack",
                    round_no,
                    from_frontier_id=old_frontier,
                    to_frontier_id=self.frontier_id,
                    requested_target_ids=targets,
                )
            return BacktrackingGuardResult(True)

        if len(targets) == 1 and targets[0] != self.frontier_id:
            previous = self.frontier_id
            self.frontier_id = targets[0]
            self.frontier_advances += 1
            self._frontier_refutes = set(csg.refutes_of(self.frontier_id))
            self._append(
                "advance",
                round_no,
                from_frontier_id=previous,
                to_frontier_id=self.frontier_id,
            )
        return BacktrackingGuardResult(True)

    def note_archive_resolution(self, *, hits: int = 0, misses: int = 0) -> None:
        """Record reuse of previously observed branch information."""
        self.archive_hits += int(hits)
        self.archive_misses += int(misses)

    def note_output_rejection(self, round_no: int, candidate_id: str, parent_id: Optional[str]) -> None:
        """Record a candidate rejected because it falls outside the allowed branch."""
        self.off_lineage_output_rejections += 1
        self._append(
            "off_lineage_output_rejected",
            round_no,
            candidate_id=str(candidate_id or ""),
            requested_parent_id=str(parent_id or ""),
            frontier_id=self.frontier_id,
        )

    def note_final_validation(
        self,
        round_no: int,
        *,
        selected_hypothesis_id: Optional[str],
        allowed: bool,
        invalid_reason: str = "",
    ) -> None:
        """Record whether final validation stayed on the committed branch."""
        self._append(
            "final_validation_scope",
            round_no,
            frontier_id=self.frontier_id,
            selected_hypothesis_id=str(selected_hypothesis_id or ""),
            final_on_committed_branch=bool(allowed),
            invalid_reason=str(invalid_reason or ""),
        )

    def events(self, *event_types: str) -> List[Dict[str, Any]]:
        """Return audit events of the requested types."""
        wanted = set(event_types)
        return [dict(item) for item in self.ledger if item.get("event_type") in wanted]

    def stats(self, csg: Optional[Any] = None) -> Dict[str, Any]:
        """Return aggregate backtracking counters for experiment analysis."""
        commitments = self.events("commit")
        frontier_rejected = False
        if self.frontier_id and csg is not None and csg.has_node(self.frontier_id):
            frontier_rejected = str(csg.node(self.frontier_id).get("status") or "").upper() == "REJECTED"
        return {
            "mode": self.mode,
            "frontier_id": self.frontier_id,
            "commitment_count": len(commitments),
            "first_commit_round": commitments[0].get("round") if commitments else None,
            "frontier_advances": self.frontier_advances,
            "champion_switches": self.champion_switches,
            "backtracking_opportunities": self.backtracking_opportunities,
            "executed_backtracks": len(self.events("backtrack")),
            "blocked_backtracks": len(self.events("blocked_backtrack")),
            "late_refutes_after_commit": self.late_refutes,
            "frontier_rejected": frontier_rejected,
            "off_lineage_output_rejections": self.off_lineage_output_rejections,
            "archive_hits": self.archive_hits,
            "archive_misses": self.archive_misses,
            "ledger_events": len(self.ledger),
            "final_on_committed_branch": (
                self.events("final_validation_scope")[-1].get(
                    "final_on_committed_branch"
                )
                if self.events("final_validation_scope")
                else None
            ),
        }

    def to_dict(self) -> Dict[str, Any]:
        """Serialize policy state for resumable trajectories."""
        return {
            "mode": self.mode,
            "frontier_id": self.frontier_id,
            "ledger": [dict(item) for item in self.ledger],
            "next_seq": self.next_seq,
            "last_champion_id": self.last_champion_id,
            "event_keys": sorted(self._event_keys),
            "frontier_refutes": sorted(self._frontier_refutes),
            "counters": {
                "champion_switches": self.champion_switches,
                "backtracking_opportunities": self.backtracking_opportunities,
                "frontier_advances": self.frontier_advances,
                "late_refutes": self.late_refutes,
                "off_lineage_output_rejections": self.off_lineage_output_rejections,
                "archive_hits": self.archive_hits,
                "archive_misses": self.archive_misses,
            },
        }
