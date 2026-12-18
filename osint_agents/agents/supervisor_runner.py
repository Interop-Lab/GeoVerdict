"""Deterministic observe/act/commit runner for the CSG subject agent.

The runner implements Sec. 3.3 / Algorithm 1 around the coordinator:
observe the current graph snapshot, ask ``CSGIssueAgent`` for one legal action,
route to exactly one worker or apply one commit decision, then record the
result and continue from a fresh observation. It also owns checkpoint/resume,
runtime memory, audit-candidate construction, and no-backtracking guards.
"""

from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from osint_agents.agents.agent_history import CSGHistory
from osint_agents.agents.agent_hooks import CombinedAgentHook, EventLogHook
from osint_agents.agents.agent_memory import AgentRuntimeMemory, MemoryTurn
from osint_agents.agents.csg_issue_agent import CSGAgentAction, CSGIssueAgent
from osint_agents.agents.dispatch_modes import (
    AUDIT_MODE_ENABLED,
    SUPERVISOR_POLICY_LLM,
    semantic_audit_enabled,
)
from osint_agents.agents.decision_ops import decision_ops_from_action
from osint_agents.agents.problem_statement import OSINTProblemStatement
from osint_agents.agents.hypothesis_backtracking import (
    NO_BACKTRACKING,
    HypothesisBacktrackingPolicy,
)
from osint_agents.graph.adapters import slice_ops_from_state
from osint_agents.graph.csg import DominanceType, EdgeType, NodeType
from osint_agents.graph.messages import (
    ACTION_ASK_CRITIC,
    ACTION_ASK_SLICE,
    ACTION_COMMIT_DECISION,
    ACTION_FINALIZE,
    ACTION_GEO_BOOTSTRAP,
    ACTION_GEO_SYNTHESIS,
    SupervisorDecision,
)
from osint_agents.graph.planner import PendingAction, plan
from osint_agents.utils.token_usage import merge_with_graph_config


@dataclass
class SupervisorRunResult:
    """Serializable result bundle for one supervisor run."""

    final_state: Dict[str, Any]
    trajectory: List[Dict[str, Any]] = field(default_factory=list)
    memory: Dict[str, Any] = field(default_factory=dict)
    history: Dict[str, Any] = field(default_factory=dict)
    replay_config: Dict[str, Any] = field(default_factory=dict)
    hook_events: Dict[str, Any] = field(default_factory=dict)


class SupervisorRunner:
    """Execute the subject-agent loop without allowing workers to self-route.

    ``CSGIssueAgent`` selects the action. This class is the execution boundary:
    it applies legal commit operations, invokes Geo/Slice/Critic/Validation
    nodes, enforces hierarchy policy, and persists the trajectory needed for
    replay and ablation analysis.
    """

    def __init__(
        self,
        coordinator: Any,
        *,
        issue_agent: Optional[CSGIssueAgent] = None,
        max_rounds: int = 6,
        memory: Optional[AgentRuntimeMemory] = None,
        history: Optional[CSGHistory] = None,
        hooks: Optional[CombinedAgentHook] = None,
    ) -> None:
        self.coordinator = coordinator
        self.issue_agent = issue_agent or CSGIssueAgent(
            action_selection_mode=getattr(
                coordinator,
                "supervisor_policy",
                SUPERVISOR_POLICY_LLM,
            ),
            random_seed=getattr(coordinator, "supervisor_random_seed", 0),
        )
        self.max_rounds = max_rounds
        self.memory = memory or AgentRuntimeMemory()
        self.history = history or CSGHistory()
        self.event_log_hook = EventLogHook()
        self.hooks = hooks or CombinedAgentHook([self.event_log_hook])

    async def run(
        self,
        initial_state: Dict[str, Any],
        *,
        problem_statement: Optional[OSINTProblemStatement] = None,
        workflow_config: Optional[Dict[str, Any]] = None,
        resume_bundle: Optional[Dict[str, Any]] = None,
        checkpoint_callback: Optional[Any] = None,
    ) -> SupervisorRunResult:
        """Run bootstrap, observe/action cycles, and final validation.

        Commit decisions stay in the current round so the next observation
        reflects the edit immediately. Worker actions advance the round after
        their GraphEditOps have been ingested.
        """
        resumed = bool(resume_bundle)
        state = dict((resume_bundle or {}).get("state") or initial_state)
        self.issue_agent.random_run_key = str(state.get("IMG_ID") or "")
        hierarchy_mode = getattr(
            self.coordinator,
            "hierarchical_reasoning_mode",
            "revocable",
        )
        self.backtracking_policy = HypothesisBacktrackingPolicy(
            hierarchy_mode,
            payload=state.get("hierarchical_reasoning") or None,
        )
        self._sync_policy_state(state)
        if resumed:
            self._restore_runtime(resume_bundle or {})
        replay_config = self._replay_config(state, workflow_config or {}, problem_statement)
        if not resumed:
            self.hooks.on_run_start(state)

        bootstrapped = bool((resume_bundle or {}).get("bootstrapped"))
        start_round = max(1, int((resume_bundle or {}).get("next_round", 1) or 1))
        if not bootstrapped:
            state = await self._bootstrap(state)
            bootstrapped = True
            self._emit_checkpoint(
                checkpoint_callback,
                state=state,
                replay_config=replay_config,
                next_round=1,
                bootstrapped=True,
                completed=False,
            )

        round_no = start_round
        while round_no <= self.max_rounds + 1:
            state["graph_round"] = round_no
            self.coordinator._csg.current_round = round_no

            commit_iter = 0
            max_commits_per_round = 10

            # Multiple independent audit/issue commits may be applied against
            # the same observation. Re-observe after each commit so legality
            # and issue selection are evaluated against the updated CSG.
            while commit_iter < max_commits_per_round:
                snap = self.coordinator._env.observe() if hasattr(self.coordinator, "_env") else self.coordinator._coord.analyze_round()
                self.backtracking_policy.observe(
                    self.coordinator._csg,
                    snap,
                    round_no,
                )
                self._sync_policy_state(state)
                self.coordinator.logger.info(
                    "[Round %s (commit_iter %s)] ranking=%s open_issues=%s should_stop=%s",
                    round_no,
                    commit_iter,
                    len(getattr(snap, "ranking", []) or []),
                    len(getattr(snap, "open_issues", []) or []),
                    getattr(snap, "should_stop", False),
                )
                plan_hint = self._plan_hint(snap)
                memory_brief = self.memory.brief()
                self.history.append(
                    role="environment",
                    content={
                        "snapshot": self.memory.snapshot_summary(snap),
                        "planner_hint": plan_hint.to_dict() if plan_hint else None,
                        "memory": memory_brief,
                    },
                    message_type="observation",
                    round=round_no,
                    tags=["csg", "observation"],
                )
                self.hooks.on_observation(
                    snapshot=snap.to_dict() if hasattr(snap, "to_dict") else snap,
                    plan_hint=plan_hint.to_dict() if plan_hint else None,
                    memory=memory_brief
                )
                audit_candidates = self._audit_candidates_for_round(snap)

                action = await self.issue_agent.step(
                    snapshot=snap,
                    pending=plan_hint,
                    graph_round=round_no,
                    max_rounds=self.max_rounds,
                    has_segments=bool(state.get("segments")),
                    memory=memory_brief,
                    processed_history=self.history.brief(),
                    audit_candidates=audit_candidates,
                    hierarchical_constraints=self._hierarchical_constraints(),
                    image_path=state.get("image_path"),
                    config=merge_with_graph_config(
                        {
                            "run_name": f"CSGIssueAgent-r{round_no}",
                            "tags": ["csg_issue_agent", "swe_agent_loop"],
                            "metadata": {"IMG_ID": state.get("IMG_ID"), "graph_round": round_no},
                        }
                    ),
                )
                action = self._guard_hierarchical_action(
                    state,
                    action,
                    round_no=round_no,
                )
                pending = action.to_pending_action(plan_hint=plan_hint)
                self.coordinator.logger.info(
                    "[Round %s] mode=%s next_action=%s source=%s rationale=%s",
                    round_no,
                    getattr(action, "work_mode", "") or "issue",
                    action.route_action,
                    action.source,
                    (action.rationale or "")[:160],
                )
                if hasattr(self.coordinator, "_coord"):
                    self.coordinator._coord.pending_action = pending
                self.memory.before_action(snapshot=snap, action=action)
                self._record_action_history(state, snap, pending, action, round_no)

                if action.route_action != ACTION_COMMIT_DECISION:
                    break

                # Commit decisions are applied immediately and stay in this
                # round; the next loop iteration observes the updated graph.
                worker = "decision_commit"
                ops = decision_ops_from_action(action, snap)
                observation = self.coordinator._env.apply_ops(ops, origin=f"agent_commit_r{round_no}_c{commit_iter}", snapshot=snap)
                self.coordinator._last_env_observation = observation
                self.coordinator._csg = self.coordinator._env.csg
                self.coordinator._coord = self.coordinator._env.coord
                self.coordinator._edit_log = self.coordinator._env.edit_log
                state["worker_ops"] = [getattr(op, "__dict__", {}) for op in ops]

                self._after_step(state, snap, pending, action, worker, round_no)
                self._record_legacy_round_snapshot(state)
                self._emit_checkpoint(
                    checkpoint_callback,
                    state=state,
                    replay_config=replay_config,
                    next_round=round_no,
                    bootstrapped=True,
                    completed=False,
                )
                commit_iter += 1
            else:
                self.coordinator.logger.warning(
                    "[Round %s] Exceeded max same-round commits (%s). Forcing round advance.",
                    round_no,
                    max_commits_per_round,
                )
                # The last commit decision was already applied above. Advance
                # and force a fresh agent decision instead of dispatching the
                # stale commit action again.
                self._emit_checkpoint(
                    checkpoint_callback,
                    state=state,
                    replay_config=replay_config,
                    next_round=round_no + 1,
                    bootstrapped=True,
                    completed=False,
                )
                round_no += 1
                continue

            worker = "none"
            if action.route_action == ACTION_FINALIZE or action.stop:
                worker = "finalize"
                self._sync_policy_state(state)
                state = await self.coordinator._finalize_node(state)
                self._restore_policy_from_state(state)
                self._after_step(state, snap, pending, action, worker, round_no)
                break
            if action.route_action in (ACTION_GEO_BOOTSTRAP, ACTION_GEO_SYNTHESIS):
                worker = "geo"
                state = await self.coordinator._geo_worker_node(state)
            elif action.route_action == ACTION_ASK_SLICE:
                worker = "slice"
                state = await self.coordinator._slice_worker_node(state)
            elif action.route_action == ACTION_ASK_CRITIC:
                worker = "critic"
                state = await self.coordinator._critic_worker_node(state)
            else:
                state["error"] = f"Unknown CSG agent action: {action.route_action}"
                worker = "error"
                state = await self.coordinator._finalize_node(state)
                self._restore_policy_from_state(state)
                self._after_step(state, snap, pending, action, worker, round_no)
                self._emit_checkpoint(
                    checkpoint_callback,
                    state=state,
                    replay_config=replay_config,
                    next_round=round_no + 1,
                    bootstrapped=True,
                    completed=False,
                )
                break
            self.coordinator._update_hypothesis_archive(state)
            if worker == "geo":
                self._drop_off_lineage_worker_outputs(
                    state,
                    round_no=round_no,
                    requested_parent_id=action.parent_hyp_id,
                )
            self._sync_policy_state(state)
            self._after_step(state, snap, pending, action, worker, round_no)
            self._emit_checkpoint(
                checkpoint_callback,
                state=state,
                replay_config=replay_config,
                next_round=round_no + 1,
                bootstrapped=True,
                completed=False,
            )
            round_no += 1
        else:
            state["error"] = f"Round budget exhausted ({self.max_rounds})"
            state = await self.coordinator._finalize_node(state)
            self._restore_policy_from_state(state)

        self._sync_policy_state(state)

        payload = {"trajectory_len": len(self.issue_agent.trajectory), "memory_turns": len(self.memory.turns)}
        self.hooks.on_run_done(state, payload)
        result = SupervisorRunResult(
            final_state=state,
            trajectory=list(self.issue_agent.trajectory),
            memory=self.memory.to_dict(),
            history=self.history.to_dict(),
            replay_config=replay_config,
            hook_events=self.event_log_hook.to_dict(),
        )
        self._emit_checkpoint(
            checkpoint_callback,
            state=state,
            replay_config=replay_config,
            next_round=self.max_rounds + 1,
            bootstrapped=True,
            completed=True,
        )
        return result

    async def _bootstrap(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Create the initial local-evidence view and seed the CSG."""
        holistic = getattr(self.coordinator, "local_evidence_mode", "") == "holistic"
        if hasattr(self.coordinator, "_log_stage_header"):
            self.coordinator._log_stage_header(
                1,
                "Holistic Image Analysis" if holistic else "Vision Segmentation",
                (
                    "Analyze the original image as one full-frame evidence view."
                    if holistic
                    else "Detect geo-relevant regions and create initial slices."
                ),
            )
        else:
            self.coordinator.logger.info(
                "[SupervisorRunner] bootstrap: local evidence view -> Slice nodes"
            )
        state = await self.coordinator._local_evidence_view_node(state)
        self.coordinator._write_ops(slice_ops_from_state(state), origin="bootstrap")
        self.coordinator._update_hypothesis_archive(state)
        self._sync_policy_state(state)
        return state

    def _sync_policy_state(self, state: Dict[str, Any]) -> None:
        state["hierarchical_reasoning"] = self.backtracking_policy.to_dict()

    def _restore_policy_from_state(self, state: Dict[str, Any]) -> None:
        self.backtracking_policy = HypothesisBacktrackingPolicy(
            self.backtracking_policy.mode,
            payload=state.get("hierarchical_reasoning") or None,
        )

    def _hierarchical_constraints(self) -> Dict[str, Any]:
        """Expose the active backtracking scope to the subject agent."""
        policy = self.backtracking_policy
        return {
            "mode": policy.mode,
            "frontier_id": policy.frontier_id,
            "geo_refinement_scope": (
                "frontier_and_descendants_only"
                if policy.mode == NO_BACKTRACKING and policy.frontier_id
                else "unrestricted"
            ),
            "instruction": (
                "Do not request Geo Synthesis for an ancestor or sibling of the committed frontier. "
                "Late evidence and Critic comparisons remain allowed."
                if policy.mode == NO_BACKTRACKING and policy.frontier_id
                else "Hierarchical choices may be revised."
            ),
        }

    @staticmethod
    def _action_target_ids(action: CSGAgentAction) -> List[str]:
        targets = [str(x) for x in (action.target_hyp_ids or []) if x]
        if action.parent_hyp_id:
            targets.append(str(action.parent_hyp_id))
        return list(dict.fromkeys(targets))

    def _guard_hierarchical_action(
        self,
        state: Dict[str, Any],
        action: CSGAgentAction,
        *,
        round_no: int,
    ) -> CSGAgentAction:
        """Reject or rewrite Geo targets that violate the active lineage."""
        if action.route_action != ACTION_GEO_SYNTHESIS:
            return action
        targets = self._action_target_ids(action)
        if (
            not targets
            and self.backtracking_policy.mode == NO_BACKTRACKING
            and self.backtracking_policy.frontier_id
        ):
            archived = self.coordinator._archived_candidates_by_id(state)
            targets = [
                candidate_id
                for candidate_id in archived
                if self.backtracking_policy.in_scope(
                    self.coordinator._csg,
                    candidate_id,
                )
            ]
            if not targets and self.backtracking_policy.frontier_id:
                targets = [self.backtracking_policy.frontier_id]
            action.target_hyp_ids = list(targets)

        archive = self.coordinator._archived_candidates_by_id(state)
        hits = sum(1 for target in targets if target in archive)
        misses = sum(1 for target in targets if target not in archive)
        self.backtracking_policy.note_archive_resolution(hits=hits, misses=misses)
        guard = self.backtracking_policy.guard_geo_targets(
            self.coordinator._csg,
            targets,
            round_no,
        )
        self._sync_policy_state(state)
        if not guard.allowed and not guard.force_finalize:
            raise ValueError(guard.reason or "Invalid hierarchical hypothesis target")
        if guard.force_finalize:
            return CSGAgentAction(
                ACTION_FINALIZE,
                guard.reason,
                capability="finalize",
                strategy="blocked_backtrack",
                stop=True,
                source="hierarchical_policy",
                issue_key=action.issue_key,
                issue_type=action.issue_type,
            )
        return action

    def _drop_off_lineage_worker_outputs(
        self,
        state: Dict[str, Any],
        *,
        round_no: int,
        requested_parent_id: Optional[str] = None,
    ) -> None:
        """Discard Geo outputs outside a committed no-backtracking branch."""
        policy = self.backtracking_policy
        if policy.mode != NO_BACKTRACKING or not policy.frontier_id:
            return
        rejected_ids = set()
        for key in ("hypotheses", "all_candidates"):
            filtered: List[Dict[str, Any]] = []
            for candidate in (state.get(key) or []):
                if not isinstance(candidate, dict) or not candidate.get("id"):
                    continue
                candidate_id = str(candidate.get("id"))
                within_commitment = policy.in_scope(
                    self.coordinator._csg,
                    candidate_id,
                )
                within_requested_lineage = (
                    not requested_parent_id
                    or policy.is_same_or_descendant(
                        self.coordinator._csg,
                        candidate_id,
                        str(requested_parent_id),
                    )
                )
                if within_commitment and within_requested_lineage:
                    filtered.append(candidate)
                else:
                    if candidate_id not in rejected_ids:
                        rejected_ids.add(candidate_id)
                        policy.note_output_rejection(
                            round_no,
                            candidate_id,
                            requested_parent_id
                            or candidate.get("parent_hyp_id")
                            or candidate.get("parent_id"),
                        )
            state[key] = filtered

    def _audit_candidates_for_round(
        self, snap: Any
    ) -> Optional[Dict[str, Any]]:
        """Return semantic Audit candidates unless the ablation disables Audit."""
        mode = getattr(self.coordinator, "audit_mode", AUDIT_MODE_ENABLED)
        if not semantic_audit_enabled(mode):
            return None
        return self._build_audit_candidates(snap)

    def _build_audit_candidates(self, snap: Any) -> Dict[str, Any]:
        csg = self.coordinator._csg
        issues = list(getattr(snap, "open_issues", None) or getattr(snap, "open_conflicts", []) or [])
        relevant_hyp_ids = self._audit_relevant_hyp_ids(snap, issues)
        edge_candidates: List[Dict[str, Any]] = []
        node_candidates: List[Dict[str, Any]] = []
        dominance_candidates: List[Dict[str, Any]] = []
        seen_edges = set()
        seen_nodes = set()
        seen_dominance = set()

        for hyp_id in sorted(relevant_hyp_ids):
            for obs_id in csg.supports_of(hyp_id):
                key = ("Supports", obs_id, hyp_id)
                if key in seen_edges:
                    continue
                seen_edges.add(key)
                edge_candidates.append(
                    self._make_edge_audit_candidate(
                        snap=snap,
                        issues=issues,
                        hyp_id=hyp_id,
                        obs_id=obs_id,
                        etype="Supports",
                    )
                )
            for obs_id in csg.refutes_of(hyp_id):
                key = ("Refutes", obs_id, hyp_id)
                if key in seen_edges:
                    continue
                seen_edges.add(key)
                edge_candidates.append(
                    self._make_edge_audit_candidate(
                        snap=snap,
                        issues=issues,
                        hyp_id=hyp_id,
                        obs_id=obs_id,
                        etype="Refutes",
                    )
                )

        for hyp_id in sorted(relevant_hyp_ids):
            if hyp_id in seen_nodes:
                continue
            seen_nodes.add(hyp_id)
            node_candidates.append(
                self._make_node_audit_candidate(
                    snap=snap,
                    issues=issues,
                    hyp_id=hyp_id,
                )
            )

        # --- Dominates edges (typed: obs->obs and hyp->hyp) ---
        # iter_edges() defaults to active-only and skips tombstones, so any
        # edge already removed by a previous audit round is naturally excluded.
        for src, tgt, data in csg.iter_edges(data=True):
            if data.get("etype") != EdgeType.DOMINATES:
                continue
            raw_type = (
                data.get("dominance_type")
                or data.get("dom_type")
                or data.get("type")
            )
            if raw_type is None:
                raw_type = DominanceType.HYP if data.get("induced_by_obs") else DominanceType.OBS
            if raw_type not in (DominanceType.OBS, DominanceType.HYP):
                continue
            induced = data.get("induced_by_obs")
            dedup_key = (raw_type, src, tgt, induced or "")
            if dedup_key in seen_dominance:
                continue
            seen_dominance.add(dedup_key)
            candidate = self._make_dominance_edge_audit_candidate(
                snap=snap,
                issues=issues,
                src=src,
                tgt=tgt,
                dominance_type=str(raw_type),
                induced_by_obs=str(induced) if induced else None,
                relevant_hyp_ids=relevant_hyp_ids,
            )
            if candidate:
                dominance_candidates.append(candidate)

        edge_candidates = [c for c in edge_candidates if c]
        node_candidates = [c for c in node_candidates if c]
        dominance_candidates = [c for c in dominance_candidates if c]
        edge_candidates.sort(
            key=lambda item: (-float(item.get("score") or 0.0), str(item.get("candidate_id") or ""))
        )
        node_candidates.sort(
            key=lambda item: (-float(item.get("score") or 0.0), str(item.get("candidate_id") or ""))
        )
        dominance_candidates.sort(
            key=lambda item: (-float(item.get("score") or 0.0), str(item.get("candidate_id") or ""))
        )
        # Merge all edge-type candidates (evidence + dominance) into one
        # pool sorted by score, then truncate to the same 14-slot budget.
        merged_edges = sorted(
            edge_candidates + dominance_candidates,
            key=lambda item: (-float(item.get("score") or 0.0), str(item.get("candidate_id") or "")),
        )
        return {
            "edges": merged_edges[:14],
            "nodes": node_candidates[:10],
            "catalog_summary": {
                "edge_candidates_total": len(edge_candidates),
                "dominance_edge_candidates_total": len(dominance_candidates),
                "node_candidates_total": len(node_candidates),
                "issue_related_hypotheses": sorted(relevant_hyp_ids),
            },
        }

    def _audit_relevant_hyp_ids(self, snap: Any, issues: List[Dict[str, Any]]) -> List[str]:
        csg = self.coordinator._csg
        relevant: List[str] = []
        seen = set()
        for issue in issues:
            for hid in [issue.get("hyp_id"), *(issue.get("hyp_ids") or [])]:
                hid = str(hid or "")
                if not hid or hid in seen or not csg.has_node(hid):
                    continue
                seen.add(hid)
                relevant.append(hid)
        for hid in list(getattr(snap, "ranking", []) or [])[:6]:
            hid = str(hid or "")
            if not hid or hid in seen or not csg.has_node(hid):
                continue
            seen.add(hid)
            relevant.append(hid)
        for peer_group in csg.active_peer_groups().values():
            if len(peer_group) < 2:
                continue
            if not any(h in seen for h in peer_group):
                continue
            for hid in peer_group:
                if hid in seen:
                    continue
                seen.add(hid)
                relevant.append(hid)

        # Include rejected hypotheses that have supporting evidence (they might be false rejections)
        for hid in csg.hypotheses():
            if hid in seen:
                continue
            analysis = getattr(snap, "per_hypothesis", {}).get(hid)
            status = analysis.status if analysis else csg.node(hid).get("status")
            if status == "REJECTED":
                if csg.supports_of(hid):
                    seen.add(hid)
                    relevant.append(hid)

        return relevant

    def _audit_issue_keys_for_hyp(self, issues: List[Dict[str, Any]], hyp_id: str) -> List[str]:
        keys: List[str] = []
        for issue in issues:
            issue_hids = [str(issue.get("hyp_id") or "")] + [str(x) for x in (issue.get("hyp_ids") or []) if x]
            if hyp_id in issue_hids:
                key = str(issue.get("key") or "")
                if key and key not in keys:
                    keys.append(key)
        return keys[:6]

    def _audit_obs_summary(self, obs_id: str) -> Dict[str, Any]:
        csg = self.coordinator._csg
        obs = csg.node(obs_id)
        content = obs.get("content")
        content_preview = ""
        if isinstance(content, dict):
            raw = (
                content.get("observation")
                or content.get("raw")
                or content.get("text")
                or content.get("name")
                or ""
            )
            content_preview = str(raw)[:160]
        elif content is not None:
            content_preview = str(content)[:160]
        return {
            "observation_id": obs_id,
            "semantics": obs.get("semantics"),
            "cue_type": obs.get("cue_type"),
            "kind": obs.get("kind"),
            "kind_detail": obs.get("kind_detail"),
            "obs_layer": obs.get("obs_layer"),
            "obs_stage": obs.get("obs_stage"),
            "confidence_level": obs.get("confidence_level"),
            "source_slice_id": obs.get("source_slice_id"),
            "tool_name": obs.get("tool_name"),
            "content_preview": content_preview,
        }

    def _audit_hyp_summary(self, snap: Any, hyp_id: str) -> Dict[str, Any]:
        csg = self.coordinator._csg
        node = csg.node(hyp_id)
        analysis = getattr(snap, "per_hypothesis", {}).get(hyp_id)
        return {
            "hyp_id": hyp_id,
            "geo_path": node.get("geo_path"),
            "status": analysis.status if analysis else node.get("status"),
            "phase": node.get("phase"),
            "parent_hyp_id": node.get("parent_hyp_id"),
            "support_count": analysis.support_count if analysis else len(csg.supports_of(hyp_id)),
            "effective_support_count": (
                analysis.effective_support_count if analysis else len(csg.supports_of(hyp_id))
            ),
            "unsuppressed_refute_count": (
                len(analysis.unsuppressed_refutes) if analysis else len(csg.refutes_of(hyp_id))
            ),
            "is_dominated": bool(getattr(analysis, "is_dominated", node.get("is_dominated", False))),
            "dominated_by": list(getattr(analysis, "dominated_by", node.get("dominated_by", []) or []))[:4],
        }

    def _audit_trace_summary(self, hyp_id: str) -> Dict[str, Any]:
        csg = self.coordinator._csg
        trace = csg.trace(hyp_id)

        def _trim(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            out: List[Dict[str, Any]] = []
            for item in entries[:4]:
                out.append(
                    {
                        "observation_id": item.get("observation_id"),
                        "semantics": item.get("semantics"),
                        "cue_type": item.get("cue_type"),
                        "confidence_level": item.get("confidence_level"),
                        "slice_id": item.get("slice_id"),
                    }
                )
            return out

        return {
            "supports": _trim(trace.get("supports") or []),
            "refutes": _trim(trace.get("refutes") or []),
        }

    def _make_edge_audit_candidate(
        self,
        *,
        snap: Any,
        issues: List[Dict[str, Any]],
        hyp_id: str,
        obs_id: str,
        etype: str,
    ) -> Dict[str, Any]:
        csg = self.coordinator._csg
        obs = csg.node(obs_id)
        hyp = csg.node(hyp_id)
        analysis = getattr(snap, "per_hypothesis", {}).get(hyp_id)
        peer_group = csg.peer_group(hyp_id)
        obs_supports = [hid for hid in csg.active_hypotheses() if obs_id in csg.supports_of(hid)]
        obs_refutes = [hid for hid in csg.active_hypotheses() if obs_id in csg.refutes_of(hid)]
        score = 20.0
        flags: List[str] = ["issue_adjacent_active_evidence_edge"]
        suggested_action = "deactivate_support" if etype == "Supports" else "deactivate_refute"
        cue_type = str(obs.get("cue_type") or "")
        obs_layer = str(obs.get("obs_layer") or "")
        source_slice_id = str(obs.get("source_slice_id") or "")

        if hyp_id in {
            str(issue.get("hyp_id") or "")
            for issue in issues
        } or any(hyp_id in [str(x) for x in (issue.get("hyp_ids") or []) if x] for issue in issues):
            score += 10.0

        if len(peer_group) >= 2:
            score += 6.0
        if etype == "Supports" and len(obs_supports) >= 2:
            score += 24.0
            flags.append("observation_supports_multiple_active_hypotheses")
            if any(csg.peer_key(h) == csg.peer_key(hyp_id) for h in obs_supports if h != hyp_id):
                score += 10.0
                flags.append("observation_supports_multiple_peer_hypotheses")
        if etype == "Refutes":
            score += 8.0
            if cue_type == "poi_anchor" or obs_layer == "grounded_lookup":
                score += 24.0
                flags.append("grounded_lookup_refute_may_be_non_exclusive")
            if str(hyp.get("phase") or "").lower() == "refined":
                score += 8.0
                flags.append("refute_targets_refined_hypothesis")
        if obs_layer in {"regional_scope", "grounded_lookup"}:
            score += 8.0
            flags.append(f"obs_layer={obs_layer}")
        if source_slice_id == "__geo_bootstrap__":
            score += 8.0
            flags.append("global_geo_bootstrap_observation")
        if analysis and getattr(analysis, "is_dominated", False):
            score += 4.0
            flags.append("target_hypothesis_already_dominated")

        peer_members = [
            self._audit_hyp_summary(snap, hid)
            for hid in peer_group[:6]
        ]
        rationale = (
            f"Audit active {etype} edge {obs_id} -> {hyp_id}. "
            f"Suggested remove is heuristic only; decide keep/remove from the local evidence chain."
        )
        return {
            "candidate_id": f"edge:{etype.lower()}:{obs_id}:{hyp_id}",
            "candidate_type": "edge",
            "score": score,
            "suggested_action": suggested_action,
            "why_flagged": ", ".join(flags[:6]),
            "rationale": rationale,
            "target_edge": {
                "source_id": obs_id,
                "target_id": hyp_id,
                "etype": etype,
            },
            "observation": self._audit_obs_summary(obs_id),
            "hypothesis": self._audit_hyp_summary(snap, hyp_id),
            "related_issue_keys": self._audit_issue_keys_for_hyp(issues, hyp_id),
            "local_context": {
                "peer_group_key": csg.peer_key(hyp_id),
                "peer_members": peer_members,
                "observation_fanout": {
                    "supports": [
                        self._audit_hyp_summary(snap, hid)
                        for hid in obs_supports[:6]
                    ],
                    "refutes": [
                        self._audit_hyp_summary(snap, hid)
                        for hid in obs_refutes[:6]
                    ],
                },
                "target_trace": self._audit_trace_summary(hyp_id),
            },
        }

    def _make_node_audit_candidate(
        self,
        *,
        snap: Any,
        issues: List[Dict[str, Any]],
        hyp_id: str,
    ) -> Dict[str, Any]:
        csg = self.coordinator._csg
        node = csg.node(hyp_id)
        analysis = getattr(snap, "per_hypothesis", {}).get(hyp_id)
        if not analysis or analysis.status == "REJECTED":
            return {}
        score = 18.0
        flags: List[str] = ["issue_adjacent_active_hypothesis"]
        support_ids = csg.supports_of(hyp_id)
        generic_supports = [
            obs_id
            for obs_id in support_ids
            if str(csg.node(obs_id).get("obs_layer") or "") in {"regional_scope", "grounded_lookup"}
            or str(csg.node(obs_id).get("source_slice_id") or "") == "__geo_bootstrap__"
        ]
        if analysis.support_count == 0:
            score += 28.0
            flags.append("no_active_supports")
        elif analysis.support_count <= 1:
            score += 12.0
            flags.append("very_sparse_support")
        if generic_supports and len(generic_supports) == len(support_ids):
            score += 16.0
            flags.append("all_supports_are_generic_or_global")
        if analysis.unsuppressed_refutes:
            score += 10.0
            flags.append("has_unsuppressed_refutes")
        if getattr(analysis, "is_dominated", False):
            score += 10.0
            flags.append("already_dominated_by_other_hypotheses")
        if len(csg.peer_group(hyp_id)) >= 2:
            score += 8.0
            flags.append("member_of_unresolved_peer_group")

        parent_id = csg.parent_of(hyp_id)
        children = csg.children_of(hyp_id)
        rationale = (
            f"Audit hypothesis node {hyp_id}. Suggested retire is heuristic only; "
            f"decide keep/remove from its local support/refute chain and peer comparison context."
        )
        return {
            "candidate_id": f"node:{hyp_id}",
            "candidate_type": "node",
            "score": score,
            "suggested_action": "retire_hypothesis",
            "why_flagged": ", ".join(flags[:6]),
            "rationale": rationale,
            "target_node_id": hyp_id,
            "hypothesis": self._audit_hyp_summary(snap, hyp_id),
            "related_issue_keys": self._audit_issue_keys_for_hyp(issues, hyp_id),
            "local_context": {
                "parent": self._audit_hyp_summary(snap, parent_id) if parent_id else None,
                "children": [self._audit_hyp_summary(snap, hid) for hid in children[:6]],
                "peer_group_key": csg.peer_key(hyp_id),
                "peer_members": [
                    self._audit_hyp_summary(snap, hid)
                    for hid in csg.peer_group(hyp_id)[:6]
                ],
                "target_trace": self._audit_trace_summary(hyp_id),
            },
        }

    def _make_dominance_edge_audit_candidate(
        self,
        *,
        snap: Any,
        issues: List[Dict[str, Any]],
        src: str,
        tgt: str,
        dominance_type: str,
        induced_by_obs: Optional[str],
        relevant_hyp_ids: List[str],
    ) -> Dict[str, Any]:
        """Build an audit candidate for a typed Dominates edge.

        ``dominance_type`` is either ``obs`` (Observation -> Observation) or
        ``hyp`` (Hypothesis -> Hypothesis, induced by some observation).
        """
        csg = self.coordinator._csg
        if not csg.has_node(src) or not csg.has_node(tgt):
            return {}
        src_node = csg.node(src)
        tgt_node = csg.node(tgt)
        src_ntype = str(src_node.get("ntype") or "")
        tgt_ntype = str(tgt_node.get("ntype") or "")
        expected_ntype = NodeType.OBSERVATION if dominance_type == DominanceType.OBS else NodeType.HYPOTHESIS
        if src_ntype != expected_ntype or tgt_ntype != expected_ntype:
            # Mis-typed dominance edges are ignored here; CSG validation owns
            # the authoritative structural error.
            return {}

        score = 18.0
        flags: List[str] = ["dominance_edge_in_audit_pool"]
        suggested_action = "deactivate_dominance"

        if dominance_type == DominanceType.OBS:
            score, flags = self._score_obs_dominance(
                snap=snap,
                src=src,
                tgt=tgt,
                src_node=src_node,
                tgt_node=tgt_node,
                score=score,
                flags=flags,
            )
        else:
            score, flags = self._score_hyp_dominance(
                snap=snap,
                src=src,
                tgt=tgt,
                src_node=src_node,
                tgt_node=tgt_node,
                induced_by_obs=induced_by_obs,
                score=score,
                flags=flags,
            )

        # Common adjacency bonus: any hyp endpoint is in the relevant_hyp_ids
        # pool (only meaningful for HYP type since OBS nodes never enter it;
        # kept for symmetry and future use of peer-related obs ids).
        if src in relevant_hyp_ids or tgt in relevant_hyp_ids:
            score += 10.0
            flags.append("adjacent_to_relevant_hypothesis")

        # Cycle / mutual dominance: a reverse dominate edge of the same type
        # exists between the same pair.
        reverse_mutual = self._has_mutual_dominance(
            src=src,
            tgt=tgt,
            dominance_type=dominance_type,
            induced_by_obs=induced_by_obs,
        )
        if reverse_mutual:
            score += 70.0
            flags.append("mutual_dominance_cycle_risk")

        target_edge: Dict[str, Any] = {
            "source_id": src,
            "target_id": tgt,
            "etype": "Dominates",
            "dominance_type": dominance_type,
        }
        if induced_by_obs:
            target_edge["induced_by_obs"] = induced_by_obs

        if dominance_type == DominanceType.OBS:
            local_ctx = {
                "dominance_type": dominance_type,
                "source_observation": self._audit_obs_summary(src),
                "target_observation": self._audit_obs_summary(tgt),
                "reverse_mutual_dominance": reverse_mutual,
            }
        else:
            local_ctx = {
                "dominance_type": dominance_type,
                "induced_by_obs": induced_by_obs,
                "source_hypothesis": self._audit_hyp_summary(snap, src),
                "target_hypothesis": self._audit_hyp_summary(snap, tgt),
                "reverse_mutual_dominance": reverse_mutual,
            }

        return {
            "candidate_id": f"edge:dominates:{dominance_type}:{src}:{tgt}",
            "candidate_type": "edge",
            "score": score,
            "suggested_action": suggested_action,
            "why_flagged": ", ".join(flags[:6]),
            "rationale": (
                f"Audit active Dominates ({dominance_type}) edge {src} -> {tgt}. "
                f"Suggested remove is heuristic only; decide keep/remove from "
                f"the local evidence chain and peer context."
            ),
            "target_edge": target_edge,
            "related_issue_keys": [],
            "local_context": local_ctx,
        }

    def _score_obs_dominance(
        self,
        *,
        snap: Any,
        src: str,
        tgt: str,
        src_node: Dict[str, Any],
        tgt_node: Dict[str, Any],
        score: float,
        flags: List[str],
    ) -> tuple:
        score = score
        flags = list(flags)
        src_layer = str(src_node.get("obs_layer") or "")
        src_source_slice = str(src_node.get("source_slice_id") or "")
        if src_layer in {"regional_scope", "grounded_lookup"}:
            score += 20.0
            flags.append("dominating_obs_is_generic")
        if src_source_slice == "__geo_bootstrap__":
            score += 12.0
            flags.append("dominating_obs_from_global_geo_bootstrap")
        if str(tgt_node.get("cue_type") or "") == "poi_anchor":
            score += 16.0
            flags.append("dominated_obs_is_poi_anchor")
        return score, flags

    def _score_hyp_dominance(
        self,
        *,
        snap: Any,
        src: str,
        tgt: str,
        src_node: Dict[str, Any],
        tgt_node: Dict[str, Any],
        induced_by_obs: Optional[str],
        score: float,
        flags: List[str],
    ) -> tuple:
        csg = self.coordinator._csg
        score = score
        flags = list(flags)
        loser_peer = csg.peer_group(tgt)
        winner_peer = csg.peer_group(src)
        if len(loser_peer) >= 2:
            score += 14.0
            flags.append("loser_in_unresolved_peer_group")
        if len(winner_peer) >= 2:
            score += 6.0
            flags.append("winner_in_unresolved_peer_group")
        winner_supports = len(csg.supports_of(src))
        loser_supports = len(csg.supports_of(tgt))
        if winner_supports < loser_supports:
            score += 10.0
            flags.append("winner_less_supported_than_loser")
        if (
            str(src_node.get("phase") or "").lower() == "refined"
            and str(tgt_node.get("phase") or "").lower() != "refined"
        ):
            score += 12.0
            flags.append("winner_is_more_refined_than_loser")
        if induced_by_obs and csg.has_node(induced_by_obs):
            induced_node = csg.node(induced_by_obs)
            if str(induced_node.get("obs_layer") or "") in {"regional_scope", "grounded_lookup"}:
                score += 8.0
                flags.append("induced_obs_is_generic")
        return score, flags

    def _has_mutual_dominance(
        self,
        *,
        src: str,
        tgt: str,
        dominance_type: str,
        induced_by_obs: Optional[str],
    ) -> bool:
        csg = self.coordinator._csg
        for u, v, d in csg.iter_edges(data=True):
            if d.get("etype") != EdgeType.DOMINATES:
                continue
            raw = d.get("dominance_type") or d.get("dom_type") or d.get("type")
            if raw is None:
                raw = DominanceType.HYP if d.get("induced_by_obs") else DominanceType.OBS
            if raw != dominance_type:
                continue
            if dominance_type == DominanceType.HYP:
                if d.get("induced_by_obs") != induced_by_obs:
                    continue
            if u == tgt and v == src:
                return True
        return False

    def _plan_hint(self, snap: Any) -> Optional[PendingAction]:
        """Ask the planner for the next worker capability hint."""
        registry = dict(getattr(self.coordinator._coord, "conflict_registry", {}) or {})
        return plan(self.coordinator._csg, snap, registry)

    def _record_action_history(
        self,
        state: Dict[str, Any],
        snap: Any,
        pending: Optional[PendingAction],
        action: CSGAgentAction,
        round_no: int,
    ) -> None:
        """Persist the action, planner context, and primitive trace."""
        decision = SupervisorDecision(
            action=action.route_action,
            rationale=action.rationale,
            target_slice_ids=action.target_slice_ids,
            target_hyp_ids=action.target_hyp_ids,
            stop=action.stop,
            peer_key=action.peer_key,
            alternatives=action.alternatives,
        )
        state["graph_snapshot"] = snap.to_dict() if hasattr(snap, "to_dict") else {}
        state["pending_action"] = pending.to_dict() if pending else None
        state["next_action"] = action.route_action
        state["last_supervisor_decision"] = decision.to_dict()
        state["current_primary_issue_key"] = action.issue_key
        state["current_related_issue_keys"] = list(action.related_issue_keys or [])
        state["current_agenda_phase"] = action.agenda_phase
        state["route_decision_context"] = {
            "legal_actions": list(action.legal_actions or []),
            "preferred_actions": list(action.preferred_actions or []),
            "chosen_action": action.chosen_action or action.route_action,
            "chosen_by": action.chosen_by or action.source,
            "agenda_phase": action.agenda_phase,
            "success_criteria": action.success_criteria,
            "related_issue_keys": list(action.related_issue_keys or []),
        }
        self.coordinator._last_graph_snapshot = state["graph_snapshot"]
        self.coordinator._last_csg_dict = self.coordinator._csg.to_dict()
        self.coordinator._decision_log.append(
            {
                "round": round_no,
                "decided_by": action.source,
                "issue_key": action.issue_key,
                "issue_type": action.issue_type,
                "plan_hint": pending.to_dict() if pending else None,
                "legal_actions": list(action.legal_actions or []),
                "preferred_actions": list(action.preferred_actions or []),
                "chosen_action": action.chosen_action or action.route_action,
                "chosen_by": action.chosen_by or action.source,
                "agenda_phase": action.agenda_phase,
                "success_criteria": action.success_criteria,
                "related_issue_keys": list(action.related_issue_keys or []),
                "decision": decision.to_dict(),
                "agent_action": action.to_dict(),
                "primitive_trace": action.primitive_trace,
                "csg_stats": self.coordinator._csg.stats(),
                "memory": self.memory.brief(),
            }
        )
        self.history.append(
            role="agent",
            content={
                "action": action.to_dict(),
                "pending_action": pending.to_dict() if pending else None,
                "primitive_trace": action.primitive_trace,
            },
            message_type="action",
            round=round_no,
            tags=["csg", "action"],
        )
        self.hooks.on_action(action=action.to_dict(), pending_action=pending.to_dict() if pending else None)

    def _after_step(
        self,
        state: Dict[str, Any],
        snap: Any,
        pending: Optional[PendingAction],
        action: CSGAgentAction,
        worker: str,
        round_no: int,
    ) -> None:
        """Record worker output in memory, history, hooks, and run state."""
        env_observation = getattr(self.coordinator, "_last_env_observation", None)
        if env_observation is None:
            env_observation = getattr(self.coordinator, "_env", None)
        self.memory.after_step(
            snapshot=snap,
            action=action,
            pending_action=pending,
            worker=worker,
            env_observation=env_observation,
            csg_stats=self.coordinator._csg.stats(),
        )
        validation = getattr(env_observation, "validation", None)
        delta_obj = getattr(env_observation, "graph_delta", None)
        graph_delta = delta_obj.to_dict() if hasattr(delta_obj, "to_dict") else dict(delta_obj or {})
        state["agent_memory"] = self.memory.brief()
        self.history.append(
            role="environment",
            content={
                "worker": worker,
                "applied_ops": getattr(env_observation, "applied_ops", 0),
                "graph_delta": graph_delta,
                "validation_ok": getattr(validation, "ok", True),
                "validation_errors": list(getattr(validation, "errors", []) or [])[:5],
                "worker_ops": state.get("worker_ops") or [],
                "final_location": state.get("final_location") if worker == "finalize" else None,
            },
            message_type="worker_observation",
            round=round_no,
            tags=["worker", worker],
        )
        self.hooks.on_worker_done(worker=worker, env_observation={"applied_ops": getattr(env_observation, "applied_ops", 0), "graph_delta": graph_delta})

    def _record_legacy_round_snapshot(self, state: Dict[str, Any]) -> None:
        """Mirror commit-only rounds into the coordinator's legacy snapshot trail."""
        recorder = getattr(self.coordinator, "_record_round_snapshot", None)
        if not callable(recorder):
            return
        recorder(state)

    def _replay_config(
        self,
        state: Dict[str, Any],
        workflow_config: Dict[str, Any],
        problem_statement: Optional[OSINTProblemStatement],
    ) -> Dict[str, Any]:
        keys = [
            "OSINT_MAX_GRAPH_ROUNDS",
            "OSINT_TARGET_GEO_DEPTH",
            "OSINT_MAX_CONFLICT_REEVALS",
            "OSINT_MAX_SLICE_SEGMENTS",
            "OSINT_VISION_TARGET_PARTS",
            "OSINT_ENABLE_VALIDATION",
            "LANGCHAIN_PROJECT",
        ]
        return {
            "IMG_ID": state.get("IMG_ID"),
            "image_path": state.get("image_path"),
            "local_evidence_mode": getattr(
                self.coordinator,
                "local_evidence_mode",
                "detector_semantic_slicing",
            ),
            "evidential_state_mode": getattr(
                self.coordinator,
                "evidential_state_mode",
                "csg",
            ),
            "hierarchical_reasoning_mode": getattr(
                self.coordinator,
                "hierarchical_reasoning_mode",
                "revocable",
            ),
            "external_tools_mode": getattr(
                self.coordinator,
                "external_tools_mode",
                "full",
            ),
            "audit_mode": getattr(
                self.coordinator,
                "audit_mode",
                AUDIT_MODE_ENABLED,
            ),
            "supervisor_policy": getattr(
                self.coordinator,
                "supervisor_policy",
                SUPERVISOR_POLICY_LLM,
            ),
            "supervisor_random_seed": int(
                getattr(self.coordinator, "supervisor_random_seed", 0)
            ),
            "experiment_variant": getattr(
                self.coordinator,
                "experiment_variant",
                "full",
            ),
            "vision_target_parts": getattr(
                self.coordinator,
                "vision_target_parts",
                5,
            ),
            "max_rounds": self.max_rounds,
            "workflow_run_name": workflow_config.get("run_name"),
            "workflow_tags": list(workflow_config.get("tags") or []),
            "env": {k: os.getenv(k) for k in keys if os.getenv(k) is not None},
            "issue_agent": self.issue_agent.__class__.__name__,
            "history_processors": [type(p).__name__ for p in self.history.processors],
            "problem_statement": (
                problem_statement.to_dict()
                if problem_statement is not None
                else {
                    "id": state.get("IMG_ID"),
                    "image_path": state.get("image_path"),
                }
            ),
        }

    def _restore_runtime(self, bundle: Dict[str, Any]) -> None:
        """Restore memory, history, trajectory, and hook events from a bundle."""
        memory_data = bundle.get("memory") or {}
        self.memory = AgentRuntimeMemory(
            max_recent_turns=int(memory_data.get("max_recent_turns", 5) or 5)
        )
        self.memory.turns = [
            MemoryTurn(**turn)
            for turn in (memory_data.get("turns") or [])
            if isinstance(turn, dict)
        ]
        self.memory.action_counts = Counter(memory_data.get("action_counts") or {})
        self.memory.issue_attempts = Counter(memory_data.get("issue_attempts") or {})
        self.memory.issue_no_progress = Counter(memory_data.get("issue_no_progress") or {})
        self.memory.issue_route_no_progress = Counter(
            memory_data.get("issue_route_no_progress") or {}
        )
        self.memory.consecutive_noop = int(memory_data.get("consecutive_noop", 0) or 0)
        self.memory.last_top_hypothesis_id = memory_data.get("last_top_hypothesis_id")
        self.memory.champion_switches = int(memory_data.get("champion_switches", 0) or 0)

        history_data = bundle.get("history") or {}
        self.history = CSGHistory()
        self.history.history = list(history_data.get("history") or [])

        self.issue_agent.trajectory = list(bundle.get("trajectory") or [])
        hook_events = bundle.get("hook_events") or {}
        self.event_log_hook.events = list(hook_events.get("events") or [])

    def _emit_checkpoint(
        self,
        callback: Optional[Any],
        *,
        state: Dict[str, Any],
        replay_config: Dict[str, Any],
        next_round: int,
        bootstrapped: bool,
        completed: bool,
    ) -> None:
        """Emit a self-contained replay checkpoint when configured."""
        if callback is None:
            return
        callback(
            {
                "state": state,
                "memory": self.memory.to_dict(),
                "history": self.history.to_dict(),
                "trajectory": list(self.issue_agent.trajectory),
                "hook_events": self.event_log_hook.to_dict(),
                "replay_config": replay_config,
                "next_round": int(next_round),
                "bootstrapped": bool(bootstrapped),
                "completed": bool(completed),
                "max_rounds": self.max_rounds,
            }
        )
