"""Independent runner for the chronological structured-text ablation.

No CSG environment, graph engine, graph adapters, or GraphEditOps are imported
or invoked from this module.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from osint_agents.agents.chronological_context import (
    ChronologicalAgentAction,
    ChronologicalContextOverflowError,
    ChronologicalContextAgent,
    is_context_overflow_error,
)
from osint_agents.graph.messages import (
    ACTION_ASK_CRITIC,
    ACTION_ASK_SLICE,
    ACTION_FINALIZE,
    ACTION_GEO_BOOTSTRAP,
    ACTION_GEO_SYNTHESIS,
)
from osint_agents.utils.token_usage import merge_with_graph_config


@dataclass
class ChronologicalSupervisorRunResult:
    final_state: Dict[str, Any]
    trajectory: List[Dict[str, Any]] = field(default_factory=list)
    memory: Dict[str, Any] = field(default_factory=dict)
    history: Dict[str, Any] = field(default_factory=dict)
    replay_config: Dict[str, Any] = field(default_factory=dict)
    hook_events: Dict[str, Any] = field(default_factory=dict)


class ChronologicalSupervisorRunner:
    """Observe text ledger -> choose worker -> append result -> repeat."""

    def __init__(
        self,
        coordinator: Any,
        *,
        supervisor: Optional[ChronologicalContextAgent] = None,
        max_rounds: int = 6,
    ) -> None:
        self.coordinator = coordinator
        self.supervisor = supervisor or ChronologicalContextAgent()
        self.max_rounds = int(max_rounds)
        self.history: List[Dict[str, Any]] = []

    async def run(
        self,
        initial_state: Dict[str, Any],
        *,
        problem_statement: Any = None,
        workflow_config: Optional[Dict[str, Any]] = None,
        resume_bundle: Optional[Dict[str, Any]] = None,
        checkpoint_callback: Optional[Any] = None,
    ) -> ChronologicalSupervisorRunResult:
        resume_bundle = resume_bundle or {}
        state = dict(resume_bundle.get("state") or initial_state)
        self.supervisor.trajectory = list(resume_bundle.get("trajectory") or [])
        history_payload = resume_bundle.get("history") or {}
        self.history = list(history_payload.get("history") or [])
        replay_config = self._replay_config(
            state,
            workflow_config or {},
            problem_statement,
        )
        bootstrapped = bool(resume_bundle.get("bootstrapped"))
        start_round = max(1, int(resume_bundle.get("next_round", 1) or 1))

        if not bootstrapped:
            state = await self.coordinator._local_evidence_view_node(state)
            self.coordinator._append_context_event(
                round_no=0,
                source="vision",
                event_type="image_views",
                event_id="bootstrap:image_views",
                payload={
                    "segments": state.get("segments") or [],
                    "total_segments": int(state.get("total_segments", 0) or 0),
                    "local_evidence_mode": state.get("local_evidence_mode"),
                },
            )
            bootstrapped = True
            self._emit_checkpoint(
                checkpoint_callback,
                state=state,
                replay_config=replay_config,
                next_round=1,
                completed=False,
            )

        completed = False
        for round_no in range(start_round, self.max_rounds + 2):
            state["graph_round"] = round_no
            legal, procedural = self._legal_actions(state, round_no)
            if getattr(self.coordinator, "_ablation2_chronological_context", False):
                # Ablation-2 exposes only scheduling facts. Evidence-derived
                # summaries such as candidate_count/city_ready would otherwise be
                # a hidden materialized state beside the chronological ledger.
                procedural = {
                    key: procedural[key]
                    for key in (
                        "fallback_action",
                        "suggested_phase",
                        "completed_event_counts",
                        "has_segments",
                        "remaining_rounds",
                    )
                    if key in procedural
                }
            context_text = self.coordinator._chronological_context.render()
            try:
                action = await self.supervisor.step(
                    context_text=context_text,
                    legal_actions=legal,
                    procedural=procedural,
                    round_no=round_no,
                    max_rounds=self.max_rounds,
                    image_path=state.get("image_path"),
                    config=merge_with_graph_config(
                        {
                            "run_name": f"ChronologicalSupervisor-r{round_no}",
                            "tags": ["chronological_supervisor", "ablation_2"],
                            "metadata": {
                                "IMG_ID": state.get("IMG_ID"),
                                "round": round_no,
                            },
                        }
                    ),
                )
            except ChronologicalContextOverflowError:
                self.coordinator._chronological_context.context_overflow = True
                state["error"] = (
                    "chronological_structured_text context exceeded provider limit"
                )
                self._emit_checkpoint(
                    checkpoint_callback,
                    state=state,
                    replay_config=replay_config,
                    next_round=round_no,
                    completed=False,
                )
                raise
            self._record_decision(state, action, round_no)

            worker = "none"
            if action.route_action == ACTION_FINALIZE or action.stop:
                worker = "finalize"
                state = await self._finalize_with_overflow_tracking(state)
                self.coordinator._append_context_event(
                    round_no=round_no,
                    source="validation",
                    event_type="validation_result",
                    event_id=f"r{round_no}:validation_result",
                    payload={"final_location": state.get("final_location")},
                )
                completed = True
            elif action.route_action == ACTION_GEO_BOOTSTRAP:
                worker = "geo_bootstrap"
                state = await self.coordinator._chronological_geo_worker_node(
                    state, action="geo_bootstrap"
                )
            elif action.route_action == ACTION_GEO_SYNTHESIS:
                worker = "geo_synthesis"
                state = await self.coordinator._chronological_geo_worker_node(
                    state, action="geo_synthesis"
                )
            elif action.route_action == ACTION_ASK_SLICE:
                worker = "slice"
                state = await self.coordinator._chronological_slice_worker_node(state)
            elif action.route_action == ACTION_ASK_CRITIC:
                worker = "critic"
                state = await self.coordinator._chronological_critic_worker_node(state)
            else:
                state["error"] = f"Unknown chronological action: {action.route_action}"
                state = await self._finalize_with_overflow_tracking(state)
                completed = True

            self.history.append(
                {
                    "round": round_no,
                    "role": "environment",
                    "worker": worker,
                    "context_entries": len(
                        self.coordinator._chronological_context.entries
                    ),
                }
            )
            self.coordinator._record_context_snapshot(
                state,
                action=action.to_dict(),
                worker=worker,
            )
            self._emit_checkpoint(
                checkpoint_callback,
                state=state,
                replay_config=replay_config,
                next_round=round_no + 1,
                completed=completed,
            )
            if completed:
                break

        if not completed:
            state["error"] = f"Round budget exhausted ({self.max_rounds})"
            state = await self._finalize_with_overflow_tracking(state)
            final_round = self.max_rounds + 1
            self.coordinator._append_context_event(
                round_no=final_round,
                source="validation",
                event_type="validation_result",
                event_id=f"r{final_round}:validation_result:budget",
                payload={"final_location": state.get("final_location")},
            )

        result = ChronologicalSupervisorRunResult(
            final_state=state,
            trajectory=list(self.supervisor.trajectory),
            memory={
                "mode": self.coordinator.evidential_state_mode,
                "context_stats": self.coordinator._chronological_context.stats(),
            },
            history={"history": list(self.history)},
            replay_config=replay_config,
            hook_events={"events": []},
        )
        self._emit_checkpoint(
            checkpoint_callback,
            state=state,
            replay_config=replay_config,
            next_round=self.max_rounds + 1,
            completed=True,
        )
        return result

    async def _finalize_with_overflow_tracking(
        self,
        state: Dict[str, Any],
    ) -> Dict[str, Any]:
        try:
            return await self.coordinator._finalize_node(state)
        except Exception as exc:
            if is_context_overflow_error(exc):
                self.coordinator._chronological_context.context_overflow = True
                raise ChronologicalContextOverflowError(
                    "Chronological Validation input exceeded the provider context "
                    f"limit: {exc}"
                ) from exc
            raise

    def _legal_actions(
        self,
        state: Dict[str, Any],
        round_no: int,
    ) -> tuple[List[str], Dict[str, Any]]:
        context_stats = self.coordinator._chronological_context.stats()
        event_counts = context_stats.get("events_by_type") or {}
        bootstrap_count = int(event_counts.get("geo_bootstrap_result", 0) or 0)
        slice_count = int(event_counts.get("slice_analysis", 0) or 0)
        synthesis_count = int(event_counts.get("geo_synthesis_result", 0) or 0)
        critic_count = int(event_counts.get("critic_assessment", 0) or 0)
        hypotheses = [
            item
            for item in (state.get("hypotheses") or state.get("all_candidates") or [])
            if isinstance(item, dict) and item.get("status") != "excluded"
        ]
        has_evidence = bool(
            state.get("slice_clues")
            or state.get("grounded_facts")
            or state.get("evidence_pack")
        )
        city_ready = any(
            self.coordinator._hypothesis_has_city(hyp) for hyp in hypotheses
        )
        has_synthesis_inputs = bool(
            self.coordinator._has_geo_synthesis_inputs(state)
        )

        if round_no > self.max_rounds or not state.get("segments"):
            legal = [ACTION_FINALIZE]
            fallback = ACTION_FINALIZE
        else:
            legal: List[str] = []
            if bootstrap_count == 0:
                legal.append(ACTION_GEO_BOOTSTRAP)
            if state.get("segments") and slice_count < 2:
                legal.append(ACTION_ASK_SLICE)
            allow_synthesis = has_synthesis_inputs and (
                synthesis_count == 0 or (critic_count > 0 and synthesis_count < 2)
            )
            if allow_synthesis:
                legal.append(ACTION_GEO_SYNTHESIS)
            if len(hypotheses) >= 2 and has_evidence and critic_count < 1:
                legal.append(ACTION_ASK_CRITIC)
            if synthesis_count > 0 and city_ready:
                legal.append(ACTION_FINALIZE)
            if bootstrap_count == 0:
                fallback = ACTION_GEO_BOOTSTRAP
            elif slice_count == 0 and ACTION_ASK_SLICE in legal:
                fallback = ACTION_ASK_SLICE
            elif synthesis_count == 0 and ACTION_GEO_SYNTHESIS in legal:
                fallback = ACTION_GEO_SYNTHESIS
            elif critic_count == 0 and ACTION_ASK_CRITIC in legal:
                fallback = ACTION_ASK_CRITIC
            elif ACTION_GEO_SYNTHESIS in legal:
                fallback = ACTION_GEO_SYNTHESIS
            else:
                if ACTION_FINALIZE not in legal:
                    legal.append(ACTION_FINALIZE)
                fallback = ACTION_FINALIZE
        legal = list(dict.fromkeys(legal))
        return legal, {
            "fallback_action": fallback,
            "suggested_phase": self._phase_for_action(fallback),
            "completed_event_counts": event_counts,
            "has_segments": bool(state.get("segments")),
            "candidate_count": len(hypotheses),
            "has_evidence": has_evidence,
            "has_geo_synthesis_inputs": has_synthesis_inputs,
            "city_ready": city_ready,
            "remaining_rounds": max(0, self.max_rounds - round_no + 1),
        }

    @staticmethod
    def _phase_for_action(action: str) -> str:
        return {
            ACTION_GEO_BOOTSTRAP: "bootstrap",
            ACTION_ASK_SLICE: "collect_obs",
            ACTION_GEO_SYNTHESIS: "ground_candidates",
            ACTION_ASK_CRITIC: "compare",
            ACTION_FINALIZE: "finalize",
        }.get(action, "")

    def _record_decision(
        self,
        state: Dict[str, Any],
        action: ChronologicalAgentAction,
        round_no: int,
    ) -> None:
        action_dict = action.to_dict()
        state["next_action"] = action.route_action
        state["last_supervisor_decision"] = {
            "action": action.route_action,
            "rationale": action.rationale,
            "target_slice_ids": list(action.target_slice_ids),
            "target_hyp_ids": list(action.target_hyp_ids),
            "stop": action.stop,
        }
        state["pending_action"] = {
            "slice_ids": list(action.target_slice_ids),
            "target_hyp_ids": list(action.target_hyp_ids),
            "criticize_pairs": list(action.criticize_pairs),
            "missing_cue_types": list(action.missing_cue_types),
            "intent": action.intent or action.rationale,
            "phase": action.phase,
            "success_criteria": action.success_criteria,
            "triggered_by": f"chronological:r{round_no}",
            "related_issue_keys": [],
        }
        state["route_decision_context"] = {
            "legal_actions": list(action.legal_actions),
            "preferred_actions": [],
            "chosen_action": action.route_action,
            "chosen_by": action.source,
            "agenda_phase": action.phase,
            "success_criteria": action.success_criteria,
            "related_issue_keys": [],
        }
        decision_record = {
            "round": round_no,
            "decided_by": action.source,
            "chosen_action": action.route_action,
            "chosen_by": action.source,
            "legal_actions": list(action.legal_actions),
            "decision": state["last_supervisor_decision"],
            "agent_action": action_dict,
        }
        self.coordinator._decision_log.append(decision_record)
        self.coordinator._append_context_event(
            round_no=round_no,
            source="supervisor",
            event_type="supervisor_decision",
            event_id=f"r{round_no}:supervisor_decision",
            payload=action_dict,
        )
        self.history.append(
            {
                "round": round_no,
                "role": "agent",
                "action": action_dict,
            }
        )

    def _replay_config(
        self,
        state: Dict[str, Any],
        workflow_config: Dict[str, Any],
        problem_statement: Any,
    ) -> Dict[str, Any]:
        keys = [
            "OSINT_MAX_GRAPH_ROUNDS",
            "OSINT_TARGET_GEO_DEPTH",
            "OSINT_MAX_SLICE_SEGMENTS",
            "OSINT_ENABLE_VALIDATION",
            "LANGCHAIN_PROJECT",
        ]
        return {
            "IMG_ID": state.get("IMG_ID"),
            "image_path": state.get("image_path"),
            "local_evidence_mode": self.coordinator.local_evidence_mode,
            "evidential_state_mode": self.coordinator.evidential_state_mode,
            "hierarchical_reasoning_mode": getattr(
                self.coordinator,
                "hierarchical_reasoning_mode",
                "revocable",
            ),
            "experiment_variant": self.coordinator.experiment_variant,
            "max_rounds": self.max_rounds,
            "workflow_run_name": workflow_config.get("run_name"),
            "workflow_tags": list(workflow_config.get("tags") or []),
            "env": {key: os.getenv(key) for key in keys if os.getenv(key) is not None},
            "supervisor": self.supervisor.__class__.__name__,
            "problem_statement": (
                problem_statement.to_dict()
                if problem_statement is not None
                else {"id": state.get("IMG_ID"), "image_path": state.get("image_path")}
            ),
        }

    def _emit_checkpoint(
        self,
        callback: Optional[Any],
        *,
        state: Dict[str, Any],
        replay_config: Dict[str, Any],
        next_round: int,
        completed: bool,
    ) -> None:
        if callback is None:
            return
        callback(
            {
                "state": state,
                "trajectory": list(self.supervisor.trajectory),
                "memory": {
                    "mode": self.coordinator.evidential_state_mode,
                    "context_stats": self.coordinator._chronological_context.stats(),
                },
                "history": {"history": list(self.history)},
                "hook_events": {"events": []},
                "replay_config": replay_config,
                "next_round": int(next_round),
                "bootstrapped": True,
                "completed": bool(completed),
                "max_rounds": self.max_rounds,
            }
        )
