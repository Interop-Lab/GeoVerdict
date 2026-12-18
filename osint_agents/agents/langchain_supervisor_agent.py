"""LangChain supervisor coordinator for autonomous CSG scheduling, worker orchestration, critic audit, and final verdict export."""

from __future__ import annotations

import os
import json
import asyncio
import copy
import re
import tempfile
import time
import traceback
from typing import Dict, List, Any, Optional, TypedDict, Union, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from osint_agents.utils.skill_policy import SkillPolicy

from osint_agents.exceptions import DegradedPredictionError
from osint_agents.agents.langchain_vision_agent import create_langchain_vision_agent
from osint_agents.agents.langchain_scout_agent import create_langchain_scout_agent
from osint_agents.agents.langchain_validation_agent import (
    create_langchain_validation_agent,
)
from osint_agents.agents.problem_statement import OSINTProblemStatement
from osint_agents.agents.hypothesis_backtracking import HypothesisBacktrackingPolicy
from osint_agents.agents.reviewer import OSINTReviewer
from osint_agents.agents.dispatch_modes import (
    AUDIT_MODE_DISABLED,
    AUDIT_MODE_ENABLED,
    SUPERVISOR_POLICY_LLM,
    SUPERVISOR_POLICY_UNIFORM_RANDOM_LEGAL,
    normalize_audit_mode,
    normalize_supervisor_policy,
)
from osint_agents.agents.chronological_context import (
    CHRONOLOGICAL_CRITIC_PROMPT,
    ChronologicalContextOverflowError,
    ChronologicalEvidenceContext,
    is_context_overflow_error,
)
from osint_agents.run.config import OSINTRunConfig
from osint_agents.utils.logger import get_logger
from osint_agents.utils.models import langsmith_client
from osint_agents.utils.image_utils import (
    prepare_image_for_locator,
)
from osint_agents.utils.image_manager import reference_image_manager
from osint_agents.utils.json_utils import (
    extract_json_from_text,
    parse_agent_response,
    safe_json_loads_from_text,
    gps_from_geo_candidate,
)
from osint_agents.utils.region_bundle_utils import (
    bundles_to_hypotheses,
    validate_region_bundles,
    inferred_regions_to_hypotheses,
    parse_geo_bootstrap_response,
    score_evidence_item,
)
from osint_agents.template.LOCATOR_SCOUT_SHARED_SYSTEM_MSG import (
    LOCATOR_SCOUT_SHARED_SYSTEM_MSG,
    GEO_ROUND0_USER_PROMPT_TEMPLATE,
    SLICE_ROUND0_USER_PROMPT_TEMPLATE,
    SLICE_EXPLORE_CLUES_USER_PROMPT_TEMPLATE,
    GEO_ROUND1_USER_PROMPT_TEMPLATE,
    format_region_bundle_for_prompt as _fmt_rb_prompt,
    format_region_bundle_blind_for_slice as _fmt_rb_blind,
)
from osint_agents.template.SUPERVISOR_MSG import build_supervisor_msg
from osint_agents.utils.agent_trace import (
    log_agent_reasoning_trace,
    log_agent_structured_result,
    summarize_hypothesis,
    summarize_region_bundle,
    summarize_slice_parsed,
    truncate_text,
)
from osint_agents.utils.token_usage import (
    WorkflowTokenUsageCallbackHandler,
    log_token_usage_report,
    merge_with_graph_config,
    usage_handler_to_report,
)
from osint_agents.utils.skill_hooks import (
    augment_geo_task,
    augment_slice_task,
    augment_task_text,
    augment_validation_task,
)
from osint_agents.utils.geo_hierarchy import (
    admin_chain_from_geo_path,
    get_constraint,
    is_constraint_country_token,
    is_direct_admin_region,
    location_from_geo_path,
    looks_like_county_token,
    normalize_location_tokens,
    semantic_depth_from_geo_path,
)
from osint_agents.utils.llm_invoke import ainvoke_with_retry
from osint_agents.utils.models import langchain_llm
from osint_agents.graph.adapters import (
    ops_from_state,
    slice_ops_from_state,
    slice_contexts,
    hypo_contexts,
    open_issue_contexts_from_snapshot,
    geo_path_from_location,
)
from osint_agents.graph.csg import (
    CognitiveStateGraph,
    NodeType,
    EdgeType,
    WEAKENED,
    normalize_hypothesis_status,
)
from osint_agents.graph.edits import ops_to_dicts, LinkDominates, LinkHypDominates, DeactivateDominance, AcceptAmbiguity, AcceptDepthShortfall, GraphEditOp
from osint_agents.graph.observation_schema import (
    normalize_content_kind,
    normalize_obs_layer,
    normalize_obs_stage,
)
from osint_agents.environment import CSGEnvironment
from osint_agents.graph.messages import (
    TaskMessage,
    SliceCtx,
    HypoCtx,
    SupervisorDecision,
    ACTION_GEO_BOOTSTRAP,
    ACTION_ASK_SLICE,
    ACTION_GEO_SYNTHESIS,
    ACTION_ASK_CRITIC,
    ACTION_FINALIZE,
    ACTION_ACCEPT_AMBIGUITY,
    ACTION_ACCEPT_DEPTH_SHORTFALL,
)
from osint_agents.template.CRITIC_SYSTEM_MSG import CRITIC_SYSTEM_MSG
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, START, END

logger = get_logger(__name__)


def build_locator_scout_system_msg() -> str:
    if get_constraint():
        from osint_agents import constraint
        return constraint.build_locator_scout_system_msg()
    return LOCATOR_SCOUT_SHARED_SYSTEM_MSG


def build_geo_round0_user_prompt(**kwargs) -> str:
    if get_constraint():
        from osint_agents import constraint
        return constraint.build_geo_round0_user_prompt(**kwargs)
    return GEO_ROUND0_USER_PROMPT_TEMPLATE.format(**kwargs) if kwargs else GEO_ROUND0_USER_PROMPT_TEMPLATE


def build_slice_round0_user_prompt(**kwargs) -> str:
    if get_constraint():
        from osint_agents import constraint
        return constraint.build_slice_round0_user_prompt(**kwargs)
    return SLICE_ROUND0_USER_PROMPT_TEMPLATE.format(**kwargs) if kwargs else SLICE_ROUND0_USER_PROMPT_TEMPLATE


def build_geo_round1_user_prompt(**kwargs) -> str:
    if get_constraint():
        from osint_agents import constraint
        return constraint.build_geo_round1_user_prompt(**kwargs)
    return GEO_ROUND1_USER_PROMPT_TEMPLATE.format(**kwargs) if kwargs else GEO_ROUND1_USER_PROMPT_TEMPLATE


def format_validation_final_task(
    hypotheses_count: int,
    bootstrap_count: int,
    refined_count: int,
    discovered_count: int,
    grounded_fact_count: int,
    rejected_count: int,
    evidence_pack_json: str,
    grounded_facts_json: str,
    discovered_candidates_json: str,
    synthesis_text: str,
    refine_slice_segments: int,
    hypotheses_info: str,
) -> str:
    """Format user prompt for validation agent's final audit/justification round."""

    anchors_block = ""
    if grounded_facts_json.strip() not in ("[]", "", "null"):
        anchors_block = f"""
--- CANDIDATE ANCHORS (grounded facts + discovered candidates) ---
Use these as supplementary reference; hypotheses above already incorporate
the evidence derived from these anchors. Do NOT double-weight them.

Grounded Facts:
{grounded_facts_json}

Discovered Candidates:
{discovered_candidates_json}
"""

    synthesis_block = ""
    if synthesis_text.strip():
        synthesis_block = f"""
--- SYNTHESIS LOG ---
{synthesis_text}
"""

    return f"""
Validation Final Evaluation Prompt:
The supervisor has completed the reasoning rounds. Perform final validation,
filtering, status update, and produce the final location report.

Summary: {hypotheses_count} hypotheses ({bootstrap_count} bootstrap, {refined_count} refined, {discovered_count} discovered, {grounded_fact_count} grounded facts, {rejected_count} rejected, {refine_slice_segments} slices refined)

--- HYPOTHESES (with evidence) ---
{hypotheses_info}

--- EVIDENCE OVERVIEW ---
{evidence_pack_json}
{anchors_block}{synthesis_block}
INSTRUCTION: Evaluate each hypothesis's supporting vs contradicting evidence.
Select the single best hypothesis. Set `final_location.selected_hypothesis_id`
to that hypothesis's id. Do not invent a location outside the hypothesis list.
"""


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, set):
        return [_json_safe(v) for v in sorted(value, key=lambda x: str(x))]
    try:
        json.dumps(value, ensure_ascii=False)
        return value
    except TypeError:
        return str(value)


def _normalized_resume_path(path: str) -> str:
    return os.path.normcase(os.path.abspath(str(path or "")))


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _segment_slice_id(segment: Dict[str, Any]) -> Optional[str]:
    """Segment slice id helper."""
    sid = segment.get("id") or segment.get("segment_id")
    if sid is None:
        return None
    text = str(sid).strip()
    return text or None


_UNICODE_QUOTES_TRANSLATION = str.maketrans(
    {
        "“": '"',
        "”": '"',
        "„": '"',
        "‟": '"',
        "＂": '"',
        "‘": "'",
        "’": "'",
        "‚": "'",
        "‛": "'",
        "＇": "'",
    }
)

def _normalize_quotes(text: str) -> str:
    return str(text or "").translate(_UNICODE_QUOTES_TRANSLATION)


def _contains_cjk(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", str(text or "")))


def _iter_quoted_phrases(text: str) -> List[str]:
    normalized = _normalize_quotes(text)
    matches = re.findall(r"['\"]([^'\"]{2,80})['\"]", normalized)
    return [str(match).strip() for match in matches if str(match).strip()]


def _strip_wrapping_brackets(text: str) -> str:
    normalized = re.sub(r"^[\(\[（【\s]+", "", str(text or "").strip())
    normalized = re.sub(r"[\)\]）】\s]+$", "", normalized)
    return normalized


def _is_groundable_entity_text(text: str) -> bool:
    candidate = str(text or "").strip()
    if len(candidate) < 2 or len(candidate) > 40:
        return False
    normalized = _strip_wrapping_brackets(candidate)
    if _contains_cjk(normalized):
        if re.search(r"[\s,;:，。！？、/\\]", normalized):
            return False
        return True
    if re.fullmatch(r"[a-z]+", normalized):
        return False
    if re.fullmatch(r"[A-Za-z0-9&()' ._-]{2,40}", normalized):
        return bool(
            re.search(r"[A-Z]", normalized)
            or re.search(r"\d", normalized)
            or " " in normalized
        )
    return False


_MAX_SLICE_SEGMENTS = int(os.getenv("OSINT_MAX_SLICE_SEGMENTS", "0") or "0")
_VISION_TARGET_PARTS = int(os.getenv("OSINT_VISION_TARGET_PARTS", "5") or "5")

LOCAL_EVIDENCE_MODE_DETECTOR_SLICING = "detector_semantic_slicing"
LOCAL_EVIDENCE_MODE_HOLISTIC = "holistic"
SUPPORTED_LOCAL_EVIDENCE_MODES = frozenset(
    {LOCAL_EVIDENCE_MODE_DETECTOR_SLICING, LOCAL_EVIDENCE_MODE_HOLISTIC}
)

EVIDENTIAL_STATE_MODE_CSG = "csg"
EVIDENTIAL_STATE_MODE_CHRONOLOGICAL_TEXT = "chronological_structured_text"
EVIDENTIAL_STATE_MODE_CHRONOLOGICAL_TEXT_ABLATION2 = (
    "chronological_structured_text_ablation2"
)
HIERARCHICAL_REASONING_MODE_REVOCABLE = "revocable"
HIERARCHICAL_REASONING_MODE_NO_BACKTRACKING = "no_backtracking"
EXTERNAL_TOOLS_MODE_FULL = "full"
EXTERNAL_TOOLS_MODE_DISABLED = "disabled"
EXPERIMENT_VARIANT_FULL = "full"
EXPERIMENT_VARIANT_WITHOUT_EXTERNAL_TOOLS = "without_external_tools"
EXPERIMENT_VARIANT_ABLATION_1 = "ablation1"
EXPERIMENT_VARIANT_ABLATION_2 = "ablation2"
EXPERIMENT_VARIANT_ABLATION_1_2 = "ablation1_ablation2"
EXPERIMENT_VARIANT_ABLATION_3 = "ablation3"
EXPERIMENT_VARIANT_ABLATION_1_3 = "ablation1_ablation3"
EXPERIMENT_VARIANT_WITHOUT_AUDIT = "without_audit"
EXPERIMENT_VARIANT_RANDOM_LEGAL_SUPERVISOR = "random_legal_supervisor"
SUPPORTED_EVIDENTIAL_STATE_MODES = frozenset(
    {
        EVIDENTIAL_STATE_MODE_CSG,
        EVIDENTIAL_STATE_MODE_CHRONOLOGICAL_TEXT,
        EVIDENTIAL_STATE_MODE_CHRONOLOGICAL_TEXT_ABLATION2,
    }
)
CHRONOLOGICAL_EVIDENTIAL_STATE_MODES = frozenset(
    {
        EVIDENTIAL_STATE_MODE_CHRONOLOGICAL_TEXT,
        EVIDENTIAL_STATE_MODE_CHRONOLOGICAL_TEXT_ABLATION2,
    }
)
SUPPORTED_HIERARCHICAL_REASONING_MODES = frozenset(
    {
        HIERARCHICAL_REASONING_MODE_REVOCABLE,
        HIERARCHICAL_REASONING_MODE_NO_BACKTRACKING,
    }
)
SUPPORTED_EXTERNAL_TOOLS_MODES = frozenset(
    {EXTERNAL_TOOLS_MODE_FULL, EXTERNAL_TOOLS_MODE_DISABLED}
)


def normalize_local_evidence_mode(value: Optional[str]) -> str:
    """Validate the local-evidence discovery strategy used by a workflow."""
    mode = str(value or LOCAL_EVIDENCE_MODE_DETECTOR_SLICING).strip().lower()
    if mode not in SUPPORTED_LOCAL_EVIDENCE_MODES:
        allowed = ", ".join(sorted(SUPPORTED_LOCAL_EVIDENCE_MODES))
        raise ValueError(
            f"Unsupported local_evidence_mode={value!r}; expected one of: {allowed}"
        )
    return mode


def normalize_evidential_state_mode(value: Optional[str]) -> str:
    """Validate the persistent evidential-state representation."""
    mode = str(value or EVIDENTIAL_STATE_MODE_CSG).strip().lower()
    if mode not in SUPPORTED_EVIDENTIAL_STATE_MODES:
        allowed = ", ".join(sorted(SUPPORTED_EVIDENTIAL_STATE_MODES))
        raise ValueError(
            f"Unsupported evidential_state_mode={value!r}; expected one of: {allowed}"
        )
    return mode


def is_chronological_evidential_state_mode(value: Optional[str]) -> bool:
    """Return whether a mode uses an append-only chronological ledger."""
    return normalize_evidential_state_mode(value) in CHRONOLOGICAL_EVIDENTIAL_STATE_MODES


def normalize_hierarchical_reasoning_mode(value: Optional[str]) -> str:
    """Validate whether hierarchical hypothesis choices may be revoked."""
    mode = str(value or HIERARCHICAL_REASONING_MODE_REVOCABLE).strip().lower()
    if mode not in SUPPORTED_HIERARCHICAL_REASONING_MODES:
        allowed = ", ".join(sorted(SUPPORTED_HIERARCHICAL_REASONING_MODES))
        raise ValueError(
            f"Unsupported hierarchical_reasoning_mode={value!r}; "
            f"expected one of: {allowed}"
        )
    return mode


def normalize_external_tools_mode(value: Optional[str]) -> str:
    """Validate whether reasoning agents may call external lookup tools."""
    mode = str(value or EXTERNAL_TOOLS_MODE_FULL).strip().lower()
    if mode not in SUPPORTED_EXTERNAL_TOOLS_MODES:
        allowed = ", ".join(sorted(SUPPORTED_EXTERNAL_TOOLS_MODES))
        raise ValueError(
            f"Unsupported external_tools_mode={value!r}; expected one of: {allowed}"
        )
    return mode


def classify_experiment_variant(
    local_evidence_mode: Optional[str],
    evidential_state_mode: Optional[str],
    hierarchical_reasoning_mode: Optional[str] = None,
    external_tools_mode: Optional[str] = None,
    audit_mode: Optional[str] = None,
    supervisor_policy: Optional[str] = None,
) -> str:
    """Return the user-facing experiment identity for a mode combination."""
    local_mode = normalize_local_evidence_mode(local_evidence_mode)
    state_mode = normalize_evidential_state_mode(evidential_state_mode)
    hierarchy_mode = normalize_hierarchical_reasoning_mode(
        hierarchical_reasoning_mode
    )
    tools_mode = normalize_external_tools_mode(external_tools_mode)
    normalized_audit_mode = normalize_audit_mode(audit_mode)
    normalized_supervisor_policy = normalize_supervisor_policy(
        supervisor_policy
    )
    if (
        state_mode in CHRONOLOGICAL_EVIDENTIAL_STATE_MODES
        and hierarchy_mode == HIERARCHICAL_REASONING_MODE_NO_BACKTRACKING
    ):
        raise ValueError(
            "hierarchical_reasoning_mode='no_backtracking' requires "
            "evidential_state_mode='csg'"
        )
    dispatch_ablations = int(normalized_audit_mode == AUDIT_MODE_DISABLED) + int(
        normalized_supervisor_policy
        == SUPERVISOR_POLICY_UNIFORM_RANDOM_LEGAL
    )
    if dispatch_ablations > 1:
        raise ValueError(
            "Run dispatch-layer ablations separately: audit_mode='disabled' "
            "cannot be combined with supervisor_policy='uniform_random_legal'"
        )
    if dispatch_ablations:
        controlled_profile = (
            local_mode == LOCAL_EVIDENCE_MODE_DETECTOR_SLICING
            and state_mode == EVIDENTIAL_STATE_MODE_CSG
            and hierarchy_mode == HIERARCHICAL_REASONING_MODE_REVOCABLE
            and tools_mode == EXTERNAL_TOOLS_MODE_FULL
        )
        if not controlled_profile:
            raise ValueError(
                "Dispatch-layer ablations require the full controlled profile: "
                "detector_semantic_slicing, csg, revocable hierarchy, and "
                "full external tools"
            )
        if normalized_audit_mode == AUDIT_MODE_DISABLED:
            return EXPERIMENT_VARIANT_WITHOUT_AUDIT
        return EXPERIMENT_VARIANT_RANDOM_LEGAL_SUPERVISOR
    if tools_mode == EXTERNAL_TOOLS_MODE_DISABLED:
        return EXPERIMENT_VARIANT_WITHOUT_EXTERNAL_TOOLS
    local_ablated = local_mode == LOCAL_EVIDENCE_MODE_HOLISTIC
    state_ablated = state_mode in CHRONOLOGICAL_EVIDENTIAL_STATE_MODES
    hierarchy_ablated = (
        hierarchy_mode == HIERARCHICAL_REASONING_MODE_NO_BACKTRACKING
    )
    if hierarchy_ablated:
        return (
            EXPERIMENT_VARIANT_ABLATION_1_3
            if local_ablated
            else EXPERIMENT_VARIANT_ABLATION_3
        )
    if local_ablated and state_ablated:
        return EXPERIMENT_VARIANT_ABLATION_1_2
    if local_ablated:
        return EXPERIMENT_VARIANT_ABLATION_1
    if state_ablated:
        return EXPERIMENT_VARIANT_ABLATION_2
    return EXPERIMENT_VARIANT_FULL

# --- autonomous CSG supervisor budgets (PRD §6.1) ---
MAX_GRAPH_ROUNDS = _int_env("OSINT_MAX_GRAPH_ROUNDS", 10)
# Hard recursion cap for the LangGraph loop (supervisor + workers per round).
_RECURSION_LIMIT = _int_env("OSINT_SUPERVISOR_RECURSION", 40)
# [VisionDiag] Hard recursion cap for the autonomous VisionAgent subgraph
# (create_agent). The outer _RECURSION_LIMIT does NOT propagate to this subgraph,
# so without an explicit cap a tool-call loop (e.g. vision_detect_tool re-invoked
# on the same slice due to an unparseable fenced-JSON return) runs unbounded —
# observed 1505 steps / 69 min on 2026-07-03. 50 is ample for the
# yolo_segment + per-slice vision_detect + final workflow even with many slices.
_VISION_AGENT_RECURSION_LIMIT = _int_env("OSINT_VISION_AGENT_RECURSION", 50)

SEGMENTATION_RESULTS_AGENT_JSON = "segmentation_results_agent.json"

# [VisionDiag] callback + dedicated logger for diagnosing VisionAgent tool-call
# loops (e.g. vision_detect_tool re-invoked on the same slice). Tool input/output
# is logged inside the tools themselves; this handler captures the model's
# *decision* step — which tool_calls it emits and a content preview — so we can
# tell a "model keeps re-calling despite a good result" bug from a "tool returns
# [] so model retries" bug. Outputs go to logs/benchmark.log via root logger.
from langchain_core.callbacks import BaseCallbackHandler as _VisionDiagBaseCB
from osint_agents.utils.logger import get_logger as _vision_diag_get_logger

_vision_diag_logger = _vision_diag_get_logger("osint_agents.vision_diag")


class VisionAgentDiagCallbackHandler(_VisionDiagBaseCB):
    """Logs each VisionAgent LLM step's emitted tool_calls / content preview.

    Attached to the vision_agent subgraph via config["callbacks"]. Only
    on_llm_end is overridden — the agent's reasoning LLM calls fire here; tool
    input/output is logged separately inside the @tool functions. Defensive:
    any internal error is downgraded to debug so diagnostics can never break a
    run.
    """

    def __init__(self, img_id: str = "?") -> None:
        super().__init__()
        self._img_id = img_id
        self._step = 0

    def on_llm_end(self, response, **kwargs):  # type: ignore[override]
        try:
            from langchain_core.messages import AIMessage
            from langchain_core.outputs import ChatGeneration

            try:
                gen = response.generations[0][0]
            except Exception:
                return
            if not isinstance(gen, ChatGeneration):
                return
            msg = getattr(gen, "message", None)
            if not isinstance(msg, AIMessage):
                return
            self._step += 1
            tool_calls = getattr(msg, "tool_calls", None) or []
            content = getattr(msg, "content", "")
            content_str = content if isinstance(content, str) else str(content)
            preview = content_str.replace("\n", " ").strip()[:300]
            if tool_calls:
                tc_summary = "; ".join(
                    f"{tc.get('name')}({json.dumps(tc.get('args', {}), ensure_ascii=False)[:200]})"
                    for tc in tool_calls
                )
                _vision_diag_logger.info(
                    f"[VisionDiag] VisionAgent({self._img_id}) LLM step {self._step} "
                    f"emitted {len(tool_calls)} tool_call(s): {tc_summary}"
                )
            else:
                _vision_diag_logger.info(
                    f"[VisionDiag] VisionAgent({self._img_id}) LLM step {self._step} "
                    f"no tool_calls (final/cot). content_preview={preview!r}"
                )
        except Exception as e:  # pragma: no cover - diagnostics must never break a run
            _vision_diag_logger.debug(f"[VisionDiag] callback on_llm_end failed: {e}")


def _sam_segmentation_save_dir(img_id: str) -> str:
    """Sam segmentation save dir helper."""
    sam_root = os.getenv("SAM_RESULT_PATH", "./results")
    return os.path.join(sam_root, str(img_id))


def _vision_agent_results_path(img_id: str) -> str:
    return os.path.join(_sam_segmentation_save_dir(img_id), SEGMENTATION_RESULTS_AGENT_JSON)


def _save_vision_agent_outputs(
    *,
    img_id: str,
    image_path: str,
    final_text: str,
    parsed: Any,
    segments: List[Dict[str, Any]],
) -> None:
    """Save vision agent outputs helper."""
    if not segments:
        logger.warning(
            f"[VisionAgent] Skipping vision cache write: parsed 0 slices"
            f" (do not cache degraded output that could finalize from an empty cache later), img_id={img_id}"
        )
        return
    try:
        save_dir = _sam_segmentation_save_dir(img_id)
        os.makedirs(save_dir, exist_ok=True)
        target_path = os.path.join(save_dir, SEGMENTATION_RESULTS_AGENT_JSON)
        payload = {
            "image_id": str(img_id),
            "image_path": image_path,
            "final_text": final_text or "",
            "parsed": parsed,
            "segments_compiled": segments,
            "semantic_segments_count": len(segments),
        }
        with open(target_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        logger.info(f"[VisionAgent] Wrote: {target_path}")
    except Exception as e:
        logger.warning(f"[VisionAgent] Failed to save segmentation_results_agent.json; ignoring: {e}")


def _truncate_str(s: Any, n: int = 2000) -> str:
    """Truncate a string (or stringified object) to n chars with a marker."""
    if not isinstance(s, str):
        try:
            s = json.dumps(s, ensure_ascii=False)
        except Exception:
            s = str(s)
    return s if len(s) <= n else s[:n] + f"... <truncated {len(s) - n} chars>"


def _stringify_msg_content(content: Any) -> str:
    """Best-effort text extraction from a LangChain message content (str or multimodal list)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif item.get("type") == "image_url" or "image" in item:
                    parts.append("[image]")
                else:
                    parts.append(_truncate_str(item, 200))
            else:
                parts.append(_truncate_str(item, 200))
        return " | ".join(parts)
    return _truncate_str(content, 500)


def _serialize_agent_trace(result: Any) -> List[Dict[str, Any]]:
    """Serialize a vision-agent result's message history for the failure diagnostic.

    Captures the ReAct tool-call chain (which tools were called, with what args, what
    they returned) so the cause of a 0-segment failure can be traced — e.g. whether
    `yolo_segment_tool` returned 0 crops before the agent short-circuited to a single
    `vision_detect_tool`-style object.
    """
    trace: List[Dict[str, Any]] = []
    if not isinstance(result, dict):
        return trace
    messages = result.get("messages")
    if not isinstance(messages, list):
        return trace
    for msg in messages:
        entry: Dict[str, Any] = {"type": type(msg).__name__}
        entry["content"] = _truncate_str(_stringify_msg_content(getattr(msg, "content", None)), 2000)
        tool_calls = getattr(msg, "tool_calls", None)
        if tool_calls:
            tc_list = []
            for tc in tool_calls:
                if isinstance(tc, dict):
                    name = tc.get("name")
                    args = tc.get("args")
                else:
                    name = getattr(tc, "name", None)
                    args = getattr(tc, "args", None)
                tc_list.append({"name": name, "args": _truncate_str(args, 1000)})
            entry["tool_calls"] = tc_list
        tname = getattr(msg, "name", None)
        if tname:
            entry["tool"] = tname
        meta = _msg_meta_summary(msg)
        if meta:
            entry["response_metadata"] = meta
        add_kw = getattr(msg, "additional_kwargs", None)
        if add_kw:
            entry["additional_kwargs"] = _truncate_str(add_kw, 2000)
        trace.append(entry)
    return trace


def _tools_called_summary(trace: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compact summary of which tools the agent called (order + counts)."""
    order: List[str] = []
    counts: Dict[str, int] = {}
    for entry in trace:
        for tc in entry.get("tool_calls") or []:
            name = tc.get("name") or "?"
            order.append(name)
            counts[name] = counts.get(name, 0) + 1
    return {"order": order, "counts": counts}


def _msg_meta_summary(msg: Any) -> Dict[str, Any]:
    """Compact token/finish metadata for an agent message (detects runaway thinking)."""
    rm = getattr(msg, "response_metadata", None) or {}
    if not isinstance(rm, dict):
        rm = {}
    tu = rm.get("token_usage") or {}
    if not isinstance(tu, dict):
        tu = {}
    # langchain also exposes usage_metadata (output_token_details.reasoning) — the
    # reasoning spend often lives here when response_metadata.token_usage omits it.
    um = getattr(msg, "usage_metadata", None) or {}
    if not isinstance(um, dict):
        um = {}
    otd = um.get("output_token_details") or {}
    if not isinstance(otd, dict):
        otd = {}
    summary = {
        "finish_reason": rm.get("finish_reason"),
        "model_name": rm.get("model_name"),
        "reasoning_tokens": tu.get("reasoning_tokens") or otd.get("reasoning"),
        "text_tokens": tu.get("text_tokens") or otd.get("text"),
        "completion_tokens": tu.get("completion_tokens") or um.get("output_tokens"),
    }
    return {k: v for k, v in summary.items() if v is not None}


class AgentState(TypedDict):
    """Agentstate implementation."""

    IMG_ID: str
    image_path: str
    local_evidence_mode: str
    evidential_state_mode: str
    hierarchical_reasoning_mode: str

    hypotheses: List[Dict[str, Any]]
    all_candidates: List[Dict[str, Any]]
    eliminated_candidates: List[Dict[str, Any]]
    level: int

    segments: List[Dict[str, Any]]
    total_segments: int

    # Slice/Geo observation pipeline
    slice_analyses: List[Dict[str, Any]]
    slice_evidence: List[str]
    slice_clues: List[Dict[str, Any]]
    grounded_facts: List[Dict[str, Any]]
    discovered_candidates: List[Dict[str, Any]]
    slice_exploration: Dict[str, Any]
    evidence_pack: Dict[str, Any]
    critic_assessments: List[Dict[str, Any]]
    hypothesis_archive: Dict[str, Dict[str, Any]]
    hierarchical_reasoning: Dict[str, Any]

    final_location: Optional[Dict[str, Any]]

    graph_round: int
    graph_snapshot: Optional[Dict[str, Any]]
    sv_completed: List[str]
    next_action: Optional[str]
    last_supervisor_decision: Optional[Dict[str, Any]]
    slice_task: Optional[Dict[str, Any]]
    slice_task_tag: Optional[str]             # slice | slice_refine
    external_tools_mode: str                  # full | disabled
    audit_mode: str                           # enabled | disabled
    supervisor_policy: str                    # llm | uniform_random_legal
    supervisor_random_seed: int

    error: Optional[str]


class LangChainSupervisorCoordinator:
    """Langchainsupervisorcoordinator implementation."""

    def __init__(
        self,
        *,
        use_skills: bool = False,
        local_evidence_mode: str = LOCAL_EVIDENCE_MODE_DETECTOR_SLICING,
        evidential_state_mode: str = EVIDENTIAL_STATE_MODE_CSG,
        hierarchical_reasoning_mode: str = HIERARCHICAL_REASONING_MODE_REVOCABLE,
        vision_target_parts: Optional[int] = None,
        external_tools_mode: str = EXTERNAL_TOOLS_MODE_FULL,
        audit_mode: str = AUDIT_MODE_ENABLED,
        supervisor_policy: str = SUPERVISOR_POLICY_LLM,
        supervisor_random_seed: int = 0,
    ):
        """Init helper."""
        self.logger = get_logger(__name__)
        self.local_evidence_mode = normalize_local_evidence_mode(local_evidence_mode)
        self.evidential_state_mode = normalize_evidential_state_mode(
            evidential_state_mode
        )
        self._ablation2_chronological_context = (
            self.evidential_state_mode
            == EVIDENTIAL_STATE_MODE_CHRONOLOGICAL_TEXT_ABLATION2
        )
        self.hierarchical_reasoning_mode = normalize_hierarchical_reasoning_mode(
            hierarchical_reasoning_mode
        )
        self.external_tools_mode = normalize_external_tools_mode(
            external_tools_mode
        )
        self.audit_mode = normalize_audit_mode(audit_mode)
        self.supervisor_policy = normalize_supervisor_policy(supervisor_policy)
        self.supervisor_random_seed = int(supervisor_random_seed)
        if (
            self.evidential_state_mode in CHRONOLOGICAL_EVIDENTIAL_STATE_MODES
            and self.hierarchical_reasoning_mode
            == HIERARCHICAL_REASONING_MODE_NO_BACKTRACKING
        ):
            raise ValueError(
                "hierarchical_reasoning_mode='no_backtracking' requires "
                "evidential_state_mode='csg'"
            )
        self.experiment_variant = classify_experiment_variant(
            self.local_evidence_mode,
            self.evidential_state_mode,
            self.hierarchical_reasoning_mode,
            self.external_tools_mode,
            self.audit_mode,
            self.supervisor_policy,
        )
        self.vision_target_parts = int(
            5
            if (
                vision_target_parts is None
                and (
                    self.external_tools_mode == EXTERNAL_TOOLS_MODE_DISABLED
                    or self.experiment_variant
                    in {
                        EXPERIMENT_VARIANT_WITHOUT_AUDIT,
                        EXPERIMENT_VARIANT_RANDOM_LEGAL_SUPERVISOR,
                    }
                )
            )
            else (
                _VISION_TARGET_PARTS
                if vision_target_parts is None
                else vision_target_parts
            )
        )
        if not 1 <= self.vision_target_parts <= 50:
            raise ValueError("vision_target_parts must be between 1 and 50")
        if (
            self.experiment_variant
            in {
                EXPERIMENT_VARIANT_WITHOUT_AUDIT,
                EXPERIMENT_VARIANT_RANDOM_LEGAL_SUPERVISOR,
            }
            and self.vision_target_parts != 5
        ):
            raise ValueError(
                "Dispatch-layer ablations require vision_target_parts=5"
            )
        if (
            getattr(self, "external_tools_mode", EXTERNAL_TOOLS_MODE_FULL)
            == EXTERNAL_TOOLS_MODE_DISABLED
        ):
            required_profile = (
                self.local_evidence_mode == LOCAL_EVIDENCE_MODE_DETECTOR_SLICING
                and self.evidential_state_mode == EVIDENTIAL_STATE_MODE_CSG
                and self.hierarchical_reasoning_mode
                == HIERARCHICAL_REASONING_MODE_REVOCABLE
                and self.vision_target_parts == 5
            )
            if not required_profile:
                raise ValueError(
                    "external_tools_mode='disabled' is the controlled "
                    "w/o-external-tools ablation and requires "
                    "local_evidence_mode='detector_semantic_slicing', "
                    "evidential_state_mode='csg', "
                    "hierarchical_reasoning_mode='revocable', and "
                    "vision_target_parts=5"
                )
        # Local manuals and their reference images are also an auxiliary
        # knowledge source.  The controlled no-tools ablation therefore leaves
        # them unavailable to reasoning agents, while retaining the required
        # local vision slicing pipeline.
        self._use_skills = bool(use_skills) and (
            self.external_tools_mode != EXTERNAL_TOOLS_MODE_DISABLED
        )
        self._skill_policy: Optional[SkillPolicy] = None
        if self._use_skills:
            from osint_agents.utils.skill_policy import SkillPolicy
            self._skill_policy = SkillPolicy()
        self.vision_agent = create_langchain_vision_agent(
            skill_policy=self._skill_policy,
            target_parts=self.vision_target_parts,
        )
        self.validation_agent = create_langchain_validation_agent()

        self._constraint = get_constraint()
        self._constraint_divisions = None
        if self._constraint:
            self._load_constraint_divisions()

        self._decision_log: List[Dict[str, Any]] = []
        self._snapshot_log: List[Dict[str, Any]] = []
        self._graph_audit_log: List[Dict[str, Any]] = []
        self._last_graph_snapshot: Optional[Dict[str, Any]] = None
        self._last_csg_dict: Optional[Dict[str, Any]] = None
        self._chronological_context = ChronologicalEvidenceContext()
        self._context_snapshot_log: List[Dict[str, Any]] = []
        # Only the baseline constructs a graph environment.  The ablation has
        # no hidden/shadow CSG, even an empty one.
        if self.evidential_state_mode == EVIDENTIAL_STATE_MODE_CSG:
            self._csg = CognitiveStateGraph()
            self._env = CSGEnvironment(self._csg)
            self._coord = self._env.coord
        else:
            self._csg = None
            self._env = None
            self._coord = None
        self._edit_log: List[Dict[str, Any]] = []
        self._last_env_observation = None
        self._local_evidence_counters: Dict[str, int] = {"scout_calls": 0}
        # Legacy LangGraph graph is retained for compatibility; execute_workflow
        # now uses SupervisorRunner's SWE-agent-style loop by default.
        self.graph = (
            self._build_graph()
            if self.evidential_state_mode == EVIDENTIAL_STATE_MODE_CSG
            else None
        )
        self.logger.info(
            "[Supervisor] evidential_state_mode=%s hierarchical_reasoning_mode=%s "
            "external_tools_mode=%s audit_mode=%s supervisor_policy=%s",
            self.evidential_state_mode,
            self.hierarchical_reasoning_mode,
            self.external_tools_mode,
            self.audit_mode,
            self.supervisor_policy,
        )

    def _log_workflow_overview(self, img_id: str, image_path: str) -> None:
        self.logger.info("=" * 72)
        self.logger.info(f"[Workflow] Start image={img_id} path={image_path}")
        self.logger.info(
            "[Workflow] Evidential state: %s", self.evidential_state_mode
        )
        self.logger.info(
            "[Workflow] Hierarchical reasoning: %s",
            self.hierarchical_reasoning_mode,
        )
        self.logger.info(
            "[Workflow] External reasoning tools: %s",
            self.external_tools_mode,
        )
        self.logger.info(
            "[Workflow] Dispatch: audit=%s supervisor=%s seed=%s",
            self.audit_mode,
            self.supervisor_policy,
            self.supervisor_random_seed,
        )
        local_stage = (
            "Holistic image analysis"
            if self.local_evidence_mode == LOCAL_EVIDENCE_MODE_HOLISTIC
            else "Vision segmentation"
        )
        self.logger.info(
            f"[Workflow] Stages: 1/5 {local_stage} -> 2/5 Geo bootstrap -> "
            "3/5 Slice evidence -> 4/5 Synthesis & conflict resolution -> "
            "5/5 Final validation"
        )
        self.logger.info("=" * 72)

    def _reset_workflow_runtime(self) -> None:
        self._decision_log = []
        self._snapshot_log = []
        self._graph_audit_log = []
        self._last_graph_snapshot = None
        self._last_csg_dict = None
        self._chronological_context = ChronologicalEvidenceContext()
        self._context_snapshot_log = []
        if self.evidential_state_mode == EVIDENTIAL_STATE_MODE_CSG:
            self._env = CSGEnvironment(CognitiveStateGraph())
            self._csg = self._env.csg
            self._coord = self._env.coord
        else:
            self._env = None
            self._csg = None
            self._coord = None
        self._edit_log = []
        self._last_env_observation = None
        self._local_evidence_counters = {"scout_calls": 0}

    def _restore_workflow_runtime(self, checkpoint: Dict[str, Any]) -> None:
        runtime = checkpoint.get("coordinator") or {}
        if self.evidential_state_mode == EVIDENTIAL_STATE_MODE_CSG:
            csg_payload = checkpoint.get("csg") or {}
            self._csg = CognitiveStateGraph.from_dict(csg_payload)
            self._env = CSGEnvironment(self._csg)
            self._coord = self._env.coord
            self._env.steward.edit_log = list(runtime.get("edit_log") or [])
            self._edit_log = self._env.edit_log
        else:
            self._csg = None
            self._env = None
            self._coord = None
            self._edit_log = []
            self._chronological_context = ChronologicalEvidenceContext.from_dict(
                checkpoint.get("chronological_evidence_context")
                or runtime.get("chronological_evidence_context")
                or {}
            )
            self._context_snapshot_log = list(
                runtime.get("context_snapshot_log") or []
            )
        self._decision_log = list(runtime.get("decision_log") or [])
        self._snapshot_log = list(runtime.get("snapshot_log") or [])
        self._graph_audit_log = list(runtime.get("graph_audit_log") or [])
        self._last_graph_snapshot = runtime.get("last_graph_snapshot")
        self._last_csg_dict = (
            runtime.get("last_csg_dict")
            or (self._csg.to_dict() if self._csg is not None else None)
        )
        self._last_env_observation = None
        counters = runtime.get("local_evidence_counters") or {}
        self._local_evidence_counters = {
            "scout_calls": int(counters.get("scout_calls", 0) or 0)
        }

    def _problem_statement_from_payload(
        self,
        payload: Optional[Dict[str, Any]],
        *,
        image_id: str,
        image_path: str,
    ) -> OSINTProblemStatement:
        if isinstance(payload, dict):
            try:
                return OSINTProblemStatement(**payload)
            except TypeError:
                pass
        return OSINTProblemStatement.from_image(
            image_id=str(image_id),
            image_path=image_path,
        )

    def _checkpoint_matches(
        self,
        checkpoint: Dict[str, Any],
        *,
        IMG_ID: str,
        image_path: str,
    ) -> bool:
        if str(checkpoint.get("IMG_ID") or "") != str(IMG_ID):
            return False
        stored_path = str(checkpoint.get("image_path") or "")
        return _normalized_resume_path(stored_path) == _normalized_resume_path(image_path)

    def _load_workflow_checkpoint(
        self,
        checkpoint_path: Optional[str],
        *,
        IMG_ID: str,
        image_path: str,
    ) -> Optional[Dict[str, Any]]:
        if not checkpoint_path or not os.path.exists(checkpoint_path):
            return None
        try:
            with open(checkpoint_path, "r", encoding="utf-8") as f:
                checkpoint = json.load(f)
        except Exception as exc:
            self.logger.warning(
                "[Checkpoint] Failed to load checkpoint %s: %s",
                checkpoint_path,
                exc,
            )
            return None
        if not self._checkpoint_matches(checkpoint, IMG_ID=IMG_ID, image_path=image_path):
            self.logger.warning(
                "[Checkpoint] Ignoring mismatched checkpoint at %s",
                checkpoint_path,
            )
            return None
        stored_mode = normalize_local_evidence_mode(
            checkpoint.get("local_evidence_mode")
            or ((checkpoint.get("runner") or {}).get("replay_config") or {}).get(
                "local_evidence_mode"
            )
            or ((checkpoint.get("runner") or {}).get("state") or {}).get(
                "local_evidence_mode"
            )
        )
        if stored_mode != self.local_evidence_mode:
            raise ValueError(
                "Checkpoint local_evidence_mode mismatch: "
                f"checkpoint={stored_mode!r}, requested={self.local_evidence_mode!r}"
            )
        stored_state_mode = normalize_evidential_state_mode(
            checkpoint.get("evidential_state_mode")
            or ((checkpoint.get("runner") or {}).get("replay_config") or {}).get(
                "evidential_state_mode"
            )
            or ((checkpoint.get("runner") or {}).get("state") or {}).get(
                "evidential_state_mode"
            )
        )
        requested_state_mode = getattr(
            self, "evidential_state_mode", EVIDENTIAL_STATE_MODE_CSG
        )
        if stored_state_mode != requested_state_mode:
            raise ValueError(
                "Checkpoint evidential_state_mode mismatch: "
                f"checkpoint={stored_state_mode!r}, requested={requested_state_mode!r}"
            )
        stored_hierarchy_mode = normalize_hierarchical_reasoning_mode(
            checkpoint.get("hierarchical_reasoning_mode")
            or ((checkpoint.get("runner") or {}).get("replay_config") or {}).get(
                "hierarchical_reasoning_mode"
            )
            or ((checkpoint.get("runner") or {}).get("state") or {}).get(
                "hierarchical_reasoning_mode"
            )
        )
        requested_hierarchy_mode = getattr(
            self,
            "hierarchical_reasoning_mode",
            HIERARCHICAL_REASONING_MODE_REVOCABLE,
        )
        if stored_hierarchy_mode != requested_hierarchy_mode:
            raise ValueError(
                "Checkpoint hierarchical_reasoning_mode mismatch: "
                f"checkpoint={stored_hierarchy_mode!r}, "
                f"requested={requested_hierarchy_mode!r}"
            )
        stored_tools_mode = normalize_external_tools_mode(
            checkpoint.get("external_tools_mode")
            or ((checkpoint.get("runner") or {}).get("replay_config") or {}).get(
                "external_tools_mode"
            )
            or ((checkpoint.get("runner") or {}).get("state") or {}).get(
                "external_tools_mode"
            )
        )
        if stored_tools_mode != self.external_tools_mode:
            raise ValueError(
                "Checkpoint external_tools_mode mismatch: "
                f"checkpoint={stored_tools_mode!r}, "
                f"requested={self.external_tools_mode!r}"
            )
        stored_audit_mode = normalize_audit_mode(
            checkpoint.get("audit_mode")
            or ((checkpoint.get("runner") or {}).get("replay_config") or {}).get(
                "audit_mode"
            )
            or ((checkpoint.get("runner") or {}).get("state") or {}).get(
                "audit_mode"
            )
        )
        if stored_audit_mode != self.audit_mode:
            raise ValueError(
                "Checkpoint audit_mode mismatch: "
                f"checkpoint={stored_audit_mode!r}, "
                f"requested={self.audit_mode!r}"
            )
        stored_supervisor_policy = normalize_supervisor_policy(
            checkpoint.get("supervisor_policy")
            or ((checkpoint.get("runner") or {}).get("replay_config") or {}).get(
                "supervisor_policy"
            )
            or ((checkpoint.get("runner") or {}).get("state") or {}).get(
                "supervisor_policy"
            )
        )
        if stored_supervisor_policy != self.supervisor_policy:
            raise ValueError(
                "Checkpoint supervisor_policy mismatch: "
                f"checkpoint={stored_supervisor_policy!r}, "
                f"requested={self.supervisor_policy!r}"
            )
        stored_seed = int(
            checkpoint.get("supervisor_random_seed")
            if checkpoint.get("supervisor_random_seed") is not None
            else (
                ((checkpoint.get("runner") or {}).get("replay_config") or {}).get(
                    "supervisor_random_seed", 0
                )
            )
        )
        if stored_seed != self.supervisor_random_seed:
            raise ValueError(
                "Checkpoint supervisor_random_seed mismatch: "
                f"checkpoint={stored_seed!r}, "
                f"requested={self.supervisor_random_seed!r}"
            )
        return checkpoint

    def _write_workflow_checkpoint(
        self,
        checkpoint_path: str,
        payload: Dict[str, Any],
    ) -> None:
        target_dir = os.path.dirname(os.path.abspath(checkpoint_path))
        os.makedirs(target_dir, exist_ok=True)
        fd, temp_path = tempfile.mkstemp(
            prefix="checkpoint_",
            suffix=".json",
            dir=target_dir,
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(_json_safe(payload), f, ensure_ascii=False, indent=2)
            # On Windows, dashboard/checkpoint readers can briefly hold the
            # destination open.  Preserve atomic replacement, but tolerate
            # that short sharing violation instead of failing the whole run.
            for attempt in range(8):
                try:
                    os.replace(temp_path, checkpoint_path)
                    break
                except PermissionError:
                    if attempt == 7:
                        raise
                    time.sleep(min(0.02 * (2**attempt), 0.5))
        except Exception:
            try:
                os.remove(temp_path)
            except OSError:
                pass
            raise

    def _build_workflow_checkpoint(
        self,
        *,
        IMG_ID: str,
        image_path: str,
        problem_statement: OSINTProblemStatement,
        runner_bundle: Dict[str, Any],
        token_usage_report: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        csg_payload = self._csg.to_dict() if self._csg is not None else None
        chronological_payload = (
            self._chronological_context.to_dict()
            if self.evidential_state_mode in CHRONOLOGICAL_EVIDENTIAL_STATE_MODES
            else None
        )
        return {
            "version": 3,
            "workflow": "plan_agent_resume",
            "status": "completed" if runner_bundle.get("completed") else "running",
            "IMG_ID": str(IMG_ID),
            "image_path": os.path.abspath(image_path),
            "local_evidence_mode": self.local_evidence_mode,
            "evidential_state_mode": self.evidential_state_mode,
            "hierarchical_reasoning_mode": self.hierarchical_reasoning_mode,
            "external_tools_mode": self.external_tools_mode,
            "audit_mode": self.audit_mode,
            "supervisor_policy": self.supervisor_policy,
            "supervisor_random_seed": self.supervisor_random_seed,
            "experiment_variant": self.experiment_variant,
            "vision_target_parts": self.vision_target_parts,
            "problem_statement": problem_statement.to_dict(),
            "runner": _json_safe(runner_bundle),
            "coordinator": {
                "decision_log": _json_safe(self._decision_log),
                "snapshot_log": _json_safe(self._snapshot_log),
                "graph_audit_log": _json_safe(self._graph_audit_log),
                "last_graph_snapshot": _json_safe(self._last_graph_snapshot),
                "last_csg_dict": _json_safe(self._last_csg_dict or csg_payload),
                "edit_log": _json_safe(self._edit_log),
                "chronological_evidence_context": _json_safe(
                    chronological_payload
                ),
                "context_snapshot_log": _json_safe(self._context_snapshot_log),
                "local_evidence_counters": _json_safe(
                    self._local_evidence_counters
                ),
            },
            "csg": _json_safe(csg_payload),
            "chronological_evidence_context": _json_safe(chronological_payload),
            "token_usage": _json_safe(token_usage_report or {}),
        }

    def _build_results_payload(
        self,
        *,
        IMG_ID: str,
        image_path: str,
        final_state: Dict[str, Any],
        run_result: Any,
        problem_statement: OSINTProblemStatement,
        workflow_config: RunnableConfig,
        trace_name: str,
        project_name: str,
        token_usage_report: Dict[str, Any],
    ) -> Dict[str, Any]:
        if self.evidential_state_mode == EVIDENTIAL_STATE_MODE_CSG:
            exported_hypotheses = self._export_hypotheses_from_csg(
                state_hypotheses=list(final_state.get("hypotheses", []) or [])
            )
        else:
            exported_hypotheses = _json_safe(
                list(final_state.get("hypotheses", []) or [])
            )
        local_evidence_stats = self._build_local_evidence_stats(final_state)
        hierarchy_policy = HypothesisBacktrackingPolicy(
            self.hierarchical_reasoning_mode,
            payload=final_state.get("hierarchical_reasoning") or None,
        )
        hierarchy_ledger = list(hierarchy_policy.ledger)
        results = {
            "IMG_ID": IMG_ID,
            "image_path": image_path,
            "results": {
                "hypotheses": exported_hypotheses,
                "segments": final_state.get("segments", []),
                "slice_analyses": final_state.get("slice_analyses", []),
                "slice_clues": final_state.get("slice_clues", []),
                "region_bundles": final_state.get("region_bundles", []),
                "geo_bootstrap_meta": final_state.get("geo_bootstrap_meta") or {},
                "grounded_facts": final_state.get("grounded_facts", []),
                "discovered_candidates": final_state.get("discovered_candidates", []),
                "evidence_pack": final_state.get("evidence_pack", {}),
                "geo_synthesis_notes": final_state.get("geo_synthesis_notes"),
                "final_location": final_state.get("final_location"),
                "unconstrained_validation_result": final_state.get(
                    "unconstrained_validation_result"
                ),
                "agent_trajectory": list(getattr(run_result, "trajectory", []) or []),
                "agent_memory": dict(getattr(run_result, "memory", {}) or {}),
                "agent_history": dict(getattr(run_result, "history", {}) or {}),
                "agent_hook_events": dict(getattr(run_result, "hook_events", {}) or {}),
                "replay_config": dict(getattr(run_result, "replay_config", {}) or {}),
                "problem_statement": problem_statement.to_dict(),
                "run_config": OSINTRunConfig.from_problem(
                    problem_statement,
                    trace_name=trace_name,
                    project=project_name,
                    tags=list(workflow_config.get("tags") or []),
                ).to_dict(),
                "time_analysis": None,
                "critic_assessments": final_state.get("critic_assessments", []),
                "hypothesis_archive": final_state.get("hypothesis_archive") or {},
                "hierarchical_commitment_ledger": hierarchy_ledger,
                "backtracking_events": hierarchy_policy.events(
                    "backtracking_opportunity",
                    "backtrack",
                ),
                "blocked_backtracking_events": hierarchy_policy.events(
                    "blocked_backtrack"
                ),
            },
            "metadata": {
                "level": final_state.get("level", 0),
                "total_segments": final_state.get("total_segments", 0),
                "pipeline": (
                    "swe_agent_style_csg"
                    if self.evidential_state_mode == EVIDENTIAL_STATE_MODE_CSG
                    else (
                        "swe_agent_style_chronological_structured_text_ablation2"
                        if getattr(self, "_ablation2_chronological_context", False)
                        else "swe_agent_style_chronological_structured_text"
                    )
                ),
                "local_evidence_mode": self.local_evidence_mode,
                "evidential_state_mode": self.evidential_state_mode,
                "hierarchical_reasoning_mode": self.hierarchical_reasoning_mode,
                "external_tools_mode": self.external_tools_mode,
                "audit_mode": self.audit_mode,
                "supervisor_policy": self.supervisor_policy,
                "supervisor_random_seed": self.supervisor_random_seed,
                "experiment_variant": self.experiment_variant,
                "vision_target_parts": self.vision_target_parts,
                "max_graph_rounds": MAX_GRAPH_ROUNDS,
                "ablation_contract": {
                    "qwen_backbone_unchanged": True,
                    "vision_target_parts": self.vision_target_parts,
                    "evidential_state_mode": self.evidential_state_mode,
                    "open_issue_loop": (
                        self.evidential_state_mode == EVIDENTIAL_STATE_MODE_CSG
                    ),
                    "max_graph_rounds": MAX_GRAPH_ROUNDS,
                    "reasoning_external_tools_enabled": (
                        self.external_tools_mode != EXTERNAL_TOOLS_MODE_DISABLED
                    ),
                    "semantic_audit_enabled": (
                        self.audit_mode != AUDIT_MODE_DISABLED
                    ),
                    "supervisor_action_selection": self.supervisor_policy,
                    "supervisor_random_seed": self.supervisor_random_seed,
                    "coordinate_conversion_stage": (
                        "post_inference_evaluation"
                        if self.external_tools_mode == EXTERNAL_TOOLS_MODE_DISABLED
                        else "inference"
                    ),
                },
                "hierarchical_reasoning_stats": hierarchy_policy.stats(
                    self._csg
                ),
                "local_evidence_stats": local_evidence_stats,
                "evidential_state_stats": (
                    self._build_chronological_state_stats(final_state)
                    if self.evidential_state_mode
                    in CHRONOLOGICAL_EVIDENTIAL_STATE_MODES
                    else self._build_csg_state_stats()
                ),
                "chronological_context_policy": (
                    "delta_only_ablation2"
                    if getattr(self, "_ablation2_chronological_context", False)
                    else (
                        "materialized_lite"
                        if self.evidential_state_mode
                        in CHRONOLOGICAL_EVIDENTIAL_STATE_MODES
                        else None
                    )
                ),
                "token_usage": token_usage_report,
            },
        }
        if self.evidential_state_mode == EVIDENTIAL_STATE_MODE_CSG:
            self._inject_graph_audit(results)
        else:
            self._inject_chronological_audit(results)
        results["results"]["agent_review"] = OSINTReviewer().review(results).to_dict()
        if final_state.get("error"):
            results["error"] = final_state["error"]
        return results

    def _build_local_evidence_stats(
        self, state: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Summarize evidence produced from image-local Slice nodes."""
        slice_ids = {
            str(seg.get("id") or seg.get("segment_id"))
            for seg in (state.get("segments") or [])
            if isinstance(seg, dict) and (seg.get("id") or seg.get("segment_id"))
        }
        local_obs_ids = set()
        support_edges = 0
        refute_edges = 0
        if self._csg is not None:
            local_obs_ids = {
                obs_id
                for obs_id in self._csg.observations()
                if str(self._csg.node(obs_id).get("source_slice_id") or "") in slice_ids
            }
            for src, _tgt, data in self._csg.iter_edges(data=True):
                if src not in local_obs_ids:
                    continue
                if data.get("etype") == EdgeType.SUPPORTS:
                    support_edges += 1
                elif data.get("etype") == EdgeType.REFUTES:
                    refute_edges += 1

        clues = [c for c in (state.get("slice_clues") or []) if isinstance(c, dict)]
        ask_slice_count = 0
        for decision in self._decision_log:
            if not isinstance(decision, dict):
                continue
            chosen = decision.get("chosen_action")
            if not chosen and isinstance(decision.get("decision"), dict):
                chosen = decision["decision"].get("action")
            if chosen == ACTION_ASK_SLICE:
                ask_slice_count += 1
        text_support_relations = 0
        text_refute_relations = 0
        for clue_entry in clues:
            relations = (
                clue_entry.get("clue_to_hypothesis_edges")
                or clue_entry.get("region_edges")
                or clue_entry.get("hypothesis_evidence")
                or []
            )
            for relation in relations:
                if not isinstance(relation, dict):
                    continue
                label = str(
                    relation.get("relation")
                    or relation.get("edge_type")
                    or relation.get("stance")
                    or ""
                ).lower()
                if label in {"support", "supports", "supporting"}:
                    text_support_relations += 1
                elif label in {"refute", "refutes", "contradict", "contradicts", "contradicting"}:
                    text_refute_relations += 1
        semantic_clue_count = sum(len(c.get("semantic_clues") or []) for c in clues)
        return {
            "input_images": 1,
            "actual_slices": len(slice_ids),
            "scout_calls": int(
                self._local_evidence_counters.get("scout_calls", 0) or 0
            ),
            "semantic_clues": semantic_clue_count,
            "entity_mentions": sum(len(c.get("entity_mentions") or []) for c in clues),
            "grounding_hints": sum(len(c.get("grounding_hints") or []) for c in clues),
            "grounded_facts": len(state.get("grounded_facts") or []),
            "local_observations": (
                len(local_obs_ids)
                if self._csg is not None
                else semantic_clue_count
            ),
            "local_support_edges": support_edges,
            "local_refute_edges": refute_edges,
            "text_support_relations": text_support_relations,
            "text_refute_relations": text_refute_relations,
            "ask_slice_count": ask_slice_count,
        }

    @staticmethod
    def _location_from_geo_path(geo_path: List[str]) -> Dict[str, Any]:
        return location_from_geo_path(geo_path)

    @staticmethod
    def _strength_from_confidence_level(value: Any) -> str:
        level = str(value or "").strip().upper()
        if level == "HIGH":
            return "strong"
        if level == "MEDIUM":
            return "medium"
        return "weak"

    def _evidence_view_from_trace_entry(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        obs = entry.get("observation") or {}
        content = obs.get("content") if isinstance(obs.get("content"), dict) else {}
        evidence = {
            "segment_id": entry.get("slice_id"),
            "observation": obs.get("semantics") or "",
            "evidence_type": obs.get("cue_type") or "other",
            "strength": self._strength_from_confidence_level(obs.get("confidence_level")),
            "reasoning": obs.get("reasoning") or "",
            "source_tool": obs.get("tool_name") or content.get("source_tool"),
        }
        for key in (
            "fact_id",
            "query_text",
            "resolved_name",
            "province",
            "city",
            "district",
            "address",
        ):
            value = content.get(key)
            if value not in (None, ""):
                evidence[key] = value
        return evidence

    def _export_hypotheses_from_csg(
        self,
        *,
        state_hypotheses: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        state_by_id: Dict[str, Dict[str, Any]] = {}
        for hyp in state_hypotheses or []:
            if not isinstance(hyp, dict):
                continue
            hid = str(hyp.get("id") or "").strip()
            if hid:
                state_by_id[hid] = hyp

        exported: List[Dict[str, Any]] = []
        hyp_ids = list(self._csg.hypotheses())
        hyp_ids.sort(
            key=lambda hid: (
                int(self._csg.node(hid).get("created_round") or 0),
                semantic_depth_from_geo_path(list(self._csg.node(hid).get("geo_path") or [])),
                str(hid),
            )
        )
        for hid in hyp_ids:
            node = self._csg.node(hid)
            geo_path = list(node.get("geo_path") or [])
            trace = self._csg.trace(hid)
            supporting = [
                self._evidence_view_from_trace_entry(entry)
                for entry in (trace.get("supports") or [])
                if isinstance(entry, dict)
            ]
            contradicting = [
                self._evidence_view_from_trace_entry(entry)
                for entry in (trace.get("refutes") or [])
                if isinstance(entry, dict)
            ]
            candidate: Dict[str, Any] = {
                "id": hid,
                "location": self._location_from_geo_path(geo_path),
                "geo_path": geo_path,
                "description": node.get("description") or "",
                "status": normalize_hypothesis_status(node.get("status"), WEAKENED),
                "status_reason": node.get("status_reason"),
                "asserted_status": node.get("asserted_status"),
                "is_dominated": bool(node.get("is_dominated", False)),
                "dominated_by": list(node.get("dominated_by") or []),
                "parent_hyp_id": node.get("parent_hyp_id"),
                "phase": node.get("phase"),
                "confidence": node.get("confidence"),
                "created_round": node.get("created_round"),
                "supporting_evidence": supporting,
                "contradicting_evidence": contradicting,
                "support_count": len(supporting),
                "contradicting_count": len(contradicting),
            }
            state_view = state_by_id.get(hid) or {}
            for key in (
                "gps",
                "reason",
                "winning_evidence",
                "rejected_alternatives",
                "derived_from",
                "source_candidate_id",
                "source",
                "is_rival",
                "region_bundle",
                "confidence_band",
                "evidence_summary",
                "initial_reasoning",
            ):
                if key in state_view and state_view.get(key) is not None:
                    candidate[key] = state_view.get(key)
            state_location = state_view.get("location") if isinstance(state_view.get("location"), dict) else {}
            if state_location:
                for key, value in state_location.items():
                    if candidate["location"].get(key) in (None, "") and value not in (None, ""):
                        candidate["location"][key] = value
            exported.append(candidate)
        return exported

    def _log_stage_header(
        self,
        stage_no: int,
        title: str,
        detail: str = "",
        *,
        round_no: Optional[int] = None,
    ) -> None:
        header = f"[Stage {stage_no}/5] {title}"
        if round_no is not None:
            header += f" | round={round_no}"
        self.logger.info(f"=== {header} ===")
        if detail:
            self.logger.info(f"[Stage {stage_no}/5] {detail}")

    def _load_constraint_divisions(self) -> None:
        if not self._constraint:
            return
        from osint_agents import constraint
        return constraint._load_constraint_divisions(self)

    def _align_geo_path_with_constraint_divisions(self, geo_path):
        if not self._constraint:
            return geo_path
        from osint_agents import constraint
        return constraint._align_geo_path_with_constraint_divisions(self, geo_path)

    def _align_bundle_with_constraint_divisions(self, bundle):
        if not self._constraint:
            return bundle
        from osint_agents import constraint
        return constraint._align_bundle_with_constraint_divisions(self, bundle)

    def _get_constraint_synthesis_prompt(self, candidates):
        if not self._constraint:
            return ""
        from osint_agents import constraint
        return constraint._get_constraint_synthesis_prompt(self, candidates)

    def select_issue(self, open_issues: List[Dict[str, Any]], snapshot: Any) -> Optional[Dict[str, Any]]:
        """Select issue helper."""
        if not open_issues:
            return None
        
        last_dec = self._decision_log[-1] if self._decision_log else None
        if last_dec:
            dec_obj = last_dec.get("decision") or {}
            target_slice_ids = dec_obj.get("target_slice_ids") or []
            target_hyp_ids = dec_obj.get("target_hyp_ids") or []
            
            for issue in open_issues:
                hyp_id = issue.get("hyp_id")
                slice_id = issue.get("source_slice_id") or issue.get("segment_id")
                if hyp_id in target_hyp_ids or slice_id in target_slice_ids:
                    return issue
                    
        return open_issues[0]

    def inspect(self, issue: Dict[str, Any], snapshot: Any) -> Dict[str, Any]:
        """Inspect helper."""
        kind = issue.get("kind")
        result = {
            "kind": kind,
            "key": issue.get("key"),
            "issue": issue,
        }
        
        if kind == "factual":
            hyp_id = issue.get("hyp_id")
            result["hypothesis"] = self._csg.node(hyp_id) if hyp_id else None
            result["refute_observation"] = self._csg.node(issue.get("refute_id")) if issue.get("refute_id") else None
            result["support_observations"] = [self._csg.node(s) for s in (issue.get("support_obs_ids") or [])]
            result["trace"] = self._csg.trace(hyp_id) if hyp_id else None
            
        elif kind == "cycle":
            node_ids = issue.get("node_ids") or []
            result["cycle_nodes"] = [self._csg.node(nid) for nid in node_ids]
            result["traces"] = issue.get("traces") or []
            
        elif kind == "peer_tie":
            peer_key = issue.get("peer_key")
            hyp_ids = issue.get("hyp_ids") or []
            result["peer_key"] = peer_key
            result["candidates"] = [self._csg.node(hid) for hid in hyp_ids]
            result["missing_cue_types"] = issue.get("missing_cue_types") or []
            
        elif kind == "resolution":
            hyp_id = issue.get("hyp_id")
            result["hypothesis"] = self._csg.node(hyp_id) if hyp_id else None
            result["peer_key"] = issue.get("peer_key")
            result["geo_path"] = issue.get("geo_path") or []
            
        return result

    def request(self, worker: str, query: Any) -> Any:
        """Request helper."""
        self.logger.info(f"[Agent.request] Worker '{worker}' invoked with query: {query}")
        return query

    async def compare(self, x: str, y: str, context: Optional[str] = None, hyp_id: Optional[str] = None) -> Optional[Any]:
        """Compare helper."""
        round_no = int(self._csg.current_round)
        if context is not None:
            return await self._critic_compare_hypotheses(context, x, y, round_no)
        else:
            target_hyp = hyp_id
            if not target_hyp:
                for candidate_hyp in self._csg.active_hypotheses():
                    if x in self._csg.supports_of(candidate_hyp):
                        target_hyp = candidate_hyp
                        break
            if not target_hyp:
                target_hyp = "unknown_hyp"
            return await self._critic_compare(target_hyp, x, y, round_no)

    def commit(self, decision: Union[GraphEditOp, List[GraphEditOp]]) -> int:
        """Commit helper."""
        ops = decision if isinstance(decision, list) else [decision]
        return self._write_ops(ops, origin="agent_api")

    @staticmethod
    def make_initial_state(
        IMG_ID: str,
        image_path: str,
        local_evidence_mode: str = LOCAL_EVIDENCE_MODE_DETECTOR_SLICING,
        evidential_state_mode: str = EVIDENTIAL_STATE_MODE_CSG,
        hierarchical_reasoning_mode: str = HIERARCHICAL_REASONING_MODE_REVOCABLE,
        external_tools_mode: str = EXTERNAL_TOOLS_MODE_FULL,
        audit_mode: str = AUDIT_MODE_ENABLED,
        supervisor_policy: str = SUPERVISOR_POLICY_LLM,
        supervisor_random_seed: int = 0,
    ) -> AgentState:
        """Make initial state helper."""
        return {
            "IMG_ID": IMG_ID,
            "image_path": image_path,
            "local_evidence_mode": normalize_local_evidence_mode(
                local_evidence_mode
            ),
            "evidential_state_mode": normalize_evidential_state_mode(
                evidential_state_mode
            ),
            "hierarchical_reasoning_mode": normalize_hierarchical_reasoning_mode(
                hierarchical_reasoning_mode
            ),
            "external_tools_mode": normalize_external_tools_mode(
                external_tools_mode
            ),
            "audit_mode": normalize_audit_mode(audit_mode),
            "supervisor_policy": normalize_supervisor_policy(
                supervisor_policy
            ),
            "supervisor_random_seed": int(supervisor_random_seed),
            "hypotheses": [],
            "all_candidates": [],
            "hypothesis_archive": {},
            "hierarchical_reasoning": {},
            "eliminated_candidates": [],
            "level": 0,
            "segments": [],
            "total_segments": 0,
            "slice_analyses": [],
            "slice_evidence": [],
            "slice_clues": [],
            "grounded_facts": [],
            "discovered_candidates": [],
            "slice_exploration": {},
            "evidence_pack": {},
            "critic_assessments": [],
            "final_location": None,
            "graph_round": 0,
            "graph_snapshot": None,
            "sv_completed": [],
            "next_action": None,
            "last_supervisor_decision": None,
            "slice_task": None,
            "slice_task_tag": None,
            "error": None,
        }

    # ================================================================== #
    #
    #                      -> ... -> finalize(validation)
    #
    # ================================================================== #
    def _build_graph(self) -> StateGraph:
        """Build graph helper."""
        g = StateGraph(AgentState)
        g.add_node("bootstrap", self._bootstrap_node)
        g.add_node("supervisor", self._supervisor_node)
        g.add_node("slice_worker", self._slice_worker_node)
        g.add_node("geo_worker", self._geo_worker_node)
        g.add_node("critic_worker", self._critic_worker_node)
        g.add_node("accept_ambiguity_node", self._accept_ambiguity_node)
        g.add_node("accept_depth_shortfall_node", self._accept_depth_shortfall_node)
        g.add_node("finalize", self._finalize_node)

        g.add_edge(START, "bootstrap")
        g.add_edge("bootstrap", "supervisor")
        g.add_conditional_edges(
            "supervisor",
            self._route_decision,
            {
                ACTION_ASK_SLICE: "slice_worker",
                ACTION_GEO_SYNTHESIS: "geo_worker",
                ACTION_GEO_BOOTSTRAP: "geo_worker",
                ACTION_ASK_CRITIC: "critic_worker",
                ACTION_ACCEPT_AMBIGUITY: "accept_ambiguity_node",
                ACTION_ACCEPT_DEPTH_SHORTFALL: "accept_depth_shortfall_node",
                ACTION_FINALIZE: "finalize",
            },
        )
        g.add_edge("slice_worker", "supervisor")
        g.add_edge("geo_worker", "supervisor")
        g.add_edge("critic_worker", "supervisor")
        g.add_edge("accept_ambiguity_node", "supervisor")
        g.add_edge("accept_depth_shortfall_node", "supervisor")
        g.add_edge("finalize", END)

        compiled = g.compile()
        try:
            compiled = compiled.with_config({"recursion_limit": _RECURSION_LIMIT})
        except Exception:
            pass
        return compiled

    # ---------------- autonomous nodes ---------------- #
    async def _bootstrap_node(self, state: AgentState) -> AgentState:
        """Bootstrap node helper."""
        self.logger.info("[Supervisor] === Phase 0 cold start: local evidence view ===")
        state = await self._local_evidence_view_node(state)
        self._write_ops(slice_ops_from_state(state), origin="bootstrap")
        return state

    def _write_ops(self, ops, *, origin: str) -> int:
        """Write ops helper."""
        if self.evidential_state_mode != EVIDENTIAL_STATE_MODE_CSG:
            raise RuntimeError(
                "GraphEditOps are disabled in chronological_structured_text mode"
            )
        if not ops:
            return 0
        observation = self._env.apply_ops(ops, origin=origin)
        self._last_env_observation = observation
        self._csg = self._env.csg
        self._coord = self._env.coord
        self._edit_log = self._env.edit_log
        n = observation.applied_ops
        serialized_ops: List[Dict[str, Any]] = []
        try:
            serialized_ops = ops_to_dicts(ops)
        except Exception:
            pass
        self._append_graph_audit(
            "write_ops",
            {
                "round": int(self._csg.current_round or 0),
                "origin": origin,
                "op_count": n,
                "ops": serialized_ops,
                "graph_delta": (
                    observation.graph_delta.to_dict()
                    if hasattr(observation, "graph_delta")
                    and hasattr(observation.graph_delta, "to_dict")
                    else {}
                ),
                "csg_stats_after": self._csg.stats(),
            },
        )
        self.logger.info(f"[CSG] {origin}: applied {n} graph edit op(s) -> {self._csg.stats()}")
        return n

    @staticmethod
    def _jsonable(value: Any) -> Any:
        try:
            return json.loads(json.dumps(value, ensure_ascii=False, default=str))
        except Exception:
            return str(value)

    def _append_graph_audit(self, event_type: str, payload: Dict[str, Any]) -> None:
        if self.evidential_state_mode != EVIDENTIAL_STATE_MODE_CSG:
            return
        self._graph_audit_log.append(
            {
                "seq": len(self._graph_audit_log) + 1,
                "event": event_type,
                "payload": self._jsonable(payload),
            }
        )

    def _append_context_event(
        self,
        *,
        round_no: int,
        source: str,
        event_type: str,
        payload: Any,
        event_id: Optional[str] = None,
    ) -> None:
        if (
            self.evidential_state_mode
            not in CHRONOLOGICAL_EVIDENTIAL_STATE_MODES
        ):
            return
        self._chronological_context.append(
            round_no=round_no,
            source=source,
            event_type=event_type,
            payload=payload,
            event_id=event_id,
        )

    def _record_context_snapshot(
        self,
        state: Dict[str, Any],
        *,
        action: Dict[str, Any],
        worker: str,
    ) -> None:
        if (
            self.evidential_state_mode
            not in CHRONOLOGICAL_EVIDENTIAL_STATE_MODES
        ):
            return
        self._context_snapshot_log.append(
            {
                "round": int(state.get("graph_round", 0) or 0),
                "phase_name": f"Round {int(state.get('graph_round', 0) or 0)}",
                "agent_action": action.get("route_action") or "unknown",
                "rationale": action.get("rationale") or "",
                "legal_actions": list(action.get("legal_actions") or []),
                "chosen_action": action.get("route_action") or "unknown",
                "chosen_by": action.get("source") or "unknown",
                "worker": worker,
                "newest_event": (
                    self._chronological_context.entries[-1].to_dict()
                    if self._chronological_context.entries
                    else None
                ),
                "context_stats": self._chronological_context.stats(),
                "candidate_ids": [
                    str(item.get("id"))
                    for item in (state.get("hypotheses") or [])
                    if isinstance(item, dict) and item.get("id")
                ],
            }
        )

    def _record_round_snapshot(
        self,
        state: AgentState,
        *,
        phase_name: Optional[str] = None,
    ) -> None:
        round_no = int(state.get("graph_round", 0) or 0)
        decision = state.get("last_supervisor_decision") or {}

        self._csg.current_round = round_no
        self._coord.csg = self._csg
        snap = self._coord.analyze_round()

        self._last_csg_dict = self._csg.to_dict()
        self._last_graph_snapshot = snap.to_dict()
        state["graph_snapshot"] = self._last_graph_snapshot  # type: ignore[index]
        state["pending_action"] = (
            self._coord.pending_action.to_dict()
            if self._coord.pending_action
            else None
        )  # type: ignore[index]
        stage = phase_name or f"Round {round_no}"
        route_ctx = state.get("route_decision_context") or {}
        decision_context = self._snapshot_decision_context(state, decision, route_ctx)
        worker_scope = self._snapshot_worker_scope(
            state,
            decision_context=decision_context,
            snapshot_dict=self._last_graph_snapshot or {},
        )

        self._snapshot_log.append(
            {
                "round": round_no,
                "phase_name": stage,
                "agent_action": decision.get("action") or state.get("next_action") or "unknown",
                "rationale": decision.get("rationale") or "",
                "legal_actions": list(route_ctx.get("legal_actions") or []),
                "preferred_actions": list(route_ctx.get("preferred_actions") or []),
                "chosen_action": route_ctx.get("chosen_action")
                or decision.get("action")
                or state.get("next_action")
                or "unknown",
                "chosen_by": route_ctx.get("chosen_by") or decision.get("source") or "unknown",
                "decision_context": decision_context,
                "worker_scope": worker_scope,
                "csg": self._last_csg_dict,
                "snapshot": self._last_graph_snapshot,
            }
        )
        self._append_graph_audit(
            "round_snapshot",
            {
                "round": round_no,
                "phase_name": stage,
                "agent_action": decision.get("action") or state.get("next_action") or "unknown",
                "rationale": decision.get("rationale") or "",
                "legal_actions": list(route_ctx.get("legal_actions") or []),
                "preferred_actions": list(route_ctx.get("preferred_actions") or []),
                "chosen_action": route_ctx.get("chosen_action")
                or decision.get("action")
                or state.get("next_action")
                or "unknown",
                "chosen_by": route_ctx.get("chosen_by") or decision.get("source") or "unknown",
                "decision_context": decision_context,
                "worker_scope": worker_scope,
                "csg_stats": self._csg.stats(),
                "open_issues": (self._last_graph_snapshot or {}).get("open_issues") or [],
                "ranking": (self._last_graph_snapshot or {}).get("ranking") or [],
            },
        )

    def _snapshot_decision_context(
        self,
        state: AgentState,
        decision: Dict[str, Any],
        route_ctx: Dict[str, Any],
    ) -> Dict[str, Any]:
        pending = state.get("pending_action") or {}
        return {
            "legal_actions": list(route_ctx.get("legal_actions") or []),
            "preferred_actions": list(route_ctx.get("preferred_actions") or []),
            "chosen_action": route_ctx.get("chosen_action")
            or decision.get("action")
            or state.get("next_action")
            or "unknown",
            "chosen_by": route_ctx.get("chosen_by") or decision.get("source") or "unknown",
            "agenda_phase": route_ctx.get("agenda_phase")
            or state.get("current_agenda_phase")
            or pending.get("phase")
            or "",
            "success_criteria": route_ctx.get("success_criteria")
            or pending.get("success_criteria")
            or "",
            "primary_issue_key": state.get("current_primary_issue_key")
            or decision.get("issue_key")
            or pending.get("triggered_by")
            or "",
            "related_issue_keys": list(
                route_ctx.get("related_issue_keys")
                or state.get("current_related_issue_keys")
                or pending.get("related_issue_keys")
                or []
            ),
        }

    def _snapshot_worker_scope(
        self,
        state: AgentState,
        *,
        decision_context: Dict[str, Any],
        snapshot_dict: Dict[str, Any],
    ) -> Dict[str, Any]:
        pending = state.get("pending_action") or {}
        chosen_action = str(
            decision_context.get("chosen_action")
            or state.get("next_action")
            or ""
        )
        slice_task = state.get("slice_task") or {}
        slice_scope = {
            "task_tag": state.get("slice_task_tag") or "",
            "phase": slice_task.get("phase") or pending.get("phase") or "",
            "success_criteria": slice_task.get("success_criteria") or pending.get("success_criteria") or "",
            "target_slice_ids": [
                str(s.get("slice_id"))
                for s in (slice_task.get("target_slices") or [])
                if isinstance(s, dict) and s.get("slice_id")
            ][:8],
            "focus_hyp_ids": [
                str((h.get("hyp_id") if isinstance(h, dict) else "") or "")
                for h in (slice_task.get("focus_hypotheses") or [])
                if isinstance(h, dict) and h.get("hyp_id")
            ][:8],
            "missing_cue_types": [str(x) for x in (slice_task.get("missing_cue_types") or []) if x][:8],
            "related_issue_ids": [str(x) for x in (slice_task.get("related_issue_ids") or []) if x][:8],
            "result": {
                "slice_analyses_count": len(state.get("slice_analyses") or []),
                "slice_clues_count": len(state.get("slice_clues") or []),
                "grounding_query_count": len(self._collect_grounding_queries(state)),
            },
        }

        geo_scope = {
            "phase": "",
            "success_criteria": "",
            "target_hyp_ids": [],
            "parent_hyp_id": "",
            "candidate_ids": [],
            "evidence_bundle_ids": [],
            "entity_mentions_n": 0,
            "grounding_hints_n": 0,
        }
        if chosen_action == ACTION_GEO_SYNTHESIS or state.get("all_candidates"):
            try:
                execution_scope = self._build_geo_execution_scope(
                    state,
                    list(state.get("all_candidates", []) or []),
                    dict(state.get("evidence_pack", {}) or {}),
                )
            except Exception:
                execution_scope = {}
            scoped_evidence = execution_scope.get("evidence_pack") or {}
            geo_scope = {
                "phase": execution_scope.get("phase") or pending.get("phase") or "",
                "success_criteria": execution_scope.get("success_criteria") or pending.get("success_criteria") or "",
                "target_hyp_ids": [str(x) for x in (execution_scope.get("target_hyp_ids") or []) if x][:8],
                "parent_hyp_id": str(execution_scope.get("parent_hyp_id") or ""),
                "candidate_ids": [
                    str(c.get("id"))
                    for c in (execution_scope.get("candidates") or [])
                    if isinstance(c, dict) and c.get("id")
                ][:8],
                "evidence_bundle_ids": sorted((scoped_evidence.get("per_bundle") or {}).keys())[:8],
                "entity_mentions_n": len(scoped_evidence.get("entity_mentions") or []),
                "grounding_hints_n": len(scoped_evidence.get("grounding_hints") or []),
            }

        critic_scope = {
            "phase": "",
            "success_criteria": "",
            "batch_order": [],
            "jobs_count": 0,
            "stop_after_progress": False,
            "issues_count": 0,
            "pairs_examined": 0,
            "effective_progress": None,
        }
        if chosen_action == ACTION_ASK_CRITIC:
            issues = list((snapshot_dict or {}).get("open_issues") or [])
            try:
                critic_plan = self._build_critic_batch_plan(
                    state,
                    issues,
                    max_pairs=_int_env("OSINT_CRITIC_MAX_PAIRS", 8),
                )
            except Exception:
                critic_plan = {}
            critic_finish = next(
                (
                    entry.get("payload") or {}
                    for entry in reversed(self._graph_audit_log)
                    if isinstance(entry, dict)
                    and entry.get("event") == "critic_finish"
                    and int((entry.get("payload") or {}).get("round", -1) or -1)
                    == int(state.get("graph_round", 0) or 0)
                ),
                {},
            )
            critic_scope = {
                "phase": critic_plan.get("phase") or pending.get("phase") or "",
                "success_criteria": critic_plan.get("success_criteria") or pending.get("success_criteria") or "",
                "batch_order": list(critic_plan.get("batch_order") or []),
                "jobs_count": len(critic_plan.get("jobs") or []),
                "stop_after_progress": bool(critic_plan.get("stop_after_progress")),
                "issues_count": len(critic_plan.get("scoped_issues") or issues),
                "pairs_examined": int(critic_finish.get("pairs_examined", 0) or 0),
                "effective_progress": critic_finish.get("effective_progress"),
            }

        return {
            "slice": slice_scope,
            "geo": geo_scope,
            "critic": critic_scope,
        }

    async def _supervisor_node(self, state: AgentState) -> AgentState:
        """Supervisor node helper."""
        state["graph_round"] = int(state.get("graph_round", 0) or 0) + 1  # type: ignore[index]

        csg = self._csg
        csg.current_round = int(state.get("graph_round", 0) or 0)
        self._write_ops(ops_from_state(state), origin=f"reconcile_r{csg.current_round}")
        self._coord.csg = csg
        snap = self._coord.analyze_round()
        self._append_graph_audit(
            "supervisor_analysis",
            {
                "round": int(state["graph_round"]),
                "csg_stats": csg.stats(),
                "ranking_top": snap.ranking[:5],
                "open_issues": snap.open_issues,
                "should_stop": snap.should_stop,
                "pending_action": (
                    self._coord.pending_action.to_dict()
                    if self._coord.pending_action
                    else None
                ),
            },
        )

        self._last_csg_dict = csg.to_dict()
        self._last_graph_snapshot = snap.to_dict()
        state["graph_snapshot"] = self._last_graph_snapshot  # type: ignore[index]
        state["pending_action"] = (
            self._coord.pending_action.to_dict()
            if self._coord.pending_action
            else None
        )  # type: ignore[index]

        decision, source = await self._decide_next(state, csg, snap)
        state["next_action"] = decision.action  # type: ignore[index]
        state["last_supervisor_decision"] = decision.to_dict()  # type: ignore[index]

        self._decision_log.append(
            {
                "round": state["graph_round"],
                "decided_by": source,             # "llm" | "fallback" | "guard"
                "csg_stats": csg.stats(),
                "ranking_top": snap.ranking[:3],
                "open_issues": len(snap.open_issues),
                "should_stop": snap.should_stop,
                "decision": decision.to_dict(),
            }
        )
        self._append_graph_audit(
            "supervisor_decision",
            {
                "round": int(state["graph_round"]),
                "source": source,
                "decision": decision.to_dict(),
                "open_issues_count": len(snap.open_issues),
                "ranking_top": snap.ranking[:5],
            },
        )
        self.logger.info(
            f"[Supervisor] round={state['graph_round']} by={source} "
            f"top={snap.ranking[:1]} issues={len(snap.open_issues)} "
            f"-> action={decision.action} ({decision.rationale})"
        )
        return state

    @staticmethod
    def _viz_node_from_csg(node: Dict[str, Any]) -> Dict[str, Any]:
        ntype = node.get("ntype", "Unknown")
        status = node.get("status") or (
            "ACTIVE" if ntype != NodeType.HYPOTHESIS else WEAKENED
        )
        if ntype == NodeType.HYPOTHESIS:
            status = normalize_hypothesis_status(status, WEAKENED)
        out: Dict[str, Any] = {
            "id": node.get("id"),
            "type": ntype,
            "label": node.get("id"),
            "status": status,
            "is_dominated": bool(node.get("is_dominated", False)),
            "metadata": {},
        }
        metadata = out["metadata"]
        for key in (
            "keyword",
            "geo_path",
            "semantics",
            "cue_type",
            "obs_layer",
            "obs_stage",
            "source_slice_id",
            "support_count",
            "refute_count",
            "parent_hyp_id",
            "dominated_by",
        ):
            if key in node and node.get(key) is not None:
                metadata[key] = node.get(key)
        if ntype == NodeType.HYPOTHESIS:
            metadata["is_dominated"] = bool(node.get("is_dominated", False))
        if "obs_layer" not in metadata and node.get("obs_kind") is not None:
            metadata["obs_layer"] = node.get("obs_kind")
        if ntype == NodeType.OBSERVATION:
            kind, kind_detail = LangChainSupervisorCoordinator._observation_kind_fields(node)
            if kind:
                ordered_metadata = {"kind": kind}
                if kind_detail:
                    ordered_metadata["kind_detail"] = kind_detail
                for key, value in metadata.items():
                    if key not in ordered_metadata:
                        ordered_metadata[key] = value
                out["metadata"] = ordered_metadata
                metadata = out["metadata"]

        if ntype == NodeType.SLICE and node.get("keyword"):
            out["description"] = f"keyword='{node.get('keyword')}'"
        elif ntype == NodeType.OBSERVATION:
            out["description"] = LangChainSupervisorCoordinator._observation_description(node)
        elif ntype == NodeType.HYPOTHESIS:
            geo_path = node.get("geo_path") or []
            if geo_path:
                out["description"] = f"geo_path={geo_path}, status='{status}'"
        return out

    @staticmethod
    def _observation_kind_fields(node: Dict[str, Any]) -> tuple[str, Optional[str]]:
        content = node.get("content") or {}
        obs_layer = normalize_obs_layer(
            node.get("obs_layer") or content.get("obs_layer") or node.get("obs_kind")
        )
        obs_stage = normalize_obs_stage(
            node.get("obs_stage") or content.get("obs_stage"),
            obs_layer=obs_layer,
        )
        kind, raw_kind = normalize_content_kind(
            content.get("kind"),
            obs_stage=obs_stage,
            obs_layer=obs_layer,
        )
        kind_detail = content.get("kind_detail")
        if not kind_detail and raw_kind and raw_kind != kind:
            kind_detail = raw_kind
        if kind_detail and str(kind_detail).strip() == kind:
            kind_detail = None
        return kind, kind_detail

    @staticmethod
    def _observation_description(node: Dict[str, Any]) -> str:
        kind, kind_detail = LangChainSupervisorCoordinator._observation_kind_fields(node)
        semantics = str(node.get("semantics") or "").strip()
        parts: List[str] = []
        if kind:
            kind_part = f"kind='{kind}'"
            if kind_detail:
                kind_part += f" ({kind_detail})"
            parts.append(kind_part)
        if semantics:
            parts.append(f"semantics='{semantics}'")
        return ", ".join(parts) if parts else "Observation"

    @staticmethod
    def _viz_edge_from_csg(edge: Dict[str, Any]) -> Dict[str, Any]:
        source = edge.get("source")
        target = edge.get("target")
        edge_type = edge.get("etype", "Unknown")
        out: Dict[str, Any] = {
            "source": source,
            "target": target,
            "type": edge_type,
            "active": edge.get("active", True),
        }
        if edge.get("reasoning"):
            out["reasoning"] = edge.get("reasoning")
        if edge.get("dominance_type") is not None:
            out["dominance_type"] = edge.get("dominance_type")
        if edge.get("induced_by_obs") is not None:
            out["induced_by_obs"] = edge.get("induced_by_obs")
        return out

    @staticmethod
    def _common_prefix_len(a: List[str], b: List[str]) -> int:
        n = 0
        for x, y in zip(a, b):
            if str(x).strip().lower() != str(y).strip().lower():
                break
            n += 1
        return n

    def _attach_parent_hypotheses(
        self,
        refined_candidates: List[Dict[str, Any]],
        parent_candidates: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Attach parent_hyp_id only; child evidence must be explicit, not inherited."""
        if not refined_candidates or not parent_candidates:
            return refined_candidates

        parent_by_id: Dict[str, Dict[str, Any]] = {}
        parent_paths: Dict[str, List[str]] = {}
        for cand in parent_candidates:
            if not isinstance(cand, dict):
                continue
            cid = str(cand.get("id") or "").strip()
            if not cid:
                continue
            parent_by_id[cid] = cand
            parent_paths[cid] = geo_path_from_location(cand.get("location") or {})

        for refined in refined_candidates:
            if not isinstance(refined, dict):
                continue
            if refined.get("parent_hyp_id") or refined.get("parent_id"):
                continue

            explicit_ids: List[str] = []
            for key in ("parent_hyp_id", "parent_id", "source_candidate_id", "source_id", "source"):
                val = refined.get(key)
                if isinstance(val, str) and val.strip():
                    explicit_ids.append(val.strip())
            for key in ("sources", "parent_candidates", "source_candidate_ids"):
                vals = refined.get(key)
                if isinstance(vals, list):
                    explicit_ids.extend(str(v).strip() for v in vals if str(v).strip())

            chosen_parent: Optional[str] = next((cid for cid in explicit_ids if cid in parent_by_id), None)
            if not chosen_parent:
                rpath = geo_path_from_location(refined.get("location") or {})
                best_parent = None
                best_score = -1
                for cid, ppath in parent_paths.items():
                    score = self._common_prefix_len(ppath, rpath)
                    # Prefer true ancestry; otherwise require at least coarse overlap.
                    if ppath and rpath[: len(ppath)] == ppath:
                        score += 100
                    if score > best_score and score > 0 and cid != refined.get("id"):
                        best_parent = cid
                        best_score = score
                chosen_parent = best_parent

            if chosen_parent:
                refined["parent_hyp_id"] = chosen_parent

        return refined_candidates

    @staticmethod
    def _normalize_candidate_evidence_entry(ev: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not isinstance(ev, dict):
            return None
        segment_id = str(ev.get("segment_id") or "").strip()
        observation = str(
            ev.get("observation")
            or ev.get("semantics")
            or ev.get("text")
            or ev.get("raw")
            or ""
        ).strip()
        evidence_type = str(
            ev.get("evidence_type")
            or ev.get("cue_type")
            or ev.get("dimension")
            or "other"
        ).strip()
        if not segment_id or not observation:
            return None
        normalized = dict(ev)
        normalized["segment_id"] = segment_id
        normalized["observation"] = observation
        normalized["evidence_type"] = evidence_type or "other"
        return normalized

    @staticmethod
    def _candidate_evidence_key(ev: Dict[str, Any]) -> tuple[str, str, str]:
        return (
            str(ev.get("segment_id") or "").strip(),
            str(ev.get("observation") or "").strip(),
            str(ev.get("evidence_type") or ev.get("cue_type") or "").strip().lower(),
        )

    @classmethod
    def _is_real_slice_clue_entry(cls, clue_entry: Dict[str, Any]) -> bool:
        if not isinstance(clue_entry, dict):
            return False
        segment_id = str(clue_entry.get("segment_id") or "").strip()
        return bool(segment_id)

    @classmethod
    def _slice_clue_entry_key(cls, clue_entry: Dict[str, Any]) -> str:
        if not isinstance(clue_entry, dict):
            return ""
        segment_id = str(clue_entry.get("segment_id") or "").strip()
        if segment_id:
            return segment_id
        entry_id = str(clue_entry.get("entry_id") or "").strip()
        if entry_id:
            return entry_id
        clue_origin = str(clue_entry.get("clue_origin") or "").strip()
        if clue_origin:
            return clue_origin
        source_segment_ids = [
            str(x).strip()
            for x in (clue_entry.get("source_segment_ids") or [])
            if str(x).strip()
        ]
        if source_segment_ids:
            return f"derived::{','.join(sorted(source_segment_ids))}"
        return ""

    @classmethod
    def _observation_pool_from_slice_clues(
        cls,
        slice_clues: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        pool: List[Dict[str, Any]] = []
        seen: set[tuple[str, str, str]] = set()
        for clue_entry in slice_clues or []:
            if not isinstance(clue_entry, dict):
                continue
            if not cls._is_real_slice_clue_entry(clue_entry):
                continue
            segment_id = str(clue_entry.get("segment_id") or "").strip()
            for clue in clue_entry.get("semantic_clues") or []:
                if not isinstance(clue, dict):
                    continue
                normalized = cls._normalize_candidate_evidence_entry(
                    {
                        "segment_id": segment_id,
                        "observation": clue.get("observation", ""),
                        "evidence_type": clue.get("dimension", "other"),
                        "strength": clue.get("strength", "weak"),
                        "reasoning": clue.get("reasoning", ""),
                        "source_tool": clue.get("source_tool") or "slice_analysis",
                    }
                )
                if not normalized:
                    continue
                key = cls._candidate_evidence_key(normalized)
                if key in seen:
                    continue
                seen.add(key)
                pool.append(normalized)
        return pool

    @classmethod
    def _candidate_has_obs_bound_evidence(cls, cand: Dict[str, Any]) -> bool:
        if not isinstance(cand, dict):
            return False
        for bucket in ("supporting_evidence", "contradicting_evidence"):
            for ev in cand.get(bucket) or []:
                if cls._normalize_candidate_evidence_entry(ev):
                    return True
        return False

    @classmethod
    def _candidate_list_has_obs_bound_evidence(cls, candidates: List[Dict[str, Any]]) -> bool:
        return any(cls._candidate_has_obs_bound_evidence(c) for c in (candidates or []) if isinstance(c, dict))

    @classmethod
    def _candidate_support_evidence_count(cls, cand: Dict[str, Any]) -> int:
        if not isinstance(cand, dict):
            return 0
        return sum(
            1
            for ev in (cand.get("supporting_evidence") or [])
            if cls._normalize_candidate_evidence_entry(ev)
        )

    @classmethod
    def _candidate_contradict_evidence_count(cls, cand: Dict[str, Any]) -> int:
        if not isinstance(cand, dict):
            return 0
        return sum(
            1
            for ev in (cand.get("contradicting_evidence") or [])
            if cls._normalize_candidate_evidence_entry(ev)
        )

    @classmethod
    def _is_refute_only_non_bootstrap_candidate(cls, cand: Dict[str, Any]) -> bool:
        if not isinstance(cand, dict):
            return False
        phase = str(cand.get("phase") or "").strip().lower()
        if phase == "bootstrap":
            return False
        return (
            cls._candidate_support_evidence_count(cand) == 0
            and cls._candidate_contradict_evidence_count(cand) > 0
        )

    def _drop_refute_only_non_bootstrap_candidates(
        self,
        candidates: List[Dict[str, Any]],
        *,
        context: str,
    ) -> List[Dict[str, Any]]:
        kept: List[Dict[str, Any]] = []
        dropped_ids: List[str] = []
        for cand in candidates or []:
            if not isinstance(cand, dict):
                continue
            if self._is_refute_only_non_bootstrap_candidate(cand):
                dropped_ids.append(str(cand.get("id") or "unknown"))
                continue
            kept.append(cand)
        if dropped_ids:
            self.logger.warning(
                f"[HypothesisBirth] {context}: dropped {len(dropped_ids)} refute-only non-bootstrap hypotheses: {', '.join(dropped_ids[:8])}"
            )
        return kept

    @classmethod
    def _sanitize_refined_candidates(
        cls,
        refined_candidates: List[Dict[str, Any]],
        parent_candidates: List[Dict[str, Any]],
        evidence_pack: Optional[Dict[str, Any]] = None,
        valid_segment_ids: Optional[set[str]] = None,
    ) -> List[Dict[str, Any]]:
        if not refined_candidates:
            return []

        require_real_slice = valid_segment_ids is not None
        allowed_segment_ids = {
            str(seg_id).strip()
            for seg_id in (valid_segment_ids or set())
            if str(seg_id).strip()
        }

        parent_by_id: Dict[str, Dict[str, Any]] = {}
        for cand in parent_candidates or []:
            if not isinstance(cand, dict):
                continue
            cid = str(cand.get("id") or "").strip()
            if cid:
                parent_by_id[cid] = cand

        def _source_ids_for_refined(refined: Dict[str, Any]) -> List[str]:
            ids: List[str] = []
            for key in ("parent_hyp_id", "source_candidate_id", "source_id", "source"):
                value = refined.get(key)
                if isinstance(value, (str, int)) and str(value).strip():
                    ids.append(str(value).strip())
            for key in ("derived_from", "sources", "source_candidate_ids", "parent_candidates"):
                values = refined.get(key)
                if isinstance(values, list):
                    ids.extend(str(v).strip() for v in values if str(v).strip())
            deduped: List[str] = []
            seen = set()
            for cid in ids:
                if cid in seen:
                    continue
                seen.add(cid)
                deduped.append(cid)
            return deduped

        def _real_slice_evidence(ev: Any) -> Optional[Dict[str, Any]]:
            normalized = cls._normalize_candidate_evidence_entry(ev)
            if not normalized:
                return None
            if not require_real_slice:
                return normalized
            segment_id = str(normalized.get("segment_id") or "").strip()
            if not segment_id or segment_id not in allowed_segment_ids:
                return None
            return normalized

        def _allowed_pool(source_ids: List[str], bucket: str) -> Dict[tuple[str, str, str], Dict[str, Any]]:
            pool: Dict[tuple[str, str, str], Dict[str, Any]] = {}
            for sid in source_ids:
                source = parent_by_id.get(sid) or {}
                for ev in source.get(bucket) or []:
                    normalized = _real_slice_evidence(ev)
                    if not normalized:
                        continue
                    pool.setdefault(cls._candidate_evidence_key(normalized), normalized)
            return pool

        global_pool: Dict[tuple[str, str, str], Dict[str, Any]] = {}
        for ev in (evidence_pack or {}).get("observation_pool") or []:
            normalized = _real_slice_evidence(ev)
            if not normalized:
                continue
            global_pool.setdefault(cls._candidate_evidence_key(normalized), normalized)

        def _resolve_text_refs(
            refs: List[Any],
            pool: Dict[tuple[str, str, str], Dict[str, Any]],
        ) -> List[Dict[str, Any]]:
            matched: List[Dict[str, Any]] = []
            seen = set()
            ref_texts = [str(x).strip().lower() for x in refs if str(x).strip()]
            if not ref_texts:
                return matched
            for ev in pool.values():
                obs_text = str(ev.get("observation") or "").strip().lower()
                if not obs_text:
                    continue
                if any(ref in obs_text or obs_text in ref for ref in ref_texts):
                    key = cls._candidate_evidence_key(ev)
                    if key in seen:
                        continue
                    seen.add(key)
                    matched.append(dict(ev))
            return matched

        sanitized: List[Dict[str, Any]] = []
        for refined in refined_candidates:
            if not isinstance(refined, dict):
                continue
            source_ids = _source_ids_for_refined(refined)
            if not source_ids and refined.get("parent_hyp_id"):
                source_ids = [str(refined.get("parent_hyp_id"))]

            support_pool = _allowed_pool(source_ids, "supporting_evidence")
            contradict_pool = _allowed_pool(source_ids, "contradicting_evidence")
            available_pool: Dict[tuple[str, str, str], Dict[str, Any]] = dict(global_pool)
            for key, value in support_pool.items():
                available_pool.setdefault(key, value)
            for key, value in contradict_pool.items():
                available_pool.setdefault(key, value)

            explicit_supports: List[Dict[str, Any]] = []
            for ev in refined.get("supporting_evidence") or []:
                normalized = _real_slice_evidence(ev)
                if not normalized:
                    continue
                key = cls._candidate_evidence_key(normalized)
                if key in available_pool:
                    explicit_supports.append(dict(available_pool[key]))

            if not explicit_supports:
                explicit_supports = _resolve_text_refs(
                    list(refined.get("winning_evidence") or []),
                    available_pool,
                )

            explicit_contradicts: List[Dict[str, Any]] = []
            for ev in refined.get("contradicting_evidence") or []:
                normalized = _real_slice_evidence(ev)
                if not normalized:
                    continue
                key = cls._candidate_evidence_key(normalized)
                if key in available_pool:
                    explicit_contradicts.append(dict(available_pool[key]))

            if not explicit_supports:
                continue

            cleaned = dict(refined)
            cleaned["supporting_evidence"] = explicit_supports
            cleaned["contradicting_evidence"] = explicit_contradicts
            sanitized.append(cleaned)
        return sanitized

    def build_evolution_log(self, results: Dict[str, Any]) -> Dict[str, Any]:
        if (
            self.evidential_state_mode
            in CHRONOLOGICAL_EVIDENTIAL_STATE_MODES
        ):
            return self._build_chronological_evolution_log(results)
        hierarchy_ledger = list(
            ((results.get("results") or {}).get("hierarchical_commitment_ledger") or [])
        )
        hierarchy_by_round: Dict[int, List[Dict[str, Any]]] = {}
        for event in hierarchy_ledger:
            if not isinstance(event, dict):
                continue
            hierarchy_by_round.setdefault(
                int(event.get("round", 0) or 0), []
            ).append(event)
        audit_by_round: Dict[int, Dict[str, Any]] = {}
        for entry in self._graph_audit_log:
            if not isinstance(entry, dict):
                continue
            event = str(entry.get("event") or "")
            payload = entry.get("payload") or {}
            try:
                round_no = int(payload.get("round"))
            except (TypeError, ValueError):
                continue
            slot = audit_by_round.setdefault(round_no, {})
            if event == "round_snapshot":
                slot["round_snapshot"] = payload
            elif event == "slice_dispatch":
                slot["slice_dispatch"] = payload
            elif event == "slice_result":
                slot["slice_result"] = payload
            elif event == "critic_start":
                slot["critic_start"] = payload
            elif event == "critic_finish":
                slot["critic_finish"] = payload
            elif event == "geo_synthesis_output":
                slot["geo_synthesis_output"] = payload

        rounds: List[Dict[str, Any]] = []
        for item in self._snapshot_log:
            csg_dict = item.get("csg") or {}
            snapshot = item.get("snapshot") or {}
            round_no = item.get("round", len(rounds) + 1)
            try:
                normalized_round_no = int(round_no or 0)
            except (TypeError, ValueError):
                normalized_round_no = len(rounds) + 1
            effective_events = [
                event
                for event in hierarchy_ledger
                if int(event.get("round", 0) or 0) <= normalized_round_no
            ]
            effective_events.sort(key=lambda event: int(event.get("seq", 0) or 0))
            frontier_id: Optional[str] = None
            for event in effective_events:
                event_type = str(event.get("event_type") or "")
                if event_type == "commit":
                    frontier_id = str(event.get("frontier_id") or "") or frontier_id
                elif event_type in {"advance", "backtrack"}:
                    frontier_id = str(event.get("to_frontier_id") or "") or frontier_id

            csg_nodes_by_id = {
                str(node.get("id")): node
                for node in (csg_dict.get("nodes") or [])
                if isinstance(node, dict) and node.get("id")
            }
            committed_path_ids: List[str] = []
            cursor = frontier_id
            seen_path_ids: set[str] = set()
            while cursor and cursor not in seen_path_ids and cursor in csg_nodes_by_id:
                seen_path_ids.add(cursor)
                committed_path_ids.append(cursor)
                cursor = str(
                    csg_nodes_by_id[cursor].get("parent_hyp_id") or ""
                )
            committed_path_ids.reverse()

            raw_ranking = list(snapshot.get("ranking") or [])
            raw_champion_id = ""
            if raw_ranking:
                first_ranked = raw_ranking[0]
                if isinstance(first_ranked, dict):
                    raw_champion_id = str(
                        first_ranked.get("hyp_id")
                        or first_ranked.get("id")
                        or ""
                    )
                else:
                    raw_champion_id = str(first_ranked or "")
            round_hierarchy_events = hierarchy_by_round.get(normalized_round_no, [])
            late_refute_ids = sorted(
                {
                    str(event.get("observation_id"))
                    for event in round_hierarchy_events
                    if event.get("event_type") == "late_refute"
                    and event.get("observation_id")
                }
            )
            blocked_target_ids = sorted(
                {
                    str(target_id)
                    for event in round_hierarchy_events
                    if event.get("event_type") == "blocked_backtrack"
                    for target_id in (event.get("outside_target_ids") or [])
                    if target_id
                }
            )
            overlay = audit_by_round.get(int(round_no) if round_no is not None else -1, {})
            round_snapshot_payload = overlay.get("round_snapshot") or {}
            decision_context = item.get("decision_context") or round_snapshot_payload.get("decision_context") or {
                "legal_actions": list(item.get("legal_actions") or []),
                "preferred_actions": list(item.get("preferred_actions") or []),
                "chosen_action": item.get("chosen_action") or item.get("agent_action") or "unknown",
                "chosen_by": item.get("chosen_by") or "unknown",
                "agenda_phase": "",
                "success_criteria": "",
                "primary_issue_key": "",
                "related_issue_keys": [],
            }
            worker_scope = item.get("worker_scope") or round_snapshot_payload.get("worker_scope") or {}

            if not worker_scope:
                slice_dispatch = overlay.get("slice_dispatch") or {}
                slice_task = slice_dispatch.get("task") or {}
                slice_result = overlay.get("slice_result") or {}
                geo_output = overlay.get("geo_synthesis_output") or {}
                geo_scope = geo_output.get("execution_scope") or {}
                critic_start = overlay.get("critic_start") or {}
                critic_finish = overlay.get("critic_finish") or {}
                critic_plan = critic_start.get("batch_plan") or critic_finish.get("batch_plan") or {}
                worker_scope = {
                    "slice": {
                        "task_tag": slice_dispatch.get("task_tag") or "",
                        "phase": slice_task.get("phase") or "",
                        "success_criteria": slice_task.get("success_criteria") or "",
                        "target_slice_ids": [
                            str(s.get("slice_id"))
                            for s in (slice_task.get("target_slices") or [])
                            if isinstance(s, dict) and s.get("slice_id")
                        ][:8],
                        "focus_hyp_ids": [
                            str(h.get("hyp_id"))
                            for h in (slice_task.get("focus_hypotheses") or [])
                            if isinstance(h, dict) and h.get("hyp_id")
                        ][:8],
                        "missing_cue_types": [str(x) for x in (slice_task.get("missing_cue_types") or []) if x][:8],
                        "related_issue_ids": [str(x) for x in (slice_task.get("related_issue_ids") or []) if x][:8],
                        "result": slice_result,
                    },
                    "geo": {
                        "phase": geo_scope.get("phase") or "",
                        "success_criteria": geo_scope.get("success_criteria") or "",
                        "target_hyp_ids": [
                            str(x) for x in (
                                geo_scope.get("target_hyp_ids")
                                or geo_output.get("requested_target_hyp_ids")
                                or []
                            ) if x
                        ][:8],
                        "parent_hyp_id": str(
                            geo_scope.get("parent_hyp_id")
                            or geo_output.get("requested_parent_hyp_id")
                            or ""
                        ),
                        "candidate_ids": [
                            str(c.get("id"))
                            for c in (
                                geo_scope.get("candidates")
                                or geo_output.get("input_candidates")
                                or []
                            )
                            if isinstance(c, dict) and c.get("id")
                        ][:8],
                        "evidence_bundle_ids": sorted(((geo_scope.get("evidence_pack") or {}).get("per_bundle") or {}).keys())[:8],
                        "entity_mentions_n": len((geo_scope.get("evidence_pack") or {}).get("entity_mentions") or []),
                        "grounding_hints_n": len((geo_scope.get("evidence_pack") or {}).get("grounding_hints") or []),
                    },
                    "critic": {
                        "phase": critic_plan.get("phase") or "",
                        "success_criteria": critic_plan.get("success_criteria") or "",
                        "batch_order": list(critic_plan.get("batch_order") or []),
                        "jobs_count": len(critic_plan.get("jobs") or []) if critic_plan.get("jobs") else int((critic_finish.get("batch_plan") or {}).get("jobs_count") or 0),
                        "stop_after_progress": bool(critic_plan.get("stop_after_progress")) if critic_plan else bool((critic_finish.get("batch_plan") or {}).get("stop_after_progress")),
                        "issues_count": len(critic_start.get("issues") or []),
                        "pairs_examined": int(critic_finish.get("pairs_examined", 0) or 0),
                        "effective_progress": critic_finish.get("effective_progress"),
                    },
                }

            rounds.append(
                {
                    "round_number": round_no,
                    "phase_name": item.get("phase_name") or f"Round {len(rounds) + 1}",
                    "agent_action": item.get("agent_action") or "unknown",
                    "rationale": item.get("rationale") or "",
                    "legal_actions": list(item.get("legal_actions") or []),
                    "preferred_actions": list(item.get("preferred_actions") or []),
                    "chosen_action": item.get("chosen_action")
                    or item.get("agent_action")
                    or "unknown",
                    "chosen_by": item.get("chosen_by") or "unknown",
                    "decision_context": decision_context,
                    "worker_scope": worker_scope,
                    "hierarchical_reasoning_mode": self.hierarchical_reasoning_mode,
                    "hierarchical_events": round_hierarchy_events,
                    "hierarchical_state": {
                        "frontier_id": frontier_id,
                        "committed_path_ids": committed_path_ids,
                        "unconstrained_champion_id": raw_champion_id,
                        "late_refute_observation_ids": late_refute_ids,
                        "blocked_backtrack_target_ids": blocked_target_ids,
                    },
                    "nodes": [
                        self._viz_node_from_csg(node)
                        for node in (csg_dict.get("nodes") or [])
                    ],
                    "edges": [
                        self._viz_edge_from_csg(edge)
                        for edge in (csg_dict.get("edges") or [])
                    ],
                    "open_issues": snapshot.get("open_issues") or [],
                    "synthesis_notes": (
                        "Supervisor decided next action: "
                        f"{item.get('chosen_action') or item.get('agent_action') or 'unknown'} "
                        f"(chosen_by={item.get('chosen_by') or 'unknown'}; "
                        f"legal={list(item.get('legal_actions') or [])}; "
                        f"preferred={list(item.get('preferred_actions') or [])})."
                    ),
                }
            )

        final_location = (results.get("results") or {}).get("final_location") or {}
        final_loc_obj = final_location.get("location") or {}
        final_gps_obj = final_location.get("gps") or {}

        return {
            "image_id": results.get("IMG_ID", "unknown"),
            "image_path": results.get("image_path", ""),
            "target_depth": 6,
            "hierarchical_reasoning_mode": self.hierarchical_reasoning_mode,
            "hierarchical_commitment_ledger": hierarchy_ledger,
            "rounds": rounds,
            "final_results": {
                "street": final_loc_obj.get("street"),
                "township": final_loc_obj.get("township"),
                "city": final_loc_obj.get("city"),
                "county": final_loc_obj.get("county"),
                "state": final_loc_obj.get("state"),
                "country": final_loc_obj.get("country"),
                "confidence": final_location.get("confidence"),
                "gps": {
                    "lat": final_gps_obj.get("lat"),
                    "lon": final_gps_obj.get("lon"),
                },
                "reasoning": (
                    final_location.get("reasoning")
                    or (final_location.get("reason") or {}).get("summary")
                    or ""
                ),
            },
        }

    def _build_chronological_evolution_log(
        self,
        results: Dict[str, Any],
    ) -> Dict[str, Any]:
        rounds: List[Dict[str, Any]] = []
        for item in self._context_snapshot_log:
            newest = item.get("newest_event") or {}
            rounds.append(
                {
                    "round_number": item.get("round", len(rounds) + 1),
                    "phase_name": item.get("phase_name") or f"Round {len(rounds) + 1}",
                    "agent_action": item.get("agent_action") or "unknown",
                    "rationale": item.get("rationale") or "",
                    "legal_actions": list(item.get("legal_actions") or []),
                    "preferred_actions": [],
                    "chosen_action": item.get("chosen_action") or "unknown",
                    "chosen_by": item.get("chosen_by") or "unknown",
                    "decision_context": {
                        "representation": self.evidential_state_mode,
                        "worker": item.get("worker") or "",
                        "context_stats": item.get("context_stats") or {},
                    },
                    "worker_scope": {
                        "worker": item.get("worker") or "",
                        "candidate_ids": item.get("candidate_ids") or [],
                        "newest_event": newest,
                    },
                    "nodes": [],
                    "edges": [],
                    "open_issues": [],
                    "chronological_event": newest,
                    "synthesis_notes": (
                        f"Chronological context appended event "
                        f"{newest.get('event_id') or 'none'} after "
                        f"{item.get('worker') or 'unknown'}; no CSG was constructed."
                    ),
                }
            )
        final_location = (results.get("results") or {}).get("final_location") or {}
        final_loc_obj = final_location.get("location") or {}
        final_gps_obj = final_location.get("gps") or {}
        return {
            "image_id": results.get("IMG_ID", "unknown"),
            "image_path": results.get("image_path", ""),
            "target_depth": 6,
            "evidential_state_mode": self.evidential_state_mode,
            "chronological_evidence_context": self._chronological_context.to_dict(),
            "rounds": rounds,
            "final_results": {
                "street": final_loc_obj.get("street"),
                "township": final_loc_obj.get("township"),
                "city": final_loc_obj.get("city"),
                "county": final_loc_obj.get("county"),
                "state": final_loc_obj.get("state"),
                "country": final_loc_obj.get("country"),
                "confidence": final_location.get("confidence"),
                "gps": {
                    "lat": final_gps_obj.get("lat"),
                    "lon": final_gps_obj.get("lon"),
                },
                "reasoning": (
                    final_location.get("reasoning")
                    or (final_location.get("reason") or {}).get("summary")
                    or ""
                ),
            },
        }

    def _route_decision(self, state: AgentState) -> str:
        action = state.get("next_action") or ACTION_FINALIZE
        if action in (
            ACTION_GEO_BOOTSTRAP,
            ACTION_GEO_SYNTHESIS,
            ACTION_ASK_SLICE,
            ACTION_ASK_CRITIC,
            ACTION_ACCEPT_AMBIGUITY,
            ACTION_ACCEPT_DEPTH_SHORTFALL,
            ACTION_FINALIZE,
        ):
            return action
        return ACTION_FINALIZE

    def _compose_chronological_slice_message(
        self,
        state: AgentState,
        tag: str,
    ) -> TaskMessage:
        """Build a Slice task directly from worker state, without graph reads."""
        pending = state.get("pending_action") or {}
        requested_slice_ids = {
            str(item) for item in (pending.get("slice_ids") or []) if item
        }
        target_slices: List[SliceCtx] = []
        for segment in state.get("segments") or []:
            if not isinstance(segment, dict):
                continue
            slice_id = _segment_slice_id(segment)
            if not slice_id:
                continue
            if requested_slice_ids and slice_id not in requested_slice_ids:
                continue
            target_slices.append(
                SliceCtx(
                    slice_id=slice_id,
                    bbox=list(segment.get("bbox") or []),
                    save_path=str(segment.get("save_path") or ""),
                    keyword=str(segment.get("keyword") or ""),
                    applied_tools=list(segment.get("applied_tools") or []),
                )
            )
        if not target_slices and requested_slice_ids:
            for segment in state.get("segments") or []:
                if not isinstance(segment, dict):
                    continue
                slice_id = _segment_slice_id(segment)
                if slice_id:
                    target_slices.append(
                        SliceCtx(
                            slice_id=slice_id,
                            bbox=list(segment.get("bbox") or []),
                            save_path=str(segment.get("save_path") or ""),
                            keyword=str(segment.get("keyword") or ""),
                            applied_tools=list(segment.get("applied_tools") or []),
                        )
                    )

        requested_hyp_ids = {
            str(item) for item in (pending.get("target_hyp_ids") or []) if item
        }
        focus_hypotheses: List[HypoCtx] = []
        for hyp in state.get("hypotheses") or []:
            if not isinstance(hyp, dict):
                continue
            hyp_id = str(hyp.get("id") or "")
            if not hyp_id or (requested_hyp_ids and hyp_id not in requested_hyp_ids):
                continue
            geo_path = list(hyp.get("geo_path") or [])
            if not geo_path:
                location = hyp.get("location") or {}
                geo_path = [
                    str(location.get(key))
                    for key in ("country", "state", "city", "county", "township", "street")
                    if location.get(key)
                ]
            focus_hypotheses.append(
                HypoCtx(
                    hyp_id=hyp_id,
                    geo_path=geo_path,
                    status=str(hyp.get("status") or ""),
                    support_count=len(hyp.get("supporting_evidence") or []),
                    refute_count=len(hyp.get("contradicting_evidence") or []),
                )
            )
        missing_cues = [
            str(item) for item in (pending.get("missing_cue_types") or []) if item
        ]
        success = str(pending.get("success_criteria") or "")
        goal = (
            "Extract independent visual observations and candidate-specific "
            "support/contradiction statements from the requested image views."
        )
        if missing_cues:
            goal += " Focus on: " + ", ".join(missing_cues[:6]) + "."
        if success:
            goal += " Success criteria: " + success
        return TaskMessage(
            task_id=f"{tag}_r{int(state.get('graph_round', 0) or 0)}",
            to="slice",
            intent=str(pending.get("intent") or goal),
            image_path=str(state.get("image_path") or ""),
            round=int(state.get("graph_round", 0) or 0),
            capability="execute",
            phase=str(pending.get("phase") or "collect_obs"),
            success_criteria=success,
            triggered_by=str(pending.get("triggered_by") or "chronological"),
            missing_cue_types=missing_cues,
            target_slices=target_slices,
            focus_hypotheses=focus_hypotheses,
            constraints={"max_tools": 3},
            input_mode=self._resolve_slice_input_mode(state, tag, None),
            prior_clues=[
                entry
                for entry in (state.get("slice_clues") or [])
                if isinstance(entry, dict)
            ],
            exploration_goal=goal,
        )

    async def _chronological_slice_worker_node(
        self,
        state: AgentState,
    ) -> AgentState:
        round_no = int(state.get("graph_round", 0) or 0)
        slice_events = int(
            (self._chronological_context.stats().get("events_by_type") or {}).get(
                "slice_analysis", 0
            )
            or 0
        )
        tag = "slice_refine" if slice_events else "slice"
        task = self._compose_chronological_slice_message(state, tag)
        state["slice_task"] = task.to_dict()
        state["slice_task_tag"] = tag
        before_analyses = len(state.get("slice_analyses") or [])
        before_clues = len(state.get("slice_clues") or [])
        before_facts = len(state.get("grounded_facts") or [])
        state = await self._slice_enhanced_node(state)
        analyses = list(state.get("slice_analyses") or [])[before_analyses:]
        clues = list(state.get("slice_clues") or [])[before_clues:]
        new_facts = list(state.get("grounded_facts") or [])[before_facts:]
        if getattr(self, "_ablation2_chronological_context", False):
            task_payload = task.to_dict()
            event_payload = {
                "task": {
                    "task_id": task_payload.get("task_id"),
                    "intent": task_payload.get("intent"),
                    "phase": task_payload.get("phase"),
                    "success_criteria": task_payload.get("success_criteria"),
                    "target_slice_ids": [
                        str(item.get("slice_id"))
                        for item in (task_payload.get("target_slices") or [])
                        if isinstance(item, dict) and item.get("slice_id")
                    ],
                    "target_hypothesis_ids": [
                        str(item.get("hyp_id"))
                        for item in (task_payload.get("focus_hypotheses") or [])
                        if isinstance(item, dict) and item.get("hyp_id")
                    ],
                    "missing_cue_types": list(
                        task_payload.get("missing_cue_types") or []
                    ),
                },
                "new_slice_analyses": analyses,
                "new_slice_clues": clues,
            }
        else:
            event_payload = {
                "task": task.to_dict(),
                "slice_analyses": analyses,
                "slice_clues": clues,
                "all_candidates": state.get("all_candidates") or [],
                "discovered_candidates": state.get("discovered_candidates") or [],
            }
        self._append_context_event(
            round_no=round_no,
            source="slice",
            event_type="slice_analysis",
            event_id=f"r{round_no}:slice_analysis",
            payload=event_payload,
        )
        if new_facts:
            self._append_context_event(
                round_no=round_no,
                source="map_grounding",
                event_type="grounded_facts",
                event_id=f"r{round_no}:grounded_facts",
                payload={"grounded_facts": new_facts},
            )
        completed = list(state.get("sv_completed") or [])
        if tag not in completed:
            completed.append(tag)
        state["sv_completed"] = completed
        return state

    async def _chronological_geo_worker_node(
        self,
        state: AgentState,
        *,
        action: str,
    ) -> AgentState:
        round_no = int(state.get("graph_round", 0) or 0)
        completed = list(state.get("sv_completed") or [])
        if action == "geo_bootstrap":
            state = await self._geo_node(state)
            event_type = "geo_bootstrap_result"
            marker = "geo_bootstrap"
            payload = (
                {
                    "candidate_proposals": state.get("hypotheses") or [],
                    "worker_notes": state.get("geo_bootstrap_meta") or {},
                }
                if getattr(self, "_ablation2_chronological_context", False)
                else {
                    "hypotheses": state.get("hypotheses") or [],
                    "region_bundles": state.get("region_bundles") or [],
                    "geo_bootstrap_meta": state.get("geo_bootstrap_meta") or {},
                }
            )
        else:
            before_candidates = {
                str(item.get("id") or item.get("hyp_id") or ""): json.dumps(
                    _json_safe(item), ensure_ascii=False, sort_keys=True
                )
                for item in (state.get("hypotheses") or state.get("all_candidates") or [])
                if isinstance(item, dict) and (item.get("id") or item.get("hyp_id"))
            }
            before_eliminated = {
                json.dumps(_json_safe(item), ensure_ascii=False, sort_keys=True)
                for item in (state.get("eliminated_candidates") or [])
                if isinstance(item, dict)
            }
            evidence_pack = dict(state.get("evidence_pack") or {})
            evidence_pack["critic_assessments"] = list(
                state.get("critic_assessments") or []
            )
            state["evidence_pack"] = evidence_pack
            self._prepare_geo_synthesis_state(state)
            try:
                state = await self._geo_synthesis_node(state)
            except Exception as exc:
                if is_context_overflow_error(exc):
                    self._chronological_context.context_overflow = True
                    raise ChronologicalContextOverflowError(
                        "Chronological Geo Synthesis input exceeded the provider "
                        f"context limit: {exc}"
                    ) from exc
                raise
            event_type = "geo_synthesis_result"
            marker = "geo_synthesis"
            if getattr(self, "_ablation2_chronological_context", False):
                candidate_updates = []
                for item in (state.get("hypotheses") or []):
                    if not isinstance(item, dict):
                        continue
                    item_id = str(item.get("id") or item.get("hyp_id") or "")
                    fingerprint = json.dumps(
                        _json_safe(item), ensure_ascii=False, sort_keys=True
                    )
                    if not item_id or before_candidates.get(item_id) != fingerprint:
                        candidate_updates.append(item)
                eliminated_updates = [
                    item
                    for item in (state.get("eliminated_candidates") or [])
                    if isinstance(item, dict)
                    and json.dumps(
                        _json_safe(item), ensure_ascii=False, sort_keys=True
                    )
                    not in before_eliminated
                ]
                payload = {
                    "candidate_updates": candidate_updates,
                    "candidate_assessment_updates": eliminated_updates,
                    "worker_notes": state.get("geo_synthesis_notes") or "",
                }
            else:
                payload = {
                    "hypotheses": state.get("hypotheses") or [],
                    "eliminated_candidates": state.get("eliminated_candidates") or [],
                    "geo_synthesis_notes": state.get("geo_synthesis_notes") or "",
                    "critic_assessments": state.get("critic_assessments") or [],
                }
        self._append_context_event(
            round_no=round_no,
            source=marker,
            event_type=event_type,
            event_id=f"r{round_no}:{event_type}",
            payload=payload,
        )
        if marker not in completed:
            completed.append(marker)
        state["sv_completed"] = completed
        return state

    async def _chronological_critic_worker_node(
        self,
        state: AgentState,
    ) -> AgentState:
        round_no = int(state.get("graph_round", 0) or 0)
        pending = state.get("pending_action") or {}
        candidates = [
            item
            for item in (state.get("hypotheses") or state.get("all_candidates") or [])
            if isinstance(item, dict)
        ]
        requested_ids = [
            str(item) for item in (pending.get("target_hyp_ids") or []) if item
        ]
        selected = (
            [item for item in candidates if str(item.get("id") or "") in requested_ids]
            if requested_ids
            else candidates[:4]
        )
        if getattr(self, "_ablation2_chronological_context", False):
            payload = {
                "round": round_no,
                "requested_pairs": pending.get("criticize_pairs") or [],
                "target_candidate_ids": [
                    str(item.get("id") or item.get("hyp_id"))
                    for item in selected
                    if item.get("id") or item.get("hyp_id")
                ],
                "chronological_context": self._chronological_context.render(),
            }
        else:
            payload = {
                "round": round_no,
                "requested_pairs": pending.get("criticize_pairs") or [],
                "candidates": selected,
                "evidence_pack": state.get("evidence_pack") or {},
                "chronological_context": self._chronological_context.render(),
            }
        messages = [
            SystemMessage(content=CHRONOLOGICAL_CRITIC_PROMPT),
            HumanMessage(
                content=(
                    "Return ONLY the required JSON object.\n\n"
                    + json.dumps(payload, ensure_ascii=False, indent=2)
                )
            ),
        ]
        assessment: Dict[str, Any]
        try:
            response = await ainvoke_with_retry(
                langchain_llm,
                messages,
                config=merge_with_graph_config(
                    {
                        "run_name": f"ChronologicalCritic-r{round_no}",
                        "tags": ["critic", "chronological_context", "ablation_2"],
                    }
                ),
                label=f"ChronologicalCritic-r{round_no}",
            )
            parsed = safe_json_loads_from_text(
                getattr(response, "content", str(response)),
                attempt_repair=True,
                label=f"ChronologicalCritic-r{round_no}",
            )
            if not isinstance(parsed, dict):
                raise ValueError("critic response is not a JSON object")
            verdict = str(parsed.get("verdict") or "inconclusive")
            if verdict not in {
                "prefer_a",
                "prefer_b",
                "inconclusive",
                "retract_evidence",
            }:
                verdict = "inconclusive"
            assessment = {
                "assessment_id": str(
                    parsed.get("assessment_id") or f"critic_r{round_no}_1"
                ),
                "target_candidate_ids": [
                    str(item)
                    for item in (parsed.get("target_candidate_ids") or requested_ids)
                    if item
                ],
                "target_evidence_ids": [
                    str(item)
                    for item in (parsed.get("target_evidence_ids") or [])
                    if item
                ],
                "verdict": verdict,
                "reasoning": str(parsed.get("reasoning") or "")[:1200],
            }
        except Exception as exc:
            if is_context_overflow_error(exc):
                self._chronological_context.context_overflow = True
                raise ChronologicalContextOverflowError(
                    "Chronological Critic input exceeded the provider context limit: "
                    f"{exc}"
                ) from exc
            assessment = {
                "assessment_id": f"critic_r{round_no}_error",
                "target_candidate_ids": requested_ids,
                "target_evidence_ids": [],
                "verdict": "inconclusive",
                "reasoning": f"Critic failed: {exc}",
            }
        assessments = list(state.get("critic_assessments") or [])
        assessments.append(assessment)
        state["critic_assessments"] = assessments
        evidence_pack = dict(state.get("evidence_pack") or {})
        evidence_pack["critic_assessments"] = assessments
        state["evidence_pack"] = evidence_pack
        self._append_context_event(
            round_no=round_no,
            source="critic",
            event_type="critic_assessment",
            event_id=f"r{round_no}:critic_assessment",
            payload=assessment,
        )
        completed = list(state.get("sv_completed") or [])
        if "critic" not in completed:
            completed.append("critic")
        state["sv_completed"] = completed
        return state

    async def _slice_worker_node(self, state: AgentState) -> AgentState:
        """Slice worker node helper."""
        completed = state.get("sv_completed", [])  # type: ignore[assignment]
        tag = "slice_refine" if "slice" in completed else "slice"
        self._log_stage_header(
            4 if tag == "slice_refine" else 3,
            "Targeted Slice Refinement" if tag == "slice_refine" else "Slice Evidence Analysis",
            "Collect clue-level evidence from image segments and attach support/refute edges.",
            round_no=int(state.get("graph_round", 0) or 0),
        )
        msg = self._compose_slice_message(state, tag)
        state["slice_task"] = msg.to_dict()  # type: ignore[index]
        state["slice_task_tag"] = tag  # type: ignore[index]
        target_ids = [s.slice_id for s in msg.target_slices]
        self.logger.info(
            f"[Supervisor->Slice] task={msg.task_id} tag={tag} intent='{msg.intent}' "
            f"target_slices={len(target_ids)} "
            f"({', '.join(target_ids[:5])}{'...' if len(target_ids) > 5 else ''}) "
            f"issues={len(msg.open_issues)}"
        )
        self._append_graph_audit(
            "slice_dispatch",
            {
                "round": int(state.get("graph_round", 0) or 0),
                "task_tag": tag,
                "task": msg.to_dict(),
            },
        )
        state = await self._slice_enhanced_node(state)
        # Slice worker does not re-project bootstrap ops (geo worker owns them);
        # see ops_from_state(include_bootstrap=False).
        self._write_ops(ops_from_state(state, include_bootstrap=False), origin=f"slice_r{state.get('graph_round', 0)}")
        self._coord.record_dispatch()
        completed.append(tag)
        state["sv_completed"] = completed  # type: ignore[index]
        self._append_graph_audit(
            "slice_result",
            {
                "round": int(state.get("graph_round", 0) or 0),
                "slice_analyses_count": len(state.get("slice_analyses") or []),
                "slice_clues_count": len(state.get("slice_clues") or []),
                "grounding_query_count": len(self._collect_grounding_queries(state)),
            },
        )
        self._record_round_snapshot(state)
        return state

    async def _geo_worker_node(self, state: AgentState) -> AgentState:
        """Geo worker node helper."""
        completed = list(state.get("sv_completed", []) or [])  # type: ignore[assignment]
        action = state.get("next_action")
        geo_action = ""

        if action == ACTION_GEO_SYNTHESIS:
            self._log_stage_header(
                4,
                "Geo Synthesis",
                "Merge slice evidence and refine region hypotheses toward city-level candidates.",
                round_no=int(state.get("graph_round", 0) or 0),
            )
            if not self._has_geo_synthesis_inputs(state):
                self.logger.warning(
                    "[Supervisor->Locator] geo_synthesis has no all_candidates/evidence_pack; falling back to geo_bootstrap"
                )
                state = await self._geo_node(state)
                geo_action = "geo_bootstrap"
                if "geo_bootstrap" not in completed:
                    completed.append("geo_bootstrap")
            else:
                self.logger.info(
                    "[Supervisor->Locator] geo_synthesis (refine to city candidates)"
                )
                self._append_graph_audit(
                    "geo_dispatch",
                    {
                        "round": int(state.get("graph_round", 0) or 0),
                        "action": "geo_synthesis",
                        "candidate_count": len(state.get("all_candidates") or []),
                        "evidence_pack_keys": list((state.get("evidence_pack") or {}).keys()),
                    },
                )
                self._prepare_geo_synthesis_state(state)
                state = await self._geo_synthesis_node(state)
                geo_action = "geo_synthesis"
                if "geo_synthesis" not in completed:
                    completed.append("geo_synthesis")
        elif self._should_run_geo_bootstrap(state, action):
            self._log_stage_header(
                2,
                "Geo bootstrap",
                "Generate coarse region hypotheses from the whole image.",
                round_no=int(state.get("graph_round", 0) or 0),
            )
            self.logger.info("[Supervisor->Locator] geo_bootstrap (generate coarse hypotheses)")
            self._append_graph_audit(
                "geo_dispatch",
                {
                    "round": int(state.get("graph_round", 0) or 0),
                    "action": "geo_bootstrap",
                },
            )
            state = await self._geo_node(state)
            geo_action = "geo_bootstrap"
            if "geo_bootstrap" not in completed:
                completed.append("geo_bootstrap")
        else:
            self._log_stage_header(
                4,
                "Geo Synthesis",
                "Refine non-fallback hypotheses using accumulated evidence.",
                round_no=int(state.get("graph_round", 0) or 0),
            )
            self.logger.info(
                "[Supervisor->Locator] geo_synthesis (implicit — non-fallback hypotheses)"
            )
            self._prepare_geo_synthesis_state(state)
            state = await self._geo_synthesis_node(state)
            geo_action = "geo_synthesis"
            if "geo_synthesis" not in completed:
                completed.append("geo_synthesis")
        self._write_ops(ops_from_state(state), origin=f"geo_r{state.get('graph_round', 0)}")
        self._coord.record_dispatch()
        state["sv_completed"] = completed  # type: ignore[index]
        self._append_graph_audit(
            "geo_result",
            {
                "round": int(state.get("graph_round", 0) or 0),
                "action": geo_action or ("geo_synthesis" if state.get("all_candidates") else "geo_bootstrap"),
                "hypotheses": state.get("hypotheses") or [],
                "all_candidates_count": len(state.get("all_candidates") or []),
                "eliminated_candidates": state.get("eliminated_candidates") or [],
            },
        )
        self._record_round_snapshot(state)
        return state

    def _geo_request_scope(self, state: AgentState) -> tuple[List[str], Optional[str]]:
        pending = state.get("pending_action") or {}
        decision = state.get("last_supervisor_decision") or {}
        target_hyp_ids = [
            str(h)
            for h in (
                pending.get("target_hyp_ids")
                or decision.get("target_hyp_ids")
                or []
            )
            if h
        ]
        parent_hyp_id = pending.get("parent_hyp_id") or decision.get("parent_hyp_id") or None
        if parent_hyp_id:
            parent_hyp_id = str(parent_hyp_id)
        return target_hyp_ids, parent_hyp_id

    @staticmethod
    def _merge_archived_candidate(
        previous: Dict[str, Any],
        candidate: Dict[str, Any],
    ) -> Dict[str, Any]:
        merged = copy.deepcopy(previous or {})
        for key, value in candidate.items():
            if value is None or value == "":
                continue
            if key in {"supporting_evidence", "contradicting_evidence"} and isinstance(value, list):
                existing = list(merged.get(key) or [])
                seen = {
                    json.dumps(item, ensure_ascii=False, sort_keys=True, default=str)
                    for item in existing
                }
                for item in value:
                    marker = json.dumps(item, ensure_ascii=False, sort_keys=True, default=str)
                    if marker not in seen:
                        existing.append(copy.deepcopy(item))
                        seen.add(marker)
                merged[key] = existing
            else:
                merged[key] = copy.deepcopy(value)
        return merged

    def _update_hypothesis_archive(self, state: AgentState) -> Dict[str, Dict[str, Any]]:
        """Update canonical snapshots without dropping historical candidate IDs."""
        archive = dict(state.get("hypothesis_archive") or {})
        round_no = int(state.get("graph_round", 0) or 0)
        candidates: List[Dict[str, Any]] = []
        for key in ("hypotheses", "all_candidates", "discovered_candidates"):
            candidates.extend(
                item
                for item in (state.get(key) or [])
                if isinstance(item, dict) and item.get("id")
            )
        for candidate in candidates:
            candidate_id = str(candidate.get("id") or "").strip()
            if not candidate_id:
                continue
            prior_entry = archive.get(candidate_id) or {}
            archive[candidate_id] = {
                "candidate": self._merge_archived_candidate(
                    prior_entry.get("candidate") or {},
                    candidate,
                ),
                "first_seen_round": int(
                    prior_entry.get("first_seen_round", round_no) or 0
                ),
                "last_seen_round": round_no,
            }
        state["hypothesis_archive"] = archive
        return archive

    @staticmethod
    def _archived_candidates_by_id(state: AgentState) -> Dict[str, Dict[str, Any]]:
        by_id: Dict[str, Dict[str, Any]] = {}
        for candidate_id, entry in (state.get("hypothesis_archive") or {}).items():
            if not isinstance(entry, dict):
                continue
            candidate = entry.get("candidate")
            if isinstance(candidate, dict):
                by_id[str(candidate_id)] = copy.deepcopy(candidate)
        return by_id

    def _select_geo_synthesis_candidates(
        self,
        state: AgentState,
        candidates: List[Dict[str, Any]],
    ) -> tuple[List[Dict[str, Any]], List[str], Optional[str]]:
        target_hyp_ids, parent_hyp_id = self._geo_request_scope(state)
        current_by_id = {
            str(c.get("id") or ""): c
            for c in candidates
            if isinstance(c, dict) and c.get("id")
        }
        by_id = self._archived_candidates_by_id(state)
        by_id.update(current_by_id)
        if not by_id:
            if target_hyp_ids or parent_hyp_id:
                raise ValueError(
                    "Geo Synthesis requested explicit targets, but the hypothesis archive is empty"
                )
            return candidates, target_hyp_ids, parent_hyp_id
        selected: List[Dict[str, Any]] = []
        seen = set()
        missing_targets: List[str] = []
        for hyp_id in target_hyp_ids:
            cand = by_id.get(str(hyp_id))
            if cand is not None and hyp_id not in seen:
                selected.append(cand)
                seen.add(hyp_id)
            elif cand is None:
                missing_targets.append(str(hyp_id))
        if missing_targets:
            raise ValueError(
                "Geo Synthesis target hypothesis ID(s) not found in current candidates "
                f"or archive: {missing_targets}"
            )
        if parent_hyp_id:
            parent = by_id.get(parent_hyp_id)
            if parent is None:
                raise ValueError(
                    "Geo Synthesis parent hypothesis ID not found in current candidates "
                    f"or archive: {parent_hyp_id}"
                )
            if parent_hyp_id not in seen:
                selected.append(parent)
                seen.add(parent_hyp_id)
            for cand in by_id.values():
                if not isinstance(cand, dict):
                    continue
                cand_parent = cand.get("parent_hyp_id") or cand.get("parent_id")
                if str(cand_parent or "") == parent_hyp_id:
                    cid = str(cand.get("id") or "")
                    if cid and cid not in seen:
                        selected.append(cand)
                        seen.add(cid)
        if selected:
            return selected, target_hyp_ids, parent_hyp_id
        return list(current_by_id.values()), target_hyp_ids, parent_hyp_id

    def _scope_critic_issues(
        self,
        issues: List[Dict[str, Any]],
        pending: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        requested_issue_key = str(pending.get("triggered_by") or "").strip()
        requested_related_issue_keys = {
            str(k) for k in (pending.get("related_issue_keys") or []) if k
        }
        requested_cycle_id = str(pending.get("cycle_id") or "").strip()
        requested_peer_key = str(pending.get("peer_key") or "").strip()
        requested_target_hyp_ids = [
            str(h) for h in (pending.get("target_hyp_ids") or []) if h
        ]
        requested_pairs = [
            (str(p[0]), str(p[1]))
            for p in (pending.get("criticize_pairs") or [])
            if isinstance(p, (list, tuple)) and len(p) >= 2 and p[0] and p[1]
        ]
        if not (
            requested_issue_key
            or requested_related_issue_keys
            or requested_cycle_id
            or requested_peer_key
            or requested_target_hyp_ids
            or requested_pairs
        ):
            return list(issues or [])
        scoped_issues: List[Dict[str, Any]] = []
        for issue in issues:
            kind = str(issue.get("kind") or issue.get("issue_type") or "").lower()
            issue_key = str(issue.get("key") or "")
            issue_cycle = str(issue.get("cycle_id") or issue_key)
            issue_peer = str(issue.get("peer_key") or "")
            issue_hyp_ids = [str(h) for h in (issue.get("hyp_ids") or []) if h]
            issue_hyp_id = str(issue.get("hyp_id") or "")
            if requested_issue_key and issue_key == requested_issue_key:
                scoped_issues.append(issue)
                continue
            if requested_related_issue_keys and issue_key in requested_related_issue_keys:
                scoped_issues.append(issue)
                continue
            if requested_cycle_id and kind == "cycle" and issue_cycle == requested_cycle_id:
                scoped_issues.append(issue)
                continue
            if requested_peer_key and issue_peer and issue_peer == requested_peer_key:
                scoped_issues.append(issue)
                continue
            if requested_target_hyp_ids and (
                issue_hyp_id in requested_target_hyp_ids
                or any(h in requested_target_hyp_ids for h in issue_hyp_ids)
            ):
                scoped_issues.append(issue)
                continue
            if requested_pairs and kind == "factual":
                refute_id = str(issue.get("refute_id") or issue.get("refute_obs_id") or "")
                support_ids = [str(s) for s in (issue.get("compare_support_ids") or issue.get("support_obs_ids") or []) if s]
                if any(pair[1] == refute_id and pair[0] in support_ids for pair in requested_pairs):
                    scoped_issues.append(issue)
                    continue
        return scoped_issues or list(issues or [])

    @staticmethod
    def _geo_name_variants(name: str) -> List[str]:
        raw = str(name or "").strip()
        if not raw:
            return []
        variants = {raw}
        suffixes = (
            "特别行政区",
            "维吾尔自治区",
            "壮族自治区",
            "回族自治区",
            "自治区",
            "自治州",
            "自治县",
            "地区",
            "盟",
            "省",
            "市",
            "区",
            "县",
        )
        trimmed = raw
        for suffix in suffixes:
            if trimmed.endswith(suffix) and len(trimmed) > len(suffix):
                trimmed = trimmed[: -len(suffix)].strip()
                break
        if trimmed:
            variants.add(trimmed)
        return sorted(v for v in variants if v)

    def _hypothesis_geo_terms(self, hyp_id: str) -> List[str]:
        hyp = self._csg.node(hyp_id)
        geo_path = hyp.get("geo_path") or []
        terms: List[str] = []
        seen: set[str] = set()
        for part in geo_path:
            for variant in self._geo_name_variants(str(part)):
                if variant not in seen:
                    seen.add(variant)
                    terms.append(variant)
        return terms

    def _observation_relation(self, obs_id: str, hyp_id: str) -> str:
        supports = set(self._csg.supports_of(hyp_id))
        refutes = set(self._csg.refutes_of(hyp_id))
        if obs_id in supports and obs_id in refutes:
            return "mixed"
        if obs_id in supports:
            return "support"
        if obs_id in refutes:
            return "refute"
        return "none"

    def _observation_discrimination_text(self, obs_id: str) -> str:
        obs = self._csg.node(obs_id)
        parts: List[str] = []
        for key in ("semantics", "reasoning"):
            value = obs.get(key)
            if value:
                parts.append(str(value))
        content = obs.get("content")
        if isinstance(content, dict):
            for key in (
                "text",
                "normalized_text",
                "value",
                "label",
                "name",
                "address",
                "query",
                "kind",
                "kind_detail",
            ):
                value = content.get(key)
                if value:
                    parts.append(str(value))
        elif isinstance(content, list):
            for item in content[:6]:
                if isinstance(item, dict):
                    for key in ("text", "name", "value", "label"):
                        value = item.get(key)
                        if value:
                            parts.append(str(value))
                elif item:
                    parts.append(str(item))
        elif content:
            parts.append(str(content))
        return "\n".join(parts)

    def _score_peer_tie_observation(
        self,
        obs_id: str,
        h1: str,
        h2: str,
    ) -> tuple[int, int, int]:
        obs = self._csg.node(obs_id)
        cue_type = str(obs.get("cue_type") or obs.get("evidence_type") or "").lower()
        rel1 = self._observation_relation(obs_id, h1)
        rel2 = self._observation_relation(obs_id, h2)
        text = self._observation_discrimination_text(obs_id).lower()

        terms1 = [term.lower() for term in self._hypothesis_geo_terms(h1)]
        terms2 = [term.lower() for term in self._hypothesis_geo_terms(h2)]
        hits1 = sum(1 for term in terms1 if term and term in text)
        hits2 = sum(1 for term in terms2 if term and term in text)
        has_geo_label = any(
            token in text
            for token in (
                " province",
                " city",
                " district",
                " county",
                " autonomous region",
                " prefecture",
                " delta",
                "省",
                "市",
                "区",
                "县",
                "自治区",
                "自治州",
                "特别行政区",
            )
        )
        semantics_text = str(obs.get("semantics") or "").strip()

        score = 0
        if rel1 != rel2:
            score += 4
        elif "none" in (rel1, rel2):
            score += 3
        else:
            score += 1

        if hits1 and not hits2:
            score += 4
        elif hits2 and not hits1:
            score += 4
        elif hits1 and hits2:
            score += 2
        if has_geo_label:
            score += 2

        if cue_type in {"license_plate", "text_sign", "road_sign", "map_search_result", "poi_anchor"}:
            score += 2
        elif cue_type in {"storefront", "place_name", "address", "landmark"}:
            score += 1

        if cue_type in {"region_scope", "bootstrap_meta", "climate", "other"} and not (hits1 or hits2):
            score -= 3
        if rel1 == rel2 and not (hits1 or hits2):
            score -= 2
        if not (hits1 or hits2) and not has_geo_label and len(semantics_text) <= 32:
            score -= 1

        asymmetry = int(rel1 != rel2 or "none" in (rel1, rel2))
        geo_hits = hits1 + hits2
        return score, geo_hits, asymmetry

    def _rank_peer_tie_observations(self, h1: str, h2: str) -> List[str]:
        obs_ids = sorted(
            set(self._csg.supports_of(h1))
            | set(self._csg.refutes_of(h1))
            | set(self._csg.supports_of(h2))
            | set(self._csg.refutes_of(h2))
        )
        ranked: List[tuple[int, int, int, str]] = []
        for obs_id in obs_ids:
            if self._csg.hyp_comparison_settled(h1, h2, obs_id):
                continue
            score, geo_hits, asymmetry = self._score_peer_tie_observation(obs_id, h1, h2)
            if score < 2:
                continue
            ranked.append((score, geo_hits, asymmetry, obs_id))
        ranked.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3]))
        per_pair_limit = _int_env("OSINT_PEER_TIE_OBS_PER_PAIR", 2)
        return [obs_id for _, _, _, obs_id in ranked[:per_pair_limit]]

    def _build_critic_batch_plan(
        self,
        state: AgentState,
        issues: List[Dict[str, Any]],
        *,
        max_pairs: int,
    ) -> Dict[str, Any]:
        pending = state.get("pending_action") or {}
        phase = str(pending.get("phase") or "").strip() or "compare"
        success_criteria = str(pending.get("success_criteria") or "").strip()
        requested_pairs = [
            (str(p[0]), str(p[1]))
            for p in (pending.get("criticize_pairs") or [])
            if isinstance(p, (list, tuple)) and len(p) >= 2 and p[0] and p[1]
        ]
        requested_target_hyp_ids = [
            str(h) for h in (pending.get("target_hyp_ids") or []) if h
        ]
        requested_cycle_id = str(pending.get("cycle_id") or "").strip()
        scoped_issues = self._scope_critic_issues(issues, pending)
        factual_jobs: List[Dict[str, Any]] = []
        cycle_jobs: List[Dict[str, Any]] = []
        peer_jobs: List[Dict[str, Any]] = []

        factual_groups: Dict[tuple[str, str], Dict[str, Any]] = {}
        peer_groups: Dict[str, Dict[str, Any]] = {}

        for issue in scoped_issues:
            kind = str(issue.get("kind") or issue.get("issue_type") or "").lower()
            if kind == "cycle":
                cycle_key = str(issue.get("cycle_id") or issue.get("key") or "")
                if requested_cycle_id and cycle_key != requested_cycle_id:
                    continue
                cycle_jobs.append({"kind": "cycle", "issue": issue})
                continue
            if kind == "factual":
                hyp_id = str(issue.get("hyp_id") or "")
                refute_id = str(issue.get("refute_id") or issue.get("refute_obs_id") or "")
                if not refute_id:
                    continue
                group_key = (hyp_id, refute_id)
                group = factual_groups.setdefault(
                    group_key,
                    {"kind": "factual", "hyp_id": hyp_id, "refute_id": refute_id, "issue_keys": [], "support_ids": []},
                )
                if issue.get("key"):
                    group["issue_keys"].append(str(issue.get("key")))
                support_ids = [str(s) for s in (issue.get("compare_support_ids") or []) if s]
                if requested_pairs:
                    support_ids = [
                        support_id
                        for support_id in support_ids
                        if any(pair[0] == support_id and pair[1] == refute_id for pair in requested_pairs)
                    ]
                for support_id in support_ids:
                    if support_id not in group["support_ids"]:
                        group["support_ids"].append(support_id)
                continue
            if kind == "peer_tie":
                peer_key = str(issue.get("peer_key") or issue.get("key") or "peer")
                group = peer_groups.setdefault(
                    peer_key,
                    {"kind": "peer_tie", "peer_key": peer_key, "issue_keys": [], "hyp_ids": []},
                )
                if issue.get("key"):
                    group["issue_keys"].append(str(issue.get("key")))
                for hyp_id in [str(h) for h in (issue.get("hyp_ids") or []) if h]:
                    if hyp_id not in group["hyp_ids"]:
                        group["hyp_ids"].append(hyp_id)

        for group in factual_groups.values():
            for support_id in group.get("support_ids") or []:
                factual_jobs.append(
                    {
                        "kind": "factual",
                        "hyp_id": group["hyp_id"],
                        "support_id": support_id,
                        "refute_id": group["refute_id"],
                        "issue_keys": list(group.get("issue_keys") or []),
                    }
                )

        for group in peer_groups.values():
            hyp_ids = [str(h) for h in (group.get("hyp_ids") or []) if h]
            if requested_target_hyp_ids:
                filtered_hyp_ids = [h for h in hyp_ids if h in requested_target_hyp_ids]
                if len(filtered_hyp_ids) >= 2:
                    hyp_ids = filtered_hyp_ids
            if len(hyp_ids) < 2:
                continue
            per_pair_jobs: List[List[Dict[str, Any]]] = []
            for i in range(len(hyp_ids)):
                for j in range(i + 1, len(hyp_ids)):
                    pair_jobs: List[Dict[str, Any]] = []
                    for obs_id in self._rank_peer_tie_observations(hyp_ids[i], hyp_ids[j]):
                        pair_jobs.append(
                            {
                                "kind": "peer_tie",
                                "peer_key": group["peer_key"],
                                "h1": hyp_ids[i],
                                "h2": hyp_ids[j],
                                "obs_id": obs_id,
                                "issue_keys": list(group.get("issue_keys") or []),
                            }
                        )
                    if pair_jobs:
                        per_pair_jobs.append(pair_jobs)
            max_pair_len = max((len(pair_jobs) for pair_jobs in per_pair_jobs), default=0)
            for idx in range(max_pair_len):
                for pair_jobs in per_pair_jobs:
                    if idx < len(pair_jobs):
                        peer_jobs.append(pair_jobs[idx])

        batch_order = ["factual", "cycle", "peer_tie"]
        if "tie" in success_criteria.lower() or phase == "compare":
            batch_order = ["peer_tie", "factual", "cycle"]
        elif "cycle" in success_criteria.lower():
            batch_order = ["cycle", "factual", "peer_tie"]
        elif "support" in success_criteria.lower() or "refute" in success_criteria.lower():
            batch_order = ["factual", "peer_tie", "cycle"]

        jobs_by_kind = {
            "factual": factual_jobs,
            "cycle": cycle_jobs,
            "peer_tie": peer_jobs,
        }
        jobs: List[Dict[str, Any]] = []
        for kind in batch_order:
            jobs.extend(jobs_by_kind.get(kind, []))
        stop_after_progress = phase in {"compare", "commit"} and bool(success_criteria)
        if peer_jobs and not factual_jobs and not cycle_jobs:
            stop_after_progress = False
        return {
            "phase": phase,
            "success_criteria": success_criteria,
            "scoped_issues": scoped_issues,
            "jobs": jobs,
            "batch_order": batch_order,
            "max_pairs": max_pairs,
            "stop_after_progress": stop_after_progress,
        }

    def _build_geo_execution_scope(
        self,
        state: AgentState,
        candidates: List[Dict[str, Any]],
        evidence_pack: Dict[str, Any],
    ) -> Dict[str, Any]:
        pending = state.get("pending_action") or {}
        target_hyp_ids, parent_hyp_id = self._geo_request_scope(state)
        snap = self._last_graph_snapshot or {}
        issue_map = {
            str(issue.get("key") or ""): issue
            for issue in (snap.get("open_issues") or [])
            if isinstance(issue, dict)
        }
        related_keys = [str(k) for k in (pending.get("related_issue_keys") or []) if k]
        for key in [str(pending.get("triggered_by") or "")] + related_keys:
            issue = issue_map.get(key)
            if not issue:
                continue
            for hyp_id in [str(issue.get("hyp_id") or "")] + [str(h) for h in (issue.get("hyp_ids") or []) if h]:
                if hyp_id and hyp_id not in target_hyp_ids:
                    target_hyp_ids.append(hyp_id)
        selected_candidates, target_hyp_ids, parent_hyp_id = self._select_geo_synthesis_candidates(
            {
                **state,
                "pending_action": {
                    **pending,
                    "target_hyp_ids": target_hyp_ids,
                    "parent_hyp_id": parent_hyp_id,
                },
            },
            candidates,
        )
        phase = str(pending.get("phase") or "").strip() or "ground_candidates"
        success_criteria = str(pending.get("success_criteria") or "").strip()
        selected_ids = {
            str(c.get("id") or "")
            for c in selected_candidates
            if isinstance(c, dict) and c.get("id")
        }
        scoped_evidence = dict(evidence_pack or {})
        per_bundle = scoped_evidence.get("per_bundle")
        if isinstance(per_bundle, dict) and selected_ids:
            scoped_evidence["per_bundle"] = {
                cid: blob
                for cid, blob in per_bundle.items()
                if str(cid) in selected_ids
            }
        if phase in {"ground_candidates", "compare"}:
            scoped_evidence["entity_mentions"] = list((scoped_evidence.get("entity_mentions") or [])[:12])
            scoped_evidence["grounding_hints"] = list((scoped_evidence.get("grounding_hints") or [])[:12])
            scoped_evidence["top_clues"] = list((scoped_evidence.get("top_clues") or [])[:8])
        return {
            "phase": phase,
            "success_criteria": success_criteria,
            "target_hyp_ids": target_hyp_ids,
            "parent_hyp_id": parent_hyp_id,
            "candidates": selected_candidates,
            "evidence_pack": scoped_evidence,
            "stop_after_refinement": phase in {"ground_candidates", "compare"} and bool(success_criteria),
        }

    def _build_slice_execution_plan(
        self,
        state: AgentState,
        hypotheses: List[Dict[str, Any]],
        *,
        tag: str,
        task: Optional[Dict[str, Any]],
        input_mode: str,
        segments_to_run: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        task = task or {}
        phase = str(task.get("phase") or "").strip() or ("collect_obs" if tag != "slice_refine" else "compare")
        success_criteria = str(task.get("success_criteria") or "").strip()
        missing_cues = [str(c) for c in (task.get("missing_cue_types") or []) if c]
        target_hyp_ids = [str(h) for h in (task.get("target_hyp_ids") or []) if h]
        related_issue_ids = [str(k) for k in (task.get("related_issue_ids") or []) if k]
        target_slice_ids = {
            s.get("slice_id")
            for s in (task.get("target_slices") or [])
            if isinstance(s, dict) and s.get("slice_id")
        }
        clue_map = {
            str(entry.get("segment_id") or ""): entry
            for entry in (state.get("slice_clues") or [])
            if isinstance(entry, dict)
        }

        def _score_segment(segment: Dict[str, Any]) -> int:
            sid = _segment_slice_id(segment) or ""
            score = 0
            if sid in target_slice_ids:
                score += 8
            clue_entry = clue_map.get(sid) or {}
            existing_obs = len(clue_entry.get("semantic_clues") or [])
            if existing_obs == 0:
                score += 5
            else:
                score -= min(existing_obs, 3)
            keyword = str(segment.get("keyword") or "").lower()
            if missing_cues:
                for cue in missing_cues:
                    cue_lower = cue.lower()
                    if cue_lower and cue_lower in keyword:
                        score += 4
            return score

        ordered_segments = sorted(
            list(segments_to_run or []),
            key=lambda seg: (-_score_segment(seg), str(_segment_slice_id(seg) or "")),
        )
        max_segments = len(ordered_segments)
        if phase == "compare":
            max_segments = min(max_segments, 2)
        elif phase == "ground_candidates":
            max_segments = min(max_segments, 2 if target_hyp_ids else 3)
        elif phase == "collect_obs":
            max_segments = min(max_segments, 3)
        return {
            "phase": phase,
            "success_criteria": success_criteria,
            "missing_cue_types": missing_cues,
            "target_hyp_ids": target_hyp_ids,
            "related_issue_ids": related_issue_ids,
            "input_mode": input_mode,
            "segments": ordered_segments[:max_segments],
            "run_clue_synthesis": phase == "collect_obs" and len(ordered_segments[:max_segments]) >= 2,
            "stop_after_groundable": phase in {"ground_candidates", "compare"} and bool(success_criteria),
        }

    def _slice_plan_success_met(
        self,
        plan: Dict[str, Any],
        clue_entries: List[Dict[str, Any]],
    ) -> bool:
        if not clue_entries:
            return False
        phase = str(plan.get("phase") or "")
        if phase not in {"ground_candidates", "compare"}:
            return False
        grounding_hints = sum(
            len(entry.get("grounding_hints") or [])
            for entry in clue_entries
            if isinstance(entry, dict)
        )
        entity_mentions = sum(
            len(entry.get("entity_mentions") or [])
            for entry in clue_entries
            if isinstance(entry, dict)
        )
        strong_clues = sum(
            1
            for entry in clue_entries
            if isinstance(entry, dict)
            for clue in (entry.get("semantic_clues") or [])
            if isinstance(clue, dict) and str(clue.get("strength") or "").lower() == "strong"
        )
        if phase == "ground_candidates":
            return grounding_hints >= 2 or entity_mentions >= 2
        return grounding_hints >= 1 and strong_clues >= 1

    async def _critic_worker_node(self, state: AgentState) -> AgentState:
        """Run critic jobs from a scoped batch plan instead of ad-hoc per-issue loops."""
        completed = state.get("sv_completed", [])  # type: ignore[assignment]
        snap = self._last_graph_snapshot or {}
        round_no = int(state.get("graph_round", 0) or 0)
        issues = list(snap.get("open_issues", []) or [])
        max_pairs = _int_env("OSINT_CRITIC_MAX_PAIRS", 8)
        batch_plan = self._build_critic_batch_plan(
            state,
            issues,
            max_pairs=max_pairs,
        )
        issues = list(batch_plan.get("scoped_issues") or issues)
        self._log_stage_header(
            4,
            "Conflict Resolution",
            f"Resolve competing evidence before final selection. open_issues={len(issues)}",
            round_no=round_no,
        )
        self.logger.info(f"[Supervisor->Critic] Processing {len(issues)} open issue(s) for evidence comparison and conflict resolution")
        edits_before = len(self._edit_log)
        self._append_graph_audit(
            "critic_start",
            {
                "round": round_no,
                "issues": issues,
                "batch_plan": batch_plan,
            },
        )

        examined = 0
        progress_made = False
        for job in (batch_plan.get("jobs") or []):
            if examined >= max_pairs:
                break
            kind = str(job.get("kind") or "").lower()
            op: Optional[GraphEditOp] = None
            if kind == "cycle":
                issue = job.get("issue") or {}
                if not isinstance(issue, dict):
                    continue
                op = await self._critic_resolve_cycle(issue, round_no)
            elif kind == "factual":
                support_id = str(job.get("support_id") or "")
                refute_id = str(job.get("refute_id") or "")
                hyp_id = str(job.get("hyp_id") or "")
                if not support_id or not refute_id or not hyp_id:
                    continue
                if self._csg.comparison_settled(support_id, refute_id):
                    continue
                op = await self._critic_compare(hyp_id, support_id, refute_id, round_no)
            elif kind == "peer_tie":
                h1 = str(job.get("h1") or "")
                h2 = str(job.get("h2") or "")
                obs_id = str(job.get("obs_id") or "")
                if not h1 or not h2 or not obs_id:
                    continue
                if self._csg.hyp_comparison_settled(h1, h2, obs_id):
                    continue
                op = await self._critic_compare_hypotheses(obs_id, h1, h2, round_no)
            else:
                continue

            examined += 1
            if op is not None:
                self._write_ops([op], origin=f"critic_r{round_no}")
                progress_made = True
            if batch_plan.get("stop_after_progress") and progress_made:
                break

        self._coord.record_dispatch()
        if "critic" not in completed:
            completed.append("critic")
        state["sv_completed"] = completed  # type: ignore[index]
        self._append_graph_audit(
            "critic_finish",
            {
                "round": round_no,
                "issues_count": len(issues),
                "pairs_examined": examined,
                "edits_added": len(self._edit_log) - edits_before,
                "effective_progress": progress_made,
                "batch_plan": {
                    "phase": batch_plan.get("phase"),
                    "success_criteria": batch_plan.get("success_criteria"),
                    "batch_order": batch_plan.get("batch_order"),
                    "jobs_count": len(batch_plan.get("jobs") or []),
                    "stop_after_progress": bool(batch_plan.get("stop_after_progress")),
                },
            },
        )
        self._record_round_snapshot(state)
        return state

    async def _critic_resolve_cycle(self, cycle_issue: Dict[str, Any], round_no: int) -> Optional[GraphEditOp]:
        """Examine a preference cycle and call LLM to decide which Dominates edge to break."""
        node_ids = cycle_issue.get("node_ids") or []
        edge_type = cycle_issue.get("edge_type") or "obs"
        node_type = cycle_issue.get("node_type") or "observation"
        
        # Collect nodes details
        cycle_nodes = []
        for nid in node_ids:
            node_data = self._csg.node(nid)
            if node_data:
                node_info = {"id": nid, **node_data}
                # Clean up private critical compared keys for cleaner prompts
                for k in list(node_info.keys()):
                    if k.startswith("_critic_compared") or k.startswith("hyp_compared_"):
                        node_info.pop(k, None)
                cycle_nodes.append(node_info)
                
        # Collect active dominates edges in the cycle
        edges_in_cycle = []
        for u in node_ids:
            for v in node_ids:
                if u == v:
                    continue
                if self._csg.g.has_edge(u, v):
                    for key, d in self._csg.g.get_edge_data(u, v).items():
                        if d.get("etype") == EdgeType.DOMINATES and self._csg.edge_is_computationally_present(d):
                            edges_in_cycle.append({
                                "source_id": u,
                                "target_id": v,
                                "reasoning": d.get("reasoning", ""),
                                "induced_by_obs": d.get("induced_by_obs"),
                            })
                            
        if not edges_in_cycle:
            return None
            
        payload = {
            "node_type": node_type,
            "cycle_nodes": cycle_nodes,
            "edges_in_cycle": edges_in_cycle,
        }
        
        # Import the prompt
        from osint_agents.template.CRITIC_CYCLE_RESOLUTION_MSG import CRITIC_CYCLE_RESOLUTION_MSG
        
        messages = [
            SystemMessage(content=CRITIC_CYCLE_RESOLUTION_MSG),
            HumanMessage(content="CYCLE DETAILS:\n" + json.dumps(payload, ensure_ascii=False, indent=2)),
        ]
        
        try:
            result = await ainvoke_with_retry(
                langchain_llm, messages, label=f"Critic-Cycle-r{round_no}"
            )
            text = (
                parse_agent_response(result)
                if isinstance(result, dict)
                else getattr(result, "content", str(result))
            )
            parsed = safe_json_loads_from_text(
                text,
                attempt_repair=True,
                label=f"Critic-Cycle-r{round_no}",
            )
        except Exception as e:
            self.logger.warning(f"[Critic] Cycle resolution LLM call failed: {e}")
            return None
            
        if not isinstance(parsed, dict):
            return None
            
        src = str(parsed.get("source_id") or "").strip()
        tgt = str(parsed.get("target_id") or "").strip()
        reasoning = str(parsed.get("reasoning") or "")[:300]
        
        # Verify the returned edge is indeed an active dominates edge in the cycle
        valid_edge = any(e["source_id"] == src and e["target_id"] == tgt for e in edges_in_cycle)
        if not valid_edge:
            self.logger.warning(f"[Critic] LLM returned invalid edge to break: {src} -> {tgt}")
            return None
            
        self.logger.info(f"[Critic] Decided to break cycle edge: {src} -> {tgt} (reason: {reasoning})")
        return DeactivateDominance(source_id=src, target_id=tgt, reason=f"Break cycle: {reasoning}")

    @classmethod
    def _parse_grounding_semantics(cls, semantics: str) -> Dict[str, Any]:
        text = str(semantics or "").strip()
        match = re.search(r"AMap resolved '([^']+)' to (.+?) \((.*)\)$", text)
        if not match:
            return {}
        return {
            "query_text": str(match.group(1) or "").strip(),
            "resolved_name": str(match.group(2) or "").strip(),
            "resolved_scope": str(match.group(3) or "").strip(),
        }

    @classmethod
    def _obs_grounding_meta(cls, obs: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        cue_type = str(obs.get("cue_type") or obs.get("evidence_type") or "").strip().lower()
        if cue_type != "poi_anchor":
            return None
        content = obs.get("content") if isinstance(obs.get("content"), dict) else {}
        parsed = cls._parse_grounding_semantics(str(obs.get("semantics") or ""))
        query_text = str(content.get("query_text") or parsed.get("query_text") or "").strip()
        resolved_name = str(content.get("resolved_name") or parsed.get("resolved_name") or "").strip()
        raw_count = int(content.get("raw_count") or 0)
        if not query_text and not resolved_name:
            return None
        specificity = cls._assess_grounding_specificity(
            query_text=query_text,
            resolved_name=resolved_name,
            raw_count=raw_count,
        )
        return {
            "query_text": query_text,
            "resolved_name": resolved_name,
            "raw_count": raw_count,
            "query_specificity": str(
                content.get("query_specificity") or specificity["query_specificity"]
            ),
            "query_specificity_score": int(
                content.get("query_specificity_score")
                or specificity["query_specificity_score"]
            ),
            "name_match_level": str(
                content.get("name_match_level") or specificity["name_match_level"]
            ),
            "contradiction_eligible": bool(
                content.get("contradiction_eligible")
                if "contradiction_eligible" in content
                else specificity["contradiction_eligible"]
            ),
        }

    def _grounded_refute_should_default_tie(
        self,
        support_obs: Dict[str, Any],
        refute_obs: Dict[str, Any],
    ) -> bool:
        refute_meta = self._obs_grounding_meta(refute_obs)
        if not refute_meta:
            return False
        if not refute_meta.get("contradiction_eligible"):
            return True
        support_meta = self._obs_grounding_meta(support_obs)
        if (
            support_meta
            and int(refute_meta.get("query_specificity_score") or 0)
            <= int(support_meta.get("query_specificity_score") or 0)
            and str(refute_meta.get("name_match_level") or "") != "exact"
        ):
            return True
        return False

    async def _critic_compare(self, hyp_id, support_id, refute_id, round_no):
        """Critic compare helper."""
        s = self._csg.node(support_id)
        r = self._csg.node(refute_id)
        h = self._csg.node(hyp_id)
        support_grounding = self._obs_grounding_meta(s)
        refute_grounding = self._obs_grounding_meta(r)
        payload = {
            "hypothesis": {"id": hyp_id, "geo_path": h.get("geo_path", [])},
            "support": {
                "observation_id": support_id,
                "cue_type": s.get("cue_type") or s.get("evidence_type"),
                "semantics": s.get("semantics"),
                "reasoning": s.get("reasoning"),
                "confidence_level": s.get("confidence_level"),
                "grounding_meta": support_grounding,
            },
            "refute": {
                "observation_id": refute_id,
                "cue_type": r.get("cue_type") or r.get("evidence_type"),
                "semantics": r.get("semantics"),
                "reasoning": r.get("reasoning"),
                "confidence_level": r.get("confidence_level"),
                "grounding_meta": refute_grounding,
            },
        }
        if self._grounded_refute_should_default_tie(s, r):
            self._csg.mark_compared(support_id, refute_id)
            self._append_graph_audit(
                "critic_compare_short_circuit",
                {
                    "round": round_no,
                    "hyp_id": hyp_id,
                    "support_id": support_id,
                    "refute_id": refute_id,
                    "reason": "ambiguous_nonexclusive_grounded_refute",
                    "payload": payload,
                },
            )
            return None
        messages = [
            SystemMessage(content=CRITIC_SYSTEM_MSG),
            HumanMessage(
                content=(
                    "Return ONLY one JSON object with keys `winner` and `reasoning`.\n"
                    "`winner` must be exactly one of: support, refute, tie.\n"
                    "A structured grounding result may strongly support one place without strongly refuting another.\n"
                    "If the refute grounding looks non-exclusive, short, generic, or plausibly incomplete, prefer tie.\n"
                    "Choose refute only when it is clearly more location-specific and exclusionary than the support.\n"
                    "No markdown, no headings, no extra text.\n\n"
                    "ISSUE:\n" + json.dumps(payload, ensure_ascii=False, indent=2)
                )
            ),
        ]
        try:
            result = await ainvoke_with_retry(
                langchain_llm, messages, label=f"Critic-r{round_no}"
            )
            text = (
                parse_agent_response(result)
                if isinstance(result, dict)
                else getattr(result, "content", str(result))
            )
            parsed = safe_json_loads_from_text(
                text,
                attempt_repair=True,
                label=f"Critic-Obs-r{round_no}",
            )
        except Exception as e:
            self._csg.mark_compared(support_id, refute_id)
            self._append_graph_audit(
                "critic_compare_exception",
                {
                    "round": round_no,
                    "hyp_id": hyp_id,
                    "support_id": support_id,
                    "refute_id": refute_id,
                    "error": str(e),
                },
            )
            self.logger.warning(f"[Critic] Comparison failed {support_id} vs {refute_id}: {e}")
            return None
        self._append_graph_audit(
            "critic_compare_raw",
            {
                "round": round_no,
                "hyp_id": hyp_id,
                "support_id": support_id,
                "refute_id": refute_id,
                "payload": payload,
                "raw_text": text,
                "parsed": parsed,
            },
        )
        if not isinstance(parsed, dict):
            self._csg.mark_compared(support_id, refute_id)
            return None
        winner = str(parsed.get("winner") or "").strip().lower()
        reasoning = str(parsed.get("reasoning") or "")[:300]
        if winner == "support":
            return LinkDominates(winner_id=support_id, loser_id=refute_id, reasoning=reasoning, round=round_no)
        if winner == "refute":
            return LinkDominates(winner_id=refute_id, loser_id=support_id, reasoning=reasoning, round=round_no)
        self._csg.mark_compared(support_id, refute_id)
        return None  # tie / undecided -> no edge

    async def _critic_compare_hypotheses(self, obs_id, hyp_a_id, hyp_b_id, round_no):
        """Critic compare hypotheses helper."""
        o = self._csg.node(obs_id)
        ha = self._csg.node(hyp_a_id)
        hb = self._csg.node(hyp_b_id)
        payload = {
            "observation": {
                "observation_id": obs_id,
                "cue_type": o.get("cue_type") or o.get("evidence_type"),
                "semantics": o.get("semantics"),
                "reasoning": o.get("reasoning"),
                "confidence_level": o.get("confidence_level"),
            },
            "hypothesis_a": {
                "hypothesis_id": hyp_a_id,
                "geo_path": ha.get("geo_path", []),
                "initial_reasoning": ha.get("initial_reasoning") or ha.get("reasoning", ""),
            },
            "hypothesis_b": {
                "hypothesis_id": hyp_b_id,
                "geo_path": hb.get("geo_path", []),
                "initial_reasoning": hb.get("initial_reasoning") or hb.get("reasoning", ""),
            },
        }
        prompt = (
            "Perform a Hyp-Dominates comparison.\n"
            "Return ONLY one JSON object with keys `winner` and `reasoning`.\n"
            "`winner` must be exactly one of: hypothesis_a, hypothesis_b, tie.\n"
            "No markdown, no headings, no tables, no extra text.\n\n"
            "INPUT:\n"
            f"{json.dumps(payload, ensure_ascii=False, indent=2)}\n"
        )
        messages = [
            SystemMessage(content=CRITIC_SYSTEM_MSG),
            HumanMessage(content=prompt),
        ]
        try:
            result = await ainvoke_with_retry(
                langchain_llm, messages, label=f"Critic-Hyp-r{round_no}"
            )
            text = (
                parse_agent_response(result)
                if isinstance(result, dict)
                else getattr(result, "content", str(result))
            )
            parsed = safe_json_loads_from_text(
                text,
                attempt_repair=True,
                label=f"Critic-Hyp-r{round_no}",
            )
        except Exception as e:
            self._csg.mark_hyp_compared(hyp_a_id, hyp_b_id, obs_id)
            self._append_graph_audit(
                "critic_hyp_compare_exception",
                {
                    "round": round_no,
                    "obs_id": obs_id,
                    "hyp_a_id": hyp_a_id,
                    "hyp_b_id": hyp_b_id,
                    "error": str(e),
                },
            )
            self.logger.warning(f"[Critic] Hypothesis comparison failed {hyp_a_id} vs {hyp_b_id} under {obs_id}: {e}")
            return None
        self._append_graph_audit(
            "critic_hyp_compare_raw",
            {
                "round": round_no,
                "obs_id": obs_id,
                "hyp_a_id": hyp_a_id,
                "hyp_b_id": hyp_b_id,
                "payload": payload,
                "raw_text": text,
                "parsed": parsed,
            },
        )
        if not isinstance(parsed, dict):
            self._csg.mark_hyp_compared(hyp_a_id, hyp_b_id, obs_id)
            return None
        winner = str(parsed.get("winner") or "").strip().lower()
        reasoning = str(parsed.get("reasoning") or "")[:300]
        if winner == "hypothesis_a" or winner == "hypothesis_a_id" or winner == hyp_a_id.lower():
            return LinkHypDominates(
                observation_id=obs_id,
                stronger_hyp_id=hyp_a_id,
                weaker_hyp_id=hyp_b_id,
                reasoning=reasoning,
                round=round_no,
            )
        if winner == "hypothesis_b" or winner == "hypothesis_b_id" or winner == hyp_b_id.lower():
            return LinkHypDominates(
                observation_id=obs_id,
                stronger_hyp_id=hyp_b_id,
                weaker_hyp_id=hyp_a_id,
                reasoning=reasoning,
                round=round_no,
            )
        self._csg.mark_hyp_compared(hyp_a_id, hyp_b_id, obs_id)
        return None  # tie / undecided -> no edge


    async def _accept_ambiguity_node(self, state: AgentState) -> AgentState:
        """Ambiguity acceptor: writes AcceptAmbiguity op to CSG."""
        completed = state.get("sv_completed", []) or []
        dec = state.get("last_supervisor_decision") or {}
        peer_key = dec.get("peer_key")
        alternatives = dec.get("alternatives") or []
        rationale = dec.get("rationale") or "LLM decided to accept ambiguity"
        
        if peer_key:
            self.logger.info(f"[Supervisor->AcceptAmbiguity] Accepting ambiguity for peer_key={peer_key} alternatives={alternatives}")
            op = AcceptAmbiguity(
                peer_key=peer_key,
                alternatives=alternatives,
                reasoning=rationale,
            )
            self._write_ops([op], origin=f"accept_ambiguity_r{state.get('graph_round', 0)}")
            
        completed.append("accept_ambiguity")
        state["sv_completed"] = completed
        self._record_round_snapshot(state)
        return state

    async def _accept_depth_shortfall_node(self, state: AgentState) -> AgentState:
        """Depth shortfall acceptor: writes AcceptDepthShortfall op to CSG."""
        completed = state.get("sv_completed", []) or []
        dec = state.get("last_supervisor_decision") or {}
        target_hyp_ids = dec.get("target_hyp_ids") or []
        rationale = dec.get("rationale") or "LLM decided to accept depth shortfall"
        
        if target_hyp_ids:
            # The champion hypothesis to mark
            champ_id = target_hyp_ids[0]
            champ_node = self._csg.node(champ_id)
            if champ_node:
                actual_depth = semantic_depth_from_geo_path(champ_node.get("geo_path") or [])
                from osint_agents.graph.engine import TARGET_DEPTH
                self.logger.info(f"[Supervisor->AcceptDepthShortfall] Accepting depth shortfall for hyp_id={champ_id} depth={actual_depth}/{TARGET_DEPTH}")
                op = AcceptDepthShortfall(
                    hyp_id=champ_id,
                    actual_depth=actual_depth,
                    target_depth=TARGET_DEPTH,
                    reasoning=rationale,
                )
                self._write_ops([op], origin=f"accept_depth_shortfall_r{state.get('graph_round', 0)}")
                
        completed.append("accept_depth_shortfall")
        state["sv_completed"] = completed
        self._record_round_snapshot(state)
        return state

    def _scope_no_backtracking_validation(
        self,
        state: AgentState,
    ) -> tuple[AgentState, Optional[HypothesisBacktrackingPolicy], set[str]]:
        if (
            self.hierarchical_reasoning_mode
            != HIERARCHICAL_REASONING_MODE_NO_BACKTRACKING
            or self._csg is None
        ):
            return state, None, set()
        policy = HypothesisBacktrackingPolicy(
            self.hierarchical_reasoning_mode,
            payload=state.get("hierarchical_reasoning") or None,
        )
        if not policy.frontier_id:
            return state, policy, set()

        archived = self._archived_candidates_by_id(state)
        for candidate in list(state.get("hypotheses") or []) + list(
            state.get("all_candidates") or []
        ):
            if isinstance(candidate, dict) and candidate.get("id"):
                archived[str(candidate["id"])] = copy.deepcopy(candidate)
        allowed_ids = {
            candidate_id
            for candidate_id in archived
            if self._csg.has_node(candidate_id)
            and policy.in_scope(self._csg, candidate_id)
        }
        scoped: List[Dict[str, Any]] = []
        for candidate_id in allowed_ids:
            candidate = copy.deepcopy(archived[candidate_id])
            node = self._csg.node(candidate_id)
            candidate["status"] = str(node.get("status") or "").lower()
            candidate["parent_hyp_id"] = node.get("parent_hyp_id")
            scoped.append(candidate)
        scoped.sort(
            key=lambda candidate: (
                -semantic_depth_from_geo_path(
                    list(
                        self._csg.node(str(candidate.get("id"))).get("geo_path")
                        or []
                    )
                ),
                str(candidate.get("id") or ""),
            )
        )
        scoped_state = copy.deepcopy(state)
        scoped_state["hypotheses"] = scoped
        scoped_state["all_candidates"] = list(scoped)
        scoped_state["no_backtracking_allowed_hypothesis_ids"] = sorted(allowed_ids)
        return scoped_state, policy, allowed_ids

    def _no_backtracking_failure_location(
        self,
        policy: HypothesisBacktrackingPolicy,
        reason: str,
    ) -> Dict[str, Any]:
        location: Dict[str, Any] = {"country": "Unknown"}
        if policy.frontier_id and self._csg is not None and self._csg.has_node(policy.frontier_id):
            location = location_from_geo_path(
                list(self._csg.node(policy.frontier_id).get("geo_path") or [])
            )
        return {
            "selected_hypothesis_id": None,
            "location": location,
            "confidence": 0.0,
            "geo_confidence": 0.0,
            "reasoning": reason,
            "evidence_summary": {},
            "evidence": [],
            "gps": {"lat": None, "lon": None},
            "status": "no_backtracking_failure",
        }

    def _current_graph_snapshot_dict(self) -> Dict[str, Any]:
        if self._csg is not None and getattr(self, "_coord", None) is not None:
            try:
                snap = self._coord.analyze_round()
                self._last_graph_snapshot = snap.to_dict()
                return dict(self._last_graph_snapshot or {})
            except Exception as exc:
                self.logger.warning(
                    "[Supervisor] Failed to refresh CSG snapshot before finalize: %s",
                    exc,
                )
        return dict(self._last_graph_snapshot or {})

    @staticmethod
    def _snapshot_is_csg_verdict(snapshot: Dict[str, Any]) -> bool:
        if not isinstance(snapshot, dict):
            return False
        return bool(snapshot.get("should_stop")) and not bool(
            snapshot.get("open_issues") or snapshot.get("open_conflicts")
        )

    @staticmethod
    def _finalize_was_budget_or_guard_forced(state: AgentState) -> bool:
        decision = state.get("last_supervisor_decision") or {}
        route_context = state.get("route_decision_context") or {}
        chosen_by = str(
            decision.get("source")
            or decision.get("chosen_by")
            or route_context.get("chosen_by")
            or ""
        ).lower()
        text = " ".join(
            str(value or "")
            for value in (
                decision.get("rationale"),
                decision.get("reasoning"),
                decision.get("source"),
                route_context.get("chosen_by"),
                state.get("error"),
            )
        ).lower()
        if chosen_by == "guard":
            return True
        return any(token in text for token in ("budget", "exhausted", "timeout"))

    def _candidate_from_csg_verdict(
        self,
        state: AgentState,
        selected_hyp_id: str,
    ) -> Optional[Dict[str, Any]]:
        if self._csg is None or not selected_hyp_id or not self._csg.has_node(selected_hyp_id):
            return None

        current_candidates: List[Dict[str, Any]] = []
        current_candidates.extend(
            candidate
            for candidate in (
                list(state.get("hypotheses") or [])
                + list(state.get("all_candidates") or [])
                + list(state.get("discovered_candidates") or [])
            )
            if isinstance(candidate, dict)
        )
        archived = self._archived_candidates_by_id(state)
        for candidate in current_candidates:
            candidate_id = str(candidate.get("id") or candidate.get("hyp_id") or "").strip()
            if candidate_id:
                archived[candidate_id] = self._merge_archived_candidate(
                    archived.get(candidate_id) or {},
                    candidate,
                )

        exported = self._export_hypotheses_from_csg(state_hypotheses=list(archived.values()))
        for candidate in exported:
            if str(candidate.get("id") or candidate.get("hyp_id") or "") == selected_hyp_id:
                return candidate
        node = self._csg.node(selected_hyp_id)
        geo_path = list(node.get("geo_path") or [])
        return {
            "id": selected_hyp_id,
            "location": self._location_from_geo_path(geo_path),
            "geo_path": geo_path,
            "status": normalize_hypothesis_status(node.get("status"), WEAKENED),
            "supporting_evidence": [],
            "contradicting_evidence": [],
        }

    def _create_csg_verdict_final_location(
        self,
        state: AgentState,
        snapshot: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        ranking = list(snapshot.get("ranking") or [])
        selected_hyp_id = str(ranking[0] if ranking else "").strip()
        if not selected_hyp_id:
            return None
        candidate = self._candidate_from_csg_verdict(state, selected_hyp_id)
        if not candidate:
            return None

        all_candidates = [
            c
            for c in (
                list(state.get("hypotheses") or [])
                + list(state.get("all_candidates") or [])
                + list(self._archived_candidates_by_id(state).values())
            )
            if isinstance(c, dict)
        ]
        location_obj = self._ensure_location_has_country(
            copy.deepcopy(candidate.get("location") or {}),
            all_candidates or [candidate],
        )
        gps = gps_from_geo_candidate(candidate)
        if gps["lat"] is None or gps["lon"] is None:
            gps = self._geocode_location_fallback(location_obj)
        if (
            getattr(self, "external_tools_mode", EXTERNAL_TOOLS_MODE_FULL)
            == EXTERNAL_TOOLS_MODE_DISABLED
        ):
            gps = {"lat": None, "lon": None}

        supporting_evidence = list(candidate.get("supporting_evidence") or [])
        contradicting_evidence = list(candidate.get("contradicting_evidence") or [])
        try:
            confidence = float(candidate.get("confidence") or 0.8)
        except (TypeError, ValueError):
            confidence = 0.8
        return {
            "selected_hypothesis_id": selected_hyp_id,
            "selection_mapping": "csg_verdict",
            "location": location_obj,
            "confidence": confidence,
            "geo_confidence": confidence,
            "reasoning": (
                snapshot.get("stop_reason")
                or "CSG verdict: no open issues remain; selected the active champion."
            ),
            "evidence_summary": {
                "supporting_count": len(supporting_evidence),
                "contradicting_count": len(contradicting_evidence),
                "open_issue_count": 0,
            },
            "evidence": supporting_evidence[:50],
            "all_hypotheses": [],
            "gps": gps,
            "status": "verdict",
        }

    async def _finalize_node(self, state: AgentState) -> AgentState:
        """Finalize node helper."""
        self._log_stage_header(
            5,
            "Final Validation",
            "Select the best supported location and produce the final answer.",
            round_no=int(state.get("graph_round", 0) or 0),
        )
        self.logger.info("[Supervisor] === Finalize: validation ===")
        snapshot = self._current_graph_snapshot_dict()
        if (
            self.evidential_state_mode == EVIDENTIAL_STATE_MODE_CSG
            and self._snapshot_is_csg_verdict(snapshot)
            and not self._finalize_was_budget_or_guard_forced(state)
        ):
            final_location = self._create_csg_verdict_final_location(state, snapshot)
            if final_location is not None:
                state["final_location"] = final_location
                state["graph_snapshot"] = snapshot
                self._last_graph_snapshot = snapshot
                self.logger.info(
                    "[Supervisor] === Finalize: direct CSG verdict %s ===",
                    final_location.get("selected_hypothesis_id"),
                )
                self._append_graph_audit(
                    "direct_csg_verdict",
                    {
                        "round": int(state.get("graph_round", 0) or 0),
                        "selected_hypothesis_id": final_location.get("selected_hypothesis_id"),
                        "stop_reason": snapshot.get("stop_reason"),
                    },
                )
                self._record_round_snapshot(state, phase_name="Finalize")
                return state
        state, hierarchy_policy, allowed_ids = self._scope_no_backtracking_validation(
            state
        )
        state = await self._validation_node(state)
        if hierarchy_policy is not None and hierarchy_policy.frontier_id:
            raw_final = copy.deepcopy(state.get("final_location") or {})
            selected_id = str(raw_final.get("selected_hypothesis_id") or "")
            if not selected_id:
                inferred = self._infer_validation_hypothesis(
                    raw_final.get("location") or {},
                    list(state.get("hypotheses") or []),
                )
                if inferred is not None:
                    selected_id = self._validation_hypothesis_id(inferred)
                    raw_final["selected_hypothesis_id"] = selected_id
                    raw_final["selection_mapping"] = "finalize_location_match"
                    current_gps = gps_from_geo_candidate(raw_final)
                    inferred_gps = gps_from_geo_candidate(inferred)
                    if current_gps.get("lat") is None:
                        current_gps["lat"] = inferred_gps.get("lat")
                    if current_gps.get("lon") is None:
                        current_gps["lon"] = inferred_gps.get("lon")
                    raw_final["gps"] = current_gps
                    state["final_location"] = copy.deepcopy(raw_final)
                    self.logger.warning(
                        "[ValidationAgent] repaired missing committed-branch "
                        "selected_hypothesis_id -> %s",
                        selected_id,
                    )
            invalid_reason = ""
            if not allowed_ids:
                invalid_reason = "Committed branch has no archived candidates available for validation"
            elif not selected_id:
                invalid_reason = "Validation did not map the result to a committed-branch hypothesis"
            elif selected_id not in allowed_ids:
                invalid_reason = "Validation selected a hypothesis outside the committed branch"
            elif not hierarchy_policy.in_scope(self._csg, selected_id):
                invalid_reason = "Validation selected a hypothesis outside the committed subtree"
            elif str(self._csg.node(selected_id).get("status") or "").upper() == "REJECTED":
                invalid_reason = "The selected committed-branch hypothesis is rejected by the CSG"
            elif selected_id and self._csg.has_node(selected_id):
                expected_location = location_from_geo_path(
                    list(self._csg.node(selected_id).get("geo_path") or [])
                )
                actual_location = raw_final.get("location") or {}
                for key in ("country", "state", "city", "county"):
                    expected_raw = expected_location.get(key)
                    actual_raw = actual_location.get(key)
                    if (
                        key == "country"
                        and is_constraint_country_token(expected_raw)
                        and is_constraint_country_token(actual_raw)
                    ):
                        continue
                    expected = self._normalize_validation_location_term(expected_raw)
                    actual = self._normalize_validation_location_term(actual_raw)
                    if expected and actual and expected != actual:
                        invalid_reason = (
                            "Validation location text is inconsistent with the selected "
                            f"committed-branch hypothesis ({key})"
                        )
                        break
            elif all(
                str(self._csg.node(candidate_id).get("status") or "").upper()
                == "REJECTED"
                for candidate_id in allowed_ids
            ):
                invalid_reason = "All hypotheses in the committed branch are rejected"

            final_allowed = not invalid_reason
            if not final_allowed:
                state["unconstrained_validation_result"] = raw_final
                state["final_location"] = self._no_backtracking_failure_location(
                    hierarchy_policy,
                    invalid_reason,
                )
            hierarchy_policy.note_final_validation(
                int(state.get("graph_round", 0) or 0),
                selected_hypothesis_id=selected_id or None,
                allowed=final_allowed,
                invalid_reason=invalid_reason,
            )
            state["hierarchical_reasoning"] = hierarchy_policy.to_dict()
        if self.evidential_state_mode == EVIDENTIAL_STATE_MODE_CSG:
            self._record_round_snapshot(state, phase_name="Finalize")
        return state

    # ---------------- geo / finalize quality guards ---------------- #
    @staticmethod
    def _hypothesis_has_city(hyp: Dict[str, Any]) -> bool:
        loc = hyp.get("location") if isinstance(hyp, dict) else {}
        if not isinstance(loc, dict):
            return False
        city = str(loc.get("city") or "").strip()
        return bool(city) and city.lower() not in ("unknown", "none", "null", "n/a")

    def _only_fallback_hypotheses(self, state: AgentState) -> bool:
        hyps = state.get("hypotheses") or []
        if not hyps:
            return False
        for h in hyps:
            if not isinstance(h, dict):
                continue
            if h.get("is_fallback"):
                continue
            country = str((h.get("location") or {}).get("country") or "").strip()
            if country and country.lower() not in ("unknown", "none"):
                return False
        return True

    def _has_geo_synthesis_inputs(self, state: AgentState) -> bool:
        """Has geo synthesis inputs helper."""
        candidates = state.get("all_candidates") or []
        viable = [
            c
            for c in candidates
            if isinstance(c, dict) and c.get("status") != "excluded"
        ]
        if viable and self._candidate_list_has_obs_bound_evidence(viable):
            return True
        hypotheses = [
            h
            for h in (state.get("hypotheses") or [])
            if isinstance(h, dict) and h.get("status") != "excluded"
        ]
        if hypotheses and self._candidate_list_has_obs_bound_evidence(hypotheses):
            return True
        evidence_pack = state.get("evidence_pack") or {}
        if any(
            evidence_pack.get(key)
            for key in ("observation_pool", "entity_mentions", "grounding_hints", "top_clues")
        ):
            return True
        return False

    def _should_run_geo_bootstrap(self, state: AgentState, action: Optional[str]) -> bool:
        """Should run geo bootstrap helper."""
        if action == ACTION_GEO_BOOTSTRAP:
            return True
        if action == ACTION_GEO_SYNTHESIS:
            return False
        if not state.get("hypotheses"):
            return True
        if self._only_fallback_hypotheses(state):
            return not self._has_geo_synthesis_inputs(state)
        return False

    def _hypotheses_have_city(self, state: AgentState) -> bool:
        return any(
            self._hypothesis_has_city(h)
            for h in (state.get("hypotheses") or [])
            if isinstance(h, dict)
        )

    @staticmethod
    def _weakened_hypothesis_ids(snap) -> List[str]:
        return [
            hid
            for hid, a in (getattr(snap, "per_hypothesis", None) or {}).items()
            if getattr(a, "status", "") == "WEAKENED"
        ]

    def _target_slice_ids_for_weakened(
        self, state: AgentState, csg, weakened_ids: List[str]
    ) -> List[str]:
        """Target slice ids for weakened helper."""
        weakened_set = set(weakened_ids)
        ids: List[str] = []
        for clue in state.get("slice_clues") or []:
            if not isinstance(clue, dict):
                continue
            seg_id = clue.get("segment_id")
            if not seg_id:
                continue
            edges = (
                clue.get("clue_to_hypothesis_edges")
                or clue.get("region_edges")
                or clue.get("hypothesis_evidence")
                or []
            )
            for edge in edges:
                if not isinstance(edge, dict):
                    continue
                hid = edge.get("hyp_id") or edge.get("hypothesis_id")
                if hid in weakened_set:
                    ids.append(str(seg_id))
                    break
        if ids:
            return sorted(set(ids))
        all_slices = sorted(csg.nodes_of("Slice"))
        cap = _MAX_SLICE_SEGMENTS
        if cap > 0:
            return all_slices[:cap]
        return all_slices

    def _prepare_geo_synthesis_state(self, state: AgentState) -> None:
        """Prepare geo synthesis state helper."""
        if not state.get("all_candidates"):
            base_hyps = [
                h for h in (state.get("hypotheses") or []) if isinstance(h, dict)
            ]
            if base_hyps:
                state["all_candidates"] = base_hyps
        self._integrate_grounded_facts_into_state(state)
        candidates = state.get("all_candidates") or []
        viable = [
            c
            for c in candidates
            if isinstance(c, dict) and c.get("status") != "excluded"
        ]
        if viable:
            state["hypotheses"] = viable
            state["all_candidates"] = viable
            return
        if self._only_fallback_hypotheses(state):
            bundles = state.get("region_bundles")
            if isinstance(bundles, list) and bundles:
                hyps = bundles_to_hypotheses(bundles)
                state["hypotheses"] = hyps
                state["all_candidates"] = hyps
                return
            else:
                active_hyps = [
                    h for h in (state.get("hypotheses") or [])
                    if isinstance(h, dict) and not h.get("is_fallback")
                ]
                if active_hyps:
                    state["hypotheses"] = active_hyps
                    state["all_candidates"] = active_hyps
                    return
        hyps = [
            h for h in (state.get("hypotheses") or []) if isinstance(h, dict)
        ]
        if hyps and not state.get("all_candidates"):
            state["all_candidates"] = hyps

    def _ready_to_finalize(
        self, state: AgentState, snap_dict: Optional[Dict[str, Any]] = None
    ) -> bool:
        """Require geo_synthesis and a concrete city-ranked hypothesis before finalize."""
        completed = state.get("sv_completed", []) or []
        if "geo_synthesis" not in completed:
            return False
        city_hyps = [
            h for h in (state.get("hypotheses") or []) if self._hypothesis_has_city(h)
        ]
        if not city_hyps:
            return False
        snap_dict = snap_dict or self._last_graph_snapshot or {}
        ranking = snap_dict.get("ranking") or []
        top = ranking[0] if ranking else None
        if top and str(top).startswith("fallback"):
            return False
        if top:
            from osint_agents.graph.engine import _geo_path_actionable

            geo_path = (snap_dict.get("per_hypothesis") or {}).get(top, {}).get(
                "geo_path"
            ) or []
            if not _geo_path_actionable(geo_path):
                return False
        return True

    def _hypotheses_for_slice(self, state: AgentState) -> List[Dict[str, Any]]:
        """Hypotheses for slice helper."""
        hyps = list(state.get("hypotheses") or [])
        if not self._only_fallback_hypotheses(state):
            return hyps
        bundles = state.get("region_bundles")
        if isinstance(bundles, list) and bundles:
            return bundles_to_hypotheses(bundles)
        return hyps

    def _format_hypotheses_text_for_slice(
        self, hypotheses: List[Dict[str, Any]]
    ) -> str:
        if not hypotheses:
            return "(none — exploration mode: infer region ranges from clues only)"
        lines: List[str] = []
        for idx, hyp in enumerate(hypotheses):
            rb = hyp.get("region_bundle") if isinstance(hyp.get("region_bundle"), dict) else {}
            if rb:
                lines.append(_fmt_rb_blind(rb, idx))
            else:
                lines.append(self._format_region_bundle_for_prompt(hyp, idx))
        return "\n".join(lines)

    def _aggregate_prior_clues_text(
        self,
        state: AgentState,
        *,
        exclude_segment_id: Optional[str] = None,
    ) -> str:
        """Aggregate prior clues text helper."""
        lines: List[str] = []
        for entry in state.get("slice_clues") or []:
            if not isinstance(entry, dict):
                continue
            if not self._is_real_slice_clue_entry(entry):
                continue
            sid = str(entry.get("segment_id") or "").strip() or "?"
            if exclude_segment_id and sid == exclude_segment_id:
                continue
            keyword = entry.get("keyword") or ""
            lines.append(f"--- segment {sid} ({keyword}) ---")
            for i, clue in enumerate(entry.get("semantic_clues") or []):
                if not isinstance(clue, dict):
                    continue
                dim = clue.get("dimension", "other")
                strength = clue.get("strength", "weak")
                obs = (clue.get("observation") or "").strip()
                lines.append(f"  [{i}] {dim}/{strength}: {obs}")
            analysis = entry.get("clue_analysis")
            if isinstance(analysis, dict) and analysis.get("geo_significance"):
                lines.append(
                    f"  geo_significance: {analysis.get('geo_significance')}"
                )
        return "\n".join(lines) if lines else "(no prior clues yet)"

    def _resolve_slice_input_mode(
        self,
        state: AgentState,
        tag: str,
        task: Optional[Dict[str, Any]],
    ) -> str:
        task = task or {}
        explicit = str(task.get("input_mode") or "").strip()
        if explicit in ("image_slice", "prior_clues", "hybrid"):
            return explicit
        if tag == "slice_explore_clues":
            return "prior_clues"
        has_prior = bool(state.get("slice_clues"))
        if has_prior and tag in ("slice", "slice_refine"):
            return "hybrid"
        return "image_slice"

    def _collect_inferred_regions(
        self, slice_clues: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        seen: set[str] = set()
        out: List[Dict[str, Any]] = []
        for entry in slice_clues or []:
            if not isinstance(entry, dict):
                continue
            for region in entry.get("inferred_regions") or []:
                if not isinstance(region, dict):
                    continue
                rid = str(region.get("id") or "")
                key = rid or json.dumps(region.get("admin_chain"), sort_keys=True)
                if key in seen:
                    continue
                seen.add(key)
                out.append(region)
        return out

    def _merge_inferred_regions_into_candidates(
        self,
        candidates: List[Dict[str, Any]],
        inferred_regions: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Merge inferred regions into candidates helper."""
        if not inferred_regions:
            return candidates
        existing_ids = {c.get("id") for c in candidates if c.get("id")}
        merged = list(candidates)
        for hyp in inferred_regions_to_hypotheses(inferred_regions):
            hid = hyp.get("id")
            if hid and hid in existing_ids:
                continue
            merged.append(hyp)
            if hid:
                existing_ids.add(hid)
        return merged

    def _update_slice_exploration_state(
        self, state: AgentState, slice_clues: List[Dict[str, Any]]
    ) -> None:
        inferred = self._collect_inferred_regions(slice_clues)
        analyses = [
            c.get("clue_analysis")
            for c in slice_clues
            if isinstance(c, dict) and c.get("clue_analysis")
        ]
        notes = [
            c.get("exploration_notes")
            for c in slice_clues
            if isinstance(c, dict) and c.get("exploration_notes")
        ]
        state["slice_exploration"] = {
            "inferred_regions": inferred,
            "clue_analyses": analyses,
            "exploration_notes": notes,
            "inferred_regions_count": len(inferred),
        }

    def _candidate_admin_location(
        self, candidate: Dict[str, Any]
    ) -> Dict[str, Optional[str]]:
        loc = candidate.get("location") if isinstance(candidate.get("location"), dict) else {}
        rb = candidate.get("region_bundle") if isinstance(candidate.get("region_bundle"), dict) else {}
        province = str(loc.get("state") or "").strip() or None
        city = str(loc.get("city") or "").strip() or None
        if (not province or not city) and isinstance(rb, dict):
            for entry in rb.get("admin_chain") or []:
                if not isinstance(entry, dict):
                    continue
                level = str(entry.get("level") or "").strip().upper()
                name = str(entry.get("name") or "").strip()
                if not name:
                    continue
                if level == "L2" and not province:
                    province = name
                elif level in ("L3", "L4", "L5") and not city:
                    city = name
        return {"province": province, "city": city}

    def _collect_grounding_queries(
        self, state: AgentState
    ) -> List[Dict[str, Any]]:
        queries: List[Dict[str, Any]] = []
        seen: set[str] = set()
        for entry in state.get("slice_clues") or []:
            if not isinstance(entry, dict):
                continue
            if not self._is_real_slice_clue_entry(entry):
                continue
            segment_id = entry.get("segment_id")
            for hint in entry.get("grounding_hints") or []:
                if not isinstance(hint, dict):
                    continue
                query_text = str(hint.get("query_text") or hint.get("entity_text") or "").strip()
                if len(query_text) < 2:
                    continue
                if not _is_groundable_entity_text(query_text):
                    continue
                qkey = query_text.lower()
                if qkey in seen:
                    continue
                seen.add(qkey)
                queries.append(
                    {
                        "query_text": query_text,
                        "priority": str(hint.get("priority") or "medium").strip().lower(),
                        "reason": str(hint.get("reason") or "").strip(),
                        "segment_id": segment_id,
                    }
                )
            for mention in entry.get("entity_mentions") or []:
                if not isinstance(mention, dict):
                    continue
                if str(mention.get("type") or "poi_name").strip() not in (
                    "poi_name",
                    "store_name",
                    "shop_name",
                    "landmark_name",
                    "brand",
                ):
                    continue
                text = str(mention.get("text") or "").strip()
                if len(text) < 2:
                    continue
                if not _is_groundable_entity_text(text):
                    continue
                qkey = text.lower()
                if qkey in seen:
                    continue
                seen.add(qkey)
                queries.append(
                    {
                        "query_text": text,
                        "priority": "high"
                        if float(mention.get("confidence") or 0.0) >= 0.8
                        else "medium",
                        "reason": "Entity mention extracted from slice observation.",
                        "segment_id": segment_id,
                    }
                )
        priority_rank = {"high": 0, "medium": 1, "low": 2}
        queries.sort(key=lambda item: (priority_rank.get(item.get("priority"), 3), item.get("query_text", "")))
        return queries

    @staticmethod
    def _normalize_grounding_text(value: Any) -> str:
        text = _strip_wrapping_brackets(str(value or "").strip())
        text = re.sub(r"[\s'\"“”‘’()（）\[\]【】·,，.。:：/\\\\_-]+", "", text)
        return text.lower()

    @classmethod
    def _grounding_name_match_level(
        cls,
        query_text: str,
        resolved_name: str,
    ) -> str:
        normalized_query = cls._normalize_grounding_text(query_text)
        normalized_resolved = cls._normalize_grounding_text(resolved_name)
        if not normalized_query or not normalized_resolved:
            return "none"
        if normalized_query == normalized_resolved:
            return "exact"
        if len(normalized_query) >= 5 and (
            normalized_query in normalized_resolved
            or normalized_resolved in normalized_query
        ):
            return "strong_overlap"
        if normalized_query in normalized_resolved or normalized_resolved in normalized_query:
            return "weak_overlap"
        return "none"

    @classmethod
    def _assess_grounding_specificity(
        cls,
        query_text: str,
        resolved_name: str,
        raw_count: int,
    ) -> Dict[str, Any]:
        normalized_query = cls._normalize_grounding_text(query_text)
        match_level = cls._grounding_name_match_level(query_text, resolved_name)
        score = 0

        if _contains_cjk(query_text):
            if len(normalized_query) >= 4:
                score += 1
            if len(normalized_query) >= 6:
                score += 1
        else:
            if re.search(r"[A-Z0-9]", str(query_text or "")):
                score += 1
            if " " in str(query_text or ""):
                score -= 1

        if match_level == "exact":
            score += 3
        elif match_level == "strong_overlap":
            score += 2
        elif match_level == "weak_overlap":
            score += 1
        else:
            score -= 2 if not _contains_cjk(query_text) else 1

        if raw_count == 1:
            score += 1
        elif raw_count >= 5:
            score -= 1

        if len(normalized_query) <= 4 and match_level != "exact":
            score -= 2
        if not _contains_cjk(query_text) and " " in str(query_text or "") and match_level == "none":
            score -= 2

        label = "high" if score >= 4 else "medium" if score >= 2 else "low"
        contradiction_eligible = (
            label == "high"
            and match_level in {"exact", "strong_overlap"}
            and (raw_count <= 2 or raw_count == 0)
        )
        return {
            "query_specificity": label,
            "query_specificity_score": score,
            "name_match_level": match_level,
            "contradiction_eligible": contradiction_eligible,
        }

    def _build_grounded_fact_from_amap(
        self,
        *,
        fact_id: str,
        query_text: str,
        segment_id: Optional[str],
        search_payload: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        results = search_payload.get("results") or []
        if not isinstance(results, list) or not results:
            return None
        best = results[0]
        if not isinstance(best, dict):
            return None

        province = str(best.get("province") or "").strip() or None
        city = str(best.get("city") or "").strip() or None
        district = str(best.get("district") or "").strip() or None
        address = str(best.get("address") or "").strip() or None
        if not any((province, city, district, address)):
            return None

        raw_count = int(search_payload.get("count") or 0)
        confidence_band = "high" if raw_count == 1 else "medium"
        resolved_name = str(best.get("name") or query_text).strip()
        specificity = self._assess_grounding_specificity(
            query_text=query_text,
            resolved_name=resolved_name,
            raw_count=raw_count,
        )
        return {
            "id": fact_id,
            "type": "poi_anchor",
            "query_text": query_text,
            "resolved_name": resolved_name,
            "province": province,
            "city": city,
            "district": district,
            "address": address,
            "latitude": best.get("latitude"),
            "longitude": best.get("longitude"),
            "source_tool": "amap_place_search_tool",
            "confidence_band": confidence_band,
            "segment_id": segment_id,
            "raw_count": raw_count,
            **specificity,
        }

    def _candidate_supports_grounded_fact(
        self, candidate: Dict[str, Any], fact: Dict[str, Any]
    ) -> Optional[str]:
        cand_loc = self._candidate_admin_location(candidate)
        cand_province = str(cand_loc.get("province") or "").strip()
        cand_city = str(cand_loc.get("city") or "").strip()
        fact_province = str(fact.get("province") or "").strip()
        fact_city = str(fact.get("city") or "").strip()
        specificity = str(fact.get("query_specificity") or "").strip().lower()

        if cand_city and fact_city and cand_city == fact_city:
            return "strong" if specificity != "low" else "medium"
        if cand_province and fact_province and cand_province == fact_province:
            return "medium"
        return None

    def _candidate_contradicts_grounded_fact(
        self, candidate: Dict[str, Any], fact: Dict[str, Any]
    ) -> Optional[str]:
        cand_loc = self._candidate_admin_location(candidate)
        cand_province = str(cand_loc.get("province") or "").strip()
        cand_city = str(cand_loc.get("city") or "").strip()
        fact_province = str(fact.get("province") or "").strip()
        fact_city = str(fact.get("city") or "").strip()
        contradiction_eligible = bool(fact.get("contradiction_eligible"))

        if not contradiction_eligible:
            return None
        if cand_city and fact_city and cand_city != fact_city:
            return "strong"
        if cand_province and fact_province and cand_province != fact_province:
            return "medium"
        return None

    def _grounded_fact_to_candidate(self, fact, index):
        if not self._constraint:
            return None
        from osint_agents import constraint
        return constraint._grounded_fact_to_candidate(self, fact, index)

    @staticmethod
    def _grounded_fact_evidence_strength(fact: Dict[str, Any]) -> str:
        """Grounded fact evidence strength helper."""
        match_level = str(fact.get("name_match_level") or "none")
        spec_score = int(fact.get("query_specificity_score") or 0)
        has_city = bool(fact.get("city"))
        if match_level in ("exact", "strong_overlap") and spec_score >= 2 and has_city:
            return "strong"
        elif match_level in ("exact", "strong_overlap", "weak_overlap") and has_city:
            return "medium"
        else:
            return "weak"

    def _integrate_grounded_facts_into_state(self, state: AgentState) -> None:
        candidates = list(state.get("all_candidates") or state.get("hypotheses") or [])
        if not candidates:
            bundles = state.get("region_bundles")
            if isinstance(bundles, list) and bundles:
                candidates = bundles_to_hypotheses(bundles)

        if (
            getattr(self, "external_tools_mode", EXTERNAL_TOOLS_MODE_FULL)
            == EXTERNAL_TOOLS_MODE_DISABLED
        ):
            # This is a hard execution boundary, not prompt-only guidance.
            # Grounding hints may remain as visual observations, but no hint is
            # resolved through AMap/POI APIs and no grounded candidate is fed
            # back into the CSG reasoning loop.
            state["grounded_facts"] = []
            state["discovered_candidates"] = []
            if candidates:
                state["all_candidates"] = candidates
                state["hypotheses"] = candidates
            evidence_pack = dict(state.get("evidence_pack") or {})
            evidence_pack["grounded_facts"] = []
            state["evidence_pack"] = evidence_pack
            self.logger.info(
                "[NoExternalTools] skipped POI/entity grounding during inference"
            )
            return

        from osint_agents.tools.langchain_tools import amap_place_search_tool

        queries = self._collect_grounding_queries(state)
        if not queries and not state.get("grounded_facts"):
            if candidates:
                state["all_candidates"] = candidates
                state["hypotheses"] = candidates
            return

        existing_facts = list(state.get("grounded_facts") or [])
        existing_queries = {
            str(f.get("query_text") or "").strip().lower()
            for f in existing_facts
            if isinstance(f, dict)
        }
        max_queries = int(os.getenv("OSINT_GEO_GROUNDING_MAX_QUERIES", "8") or "8")
        new_facts: List[Dict[str, Any]] = []

        for query in queries[:max_queries]:
            query_text = str(query.get("query_text") or "").strip()
            if not query_text or query_text.lower() in existing_queries:
                continue
            existing_queries.add(query_text.lower())
            try:
                if hasattr(amap_place_search_tool, "invoke"):
                    raw_payload = amap_place_search_tool.invoke(
                        {
                            "query": query_text,
                            "city": None,
                            "types": None,
                            "city_limit": False,
                            "page": 1,
                            "offset": 10,
                        }
                    )
                else:
                    raw_payload = amap_place_search_tool(
                        query=query_text,
                        city=None,
                        types=None,
                        city_limit=False,
                        page=1,
                        offset=10,
                    )
                payload = json.loads(raw_payload)
            except Exception as exc:
                self.logger.warning(f"[GeoGrounding] query failed for {query_text}: {exc}")
                continue
            fact = self._build_grounded_fact_from_amap(
                fact_id=f"gf_{len(existing_facts) + len(new_facts)}",
                query_text=query_text,
                segment_id=query.get("segment_id"),
                search_payload=payload if isinstance(payload, dict) else {},
            )
            if fact:
                new_facts.append(fact)

        if new_facts:
            state["grounded_facts"] = existing_facts + new_facts
        else:
            state["grounded_facts"] = existing_facts
        facts_to_apply = [
            fact for fact in (state.get("grounded_facts") or []) if isinstance(fact, dict)
        ]

        discovered = list(state.get("discovered_candidates") or [])
        existing_candidate_keys = {
            self._generate_location_key(c.get("location") or {})
            for c in candidates + discovered
            if isinstance(c, dict)
        }

        def _has_grounded_evidence(
            evidence_list: List[Dict[str, Any]],
            *,
            observation: str,
            segment_id: Optional[str],
        ) -> bool:
            for item in evidence_list or []:
                if not isinstance(item, dict):
                    continue
                if str(item.get("observation") or "").strip() != observation:
                    continue
                if str(item.get("segment_id") or "").strip() == str(segment_id or "").strip():
                    return True
            return False

        for fact in facts_to_apply:
            support_found = False
            for cand in candidates:
                support_strength = self._candidate_supports_grounded_fact(cand, fact)
                contradict_strength = self._candidate_contradicts_grounded_fact(cand, fact)
                observation = (
                    f"AMap resolved '{fact.get('query_text')}' to "
                    f"{fact.get('resolved_name')} ({fact.get('province') or ''} {fact.get('city') or ''} {fact.get('address') or ''})"
                ).strip()
                if support_strength:
                    support_found = True
                    support_list = cand.setdefault("supporting_evidence", [])
                    if not _has_grounded_evidence(
                        support_list,
                        observation=observation,
                        segment_id=fact.get("segment_id"),
                    ):
                        support_list.append(
                            {
                                "segment_id": fact.get("segment_id"),
                                "observation": observation,
                                "evidence_type": "poi_anchor",
                                "strength": support_strength,
                                "reasoning": "Locator grounded a slice entity mention to a matching administrative region.",
                                "fact_id": fact.get("id"),
                                "query_text": fact.get("query_text"),
                                "resolved_name": fact.get("resolved_name"),
                                "province": fact.get("province"),
                                "city": fact.get("city"),
                                "district": fact.get("district"),
                                "address": fact.get("address"),
                                "source_tool": fact.get("source_tool") or "amap_place_search_tool",
                            }
                        )
                elif contradict_strength:
                    contradict_list = cand.setdefault("contradicting_evidence", [])
                    if not _has_grounded_evidence(
                        contradict_list,
                        observation=observation,
                        segment_id=fact.get("segment_id"),
                    ):
                        contradict_list.append(
                            {
                                "segment_id": fact.get("segment_id"),
                                "observation": observation,
                                "evidence_type": "poi_anchor",
                                "strength": contradict_strength,
                                "reasoning": "Locator grounded a slice entity mention to a different administrative region.",
                                "fact_id": fact.get("id"),
                                "query_text": fact.get("query_text"),
                                "resolved_name": fact.get("resolved_name"),
                                "province": fact.get("province"),
                                "city": fact.get("city"),
                                "district": fact.get("district"),
                                "address": fact.get("address"),
                                "source_tool": fact.get("source_tool") or "amap_place_search_tool",
                            }
                        )

            if not support_found:
                fact_match = str(fact.get("name_match_level") or "none")
                fact_spec_score = int(fact.get("query_specificity_score") or 0)
                if fact_match == "none" and fact_spec_score < 0:
                    self.logger.info(
                        f"[GeoGrounding] Skipping low-quality fact as candidate: "
                        f"query='{fact.get('query_text')}' -> '{fact.get('resolved_name')}' "
                        f"(match={fact_match}, spec_score={fact_spec_score})"
                    )
                    continue
                discovered_candidate = self._grounded_fact_to_candidate(
                    fact, len(discovered)
                )
                key = self._generate_location_key(discovered_candidate.get("location") or {})
                if key not in existing_candidate_keys:
                    existing_candidate_keys.add(key)
                    discovered.append(discovered_candidate)
                    candidates.append(discovered_candidate)

        candidates = self._deduplicate_candidates_by_location(candidates)
        candidates = self._drop_refute_only_non_bootstrap_candidates(
            candidates,
            context="grounded_facts/all_candidates",
        )
        discovered = self._drop_refute_only_non_bootstrap_candidates(
            discovered,
            context="grounded_facts/discovered_candidates",
        )
        state["discovered_candidates"] = discovered
        state["all_candidates"] = candidates
        state["hypotheses"] = candidates
        state["evidence_pack"] = self._build_enhanced_evidence_pack(
            candidates, list(state.get("slice_clues") or [])
        )
        state["evidence_pack"]["grounded_facts"] = list(state.get("grounded_facts") or [])[:20]
        state["evidence_pack"]["discovered_candidates"] = [
            {
                "id": cand.get("id"),
                "location": cand.get("location", {}),
                "confidence_band": cand.get("confidence_band"),
            }
            for cand in discovered[:10]
            if isinstance(cand, dict)
        ]

    async def _recover_geo_bootstrap_json_from_transcript(
        self,
        state: AgentState,
        *,
        messages: List[Any],
        task_text: str,
        seed_text: str = "",
    ) -> bool:
        from osint_agents.utils.models import langchain_vl_llm

        transcript = self._build_message_transcript(messages, max_chars=14000)
        if not transcript and not seed_text:
            return False

        image_data_url = prepare_image_for_locator(state["image_path"])
        province_names = ", ".join(
            p["name"]
            for p in (self._constraint_divisions or [])
            if isinstance(p, dict) and p.get("name")
        )
        if self._constraint:
            from osint_agents import constraint
            system_prompt = constraint.finalizer_system_prompt(province_names)
        else:
            system_prompt = (
                "You are a geo-bootstrap JSON finalizer. No tools are available in this turn. "
                "Use only the image, the original task, a prior tool conversation transcript, and an optional seed response. "
                "Return exactly one valid JSON object and nothing else. "
                "The top-level object must contain key \"region_bundles\" whose value is an array of 3-5 coarse region candidates. "
                "Each bundle must include: id, granularity, country, admin_chain, confidence_band. "
                "Use granularity=\"L2\". "
                "Do not output markdown, explanations, tool traces, or code fences."
            )

        recovery_text = (
            "[Original Task]\n"
            f"{task_text}\n\n"
            "[Seed Response]\n"
            f"{seed_text or '(none)'}\n\n"
            "[Prior Tool Conversation Transcript]\n"
            f"{transcript}\n\n"
            "Return only the final JSON object with region_bundles."
        )
        recovery_messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(
                content=[
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                    {"type": "text", "text": recovery_text},
                ]
            ),
        ]
        self.logger.warning(
            "[Locator r0] running transcript-based no-tool JSON finalizer"
        )
        response = await ainvoke_with_retry(
            langchain_vl_llm,
            recovery_messages,
            label="Locator-r0-json-finalizer",
        )
        text = self._message_content_str(getattr(response, "content", response))
        if not text:
            return False
        self._apply_geo_round0(state, text, log_source="json-finalizer")
        return not self._only_fallback_hypotheses(state)

    async def _geo_recover_bootstrap_json(self, state: AgentState) -> None:
        """Geo(0) image-only fallback when transcript-based recovery still fails."""
        from osint_agents.utils.models import langchain_vl_llm

        image_data_url = prepare_image_for_locator(state["image_path"])
        if self._constraint:
            from osint_agents import constraint
            recovery_prompt = constraint.recovery_prompt_text()
            recovery_system = constraint.recovery_system_text()
            recovery_system += self._get_constraint_bootstrap_prompt()
        else:
            recovery_prompt = (
                "Your previous tool loop did not return valid JSON. "
                "Analyze the attached image and return ONLY a JSON object with key "
                '"region_bundles": an array of 3-5 distinct coarse region candidates. '
                "Each bundle must use granularity L2 and include: id, granularity, country, "
                "admin_chain, bbox, confidence_band. "
                "Omit optional fields if needed to finish a valid JSON object. "
                "No markdown, no code fences, no tools, no prose."
            )
            recovery_system = (
                "You are a geolocation analysis expert. "
                "No tools are available in this turn. Do not emit tool code, tool calls, "
                "analysis, markdown, or explanations. Return exactly one valid JSON object."
            )
        messages = [
            SystemMessage(content=recovery_system),
            HumanMessage(
                content=[
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                    {"type": "text", "text": recovery_prompt},
                ]
            ),
        ]
        self.logger.warning("[Locator r0] running image-only JSON recovery")
        response = await ainvoke_with_retry(
            langchain_vl_llm,
            messages,
            label="Locator-r0-json-recovery",
        )
        text = self._message_content_str(getattr(response, "content", response))
        self._apply_geo_round0(state, text or "", log_source="json-recovery")

    def _get_constraint_bootstrap_prompt(self):
        if not self._constraint:
            return ""
        from osint_agents import constraint
        return constraint._get_constraint_bootstrap_prompt(self)

    def _legal_actions(self, state: AgentState) -> List[str]:
        """Legal actions helper."""
        if not state.get("hypotheses") or self._only_fallback_hypotheses(state):
            completed = state.get("sv_completed", []) or []
            legal = [ACTION_GEO_BOOTSTRAP, ACTION_FINALIZE]
            if "slice" in completed and self._has_geo_synthesis_inputs(state):
                legal.insert(1, ACTION_GEO_SYNTHESIS)
            return legal
        completed = state.get("sv_completed", []) or []
        has_geo_synthesis_inputs = self._has_geo_synthesis_inputs(state)
        legal = [ACTION_GEO_BOOTSTRAP]
        snap = self._last_graph_snapshot or {}
        if "slice" not in completed:
            legal.append(ACTION_ASK_SLICE)
        elif snap.get("open_issues") and "slice_refine" not in completed:
            legal.append(ACTION_ASK_SLICE)
        if has_geo_synthesis_inputs:
            legal.append(ACTION_GEO_SYNTHESIS)
        if snap.get("open_issues"):
            legal.append(ACTION_ASK_CRITIC)
            for issue in snap.get("open_issues", []):
                kind = issue.get("kind")
                if kind == "peer_tie" and ACTION_ACCEPT_AMBIGUITY not in legal:
                    legal.append(ACTION_ACCEPT_AMBIGUITY)
                elif kind == "resolution" and ACTION_ACCEPT_DEPTH_SHORTFALL not in legal:
                    legal.append(ACTION_ACCEPT_DEPTH_SHORTFALL)
        if self._ready_to_finalize(state, snap):
            legal.append(ACTION_FINALIZE)
        return legal

    async def _decide_next(self, state: AgentState, csg, snap):
        """Decide next helper."""
        graph_round = int(state.get("graph_round", 0) or 0)

        if not state.get("segments"):
            return (
                SupervisorDecision(
                    action=ACTION_FINALIZE,
                    rationale="no segments produced; cannot analyze",
                    stop=True,
                ),
                "guard",
            )
        if graph_round > MAX_GRAPH_ROUNDS:
            return (
                SupervisorDecision(
                    action=ACTION_FINALIZE,
                    rationale=f"round budget exhausted (>{MAX_GRAPH_ROUNDS})",
                    stop=True,
                ),
                "guard",
            )

        legal = self._legal_actions(state)

        try:
            decision = await self._decide_with_llm(state, csg, snap, legal)
            if (
                decision is not None
                and decision.action == ACTION_FINALIZE
                and not self._ready_to_finalize(state, snap.to_dict())
            ):
                self.logger.warning(
                    "[Supervisor] LLM requested finalize before city-level refinement was satisfied; ignoring"
                )
                decision = None
            if decision is not None and decision.action in legal:
                completed = state.get("sv_completed", []) or []
                if (
                    decision.action == ACTION_ASK_SLICE
                    and "slice" in completed
                    and not snap.open_issues
                    and ACTION_GEO_SYNTHESIS in legal
                ):
                    self.logger.warning(
                        "[Supervisor] LLM repeated ask_slice with no open conflict; switching to geo_synthesis"
                    )
                    decision = SupervisorDecision(
                        action=ACTION_GEO_SYNTHESIS,
                        rationale=(
                            "slice evidence already collected; "
                            + (decision.rationale or "")[:200]
                        ),
                    )
                return decision, "llm"
            self.logger.warning(
                f"[Supervisor] LLM decision was illegal or empty (action="
                f"{getattr(decision, 'action', None)}); falling back to rule policy"
            )
        except Exception as e:
            self.logger.warning(f"[Supervisor] LLM decision failed; falling back to rule policy: {e}")

        self._coord.plan_round(snap)
        return self._decide_rule_based(state, csg, snap), "fallback"

    async def _decide_with_llm(self, state: AgentState, csg, snap, legal: List[str]):
        """Decide with llm helper."""
        brief = self._build_perception_brief(state, csg, snap, legal)
        messages = [
            SystemMessage(content=build_supervisor_msg()),
            HumanMessage(content=brief),
        ]
        result = await ainvoke_with_retry(
            langchain_llm,
            messages,
            label=f"Supervisor-r{state.get('graph_round')}",
        )
        text = parse_agent_response(result) if isinstance(result, dict) else getattr(result, "content", str(result))
        parsed = safe_json_loads_from_text(
            text,
            attempt_repair=True,
            label=f"Supervisor-r{state.get('graph_round')}",
        )
        if not isinstance(parsed, dict):
            return None
        action = str(parsed.get("action") or "").strip()
        if action not in legal:
            return None
        return SupervisorDecision(
            action=action,
            rationale=str(parsed.get("rationale") or "")[:300],
            target_slice_ids=[str(s) for s in (parsed.get("target_slice_ids") or []) if s],
            target_hyp_ids=[str(h) for h in (parsed.get("target_hyp_ids") or []) if h],
            stop=bool(parsed.get("stop")) or action in (ACTION_FINALIZE, ACTION_ACCEPT_AMBIGUITY, ACTION_ACCEPT_DEPTH_SHORTFALL),
            peer_key=parsed.get("peer_key"),
            alternatives=[str(a) for a in (parsed.get("alternatives") or []) if a],
        )

    def _build_perception_brief(self, state: AgentState, csg, snap, legal: List[str]) -> str:
        """Build perception brief helper."""
        per_hyp = snap.to_dict().get("per_hypothesis", {})
        hyp_view = []
        for hid in snap.ranking[:8]:
            a = per_hyp.get(hid, {})
            hyp_view.append(
                {
                    "id": hid,
                    "geo_path": a.get("geo_path", []),
                    "status": a.get("status"),
                    "support_count": a.get("support_count", 0),
                    "unsuppressed_refutes": len(a.get("unsuppressed_refutes") or []),
                    "suppressed_refutes": len(a.get("suppressed_refutes") or []),
                    "cue_types": a.get("cue_type_coverage", []),
                    "is_dominated": bool(a.get("is_dominated", False)),
                    "dominated_by": list(a.get("dominated_by") or []),
                }
            )
        issues_view = []
        for c in snap.open_issues[:20]:
            issues_view.append(
                {
                    "kind": c.get("kind"),
                    "key": c.get("key"),
                    "hyp_id": c.get("hyp_id"),
                    "hyp_ids": c.get("hyp_ids") or [],
                    "segment_id": c.get("segment_id"),
                    "source_slice_id": c.get("source_slice_id"),
                    "peer_key": c.get("peer_key"),
                    "refute_obs_id": c.get("refute_obs_id") or c.get("refute_id"),
                    "support_obs_ids": c.get("support_obs_ids") or [],
                    "compare_support_ids": c.get("compare_support_ids") or [],
                    "evidence_type": c.get("evidence_type"),
                    "missing_cue_types": c.get("missing_cue_types") or [],
                    "why": str(c.get("reasoning") or c.get("description") or "")[:180],
                }
            )
        slices_view = [
            {"id": s.slice_id, "keyword": s.keyword, "applied_tools": s.applied_tools}
            for s in slice_contexts(csg)[:30]
        ]
        recent_issue_counts = [
            int(entry.get("open_issues", 0) or 0)
            for entry in self._decision_log[-4:]
        ]
        
        dominance_relations = []
        # 1. Explicit HYP dominates edges
        for u, v, key, data in csg.iter_edges(keys=True, data=True):
            if data.get("active") and data.get("etype") == EdgeType.DOMINATES:
                raw = data.get("dominance_type") or data.get("dom_type") or data.get("type")
                actual_type = raw if raw else ("hyp" if data.get("induced_by_obs") else "obs")
                if actual_type == "hyp":
                    induced = data.get("induced_by_obs") or "unknown_obs"
                    reason = str(data.get("reasoning") or "")[:120]
                    dominance_relations.append(
                        f"{u} dominates {v} (explicit, induced by {induced}, reason: '{reason}')"
                    )
        # 2. Inferred hyp dominance
        for entry in getattr(snap, "inferred_hyp_dominance", []) or []:
            u = entry.get("source")
            v = entry.get("target")
            reasons = entry.get("reasons") or []
            induced_list = [r.get("induced_by_obs") for r in reasons if r.get("induced_by_obs")]
            induced_str = ", ".join(induced_list) if induced_list else "empty support"
            dominance_relations.append(
                f"{u} dominates {v} (inferred, induced by {induced_str})"
            )

        brief = {
            "round": int(state.get("graph_round", 0) or 0),
            "max_rounds": MAX_GRAPH_ROUNDS,
            "completed_phases": state.get("sv_completed", []),
            "legal_actions": legal,
            "engine": {
                "ranking_top": snap.ranking[:3],
                "should_stop": snap.should_stop,
                "stop_reason": snap.stop_reason,
                "open_issue_count": len(snap.open_issues),
                "recent_open_issue_counts": recent_issue_counts,
                "issue_trend": (
                    "increasing"
                    if len(recent_issue_counts) >= 2 and recent_issue_counts[-1] > recent_issue_counts[0]
                    else "flat_or_down"
                ),
            },
            "hypotheses": hyp_view,
            "dominance_relations": dominance_relations,
            "open_issues": issues_view,
            "slices": slices_view,
        }
        return (
            "Decide the next supervisor action from this CSG state. "
            "Return STRICT JSON only.\n\nGRAPH_STATE:\n"
            + json.dumps(brief, ensure_ascii=False, indent=2)
        )

    def _decide_rule_based(self, state: AgentState, csg, snap) -> SupervisorDecision:
        """Decide rule based helper."""
        completed = state.get("sv_completed", []) or []  # type: ignore[assignment]
        graph_round = int(state.get("graph_round", 0) or 0)

        if not state.get("hypotheses"):
            return SupervisorDecision(
                action=ACTION_GEO_BOOTSTRAP, rationale="[fallback] no hypotheses yet"
            )
        if "slice" not in completed:
            return SupervisorDecision(
                action=ACTION_ASK_SLICE,
                rationale="[fallback] initial slice analysis",
                target_slice_ids=csg.nodes_of("Slice"),
            )
        if "geo_synthesis" not in completed:
            if self._has_geo_synthesis_inputs(state):
                return SupervisorDecision(
                    action=ACTION_GEO_SYNTHESIS,
                    rationale="[fallback] synthesize evidence",
                )
            return SupervisorDecision(
                action=ACTION_GEO_BOOTSTRAP,
                rationale="[fallback] retry bootstrap — no synthesis inputs after slice",
            )
        if snap.should_stop and self._ready_to_finalize(state, snap.to_dict()):
            return SupervisorDecision(
                action=ACTION_FINALIZE, rationale=f"[fallback] converged: {snap.stop_reason}", stop=True
            )
        planner_decision = self._coord.decision_from_plan_or_stop(snap)
        if planner_decision.action != ACTION_FINALIZE or not planner_decision.stop:
            return planner_decision
        if graph_round < MAX_GRAPH_ROUNDS and "slice_refine" not in completed:
            weakened = self._weakened_hypothesis_ids(snap)
            if weakened:
                issue_slice_ids = sorted(
                    {
                        c.get("segment_id")
                        for c in snap.open_issues
                        if c.get("segment_id")
                    }
                )
                target_slice_ids = issue_slice_ids or self._target_slice_ids_for_weakened(
                    state, csg, weakened
                )
                if target_slice_ids:
                    return SupervisorDecision(
                        action=ACTION_ASK_SLICE,
                        rationale=(
                            "[fallback] re-examine slices for "
                            f"{len(weakened)} weakened hypothesis(es)"
                        ),
                        target_slice_ids=target_slice_ids,
                    )
        if self._ready_to_finalize(state, snap.to_dict()):
            return SupervisorDecision(
                action=ACTION_FINALIZE, rationale="[fallback] no actionable issues", stop=True
            )
        if graph_round >= MAX_GRAPH_ROUNDS:
            return SupervisorDecision(
                action=ACTION_FINALIZE,
                rationale=f"[fallback] round budget exhausted ({graph_round})",
                stop=True,
            )
        if "geo_synthesis" not in completed and self._has_geo_synthesis_inputs(state):
            return SupervisorDecision(
                action=ACTION_GEO_SYNTHESIS,
                rationale="[fallback] slice evidence ready — synthesize to city level",
            )
        if "geo_synthesis" in completed and not self._hypotheses_have_city(state):
            if self._has_geo_synthesis_inputs(state):
                return SupervisorDecision(
                    action=ACTION_GEO_SYNTHESIS,
                    rationale="[fallback] retry synthesis — no city-level hypotheses yet",
                )
            if self._only_fallback_hypotheses(state):
                return SupervisorDecision(
                    action=ACTION_GEO_BOOTSTRAP,
                    rationale="[fallback] retry bootstrap — synthesis completed without city",
                )
        if self._only_fallback_hypotheses(state):
            return SupervisorDecision(
                action=ACTION_GEO_BOOTSTRAP,
                rationale="[fallback] only placeholder hypotheses remain",
            )
        return SupervisorDecision(
            action=ACTION_ASK_SLICE,
            rationale="[fallback] continue slice before finalize (not city-ready)",
            target_slice_ids=csg.nodes_of("Slice"),
        )

    def _compose_slice_message(self, state: AgentState, tag: str) -> TaskMessage:
        """Compose slice message helper."""
        snap_dict = self._last_graph_snapshot or {}
        open_issues = snap_dict.get("open_issues", [])
        csg = self._csg
        focus_slice_ids = sorted(
            {c.get("segment_id") for c in open_issues if c.get("segment_id")}
        )
        last_dec = state.get("last_supervisor_decision") or {}
        decision_slice_ids = [
            str(s) for s in (last_dec.get("target_slice_ids") or []) if s
        ]
        pending_action = state.get("pending_action") or {}
        pending_slice_ids = [
            str(s) for s in (pending_action.get("slice_ids") or []) if s
        ]
        pending_target_hyp_ids = [
            str(h) for h in (pending_action.get("target_hyp_ids") or []) if h
        ]
        pending_missing_cues = [
            str(c) for c in (pending_action.get("missing_cue_types") or []) if c
        ]
        pending_intent = str(pending_action.get("intent") or "").strip()
        pending_triggered_by = str(pending_action.get("triggered_by") or "").strip()
        pending_action_value = pending_action.get("action_value")
        pending_related_issue_keys = [
            str(k) for k in (pending_action.get("related_issue_keys") or []) if k
        ]
        pending_phase = str(pending_action.get("phase") or "").strip()
        pending_success = str(pending_action.get("success_criteria") or "").strip()
        if tag == "slice_refine":
            slice_ids = focus_slice_ids or decision_slice_ids or pending_slice_ids
            target_slices = (
                slice_contexts(csg, slice_ids) if slice_ids else slice_contexts(csg)
            )
        else:
            target_slices = slice_contexts(csg)
        default_intent = (
            "Re-examine the slices that still raise unresolved issues and "
            "confirm or refute the leading hypotheses."
            if tag == "slice_refine"
            else "Explore each slice: extract clues, infer region ranges, deepen analysis; "
            "optionally evaluate bootstrap hypotheses when present."
        )
        intent = pending_intent or default_intent
        decision_target_hyp_ids = [
            str(h) for h in (last_dec.get("target_hyp_ids") or []) if h
        ]
        focus_hyp_ids = pending_target_hyp_ids or decision_target_hyp_ids
        focus_hypotheses = (
            hypo_contexts(csg, focus_hyp_ids)
            if focus_hyp_ids
            else hypo_contexts(csg)
        )
        prior_clues: List[Dict[str, Any]] = []
        for entry in state.get("slice_clues") or []:
            if isinstance(entry, dict) and entry.get("semantic_clues"):
                prior_clues.append(entry)
        input_mode = self._resolve_slice_input_mode(state, tag, None)
        exploration_goal = (
            "Infer coarse region ranges and produce clue analysis; city-level pinning is optional."
        )
        if pending_missing_cues:
            exploration_goal += " Focus on missing cue types: " + ", ".join(pending_missing_cues[:4]) + "."
        if focus_hyp_ids:
            exploration_goal += " Prioritize evidence that discriminates target hypotheses: " + ", ".join(focus_hyp_ids[:4]) + "."
        if pending_success:
            exploration_goal += " Success criteria: " + pending_success
        return TaskMessage(
            task_id=f"{tag}_r{state.get('graph_round', 0)}",
            to="slice",
            intent=intent,
            image_path=state.get("image_path", ""),
            round=int(state.get("graph_round", 0) or 0),
            capability="execute",
            phase=pending_phase,
            success_criteria=pending_success,
            triggered_by=pending_triggered_by,
            related_issue_ids=pending_related_issue_keys,
            missing_cue_types=pending_missing_cues,
            action_value=pending_action_value,
            target_slices=target_slices,
            focus_hypotheses=focus_hypotheses,
            open_issues=open_issue_contexts_from_snapshot(open_issues),
            constraints={"max_tools": 3},
            input_mode=input_mode,
            prior_clues=prior_clues,
            exploration_goal=exploration_goal,
        )

    def _segments_for_slice_task(
        self, state: AgentState, tag: str, task: Optional[Dict[str, Any]]
    ) -> tuple[List[Dict[str, Any]], str, int]:
        """Segments for slice task helper."""
        all_segments = list(state.get("segments") or [])
        if _MAX_SLICE_SEGMENTS > 0:
            all_segments = all_segments[:_MAX_SLICE_SEGMENTS]

        if tag != "slice_refine":
            return all_segments, "initial-full", 0

        task = task or {}
        target_ids = {
            s.get("slice_id")
            for s in (task.get("target_slices") or [])
            if isinstance(s, dict) and s.get("slice_id")
        }
        if not target_ids:
            return all_segments, "refine-broad-fallback", 0

        selected = [
            s for s in all_segments if _segment_slice_id(s) in target_ids
        ]
        skipped = len(all_segments) - len(selected)
        return selected, f"refine-targeted({len(selected)})", skipped

    def _mark_slice_attempts(
        self,
        state: AgentState,
        *,
        segment_ids: List[str],
        tag: str,
    ) -> None:
        if not segment_ids:
            return
        pending = state.get("pending_action") or {}
        intent = str(pending.get("intent") or "explore").strip() or "explore"
        markers = ["slice_analysis", f"pass:{tag}", f"intent:{intent}"]
        target_ids = {str(sid) for sid in segment_ids if sid}
        for segment in state.get("segments") or []:
            if not isinstance(segment, dict):
                continue
            sid = _segment_slice_id(segment)
            if sid not in target_ids:
                continue
            existing = [str(x) for x in (segment.get("applied_tools") or []) if x]
            for marker in markers:
                if marker not in existing:
                    existing.append(marker)
            segment["applied_tools"] = existing

    def _inject_graph_audit(self, results: Dict[str, Any]) -> None:
        """Inject graph audit helper."""
        try:
            results.setdefault("results", {})
            results["results"]["graph_snapshot"] = self._last_graph_snapshot
            results["results"]["csg"] = self._csg.to_dict()
            results["results"]["supervisor_decisions"] = list(self._decision_log)
            results["results"]["graph_edits"] = list(self._edit_log)
            results["results"]["graph_audit_trail"] = list(self._graph_audit_log)
            results["results"]["graph_round_snapshots"] = list(self._snapshot_log)
            distinct_rounds = sorted(
                {
                    int(entry.get("round", 0) or 0)
                    for entry in self._decision_log
                    if int(entry.get("round", 0) or 0) > 0
                }
            )
            results.setdefault("metadata", {})["graph_rounds"] = len(distinct_rounds)
            results["metadata"]["graph_decision_steps"] = len(self._decision_log)
            results["metadata"]["graph_edits_count"] = len(self._edit_log)
            results["metadata"]["dominates_edges"] = len(self._csg.dominates_pairs())
        except Exception as e:
            self.logger.warning(f"[Supervisor] Failed to inject graph audit information: {e}")

    def _build_csg_state_stats(self) -> Dict[str, Any]:
        if self._csg is None:
            return {}
        stats = dict(self._csg.stats() or {})
        action_counts: Dict[str, int] = {}
        for item in self._decision_log:
            if not isinstance(item, dict):
                continue
            nested_decision = item.get("decision")
            if not isinstance(nested_decision, dict):
                nested_decision = {}
            action = str(
                item.get("chosen_action")
                or nested_decision.get("action")
                or ""
            )
            if action:
                action_counts[action] = action_counts.get(action, 0) + 1
        stats.update(
            {
                "representation": EVIDENTIAL_STATE_MODE_CSG,
                "graph_edits": len(self._edit_log),
                "supervisor_decisions": len(self._decision_log),
                "reasoning_rounds": len(
                    {
                        int(item.get("round", 0) or 0)
                        for item in self._decision_log
                        if isinstance(item, dict)
                    }
                ),
                "geo_bootstrap_calls": int(action_counts.get(ACTION_GEO_BOOTSTRAP, 0)),
                "slice_worker_calls": int(action_counts.get(ACTION_ASK_SLICE, 0)),
                "geo_synthesis_calls": int(
                    action_counts.get(ACTION_GEO_SYNTHESIS, 0)
                ),
                "critic_calls": int(action_counts.get(ACTION_ASK_CRITIC, 0)),
                "validation_calls": 1,
            }
        )
        return stats

    def _build_chronological_state_stats(
        self,
        state: Dict[str, Any],
    ) -> Dict[str, Any]:
        stats = dict(self._chronological_context.stats())
        counts = stats.get("events_by_type") or {}
        stats.update(
            {
                "representation": self.evidential_state_mode,
                "reasoning_rounds": len(
                    {
                        int(item.get("round", 0) or 0)
                        for item in self._decision_log
                        if isinstance(item, dict)
                    }
                ),
                "geo_bootstrap_calls": int(counts.get("geo_bootstrap_result", 0) or 0),
                "slice_worker_calls": int(counts.get("slice_analysis", 0) or 0),
                "geo_synthesis_calls": int(
                    counts.get("geo_synthesis_result", 0) or 0
                ),
                "critic_calls": int(counts.get("critic_assessment", 0) or 0),
                "validation_calls": int(counts.get("validation_result", 0) or 0),
                "hypotheses_in_execution_state": len(
                    state.get("hypotheses") or []
                ),
                "graph_nodes": 0,
                "graph_edges": 0,
                "supports_edges": 0,
                "refutes_edges": 0,
                "dominates_edges": 0,
            }
        )
        return stats

    def _inject_chronological_audit(self, results: Dict[str, Any]) -> None:
        """Expose text-state audit data while keeping graph fields explicitly empty."""
        result_payload = results.setdefault("results", {})
        result_payload["chronological_evidence_context"] = (
            self._chronological_context.to_dict()
        )
        result_payload["context_round_snapshots"] = list(
            self._context_snapshot_log
        )
        result_payload["supervisor_decisions"] = list(self._decision_log)
        result_payload["csg"] = None
        result_payload["graph_snapshot"] = None
        result_payload["graph_edits"] = []
        result_payload["graph_audit_trail"] = []
        result_payload["graph_round_snapshots"] = []
        metadata = results.setdefault("metadata", {})
        metadata["graph_rounds"] = 0
        metadata["graph_decision_steps"] = 0
        metadata["graph_edits_count"] = 0
        metadata["dominates_edges"] = 0
        metadata["reasoning_rounds"] = len(
            {
                int(item.get("round", 0) or 0)
                for item in self._decision_log
                if isinstance(item, dict)
            }
        )

    def _geo_system_prompt(self, *, mode: str = "bootstrap") -> str:
        """Locator uses one shared role/base system prompt across bootstrap and synthesis."""
        base = build_locator_scout_system_msg()
        
        if (
            getattr(self, "external_tools_mode", EXTERNAL_TOOLS_MODE_FULL)
            == EXTERNAL_TOOLS_MODE_DISABLED
        ):
            return (
                self._without_external_tool_directions(base)
                + "\n\n[CONTROLLED ABLATION: NO EXTERNAL TOOLS]\n"
                "No callable tools or external knowledge sources are available. "
                "Do not request web search, reverse-image search, maps, POI lookup, "
                "geocoding, reverse geocoding, GeoCLIP, EXIF, manuals, or reference "
                "images. Infer textual locations only from the supplied target image, "
                "the five local image slices, and the CSG evidence included in the "
                "prompt. Do not use or invent latitude/longitude as evidence; set GPS "
                "fields to null if the output schema contains them. Return the required "
                "JSON directly."
            )

        if self._use_skills and self._skill_policy is not None:
            base += (
                "\n\nYou have access to installed skills (manuals). "
                "Use `read_skill_tool` to load detailed regional manuals into your knowledge. "
                "Use `inspect_ref_image_tool` to examine reference images from manuals."
            )
            base = augment_geo_task(base, self._skill_policy)
        base += (
            "\n\n<tool_discipline>\n"
            "CALLABLE TOOLS (only these exist — never invent tool names): "
            "exif_extract_tool, baidu_search_tool, geo_reasoning_tool, "
            "forward_geocode_tool, reverse_geocode_tool, "
            "geoclip_location_tool (bootstrap), map geocode tools (synthesis).\n"
            "After at most a few tool calls, output ONLY valid JSON with region_bundles — "
            "do not keep calling tools when manuals are already loaded.\n"
            "</tool_discipline>"
        )
        if self._use_skills:
            _constraint = None
            if self._constraint:
                from osint_agents import constraint as _constraint
            base += (
                "\n\n<skill_tool_discipline>\n"
                "Skill tools: read_skill_tool, inspect_ref_image_tool.\n"
                "Skill short names (geo-veg, geo-infra, geo-road, geo-plate, geo-arch, geo-urban, …) "
                "are NOT separate tools — call read_skill_tool(skill_id='geo-evidence-…') with NO ref_file "
                "to load that evidence checklist. "
                + (
                    _constraint.skill_regional_docs_hint()
                    if _constraint
                    else ""
                )
                + "</skill_tool_discipline>"
            )
        return base
    
    def _slice_system_prompt(self) -> str:
        """Slice system prompt helper."""
        base = build_locator_scout_system_msg()
        if (
            getattr(self, "external_tools_mode", EXTERNAL_TOOLS_MODE_FULL)
            == EXTERNAL_TOOLS_MODE_DISABLED
        ):
            return (
                self._without_external_tool_directions(base)
                + "\n\n[CONTROLLED ABLATION: NO EXTERNAL TOOLS]\n"
                "Analyze only the supplied slice pixels and the CSG/hypothesis context. "
                "No web, reverse-image, Wikipedia, map, POI, geocoding, OCR service, "
                "license-plate database, manual, reference-image, or other callable "
                "tool is available. Do not emit tool calls. Return the required JSON "
                "directly. A visible place name may be transcribed as an observation, "
                "but it must not be externally resolved or verified."
            )
        if self._use_skills and self._skill_policy is not None:
            base += (
                "\n\nYou have access to installed skills (manuals). "
                "Use `read_skill_tool` to load regional manuals for deeper analysis. "
                "Use `inspect_ref_image_tool` to compare with reference images."
            )
            base = augment_task_text(
                base,
                policy=self._skill_policy,
                skills_metadata_only=True,
            )
        return base

    @staticmethod
    def _without_external_tool_directions(prompt: str) -> str:
        try:
            from osint_agents import constraint
            return constraint.without_external_tool_directions(prompt)
        except ImportError:
            return str(prompt or "")

    def _geo_tools_for_bootstrap(self) -> List[Any]:
        if (
            getattr(self, "external_tools_mode", EXTERNAL_TOOLS_MODE_FULL)
            == EXTERNAL_TOOLS_MODE_DISABLED
        ):
            return []

        from osint_agents.tools.langchain_tools import (
            exif_extract_tool,
            baidu_search_tool,
            read_skill_tool,
            inspect_ref_image_tool,
            forward_geocode_tool,
            reverse_geocode_tool,
            geoclip_location_tool,
            geo_reasoning_tool,
        )

        # Skills (local manuals) are gated by _use_skills; when disabled the
        # skill-reading tools are not exposed to the locator agent.
        skills_enabled = getattr(self, "_use_skills", False)

        tools = [
            exif_extract_tool,
            baidu_search_tool,
            geo_reasoning_tool,
            forward_geocode_tool,
            reverse_geocode_tool,
        ]
        if skills_enabled:
            tools.extend([read_skill_tool, inspect_ref_image_tool])
        if geoclip_location_tool is not None:
            tools.append(geoclip_location_tool)
        return tools

    def _geo_tool_call_signature(
        self, tool_name: str, tool_args: Dict[str, Any]
    ) -> tuple[str, str]:
        """Geo tool call signature helper."""
        args = dict(tool_args or {})
        if tool_name == "read_skill_tool":
            from osint_agents.utils.skill_registry import SkillRegistry

            reg = SkillRegistry()
            read_req = reg.resolve_read_request(
                str(args.get("skill_id") or ""),
                str(args.get("ref_file")) if args.get("ref_file") else None,
            )
            args = {
                "skill_id": read_req.skill_id,
                "ref_file": read_req.ref_file,
            }
        return (
            tool_name,
            json.dumps(args, sort_keys=True, ensure_ascii=False),
        )

    async def _invoke_geo_tool(
        self,
        tools: List[Any],
        tool_call: Dict[str, Any],
        tool_exec_config: RunnableConfig,
    ) -> str:
        """Run a bound tool, or forward skill short names (geo-veg, …) to read_skill_tool."""
        tool_name = tool_call["name"]
        tool_args = tool_call.get("args") or {}
        tool = next((t for t in tools if t.name == tool_name), None)
        if tool:
            if hasattr(tool, "ainvoke"):
                return str(await tool.ainvoke(tool_args, config=tool_exec_config))
            return str(tool.invoke(tool_args, config=tool_exec_config))

        from osint_agents.utils.skill_registry import SkillRegistry
        from osint_agents.tools.langchain_tools import read_skill_tool

        skill_id = SkillRegistry().resolve_skill_id(tool_name)
        if skill_id:
            skill_args: Dict[str, Any] = {"skill_id": skill_id}
            if tool_args.get("ref_file"):
                skill_args["ref_file"] = tool_args["ref_file"]
            self.logger.info(
                f"[Locator] Alias tool '{tool_name}' -> read_skill_tool(skill_id='{skill_id}')"
            )
            if hasattr(read_skill_tool, "ainvoke"):
                return str(await read_skill_tool.ainvoke(skill_args, config=tool_exec_config))
            return str(read_skill_tool.invoke(skill_args, config=tool_exec_config))

        return (
            f"Error: Tool {tool_name} not found. "
            f"Skill manuals use short names like geo-veg — load them via "
            f"read_skill_tool(skill_id='<id from catalog>'), not as separate tools."
        )

    @staticmethod
    def _format_region_bundle_for_prompt(hyp: Dict[str, Any], idx: int) -> str:
        rb = hyp.get("region_bundle") if isinstance(hyp.get("region_bundle"), dict) else {}
        if not rb:
            loc = hyp.get("location") or {}
            chain = []
            if loc.get("state"):
                chain.append({"level": "L2", "name": loc["state"]})
            if loc.get("city"):
                chain.append({"level": "L5", "name": loc["city"]})
            rb = {
                "id": hyp.get("id") or f"rb_{idx}",
                "country": loc.get("country") or "?",
                "granularity": "?",
                "admin_chain": chain,
                "exclusions": [],
                "anchor_clues": [],
                "confidence_band": hyp.get("confidence_band", "?"),
            }
        return _fmt_rb_prompt(rb, idx)

    def _build_geo_bootstrap_user_prompt(self, state: AgentState) -> str:
        image_path = state["image_path"]
        prompt = build_geo_round0_user_prompt(image_path=image_path)
        if (
            getattr(self, "external_tools_mode", EXTERNAL_TOOLS_MODE_FULL)
            == EXTERNAL_TOOLS_MODE_DISABLED
        ):
            prompt = self._without_external_tool_directions(prompt)
            prompt += (
                "\n\n[NO-TOOLS INPUT CONTRACT]\n"
                "Use only the supplied target image and its visible content. "
                "Do not request or assume any external lookup."
            )
        n_seg = len(state.get("segments") or [])
        if n_seg:
            prompt += (
                f"\n\nVision has produced {n_seg} semantic segments "
                "(not used in geo round 0)."
            )
        return prompt

    def _build_geo_synthesis_user_prompt(
        self,
        *,
        candidates: List[Dict[str, Any]],
        evidence_pack: Dict[str, Any],
        image_path: str,
        target_hyp_ids: Optional[List[str]] = None,
        parent_hyp_id: Optional[str] = None,
    ) -> str:
        def _brief_evidence_list(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            out: List[Dict[str, Any]] = []
            for ev in items[:6]:
                normalized = self._normalize_candidate_evidence_entry(ev)
                if not normalized:
                    continue
                out.append(
                    {
                        "segment_id": normalized.get("segment_id"),
                        "observation": normalized.get("observation"),
                        "evidence_type": normalized.get("evidence_type"),
                        "strength": normalized.get("strength"),
                    }
                )
            return out

        candidates_text = "\n\n".join([
            f"Candidate {i}: {c.get('id')}\n"
            f"  Location: {', '.join([str(c.get('location', {}).get(k)) for k in ['street', 'township', 'city', 'county', 'state', 'country'] if c.get('location', {}).get(k) and str(c.get('location', {}).get(k)).lower() not in ('none', 'null')])}\n"
            f"  Source: {c.get('source', 'geo_0')}\n"
            f"  Evidence: {len(c.get('supporting_evidence', []))} support, "
            f"{len(c.get('contradicting_evidence', []))} contradict\n"
            f"  Key clues: {c.get('evidence_summary', 'N/A')[:100]}\n"
            f"  Reusable support evidence: {json.dumps(_brief_evidence_list(c.get('supporting_evidence', [])), ensure_ascii=False)}\n"
            f"  Reusable contradict evidence: {json.dumps(_brief_evidence_list(c.get('contradicting_evidence', [])), ensure_ascii=False)}"
            for i, c in enumerate(candidates)
        ])
        evidence_text = json.dumps(evidence_pack, ensure_ascii=False, indent=2)
        task_text = build_geo_round1_user_prompt(
            image_path=image_path,
            evidence_pack=evidence_text,
            rivals_text="Use discovered_candidates as additional Locator-grounded alternatives.",
            exclusions_text="Use contradicting evidence in candidates/evidence_pack rather than slice-side exclusions.",
            tool_note=(
                "No external tools are available; use only image and CSG evidence."
                if getattr(
                    self, "external_tools_mode", EXTERNAL_TOOLS_MODE_FULL
                )
                == EXTERNAL_TOOLS_MODE_DISABLED
                else "Available: OSM geocode, nearby search, map tools"
            ),
        )
        if (
            getattr(self, "external_tools_mode", EXTERNAL_TOOLS_MODE_FULL)
            == EXTERNAL_TOOLS_MODE_DISABLED
        ):
            task_text = self._without_external_tool_directions(task_text)
            task_text += (
                "\n\n[NO-TOOLS INPUT CONTRACT]\n"
                "Use only the supplied candidates, image observations, and CSG "
                "evidence. Do not request or assume external verification. Set "
                "all GPS fields to null."
            )
        request_scope = ""
        if target_hyp_ids:
            request_scope += (
                "\n[Requested Target Hypotheses]\n"
                + ", ".join([str(x) for x in target_hyp_ids[:8]])
                + "\nFocus synthesis on discriminating or refining these hypotheses first.\n"
            )
        if parent_hyp_id:
            request_scope += f"\n[Requested Parent Hypothesis]\n{parent_hyp_id}\nRefine beneath this parent when possible.\n"
        request_scope += (
            "\n[Refinement Evidence Contract]\n"
            "- Do NOT invent a refined candidate from world knowledge alone.\n"
            "- Every refined_candidate must be justified by existing observation-derived evidence already listed above.\n"
            "- Every refined_candidate must include `supporting_evidence` copied/adapted from the provided candidate evidence objects or `evidence_pack.observation_pool` objects.\n"
            "- If a parent observation should also support the child, include that evidence object explicitly under the child.\n"
            "- If no existing observation can support a child candidate, do not emit that child candidate.\n"
            "- `contradicting_evidence` is optional, but if an existing observation argues against the child, include it explicitly from the same provided evidence pools.\n"
        )
        if self._constraint:
            task_text += self._get_constraint_synthesis_prompt(candidates)
        return f"[All Candidates to Compare]\n{candidates_text}\n{request_scope}\n{task_text}"

    def _build_geo_user_prompt(self, state: AgentState) -> str:
        return self._build_geo_bootstrap_user_prompt(state)

    def _build_slice_user_prompt(
        self,
        state: AgentState,
        *,
        round: int,
        segment_id: str,
        slice_image_path: str,
        keyword: str,
        hypotheses: List[Dict[str, Any]],
        input_mode: str = "image_slice",
    ) -> str:
        task = state.get("slice_task") or {}
        task_intent = str(task.get("intent") or "").strip()
        missing_cue_types = [str(x) for x in (task.get("missing_cue_types") or []) if x]
        triggered_by = str(task.get("triggered_by") or "").strip()
        task_phase = str(task.get("phase") or "").strip()
        success_criteria = str(task.get("success_criteria") or "").strip()
        related_issue_ids = [str(x) for x in (task.get("related_issue_ids") or []) if x]
        focus_hyp_ids: List[str] = []
        for item in (task.get("focus_hypotheses") or []):
            if isinstance(item, dict):
                hyp_id = str(item.get("hyp_id") or "")
            else:
                hyp_id = str(getattr(item, "hyp_id", "") or "")
            if hyp_id:
                focus_hyp_ids.append(hyp_id)
        hypotheses_text = self._format_hypotheses_text_for_slice(hypotheses)
        prior_clues_text = self._aggregate_prior_clues_text(
            state, exclude_segment_id=segment_id if input_mode == "hybrid" else None
        )
        prior_clues_section = ""
        if input_mode in ("hybrid", "prior_clues") and prior_clues_text != "(no prior clues yet)":
            prior_clues_section = (
                "[Prior Semantic Clues from Other Slices]\n" + prior_clues_text
            )
        issue_guidance = ""
        if task_intent or missing_cue_types or focus_hyp_ids or triggered_by:
            lines = ["[Current Issue Guidance]"]
            if task_phase:
                lines.append(f"- Agenda phase: {task_phase}")
            if task_intent:
                lines.append(f"- Requested intent: {task_intent}")
            if missing_cue_types:
                lines.append(
                    "- Missing cue types to prioritize: "
                    + ", ".join(missing_cue_types[:6])
                )
            if focus_hyp_ids:
                lines.append(
                    "- Focus on observations that help discriminate: "
                    + ", ".join(focus_hyp_ids[:6])
                )
            if related_issue_ids:
                lines.append(
                    "- Related issue bundle: " + ", ".join(related_issue_ids[:6])
                )
            if triggered_by:
                lines.append(f"- Triggered by issue/action: {triggered_by}")
            if success_criteria:
                lines.append(f"- Success criteria: {success_criteria}")
            issue_guidance = "\n".join(lines)
        holistic_guidance = ""
        if (
            normalize_local_evidence_mode(state.get("local_evidence_mode"))
            == LOCAL_EVIDENCE_MODE_HOLISTIC
        ):
            holistic_guidance = (
                "[Holistic Full-Image Scope]\n"
                "This is the complete original image, not a detector crop. Scan the whole frame once "
                "for text/signs/numbers, license plates and vehicle markings, roads, buildings, "
                "infrastructure, vegetation, terrain, water, weather, and spatial relationships "
                "between cues. Preserve global context, but keep the same observation-only output "
                "contract and do not judge candidate regions.\n\n"
            )
        return (
            f"round={round} | mode=OBSERVATION COLLECTION | input_mode={input_mode}\n"
            f"Segment ID: {segment_id}\n"
            f"Slice path: {slice_image_path or '(no image - clue-only mode)'}\n"
            f"Detected object: {keyword or 'Not identified'}\n\n"
            "The candidate region bundles below are CONTEXT ONLY.\n"
            "Do not output candidate_evaluations, region_edges, rival_hypotheses, or hard_exclusions.\n"
            "Your only job is to produce observation-layer output for Locator.\n\n"
            "[Region Bundles for Context Only]\n"
            f"{hypotheses_text}\n\n"
            f"{issue_guidance}\n\n"
            f"{holistic_guidance}"
            f"{prior_clues_section}\n\n"
            "Return JSON with exactly these top-level fields:\n"
            "- segment_id\n"
            "- keyword\n"
            "- semantic_clues\n"
            "- entity_mentions\n"
            "- grounding_hints\n\n"
            "Rules:\n"
            "- Observe first. Do not judge which candidate is supported.\n"
            "- You may normalize a clue locally, such as identifying text as a store name, road name, landmark label, brand, or searchable entity.\n"
            "- You may record raw tool findings, such as that a map/tool search returned a POI, address, or listing.\n"
            "- Do not convert those findings into region judgments, candidate judgments, or statements like 'more likely south/coastal/province X/city Y'.\n"
            "- If you include `reasoning`, keep it local: what the clue refers to, whether OCR is uncertain, or why the entity is worth grounding later.\n"
            "- `reasoning` must not explain why the clue supports or contradicts a province, city, macro-region, or candidate.\n"
            "- Prefer amap_place_search_tool for localized storefront/POI names.\n"
            "- If OCR is garbled, keep it as weak text clue instead of forcing a location claim.\n"
            "- Use tools to verify observation details, but do not turn tool outputs into final location decisions.\n"
        )
        prompt = build_slice_round0_user_prompt(
            input_mode=input_mode,
            segment_id=segment_id,
            slice_path=slice_image_path or "(no image — clue-only mode)",
            keyword=keyword or "Not identified",
            prior_clues_section=prior_clues_section,
            hypotheses_text=hypotheses_text,
        )
        if (
            getattr(self, "external_tools_mode", EXTERNAL_TOOLS_MODE_FULL)
            == EXTERNAL_TOOLS_MODE_DISABLED
        ):
            prompt = self._without_external_tool_directions(prompt)
            prompt += (
                "\n\n[NO-TOOLS INPUT CONTRACT]\n"
                "Use only the supplied slice pixels, prior observations, and CSG "
                "candidate context. Do not request or assume external lookup."
            )
        return prompt

    def _generate_location_key(self, location: Dict[str, Any]) -> str:
        """Generate location key helper."""
        country = (location.get("country") or "Unknown").lower().replace(" ", "")
        state = (location.get("state") or "").lower().replace(" ", "")
        city = (location.get("city") or "").lower().replace(" ", "")
        county = (location.get("county") or "").lower().replace(" ", "")
        township = (location.get("township") or "").lower().replace(" ", "")
        street = (location.get("street") or "").lower().replace(" ", "")
        
        for suffix in ["province", "region", "area", "district"]:
            state = state.replace(suffix, "").strip()
            city = city.replace(suffix, "").strip()
            county = county.replace(suffix, "").strip()
        
        parts = [country]
        for value in (state, city, county, township, street):
            if value:
                parts.append(value)
        return "/".join(parts)

    def _deduplicate_candidates_by_location(
        self, candidates: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Deduplicate candidates by location helper."""
        location_groups: Dict[str, Dict] = {}
        
        for cand in candidates:
            if not isinstance(cand, dict):
                continue
                
            region_bundle = cand.get("region_bundle", {})
            location = cand.get("location", {})
            
            if not location and region_bundle:
                location = {
                    "country": region_bundle.get("country"),
                    "state": region_bundle.get("admin_chain", [{}])[1].get("name") if len(region_bundle.get("admin_chain", [])) > 1 else None,
                    "city": region_bundle.get("admin_chain", [{}])[2].get("name") if len(region_bundle.get("admin_chain", [])) > 2 else None,
                }
            
            loc_key = self._generate_location_key(location)
            
            if loc_key not in location_groups:
                location_groups[loc_key] = {
                    **cand,
                    "_merged_sources": [cand.get("id", "unknown")],
                    "_all_evidence": {
                        "supporting": list(cand.get("supporting_evidence", [])),
                        "contradicting": list(cand.get("contradicting_evidence", []))
                    }
                }
            else:
                existing = location_groups[loc_key]
                existing["_merged_sources"].append(cand.get("id", "unknown"))
                
                existing["_all_evidence"]["supporting"].extend(
                    cand.get("supporting_evidence", [])
                )
                existing["_all_evidence"]["contradicting"].extend(
                    cand.get("contradicting_evidence", [])
                )
                
                existing_conf = existing.get("confidence", 0)
                new_conf = cand.get("confidence", 0)
                if new_conf > existing_conf:
                    existing["confidence"] = new_conf
                    existing["confidence_band"] = cand.get("confidence_band")
        
        result = []
        for loc_key, merged in location_groups.items():
            merged["supporting_evidence"] = merged["_all_evidence"]["supporting"]
            merged["contradicting_evidence"] = merged["_all_evidence"]["contradicting"]
            merged["sources"] = merged["_merged_sources"]
            del merged["_merged_sources"]
            del merged["_all_evidence"]
            result.append(merged)
        
        self.logger.info(
            f"[Location Deduplication] {len(candidates)} candidates → {len(result)} unique locations"
        )
        return result

    @staticmethod
    def _normalize_clue_index(idx: Any, n_clues: int) -> Optional[int]:
        """Normalize clue index helper."""
        if isinstance(idx, bool) or n_clues <= 0:
            return None
        if isinstance(idx, int):
            i = idx
        elif isinstance(idx, float) and idx == int(idx):
            i = int(idx)
        elif isinstance(idx, str):
            s = idx.strip()
            if not s.isdigit():
                return None
            i = int(s)
        else:
            return None
        return i if 0 <= i < n_clues else None

    def _merge_slice_evidence_into_candidates(
        self,
        candidates: List[Dict[str, Any]],
        slice_clues: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Merge slice evidence into candidates helper."""
        cand_map = {c.get("id", f"cand_{i}"): i for i, c in enumerate(candidates)}
        
        def _resolve_candidate(cid: Any) -> Optional[Dict[str, Any]]:
            if cid is None:
                return None
            if isinstance(cid, int):
                if 0 <= cid < len(candidates):
                    return candidates[cid]
                return None
            cid_str = str(cid).strip()
            if cid_str in cand_map:
                return candidates[cand_map[cid_str]]
            # Fallback 1: match trailing digits (e.g. rb_0, refined_0, cand_0 -> index 0)
            import re
            match = re.search(r'\d+$', cid_str)
            if match:
                idx = int(match.group())
                if 0 <= idx < len(candidates):
                    return candidates[idx]
            # Fallback 2: case-insensitive match
            for k, idx in cand_map.items():
                if k.lower() == cid_str.lower():
                    return candidates[idx]
            return None
        
        for clue_entry in slice_clues:
            if not isinstance(clue_entry, dict):
                continue
                
            segment_id = clue_entry.get("segment_id", "unknown")
            
            for eval_info in clue_entry.get("candidate_evaluations", []):
                if not isinstance(eval_info, dict):
                    continue
                    
                cand_id = eval_info.get("candidate_id")
                cand = _resolve_candidate(cand_id)
                if cand is None:
                    continue
                
                assessment = eval_info.get("overall_assessment", "neutral")
                matching_clues = eval_info.get("matching_clues", [])
                contradicting_clues = eval_info.get("contradicting_clues", [])
                
                semantic_clues = clue_entry.get("semantic_clues", [])
                
                n_clues = len(semantic_clues)
                for raw_idx in matching_clues:
                    clue_idx = self._normalize_clue_index(raw_idx, n_clues)
                    if clue_idx is None:
                        continue
                    clue = semantic_clues[clue_idx]
                    evidence_obj = {
                        "segment_id": segment_id,
                        "observation": clue.get("observation", ""),
                        "evidence_type": clue.get("dimension", "other"),
                        "strength": clue.get("strength", "weak"),
                        "reasoning": f"From slice analysis: {eval_info.get('key_findings', '')}",
                    }
                    cand.setdefault("supporting_evidence", []).append(evidence_obj)

                for raw_idx in contradicting_clues:
                    clue_idx = self._normalize_clue_index(raw_idx, n_clues)
                    if clue_idx is None:
                        continue
                    clue = semantic_clues[clue_idx]
                    evidence_obj = {
                        "segment_id": segment_id,
                        "observation": clue.get("observation", ""),
                        "evidence_type": clue.get("dimension", "other"),
                        "strength": clue.get("strength", "weak"),
                        "reasoning": f"Contradiction from slice analysis: {eval_info.get('key_findings', '')}",
                    }
                    cand.setdefault("contradicting_evidence", []).append(evidence_obj)
            
            for edge in clue_entry.get("region_edges", []):
                if not isinstance(edge, dict):
                    continue
                    
                cand_id = edge.get("region_bundle_id") or edge.get("hypothesis_index")
                cand = _resolve_candidate(cand_id)
                if cand is None:
                    continue
                
                semantic_clues = clue_entry.get("semantic_clues", [])
                clue_idx = self._normalize_clue_index(
                    edge.get("clue_index", 0), len(semantic_clues)
                )
                if clue_idx is None:
                    continue
                clue = semantic_clues[clue_idx]
                evidence_obj = {
                    "segment_id": segment_id,
                    "observation": clue.get("observation", ""),
                    "evidence_type": clue.get("dimension", "other"),
                    "strength": edge.get("strength", clue.get("strength", "weak")),
                    "reasoning": edge.get("reasoning", ""),
                    "alternative_explanations": edge.get(
                        "alternative_explanations", []
                    ),
                }

                if edge.get("effect") == "support":
                    cand.setdefault("supporting_evidence", []).append(evidence_obj)
                elif edge.get("effect") == "contradict":
                    cand.setdefault("contradicting_evidence", []).append(evidence_obj)

        return candidates

    def _log_structured(
        self, *, phase: str, agent_kind: str, result: Dict[str, Any]
    ) -> None:
        log_agent_structured_result(
            phase=phase,
            agent_kind=agent_kind,
            logger=self.logger,
            result=result,
        )

    def _apply_geo_round0(
        self, state: AgentState, analysis_text: str, *, log_source: str = "parse"
    ) -> None:
        """Apply Geo Round 0 results: extract region_bundles and convert to hypotheses."""
        bootstrap = parse_geo_bootstrap_response(analysis_text)
        parsed = bootstrap.parsed
        validation_errors: List[str] = []

        if parsed:
            self.logger.info(f"[Locator r0] Parsed keys: {list(parsed.keys())}")
        else:
            self.logger.warning("[Locator r0] Failed to parse JSON from response")

        if bootstrap.region_bundles:
            valid_new_bundles = [
                b for b in bootstrap.region_bundles
                if isinstance(b, dict) and (b.get("id") or b.get("admin_chain") or b.get("location"))
            ]
            if self._constraint:
                aligned_bundles = []
                for b in valid_new_bundles:
                    aligned_b = self._align_bundle_with_constraint_divisions(b)
                    if len(aligned_b.get("admin_chain", [])) >= 2:
                        aligned_bundles.append(aligned_b)
                bootstrap.region_bundles = aligned_bundles
                bootstrap.hypotheses = bundles_to_hypotheses(aligned_bundles)
            else:
                bootstrap.region_bundles = valid_new_bundles
                bootstrap.hypotheses = bundles_to_hypotheses(valid_new_bundles)

            # Override LLM-estimated gps with table/amap coords (constraint no-op otherwise)
            self._resolve_hypotheses_gps(bootstrap.hypotheses)

            if bootstrap.region_bundles:
                self.logger.info(f"[Locator r0] Found {len(bootstrap.region_bundles)} valid region bundles (source={bootstrap.source})")
                validation_errors = validate_region_bundles(bootstrap.region_bundles, round_num=0)
                if validation_errors:
                    self.logger.warning(
                        "[Locator r0] region_bundles validation note: %s",
                        "; ".join(validation_errors[:6]),
                    )
                
                existing_bundles = state.get("region_bundles") or []
                existing_ids = {str(eb.get("id")).lower() for eb in existing_bundles if eb.get("id")}
                
                merged_bundles = list(existing_bundles)
                for nb in bootstrap.region_bundles:
                    nb_id = str(nb.get("id") or "")
                    if not nb_id or nb_id.lower() not in existing_ids:
                        merged_bundles.append(nb)
                        if nb_id:
                            existing_ids.add(nb_id.lower())
                state["region_bundles"] = merged_bundles
                
                if isinstance(parsed, dict):
                    prev_meta = state.get("geo_bootstrap_meta") or {}
                    prev_eliminated = list(prev_meta.get("eliminated_region_ids") or [])
                    new_eliminated = list(parsed.get("eliminated_region_ids") or [])
                    merged_eliminated = sorted(list(set(prev_eliminated + new_eliminated)))
                    
                    state["geo_bootstrap_meta"] = {
                        "round": 0,
                        "synthesis_summary": parsed.get("synthesis_summary") or prev_meta.get("synthesis_summary") or "",
                        "eliminated_region_ids": merged_eliminated,
                    }
                # Persist shared bootstrap_observations pool for CSG projection
                if bootstrap.bootstrap_observations:
                    existing_so = state.get("bootstrap_observations") or []
                    existing_so_ids = {str(so.get("id")) for so in existing_so if so.get("id")}
                    for so in bootstrap.bootstrap_observations:
                        if so.get("id") and so["id"] not in existing_so_ids:
                            existing_so.append(so)
                            existing_so_ids.add(so["id"])
                    state["bootstrap_observations"] = existing_so
                    self.logger.info(
                        f"[Locator r0] Stored {len(bootstrap.bootstrap_observations)} bootstrap_observations "
                        f"({len(state['bootstrap_observations'])} total in state)"
                    )
                self.logger.info(f"[Locator r0] Converted to {len(bootstrap.hypotheses)} hypotheses")
                self._update_state_with_hypotheses(state, bootstrap.hypotheses, bootstrap_round=True)
            self._log_structured(
                phase=f"Locator-r0-{log_source}",
                agent_kind="geo",
                result={
                    "round": 0,
                    "source": log_source,
                    "parse_source": bootstrap.source,
                    "parsed_keys": list(parsed.keys()) if isinstance(parsed, dict) else [],
                    "region_bundles": [
                        summarize_region_bundle(b) for b in bootstrap.region_bundles
                    ],
                    "hypotheses": [
                        summarize_hypothesis(h) for h in (state.get("hypotheses") or bootstrap.hypotheses)
                    ],
                    **(
                        {"validation_errors": validation_errors[:8]}
                        if validation_errors
                        else {}
                    ),
                    **(
                        {k: parsed[k] for k in ("synthesis_summary", "eliminated_region_ids") if k in parsed}
                        if isinstance(parsed, dict)
                        else {}
                    ),
                    "raw_preview": truncate_text(analysis_text, 600),
                },
            )
            return

        if bootstrap.hypotheses:
            self.logger.info(
                f"[Locator r0] Fallback: parsed {len(bootstrap.hypotheses)} hypotheses from legacy format"
            )
            self._update_state_with_hypotheses(state, bootstrap.hypotheses)
            self._log_structured(
                phase=f"Locator-r0-{log_source}-candidates-fallback",
                agent_kind="geo",
                result={
                    "round": 0,
                    "source": f"{log_source}-candidates-fallback",
                    "parse_source": bootstrap.source,
                    "hypotheses": [
                        summarize_hypothesis(h) for h in (state.get("hypotheses") or bootstrap.hypotheses)
                    ],
                    "raw_preview": truncate_text(analysis_text, 600),
                },
            )
            return

        self.logger.warning("[Locator r0] No region_bundles found in response")
        preview = analysis_text[:800] if analysis_text else "(empty)"
        self.logger.debug(f"[Locator r0] Response preview: {preview}...")

        self.logger.error("[Locator r0] Failed to extract any hypotheses from response")
        # Do NOT insert a fallback "Unknown" hypothesis. A placeholder hypothesis
        # pollutes the CSG and can be picked downstream as a degenerate final
        # location, derailing the rest of the flow. Leaving hypotheses empty is
        # correct: _legal_actions() then returns [geo_bootstrap, finalize] and
        # _decide_rule_based() chooses geo_bootstrap ("no hypotheses yet"), so the
        # next round can re-run bootstrap and try again.
        state["hypotheses"] = []
        state["level"] = 0
        self.logger.warning(
            "[Locator r0] No fallback inserted; hypotheses left empty (next round may re-bootstrap)"
        )
        self._log_structured(
            phase=f"Locator-r0-{log_source}-empty-no-fallback",
            agent_kind="geo",
            result={
                "round": 0,
                "source": f"{log_source}-empty-no-fallback",
                "hypotheses": [],
                "raw_preview": truncate_text(analysis_text, 600),
            },
        )

    def _message_content_str(self, content: Any) -> str:
        if isinstance(content, list):
            return " ".join(
                c.get("text", "")
                for c in content
                if isinstance(c, dict) and "text" in c
            ).strip()
        if content is None:
            return ""
        return str(content).strip()

    def _geo_round0_analysis_text(self, messages: List[Any], final_response: Any) -> str:
        """Prefer AIMessage JSON over trailing ToolMessage errors after tool loops."""
        for m in reversed(messages or []):
            if not isinstance(m, AIMessage):
                continue
            text = self._message_content_str(getattr(m, "content", ""))
            if text and "region_bundles" in text:
                return text
        if final_response is not None:
            text = self._message_content_str(getattr(final_response, "content", ""))
            if text and not text.strip().startswith("Error:"):
                return text
        ai_messages = [m for m in messages if isinstance(m, AIMessage)]
        if ai_messages:
            return parse_agent_response({"messages": ai_messages})
        return parse_agent_response({"messages": messages})


    def _segments_from_vision_agent_output(
        self, parsed: Any, image_path: Optional[str] = None, img_id: Optional[str] = None,
        diag: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Segments from vision agent output helper."""
        if diag is not None:
            diag["parsed_is_dict"] = isinstance(parsed, dict)
            diag["parsed_type"] = type(parsed).__name__
            diag["semantic_parts_count"] = None
            diag["raw_segments_count"] = None
            diag["parts_total"] = 0
            diag["dropped_no_path_no_bbox"] = 0
            diag["parts_with_bbox"] = 0
            diag["crop_ok"] = 0
            diag["crop_failed"] = 0
            diag["dropped_details"] = []
            diag["return_reason"] = None
        if not isinstance(parsed, dict):
            if diag is not None:
                diag["return_reason"] = "parsed is not a dict (model output not valid JSON / parse failed)"
            return []

        def _is_placeholder(v: Any) -> bool:
            return (
                not isinstance(v, str)
                or not v.strip()
                or v.strip().lower() in ("n/a", "null", "none", "/dev/null")
            )

        def _bbox_to_pixels(bbox: Any, wh: Any) -> Optional[List[int]]:
            """Normalize a bbox to integer pixel coords on the original image.

            Detects common VLM mistakes (0–1 normalized coords) and rescales.
            crop_slices_from_bboxes additionally clamps to image bounds.
            """
            if not (isinstance(bbox, list) and len(bbox) == 4):
                return None
            try:
                vals = [float(x) for x in bbox]
            except (TypeError, ValueError):
                return None
            try:
                w, h = int(wh[0]), int(wh[1])
            except Exception:
                return None
            if w <= 0 or h <= 0:
                return None
            mx = max(vals)
            if all(0.0 <= v <= 1.0 for v in vals):
                # 0–1 normalized coordinates
                vals = [vals[0] * w, vals[1] * h, vals[2] * w, vals[3] * h]
            elif mx <= 1000 and (w > 1000 or h > 1000):
                # Qwen-VL style 0–1000 normalized coordinates (1000 = full extent).
                # Only rescale when the image is larger than 1000px, otherwise the
                # values are likely already original pixels on a small image.
                vals = [vals[0] / 1000.0 * w, vals[1] / 1000.0 * h,
                        vals[2] / 1000.0 * w, vals[3] / 1000.0 * h]
            # else: assume original pixel coordinates
            return [int(round(v)) for v in vals]

        src_image = image_path if (image_path and os.path.exists(image_path)) else None

        out: List[Dict[str, Any]] = []

        semantic_parts = parsed.get("semantic_parts")
        if diag is not None:
            diag["semantic_parts_count"] = len(semantic_parts) if isinstance(semantic_parts, list) else None
        if isinstance(semantic_parts, list) and semantic_parts:
            img_wh: Any = None

            def _get_wh() -> Any:
                nonlocal img_wh
                if img_wh is None and src_image:
                    try:
                        from PIL import Image as _PILImage
                        img_wh = _PILImage.open(src_image).size
                    except Exception:
                        img_wh = (0, 0)
                return img_wh

            crop_inputs: List[Dict[str, Any]] = []  # {id, bbox, keyword}
            crop_indices: List[int] = []

            for part in semantic_parts:
                if not isinstance(part, dict):
                    continue
                if diag is not None:
                    diag["parts_total"] += 1
                save_path = part.get("save_path")
                crop_bbox: Optional[List[int]] = None
                if _is_placeholder(save_path) or not os.path.exists(save_path):
                    # No real file -> try to crop this part's bbox from the source image
                    bbox = part.get("bbox")
                    wh = _get_wh() if (src_image and isinstance(bbox, list) and len(bbox) == 4) else None
                    crop_bbox = _bbox_to_pixels(bbox, wh) if wh else None
                    if crop_bbox is not None and diag is not None:
                        diag["parts_with_bbox"] += 1
                    if not crop_bbox:
                        pid = (part.get("part_id") or "").strip()
                        self.logger.warning(
                            f"[VisionAgent] part {pid} has no usable save_path({save_path!r}) and no valid bbox; "
                            f"skipped (not substituting the full image)"
                        )
                        if diag is not None:
                            diag["dropped_no_path_no_bbox"] += 1
                            if len(diag["dropped_details"]) < 20:
                                diag["dropped_details"].append({
                                    "part_id": pid,
                                    "save_path": save_path,
                                    "bbox": bbox,
                                    "reason": "no usable save_path and no valid bbox",
                                })
                        continue
                    save_path = None  # filled after batch crop

                part_id = (part.get("part_id") or "").strip()
                seg_id = part_id if part_id else f"part_{len(out)}"
                keyword = (part.get("semantic_label_en") or "").strip()
                row: Dict[str, Any] = {
                    "id": seg_id,
                    "save_path": save_path,
                    "keyword": keyword,
                }
                for k in ("clue_category", "scene_layer", "segment_ids", "bbox", "notes"):
                    if k in part:
                        row[k] = part[k]
                out.append(row)
                if crop_bbox is not None:
                    crop_inputs.append({"id": seg_id, "bbox": crop_bbox, "keyword": keyword})
                    crop_indices.append(len(out) - 1)

            # Batch-crop bbox-only parts into real cropped image files
            if crop_inputs:
                try:
                    from osint_agents.tools.segmenter import crop_slices_from_bboxes
                    res = crop_slices_from_bboxes(
                        image_path=src_image, slices=crop_inputs, image_id=img_id
                    )
                    save_by_id = {
                        r.get("id"): r.get("save_path")
                        for r in (res or [])
                        if isinstance(r, dict) and r.get("save_path")
                    }
                    for idx, ci in zip(crop_indices, crop_inputs):
                        out[idx]["save_path"] = save_by_id.get(ci["id"])
                    n_ok = sum(1 for idx in crop_indices if out[idx].get("save_path"))
                    if diag is not None:
                        diag["crop_ok"] = n_ok
                        diag["crop_failed"] = len(crop_indices) - n_ok
                    self.logger.info(
                        f"[VisionAgent] Cropped by bbox: {len(crop_inputs)} part(s) -> {n_ok} real slice(s)"
                    )
                except Exception as e:
                    self.logger.warning(f"[VisionAgent] Batch bbox cropping failed: {e}")
                    if diag is not None:
                        diag["crop_failed"] = len(crop_indices)
                        diag["crop_exception"] = str(e)
                # Drop rows whose crop failed (no real file to back them)
                out = [r for r in out if r.get("save_path")]

            if len(out) > self.vision_target_parts:
                self.logger.info(
                    f"[VisionAgent] Trimming semantic parts from {len(out)} to {self.vision_target_parts}"
                )
                out = out[: self.vision_target_parts]
            if diag is not None and not out:
                if diag["parts_total"] == 0:
                    diag["return_reason"] = "semantic_parts list had no dict entries"
                elif diag["dropped_no_path_no_bbox"] == diag["parts_total"]:
                    diag["return_reason"] = "every semantic_part lacked a real save_path AND a valid bbox"
                elif diag.get("crop_failed", 0) and diag.get("crop_ok", 0) == 0 and diag["parts_with_bbox"] > 0:
                    diag["return_reason"] = "all bbox parts failed to crop into real files"
                else:
                    diag["return_reason"] = "semantic_parts present but all parts were dropped (no valid save_path/crop)"
            return out

        raw_segments = parsed.get("segments")
        if diag is not None:
            diag["raw_segments_count"] = len(raw_segments) if isinstance(raw_segments, list) else None
        if isinstance(raw_segments, list) and raw_segments:
            seg_total = 0
            seg_dropped = 0
            for i, seg in enumerate(raw_segments):
                if not isinstance(seg, dict):
                    continue
                seg_total += 1
                save_path = seg.get("save_path")
                if not save_path or not os.path.exists(save_path):
                    seg_dropped += 1
                    continue
                out.append(
                    {
                        "id": seg.get("id", f"seg_{i}"),
                        "save_path": save_path,
                        "keyword": (seg.get("keyword") or ""),
                    }
                )
            if len(out) > self.vision_target_parts:
                self.logger.info(
                    f"[VisionAgent] Trimming fallback segments from {len(out)} to {self.vision_target_parts}"
                )
                out = out[: self.vision_target_parts]
            if diag is not None and not out:
                diag["return_reason"] = (
                    f"fallback 'segments' path: {seg_dropped}/{seg_total} segments had no existing save_path"
                )
            return out

        if diag is not None and not out:
            diag["return_reason"] = (
                "neither 'semantic_parts' nor 'segments' is a non-empty list "
                "(model returned no parseable regions)"
            )
        return out

    async def _local_evidence_view_node(self, state: AgentState) -> AgentState:
        """Route bootstrap to the configured local-evidence discovery strategy."""
        mode = normalize_local_evidence_mode(
            state.get("local_evidence_mode") or self.local_evidence_mode
        )
        if mode != self.local_evidence_mode:
            raise ValueError(
                "State local_evidence_mode does not match coordinator mode: "
                f"state={mode!r}, coordinator={self.local_evidence_mode!r}"
            )
        state["local_evidence_mode"] = mode
        if mode == LOCAL_EVIDENCE_MODE_HOLISTIC:
            return await self._holistic_view_node(state)
        return await self._vision_node(state)

    async def _holistic_view_node(self, state: AgentState) -> AgentState:
        """Expose the original image as one full-frame Slice without detection."""
        image_path = str(state.get("image_path") or "")
        if not image_path or not os.path.isfile(image_path):
            raise FileNotFoundError(f"Image does not exist: {image_path}")
        from PIL import Image

        with Image.open(image_path) as image:
            width, height = image.size
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid image dimensions for holistic view: {image_path}")

        state["segments"] = [
            {
                "id": "holistic_full_image",
                "save_path": os.path.abspath(image_path),
                "bbox": [0, 0, int(width), int(height)],
                "keyword": "holistic_scene_all_geo_cues",
                "visual_scope": "whole_image",
                "scene_layer": "full_scene",
                "clue_category": "other_geo_evidence",
                "applied_tools": [],
            }
        ]
        state["total_segments"] = 1
        self.logger.info(
            "[HolisticEvidence] Using original image as one full-frame Slice (%sx%s); "
            "VisionAgent/YOLO/cropping skipped",
            width,
            height,
        )
        return state

    async def _vision_node(self, state: AgentState) -> AgentState:
        """Vision node helper."""
        self.logger.info(f"[VisionAgent] Starting image analysis: {state['image_path']}")

        # Diagnostics captured for the failure dump (populated in try / except).
        final_text: Optional[str] = None
        parsed: Any = None
        vision_diag: Dict[str, Any] = {}
        exc_traceback: Optional[str] = None
        exc_repr: Optional[str] = None
        vision_result: Any = None  # agent ainvoke result -> tool-call trace for the dump

        try:
            image_path = state["image_path"]
            img_id = state["IMG_ID"]

            agent_json = _vision_agent_results_path(img_id)
            if getattr(self, "_force_fresh_vision", False):
                # Benchmark runs want a fresh segmentation every time — never reuse
                # a previous run's cached slices for this image.
                self.logger.info(
                    f"[VisionAgent] force_fresh_vision=True; bypassing cache {agent_json} and rerunning Vision"
                )
            elif os.path.isfile(agent_json):
                try:
                    with open(agent_json, "r", encoding="utf-8") as f:
                        cached = json.load(f)
                    if isinstance(cached, dict):
                        parsed = cached.get("parsed")
                        segments = self._segments_from_vision_agent_output(parsed, image_path=image_path, img_id=img_id)
                        if segments:
                            state["segments"] = segments
                            state["total_segments"] = len(segments)
                            self.logger.info(
                                f"[VisionAgent] Cache hit {agent_json}; skipped vision_agent call, "
                                f"got {len(segments)} semantic slice(s) with verified paths"
                            )
                            self.logger.info(
                                "[VisionAgent] No LLM reasoning trace for this run because the cache was hit. "
                                "Delete the cached JSON and rerun to capture a full trace."
                            )
                            return state
                        # A cache that yields 0 segments is stale/degraded (e.g.
                        # every part's save_path is missing or the file no longer
                        # exists). Ignore it and fall through to a fresh vision
                        # run instead of finalizing with no segments.
                        self.logger.warning(
                            f"[VisionAgent] Cache {agent_json} parsed 0 slices "
                            f"(missing save_path or file does not exist); ignoring cache and rerunning Vision"
                        )
                except Exception as e:
                    self.logger.warning(
                        f"[VisionAgent] Failed to read {agent_json}; rerunning Vision: {e}"
                    )

            image_data_url = prepare_image_for_locator(image_path)

            task_text = (
                "Task (semantic decomposition for OSINT geolocation): decompose this image into "
                "named semantic parts (semantic_parts schema in system message).\n"
                f"Image path: {image_path}\n"
                f"Image id: {img_id}\n"
                "Use tools per workflow: yolo_segment_tool once -> vision_detect_tool on each seg_path you keep -> "
                "select/merge the most geo-discriminative crops.\n"
                "Return ONLY valid JSON with semantic_parts (see system output schema).\n"
                "HARD RULES:\n"
                f"- Output EXACTLY {self.vision_target_parts} semantic_parts — this count is mandatory.\n"
                f"- If yolo_segment_tool returns fewer than {self.vision_target_parts} crops (or none, e.g. natural scenes with no "
                f"COCO objects), you MUST add object-free semantic regions to reach {self.vision_target_parts}, each with a real "
                "`bbox` in ORIGINAL-image pixel coordinates (the backend crops the bbox into a file for you).\n"
                "- Every part MUST carry EITHER a real `save_path` (a seg_path/enhanced_path from tools) "
                "OR a `bbox`. Never leave both empty; never use placeholders like /dev/null/N/A/null.\n"
                "- Ensure foreground/midground/background coverage.\n"
                f"- FINAL ANSWER must be {{\"semantic_parts\":[...]}} with exactly {self.vision_target_parts} parts. Do NOT echo "
                "vision_detect_tool's {\"keyword\",\"clarity_score\",\"geo_importance\",\"geo_relevant\"} "
                "object as your final answer — that is a per-crop intermediate, not the answer.\n"
            )

            messages = [
                HumanMessage(
                    content=[
                        {"type": "image_url", "image_url": {"url": image_data_url}},
                        {"type": "text", "text": task_text},
                    ]
                )
            ]
            config = merge_with_graph_config(
                {
                    "run_name": f"VisionAgent-{img_id}",
                    "tags": ["vision_agent", "plan_workflow", "agentic_slicing"],
                    "metadata": {"image_path": image_path, "image_id": img_id},
                    # [VisionDiag] merge_configs concatenates callbacks with the
                    # parent (graph) config, so the token-usage handler is preserved
                    # while this handler logs each LLM step's tool_calls.
                    "callbacks": [VisionAgentDiagCallbackHandler(img_id)],
                    # [VisionDiag] explicit recursion cap on the VisionAgent
                    # subgraph (outer _RECURSION_LIMIT doesn't propagate here).
                    # Turns any future tool-call loop into a bounded
                    # GraphRecursionError -> _vision_node except ->
                    # _dump_vision_failure + DegradedPredictionError -> task fails
                    # cleanly, instead of hanging the whole pipeline for an hour.
                    "recursion_limit": _VISION_AGENT_RECURSION_LIMIT,
                }
            )

            result = await ainvoke_with_retry(
                self.vision_agent,
                {"messages": messages},
                config=config,
                label=f"VisionAgent-{img_id}",
            )
            vision_result = result  # retained for the failure-diagnostic tool-call trace
            log_agent_reasoning_trace(
                result,
                phase=f"VisionAgent({img_id})",
                logger=self.logger,
                mode="full",
            )
            final_text = parse_agent_response(result)
            parsed = safe_json_loads_from_text(
                final_text,
                attempt_repair=True,
                label=f"VisionAgent-{img_id}",
            )

            segments = self._segments_from_vision_agent_output(
                parsed, image_path=image_path, img_id=img_id, diag=vision_diag
            )

            _save_vision_agent_outputs(
                img_id=img_id,
                image_path=image_path,
                final_text=final_text,
                parsed=parsed,
                segments=segments,
            )

            state["segments"] = segments
            state["total_segments"] = len(segments)

            self.logger.info(
                f"[VisionAgent] Completed; got {len(segments)} semantic slice(s) with verified paths"
            )
        except Exception as e:
            self.logger.error(f"[VisionAgent] failed: {e}", exc_info=True)
            exc_repr = repr(e)
            exc_traceback = traceback.format_exc()
            state["segments"] = []
            state["total_segments"] = 0
            state["error"] = f"VisionAgent error: {str(e)}"

        if not state.get("segments"):
            _img_id = state.get("IMG_ID")
            _image_path = state.get("image_path")
            _run_id = getattr(self, "run_id", None)
            _mode = "call_failed" if exc_traceback else "no_valid_crops"
            self._dump_vision_failure(
                img_id=_img_id,
                image_path=_image_path,
                run_id=_run_id,
                mode=_mode,
                error_msg=state.get("error"),
                exc_repr=exc_repr,
                exc_traceback=exc_traceback,
                final_text=final_text,
                parsed=parsed,
                vision_diag=vision_diag,
                reasoning_trace=_serialize_agent_trace(vision_result),
            )
            raise DegradedPredictionError(
                f"VisionAgent produced 0 segments for {state.get('IMG_ID')} "
                "(call failed or output yielded no valid crops); "
                "cannot proceed — failing the run for retry"
            )
        return state

    def _dump_vision_failure(
        self,
        *,
        img_id: Optional[str],
        image_path: Optional[str],
        run_id: Optional[str],
        mode: str,
        error_msg: Optional[str],
        exc_repr: Optional[str],
        exc_traceback: Optional[str],
        final_text: Optional[str],
        parsed: Any,
        vision_diag: Dict[str, Any],
        reasoning_trace: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Persist a detailed vision-failure diagnostic so the cause can be traced later.

        Written to {SAM_RESULT_PATH}/{img_id}/vision_failure_<mode>_<ts>_<ms>.json
        alongside the normal vision outputs. Covers both failure modes:
          - call_failed: full exception repr + traceback.
          - no_valid_crops: raw model final_text + parsed JSON + per-part drop reasons
            + the agent's ReAct tool-call trace (which tools ran, what they returned).
        """
        try:
            save_dir = _sam_segmentation_save_dir(str(img_id)) if img_id else "./results"
            os.makedirs(save_dir, exist_ok=True)
            ts = time.strftime("%Y%m%d_%H%M%S")
            ms = int(time.time() * 1000) % 1000
            path = os.path.join(save_dir, f"vision_failure_{mode}_{ts}_{ms:03d}.json")
            trace = reasoning_trace or []
            hint = self._vision_failure_hint(mode, error_msg, exc_traceback, parsed, vision_diag, trace)
            final_text_str = final_text if isinstance(final_text, str) else None
            payload = {
                "timestamp": time.time(),
                "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "img_id": img_id,
                "run_id": run_id,
                "image_path": image_path,
                "mode": mode,
                "error": error_msg,
                "exception_repr": exc_repr,
                "exception_traceback": exc_traceback,
                "final_text_raw": final_text_str,
                "final_text_len": len(final_text_str) if final_text_str is not None else 0,
                "parsed": parsed,
                "vision_diag": vision_diag,
                "tools_called": _tools_called_summary(trace),
                "reasoning_trace": trace,
                "likely_cause_hint": hint,
            }
            with open(path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            self.logger.error(
                f"[VisionAgent] Failure diagnostic written: {path} (mode={mode}, hint={hint})"
            )
        except Exception as e:
            self.logger.error(f"[VisionAgent] Failed to write failure diagnostic file: {e}")

    @staticmethod
    def _vision_failure_hint(
        mode: str,
        error_msg: Optional[str],
        exc_traceback: Optional[str],
        parsed: Any,
        vision_diag: Dict[str, Any],
        trace: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """Best-effort human-readable hint at the likely root cause."""
        combined = (error_msg or "") + " " + (exc_traceback or "")
        cl = combined.lower()
        if mode == "call_failed":
            if "bound to a different event loop" in cl:
                return (
                    "Concurrent cross-event-loop reuse: a shared LLM client was used by multiple asyncio loops"
                    "(the per-loop fix should have removed this; if it recurs, check whether a shared async client was added)"
                )
            if "invalid_parameter" in cl or "url does not appear to be valid" in cl or "error code: 400" in cl:
                return "Upstream VL API rejected the image (HTTP 400 invalid image URL): base64 data URL format/size was not accepted"
            if "429" in cl or "rate limit" in cl or "too many requests" in cl:
                return "Upstream rate limit (429); retries exhausted"
            if "502" in cl or "503" in cl or "504" in cl or "service unavailable" in cl:
                return "Upstream 5xx; retries exhausted"
            if "timeout" in cl or "timed out" in cl:
                return "Call timed out"
            return f"Call failed; see exception_traceback: {error_msg}"
        # mode == no_valid_crops
        if not isinstance(parsed, dict):
            return "Model output could not be parsed as JSON; final_text is invalid, truncated, or mixed with tool text. See final_text_raw."
        # Empty final AIMessage: the agent terminated without a visible answer. The
        # reasoning channel (qwen3 thinking) often swallows the answer — the model
        # spends its budget reasoning but emits empty visible content, so
        # parse_agent_response falls back to a tool output -> the {keyword,...} parsed
        # below. This is the real cause; the "short-circuit" framing below is a symptom.
        if trace:
            last_ai = next(
                (e for e in reversed(trace)
                 if e.get("type") == "AIMessage" and not (e.get("tool_calls"))),
                None,
            )
            if last_ai is not None and not (last_ai.get("content") or "").strip():
                meta = last_ai.get("response_metadata") or {}
                rt_tok = meta.get("reasoning_tokens")
                tt_tok = meta.get("text_tokens")
                fr = meta.get("finish_reason")
                ct = meta.get("completion_tokens")
                thinking_swallowed = (
                    (isinstance(rt_tok, int) and rt_tok > 0)
                    or (isinstance(ct, int) and ct > 500 and (not isinstance(tt_tok, int) or tt_tok <= 2))
                )
                if thinking_swallowed:
                    return (
                        f"Thinking consumed the answer: the final AIMessage visible content is empty (finish_reason={fr}, "
                        f"reasoning_tokens={rt_tok}, text_tokens={tt_tok}, completion_tokens={ct}）——"
                        "the model spent its budget on thinking and produced no visible answer. "
                        "Disable thinking for the vision agent (OSINT_VISION_THINKING_BUDGET=0)."
                    )
                return (
                    f"Final AIMessage content is empty and there are no tool_calls (finish_reason={fr}, "
                    f"completion_tokens={ct}); the model produced no final answer. See reasoning_trace."
                )
        # Agent short-circuit: returned vision_detect_tool's per-crop object as the final answer
        # instead of the required {semantic_parts: [...]} envelope.
        if "semantic_parts" not in parsed and "segments" not in parsed and (
            "clarity_score" in parsed or "geo_relevant" in parsed or "geo_importance" in parsed
        ):
            yolo_note = ""
            tsum = _tools_called_summary(trace or [])
            yolo_calls = (tsum.get("counts") or {}).get("yolo_segment_tool", 0)
            if yolo_calls == 0:
                yolo_note = "(reasoning_trace shows yolo_segment_tool was not called)"
            elif yolo_calls > 0:
                yolo_note = "(see reasoning_trace for the detections returned by yolo_segment_tool ToolMessage)"
            return (
                "Agent short-circuit: treated the single-object vision_detect_tool output "
                "{keyword,clarity_score,geo_importance,geo_relevant} as the final answer "
                "without producing semantic_parts" + yolo_note
            )
        reason = (vision_diag or {}).get("return_reason")
        if reason:
            return f"No savable slices: {reason}"
        return "The model produced structured JSON but no part mapped to a real slice file; see vision_diag."

    async def _slice_node(self, state: AgentState, *, round: int) -> AgentState:
        """Slice node helper."""
        segments = state.get("segments", [])
        if not segments:
            self.logger.warning(f"[Scout r{round}] No segments to analyze")
            if round == 0:
                state["slice_analyses"] = state.get("slice_analyses") or []
                state["slice_evidence"] = state.get("slice_evidence") or []
                state["slice_clues"] = state.get("slice_clues") or []
            return state

        hypotheses = state.get("hypotheses", [])
        if not hypotheses:
            self.logger.warning(f"[Scout r{round}] No hypotheses to analyze")
            return state

        eval_hypotheses = self._hypotheses_for_slice_round(hypotheses, round)
        segments_to_run = segments
        if _MAX_SLICE_SEGMENTS > 0:
            segments_to_run = segments[:_MAX_SLICE_SEGMENTS]

        self.logger.info(
            f"[Scout r{round}] Evaluating {len(eval_hypotheses)} hypothesis/hypotheses, "
            f"analyzing {len(segments_to_run)}/{len(segments)} segment(s)"
        )

        slice_analyses = list(state.get("slice_analyses") or [])
        slice_evidence = list(state.get("slice_evidence") or [])
        slice_clues = list(state.get("slice_clues") or [])
        rate_limit_retries: List[Dict[str, Any]] = []

        async def _run_segment(segment: Dict[str, Any], seg_idx: int) -> None:
            segment_id = segment.get("id", f"seg_{seg_idx}")
            segment_path = segment.get("save_path")
            keyword = segment.get("keyword", "")

            if not segment_path or not os.path.exists(segment_path):
                self.logger.warning(
                    f"[Scout r{round}] skip invalid segment: {segment_id}"
                )
                return

            try:
                slice_result = await self._analyze_single_slice_for_hypotheses(
                    slice_image_path=segment_path,
                    segment_id=segment_id,
                    keyword=keyword,
                    hypotheses=eval_hypotheses,
                    round=round,
                    state=state,
                )
                analysis_raw = slice_result.get("analysis")
                if not analysis_raw:
                    return
                analysis_data = self._parse_slice_analysis_to_dict(
                    analysis_raw, segment_id=segment_id
                )
                if analysis_data is None:
                    err_blob = f"{analysis_raw} {slice_result.get('error', '')}"
                    if "429" in err_blob or "rate limit" in err_blob.lower():
                        rate_limit_retries.append(segment)
                    return

                ingested = self._apply_slice_analysis(
                    state=state,
                    round=round,
                    segment_id=segment_id,
                    keyword=keyword,
                    analysis_data=analysis_data,
                    hypotheses=hypotheses,
                    eval_hypotheses=eval_hypotheses,
                    slice_evidence=slice_evidence,
                    slice_clues=slice_clues,
                )
                slice_analyses.append(slice_result)
                self.logger.info(
                    f"[Scout r{round}] {segment_id} done ingested={ingested}"
                )
            except Exception as e:
                self.logger.error(f"[Scout r{round}] {segment_id} failed: {e}")
                if "429" in str(e) or "rate limit" in str(e).lower():
                    rate_limit_retries.append(segment)

        for idx, segment in enumerate(segments_to_run, 1):
            await _run_segment(segment, idx)

        if rate_limit_retries:
            delay = float(os.environ.get("OSINT_SLICE_RETRY_DELAY_SEC", "12"))
            self.logger.warning(
                f"[Scout r{round}] retrying {len(rate_limit_retries)} segment(s) "
                f"after rate limit (delay={delay}s)"
            )
            await asyncio.sleep(delay)
            for idx, segment in enumerate(rate_limit_retries, 1):
                await _run_segment(segment, idx)

        state["hypotheses"] = hypotheses
        state["slice_analyses"] = slice_analyses
        state["slice_evidence"] = slice_evidence
        state["slice_clues"] = slice_clues
        state["consensus_by_hypothesis"] = None

        if round == 0:
            state["evidence_pack"] = self._build_evidence_pack(state)

        self.logger.info(
            f"[Scout r{round}] Completed; cumulative slice analyses: {len(slice_analyses)}"
        )
        return state

    async def _slice_node_legacy(self, state: AgentState) -> AgentState:
        """Slice node legacy helper."""
        segments = state.get("segments", [])
        if not segments:
            self.logger.warning("[Scout] No segments to analyze")
            state["slice_analyses"] = []
            state["slice_evidence"] = []
            state["slice_clues"] = []
            return state

        hypotheses = state.get("hypotheses", [])

        if not hypotheses:
            self.logger.warning("[Scout] No hypotheses to analyze")
            state["slice_analyses"] = []
            state["slice_evidence"] = []
            state["slice_clues"] = []
            return state

        self.logger.info(
            f"[Scout] Collecting evidence for {len(hypotheses)} hypothesis/hypotheses and analyzing {len(segments)} segment(s)"
        )

        slice_analyses = []
        slice_evidence = []
        slice_clues = []

        for idx, segment in enumerate(segments, 1):
            segment_id = segment.get("id", f"seg_{idx}")
            segment_path = segment.get("save_path")
            keyword = segment.get("keyword", "")

            if not segment_path or not os.path.exists(segment_path):
                self.logger.warning(f"[Scout] Skipping invalid segment: {segment_id}")
                continue

            self.logger.info(
                f"[Scout] Analyzing segment {idx}/{len(segments)}: {segment_id}"
            )

            try:
                slice_result = await self._analyze_single_slice_for_hypotheses(
                    slice_image_path=segment_path,
                    segment_id=segment_id,
                    keyword=keyword,
                    hypotheses=hypotheses,
                )

                analysis_raw = slice_result.get("analysis")
                if analysis_raw:
                    try:
                        analysis_data = self._parse_slice_analysis_to_dict(
                            analysis_raw, segment_id=segment_id
                        )
                        if analysis_data is None:
                            continue

                        semantic_clues = analysis_data.get("semantic_clues", [])
                        clue_to_hypothesis_edges = analysis_data.get(
                            "clue_to_hypothesis_edges", []
                        )
                        hypothesis_evidence = analysis_data.get(
                            "hypothesis_evidence", []
                        )

                        use_semantic = (
                            isinstance(semantic_clues, list)
                            and isinstance(clue_to_hypothesis_edges, list)
                            and len(semantic_clues) > 0
                            and len(clue_to_hypothesis_edges) > 0
                        )

                        if use_semantic:
                            ingested = self._ingest_semantic_clues_and_edges(
                                hypotheses=hypotheses,
                                segment_id=segment_id,
                                semantic_clues=semantic_clues,
                                clue_to_hypothesis_edges=clue_to_hypothesis_edges,
                            )
                            slice_analyses.append(slice_result)
                            evidence_summary = (
                                f"Segment {segment_id}: {ingested} edges from "
                                f"{len(semantic_clues)} semantic clues"
                            )
                            slice_evidence.append(evidence_summary)
                            clue_entry = {
                                "segment_id": segment_id,
                                "keyword": keyword or "",
                                "semantic_clues": semantic_clues,
                                "clue_to_hypothesis_edges": clue_to_hypothesis_edges,
                            }
                            slice_clues.append(clue_entry)
                            # self._log_slice_clues(
                            #     segment_id=segment_id,
                            #     keyword=keyword,
                            #     hypotheses=hypotheses,
                            #     semantic_clues=semantic_clues,
                            #     clue_to_hypothesis_edges=clue_to_hypothesis_edges,
                            # )
                            self.logger.info(
                                f"[Scout] Segment {segment_id} analysis completed, "
                                f"{len(semantic_clues)} semantic clue(s) -> {ingested} evidence item(s)"
                            )
                        elif hypothesis_evidence:
                            ingested = self._ingest_hypothesis_evidence(
                                hypotheses=hypotheses,
                                segment_id=segment_id,
                                hypothesis_evidence=hypothesis_evidence,
                            )
                            slice_analyses.append(slice_result)
                            evidence_summary = (
                                f"Segment {segment_id}: {ingested} evidence entries"
                            )
                            slice_evidence.append(evidence_summary)
                            clue_entry = {
                                "segment_id": segment_id,
                                "keyword": keyword or "",
                                "hypothesis_evidence": hypothesis_evidence,
                            }
                            slice_clues.append(clue_entry)
                            # self._log_slice_clues(
                            #     segment_id=segment_id,
                            #     keyword=keyword,
                            #     hypothesis_evidence=hypothesis_evidence,
                            #     hypotheses=hypotheses,
                            # )
                            self.logger.info(
                                f"[Scout] Segment {segment_id} analysis completed, collected {ingested} evidence item(s)"
                            )
                        else:
                            city_scores = analysis_data.get("city_scores", {})
                            if city_scores:
                                self.logger.warning(
                                    f"[Scout] Segment {segment_id} used a legacy scoring format and will be skipped"
                                )
                            else:
                                self.logger.info(
                                    f"[Scout] Segment {segment_id} analysis completed, but no evidence was found"
                                )
                    except Exception as e:
                        self.logger.warning(
                            f"[Scout] Segment {segment_id} result parsing failed: {e}"
                        )
                        import traceback

                        traceback.print_exc()
                else:
                    self.logger.warning(f"[Scout] Segment {segment_id} analysis result is empty")

            except Exception as e:
                self.logger.error(f"[Scout] Segment {segment_id} analysis failed: {e}")
                import traceback

                traceback.print_exc()
        state["hypotheses"] = hypotheses
        state["slice_analyses"] = slice_analyses
        state["slice_evidence"] = slice_evidence
        state["slice_clues"] = slice_clues
        state["consensus_by_hypothesis"] = None

        self.logger.info(f"[Scout] Completed; successfully analyzed {len(slice_analyses)} segment(s)")
        return state

    def _dimension_to_evidence_type(self, dimension: str) -> str:
        """Map semantic dimension to evidence_type for consensus graph compatibility."""
        d = (dimension or "other").lower().strip()
        if d == "architecture_style":
            return "architecture"
        if d in ("language", "text"):
            return "text"
        if d in ("vegetation", "climate", "terrain", "vehicle", "brand"):
            return d
        if d in ("road_structure", "cultural_symbol"):
            return "other"
        return (
            "other"
            if d not in ("architecture", "sign", "geo_anchor", "vision_label")
            else d
        )

    def _ingest_semantic_clues_and_edges(
        self,
        *,
        hypotheses: List[Dict[str, Any]],
        segment_id: str,
        semantic_clues: List[Dict[str, Any]],
        clue_to_hypothesis_edges: List[Dict[str, Any]],
    ) -> int:
        """
        Ingest semantic_clues + clue_to_hypothesis_edges into hypotheses in-place.
        Each edge references a clue by index; we build one evidence entry per edge.
        Returns the number of evidence entries successfully ingested.
        """
        if (
            not hypotheses
            or not isinstance(semantic_clues, list)
            or not isinstance(clue_to_hypothesis_edges, list)
        ):
            return 0
        n_clues = len(semantic_clues)
        ingested = 0
        for edge in clue_to_hypothesis_edges:
            if not isinstance(edge, dict):
                continue
            clue_idx = edge.get("clue_index")
            if not isinstance(clue_idx, int) or not (0 <= clue_idx < n_clues):
                continue
            hyp_idx = edge.get("hypothesis_index")
            if not isinstance(hyp_idx, int) or not (0 <= hyp_idx < len(hypotheses)):
                continue
            clue = semantic_clues[clue_idx]
            if not isinstance(clue, dict):
                continue
            dimension = clue.get("dimension") or "other"
            evidence_type = self._dimension_to_evidence_type(dimension)
            effect = edge.get("effect", "support")
            strength = edge.get("strength") or clue.get("strength") or "weak"
            evidence_obj = {
                "segment_id": segment_id,
                "observation": clue.get("observation", ""),
                "evidence_type": evidence_type,
                "strength": strength,
                "alternative_explanations": edge.get("alternative_explanations", []),
                "reasoning": edge.get("reasoning", ""),
            }
            if effect == "support":
                hypotheses[hyp_idx]["supporting_evidence"].append(evidence_obj)
                ingested += 1
            elif effect == "contradict":
                hypotheses[hyp_idx]["contradicting_evidence"].append(evidence_obj)
                ingested += 1
        return ingested

    def _ingest_semantic_clues_and_edges_on_subset(
        self,
        *,
        all_hypotheses: List[Dict[str, Any]],
        eval_hypotheses: List[Dict[str, Any]],
        segment_id: str,
        semantic_clues: List[Dict[str, Any]],
        clue_to_hypothesis_edges: List[Dict[str, Any]],
    ) -> int:
        """Ingest semantic clues and edges on subset helper."""
        if eval_hypotheses is all_hypotheses:
            return self._ingest_semantic_clues_and_edges(
                hypotheses=all_hypotheses,
                segment_id=segment_id,
                semantic_clues=semantic_clues,
                clue_to_hypothesis_edges=clue_to_hypothesis_edges,
            )
        remapped: List[Dict[str, Any]] = []
        for edge in clue_to_hypothesis_edges or []:
            if not isinstance(edge, dict):
                continue
            eidx = edge.get("hypothesis_index")
            if not isinstance(eidx, int) or not (0 <= eidx < len(eval_hypotheses)):
                continue
            target = eval_hypotheses[eidx]
            full_idx = all_hypotheses.index(target) if target in all_hypotheses else None
            if full_idx is None:
                continue
            remapped.append({**edge, "hypothesis_index": full_idx})
        return self._ingest_semantic_clues_and_edges(
            hypotheses=all_hypotheses,
            segment_id=segment_id,
            semantic_clues=semantic_clues,
            clue_to_hypothesis_edges=remapped,
        )

    def _parse_slice_analysis_to_dict(
        self, analysis_raw: Any, *, segment_id: str
    ) -> Optional[Dict[str, Any]]:
        if isinstance(analysis_raw, dict):
            if self._is_valid_slice_analysis_payload(analysis_raw):
                return analysis_raw
        if isinstance(analysis_raw, str):
            parsed = safe_json_loads_from_text(
                analysis_raw,
                attempt_repair=True,
                label=f"SliceAnalysis-{segment_id}",
            )
            if self._is_valid_slice_analysis_payload(parsed):
                return parsed

        preview = str(analysis_raw).strip().replace("\n", " ")[:120]
        self.logger.warning(
            f"[Scout] Segment {segment_id} analysis result is not a usable JSON object; skipping. preview={preview}"
        )
        return None

    def _message_content_to_text(self, content: Any) -> str:
        if isinstance(content, list):
            parts: List[str] = []
            for item in content:
                if isinstance(item, str):
                    text = item.strip()
                elif isinstance(item, dict):
                    text = str(item.get("text") or "").strip()
                else:
                    text = str(item).strip()
                if text:
                    parts.append(text)
            return "\n".join(parts).strip()
        if content is None:
            return ""
        return str(content).strip()

    def _looks_like_slice_tool_payload(self, parsed: Any) -> bool:
        if not isinstance(parsed, dict):
            return False
        if "provider" in parsed and any(
            key in parsed
            for key in (
                "pois",
                "results",
                "items",
                "documents",
                "suggestions",
                "tips",
                "addresses",
            )
        ):
            return True
        if any(
            key in parsed
            for key in ("pois", "results", "items", "documents", "suggestions", "tips")
        ) and any(
            key in parsed for key in ("provider", "query", "status", "count", "message")
        ):
            return True
        if any(
            key in parsed
            for key in ("tool_name", "tool", "tool_input", "arguments", "observation")
        ) and not any(
            key in parsed
            for key in (
                "semantic_clues",
                "entity_mentions",
                "grounding_hints",
                "candidate_evaluations",
                "region_edges",
                "clue_to_hypothesis_edges",
                "hypothesis_evidence",
                "rival_hypotheses",
                "hard_exclusions",
                "inferred_regions",
            )
        ):
            return True
        return False

    def _is_valid_slice_analysis_payload(self, parsed: Any) -> bool:
        if not isinstance(parsed, dict):
            return False
        if self._looks_like_slice_tool_payload(parsed):
            return False

        known_list_keys = (
            "semantic_clues",
            "entity_mentions",
            "grounding_hints",
            "candidate_evaluations",
            "region_edges",
            "clue_to_hypothesis_edges",
            "hypothesis_evidence",
            "rival_hypotheses",
            "hard_exclusions",
            "inferred_regions",
        )
        present_known_lists = [
            key
            for key in known_list_keys
            if key in parsed and isinstance(parsed.get(key), list)
        ]
        if not present_known_lists:
            return False

        if "semantic_clues" in parsed and not isinstance(parsed.get("semantic_clues"), list):
            return False
        if "entity_mentions" in parsed and not isinstance(parsed.get("entity_mentions"), list):
            return False
        if "grounding_hints" in parsed and not isinstance(parsed.get("grounding_hints"), list):
            return False
        if "candidate_evaluations" in parsed and not isinstance(parsed.get("candidate_evaluations"), list):
            return False
        if "region_edges" in parsed and not isinstance(parsed.get("region_edges"), list):
            return False
        if "clue_to_hypothesis_edges" in parsed and not isinstance(parsed.get("clue_to_hypothesis_edges"), list):
            return False
        if "hypothesis_evidence" in parsed and not isinstance(parsed.get("hypothesis_evidence"), list):
            return False

        return True

    def _extract_valid_slice_payload_from_result(
        self, result: Any, *, segment_id: str, warn_on_failure: bool = True
    ) -> Optional[Dict[str, Any]]:
        messages = result.get("messages") if isinstance(result, dict) else None
        if isinstance(messages, list):
            for reverse_idx, message in enumerate(reversed(messages)):
                if isinstance(message, (ToolMessage, HumanMessage)):
                    continue

                content = self._message_content_to_text(
                    getattr(message, "content", None)
                )
                if not content:
                    continue

                parsed = safe_json_loads_from_text(
                    content,
                    attempt_repair=True,
                    log_failures=False,
                    label="Scout-message-scan",
                )
                if self._is_valid_slice_analysis_payload(parsed):
                    source_idx = len(messages) - 1 - reverse_idx
                    return {
                        "raw_response": content,
                        "parsed": parsed,
                        "source": f"messages[{source_idx}]/{type(message).__name__}",
                    }

        fallback_content = parse_agent_response(result)
        fallback_parsed = safe_json_loads_from_text(
            fallback_content,
            attempt_repair=True,
            log_failures=False,
            label="Scout-fallback-scan",
        )
        if self._is_valid_slice_analysis_payload(fallback_parsed):
            return {
                "raw_response": fallback_content,
                "parsed": fallback_parsed,
                "source": "parse_agent_response",
            }

        preview = str(fallback_content or "").strip().replace("\n", " ")[:160]
        if warn_on_failure and preview:
            self.logger.warning(
                f"[Scout] {segment_id} did not yield valid slice schema directly. preview={preview}"
            )
        return None

    def _build_message_transcript(
        self, messages: List[Any], *, max_chars: int = 12000
    ) -> str:
        if not isinstance(messages, list):
            return ""

        transcript_lines: List[str] = []
        for message in messages[-24:]:
            content = self._message_content_to_text(getattr(message, "content", None))
            if not content:
                continue
            if len(content) > 1800:
                content = content[:1800] + "..."

            if isinstance(message, ToolMessage):
                tool_name = getattr(message, "name", None) or "tool"
                role = f"tool:{tool_name}"
            elif isinstance(message, HumanMessage):
                role = "user"
            elif isinstance(message, AIMessage):
                role = "assistant"
            else:
                role = type(message).__name__

            transcript_lines.append(f"[{role}]\n{content}")

        transcript = "\n\n".join(transcript_lines)
        if len(transcript) > max_chars:
            transcript = transcript[-max_chars:]
        return transcript

    def _build_slice_result_transcript(
        self, result: Any, *, max_chars: int = 12000
    ) -> str:
        messages = result.get("messages") if isinstance(result, dict) else None
        return self._build_message_transcript(messages, max_chars=max_chars)

    async def _recover_slice_payload_without_tools(
        self,
        *,
        result: Any,
        segment_id: str,
        keyword: str,
        hypotheses: List[Dict[str, Any]],
        task_text: str,
        slice_image_path: str = "",
        input_mode: str = "image_slice",
        label: str,
        seed_payload: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        from osint_agents.utils.models import langchain_vl_llm

        transcript = self._build_slice_result_transcript(result)
        if not transcript and not seed_payload:
            return None

        self.logger.info(
            f"[Scout] {segment_id} running no-tool JSON finalizer"
        )

        system_prompt = (
            "You are a slice-analysis JSON finalizer. No tools are available in this turn. "
            "Use only the image, the original task, a prior tool conversation transcript, and an optional seed JSON candidate. "
            "Return exactly one valid JSON object and never return raw tool payloads such as "
            "provider/pois/results/status/count. Normalize everything into this observation-only schema exactly: "
            "{"
            '"segment_id":"...",'
            '"keyword":"...",'
            '"semantic_clues":[{"dimension":"...","observation":"...","strength":"weak|medium|strong","source_tool":"optional","reasoning":"optional"}],'
            '"entity_mentions":[{"type":"poi_name|store_name|brand|landmark_name|other","text":"...","confidence":0.0}],'
            '"grounding_hints":[{"query_text":"...","tool":"amap_place_search_tool","priority":"high|medium|low","reason":"..."}]'
            "}. "
            "If a section has no evidence, return an empty list for that section. "
            "Do not output legacy fields such as candidate_evaluations, region_edges, rival_hypotheses, hard_exclusions, city_scores, or best_city. "
            "If the seed JSON uses older clue keys such as type/content/confidence/translation, convert them to dimension/observation/strength."
        )

        hypotheses_text = self._format_hypotheses_text_for_slice(hypotheses)
        seed_text = json.dumps(seed_payload, ensure_ascii=False, indent=2) if seed_payload else "(none)"
        recovery_text = (
            f"Segment ID: {segment_id}\n"
            f"Keyword: {keyword or 'unknown'}\n"
            f"Input mode: {input_mode}\n\n"
            "[Original Task]\n"
            f"{task_text}\n\n"
            "[Candidate Hypotheses]\n"
            f"{hypotheses_text}\n\n"
            "[Seed JSON Candidate]\n"
            f"{seed_text}\n\n"
            "[Prior Tool Conversation Transcript]\n"
            f"{transcript}\n\n"
            "Return only the final JSON object."
        )

        content_parts: List[Dict[str, Any]] = [{"type": "text", "text": recovery_text}]
        use_image = input_mode in ("image_slice", "hybrid") and slice_image_path
        if use_image and os.path.exists(slice_image_path):
            image_data_url = prepare_image_for_locator(slice_image_path)
            content_parts.insert(
                0, {"type": "image_url", "image_url": {"url": image_data_url}}
            )

        recovery_messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=content_parts),
        ]
        recovery_result = await ainvoke_with_retry(
            langchain_vl_llm,
            recovery_messages,
            label=label,
        )

        recovered = self._extract_valid_slice_payload_from_result(
            recovery_result, segment_id=segment_id, warn_on_failure=False
        )
        if recovered:
            recovered["source"] = f"{recovered.get('source')}|json_recovery"
            return recovered

        content = (
            parse_agent_response(recovery_result)
            if isinstance(recovery_result, dict)
            else self._message_content_to_text(
                getattr(recovery_result, "content", recovery_result)
            )
        )
        parsed = safe_json_loads_from_text(
            content,
            attempt_repair=True,
            log_failures=False,
            label="Scout-json-finalizer",
        )
        if self._is_valid_slice_analysis_payload(parsed):
            return {
                "raw_response": content,
                "parsed": parsed,
                "source": "json_recovery",
            }

        preview = str(content or "").strip().replace("\n", " ")[:160]
        self.logger.warning(
            f"[Scout] {segment_id} JSON finalizer failed. preview={preview}"
        )
        return None

    def _resolve_slice_candidate_id(
        self, candidate_ref: Any, hypotheses: List[Dict[str, Any]]
    ) -> Optional[str]:
        if candidate_ref is None:
            return None
        if isinstance(candidate_ref, int):
            if 0 <= candidate_ref < len(hypotheses):
                hyp = hypotheses[candidate_ref]
                return str(
                    hyp.get("id")
                    or (hyp.get("region_bundle") or {}).get("id")
                    or f"rb_{candidate_ref}"
                )
            return None

        candidate_id = str(candidate_ref).strip()
        if not candidate_id:
            return None

        valid_ids = {
            str(h.get("id") or (h.get("region_bundle") or {}).get("id") or f"rb_{idx}")
            for idx, h in enumerate(hypotheses)
        }
        if candidate_id in valid_ids:
            return candidate_id
        return None

    def _candidate_province_by_id(
        self, hypotheses: List[Dict[str, Any]]
    ) -> Dict[str, str]:
        out: Dict[str, str] = {}
        for idx, hyp in enumerate(hypotheses):
            candidate_id = str(
                hyp.get("id") or (hyp.get("region_bundle") or {}).get("id") or f"rb_{idx}"
            )
            province = ""
            rb = hyp.get("region_bundle") if isinstance(hyp.get("region_bundle"), dict) else {}
            for entry in rb.get("admin_chain") or []:
                if isinstance(entry, dict) and entry.get("level") == "L2" and entry.get("name"):
                    province = str(entry.get("name"))
                    break
            if not province:
                province = str((hyp.get("location") or {}).get("state") or "")
            if province:
                out[candidate_id] = province
        return out

    def _sanitize_slice_analysis_payload(
        self,
        parsed: Any,
        *,
        hypotheses: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[Dict[str, Any]]:
        if not self._is_valid_slice_analysis_payload(parsed):
            return None

        hypotheses = hypotheses or []
        cleaned = copy.deepcopy(parsed)
        semantic_clues = cleaned.get("semantic_clues")
        if not isinstance(semantic_clues, list):
            semantic_clues = []
            cleaned["semantic_clues"] = semantic_clues
        clue_count = len(semantic_clues)

        cleaned_edges: List[Dict[str, Any]] = []
        for edge in cleaned.get("region_edges") or []:
            if not isinstance(edge, dict):
                continue
            clue_index = edge.get("clue_index")
            if not isinstance(clue_index, int) or not (0 <= clue_index < clue_count):
                continue
            effect = str(edge.get("effect") or "").strip().lower()
            if effect not in ("support", "contradict"):
                continue
            resolved_id = self._resolve_slice_candidate_id(
                edge.get("region_bundle_id")
                or edge.get("candidate_id")
                or edge.get("hypothesis_index"),
                hypotheses,
            )
            if hypotheses and not resolved_id:
                continue
            edge_copy = dict(edge)
            if resolved_id:
                edge_copy["region_bundle_id"] = resolved_id
            cleaned_edges.append(edge_copy)
        cleaned["region_edges"] = cleaned_edges

        if cleaned_edges:
            by_candidate: Dict[str, Dict[str, Any]] = {}
            for edge in cleaned_edges:
                candidate_id = str(edge.get("region_bundle_id") or "").strip()
                if not candidate_id:
                    continue
                bucket = by_candidate.setdefault(
                    candidate_id,
                    {"support": [], "contradict": [], "reasons": []},
                )
                bucket[str(edge.get("effect"))].append(edge.get("clue_index"))
                reasoning = str(edge.get("reasoning") or "").strip()
                if reasoning:
                    bucket["reasons"].append(reasoning)

            cleaned["candidate_evaluations"] = [
                {
                    "candidate_id": candidate_id,
                    "overall_assessment": (
                        "supported"
                        if payload["support"] and not payload["contradict"]
                        else "contradicted"
                        if payload["contradict"] and not payload["support"]
                        else "neutral"
                    ),
                    "matching_clues": payload["support"],
                    "contradicting_clues": payload["contradict"],
                    "key_findings": " ".join(payload["reasons"][:2]).strip(),
                }
                for candidate_id, payload in by_candidate.items()
            ]
        elif isinstance(cleaned.get("candidate_evaluations"), list) and hypotheses:
            filtered_evals: List[Dict[str, Any]] = []
            for entry in cleaned.get("candidate_evaluations") or []:
                if not isinstance(entry, dict):
                    continue
                resolved_id = self._resolve_slice_candidate_id(
                    entry.get("candidate_id") or entry.get("hypothesis_index"),
                    hypotheses,
                )
                if not resolved_id:
                    continue
                entry_copy = dict(entry)
                entry_copy["candidate_id"] = resolved_id
                filtered_evals.append(entry_copy)
            cleaned["candidate_evaluations"] = filtered_evals

        sanitized_exclusions: List[Dict[str, Any]] = []
        for exc in cleaned.get("hard_exclusions") or []:
            if not isinstance(exc, dict):
                continue
            raw_target = exc.get("target") or exc.get("target_candidate")
            if not raw_target:
                continue
            if self._constraint:
                from osint_agents import constraint
                aligned = self._align_geo_path_with_constraint_divisions([constraint.DEFAULT_COUNTRY, str(raw_target)])
                province = aligned[1] if len(aligned) >= 2 else None
                if not province or province == constraint.DEFAULT_COUNTRY:
                    continue
            else:
                province = str(raw_target)
            exc_copy = dict(exc)
            exc_copy["target"] = province
            exc_copy["target_candidate"] = province
            sanitized_exclusions.append(exc_copy)
        cleaned["hard_exclusions"] = sanitized_exclusions

        province_mentions: set[str] = set()
        pinyin_map = getattr(self, "_constraint_divisions_pinyin", {}) or {}
        province_pinyin = pinyin_map.get("provinces", {}) if isinstance(pinyin_map, dict) else {}
        for clue in semantic_clues:
            if not isinstance(clue, dict):
                continue
            strength = str(clue.get("strength") or "").strip().lower()
            if strength not in ("strong", "medium"):
                continue
            text_blob = " ".join(
                str(clue.get(field) or "")
                for field in ("observation", "reasoning", "source_tool")
            )
            normalized_alpha = re.sub(r"[^a-z]", "", text_blob.lower())
            for province in (self._constraint_divisions or []):
                name = str(province.get("name") or "").strip()
                if name and name in text_blob:
                    province_mentions.add(name)
            for alias, canonical in province_pinyin.items():
                alias_key = re.sub(r"[^a-z]", "", str(alias).lower())
                if alias_key and alias_key in normalized_alpha:
                    province_mentions.add(str(canonical))

        existing_candidate_provinces = set(
            self._candidate_province_by_id(hypotheses).values()
        )
        inferred_regions = list(cleaned.get("inferred_regions") or [])
        inferred_ids = {str(region.get("id") or "") for region in inferred_regions if isinstance(region, dict)}
        for province in sorted(province_mentions):
            if province in existing_candidate_provinces:
                continue
            inferred_id = f"inferred_{province}"
            if inferred_id in inferred_ids:
                continue
            if self._constraint:
                from osint_agents import constraint
                _country = constraint.DEFAULT_COUNTRY
            else:
                _country = None
            inferred_regions.append(
                {
                    "id": inferred_id,
                    "country": _country,
                    "granularity": "L2",
                    "admin_chain": [
                        {"level": "L1", "name": _country},
                        {"level": "L2", "name": province},
                    ] if _country else [{"level": "L2", "name": province}],
                    "confidence_band": "medium",
                    "anchor_clues": [
                        f"Semantic clue mentions {province} explicitly."
                    ],
                    "reason": {
                        "summary": "Recovered from strong/medium semantic clue text.",
                    },
                }
            )
        cleaned["inferred_regions"] = inferred_regions

        return cleaned

    def _sanitize_slice_observation_payload(
        self,
        parsed: Any,
        *,
        hypotheses: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[Dict[str, Any]]:
        if not self._is_valid_slice_analysis_payload(parsed):
            return None

        cleaned = copy.deepcopy(parsed)
        semantic_clues_raw = cleaned.get("semantic_clues")
        semantic_clues = semantic_clues_raw if isinstance(semantic_clues_raw, list) else []

        normalized_clues_v2: List[Dict[str, Any]] = []
        inferred_mentions_v2: List[Dict[str, Any]] = []
        for clue in semantic_clues:
            if not isinstance(clue, dict):
                continue
            dimension = str(clue.get("dimension") or clue.get("type") or "other").strip() or "other"
            observation = str(clue.get("observation") or clue.get("content") or "").strip()
            translation = str(clue.get("translation") or "").strip()
            if translation and translation.lower() not in observation.lower():
                observation = f"{observation} ({translation})".strip()

            raw_strength = str(clue.get("strength") or "").strip().lower()
            raw_confidence = str(clue.get("confidence") or "").strip().lower()
            if not raw_strength:
                if raw_confidence in {"high", "very_high", "very high"}:
                    raw_strength = "strong"
                elif raw_confidence in {"medium", "moderate"}:
                    raw_strength = "medium"
                else:
                    raw_strength = "weak"

            normalized = {
                "dimension": dimension,
                "observation": observation,
                "strength": raw_strength or "weak",
            }
            if clue.get("source_tool"):
                normalized["source_tool"] = str(clue.get("source_tool")).strip()
            if clue.get("reasoning"):
                normalized["reasoning"] = str(clue.get("reasoning")).strip()
            elif clue.get("notes"):
                normalized["reasoning"] = str(clue.get("notes")).strip()

            if not normalized["observation"]:
                continue
            normalized_clues_v2.append(normalized)

            blob = " ".join(
                [
                    normalized.get("observation", ""),
                    normalized.get("reasoning", ""),
                ]
            )
            for mention_text in _iter_quoted_phrases(blob):
                if not _contains_cjk(mention_text):
                    continue
                inferred_mentions_v2.append(
                    {
                        "type": "poi_name",
                        "text": mention_text,
                        "confidence": 0.85
                        if normalized["strength"] == "strong"
                        else 0.65,
                    }
                )

        entity_mentions_v2: List[Dict[str, Any]] = []
        seen_mentions_v2: set[str] = set()
        for entry in (cleaned.get("entity_mentions") or []) + inferred_mentions_v2:
            if not isinstance(entry, dict):
                continue
            text = str(entry.get("text") or entry.get("entity_text") or "").strip()
            if len(text) < 2:
                continue
            key = text.lower()
            if key in seen_mentions_v2:
                continue
            seen_mentions_v2.add(key)
            entity_mentions_v2.append(
                {
                    "type": str(entry.get("type") or "poi_name").strip() or "poi_name",
                    "text": text,
                    "confidence": float(entry.get("confidence") or 0.75),
                }
            )

        grounding_hints_v2: List[Dict[str, Any]] = []
        seen_queries_v2: set[str] = set()
        for hint in cleaned.get("grounding_hints") or []:
            if not isinstance(hint, dict):
                continue
            query_text = str(
                hint.get("query_text")
                or hint.get("entity_text")
                or hint.get("text")
                or ""
            ).strip()
            if len(query_text) < 2:
                continue
            if not _is_groundable_entity_text(query_text):
                continue
            qkey = query_text.lower()
            if qkey in seen_queries_v2:
                continue
            seen_queries_v2.add(qkey)
            grounding_hints_v2.append(
                {
                    "query_text": query_text,
                    "tool": str(hint.get("tool") or "amap_place_search_tool").strip(),
                    "priority": str(hint.get("priority") or "medium").strip().lower(),
                    "reason": str(hint.get("reason") or "").strip(),
                }
            )

        for mention in entity_mentions_v2:
            text = str(mention.get("text") or "").strip()
            if len(text) < 2 or not _is_groundable_entity_text(text):
                continue
            qkey = text.lower()
            if qkey in seen_queries_v2:
                continue
            seen_queries_v2.add(qkey)
            grounding_hints_v2.append(
                {
                    "query_text": text,
                    "tool": "amap_place_search_tool",
                    "priority": "high"
                    if float(mention.get("confidence") or 0.0) >= 0.8
                    else "medium",
                    "reason": "Entity mention extracted from slice observation.",
                }
            )

        result_v2: Dict[str, Any] = {
            "segment_id": str(cleaned.get("segment_id") or ""),
            "keyword": str(cleaned.get("keyword") or ""),
            "semantic_clues": normalized_clues_v2,
            "entity_mentions": entity_mentions_v2,
            "grounding_hints": grounding_hints_v2,
        }
        if isinstance(cleaned.get("clue_analysis"), dict):
            result_v2["clue_analysis"] = cleaned.get("clue_analysis")
        if cleaned.get("exploration_notes"):
            result_v2["exploration_notes"] = cleaned.get("exploration_notes")
        if isinstance(cleaned.get("inferred_regions"), list):
            result_v2["inferred_regions"] = [
                region
                for region in (cleaned.get("inferred_regions") or [])
                if isinstance(region, dict)
            ]
        return result_v2

        normalized_clues: List[Dict[str, Any]] = []
        inferred_mentions: List[Dict[str, Any]] = []
        for clue in semantic_clues:
            if not isinstance(clue, dict):
                continue
            normalized = {
                "dimension": str(clue.get("dimension") or "other").strip() or "other",
                "observation": str(clue.get("observation") or "").strip(),
                "strength": str(clue.get("strength") or "weak").strip().lower() or "weak",
            }
            if clue.get("source_tool"):
                normalized["source_tool"] = str(clue.get("source_tool")).strip()
            if clue.get("reasoning"):
                normalized["reasoning"] = str(clue.get("reasoning")).strip()
            normalized_clues.append(normalized)

            if normalized["dimension"] in ("text", "brand", "shop_sign", "poi_name"):
                text_blob = " ".join(
                    [
                        normalized.get("observation", ""),
                        normalized.get("reasoning", ""),
                    ]
                )
                for match in re.findall(r"[\"'“”‘’]([^\"'“”‘’]{2,40})[\"'“”‘’]", text_blob):
                    mention_text = str(match).strip()
                    if len(mention_text) < 2:
                        continue
                    inferred_mentions.append(
                        {
                            "type": "poi_name",
                            "text": mention_text,
                            "confidence": 0.85
                            if normalized["strength"] == "strong"
                            else 0.65,
                        }
                    )

        entity_mentions: List[Dict[str, Any]] = []
        seen_mentions: set[str] = set()
        for entry in (cleaned.get("entity_mentions") or []) + inferred_mentions:
            if not isinstance(entry, dict):
                continue
            text = str(entry.get("text") or entry.get("entity_text") or "").strip()
            if len(text) < 2:
                continue
            key = text.lower()
            if key in seen_mentions:
                continue
            seen_mentions.add(key)
            entity_mentions.append(
                {
                    "type": str(entry.get("type") or "poi_name").strip() or "poi_name",
                    "text": text,
                    "confidence": float(entry.get("confidence") or 0.75),
                }
            )

        # Secondary inference pass: many slice outputs still place searchable
        # localized business/POI names inside clue text while leaving
        # entity_mentions empty or using dimension="other".
        for clue in normalized_clues:
            blob = " ".join(
                [
                    str(clue.get("observation") or ""),
                    str(clue.get("reasoning") or ""),
                ]
            )
            quote_chars = "\"'\u201c\u201d\u2018\u2019\u300c\u300d\u300e\u300f"
            for match in re.findall(
                rf"[{re.escape(quote_chars)}]([^{re.escape(quote_chars)}]{{2,40}})[{re.escape(quote_chars)}]",
                blob,
            ):
                text = str(match).strip()
                if len(text) < 2 or not re.search(r"[\u4e00-\u9fff]", text):
                    continue
                key = text.lower()
                if key in seen_mentions:
                    continue
                seen_mentions.add(key)
                entity_mentions.append(
                    {
                        "type": "poi_name",
                        "text": text,
                        "confidence": 0.85
                        if str(clue.get("strength") or "weak").lower() == "strong"
                        else 0.65,
                    }
                )

        grounding_hints: List[Dict[str, Any]] = []
        seen_queries: set[str] = set()
        for hint in cleaned.get("grounding_hints") or []:
            if not isinstance(hint, dict):
                continue
            query_text = str(
                hint.get("query_text")
                or hint.get("entity_text")
                or hint.get("text")
                or ""
            ).strip()
            if len(query_text) < 2:
                continue
            qkey = query_text.lower()
            if qkey in seen_queries:
                continue
            seen_queries.add(qkey)
            grounding_hints.append(
                {
                    "query_text": query_text,
                    "tool": str(hint.get("tool") or "amap_place_search_tool").strip(),
                    "priority": str(hint.get("priority") or "medium").strip().lower(),
                    "reason": str(hint.get("reason") or "").strip(),
                }
            )

        for mention in entity_mentions:
            text = str(mention.get("text") or "").strip()
            if len(text) < 2:
                continue
            if text.lower() in seen_queries:
                continue
            seen_queries.add(text.lower())
            grounding_hints.append(
                {
                    "query_text": text,
                    "tool": "amap_place_search_tool",
                    "priority": "high"
                    if float(mention.get("confidence") or 0.0) >= 0.8
                    else "medium",
                    "reason": "Entity mention extracted from slice observation.",
                }
            )

        result: Dict[str, Any] = {
            "segment_id": str(cleaned.get("segment_id") or ""),
            "keyword": str(cleaned.get("keyword") or ""),
            "semantic_clues": normalized_clues,
            "entity_mentions": entity_mentions,
            "grounding_hints": grounding_hints,
        }
        if isinstance(cleaned.get("clue_analysis"), dict):
            result["clue_analysis"] = cleaned.get("clue_analysis")
        if cleaned.get("exploration_notes"):
            result["exploration_notes"] = cleaned.get("exploration_notes")
        if isinstance(cleaned.get("inferred_regions"), list):
            result["inferred_regions"] = [
                region
                for region in (cleaned.get("inferred_regions") or [])
                if isinstance(region, dict)
            ]
        return result

    def _log_slice_clues(
        self,
        *,
        segment_id: str,
        keyword: str,
        hypotheses: List[Dict[str, Any]],
        hypothesis_evidence: Optional[List[Dict[str, Any]]] = None,
        semantic_clues: Optional[List[Dict[str, Any]]] = None,
        clue_to_hypothesis_edges: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Log slice clues helper."""
        self.logger.info(f"[Scout] ----- Slice clues {segment_id} -----")
        if keyword:
            self.logger.info(f"  Keyword/description: {keyword}")
        if semantic_clues and clue_to_hypothesis_edges is not None:
            for i, clue in enumerate(semantic_clues):
                dim = clue.get("dimension", "other")
                obs = (clue.get("observation") or "")[:200]
                if len(clue.get("observation") or "") > 200:
                    obs = obs + "..."
                self.logger.info(
                    f"  Semantic clue[{i}] dimension={dim}, strength={clue.get('strength')}"
                )
                self.logger.info(f"    Observation: {obs}")
            for edge in clue_to_hypothesis_edges:
                cidx = edge.get("clue_index", -1)
                hidx = edge.get("hypothesis_index", -1)
                loc = "Unknown"
                if 0 <= hidx < len(hypotheses):
                    loc_obj = hypotheses[hidx].get("location", {})
                    loc_parts = [str(loc_obj.get(k)) for k in ["street", "township", "city", "county", "state", "country"] if loc_obj.get(k) and str(loc_obj.get(k)).lower() not in ("none", "null")]
                    loc = ", ".join(loc_parts) or "Unknown"
                self.logger.info(
                    f"  Edge: clue[{cidx}] -> hypothesis {hidx} ({loc}) "
                    f"effect={edge.get('effect')}, strength={edge.get('strength')}"
                )
        elif hypothesis_evidence:
            for ev in hypothesis_evidence:
                hyp_idx = ev.get("hypothesis_index", -1)
                loc = "Unknown"
                if 0 <= hyp_idx < len(hypotheses):
                    loc_obj = hypotheses[hyp_idx].get("location", {})
                    loc_parts = [str(loc_obj.get(k)) for k in ["street", "township", "city", "county", "state", "country"] if loc_obj.get(k) and str(loc_obj.get(k)).lower() not in ("none", "null")]
                    loc = ", ".join(loc_parts) or "Unknown"
                obs = ev.get("observation", "")[:200]
                if len(ev.get("observation", "")) > 200:
                    obs = obs + "..."
                self.logger.info(
                    f"  Hypothesis {hyp_idx} ({loc}): effect={ev.get('effect')}, strength={ev.get('strength')}, "
                    f"evidence_type={ev.get('evidence_type')}"
                )
                self.logger.info(f"    Observation: {obs}")
                if ev.get("reasoning"):
                    reasoning_preview = (ev.get("reasoning") or "")[:150] + (
                        "..." if len(ev.get("reasoning", "")) > 150 else ""
                    )
                    self.logger.info(f"    Reasoning: {reasoning_preview}")

    def _ingest_hypothesis_evidence(
        self,
        *,
        hypotheses: List[Dict[str, Any]],
        segment_id: str,
        hypothesis_evidence: Any,
    ) -> int:
        """
        Ingest Scout's hypothesis_evidence into hypotheses in-place.
        Returns the number of evidence entries successfully ingested.
        """
        if not isinstance(hypothesis_evidence, list) or not hypotheses:
            return 0

        ingested = 0
        for evidence_entry in hypothesis_evidence:
            if not isinstance(evidence_entry, dict):
                continue

            hyp_idx = evidence_entry.get("hypothesis_index")
            if not isinstance(hyp_idx, int) or not (0 <= hyp_idx < len(hypotheses)):
                continue

            effect = evidence_entry.get("effect", "support")
            evidence_obj = {
                "segment_id": segment_id,
                "observation": evidence_entry.get("observation", ""),
                "evidence_type": evidence_entry.get("evidence_type", "other"),
                "strength": evidence_entry.get("strength", "weak"),
                "alternative_explanations": evidence_entry.get(
                    "alternative_explanations", []
                ),
                "reasoning": evidence_entry.get("reasoning", ""),
            }

            if effect == "support":
                hypotheses[hyp_idx]["supporting_evidence"].append(evidence_obj)
                ingested += 1
            elif effect == "contradict":
                hypotheses[hyp_idx]["contradicting_evidence"].append(evidence_obj)
                ingested += 1

        return ingested

    async def _analyze_single_slice_for_hypotheses(
        self,
        slice_image_path: str,
        segment_id: str,
        keyword: str = "",
        hypotheses: List[Dict[str, Any]] = None,
        *,
        round: int = 0,
        state: Optional[AgentState] = None,
    ) -> Dict[str, Any]:
        """Analyze single slice for hypotheses helper."""
        shared_system = self._slice_system_prompt() if state is not None else None
        slice_agent = create_langchain_scout_agent(
            segment_id=segment_id,
            skill_policy=self._skill_policy,
            system_prompt=shared_system,
            external_tools_enabled=(
                getattr(self, "external_tools_mode", EXTERNAL_TOOLS_MODE_FULL)
                != EXTERNAL_TOOLS_MODE_DISABLED
            ),
        )

        if state is not None:
            task_text = self._build_slice_user_prompt(
                state,
                round=round,
                segment_id=segment_id,
                slice_image_path=slice_image_path,
                keyword=keyword,
                hypotheses=hypotheses or [],
            )
        else:
            task_parts = [
                "Analyze the slice in two phases.",
                f"Segment ID: {segment_id}",
                f"Slice Path: {slice_image_path}",
                f"Detected Object: {keyword or 'Not identified'}",
                "Phase 1: semantic_clues. Phase 2: clue_to_hypothesis_edges.",
            ]
            if hypotheses:
                task_parts.append("\n[Hypotheses]")
                for idx, hyp in enumerate(hypotheses):
                    loc_obj = hyp.get("location", {})
                    loc_parts = [str(loc_obj.get(k)) for k in ["street", "township", "city", "county", "state", "country"] if loc_obj.get(k) and str(loc_obj.get(k)).lower() not in ("none", "null")]
                    friendly_loc = ", ".join(loc_parts) or "?"
                    task_parts.append(
                        f"Hypothesis {idx}: {friendly_loc}"
                    )
            task_text = "\n".join(task_parts)

        if self._use_skills and self._skill_policy is not None:
            task_text = augment_slice_task(
                task_text,
                hypotheses,
                self._skill_policy,
                keyword=keyword,
                metadata_only=True,
            )

        try:
            image_data_url = prepare_image_for_locator(slice_image_path)
            messages = [
                HumanMessage(
                    content=[
                        {"type": "image_url", "image_url": {"url": image_data_url}},
                        {"type": "text", "text": task_text},
                    ]
                )
            ]
            config = merge_with_graph_config(
                {
                "run_name": f"Scout-r{round}-{segment_id}",
                "tags": ["scout", "evidence_collection", f"round_{round}"],
                "metadata": {
                    "segment_id": segment_id,
                    "keyword": keyword,
                    "image_path": slice_image_path,
                    "hypotheses_count": len(hypotheses) if hypotheses else 0,
                    "round": round,
                },
            }
            )
            result = await ainvoke_with_retry(
                slice_agent,
                {"messages": messages},
                config=config,
                label=f"Scout-r{round}-{segment_id}",
            )
            log_agent_reasoning_trace(
                result,
                phase=f"Scout-{segment_id}",
                logger=self.logger,
                mode="compact",
            )
            initial_structured = self._extract_valid_slice_payload_from_result(
                result, segment_id=segment_id, warn_on_failure=False
            )
            structured = await self._recover_slice_payload_without_tools(
                result=result,
                segment_id=segment_id,
                keyword=keyword,
                hypotheses=hypotheses or [],
                task_text=task_text,
                slice_image_path=slice_image_path,
                input_mode="image_slice",
                label=f"Scout-r{round}-{segment_id}-json-finalizer",
                seed_payload=(initial_structured or {}).get("parsed"),
            )
            if structured is None:
                structured = initial_structured

            if structured is not None:
                sanitized = self._sanitize_slice_observation_payload(
                    structured.get("parsed"), hypotheses=hypotheses or []
                )
                return {
                    "segment_id": segment_id,
                    "analysis": json.dumps(
                        sanitized or {}, ensure_ascii=False
                    ),
                    "raw_response": structured.get("raw_response", ""),
                    "source": structured.get("source"),
                }

            analysis_text = parse_agent_response(result)
            return {"segment_id": segment_id, "analysis": analysis_text}
        except Exception as e:
            self.logger.error(f"[Scout] Segment {segment_id} call failed: {e}")
            return {
                "segment_id": segment_id,
                "analysis": f"Error: {str(e)}",
                "error": str(e),
            }

    def _select_best_hypothesis(
        self, hypotheses: List[Dict[str, Any]], preferred_status: List[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Select best hypothesis helper."""
        if not hypotheses:
            return None

        if preferred_status is None:
            preferred_status = ["open", "weakened"]

        best_hyp = None
        best_score = -1.0
        rival_candidates = 0
        original_candidates = 0

        for hyp in hypotheses:
            status = hyp.get("status", "open")
            if status not in preferred_status:
                continue
            if hyp.get("is_fallback"):
                continue
            loc = hyp.get("location") or {}
            if str(loc.get("country") or "").strip().lower() in ("unknown", "none", ""):
                continue

            score = score_evidence_item(hyp, mode="hypothesis")
            if hyp.get("is_rival"):
                rival_candidates += 1
            else:
                original_candidates += 1

            if score > best_score:
                best_score = score
                best_hyp = hyp

        if best_hyp:
            self.logger.info(
                f"[Best Hypothesis Selection] Selected "
                f"{'rival' if best_hyp.get('is_rival') else 'original'} "
                f"hypothesis with score {best_score} (evaluated {rival_candidates} rivals, "
                f"{original_candidates} original)"
            )

        if best_hyp is None and hypotheses:
            refined = [
                h
                for h in hypotheses
                if h.get("phase") == "refined" and h.get("status") in preferred_status
            ]
            if refined:
                return refined[0]
            for h in hypotheses:
                if h.get("status") in preferred_status:
                    return h
            return hypotheses[0]

        return best_hyp

    def _select_best_candidate(
        self, candidates: List[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """Select best candidate helper."""
        if not candidates:
            return None
        return max(candidates, key=lambda c: score_evidence_item(c, mode="candidate"))

    def _ensure_location_has_country(
        self, location_obj: Dict[str, Any], hypotheses: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Ensure location has country helper."""
        if not location_obj or not isinstance(location_obj, dict):
            if hypotheses:
                location_obj = hypotheses[0].get("location", {})
            else:
                location_obj = {}

        if not location_obj.get("country"):
            for hyp in hypotheses:
                loc = hyp.get("location", {})
                if loc.get("country"):
                    location_obj["country"] = loc["country"]
                    break
            if not location_obj.get("country"):
                location_obj["country"] = "Unknown"

        return location_obj

    def _build_hypothesis_info_text(
        self,
        hypotheses: List[Dict[str, Any]],
        _consensus_unused: Optional[List[Dict[str, Any]]] = None,
    ) -> List[str]:
        """Build hypothesis info text helper."""
        hypotheses_info = []

        for idx, hyp in enumerate(hypotheses):
            location = hyp.get("location", {})
            supporting = hyp.get("supporting_evidence", [])
            contradicting = hyp.get("contradicting_evidence", [])
            initial_reasoning = hyp.get("initial_reasoning", {})
            status = hyp.get("status", "open")
            
            # Check if this is a rival hypothesis
            is_rival = hyp.get("is_rival", False)
            source = "RIVAL" if is_rival else "Locator"

            loc_parts = [str(location.get(k)) for k in ["street", "township", "city", "county", "state", "country"] if location.get(k) and str(location.get(k)).lower() not in ("none", "null")]
            
            if not loc_parts:
                loc_parts.append("Unknown")

            loc_str = " | ".join(loc_parts)
            phase = hyp.get("phase", "")
            
            # Mark rival hypotheses clearly in the header
            rival_marker = "🔀 [RIVAL HYPOTHESIS] " if is_rival else ""
            hyp_info = f"\n{rival_marker}[Hypothesis {idx}: {loc_str}]"
            hyp_info += f"\nStatus: {status}"
            hyp_info += f" | Source: {source}"
            if phase:
                hyp_info += f" | Phase: {phase}"
            
            # Add rival-specific note
            if is_rival:
                hyp_info += f"\n⚠️ This hypothesis came from INDEPENDENT slice analysis (not Locator's initial proposal)"
                triggered_by = hyp.get("region_bundle", {}).get("triggered_by_clues", [])
                if triggered_by:
                    hyp_info += f"\nTriggered by clues: {triggered_by}"
            
            rb = hyp.get("region_bundle")
            if isinstance(rb, dict) and rb:
                hyp_info += f"\nRegion bundle: {self._format_region_bundle_for_prompt(hyp, idx)}"

            hyp_info += (
                f"\nFull Location Object: {json.dumps(location, ensure_ascii=False)}"
            )
            g = hyp.get("gps")
            if isinstance(g, dict) and (
                g.get("lat") is not None or g.get("lon") is not None
            ):
                hyp_info += (
                    f"\nLocator GPS (WGS84): lat={g.get('lat')}, lon={g.get('lon')}"
                )

            if initial_reasoning:
                if isinstance(initial_reasoning, dict):
                    summary = initial_reasoning.get("summary", "")
                    evidence_list = initial_reasoning.get("evidence_list", [])
                    uncertainty_factors = (
                        initial_reasoning.get("uncertainty_factors")
                        or initial_reasoning.get("implicit_reasoning_dimensions")
                        or []
                    )
                    geo_chain = initial_reasoning.get("geo_chain_of_reasoning", [])

                    hyp_info += f"\n\nLocator Initial Reasoning:"
                    if summary:
                        hyp_info += f"\n  Summary: {summary}"
                    if evidence_list:
                        hyp_info += f"\n  Evidence: {', '.join(evidence_list[:3])}"
                    if uncertainty_factors:
                        hyp_info += f"\n  Uncertainty factors: {', '.join(uncertainty_factors[:2])}"
                    if geo_chain:
                        hyp_info += f"\n  Reasoning chain: {' -> '.join(geo_chain[:2])}"
                else:
                    hyp_info += f"\n\nLocator Initial Reasoning: {str(initial_reasoning)[:200]}"

            hyp_info += f"\n\nScout Evidence Chain:"
            hyp_info += f"\n  - Supporting evidence: {len(supporting)} entries"
            hyp_info += f"\n  - Contradicting evidence: {len(contradicting)} entries"

            if supporting:
                strong_support = [
                    e for e in supporting if e.get("strength") == "strong"
                ]
                medium_support = [
                    e for e in supporting if e.get("strength") == "medium"
                ]
                if strong_support:
                    hyp_info += f"\n  - Strong supporting ({len(strong_support)}):"
                    for ev in strong_support[:2]:
                        obs = ev.get("observation", "")[:100]
                        ev_type = ev.get("evidence_type", "")
                        hyp_info += f"\n    * [{ev_type}] {obs}"
                if medium_support:
                    hyp_info += f"\n  - Medium supporting ({len(medium_support)}):"
                    for ev in medium_support[:2]:
                        obs = ev.get("observation", "")[:80]
                        ev_type = ev.get("evidence_type", "")
                        hyp_info += f"\n    * [{ev_type}] {obs}"
                    if len(medium_support) > 2:
                        hyp_info += f"\n    * ... +{len(medium_support) - 2} more"

            if contradicting:
                strong_contradict = [
                    e for e in contradicting if e.get("strength") == "strong"
                ]
                medium_contradict = [
                    e for e in contradicting if e.get("strength") == "medium"
                ]
                if strong_contradict:
                    hyp_info += (
                        f"\n  - Strong contradicting ({len(strong_contradict)}):"
                    )
                    for ev in strong_contradict[:2]:
                        obs = ev.get("observation", "")[:100]
                        ev_type = ev.get("evidence_type", "")
                        alt_expl = ev.get("alternative_explanations", [])
                        hyp_info += f"\n    * [{ev_type}] {obs}"
                        if alt_expl:
                            hyp_info += f" (alternatives: {', '.join(alt_expl[:1])})"
                if medium_contradict:
                    hyp_info += f"\n  - Medium contradicting ({len(medium_contradict)}):"
                    for ev in medium_contradict[:2]:
                        obs = ev.get("observation", "")[:80]
                        ev_type = ev.get("evidence_type", "")
                        alt_expl = ev.get("alternative_explanations", [])
                        hyp_info += f"\n    * [{ev_type}] {obs}"
                        if alt_expl:
                            hyp_info += f" (alt: {', '.join(alt_expl[:1])})"
                    if len(medium_contradict) > 2:
                        hyp_info += f"\n    * ... +{len(medium_contradict) - 2} more"

            hypotheses_info.append(hyp_info)

        return hypotheses_info

    def _create_default_final_location(
        self, hypotheses: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Create default final location helper."""
        default_location = {"country": "Unknown"}
        gps_out = {"lat": None, "lon": None}
        if hypotheses:
            first_hyp = hypotheses[0]
            hyp_loc = first_hyp.get("location", {})
            if isinstance(hyp_loc, dict) and hyp_loc.get("country"):
                default_location = hyp_loc
            gps_out = gps_from_geo_candidate(first_hyp)
        return {
            "location": default_location,
            "confidence": 0.1,
            "reasoning": "No hypotheses available for validation, using default location",
            "gps": gps_out,
        }

    def _parse_validation_result(
        self,
        analysis_text: str,
        hypotheses: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """Parse validation result helper."""
        json_str = extract_json_from_text(analysis_text)
        if not json_str:
            return None

        try:
            validation_result = json.loads(json_str)

            status_updates = validation_result.get("hypothesis_status_updates", [])
            for update in status_updates:
                hyp_idx = update.get("hypothesis_index")
                if 0 <= hyp_idx < len(hypotheses):
                    new_status = update.get("status", "open")
                    hypotheses[hyp_idx]["status"] = new_status
                    self.logger.info(
                        f"[ValidationAgent] Hypothesis {hyp_idx} status updated: {new_status}"
                    )

            return {
                "validation_result": validation_result,
                "status_updates": status_updates,
            }
        except Exception as e:
            self.logger.warning(f"[ValidationAgent] Result parsing failed: {e}")
            return None

    @staticmethod
    def _validation_hypothesis_id(hypothesis: Dict[str, Any]) -> str:
        if not isinstance(hypothesis, dict):
            return ""
        return str(hypothesis.get("id") or hypothesis.get("hyp_id") or "").strip()

    @staticmethod
    def _normalize_validation_location_term(value: Any) -> str:
        """Normalize one administrative/address term for deterministic matching.

        Validation models occasionally return a detailed location but omit the
        mandatory ``selected_hypothesis_id``.  This normalizer deliberately
        keeps CJK and latin place-name content while removing punctuation and
        common administrative suffixes.  It is used only to map the returned
        place back to an existing hypothesis; it never invents a new candidate.
        """

        text = str(value or "").strip().casefold()
        if not text:
            return ""
        for suffix in (
            " special administrative region",
            " autonomous region",
            " autonomous prefecture",
            " autonomous county",
            " municipality",
            " prefecture",
            " province",
            " district",
            " county",
            " region",
            " city",
            " town",
            " subdistrict",
            "特别行政区",
            "维吾尔自治区",
            "壮族自治区",
            "回族自治区",
            "自治区",
            "自治州",
            "自治县",
            "省",
            "市",
            "区",
            "县",
            "镇",
        ):
            if text.endswith(suffix) and len(text) > len(suffix):
                text = text[: -len(suffix)].strip()
                break
        compact = re.sub(r"[^0-9a-z\u3400-\u9fff]+", "", text)
        # Canonicalize province-level names. Province agreement
        # is enough to map a fine-grained Validation result to a candidate in
        # the same branch; city/county terms still break ties by specificity.
        province_aliases = {
            "北京": "beijing", "天津": "tianjin", "河北": "hebei",
            "山西": "shanxi", "内蒙古": "innermongolia", "辽宁": "liaoning",
            "吉林": "jilin", "黑龙江": "heilongjiang", "上海": "shanghai",
            "江苏": "jiangsu", "浙江": "zhejiang", "安徽": "anhui",
            "福建": "fujian", "江西": "jiangxi", "山东": "shandong",
            "河南": "henan", "湖北": "hubei", "湖南": "hunan",
            "广东": "guangdong", "广西": "guangxi", "海南": "hainan",
            "重庆": "chongqing", "四川": "sichuan", "贵州": "guizhou",
            "云南": "yunnan", "西藏": "xizang", "陕西": "shaanxi",
            "甘肃": "gansu", "青海": "qinghai", "宁夏": "ningxia",
            "新疆": "xinjiang", "香港": "hongkong", "澳门": "macau",
            "台湾": "taiwan", "tibet": "xizang", "macao": "macau",
        }
        return province_aliases.get(compact, compact)

    def _infer_validation_hypothesis(
        self,
        location: Any,
        hypotheses: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """Map Validation's location text to one of the supplied hypotheses.

        Country-only agreement is intentionally ignored.  A match requires an
        administrative or address-level term, and ties prefer the more specific
        candidate.  In no-backtracking mode ``hypotheses`` is already scoped to
        the committed subtree, so an off-branch location cannot be repaired into
        an allowed candidate.
        """

        if not isinstance(location, dict) or not hypotheses:
            return None
        fields = ("state", "city", "county", "township", "street", "region")
        weights = {
            "state": 80,
            "city": 70,
            "county": 60,
            "township": 50,
            "street": 40,
            "region": 30,
        }
        output_terms = [
            (field, self._normalize_validation_location_term(location.get(field)))
            for field in fields
        ]
        output_terms = [(field, term) for field, term in output_terms if term]
        if not output_terms:
            return None

        ranked: List[Tuple[int, int, int, Dict[str, Any]]] = []
        for index, hypothesis in enumerate(hypotheses):
            if not isinstance(hypothesis, dict) or not self._validation_hypothesis_id(hypothesis):
                continue
            candidate_location = hypothesis.get("location") or {}
            if not isinstance(candidate_location, dict):
                continue
            candidate_terms = [
                (field, self._normalize_validation_location_term(candidate_location.get(field)))
                for field in fields
            ]
            for part in hypothesis.get("geo_path") or []:
                term = self._normalize_validation_location_term(part)
                if term and not is_constraint_country_token(part):
                    candidate_terms.append(("region", term))
            candidate_terms = [(field, term) for field, term in candidate_terms if term]
            if not candidate_terms:
                continue

            score = 0
            matched_fields = 0
            for output_field, output_term in output_terms:
                best_for_field = 0
                for candidate_field, candidate_term in candidate_terms:
                    if output_term == candidate_term:
                        value = weights[output_field]
                        if output_field == candidate_field:
                            value += 20
                    elif (
                        min(len(output_term), len(candidate_term)) >= 3
                        and (output_term in candidate_term or candidate_term in output_term)
                    ):
                        value = max(20, weights[output_field] // 2)
                    else:
                        continue
                    best_for_field = max(best_for_field, value)
                if best_for_field:
                    matched_fields += 1
                    score += best_for_field

            if score < 20:
                continue
            specificity = sum(
                1 for field in ("state", "city", "county", "township", "street")
                if candidate_location.get(field)
            )
            status = str(hypothesis.get("status") or "").lower()
            if status == "rejected":
                score -= 200
            ranked.append((score, matched_fields * 10 + specificity, -index, hypothesis))

        if not ranked:
            return None
        ranked.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        return ranked[0][3]

    @staticmethod
    def _is_validation_provider_error(exc: Exception) -> bool:
        text = f"{type(exc).__name__}: {exc}".casefold()
        return any(
            marker in text
            for marker in (
                "data_inspection_failed",
                "inappropriate content",
                "content_filter",
                "moderation",
                "connection error",
                "apiconnectionerror",
                "server disconnected",
                "connection reset",
                "temporarily unavailable",
                "bad gateway",
                "service unavailable",
                "gateway timeout",
            )
        )

    def _resolve_hypothesis_gps(
        self, location: Dict[str, Any], geo_path: Optional[List[str]] = None
    ) -> Tuple[Optional[Dict[str, float]], str]:
        """Resolve a hypothesis's gps from the division coord table (L1-L4,
        constraint only) or amap geocoding (L5/L6, always available).

        Returns ({"lat","lon"} | None, source_str). source_str is one of:
        "table L2/L3/L4", "amap L5", "amap L6", "fallback L5(amap)",
        "fallback L<n>(table)", "amap L<n>", "none".
        """
        if not isinstance(location, dict):
            return None, "none"

        def _s(v: Any) -> str:
            return (v or "").strip() if isinstance(v, str) else ""

        state = _s(location.get("state"))
        city = _s(location.get("city"))
        county = _s(location.get("county"))
        township = _s(location.get("township"))
        street = _s(location.get("street"))

        # --- L1-L4 chain via static table (constraint only) ---
        prov_adcode: Optional[int] = None
        city_adcode: Optional[int] = None
        deepest_coord: Optional[Tuple[float, float]] = None
        deepest_level = "none"

        if get_constraint():
            from osint_agents import constraint as _constraint
            cdc = _constraint
            if state:
                r = cdc.lookup("province", state)
                if r:
                    prov_adcode = r[2]
                    deepest_coord, deepest_level = (r[0], r[1]), "L2"
            if city:
                r = cdc.lookup("city", city, parent_adcode=prov_adcode) or cdc.lookup("city", city)
                if r:
                    city_adcode = r[2]
                    deepest_coord, deepest_level = (r[0], r[1]), "L3"
            if county:
                r = cdc.lookup("county", county, parent_adcode=city_adcode) or cdc.lookup("county", county)
                if r:
                    deepest_coord, deepest_level = (r[0], r[1]), "L4"

        def _amap(query: str) -> Optional[Dict[str, float]]:
            if not query:
                return None
            try:
                from osint_agents.tools.commercial_map_tools import amap_geocode
                res = amap_geocode(query)
                if res and res.get("success") and res.get("results"):
                    first = res["results"][0]
                    lat = first.get("latitude")
                    lon = first.get("longitude")
                    if lat is not None and lon is not None:
                        return {"lat": float(lat), "lon": float(lon)}
            except Exception as e:
                self.logger.warning(f"[GPS] amap_geocode failed for {query!r}: {e}")
            return None

        l5_query = " ".join(x for x in [state, city, county, township] if x)
        l6_query = " ".join(x for x in [state, city, county, township, street] if x)
        l4_query = " ".join(x for x in [state, city, county] if x)

        # L6: amap full address -> L5 amap -> L4 table -> L4 amap
        if street:
            g = _amap(l6_query)
            if g:
                return g, "amap L6"
            if township:
                g = _amap(l5_query)
                if g:
                    return g, "fallback L5(amap)"
            if deepest_coord:
                return {"lat": deepest_coord[0], "lon": deepest_coord[1]}, f"fallback {deepest_level}(table)"
            g = _amap(l4_query)
            if g:
                return g, "amap L4"
            return None, "none"

        # L5: amap township -> L4 table -> L4 amap
        if township:
            g = _amap(l5_query)
            if g:
                return g, "amap L5"
            if deepest_coord:
                return {"lat": deepest_coord[0], "lon": deepest_coord[1]}, f"fallback {deepest_level}(table)"
            g = _amap(l4_query)
            if g:
                return g, "amap L4"
            return None, "none"

        # L1-L4: table -> amap
        if deepest_coord:
            return {"lat": deepest_coord[0], "lon": deepest_coord[1]}, f"table {deepest_level}"
        g = _amap(l4_query or l5_query)
        if g:
            return g, "amap L4"
        return None, "none"




    def _resolve_hypotheses_gps(self, hypotheses: List[Dict[str, Any]]) -> None:
        """Override each hypothesis's LLM-estimated gps with table/amap coords.
        constraint: uses division coord table (L1-L4) + amap (L5/L6).
        global: uses amap only."""
        if (
            getattr(self, "external_tools_mode", EXTERNAL_TOOLS_MODE_FULL)
            == EXTERNAL_TOOLS_MODE_DISABLED
        ):
            for hyp in hypotheses or []:
                if isinstance(hyp, dict):
                    hyp["gps"] = {"lat": None, "lon": None}
            return
        if not hypotheses:
            return
        for hyp in hypotheses:
            if not isinstance(hyp, dict):
                continue
            loc = hyp.get("location") or {}
            gps, source = self._resolve_hypothesis_gps(loc, hyp.get("geo_path"))
            if gps and gps.get("lat") is not None and gps.get("lon") is not None:
                hyp["gps"] = {"lat": gps["lat"], "lon": gps["lon"]}
                self.logger.info(
                    f"[GPS] hyp {hyp.get('id') or hyp.get('hyp_id')} -> {source} "
                    f"lat={gps['lat']:.5f} lon={gps['lon']:.5f}"
                )
            else:
                self.logger.warning(
                    f"[GPS] hyp {hyp.get('id') or hyp.get('hyp_id')} could not parse coordinates; keeping original GPS"
                )




    def _extract_final_location_from_result(
        self,
        validation_result: Dict[str, Any],
        hypotheses: List[Dict[str, Any]],
        *,
        allow_unmatched_fallback: bool = True,
        require_explicit_hypothesis_id: bool = False,
    ) -> Dict[str, Any]:
        """Extract final location from result helper."""
        final_location_data = validation_result.get("final_location", {})
        location_data = final_location_data.get("location")

        selected_hyp_id = final_location_data.get("selected_hypothesis_id")
        selected_hyp: Optional[Dict[str, Any]] = None
        selection_mapping = "validation_id" if selected_hyp_id else ""
        if isinstance(selected_hyp_id, str) and selected_hyp_id:
            selected_hyp = next(
                (
                    h for h in hypotheses
                    if h.get("id") == selected_hyp_id or h.get("hyp_id") == selected_hyp_id
                ),
                None,
            )
            if selected_hyp is None:
                self.logger.warning(
                    f"[ValidationAgent] selected_hypothesis_id={selected_hyp_id!r} "
                    f"No hypothesis matched; falling back to the best hypothesis"
                )

        # In Ablation-2, candidate IDs are only a
        # machine-readable selection interface.  If that interface contains a
        # single unique ID, a missing/invalid ID is unambiguous and can be
        # repaired without consulting any hidden ranking or evidence state.
        # With two or more candidates we still fail closed below.
        if (
            require_explicit_hypothesis_id
            and selected_hyp is None
            and isinstance(location_data, dict)
        ):
            allowed_ids = {
                self._validation_hypothesis_id(hypothesis)
                for hypothesis in hypotheses
                if self._validation_hypothesis_id(hypothesis)
            }
            if len(allowed_ids) == 1:
                sole_id = next(iter(allowed_ids))
                selected_hyp = next(
                    (
                        hypothesis
                        for hypothesis in hypotheses
                        if self._validation_hypothesis_id(hypothesis) == sole_id
                    ),
                    None,
                )
                if selected_hyp is not None:
                    selected_hyp_id = sole_id
                    selection_mapping = "ablation2_single_allowed_id"
                    self.logger.warning(
                        "[ValidationAgent] Ablation-2 output omitted/invalidated the "
                        "candidate ID; assigned the sole allow-listed ID %s",
                        sole_id,
                    )

        if require_explicit_hypothesis_id and (
            selected_hyp is None or not isinstance(location_data, dict)
        ):
            return self._create_ablation2_validation_failure(
                "Ablation-2 chronological validation must return a non-null location "
                "and an exact provided selected_hypothesis_id"
            )

        if location_data is None:
            self.logger.warning(
                "[ValidationAgent] Returned null location; using location from the selected hypothesis"
            )
            best_hyp = selected_hyp or self._select_best_hypothesis(hypotheses, ["open", "weakened"])
            if not best_hyp and hypotheses:
                best_hyp = hypotheses[0]
                self.logger.warning(
                    "[ValidationAgent] All hypotheses were rejected; using the first hypothesis"
                )

            if best_hyp:
                selected_hyp = best_hyp
                selected_hyp_id = self._validation_hypothesis_id(best_hyp) or None
                selection_mapping = "null_location_best_hypothesis"
                location_obj = best_hyp.get("location", {})
                if not location_obj.get("city") and not location_obj.get("country"):
                    for hyp in hypotheses:
                        loc = hyp.get("location", {})
                        if loc.get("country"):
                            location_obj["country"] = loc["country"]
                            break
                confidence = final_location_data.get("confidence", 0.3)
            else:
                location_obj = {"country": "Unknown"}
                confidence = 0.1
                self.logger.error("[ValidationAgent] Could not determine location; using default value")
        elif isinstance(location_data, dict):
            location_obj = location_data
            confidence = final_location_data.get("confidence", 0.0)
        else:
            location_obj = self._extract_fine_grained_location(
                location_data,
                hypotheses,
            )
            confidence = final_location_data.get("confidence", 0.0)

        location_obj = self._ensure_location_has_country(location_obj, hypotheses)

        # Models occasionally violate the mandatory selected_hypothesis_id
        # contract while still returning a place that clearly matches one of
        # the supplied candidates. Repair that mapping deterministically before
        # touching GPS so location text and coordinates remain same-source.
        if selected_hyp is None and not require_explicit_hypothesis_id:
            inferred = self._infer_validation_hypothesis(location_obj, hypotheses)
            if inferred is not None:
                selected_hyp = inferred
                selected_hyp_id = self._validation_hypothesis_id(inferred) or None
                selection_mapping = "location_match"
                self.logger.warning(
                    "[ValidationAgent] selected_hypothesis_id missing/invalid; "
                    "mapped location to %s",
                    selected_hyp_id,
                )
            elif allow_unmatched_fallback:
                # Outside committed no-backtracking validation, fail closed to
                # an existing best candidate rather than retain invented text
                # with null/mismatched coordinates.
                best_hyp = self._select_best_hypothesis(hypotheses, ["open", "weakened"])
                if best_hyp is None and hypotheses:
                    best_hyp = hypotheses[0]
                if best_hyp is not None:
                    selected_hyp = best_hyp
                    selected_hyp_id = self._validation_hypothesis_id(best_hyp) or None
                    location_obj = self._ensure_location_has_country(
                        copy.deepcopy(best_hyp.get("location") or {}), hypotheses
                    )
                    confidence = min(float(confidence or 0.0), 0.25)
                    selection_mapping = "unmatched_best_hypothesis_fallback"
                    self.logger.warning(
                        "[ValidationAgent] output did not map to a supplied hypothesis; "
                        "using best existing candidate %s",
                        selected_hyp_id,
                    )

        merged_gps = gps_from_geo_candidate(
            {
                "gps": final_location_data.get("gps"),
                "location": location_obj,
            }
        )
        if require_explicit_hypothesis_id and selected_hyp is not None:
            # Candidate IDs are the only structured interface retained in the
            # Ablation-2. Anchor coordinates to that exact selection
            # instead of accepting an independently invented Validation GPS.
            selected_gps = gps_from_geo_candidate(selected_hyp)
            if selected_gps["lat"] is not None and selected_gps["lon"] is not None:
                merged_gps = selected_gps
        if (merged_gps["lat"] is None or merged_gps["lon"] is None) and selected_hyp:
            alt = gps_from_geo_candidate(selected_hyp)
            if merged_gps["lat"] is None:
                merged_gps["lat"] = alt["lat"]
            if merged_gps["lon"] is None:
                merged_gps["lon"] = alt["lon"]

        if merged_gps["lat"] is None or merged_gps["lon"] is None:
            geocoded = self._geocode_location_fallback(location_obj)
            if merged_gps["lat"] is None:
                merged_gps["lat"] = geocoded["lat"]
            if merged_gps["lon"] is None:
                merged_gps["lon"] = geocoded["lon"]
        if (
            getattr(self, "external_tools_mode", EXTERNAL_TOOLS_MODE_FULL)
            == EXTERNAL_TOOLS_MODE_DISABLED
        ):
            merged_gps = {"lat": None, "lon": None}

        evidence_summary = final_location_data.get("evidence_summary", {})
        if not isinstance(evidence_summary, dict):
            evidence_summary = {}

        best_hyp = (
            selected_hyp
            if require_explicit_hypothesis_id
            else self._select_best_hypothesis(hypotheses, ["open", "weakened"])
        )
        if not best_hyp and hypotheses:
            best_hyp = hypotheses[0]
        supporting_evidence = (
            (best_hyp.get("supporting_evidence") or []) if best_hyp else []
        )
        if not evidence_summary.get("supporting_count") and supporting_evidence:
            evidence_summary = {
                **evidence_summary,
                "supporting_count": len(supporting_evidence),
                "contradicting_count": len(
                    (best_hyp or {}).get("contradicting_evidence") or []
                ),
            }

        return {
            "selected_hypothesis_id": selected_hyp_id,
            "selection_mapping": selection_mapping or "unmapped",
            "location": location_obj,
            "confidence": confidence,
            "geo_confidence": final_location_data.get("geo_confidence", confidence),
            "reasoning": final_location_data.get("reasoning", ""),
            "evidence_summary": evidence_summary,
            "evidence": supporting_evidence[:50],
            "all_hypotheses": final_location_data.get("all_hypotheses", []),
            "gps": merged_gps,
        }

    def _geocode_location_fallback(
        self, location_obj: Dict[str, Any]
    ) -> Dict[str, Optional[float]]:
        """Geocode location fallback helper."""
        if (
            getattr(self, "external_tools_mode", EXTERNAL_TOOLS_MODE_FULL)
            == EXTERNAL_TOOLS_MODE_DISABLED
        ):
            return {"lat": None, "lon": None}

        addr_parts: List[str] = []
        for key in ("state", "city", "county", "township", "street"):
            val = location_obj.get(key)
            if isinstance(val, str) and val.strip():
                addr_parts.append(val.strip())
        if not addr_parts:
            return {"lat": None, "lon": None}

        query_address = " ".join(addr_parts)

        try:
            from osint_agents.tools.commercial_map_tools import (
                amap_geocode,
                baidu_geocode,
            )

            for provider_name, geocode_fn in (
                ("amap", amap_geocode),
                ("baidu", baidu_geocode),
            ):
                geo_res = geocode_fn(query_address)
                if geo_res and geo_res.get("success") and geo_res.get("results"):
                    first = geo_res["results"][0]
                    lat = first.get("latitude")
                    lon = first.get("longitude")
                    if lat is not None and lon is not None:
                        self.logger.info(
                            f"[ValidationAgent] Address-to-coordinate fallback hit {provider_name}: "
                            f"{query_address} -> lat={lat}, lon={lon}"
                        )
                        return {"lat": float(lat), "lon": float(lon)}
                err = (geo_res or {}).get("error") or "no results"
                self.logger.info(
                    f"[ValidationAgent] Address-to-coordinate fallback miss {provider_name} ({err}): "
                    f"{query_address}"
                )
        except Exception as e:
            self.logger.warning(f"[ValidationAgent] Address-to-coordinate fallback failed: {e}")

        return {"lat": None, "lon": None}




    async def _geo_node(self, state: AgentState) -> AgentState:
        """Geo node helper."""
        round = 0
        image_path = state["image_path"]
        self.logger.info(f"[Locator r0] started (level={state.get('level', 0)})")

        from osint_agents.utils.models import langchain_vl_llm

        image_data_url = prepare_image_for_locator(image_path)
        tools = self._geo_tools_for_bootstrap()
        llm_with_tools = (
            langchain_vl_llm.bind_tools(tools) if tools else langchain_vl_llm
        )
        system_message = SystemMessage(content=self._geo_system_prompt(mode="bootstrap"))
        task_text = self._build_geo_bootstrap_user_prompt(state)
        if self._constraint:
            task_text += self._get_constraint_bootstrap_prompt()
        
        content = [
            {"type": "image_url", "image_url": {"url": image_data_url}},
            {"type": "text", "text": task_text},
        ]
        messages = [system_message, HumanMessage(content=content)]

        level = state.get("level", 0)
        config = merge_with_graph_config(
            {
                "run_name": f"Locator-r{round}",
                "tags": ["locator", "hypothesis_generation", f"round_{round}", f"level_{level}"],
                "metadata": {
                    "image_path": image_path,
                    "level": level,
                    "round": round,
                },
            }
        )

        max_steps = 10
        max_duplicate_calls = 2
        final_response = None
        tool_call_history: List[Dict[str, Any]] = []

        for step in range(max_steps):
            self.logger.info(f"[Locator r{round}] Reasoning steps: {step + 1}/{max_steps}")
            response = await ainvoke_with_retry(
                llm_with_tools,
                messages,
                config=config,
                label=f"Locator-r{round}-step{step}",
            )
            messages.append(response)

            response_tool_calls = getattr(response, "tool_calls", None) or []
            if not response_tool_calls:
                response_preview = self._message_content_str(
                    getattr(response, "content", "")
                )
                preview = response_preview.replace("\n", " ").strip()[:160]
                self.logger.info(
                    f"[Locator r{round}] step {step + 1} returned no tool calls; "
                    f"treating this as final response. preview={preview}"
                )
                final_response = response
                break

            _tc_preview = "; ".join(
                f"{tc.get('name')}({json.dumps(tc.get('args', {}), ensure_ascii=False)[:160]})"
                for tc in response_tool_calls
            )
            self.logger.info(
                f"[Locator r{round}] step {step + 1} proposed "
                f"{len(response_tool_calls)} tool call(s): {_tc_preview}"
            )

            duplicate_count = 0
            for tool_call in response_tool_calls:
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]
                tool_signature = self._geo_tool_call_signature(tool_name, tool_args)

                call_count = sum(1 for h in tool_call_history if h["signature"] == tool_signature)

                if call_count >= max_duplicate_calls:
                    duplicate_count += 1
                    self.logger.warning(
                        f"[Locator] Detected repeated tool call: {tool_name} args: {tool_args} "
                        f"(called {call_count} times); skipping this call"
                    )
                    messages.append(
                        ToolMessage(
                            tool_call_id=tool_call["id"],
                            name=tool_name,
                            content=f"Error: Duplicate tool call detected. This tool has already been called {call_count} times with the same parameters. Please proceed to final analysis.",
                        )
                    )
                    continue

                tool_call_history.append({
                    "name": tool_name,
                    "args": tool_args,
                    "signature": tool_signature,
                    "step": step,
                })

            if duplicate_count > 0 and duplicate_count == len(response_tool_calls):
                self.logger.warning(
                    f"[Locator r{round}] step {step + 1} only produced duplicate "
                    "tool calls; ending ReAct loop early"
                )
                final_response = response
                break

            executed_tool_calls = 0
            for tool_call in response_tool_calls:
                tool_exec_config = merge_with_graph_config({})
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]
                tool_signature = self._geo_tool_call_signature(tool_name, tool_args)
                call_count = sum(1 for h in tool_call_history if h["signature"] == tool_signature)
                if call_count > max_duplicate_calls:
                    continue
                executed_tool_calls += 1
                if tool_name == "read_skill_tool":
                    from osint_agents.utils.skill_registry import SkillRegistry

                    raw_args = dict(tool_args)
                    read_req = SkillRegistry().resolve_read_request(
                        str(raw_args.get("skill_id") or ""),
                        str(raw_args.get("ref_file"))
                        if raw_args.get("ref_file")
                        else None,
                    )
                    tool_args = {
                        "skill_id": read_req.skill_id,
                        "ref_file": read_req.ref_file,
                    }

                if tool_name == "read_skill_tool":
                    skill_id = tool_args.get("skill_id")
                    ref_file = tool_args.get("ref_file")

                    # Run tool to load the manual content, then overwrite [CURRENT ACTIVE MANUAL].
                    tool = next((t for t in tools if t.name == tool_name), None)
                    try:
                        if tool and hasattr(tool, "ainvoke"):
                            tool_result = await tool.ainvoke(
                                tool_args, config=tool_exec_config
                            )
                        elif tool:
                            tool_result = tool.invoke(tool_args, config=tool_exec_config)
                        else:
                            tool_result = f"Error: Tool {tool_name} not found."
                    except Exception as e:
                        tool_result = f"Error: {str(e)}"

                    # Return the manual content directly to the model as a ToolMessage.
                    messages.append(
                        ToolMessage(
                            tool_call_id=tool_call["id"],
                            name=tool_name,
                            content=str(tool_result),
                        )
                    )
                    result_str = str(tool_result)
                    if result_str.startswith("Error:") or "not found" in result_str:
                        self.logger.warning(
                            "[Locator] read_skill_tool failed: %s/%s — %s",
                            skill_id,
                            ref_file,
                            result_str[:200],
                        )
                        _skill_hint = "a valid skill_id and ref_file='docs-index.md' "
                        if self._constraint:
                            from osint_agents import constraint as _constraint
                            _skill_hint = _constraint.skill_invalid_ref_hint()
                        messages.append(
                            HumanMessage(
                                content=(
                                    "SYSTEM: Invalid ref_file. Call read_skill_tool with "
                                    + _skill_hint
                                    + "first, then use an exact filename from that index. "
                                    "Then output region_bundles JSON."
                                )
                            )
                        )
                    elif "SKILL_REDIRECT" in result_str or "AUTO_RESOLVED" in result_str:
                        self.logger.info(
                            "[Locator] read_skill_tool auto-correction loaded: %s (original request %s/%s)",
                            skill_id,
                            raw_args.get("skill_id"),
                            raw_args.get("ref_file"),
                        )
                    else:
                        self.logger.info(
                            "[Locator] Manual loaded via read_skill_tool: %s/%s",
                            skill_id,
                            ref_file or "SKILL.md",
                        )
                elif tool_name == "inspect_ref_image_tool":
                    url = tool_args.get("url")
                    
                    # First, resolve short name to original URL if needed
                    # (skill manuals use shortened names like "ref_tr_licenceplate.png")
                    resolved_url = reference_image_manager.resolve_short_name(url) if url else url
                    
                    # Convert to data URL if needed
                    # LLM API only accepts HTTP URLs or base64 data URLs
                    if resolved_url and (resolved_url.startswith("http://") or resolved_url.startswith("https://") or resolved_url.startswith("data:")):
                        image_url = resolved_url
                    elif resolved_url and os.path.isfile(resolved_url):
                        # Convert local file to data URL
                        image_url = prepare_image_for_locator(resolved_url)
                        self.logger.info(f"[Locator] Converted local path to data URL for reference image: {resolved_url}")
                    elif url and os.path.isfile(url):
                        # Fallback: try original URL as local file
                        image_url = prepare_image_for_locator(url)
                        self.logger.info(f"[Locator] Converted local path to data URL for reference image: {url}")
                    else:
                        image_url = resolved_url  # fallback, may fail
                    
                    receipt = f"Successfully queued image for inspection: {url}"
                    messages.append(ToolMessage(tool_call_id=tool_call["id"], name=tool_name, content=receipt))
                    
                    ref_image_msg = HumanMessage(content=[
                        {"type": "text", "text": f"SYSTEM: The following image is a **REFERENCE IMAGE** from the manual for your comparison. Do NOT analyze it as the target location. The first image you received remains your **MAIN TARGET**.\nReference: {os.path.basename(url) if url else 'unknown'}"},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ])
                    messages.append(ref_image_msg)
                    self.logger.info(f"[Locator] Reference image injected: {os.path.basename(url) if url else 'unknown'} (resolved from short name)" if resolved_url != url else f"[Locator] Reference image injected: {os.path.basename(url) if url else 'unknown'}")
                else:
                    try:
                        tool_result = await self._invoke_geo_tool(
                            tools, tool_call, tool_exec_config
                        )
                    except Exception as e:
                        tool_result = f"Error: {str(e)}"
                    messages.append(
                        ToolMessage(
                            tool_call_id=tool_call["id"],
                            name=tool_name,
                            content=str(tool_result),
                        )
                    )
                    if str(tool_result).startswith("Error: Tool ") and "not found" in str(tool_result):
                        messages.append(
                            HumanMessage(
                                content=(
                                    "SYSTEM: Stop calling non-existent tools. "
                                    "Use read_skill_tool for manuals, then output ONLY JSON "
                                    "with region_bundles (3-5 candidates)."
                                )
                            )
                        )

            self.logger.info(
                f"[Locator r{round}] step {step + 1} completed; "
                f"executed {executed_tool_calls} tool call(s), "
                f"skipped {duplicate_count} duplicate proposal(s)"
            )

        log_agent_reasoning_trace(
            {"messages": messages},
            phase="Locator-r0",
            logger=self.logger,
            mode="full",
        )

        analysis_text = self._geo_round0_analysis_text(messages, final_response)
        if isinstance(analysis_text, list):
            analysis_text = self._message_content_str(analysis_text)
        self._apply_geo_round0(state, analysis_text or "")
        if self._only_fallback_hypotheses(state):
            recovered = await self._recover_geo_bootstrap_json_from_transcript(
                state,
                messages=messages,
                task_text=task_text,
                seed_text=analysis_text or "",
            )
            if not recovered and self._only_fallback_hypotheses(state):
                await self._geo_recover_bootstrap_json(state)

        self._log_structured(
            phase="Locator-r0-node-complete",
            agent_kind="geo",
            result={
                "round": 0,
                "source": "node-complete",
                "region_bundles": [
                    summarize_region_bundle(b)
                    for b in (state.get("region_bundles") or [])
                ],
                "hypotheses": [
                    summarize_hypothesis(h) for h in (state.get("hypotheses") or [])
                ],
            },
        )
        self.logger.info(
            f"[Locator r0] completed，hypotheses={len(state.get('hypotheses', []))}, "
            f"level={state.get('level', 0)}"
        )
        return state

    async def _slice_enhanced_node(self, state: AgentState) -> AgentState:
        """Slice enhanced node helper."""
        segments = state.get("segments", [])
        if not segments:
            self.logger.warning("[Scout] No segments to analyze")
            state["slice_analyses"] = state.get("slice_analyses") or []
            state["slice_evidence"] = state.get("slice_evidence") or []
            state["slice_clues"] = state.get("slice_clues") or []
            return state

        hypotheses = self._hypotheses_for_slice(state)
        exploration_only = not hypotheses
        if exploration_only:
            self.logger.info("[Scout] No Geo candidates; entering observation-only exploration mode")

        tag = state.get("slice_task_tag") or "slice"
        task = state.get("slice_task")
        input_mode = self._resolve_slice_input_mode(state, tag, task)
        initial_segments, mode_label, skipped = self._segments_for_slice_task(
            state, tag, task
        )
        plan = self._build_slice_execution_plan(
            state,
            hypotheses,
            tag=tag,
            task=task,
            input_mode=input_mode,
            segments_to_run=initial_segments,
        )
        segments_to_run = list(plan.get("segments") or [])
        phase = str(plan.get("phase") or "")
        self.logger.info(
            f"[Scout] pass={mode_label} mode={input_mode} "
            f"Observing {len(hypotheses)} candidate contexts, "
            f"this call analyzes {len(segments_to_run)}/{len(segments)} segment(s)"
            + (f" (skipped {skipped} already-analyzed/non-target segment(s))" if skipped else "")
            + (" [exploration-only]" if exploration_only else "")
            + (f" phase={phase}" if phase else "")
        )

        if not segments_to_run:
            if tag == "slice_refine":
                self.logger.info(
                    "[Scout] refine has no target slices; keeping existing slice results without another Slice LLM call"
                )
                self._log_structured(
                    phase="Scout-r0-complete",
                    agent_kind="slice",
                    result={
                        "round": 0,
                        "segments_analyzed": len(state.get("slice_analyses") or []),
                        "slice_clues_n": len(state.get("slice_clues") or []),
                        "phase": phase,
                        "success_criteria": plan.get("success_criteria") or "",
                        "grounding_queries_n": len(self._collect_grounding_queries(state)),
                        "evidence_pack_bundles": list(
                            ((state.get("evidence_pack") or {}).get("per_bundle") or {}).keys()
                        )[:12],
                    },
                )
                return state
            self.logger.warning("[Scout] No segments to analyze")
            return state

        prev_analyses = list(state.get("slice_analyses") or [])
        prev_clues = list(state.get("slice_clues") or [])

        all_slice_results: List[Dict[str, Any]] = []
        all_slice_clues: List[Dict[str, Any]] = []

        for idx, segment in enumerate(segments_to_run, 1):
            segment_id = _segment_slice_id(segment) or f"seg_{idx}"
            segment_path = segment.get("save_path")
            keyword = segment.get("keyword", "")

            if not segment_path or not os.path.exists(segment_path):
                self.logger.warning(f"[Scout] Skipping invalid segment: {segment_id}")
                continue

            try:
                slice_result = await self._analyze_single_slice_enhanced(
                    slice_image_path=segment_path,
                    segment_id=segment_id,
                    keyword=keyword,
                    hypotheses=hypotheses,
                    state=state,
                    pass_tag=tag,
                    input_mode=input_mode,
                )

                analysis_data = slice_result.get("parsed", {})
                if analysis_data:
                    all_slice_results.append(slice_result)
                    all_slice_clues.append(
                        {
                            **analysis_data,
                            "round": 0,
                            "segment_id": segment_id,
                            "keyword": keyword,
                        }
                    )
                    ingested = (
                        len(analysis_data.get("semantic_clues") or [])
                        + len(analysis_data.get("entity_mentions") or [])
                        + len(analysis_data.get("grounding_hints") or [])
                    )
                    self._log_structured(
                        phase=f"Scout-r0-{segment_id}",
                        agent_kind="slice",
                        result={
                            "round": 0,
                            "segment_id": segment_id,
                            "keyword": keyword or "",
                            "phase": phase,
                            "success_criteria": plan.get("success_criteria") or "",
                            "parsed": summarize_slice_parsed(analysis_data),
                            "ingested_observation_entries": ingested,
                            "hypotheses": [
                                summarize_hypothesis(h) for h in hypotheses
                            ],
                        },
                    )

                self.logger.info(f"[Scout] {segment_id} completed")
                if plan.get("stop_after_groundable") and self._slice_plan_success_met(
                    plan,
                    all_slice_clues,
                ):
                    self.logger.info(
                        f"[Scout] {segment_id} reached phase success criteria for {phase}; stopping early"
                    )
                    break
            except Exception as e:
                self.logger.error(f"[Scout] {segment_id} failed: {e}")

        self._mark_slice_attempts(
            state,
            segment_ids=[_segment_slice_id(s) or "" for s in segments_to_run],
            tag=tag,
        )

        rerun_ids = {sid for s in segments_to_run if (sid := _segment_slice_id(s))}

        def _analysis_segment_id(entry: Dict[str, Any]) -> Optional[str]:
            return entry.get("segment_id") or (entry.get("parsed") or {}).get(
                "segment_id"
            )

        merged_analyses = [
            a for a in prev_analyses if _analysis_segment_id(a) not in rerun_ids
        ]
        merged_analyses.extend(all_slice_results)
        state["slice_analyses"] = merged_analyses

        clues_by_seg = {
            self._slice_clue_entry_key(c): c
            for c in prev_clues
            if self._slice_clue_entry_key(c)
        }
        for clue in all_slice_clues:
            clue_key = self._slice_clue_entry_key(clue)
            if clue_key:
                clues_by_seg[clue_key] = clue
        state["slice_clues"] = list(clues_by_seg.values())
        all_slice_clues = state["slice_clues"]

        if plan.get("run_clue_synthesis") and sum(
            1
            for clue in all_slice_clues
            if isinstance(clue, dict) and self._is_real_slice_clue_entry(clue)
        ) >= 2:
            synth = await self._run_clue_synthesis_exploration(
                state, hypotheses=hypotheses
            )
            if synth:
                all_slice_clues.append(synth)
                synth_key = self._slice_clue_entry_key(synth) or "derived::clue_synthesis"
                clues_by_seg[synth_key] = synth
                state["slice_clues"] = list(clues_by_seg.values())
                all_slice_clues = state["slice_clues"]

        self._update_slice_exploration_state(state, all_slice_clues)
        state["slice_evidence"] = [
            str(clue.get("observation") or "").strip()
            for entry in all_slice_clues
            if isinstance(entry, dict)
            for clue in (entry.get("semantic_clues") or [])
            if isinstance(clue, dict) and str(clue.get("observation") or "").strip()
        ][:50]

        observation_candidate_context = list(state.get("all_candidates") or hypotheses or [])
        state["evidence_pack"] = self._build_enhanced_evidence_pack(
            observation_candidate_context,
            all_slice_clues,
        )

        semantic_clue_count = sum(
            len((c.get("semantic_clues") or []))
            for c in all_slice_clues
            if isinstance(c, dict)
        )
        self.logger.info(
            f"[Scout] Analysis completed: {len(all_slice_results)} segment(s), "
            f"{semantic_clue_count} semantic clues, "
            f"{len(self._collect_grounding_queries(state))} grounding queries, "
            f"{state.get('slice_exploration', {}).get('inferred_regions_count', 0)} inferred_regions"
        )
        self._log_structured(
            phase="Scout-r0-complete",
            agent_kind="slice",
            result={
                "round": 0,
                "segments_analyzed": len(state.get("slice_analyses") or []),
                "slice_clues_n": len(state.get("slice_clues") or []),
                "phase": phase,
                "success_criteria": plan.get("success_criteria") or "",
                "executed_segments": [_segment_slice_id(s) or "" for s in segments_to_run],
                "grounding_queries_n": len(self._collect_grounding_queries(state)),
                "evidence_pack_bundles": list(
                    ((state.get("evidence_pack") or {}).get("per_bundle") or {}).keys()
                )[:12],
            },
        )

        return state

    def _convert_rival_to_hypothesis(self, rival: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Convert rival to hypothesis helper."""
        proposed_region = rival.get("proposed_region", {})
        if not proposed_region:
            return None

        return {
            "id": rival.get("id", f"rival_{len(rival)}"),
            "source": "slice_rival",
            "status": "open",
            "confidence": 0.5,
            "confidence_band": "medium",
            "location": {
                "country": proposed_region.get("country"),
                "state": proposed_region.get("admin_chain", [{}])[1].get("name")
                    if len(proposed_region.get("admin_chain", [])) > 1 else None,
                "city": proposed_region.get("admin_chain", [{}])[2].get("name")
                    if len(proposed_region.get("admin_chain", [])) > 2 else None,
                "region": None,
                "county": None,
                "township": None,
                "street": None,
            },
            "region_bundle": {
                **proposed_region,
                "id": rival.get("id", "rival_unknown"),
            },
            "triggered_by_clues": rival.get("triggered_by_clues", []),
            "evidence_summary": rival.get("evidence_summary", ""),
            "supporting_evidence": [],
            "contradicting_evidence": [],
        }

    def _build_enhanced_evidence_pack(
        self,
        candidates: List[Dict[str, Any]],
        slice_clues: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Build enhanced evidence pack helper."""
        per_bundle = {}
        top_clues = []
        real_slice_clues = [
            clue_entry
            for clue_entry in (slice_clues or [])
            if isinstance(clue_entry, dict) and self._is_real_slice_clue_entry(clue_entry)
        ]

        for cand in candidates:
            cid = cand.get("id", "unknown")
            per_bundle[cid] = {
                "support": len(cand.get("supporting_evidence", [])),
                "contradict": len(cand.get("contradicting_evidence", [])),
                "source": cand.get("source", "geo_0"),
                "location": cand.get("location", {}),
            }

        for clue_entry in slice_clues:
            for clue in clue_entry.get("semantic_clues", []):
                if clue.get("strength") == "strong":
                    top_clues.append({
                        "segment_id": clue_entry.get("segment_id"),
                        "source_id": self._slice_clue_entry_key(clue_entry),
                        "dimension": clue.get("dimension"),
                        "observation": clue.get("observation", "")[:100],
                    })

        return {
            "per_bundle": per_bundle,
            "top_clues": top_clues[:10],
            "observation_pool": self._observation_pool_from_slice_clues(real_slice_clues)[:50],
            "total_slices": len(real_slice_clues),
            "entity_mentions": [
                mention
                for clue_entry in real_slice_clues
                for mention in (clue_entry.get("entity_mentions") or [])
                if isinstance(mention, dict)
            ][:20],
            "grounding_hints": [
                hint
                for clue_entry in real_slice_clues
                for hint in (clue_entry.get("grounding_hints") or [])
                if isinstance(hint, dict)
            ][:20],
            "inferred_regions": self._collect_inferred_regions(slice_clues),
            "exploration": {
                "inferred_regions_count": len(self._collect_inferred_regions(slice_clues)),
                "clue_analyses_n": sum(
                    1 for c in slice_clues if isinstance(c, dict) and c.get("clue_analysis")
                ),
            },
        }

    async def _run_clue_synthesis_exploration(
        self,
        state: AgentState,
        *,
        hypotheses: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """Run clue synthesis exploration helper."""
        prior_text = self._aggregate_prior_clues_text(state)
        if prior_text == "(no prior clues yet)":
            return None
        source_segment_ids = sorted(
            {
                str(entry.get("segment_id") or "").strip()
                for entry in (state.get("slice_clues") or [])
                if isinstance(entry, dict) and self._is_real_slice_clue_entry(entry)
            }
        )
        from osint_agents.utils.models import langchain_vl_llm

        system_prompt = self._slice_system_prompt()
        task_text = SLICE_EXPLORE_CLUES_USER_PROMPT_TEMPLATE.format(
            prior_clues_text=prior_text,
            hypotheses_text=self._format_hypotheses_text_for_slice(hypotheses),
        )
        if (
            getattr(self, "external_tools_mode", EXTERNAL_TOOLS_MODE_FULL)
            == EXTERNAL_TOOLS_MODE_DISABLED
        ):
            task_text = self._without_external_tool_directions(task_text)
            task_text += (
                "\n\n[NO-TOOLS INPUT CONTRACT]\n"
                "Use only the supplied prior observations and CSG context. "
                "Do not request or assume external lookup."
            )
        if self._use_skills and self._skill_policy is not None:
            task_text = augment_slice_task(
                task_text,
                hypotheses,
                self._skill_policy,
                metadata_only=True,
            )

        slice_agent = create_langchain_scout_agent(
            segment_id="clue_synthesis",
            skill_policy=self._skill_policy,
            system_prompt=system_prompt,
            llm=langchain_vl_llm,
            external_tools_enabled=(
                getattr(self, "external_tools_mode", EXTERNAL_TOOLS_MODE_FULL)
                != EXTERNAL_TOOLS_MODE_DISABLED
            ),
        )
        messages = [HumanMessage(content=[{"type": "text", "text": task_text}])]
        config = merge_with_graph_config(
            {
                "run_name": "Scout-clue-synthesis",
                "tags": ["scout", "exploration", "clue_synthesis"],
                "metadata": {"input_mode": "prior_clues", "hypotheses_count": len(hypotheses)},
            }
        )
        try:
            result = await ainvoke_with_retry(
                slice_agent,
                {"messages": messages},
                config=config,
                label="Scout-clue-synthesis",
            )
            initial_structured = self._extract_valid_slice_payload_from_result(
                result, segment_id="clue_synthesis", warn_on_failure=False
            )
            structured = await self._recover_slice_payload_without_tools(
                result=result,
                segment_id="clue_synthesis",
                keyword="aggregated_clues",
                hypotheses=hypotheses,
                task_text=task_text,
                slice_image_path="",
                input_mode="prior_clues",
                label="Scout-clue-synthesis-json-finalizer",
                seed_payload=(initial_structured or {}).get("parsed"),
            )
            if structured is None:
                structured = initial_structured
            if structured is None:
                return None
            parsed = self._sanitize_slice_observation_payload(
                structured.get("parsed"), hypotheses=hypotheses
            ) or {}
            parsed.pop("segment_id", None)
            parsed["entry_id"] = "clue_synthesis"
            parsed["clue_origin"] = "cross_slice_synthesis"
            parsed["source_segment_ids"] = source_segment_ids
            parsed["is_derived"] = True
            parsed["keyword"] = "aggregated_clues"
            self.logger.info("[Scout] Completed clue-synthesis exploration")
            return parsed
        except Exception as e:
            self.logger.warning(f"[Scout] Clue-synthesis exploration failed: {e}")
            return None

    async def _analyze_single_slice_enhanced(
        self,
        slice_image_path: str,
        segment_id: str,
        keyword: str,
        hypotheses: List[Dict[str, Any]],
        state: AgentState,
        *,
        pass_tag: str = "slice",
        input_mode: str = "image_slice",
    ) -> Dict[str, Any]:
        """Analyze single slice enhanced helper."""
        from osint_agents.utils.models import langchain_vl_llm

        system_prompt = self._slice_system_prompt()

        task_text = self._build_slice_user_prompt(
            state,
            round=0,
            segment_id=segment_id,
            slice_image_path=slice_image_path,
            keyword=keyword,
            hypotheses=hypotheses,
            input_mode=input_mode,
        )
        if self._use_skills and self._skill_policy is not None:
            task_text = augment_slice_task(
                task_text,
                hypotheses,
                self._skill_policy,
                keyword=keyword,
                metadata_only=True,
            )

        slice_agent = create_langchain_scout_agent(
            segment_id=segment_id,
            skill_policy=self._skill_policy,
            system_prompt=system_prompt,
            llm=langchain_vl_llm,
            external_tools_enabled=(
                getattr(self, "external_tools_mode", EXTERNAL_TOOLS_MODE_FULL)
                != EXTERNAL_TOOLS_MODE_DISABLED
            ),
        )

        content_parts: List[Dict[str, Any]] = [{"type": "text", "text": task_text}]
        use_image = input_mode in ("image_slice", "hybrid") and slice_image_path
        if use_image and os.path.exists(slice_image_path):
            image_data_url = prepare_image_for_locator(slice_image_path)
            content_parts.insert(
                0, {"type": "image_url", "image_url": {"url": image_data_url}}
            )

        messages = [HumanMessage(content=content_parts)]

        config = merge_with_graph_config(
            {
                "run_name": f"Scout-enhanced-{segment_id}",
                "tags": ["scout", "evidence_collection", "round_0", "enhanced"],
                "metadata": {
                    "segment_id": segment_id,
                    "keyword": keyword,
                    "image_path": slice_image_path,
                    "hypotheses_count": len(hypotheses),
                    "input_mode": input_mode,
                },
            }
        )
        self._local_evidence_counters["scout_calls"] = int(
            self._local_evidence_counters.get("scout_calls", 0) or 0
        ) + 1
        result = await ainvoke_with_retry(
            slice_agent,
            {"messages": messages},
            config=config,
            label=f"Scout-enhanced-{segment_id}",
        )
        trace_phase = f"Scout-{pass_tag}-{segment_id}"
        log_agent_reasoning_trace(
            result,
            phase=trace_phase,
            logger=self.logger,
            mode="compact",
        )
        initial_structured = self._extract_valid_slice_payload_from_result(
            result, segment_id=segment_id, warn_on_failure=False
        )
        structured = await self._recover_slice_payload_without_tools(
            result=result,
            segment_id=segment_id,
            keyword=keyword,
            hypotheses=hypotheses,
            task_text=task_text,
            slice_image_path=slice_image_path,
            input_mode=input_mode,
            label=f"Scout-enhanced-{segment_id}-json-finalizer",
            seed_payload=(initial_structured or {}).get("parsed"),
        )
        if structured is None:
            structured = initial_structured

        if structured is None:
            content = parse_agent_response(result)
            fallback_parsed = safe_json_loads_from_text(
                content,
                attempt_repair=True,
                label="Scout-structured-fallback",
            )
            parsed = (
                self._sanitize_slice_observation_payload(
                    fallback_parsed, hypotheses=hypotheses
                )
                if self._is_valid_slice_analysis_payload(fallback_parsed)
                else None
            )
            source = "parse_agent_response"
        else:
            content = structured.get("raw_response", "")
            parsed = self._sanitize_slice_observation_payload(
                structured.get("parsed"), hypotheses=hypotheses
            )
            source = structured.get("source", "messages")

        return {
            "segment_id": segment_id,
            "pass": pass_tag,
            "parsed": parsed,
            "raw_response": content,
            "source": source,
        }

    async def _geo_synthesis_node(self, state: AgentState) -> AgentState:
        """Geo synthesis node helper."""
        all_candidates = list(state.get("all_candidates", []) or [])
        evidence_pack = dict(state.get("evidence_pack", {}) or {})
        if (
            self.evidential_state_mode
            in CHRONOLOGICAL_EVIDENTIAL_STATE_MODES
        ):
            evidence_pack["chronological_evidence_context"] = (
                self._chronological_context.render()
            )
            evidence_pack["critic_assessments"] = list(
                state.get("critic_assessments") or []
            )
        execution_scope = self._build_geo_execution_scope(
            state,
            all_candidates,
            evidence_pack,
        )
        candidates = list(execution_scope.get("candidates") or [])
        evidence_pack = dict(execution_scope.get("evidence_pack") or {})
        target_hyp_ids = list(execution_scope.get("target_hyp_ids") or [])
        parent_hyp_id = execution_scope.get("parent_hyp_id")
        phase = str(execution_scope.get("phase") or "")
        success_criteria = str(execution_scope.get("success_criteria") or "")

        if not candidates:
            self.logger.warning("[Geo Synthesis] No candidates available for synthesis validation")
            return state

        self.logger.info(
            f"[Geo Synthesis] Starting synthesis validation across {len(candidates)} candidate(s)"
            + (f" phase={phase}" if phase else "")
        )

        synthesis_result = await self._run_geo_synthesis(
            candidates=candidates,
            evidence_pack=evidence_pack,
            image_path=state["image_path"],
            target_hyp_ids=target_hyp_ids,
            parent_hyp_id=parent_hyp_id,
        )

        parsed = synthesis_result.get("parsed", {})
        refined_candidates = parsed.get("refined_candidates", [])

        if refined_candidates:
            if self._constraint:
                from osint_agents.utils.region_bundle_utils import admin_chain_to_location
                aligned_refined = []
                for cand in refined_candidates:
                    rb = cand.get("region_bundle")
                    if not isinstance(rb, dict) and isinstance(cand.get("location"), dict):
                        loc = cand.get("location") or {}
                        rb = {
                            "country": loc.get("country"),
                            "state": loc.get("state"),
                            "city": loc.get("city"),
                            "county": loc.get("county") or loc.get("district"),
                            "township": loc.get("township"),
                            "street": loc.get("street")
                        }
                    if isinstance(rb, dict):
                        aligned_rb = self._align_bundle_with_constraint_divisions(rb)
                        if len(aligned_rb.get("admin_chain", [])) >= 2:
                            cand["region_bundle"] = aligned_rb
                            cand["location"] = admin_chain_to_location(aligned_rb["admin_chain"], aligned_rb["country"])
                            aligned_refined.append(cand)
                refined_candidates = aligned_refined

            valid_segment_ids = {
                str(seg.get("id") or seg.get("segment_id")).strip()
                for seg in (state.get("segments") or [])
                if isinstance(seg, dict) and str(seg.get("id") or seg.get("segment_id") or "").strip()
            }
            refined_candidates = self._attach_parent_hypotheses(refined_candidates, all_candidates)
            raw_refined_count = len(refined_candidates)
            refined_candidates = self._sanitize_refined_candidates(
                refined_candidates,
                all_candidates,
                evidence_pack=evidence_pack,
                valid_segment_ids=valid_segment_ids,
            )
            dropped_for_missing_slice_support = raw_refined_count - len(refined_candidates)
            if dropped_for_missing_slice_support > 0:
                self.logger.warning(
                    "[GeoSynthesis] Dropped %d refined candidates lacking real slice-bound supporting evidence",
                    dropped_for_missing_slice_support,
                )
            self._append_graph_audit(
                "geo_synthesis_output",
                {
                    "round": int(state.get("graph_round", 0) or 0),
                    "input_candidates": candidates,
                    "execution_scope": execution_scope,
                    "requested_target_hyp_ids": target_hyp_ids,
                    "requested_parent_hyp_id": parent_hyp_id,
                    "phase": phase,
                    "success_criteria": success_criteria,
                    "parsed": parsed,
                    "refined_candidates": refined_candidates,
                    "dropped_refined_candidates": max(
                        0,
                        len(parsed.get("refined_candidates", []) or []) - len(refined_candidates),
                    ),
                    "eliminated_candidates": parsed.get("eliminated_candidates", []),
                    "raw_response": synthesis_result.get("raw_response"),
                },
            )
            if not refined_candidates:
                self.logger.warning(
                    "[Geo Synthesis] dropped all refined candidates because none carried explicit obs-derived support evidence"
                )
                return state
            state["hypotheses"] = refined_candidates
            state["all_candidates"] = refined_candidates
            # Override LLM-estimated gps with table/amap coords (constraint no-op otherwise)
            self._resolve_hypotheses_gps(state["hypotheses"])
            state["level"] = 1
            self.logger.info(
                f"[Geo Synthesis] Completed: produced {len(refined_candidates)} refined candidate(s)"
            )

            eliminated = parsed.get("eliminated_candidates", [])
            if eliminated:
                state["eliminated_candidates"] = eliminated
                self.logger.info(
                    f"[Geo Synthesis] Eliminated {len(eliminated)} candidate(s)"
                )
        else:
            self.logger.warning(
                "[Geo Synthesis] No refined candidates produced; falling back to the best existing candidate"
            )
            best_cand = self._select_best_candidate(candidates)
            if best_cand:
                best_cand["status"] = "fallback_selected"
                state["hypotheses"] = [best_cand]
                state["all_candidates"] = [best_cand]

        return state

    async def _run_geo_synthesis(
        self,
        candidates: List[Dict[str, Any]],
        evidence_pack: Dict[str, Any],
        image_path: str,
        target_hyp_ids: Optional[List[str]] = None,
        parent_hyp_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run geo synthesis helper."""
        from osint_agents.utils.models import langchain_vl_llm

        task_text = self._build_geo_synthesis_user_prompt(
            candidates=candidates,
            evidence_pack=evidence_pack,
            image_path=image_path,
            target_hyp_ids=target_hyp_ids,
            parent_hyp_id=parent_hyp_id,
        )

        image_data_url = prepare_image_for_locator(image_path)
        messages = [
            SystemMessage(content=self._geo_system_prompt(mode="synthesis")),
            HumanMessage(content=[
                {"type": "image_url", "image_url": {"url": image_data_url}},
                {"type": "text", "text": task_text},
            ])
        ]

        config = merge_with_graph_config({
            "run_name": "GeoSynthesis",
            "tags": ["geo_synthesis", "round_1"],
        })

        response = await ainvoke_with_retry(
            langchain_vl_llm,
            messages,
            config=config,
            label="GeoSynthesis",
        )

        content = response.content if hasattr(response, 'content') else str(response)
        parsed = safe_json_loads_from_text(content, label="GeoSynthesis")

        return {
            "parsed": parsed,
            "raw_response": content,
        }

    def _update_state_with_hypotheses(
        self,
        state: AgentState,
        hypotheses: List[Dict[str, Any]],
        *,
        bootstrap_round: bool = False,
    ):
        """Update state with hypotheses helper."""
        if not hypotheses:
            return

        hypotheses = self._drop_refute_only_non_bootstrap_candidates(
            hypotheses,
            context="update_state_with_hypotheses",
        )
        if not hypotheses:
            return

        state["hypotheses"] = hypotheses

        has_street = any(h.get("location", {}).get("street") for h in hypotheses)
        has_township = any(h.get("location", {}).get("township") for h in hypotheses)
        has_city = any(h.get("location", {}).get("city") for h in hypotheses)
        if has_street or has_township:
            state["level"] = 2
        elif has_city:
            state["level"] = max(state.get("level", 0), 1)
        elif bootstrap_round:
            state["level"] = 0

    def _create_fallback_final_location(
        self, hypotheses: List[Dict[str, Any]], reasoning: str
    ) -> Dict[str, Any]:
        """Create fallback final location helper."""
        best_hyp = self._select_best_hypothesis(hypotheses)
        if not best_hyp and hypotheses:
            best_hyp = hypotheses[0]

        location_obj = (
            best_hyp.get("location", {}) if best_hyp else {"country": "Unknown"}
        )
        location_obj = self._ensure_location_has_country(location_obj, hypotheses)

        gps_fb = gps_from_geo_candidate(best_hyp) if best_hyp else {"lat": None, "lon": None}
        selected_hypothesis_id = (
            self._validation_hypothesis_id(best_hyp) if best_hyp else None
        )

        return {
            "selected_hypothesis_id": selected_hypothesis_id,
            "selection_mapping": "deterministic_validation_fallback",
            "location": location_obj,
            "confidence": 0.2,
            "geo_confidence": 0.2,
            "reasoning": reasoning,
            "evidence_summary": {},
            "evidence": list((best_hyp or {}).get("supporting_evidence") or [])[:50],
            "gps": gps_fb,
            "status": "validation_fallback",
        }

    @staticmethod
    def _create_ablation2_validation_failure(reasoning: str) -> Dict[str, Any]:
        """Fail closed without consulting a hidden materialized candidate rank."""
        return {
            "selected_hypothesis_id": None,
            "selection_mapping": "ablation2_chronological_failure",
            "location": None,
            "confidence": 0.0,
            "geo_confidence": 0.0,
            "reasoning": str(reasoning),
            "evidence_summary": {},
            "evidence": [],
            "gps": {"lat": None, "lon": None},
            "status": "ablation2_chronological_failure",
        }

    @staticmethod
    def _filter_quality_grounded_facts(
        facts: List[Dict[str, Any]], max_count: int = 10
    ) -> List[Dict[str, Any]]:
        """Filter quality grounded facts helper."""
        quality_facts = [
            f for f in facts
            if isinstance(f, dict) and not (
                str(f.get("name_match_level") or "none") == "none"
                and int(f.get("query_specificity_score") or 0) < 0
            )
        ]
        quality_facts.sort(
            key=lambda f: int(f.get("query_specificity_score") or 0),
            reverse=True,
        )
        return quality_facts[:max_count]

    @staticmethod
    def _filter_quality_discovered_candidates(
        candidates: List[Dict[str, Any]], max_count: int = 10
    ) -> List[Dict[str, Any]]:
        """Filter quality discovered candidates helper."""
        quality = []
        for cand in candidates:
            if not isinstance(cand, dict):
                continue
            evidence = cand.get("supporting_evidence") or []
            poi_evidences = [
                e for e in evidence
                if isinstance(e, dict) and e.get("evidence_type") == "poi_anchor"
            ]
            if poi_evidences and all(
                str(e.get("name_match_level") or "none") == "none"
                and int(e.get("query_specificity_score") or 0) < 0
                for e in poi_evidences
            ):
                continue
            quality.append(cand)
        return quality[:max_count]

    def _format_evidence_pack_for_validation(
        self, evidence_pack: Dict[str, Any], max_chars: int = 5000
    ) -> str:
        """Format evidence pack for validation helper."""
        lines: List[str] = []

        per_bundle = evidence_pack.get("per_bundle") or {}
        if per_bundle:
            lines.append("### Candidate Evidence Summary")
            for bundle_id, info in per_bundle.items():
                loc = info.get("location", {}) if isinstance(info, dict) else {}
                loc_parts = [str(loc.get(k)) for k in ("city", "state", "country")
                             if loc.get(k) and str(loc.get(k)).lower() not in ("none", "null")]
                loc_str = " | ".join(loc_parts) or "Unknown"
                sup = info.get("support", 0) if isinstance(info, dict) else 0
                con = info.get("contradict", 0) if isinstance(info, dict) else 0
                lines.append(f"- {bundle_id} ({loc_str}): +{sup} support / -{con} contradict")

        top_clues = evidence_pack.get("top_clues") or []
        if top_clues:
            lines.append("\n### Key Clues (strong)")
            for clue in top_clues[:8]:
                if not isinstance(clue, dict):
                    continue
                lines.append(
                    f"- [{clue.get('dimension', '?')}] "
                    f"(segment {clue.get('segment_id', '?')}): "
                    f"{str(clue.get('observation', ''))[:120]}"
                )

        entity_mentions = evidence_pack.get("entity_mentions") or []
        if entity_mentions:
            lines.append("\n### Entity Mentions")
            for mention in entity_mentions[:12]:
                if not isinstance(mention, dict):
                    continue
                text = str(mention.get("text") or "")
                mtype = str(mention.get("type") or "other")
                conf = mention.get("confidence", 0)
                try:
                    conf_f = float(conf)
                except (TypeError, ValueError):
                    conf_f = 0.0
                lines.append(f"- [{mtype}] \"{text}\" (conf: {conf_f:.1f})")

        # Layer 4: inferred_regions
        inferred_regions = evidence_pack.get("inferred_regions") or []
        if inferred_regions:
            lines.append("\n### Inferred Regions")
            for region in inferred_regions[:6]:
                if isinstance(region, dict):
                    name = region.get("region_name") or region.get("name") or str(region)
                else:
                    name = str(region)
                lines.append(f"- {name}")

        obs_pool = evidence_pack.get("observation_pool") or []
        if obs_pool:
            strength_rank = {"strong": 0, "medium": 1, "weak": 2}
            sorted_obs = sorted(
                obs_pool,
                key=lambda o: strength_rank.get(
                    o.get("strength", "weak") if isinstance(o, dict) else "weak", 3
                ),
            )
            lines.append("\n### Observation Pool (selected)")
            budget = max_chars - len("\n".join(lines)) - 200
            for idx, obs in enumerate(sorted_obs):
                if not isinstance(obs, dict):
                    continue
                entry = (
                    f"- [{obs.get('strength', '?')}|{obs.get('evidence_type', '?')}] "
                    f"(seg {obs.get('segment_id', '?')}): "
                    f"{str(obs.get('observation', ''))[:150]}"
                )
                if budget - len(entry) < 0:
                    remaining = len(sorted_obs) - idx
                    lines.append(f"... ({remaining} more entries omitted)")
                    break
                lines.append(entry)
                budget -= len(entry)

        return "\n".join(lines)

    def _build_ablation2_chronological_validation_task(
        self,
        valid_hypothesis_ids: List[str],
    ) -> str:
        """Build a ledger-only final decision prompt for Ablation-2.

        Candidate IDs are exposed solely as the machine-readable selection
        interface.  Candidate attributes, evidence and revisions must be
        recovered from the append-only event sequence below.
        """
        return (
            "Ablation-2 Chronological Validation Prompt:\n"
            "The chronological event ledger below is your ONLY evidential "
            "state. Do not assume a hidden candidate table, evidence pack, "
            "ranking, graph, current-state snapshot, or deleted event. "
            "Reconstruct candidate credibility from event order; later "
            "assessments may correct earlier events, but history remains visible.\n\n"
            "Select exactly one candidate ID from this technical allow-list, "
            "or return selected_hypothesis_id=null and location=null when the "
            "ledger cannot support any candidate:\n"
            + json.dumps(valid_hypothesis_ids, ensure_ascii=False)
            + "\n\n[APPEND-ONLY CHRONOLOGICAL EVENT LEDGER]\n"
            + self._chronological_context.render()
            + "\n\nReturn only the JSON object required by the ValidationAgent "
            "output schema. The final_location object MUST use this exact "
            "selection shape (fill in the remaining schema fields normally):\n"
            '{"final_location":{"selected_hypothesis_id":'
            '"EXACT_ID_FROM_ALLOW_LIST","location":{...}}}\n'
            "Do not omit selected_hypothesis_id when location is non-null. "
            "Do not invent evidence or a candidate outside the allow-list."
        )

    async def _validation_node(self, state: AgentState) -> AgentState:
        """Validation node helper."""
        self.logger.info("[ValidationAgent] Starting hypothesis adjudication and final location selection")

        slice_analyses = state.get("slice_analyses", [])

        hypotheses = state.get("hypotheses", [])

        if not hypotheses:
            raise DegradedPredictionError(
                "ValidationAgent has no hypotheses to adjudicate "
                "(upstream produced none); cannot determine a real location — "
                "failing the run for retry"
            )

        bootstrap_count = len([h for h in hypotheses if h.get("phase") == "bootstrap"])
        refined_count = len([h for h in hypotheses if h.get("phase") == "refined"])
        discovered_count = len(state.get("discovered_candidates") or [])
        grounded_fact_count = len(state.get("grounded_facts") or [])
        rejected_count = len([h for h in hypotheses if h.get("status") == "rejected"])
        
        self.logger.info(
            f"[ValidationAgent] Evaluating {len(hypotheses)} hypotheses: "
            f"{bootstrap_count} bootstrap, {refined_count} refined, "
            f"{discovered_count} discovered, {grounded_fact_count} grounded facts, "
            f"{rejected_count} rejected"
        )

        hypotheses_info = "\n".join(self._build_hypothesis_info_text(hypotheses, None))
        evidence_pack = state.get("evidence_pack") or {}
        synthesis = state.get("geo_synthesis_notes") or ""
        if not synthesis.strip() and len(hypotheses) > 1:
            hyp_summaries = []
            for i, h in enumerate(hypotheses[:5]):
                if not isinstance(h, dict):
                    continue
                loc = h.get("location") or {}
                city = loc.get("city") or loc.get("state") or loc.get("country") or "?"
                n_sup = len(h.get("supporting_evidence", []))
                n_con = len(h.get("contradicting_evidence", []))
                hyp_summaries.append(f"H{i}({city}): +{n_sup}/-{n_con}")
            if hyp_summaries:
                synthesis = (
                    f"Focus question: Among {', '.join(hyp_summaries)}, "
                    f"which has the most consistent cross-slice support and fewest strong contradictions?"
                )
        refine_slice_segments = sum(
            1
            for c in (state.get("slice_clues") or [])
            if isinstance(c, dict) and c.get("round") == 1
        )

        task_text = format_validation_final_task(
            hypotheses_count=len(hypotheses),
            bootstrap_count=bootstrap_count,
            refined_count=refined_count,
            discovered_count=discovered_count,
            grounded_fact_count=grounded_fact_count,
            rejected_count=rejected_count,
            evidence_pack_json=self._format_evidence_pack_for_validation(evidence_pack),
            grounded_facts_json=json.dumps(
                self._filter_quality_grounded_facts(
                    state.get("grounded_facts") or []
                ),
                ensure_ascii=False,
                indent=2,
            ),
            discovered_candidates_json=json.dumps(
                self._filter_quality_discovered_candidates(
                    state.get("discovered_candidates") or []
                ),
                ensure_ascii=False,
                indent=2,
            ),
            synthesis_text=synthesis,
            refine_slice_segments=refine_slice_segments,
            hypotheses_info=hypotheses_info,
        )
        valid_hypothesis_ids = [
            self._validation_hypothesis_id(hypothesis)
            for hypothesis in hypotheses
            if self._validation_hypothesis_id(hypothesis)
        ]
        ablation2_chronological = bool(
            getattr(self, "_ablation2_chronological_context", False)
        )
        if ablation2_chronological:
            task_text = self._build_ablation2_chronological_validation_task(
                valid_hypothesis_ids
            )
        task_text += (
            "\n\n[MANDATORY MACHINE-READABLE SELECTION CONTRACT]\n"
            "If final_location.location is non-null, "
            "final_location.selected_hypothesis_id MUST be exactly one of: "
            + json.dumps(valid_hypothesis_ids, ensure_ascii=False)
            + ". Never return a location with a null/empty candidate id."
        )
        if (
            self.evidential_state_mode
            == EVIDENTIAL_STATE_MODE_CHRONOLOGICAL_TEXT
        ):
            task_text += (
                "\n\n[Chronological Structured-Text Evidence State]\n"
                + self._chronological_context.render()
                + "\n\n[Critic Assessments]\n"
                + json.dumps(
                    state.get("critic_assessments") or [],
                    ensure_ascii=False,
                    indent=2,
                )
            )
        if (
            not ablation2_chronological
            and self._use_skills
            and self._skill_policy is not None
        ):
            task_text = augment_validation_task(task_text, hypotheses, self._skill_policy)

        self.logger.info("[ValidationAgent] preparing image + task prompt")
        human_parts = []
        image_path = state.get("image_path")
        if image_path and os.path.isfile(image_path):
            try:
                img_url = prepare_image_for_locator(image_path)
                human_parts.append({"type": "image_url", "image_url": {"url": img_url}})
            except Exception as e:
                self.logger.warning(f"[ValidationAgent] Failed to load image: {e}")

        if human_parts:
            human_parts.append({"type": "text", "text": task_text})
            human_content = human_parts
        else:
            human_content = task_text

        messages = [HumanMessage(content=human_content)]
        config = merge_with_graph_config(
            {
                "run_name": "ValidationAgent",
                "tags": ["validation_agent", "final_location"],
                "metadata": {
                    "hypotheses_count": len(hypotheses),
                    "slice_count": len(slice_analyses),
                },
            }
        )
        try:
            result = await ainvoke_with_retry(
                self.validation_agent,
                {"messages": messages},
                config=config,
                label="ValidationAgent",
            )
        except Exception as exc:
            if not self._is_validation_provider_error(exc):
                raise
            if ablation2_chronological:
                state["final_location"] = self._create_ablation2_validation_failure(
                    f"Ablation-2 chronological Validation provider failure: {exc}"
                )
                state["validation_fallback"] = {
                    "reason": "ablation2_provider_error_no_hidden_fallback",
                    "error": str(exc),
                    "selected_hypothesis_id": None,
                }
                return state
            self.logger.error(
                "[ValidationAgent] provider rejected/failed the final call; "
                "using deterministic best-hypothesis fallback: %s",
                exc,
            )
            fallback = self._create_fallback_final_location(
                hypotheses,
                "Validation provider failure; selected the best existing hypothesis "
                "deterministically without another LLM call",
            )
            fallback["validation_error"] = str(exc)
            state["final_location"] = fallback
            state["validation_fallback"] = {
                "reason": "provider_error",
                "error": str(exc),
                "selected_hypothesis_id": fallback.get("selected_hypothesis_id"),
            }
            return state
        log_agent_reasoning_trace(
            result,
            phase="ValidationAgent",
            logger=self.logger,
            mode="full",
        )

        analysis_text = parse_agent_response(result)

        _parse_start = time.perf_counter()
        self.logger.info("[ValidationAgent] parsing result")
        parsed_data = self._parse_validation_result(analysis_text, hypotheses)
        self.logger.info("[ValidationAgent] parsed in %.2fs", time.perf_counter() - _parse_start)

        if parsed_data:
            validation_result = parsed_data["validation_result"]
            status_updates = parsed_data["status_updates"]

            final_location_dict = self._extract_final_location_from_result(
                validation_result,
                hypotheses,
                allow_unmatched_fallback=(
                    not ablation2_chronological
                    and not bool(
                        state.get("no_backtracking_allowed_hypothesis_ids")
                    )
                ),
                require_explicit_hypothesis_id=ablation2_chronological,
            )
            final_location_dict["hypothesis_status_updates"] = status_updates

            state["final_location"] = final_location_dict
            state["hypotheses"] = hypotheses

            # An Ablation-2 chronological miss is an intentional, auditable invalid
            # prediction with location=None.  It must be persisted as a normal
            # result instead of crashing the whole benchmark task while logging.
            loc_obj = final_location_dict.get('location') or {}
            loc_parts = [str(loc_obj.get(k)) for k in ["street", "township", "city", "county", "state", "country"] if loc_obj.get(k) and str(loc_obj.get(k)).lower() not in ("none", "null")]
            friendly_loc = ", ".join(loc_parts) or "Unknown"
            self.logger.info(
                f"[ValidationAgent] Completed adjudication; final location: {friendly_loc}, "
                f"confidence: {final_location_dict['confidence']:.2f}"
            )
        else:
            self.logger.warning(
                "[ValidationAgent] Could not parse result JSON; using the best option from the hypotheses"
            )
            state["final_location"] = (
                self._create_ablation2_validation_failure(
                    "Ablation-2 chronological Validation output could not be parsed"
                )
                if ablation2_chronological
                else self._create_fallback_final_location(
                    hypotheses, "Failed to parse validation result, using best hypothesis"
                )
            )

        return state

    def _extract_fine_grained_location(
        self,
        location_str: Optional[str],
        hypotheses: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Extract fine grained location helper."""
        default_location = {
            "street": None,
            "township": None,
            "city": None,
            "county": None,
            "state": None,
            "region": None,
            "country": None,
        }

        if not hypotheses:
            return default_location

        if location_str:
            for hyp in hypotheses:
                hyp_location = hyp.get("location", {})
                if isinstance(hyp_location, dict):
                    if (
                        location_str.lower()
                        in str(hyp_location.get("city", "")).lower()
                    ):
                        return {
                            "street": hyp_location.get("street"),
                            "township": hyp_location.get("township"),
                            "city": hyp_location.get("city"),
                            "county": hyp_location.get("county"),
                            "state": hyp_location.get("state"),
                            "region": hyp_location.get("region"),
                            "country": hyp_location.get("country"),
                        }

        best_hypothesis = hypotheses[0]
        hyp_location = best_hypothesis.get("location", {})

        if isinstance(hyp_location, dict):
            return {
                "street": hyp_location.get("street"),
                "township": hyp_location.get("township"),
                "city": hyp_location.get("city"),
                "county": hyp_location.get("county"),
                "state": hyp_location.get("state"),
                "region": hyp_location.get("region"),
                "country": hyp_location.get("country"),
            }
        elif isinstance(hyp_location, str):
            if "," in hyp_location:
                parts = [p.strip() for p in hyp_location.split(",", 1)]
                return {
                    "street": None,
                    "township": None,
                    "city": parts[0] if parts else None,
                    "county": None,
                    "state": None,
                    "region": None,
                    "country": parts[1] if len(parts) > 1 else None,
                }
            else:
                return {
                    "street": None,
                    "township": None,
                    "city": hyp_location,
                    "county": None,
                    "state": None,
                    "region": None,
                    "country": None,
                }

        return default_location

    async def execute_workflow(
        self,
        IMG_ID: str,
        image_path: str,
        *,
        checkpoint_path: Optional[str] = None,
        auto_resume: bool = True,
    ) -> Dict[str, Any]:
        """Execute workflow helper."""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image does not exist: {image_path}")
        workflow_started_at = time.perf_counter()

        checkpoint = (
            self._load_workflow_checkpoint(
                checkpoint_path,
                IMG_ID=str(IMG_ID),
                image_path=image_path,
            )
            if auto_resume
            else None
        )
        self._reset_workflow_runtime()
        if checkpoint:
            self._restore_workflow_runtime(checkpoint)
            self.logger.info(
                "[Checkpoint] Resuming workflow from %s (status=%s)",
                checkpoint_path,
                checkpoint.get("status"),
            )
        self._log_workflow_overview(str(IMG_ID), image_path)
        initial_state = self.make_initial_state(
            IMG_ID,
            image_path,
            local_evidence_mode=self.local_evidence_mode,
            evidential_state_mode=self.evidential_state_mode,
            hierarchical_reasoning_mode=self.hierarchical_reasoning_mode,
            external_tools_mode=self.external_tools_mode,
            audit_mode=self.audit_mode,
            supervisor_policy=self.supervisor_policy,
            supervisor_random_seed=self.supervisor_random_seed,
        )
        problem_statement = self._problem_statement_from_payload(
            checkpoint.get("problem_statement") if checkpoint else None,
            image_id=str(IMG_ID),
            image_path=image_path,
        )

        try:
            trace_name = f"plan-agent-workflow-{IMG_ID}"
            project_name = os.getenv("LANGCHAIN_PROJECT", "osint-geolocation")

            usage_handler = WorkflowTokenUsageCallbackHandler()
            workflow_config: RunnableConfig = {
                "run_name": f"Supervisor-Workflow-{IMG_ID}",
                "tags": [
                    "plan_agent",
                    "workflow",
                    "geolocation",
                    self.evidential_state_mode,
                    self.hierarchical_reasoning_mode,
                    self.external_tools_mode,
                    self.audit_mode,
                    self.supervisor_policy,
                ],
                "metadata": {
                    "IMG_ID": IMG_ID,
                    "image_path": image_path,
                    "local_evidence_mode": self.local_evidence_mode,
                    "evidential_state_mode": self.evidential_state_mode,
                    "hierarchical_reasoning_mode": self.hierarchical_reasoning_mode,
                    "external_tools_mode": self.external_tools_mode,
                    "audit_mode": self.audit_mode,
                    "supervisor_policy": self.supervisor_policy,
                    "supervisor_random_seed": self.supervisor_random_seed,
                    "workflow_type": (
                        "geolocation_autonomous_csg"
                        if self.evidential_state_mode == EVIDENTIAL_STATE_MODE_CSG
                        else "geolocation_chronological_structured_text"
                    ),
                    "trace_name": trace_name,
                    "project": project_name,
                },
                "callbacks": [usage_handler],
            }
            if checkpoint and isinstance(checkpoint.get("token_usage"), dict):
                usage_handler.usage_metadata = dict(
                    (checkpoint.get("token_usage") or {}).get("by_model") or {}
                )

            if langsmith_client:
                try:
                    original_trace = os.environ.get("LANGCHAIN_TRACE")
                    os.environ["LANGCHAIN_TRACE"] = trace_name

                    self.logger.info(f"✓ LangSmith trace initialized: {trace_name}")
                    self.logger.info(f"  - Project: {project_name}")
                except Exception as e:
                    self.logger.warning(f"Failed to initialize LangSmith trace: {e}")

            if self.evidential_state_mode == EVIDENTIAL_STATE_MODE_CSG:
                from osint_agents.agents.supervisor_runner import (
                    SupervisorRunResult as SelectedRunResult,
                    SupervisorRunner as SelectedRunner,
                )
            else:
                from osint_agents.agents.chronological_supervisor_agent import (
                    ChronologicalSupervisorRunResult as SelectedRunResult,
                    ChronologicalSupervisorRunner as SelectedRunner,
                )

            def _persist_runner_checkpoint(runner_bundle: Dict[str, Any]) -> None:
                if not checkpoint_path:
                    return
                payload = self._build_workflow_checkpoint(
                    IMG_ID=str(IMG_ID),
                    image_path=image_path,
                    problem_statement=problem_statement,
                    runner_bundle=runner_bundle,
                    token_usage_report=usage_handler_to_report(usage_handler),
                )
                self._write_workflow_checkpoint(checkpoint_path, payload)

            # The runner is a manual loop (not a langgraph graph), so
            # merge_with_graph_config()'s get_config() has no parent context and
            # the usage_handler in workflow_config["callbacks"] would never
            # propagate to the LLM calls (-> token_usage.by_model always empty).
            # Set the handler on LangChain's config contextvar so ensure_config()
            # merges it into every LLM ainvoke (supervisor/vision/slice/geo/
            # validation) and tokens actually get counted.
            from langchain_core.runnables.config import var_child_runnable_config
            _usage_cfg_token = var_child_runnable_config.set({"callbacks": [usage_handler]})
            try:
                checkpoint_runner = (checkpoint or {}).get("runner") or {}
                if checkpoint and checkpoint.get("status") == "completed" and checkpoint_runner.get("completed"):
                    run_result = SelectedRunResult(
                        final_state=dict(checkpoint_runner.get("state") or initial_state),
                        trajectory=list(checkpoint_runner.get("trajectory") or []),
                        memory=dict(checkpoint_runner.get("memory") or {}),
                        history=dict(checkpoint_runner.get("history") or {}),
                        replay_config=dict(checkpoint_runner.get("replay_config") or {}),
                        hook_events=dict(checkpoint_runner.get("hook_events") or {}),
                    )
                else:
                    runner = SelectedRunner(self, max_rounds=MAX_GRAPH_ROUNDS)
                    run_result = await runner.run(
                        initial_state,
                        problem_statement=problem_statement,
                        workflow_config=workflow_config,
                        resume_bundle=checkpoint_runner or None,
                        checkpoint_callback=_persist_runner_checkpoint if checkpoint_path else None,
                    )
            finally:
                var_child_runnable_config.reset(_usage_cfg_token)
            final_state = run_result.final_state

            if langsmith_client:
                try:
                    if original_trace:
                        os.environ["LANGCHAIN_TRACE"] = original_trace
                    else:
                        os.environ.pop("LANGCHAIN_TRACE", None)
                except Exception:
                    pass

            token_usage_report = usage_handler_to_report(usage_handler)
            if checkpoint_path:
                _persist_runner_checkpoint(
                    {
                        "state": final_state,
                        "trajectory": run_result.trajectory,
                        "memory": run_result.memory,
                        "history": run_result.history,
                        "hook_events": run_result.hook_events,
                        "replay_config": run_result.replay_config,
                        "next_round": MAX_GRAPH_ROUNDS + 1,
                        "bootstrapped": True,
                        "completed": True,
                        "max_rounds": MAX_GRAPH_ROUNDS,
                    }
                )

            results = self._build_results_payload(
                IMG_ID=IMG_ID,
                image_path=image_path,
                final_state=final_state,
                run_result=run_result,
                problem_statement=problem_statement,
                workflow_config=workflow_config,
                trace_name=trace_name,
                project_name=project_name,
                token_usage_report=token_usage_report,
            )
            results.setdefault("metadata", {})["duration_sec"] = round(
                time.perf_counter() - workflow_started_at, 6
            )

            log_token_usage_report(self.logger, results["metadata"]["token_usage"])

            return results
        except Exception as e:
            self.logger.error(f"Workflow execution failed: {e}")
            import traceback

            traceback.print_exc()
            raise
