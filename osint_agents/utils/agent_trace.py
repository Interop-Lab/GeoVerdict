"""Render LangChain/LangGraph message traces as readable audit logs."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from osint_agents.utils.json_utils import parse_agent_response

Mode = Literal["full", "compact"]
AgentKind = Literal["geo", "slice"]


def _env_trace_enabled() -> bool:
    v = os.environ.get("OSINT_AGENT_TRACE_THINKING", "1").strip().lower()
    return v not in ("0", "false", "no", "off")


def _env_structured_result_enabled() -> bool:
    v = os.environ.get("OSINT_AGENT_LOG_RESULT", "1").strip().lower()
    return v not in ("0", "false", "no", "off")


def normalize_message_content(content: Any) -> str:
    """Normalize HumanMessage/AIMessage content into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: List[str] = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict):
                if p.get("type") == "text" and isinstance(p.get("text"), str):
                    parts.append(p["text"])
                elif isinstance(p.get("text"), str):
                    parts.append(p["text"])
        return "\n".join(parts).strip()
    return str(content).strip()


def truncate_text(text: str, max_len: int) -> str:
    if not text:
        return ""
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def _format_tool_calls(tool_calls: Any) -> str:
    if not tool_calls:
        return ""
    lines: List[str] = []
    for i, tc in enumerate(tool_calls, 1):
        if isinstance(tc, dict):
            name = tc.get("name", "?")
            args = tc.get("args") or tc.get("arguments")
        else:
            name = getattr(tc, "name", None) or "?"
            args = getattr(tc, "args", None)
        if isinstance(args, str):
            arg_preview = truncate_text(args, 400)
        else:
            try:
                arg_preview = truncate_text(
                    json.dumps(args, ensure_ascii=False, default=str), 400
                )
            except Exception:
                arg_preview = truncate_text(str(args), 400)
        lines.append(f"    [{i}] {name}({arg_preview})")
    return "\n".join(lines) if lines else ""


def log_agent_reasoning_trace(
    result: Dict[str, Any],
    *,
    phase: str,
    logger: Any,
    mode: Mode = "full",
    max_text_per_block: int = 2000,
    max_tool_body: int = 1200,
) -> None:
    """Log ``result["messages"]`` from an agent invocation."""
    if not _env_trace_enabled():
        return

    msgs = result.get("messages") if isinstance(result, dict) else None
    if not isinstance(msgs, list) or not msgs:
        logger.info(f"[{phase}] reasoning trace: (no messages)")
        return

    sep = "=" * 12
    logger.info(f"{sep} {phase} - reasoning trace {sep}")

    if mode == "compact":
        _log_compact_trace(
            msgs,
            phase=phase,
            logger=logger,
            max_text_per_block=max_text_per_block,
        )
        conclusion = parse_agent_response(result)
        if conclusion.strip():
            logger.info(
                f"[{phase}] Stage conclusion / model-output excerpt:\n"
                f"{truncate_text(conclusion.strip(), max_text_per_block)}"
            )
        logger.info(f"{sep} {phase} - trace end {sep}")
        return

    for idx, m in enumerate(msgs):
        name = m.__class__.__name__
        if isinstance(m, SystemMessage):
            body = truncate_text(normalize_message_content(m.content), max_text_per_block)
            if body:
                logger.info(f"[{phase}] [{idx}] SystemMessage:\n{body}")
        elif isinstance(m, HumanMessage):
            body = truncate_text(normalize_message_content(m.content), max_text_per_block)
            if body:
                logger.info(f"[{phase}] [{idx}] HumanMessage task/input excerpt:\n{body}")
        elif isinstance(m, AIMessage):
            text = normalize_message_content(m.content)
            tcalls = getattr(m, "tool_calls", None) or []
            if text:
                logger.info(
                    f"[{phase}] [{idx}] AIMessage reasoning excerpt:\n"
                    f"{truncate_text(text, max_text_per_block)}"
                )
            if tcalls:
                tc_str = _format_tool_calls(tcalls)
                logger.info(f"[{phase}] [{idx}] AIMessage planned tool calls:\n{tc_str}")
            if not text and not tcalls:
                logger.info(f"[{phase}] [{idx}] AIMessage: (empty)")
        elif isinstance(m, ToolMessage):
            tname = getattr(m, "name", None) or "tool"
            raw = m.content
            if isinstance(raw, str):
                body = raw
            else:
                try:
                    body = json.dumps(raw, ensure_ascii=False, default=str)
                except Exception:
                    body = str(raw)
            body = truncate_text(body.strip(), max_tool_body)
            logger.info(
                f"[{phase}] [{idx}] ToolMessage `{tname}` result excerpt:\n{body}"
            )
        else:
            logger.info(f"[{phase}] [{idx}] {name}: {truncate_text(str(m), 500)}")

    conclusion = parse_agent_response(result)
    if conclusion.strip():
        logger.info(
            f"[{phase}] Stage conclusion / parsed model output:\n"
            f"{truncate_text(conclusion.strip(), max_text_per_block * 2)}"
        )
    logger.info(f"{sep} {phase} - trace end {sep}")


def _log_compact_trace(
    msgs: List[Any],
    *,
    phase: str,
    logger: Any,
    max_text_per_block: int,
) -> None:
    tool_names: List[str] = []
    last_ai_text = ""
    for m in msgs:
        if isinstance(m, AIMessage):
            tcalls = getattr(m, "tool_calls", None) or []
            for tc in tcalls:
                if isinstance(tc, dict):
                    n = tc.get("name")
                else:
                    n = getattr(tc, "name", None)
                if n:
                    tool_names.append(str(n))
            tx = normalize_message_content(m.content)
            if tx:
                last_ai_text = tx
        elif isinstance(m, ToolMessage):
            n = getattr(m, "name", None) or "tool"
            tool_names.append(f"→{n}")

    logger.info(
        f"[{phase}] Summary: {len(msgs)} messages, tool/result sequence: "
        f"{', '.join(tool_names) if tool_names else '(none)'}"
    )
    if last_ai_text:
        logger.info(
            f"[{phase}] Last model-text excerpt:\n"
            f"{truncate_text(last_ai_text, max_text_per_block)}"
        )


def summarize_region_bundle(bundle: Any) -> Dict[str, Any]:
    if not isinstance(bundle, dict):
        return {}
    chain = bundle.get("admin_chain") or []
    names = [
        x.get("name")
        for x in chain
        if isinstance(x, dict) and x.get("name")
    ]
    loc = bundle.get("location") or {}
    return {
        "id": bundle.get("id"),
        "granularity": bundle.get("granularity"),
        "country": bundle.get("country") or loc.get("country"),
        "admin_names": names,
        "city": loc.get("city"),
        "confidence_band": bundle.get("confidence_band"),
        "bbox": bundle.get("bbox"),
    }


def summarize_hypothesis(hyp: Any) -> Dict[str, Any]:
    if not isinstance(hyp, dict):
        return {}
    loc = hyp.get("location") or {}
    return {
        "id": hyp.get("id"),
        "location": {
            "country": loc.get("country"),
            "state": loc.get("state") or loc.get("region"),
            "city": loc.get("city"),
        },
        "status": hyp.get("status"),
        "phase": hyp.get("phase"),
        "confidence": hyp.get("confidence"),
        "confidence_band": hyp.get("confidence_band"),
        "is_fallback": hyp.get("is_fallback"),
        "is_rival": hyp.get("is_rival"),
        "support_n": len(hyp.get("supporting_evidence") or []),
        "contradict_n": len(hyp.get("contradicting_evidence") or []),
    }


def summarize_slice_parsed(analysis: Any) -> Dict[str, Any]:
    if not isinstance(analysis, dict):
        return {}
    sc = analysis.get("semantic_clues") or []
    preview: List[Dict[str, Any]] = []
    if isinstance(sc, list):
        for c in sc[:4]:
            if not isinstance(c, dict):
                continue
            obs = (c.get("observation") or "").strip()
            preview.append(
                {
                    "dimension": c.get("dimension"),
                    "strength": c.get("strength"),
                    "observation": truncate_text(obs, 160),
                }
            )
    return {
        "semantic_clues_n": len(sc) if isinstance(sc, list) else 0,
        "clue_edges_n": len(analysis.get("clue_to_hypothesis_edges") or []),
        "region_edges_n": len(analysis.get("region_edges") or []),
        "hypothesis_evidence_n": len(analysis.get("hypothesis_evidence") or []),
        "rival_hypotheses_n": len(analysis.get("rival_hypotheses") or []),
        "hard_exclusions_n": len(analysis.get("hard_exclusions") or []),
        "inferred_regions_n": len(analysis.get("inferred_regions") or []),
        "has_clue_analysis": bool(analysis.get("clue_analysis")),
        "exploration_notes_preview": truncate_text(
            str(analysis.get("exploration_notes") or ""), 200
        ),
        "semantic_clues_preview": preview,
    }


def log_agent_structured_result(
    *,
    phase: str,
    agent_kind: AgentKind,
    logger: Any,
    result: Dict[str, Any],
    max_json_len: int = 8000,
) -> None:
    """Log the parsed structured result after a Locator/Scout call."""
    if not _env_structured_result_enabled():
        return
    try:
        body = json.dumps(result, ensure_ascii=False, indent=2, default=str)
    except Exception:
        body = str(result)
    body = truncate_text(body, max_json_len)
    sep = "=" * 12
    logger.info(
        f"{sep} {phase} - {agent_kind.upper()} structured result {sep}\n{body}\n"
        f"{sep} {phase} - result end {sep}"
    )
