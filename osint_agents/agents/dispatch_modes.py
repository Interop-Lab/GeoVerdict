"""Dispatch-layer experiment modes and deterministic action sampling."""

from __future__ import annotations

import hashlib
from typing import Iterable, Optional


AUDIT_MODE_ENABLED = "enabled"
AUDIT_MODE_DISABLED = "disabled"
SUPPORTED_AUDIT_MODES = frozenset({AUDIT_MODE_ENABLED, AUDIT_MODE_DISABLED})

SUPERVISOR_POLICY_LLM = "llm"
SUPERVISOR_POLICY_UNIFORM_RANDOM_LEGAL = "uniform_random_legal"
SUPPORTED_SUPERVISOR_POLICIES = frozenset(
    {SUPERVISOR_POLICY_LLM, SUPERVISOR_POLICY_UNIFORM_RANDOM_LEGAL}
)


def normalize_audit_mode(value: Optional[str]) -> str:
    """Validate whether semantic Audit candidates may be dispatched."""
    mode = str(value or AUDIT_MODE_ENABLED).strip().lower()
    if mode not in SUPPORTED_AUDIT_MODES:
        allowed = ", ".join(sorted(SUPPORTED_AUDIT_MODES))
        raise ValueError(
            f"Unsupported audit_mode={value!r}; expected one of: {allowed}"
        )
    return mode


def normalize_supervisor_policy(value: Optional[str]) -> str:
    """Validate the policy used to choose among currently legal actions."""
    mode = str(value or SUPERVISOR_POLICY_LLM).strip().lower()
    if mode not in SUPPORTED_SUPERVISOR_POLICIES:
        allowed = ", ".join(sorted(SUPPORTED_SUPERVISOR_POLICIES))
        raise ValueError(
            f"Unsupported supervisor_policy={value!r}; expected one of: {allowed}"
        )
    return mode


def semantic_audit_enabled(audit_mode: Optional[str]) -> bool:
    """Return whether the semantic Audit candidate path is active."""
    return normalize_audit_mode(audit_mode) != AUDIT_MODE_DISABLED


def choose_uniform_legal_action(
    legal_actions: Iterable[str],
    *,
    seed: int,
    run_key: str,
    graph_round: int,
    decision_index: int,
) -> str:
    """Choose reproducibly and uniformly from the unique legal route names.

    The sampler is stateless: the same checkpoint state and trajectory length
    produce the same action after resume. Sorting also makes the result
    independent of incidental menu ordering.
    """
    choices = sorted({str(action) for action in legal_actions if action})
    if not choices:
        raise ValueError("Cannot sample from an empty legal-action set")
    material = (
        f"{int(seed)}\0{run_key}\0{int(graph_round)}\0{int(decision_index)}"
    ).encode("utf-8")
    draw = int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
    return choices[draw % len(choices)]
