"""Lightweight lazy exports for agent factories and framework classes.

Importing this package must not load optional heavy dependencies such as SAM,
DINO, OpenCV, or LangChain model clients. Public symbols are resolved on first
attribute access through ``__getattr__``.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any


_EXPORTS = {
    "create_langchain_locator_agent": (
        "osint_agents.agents.langchain_locator_agent",
        "create_langchain_locator_agent",
    ),
    "create_langchain_vision_agent": (
        "osint_agents.agents.langchain_vision_agent",
        "create_langchain_vision_agent",
    ),
    "create_langchain_scout_agent": (
        "osint_agents.agents.langchain_scout_agent",
        "create_langchain_scout_agent",
    ),
    "create_langchain_validation_agent": (
        "osint_agents.agents.langchain_validation_agent",
        "create_langchain_validation_agent",
    ),
    "LangChainSupervisorCoordinator": (
        "osint_agents.agents.langchain_supervisor_agent",
        "LangChainSupervisorCoordinator",
    ),
    "CSGIssueAgent": (
        "osint_agents.agents.csg_issue_agent",
        "CSGIssueAgent",
    ),
    "SupervisorRunner": (
        "osint_agents.agents.supervisor_runner",
        "SupervisorRunner",
    ),
    "ChronologicalSupervisorRunner": (
        "osint_agents.agents.chronological_supervisor_agent",
        "ChronologicalSupervisorRunner",
    ),
    "ChronologicalEvidenceContext": (
        "osint_agents.agents.chronological_context",
        "ChronologicalEvidenceContext",
    ),
    "OSINTProblemStatement": (
        "osint_agents.agents.problem_statement",
        "OSINTProblemStatement",
    ),
    "OSINTReviewer": (
        "osint_agents.agents.reviewer",
        "OSINTReviewer",
    ),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _EXPORTS[name]
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(list(globals()) + __all__)
