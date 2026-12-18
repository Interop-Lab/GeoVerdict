"""Typed exceptions for OSINT agent runtime boundaries."""

from __future__ import annotations


class OSINTAgentError(Exception):
    """Base class for agent/runtime errors."""


class ActionFormatError(OSINTAgentError):
    """The model response could not be parsed into an executable action."""


class BlockedActionError(OSINTAgentError):
    """The action is legal JSON but blocked by policy or runtime memory."""


class GraphValidationError(OSINTAgentError):
    """GraphEditOps failed environment validation."""


class WorkerExecutionError(OSINTAgentError):
    """A worker failed while producing observations or hypotheses."""


class BudgetExceededError(OSINTAgentError):
    """A runtime, token, or cost budget was exceeded."""


class ForcedFinalizeError(OSINTAgentError):
    """The run was finalized before normal convergence."""


class DegradedPredictionError(OSINTAgentError):
    """No actionable prediction."""
