from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from osint_agents.agents.problem_statement import OSINTProblemStatement

@dataclass
class OSINTRunConfig:
    problem_statement: Dict[str, Any] = field(default_factory=dict)
    trace_name: Optional[str] = None
    project: Optional[str] = None
    tags: List[str] = field(default_factory=list)

    @classmethod
    def from_problem(
        cls,
        problem: OSINTProblemStatement,
        trace_name: Optional[str] = None,
        project: Optional[str] = None,
        tags: Optional[List[str]] = None,
    ) -> OSINTRunConfig:
        problem_dict = problem.to_dict() if hasattr(problem, "to_dict") else {}
        return cls(
            problem_statement=problem_dict,
            trace_name=trace_name,
            project=project,
            tags=tags or [],
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "problem_statement": self.problem_statement,
            "trace_name": self.trace_name,
            "project": self.project,
            "tags": self.tags,
        }
