"""Lightweight reviewer for OSINT agent final outputs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


@dataclass
class ReviewFinding:
    severity: str
    code: str
    message: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ReviewResult:
    score: float
    passed: bool
    findings: List[ReviewFinding] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "score": self.score,
            "passed": self.passed,
            "findings": [f.to_dict() for f in self.findings],
        }


class OSINTReviewer:
    """Checks final output quality, with representation-specific safeguards."""

    def review(self, result: Dict[str, Any]) -> ReviewResult:
        findings: List[ReviewFinding] = []
        results = result.get("results") or {}
        metadata = result.get("metadata") or {}
        evidential_state_mode = str(
            metadata.get("evidential_state_mode") or "csg"
        )
        final_location = results.get("final_location") or {}
        if evidential_state_mode == "csg":
            snapshot = results.get("graph_snapshot") or {}
            open_issues = (
                snapshot.get("open_issues")
                or snapshot.get("open_conflicts")
                or []
            )
            if open_issues:
                findings.append(
                    ReviewFinding(
                        "warning",
                        "open_issues_remaining",
                        f"Finalized with {len(open_issues)} unresolved open issue(s).",
                    )
                )
        confidence = _float(final_location.get("confidence"))
        evidence = final_location.get("evidence") or []
        if confidence > 0.4 and not evidence:
            findings.append(
                ReviewFinding(
                    "error",
                    "confidence_without_evidence",
                    "Final confidence is non-trivial but final evidence list is empty.",
                )
            )
        if not final_location:
            findings.append(
                ReviewFinding("error", "missing_final_location", "No final_location was produced.")
            )
        trajectory = results.get("agent_trajectory") or []
        if not trajectory:
            findings.append(
                ReviewFinding("warning", "missing_trajectory", "No agent trajectory was saved.")
            )
        error_count = sum(1 for f in findings if f.severity == "error")
        warning_count = sum(1 for f in findings if f.severity == "warning")
        score = max(0.0, 1.0 - 0.35 * error_count - 0.12 * warning_count)
        return ReviewResult(score=round(score, 3), passed=error_count == 0, findings=findings)


def _float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
