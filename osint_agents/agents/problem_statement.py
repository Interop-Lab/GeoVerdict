"""Problem statement abstraction, modeled after SWE-agent instances."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class OSINTProblemStatement:
    """One geolocation problem instance.

    This gathers what used to be scattered across IMG_ID, image_path, env vars,
    and ad hoc metadata into a replayable unit.
    """

    id: str
    image_path: str
    target_depth: int = 6
    allowed_regions: List[str] = field(default_factory=list)
    forbidden_assumptions: List[str] = field(default_factory=list)
    available_workers: List[str] = field(
        default_factory=lambda: ["vision", "geo", "slice", "critic"]
    )
    output_schema: str = "po_explanation"
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_image(
        cls,
        *,
        image_id: str,
        image_path: str,
        target_depth: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "OSINTProblemStatement":
        depth = target_depth
        if depth is None:
            try:
                depth = int(os.getenv("OSINT_TARGET_GEO_DEPTH", "3"))
            except (TypeError, ValueError):
                depth = 3
        return cls(
            id=str(image_id),
            image_path=image_path,
            target_depth=depth,
            metadata=dict(metadata or {}),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def get_problem_statement(self) -> str:
        return (
            f"Geolocate image {self.id}. Target depth={self.target_depth}. "
            f"Image path: {self.image_path}."
        )
