"""Skill-context rendering helpers for supervisor and script entry points."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:
    # Type checking only; annotations are postponed by __future__ annotations.
    from osint_agents.utils.skill_policy import SkillContext, SkillPolicy, build_skill_augmentation


def skill_injection_enabled() -> bool:
    return os.environ.get("OSINT_DISABLE_SKILL_INJECTION", "").strip().lower() not in (
        "1",
        "true",
        "yes",
    )


def hypothesis_countries(hypotheses: Optional[List[Dict[str, Any]]]) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for hyp in hypotheses or []:
        if not isinstance(hyp, dict):
            continue
        rb = hyp.get("region_bundle")
        if isinstance(rb, dict):
            c = rb.get("country")
            if c and str(c).strip().lower() not in ("unknown",):
                s = str(c).strip()
                if s not in seen:
                    seen.add(s)
                    out.append(s)
        loc = hyp.get("location")
        if not isinstance(loc, dict):
            continue
        c = loc.get("country")
        if c and str(c).strip() and str(c).strip().lower() not in ("unknown",):
            s = str(c).strip()
            if s not in seen:
                seen.add(s)
                out.append(s)
    return out


def augment_task_text(
    base_task: str,
    *,
    policy: SkillPolicy,
    user_message: Optional[str] = None,
    ocr_text: Optional[str] = None,
    candidate_countries: Optional[List[str]] = None,
    skills_metadata_only: bool = False,
) -> str:
    """Append the rendered skill block to task text when enabled."""
    if not skill_injection_enabled():
        return base_task

    # Lazy import so normal runs do not require skill policy modules.
    from osint_agents.utils.skill_policy import SkillContext, build_skill_augmentation

    ctx = SkillContext(
        user_message=user_message if user_message is not None else base_task,
        ocr_text=ocr_text,
        candidate_countries=candidate_countries,
        skills_metadata_only=skills_metadata_only,
        inject_body_when_matched=not skills_metadata_only,
        include_metadata_catalog_when_no_match=True,
    )
    extra = build_skill_augmentation(ctx, policy=policy)
    if not extra.strip():
        return base_task
    return base_task.rstrip() + "\n\n---\n\n" + extra


def augment_geo_task(task_text: str, policy: SkillPolicy) -> str:
    """Inject only the skill catalog for the initial geo task."""
    return augment_task_text(
        task_text,
        policy=policy,
        user_message=task_text,
        candidate_countries=None,
        skills_metadata_only=True,
    )


def augment_slice_task(
    task_text: str,
    hypotheses: Optional[List[Dict[str, Any]]],
    policy: SkillPolicy,
    *,
    keyword: Optional[str] = None,
    metadata_only: bool = True,
) -> str:
    # Build user message with detected keyword context to match object-specific skills
    msg_parts = []
    if keyword:
        msg_parts.append(f"Detected Object: {keyword}")
    msg_parts.append(task_text)
    user_message = "\n".join(msg_parts)

    return augment_task_text(
        task_text,
        policy=policy,
        user_message=user_message,
        candidate_countries=hypothesis_countries(hypotheses),
        skills_metadata_only=metadata_only,
    )


def augment_validation_task(
    task_text: str,
    hypotheses: Optional[List[Dict[str, Any]]],
    policy: SkillPolicy,
) -> str:
    return augment_task_text(
        task_text,
        policy=policy,
        user_message=task_text,
        candidate_countries=hypothesis_countries(hypotheses),
        skills_metadata_only=True,
    )
