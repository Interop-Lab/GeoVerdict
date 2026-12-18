"""LangChain Scout wrapper.

Scout is an evidence worker: it analyzes assigned image slices, may use the
configured perception/search tools, and returns structured support/refute
evidence. It does not choose the final location or mutate the CSG directly.
"""

from __future__ import annotations

from typing import Any, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    # The optional policy module is imported only for static type checking.
    from osint_agents.utils.skill_policy import SkillPolicy

from langchain.agents import create_agent
from osint_agents.template.SCOUT_EVIDENCE_SYSTEM_MSG import (
    build_scout_evidence_system_msg,
)
from osint_agents.tools.langchain_tools import (
    ocr_extract_tool,
    inspect_ref_image_tool,
    # image_compare_tool,
    image_search_tool,
    wiki_query_tool,
    license_plate_tool,
    baidu_search_tool,
    read_skill_tool,
    # Open-source maps (OSM)
    forward_geocode_tool,
    reverse_geocode_tool,
    osm_taginfo_tool,
    osm_poi_search_tool,
    osm_nearby_search_tool,
    osm_feature_pair_search_tool,
    overpass_query_tool,
    # Commercial maps
    amap_geocode_tool,
    amap_place_search_tool,
    amap_nearby_search_tool,
)
from osint_agents.utils.models import langchain_llm
from osint_agents.utils.logger import get_logger

logger = get_logger(__name__)


def create_langchain_scout_agent(
    segment_id: str = None,
    skill_policy: Optional[SkillPolicy] = None,
    system_prompt: Optional[str] = None,
    llm: Optional[Any] = None,
    external_tools_enabled: bool = True,
):
    """Create the Scout graph with the selected tool boundary.

    ``external_tools_enabled=False`` is a true no-tool ablation: the model
    still receives the assigned slice pixels, but cannot claim lookup or
    external verification. The supervisor remains responsible for deciding
    which slice work should run.
    """
    tools = [
        ocr_extract_tool,
        # image_compare_tool,
        inspect_ref_image_tool,
        image_search_tool,
        wiki_query_tool,
        license_plate_tool,
        baidu_search_tool,
        read_skill_tool,
        # Open-source maps (OSM)
        forward_geocode_tool,
        reverse_geocode_tool,
        osm_taginfo_tool,
        osm_poi_search_tool,
        osm_nearby_search_tool,
        osm_feature_pair_search_tool,
        overpass_query_tool,
        # Commercial maps
        amap_geocode_tool,
        amap_place_search_tool,
        amap_nearby_search_tool,
    ]
    if not external_tools_enabled:
        # The no-external-tools ablation uses the same Qwen/VL backbone and
        # slice images, but exposes no auxiliary lookup or perception tools.
        tools = []

    prompt = system_prompt if system_prompt else build_scout_evidence_system_msg()
    if skill_policy is not None:
        from osint_agents.utils.skill_hooks import augment_task_text

        prompt = augment_task_text(
            prompt,
            policy=skill_policy,
            skills_metadata_only=system_prompt is not None,
        )

    if not external_tools_enabled:
        prompt += (
            "\n\nNo callable tools are available in this controlled ablation. "
            "Use only the supplied image pixels and prompt context. Do not emit "
            "tool calls or claim external verification."
        )

    model = llm if llm is not None else langchain_llm
    agent_graph = create_agent(
        model=model,
        tools=tools,
        system_prompt=prompt,
    )

    return agent_graph
