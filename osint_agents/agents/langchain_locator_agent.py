"""LangChain Locator wrapper.

Locator is the whole-image hypothesis generator. It proposes geographically
structured candidates and visual clues; it does not adjudicate conflicts or
write the final verdict. Refinement requests are scoped by the supervisor.
"""

from __future__ import annotations

from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    # The optional policy module is imported only for static type checking.
    from osint_agents.utils.skill_policy import SkillPolicy

from langchain.agents import create_agent
from osint_agents.template.GEO_REASONING_PIPELINE_SYSTEM_MSG import (
    build_geo_reasoning_pipeline_system_msg,
)

from osint_agents.tools.langchain_tools import (
    exif_extract_tool,
    baidu_search_tool,
    read_skill_tool,
)
from osint_agents.utils.models import langchain_vl_llm
from osint_agents.utils.logger import get_logger

logger = get_logger(__name__)


def _current_constraint() -> bool:
    from osint_agents.utils.geo_hierarchy import get_constraint
    return get_constraint()


def create_langchain_locator_agent(skill_policy: Optional[SkillPolicy] = None):
    """Create the whole-image Locator graph.

    Locator may ground candidate generation with EXIF/search/manual tools, but
    the returned candidates remain hypotheses until Scout/Critic evidence and
    the final ValidationAgent evaluate them.
    """
    tools = [
        # image_search_tool,
        exif_extract_tool,
        baidu_search_tool,
        read_skill_tool,
    ]

    system_prompt = """
        [CURRENT ACTIVE MANUAL: {knowledge_slot}]
        
        Please analyze the provided image and infer possible geographic locations following the system message instructions.
        You have access to a list of installed skills (manuals). If you see regional clues, use the `read_skill_tool` to load the detailed manual into your [CURRENT ACTIVE MANUAL] slot above.
        You can only load one manual at a time, and it will overwrite the previous one.
        
        You MUST return your analysis in JSON format with the following structure:
        {
          "visual_clues": [
            {
              "index": 1,
              "title": "High-rise residential cluster",
              "description": "A modern apartment compound with a uniform design style, typical of urban development in the 2010s–2020s in some regions.",
              "bbox": [x1, y1, x2, y2]
            }
          ],
          "candidates": [
            {
              "location": {
              "street": "L6 address tail / POI name / street name if identifiable from image or GPS",
              "township": "L5 township / subdistrict name if determinable",
              "city": "city name (mandatory)",
                "county": "county/district name if determinable",
                "state": "state/province name if determinable",
                "region": "region name if determinable",
                "country": "country name (mandatory)"
              },
              "gps": {
                "lat": 0.0,
                "lon": 0.0
              },
              "confidence": float,
              "reason": {
                "summary": "one-sentence conclusion",
                "evidence_list": [
                  "key clues",
                  "counter-evidence / exclusions"
                ],
                "implicit_reasoning_dimensions": [
                  "expert-level geographic reasoning"
                ],
                "geo_chain_of_reasoning": [
                  "Step-by-step narrowing process: Country -> City -> Township/Street (if possible)"
                ]
              }
            }
          ]
        }
        IMPORTANT REQUIREMENTS:
        1. You MUST output exactly 5 candidate locations, spanning the plausible country/region space
        2. The candidates MUST span at least 2 different countries OR 2 different states/provinces/regions
        3. Return ONLY valid JSON format, no additional text before or after the JSON object
        4. Provide detailed reasoning for each candidate location
        5. Each candidate MUST include numeric gps.lat and gps.lon (WGS84 decimal degrees) for the estimated center of that place; use null only if coordinates are truly impossible to estimate
        6. You MUST include a top-level "visual_clues" array (6–12 items). Each item: "index" (1-based order), "title" (short English label) and "description" (one or two English sentences: what is visible and why it supports geolocation), analogous to numbered scene evidence (a \"title — elaboration\" style may be split across title + description). Each clue MUST include "bbox" as [x1, y1, x2, y2] integer pixel coordinates on the true pixel grid of the attached image file (infer W×H from that image if no IMAGE_GEOMETRY line is present in the user turn). Bounds must satisfy 0<=x1<x2<=W and 0<=y1<y2<=H using Python Pillow Image.crop((x1,y1,x2,y2)) semantics (left/top inclusive, right/bottom exclusive). Use bbox: null only for genuinely image-wide cues (e.g. overall atmosphere) where a tight box is meaningless; prefer real boxes whenever a region can be pointed to.
        
        Tool discipline for baidu_search_tool:
        - LOCATION HIERARCHY MAPPING: Strictly align L5 to the `township` field (representing the township/subdistrict/town level) and L6 to the `street` field (representing the remaining address tail, POI name, or street number). Do not put POI or street-level names into L5.
        - Do not issue the same or a trivially rephrased query twice; one successful search is enough.
        - If the tool response includes duplicate_call_suppressed or tells you the query was already run, stop searching and output your final JSON immediately using prior results.
        - Prefer at most a handful of distinct web searches before committing to the JSON answer.
        """

    if skill_policy is not None:
        from osint_agents.utils.skill_hooks import augment_geo_task

        system_prompt = augment_geo_task(system_prompt, skill_policy)

    if _current_constraint():
        from osint_agents import constraint as _constraint
        system_prompt = _constraint.apply_locator_constraint_prompt(system_prompt)

    agent_graph = create_agent(
        model=langchain_vl_llm,
        tools=tools,
        system_prompt=system_prompt,
    )

    return agent_graph


def build_locator_vl_chat_messages_for_image(image_path: str) -> list:
    from langchain_core.messages import SystemMessage, HumanMessage
    from osint_agents.utils.image_utils import prepare_image_for_locator
    
    image_data_url = prepare_image_for_locator(image_path)
    return [
        SystemMessage(content=build_geo_reasoning_pipeline_system_msg()),
        HumanMessage(
            content=[
                {"type": "image_url", "image_url": {"url": image_data_url}},
                {"type": "text", "text": "Analyze the image and return ONLY the JSON object."},
            ]
        ),
    ]
