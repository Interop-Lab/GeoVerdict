"""Standalone geographic reasoning helper that exposes locator-style image analysis."""

import os
from typing import Dict, Any, Optional
from osint_agents.template.GEO_ANALYSIS_SYSTEM_MSG import build_geo_analysis_system_msg
from osint_agents.utils.logger import get_logger
from osint_agents.utils.models import call_vl

logger = get_logger(__name__)


def geo_reasoning_func(
    image_path: str,
    user_prompt: Optional[str] = None,
) -> Dict[str, Any]:
    """Geo reasoning func helper."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file does not exist: {image_path}")

    logger.info(f"Starting geographic reasoning analysis: {image_path}")
    if user_prompt:
        logger.info(f"User prompt included: {user_prompt}...")

    text_content = """
    Please analyze the provided image and infer the possible geographic location with fine-grained hierarchical structure (Country - City - Street - Landmark, etc.). ,
    You must provide a detailed hierarchical breakdown including: ,
    1. Country (mandatory)
    2. Region (e.g., Southeast Asia, Western Europe) (optional)
    3. State / Province (optional)
    4. City (optional)
    5. County (optional)
    6. District (optional)
    7. Street / Road (optional)
    8. Landmark / Point of Interest (optional)
    For each candidate location, provide the complete hierarchical structure. 
    Provide complete reasoning following the system message requirements.
    """
    if user_prompt:
        text_content = f"{build_geo_analysis_system_msg()}\n\n--- Related Context ---\n{user_prompt}"
    messages = [
        {
            "role": "system",
            "content": build_geo_analysis_system_msg(),
        },
        {
            "role": "user",
            "content": [
                {"image": image_path},
                {"text": text_content},
            ],
        },
    ]
    return call_vl(messages=messages) or ""
