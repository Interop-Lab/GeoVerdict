import os
from osint_agents.utils.logger import get_logger
from osint_agents.utils.models import call_vl
from PIL import Image

logger = get_logger(__name__)

MIN_IMAGE_SIZE = 11


def _check_image_size(image_path: str) -> tuple[bool, tuple[int, int]]:
    """Check image size helper."""
    try:
        with Image.open(image_path) as img:
            width, height = img.size
            if width < MIN_IMAGE_SIZE or height < MIN_IMAGE_SIZE:
                return False, (width, height)
            return True, (width, height)
    except Exception as e:
        logger.debug(f"Failed to check image dimensions: {e}")
        return False, (0, 0)


def vision_label_detection_func(image_path: str) -> list:
    """Vision label detection func helper."""

    try:
        if not os.path.exists(image_path):
            logger.error(f"[VisionDiag] Image file does not exist: {image_path}")
            return []

        is_valid, (width, height) = _check_image_size(image_path)
        logger.info(
            f"[VisionDiag] vision_label_detection_func path={image_path!r} "
            f"size={width}x{height} valid={is_valid}"
        )
        if not is_valid:
            logger.debug(
                f"Image dimensions are too small; skipping vision analysis: {image_path} ({width}x{height})"
            )
            logger.warning(
                f"[VisionDiag] image too small ({width}x{height}) -> returning too_small_segment"
            )
            return [
                '{"keyword": "too_small_segment", "clarity_score": 0.0, "geo_importance": 0.0, "geo_relevant": false}'
            ]

        messages = [
            {
                "role": "user",
                "content": [
                    {"image": image_path},
                    {
                        "text": (
                            """
Analyze the image segment and determine its value for geographic localization by identifying the SINGLE most concrete and search-friendly element.

### Evaluation Logic:
1. **Visual Integrity Check**: 
   - If the segment is a near-solid color, a blurred texture, or lacks a definable shape/boundary, it is "unrecognizable". 
   - Do NOT hallucinate natural features (e.g., rocks, ice) from abstract textures or low-quality noise.
2. **Semantic Weighting**:
   - **High Weight**: Unique scripts/text (e.g., Turkish, Arabic), national flags on physical carriers, specific architectural ornaments.
   - **Low Weight**: Generic modern building materials (glass, wood), common indoor furniture, blurred human figures, or generic natural textures.

### Selection Rules:
- **Priority**: Concrete human-made identifiers (signs, flags, specific menus) > Unique natural landmarks > Generic structures.
- **Null Case**: If the element is generic, unrecognizable, or visually ambiguous, set "geo_relevant" to false.

### OSINT semantic slicing (IMPORTANT):
This crop may be a SAM mask cutout with large transparent margins—focus ONLY on **opaque foreground RGB pixels**. Those margins must NOT force "unrecognizable texture" when the visible subject is obvious.

Even when **geo_relevant should be false**, still output a useful **scene-structure keyword** for decomposition drawn from the target semantic object groups: sky strip / cloud patch, mountain silhouette, river surface / riverbank / embankment, coastal shoreline edge / sand/rocks, tree canopy / palms / conifers / deciduous cues, lawn/grass / flower-bed-ish greens, shrub mass, balcony railing / guardrail / fence strip, street lamp on/off cue, residential towers/housing massing, transmission/power tower, bridge/port/dock facilities, road markings (lane dividers / white dashed / double-yellow), traffic light / road sign shapes, and cultural/brand text/flags when visible. Prefer the coarse category over hedging.

Reserve `"unrecognizable texture"` ONLY when opaque pixels cover noise without shape/category cues.

### Constraints:
- Return ONLY a JSON object with:
  1. "keyword": Choose ONE keyword from the allowed TARGET KEYWORDS list below (NOT empty).
     Use English `snake_case` ONLY; do not invent new names.
  2. "clarity_score": A float (0.0-1.0) reflecting visual sharpness and recognizability.
  3. "geo_importance": A float (0.0-1.0) reflecting how unique this is to a specific region.
  4. "geo_relevant": Boolean. Set to true ONLY if clarity_score > 0.6 AND geo_importance > 0.5 (keep strict). Weak/generic cues MUST keep geo_relevant=false while keyword stays descriptive.
- Do NOT return extra text. Focus strictly on visible, tangible elements.

### TARGET KEYWORDS (choose ONE):
# G01/G12 text & symbols
- text_sign
- road_sign
- brand_signage
- cultural_symbol
- license_plate
# G02 road structure
- road_marking
- traffic_light
- road_edge
# G03 vehicles
- vehicle
# G04/G05 buildings & architecture
- building
- residential_building
- industrial_building
- villa_building
- architecture_detail
# G06 infrastructure
- transmission_tower
- communication_tower
- bridge
- port_dock
- rail_facility
# G07 terrain
- mountain_ridge
# G08 hydrology/coast
- water_body
- riverbank_embankment
- coastal_shoreline
# G09 vegetation/climate
- vegetation
- palm_tree
- shrub_mass
- tree_canopy
- vegetation_type
# G10 landscape maintenance
- manicured_lawn
- flower_bed
- walkway_paving
# G11 weather/time
- sky_cloud_weather
# G13 fallback
- other_geo_evidence
                            """
                        )
                    },
                ],
            }
        ]

        text = call_vl(messages=messages)
        _text_preview = (text[:400] if isinstance(text, str) else repr(text))
        logger.info(
            f"[VisionDiag] call_vl returned type={type(text).__name__} "
            f"len={len(text) if isinstance(text, str) else 'n/a'} preview={_text_preview!r}"
        )
        if not text:
            logger.warning(
                f"[VisionDiag] call_vl returned empty for {image_path!r} "
                f"-> vision_label_detection_func returns []"
            )
            return []
        logger.info(
            f"[VisionDiag] vision_label_detection_func returning text (len={len(text)}) for {image_path!r}"
        )
        return text

    except Exception as e:
        logger.error(f"[VisionDiag] Vision recognition failed for {image_path!r}: {e}", exc_info=True)
        return []


def vl_slice_proposal_func(image_path: str) -> list:
    """
    Use langchain_vl_llm to propose slice bboxes + descriptions for geo-relevant regions.
    Uses normalized coordinates [0, 1000] for spatial stability and maps them back to pixel space.

    Returns:
        list: [{"id": "...", "bbox": [x1,y1,x2,y2], "keyword": "..."}, ...]
    """
    try:
        if not os.path.exists(image_path):
            logger.error(f"Image file does not exist: {image_path}")
            return []

        with Image.open(image_path) as img:
            width, height = img.size

        prompt = """
<role>
You are a geolocation-oriented visual analyst. Given an image, propose 3-10 candidate slices that are highly informative for geographic localization.
</role>

<instruction>
Focus ONLY on semantically coherent and complete physical entities that provide strong location clues. Each slice must represent a complete object or region, NOT a fragment. Output ONLY a JSON array.
</instruction>

<rules>
High-priority elements:
- Store signs, shop logos, brand names
- Road signs, street names, license plates
- Recognizable architecture styles
- Unique landmarks or monuments
- Language-specific text
- Distinctive environmental or terrain features

Avoid:
- Sky, plain walls, shadows, vegetation without distinctive features
- Small fragmented regions of the same object
- Generic objects with no location value
</rules>

<output_format>
JSON array. Each item must be:
{"id": "slice_1", "bbox": [x1, y1, x2, y2], "keyword": "concise geo-relevant description"}

- bbox coordinates [x1, y1, x2, y2] MUST be integers normalized to a 0-1000 scale:
  - 0 represents the top/left edge, 1000 represents the bottom/right edge.
  - x1, x2 are width-normalized (0 to 1000).
  - y1, y2 are height-normalized (0 to 1000).
- bbox must have positive area (x1 < x2 and y1 < y2).
- keyword must describe the primary geo-informative element.
- If no strong geo-informative entity exists, output [].
</output_format>

<validation>
Return only the JSON array; no markdown, no explanations outside the JSON.
</validation>
"""

        messages = [
            {
                "role": "user",
                "content": [
                    {"image": image_path},
                    {"text": prompt},
                ],
            }
        ]

        text = call_vl(messages=messages)
        if not text:
            return []

        try:
            from osint_agents.utils.json_utils import safe_json_loads_from_text

            data = safe_json_loads_from_text(text)
            if isinstance(data, list):
                refined_data = []
                for idx, s in enumerate(data):
                    bbox = s.get("bbox")
                    if not bbox or len(bbox) != 4:
                        continue

                    x1_n, y1_n, x2_n, y2_n = bbox

                    x1 = int(round(x1_n * width / 1000.0))
                    y1 = int(round(y1_n * height / 1000.0))
                    x2 = int(round(x2_n * width / 1000.0))
                    y2 = int(round(y2_n * height / 1000.0))

                    x1 = max(0, min(x1, width - 1))
                    y1 = max(0, min(y1, height - 1))
                    x2 = max(1, min(x2, width))
                    y2 = max(1, min(y2, height))

                    if x2 <= x1 or y2 <= y1:
                        continue

                    s["bbox"] = [x1, y1, x2, y2]
                    refined_data.append(s)
                return refined_data
        except Exception as pe:
            logger.warning(f"Failed to restore normalized coordinates returned by the VLM: {pe}")

        return []
    except Exception as e:
        logger.error(f"VL slicingfailed: {e}", exc_info=True)
        return []
