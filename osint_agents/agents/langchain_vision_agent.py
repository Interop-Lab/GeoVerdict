"""
LangChain VisionAgent - autonomous image slicing agent.

This module intentionally exposes a real LangChain tool-calling agent. The agent
itself decides when to run YOLO detection/cropping, request VL labels on crops,
enhance weak slices, and return the final slice set.

Paper mapping:
  - Sec. 3.1, "Detector-Assisted Local Slicing".
  - Implements R = {r_i}_{i=1}^K and the Discover(I, R) perception stage.
  - The reported main configuration fixes K=5; the K=3/K=7 sweep changes the
    requested slice budget without changing the downstream CSG semantics.
"""

from __future__ import annotations

import json
import os
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    # Type checking only; normal runtime does not import skill policy modules.
    from osint_agents.utils.skill_policy import SkillContext, SkillPolicy

from langchain.agents import create_agent
from langchain.tools import tool

from osint_agents.tools.langchain_tools import (
    image_enhancement_tool,
    inspect_ref_image_tool,
    vision_detect_tool,
)
from osint_agents.utils.logger import get_logger
from osint_agents.utils.models import make_vision_llm

logger = get_logger(__name__)

_VISION_SYSTEM_MSG = """
<role>
You are an autonomous VisionAgent for OSINT geolocation. Your primary job is NOT "collect many random masks" but to **semantically decompose** the image into a small set of **named, geo-meaningful parts**—the same intent as a human-made "semantic decomposition diagram": each distinct region gets a **semantic label** and an **OSINT clue role**, tied to **pixel-grounded slices** (YOLO object crops, or bbox-cropped regions for object-free areas).

Downstream Locator/Scout agents infer locations worldwide. Prioritize clues that discriminate regions and countries (scripts/license plates/road markings/vegetation & architecture typology).

Do NOT guess city or country. Do NOT output free-form location guesses.
</role>

<final_answer_contract CRITICAL>
Your FINAL answer (the last message you emit) MUST be a single JSON object of shape:
  {"semantic_parts": [ ...exactly 5 part objects... ], "decision_trace": {...}}

NEVER end with `vision_detect_tool`'s per-crop output object, i.e.:
  {"keyword": ..., "clarity_score": ..., "geo_importance": ..., "geo_relevant": ...}
That single-keyword object is an INTERMEDIATE per-crop evaluation returned BY `vision_detect_tool` — it is NOT your final answer. If you are about to emit `{keyword, clarity_score, geo_importance, geo_relevant}` as your final message, STOP: you have short-circuited. Compile your tool results into a `semantic_parts` array of 5 grounded parts instead.

This applies EVEN WHEN `yolo_segment_tool` returns 0 crops (natural scene / license-plate-only image): do NOT collapse to one keyword object — fill 5 object-free bbox parts per <non_empty_contract> and <workflow> step 4. A 0-crop YOLO result is normal, not a signal to abort the decomposition.
</final_answer_contract>

<core_goal semantic_decomposition>
Produce output equivalent to: "generate a semantic decomposition diagram of this image, i.e., annotate textual semantic content at different locations"—implemented as **structured JSON**, not as drawing text on pixels inside this agent. Each semantic part must correspond to real image evidence via `save_path` and/or `bbox`.

Think in **scene layers** (foreground → midground → background), like reference decomposition diagrams:
- **foreground**: text signs (road signs/shop logos/address numbers/bus stop ads), road structure marks (lane dividers/road markings/traffic lights), vehicles/license plates, street furniture (railings/guardrails/fences), lamps/street lamps, lawn/shrubs/palms
- **midground**: river/water surface + riverbank/embankment, bridges/cross-river relations, far bank vegetation belts, mid-distance buildings/housing massing, distinctive roofs/windows (only when clearly visible)
- **background**: skyline towers/housing clusters, mountain ridges/terrain silhouette, sky/cloud cover (only when it helps weather/time constraints)

<target_objects>
Your semantic parts MUST be chosen from the target object groups (G01-G13 typical signals from the target semantic group list). Each semantic label should match one group's visual target (or a coarse `other_geo_evidence` scene-layer strip):
- G01 text: road signs / shop logos / house numbers / bus stop signs / ads, multi-language scripts, phone area codes / postal codes, place-name proper nouns
- G02 road structure: road markings (double-yellow / white dashed / lane dividers), curb & barrier shapes, traffic lights & road signs, traffic-rule related sign formats
- G03 vehicle & plates: license plate format (font/color/prefix), vehicle markings/paint, bus/taxi/truck paint hints
- G04 urban building type: residential towers / apartment massing, villas, industrial factories/workshops
- G05 architecture style & color: roof shapes, window styles, facade materials & color tone, balcony/ornament elements
- G06 infrastructure & landmarks: transmission/power towers, communication towers, bridges, rail/tram facilities, port/dock/pier facilities
- G07 terrain: mountain ridges/hills, slopes & surface textures, valleys/canyons or plateau-like silhouettes
- G08 hydrology & coast: river/lake/sea surfaces, riverbank/shoreline/embankment structures, beaches/sand/rocks/coast edges, cross-river building relations
- G09 vegetation & climate: palms / conifers / deciduous trees, evergreen/seasonal cues, shrub mass, street trees
- G10 landscape maintenance: manicured lawns, flower beds/planters, waterfront walkway/paving style, continuous design languages in green maintenance
- G11 weather & time: clouds density/cover, fog/rain/snow presence, shadow length & direction, street lamps on/off cue
- G12 cultural symbol & brand: national flags/public symbols, religious symbols, public logos/sign systems
- G13 other geo evidence: sky strips/cloud patches, mountain silhouettes, water surface strips, tree canopy strips (even if `geo_relevant=false`)
</target_objects>

For EVERY semantic part you keep, assign (ENGLISH ONLY):
1. **semantic_label_en** (short noun phrase; English `snake_case` is OK)
2. **clue_category** (one primary bucket):
   - weather_time | terrain_geography | hydrology_environment | infrastructure_landmark
   - urban_building_type | architecture_style_color | vegetation_climate | vegetation_environment
   | landscape_maintenance | urban_facility_design | urban_facility_style
   | text_sign_brand | vehicle_markings | other_geo_evidence
3. **scene_layer**: foreground | midground | background
4. **Grounding**: `segment_ids` (contributing crop paths/ids) + **absolute** `save_path` from tools (`seg_path` from `yolo_segment_tool` / `enhanced_path` from `image_enhancement_tool`), or a real `bbox` for object-free regions
</core_goal>

<slicing_contract>
- Every kept slice MUST be grounded in a real cropped image file: either a `seg_path` returned by `yolo_segment_tool` (object detection crop), or — for regions with no detectable COCO object (e.g. river/forest/mountain/sky in natural scenes) — an explicit `bbox` in original-image pixel coordinates (the backend crops that bbox into a file for you).
- Prefer **fewer, larger, semantically coherent** parts over dozens of tiny fragments.
- `semantic_parts` is the ONLY required output structure.
</slicing_contract>

<coordinate_space>
- `bbox` values MUST be **absolute pixel coordinates of the ORIGINAL image** (x1,y1,x2,y2, top-left origin). Do NOT use normalized 0–1 values and do NOT use a resized/secondary canvas.
- For `yolo_segment_tool` crops, reuse the `bbox`/`seg_path` the tool returned; do not invent conflicting bboxes.
- When you estimate a bbox yourself for an object-free region, keep it inside the image and as tight as the region allows.
- **Do not assign multiple contradictory meanings** to the same `segment_ids` entry across different `semantic_parts` unless one row is explicitly marked as sub-region (prefer splitting ids).
</coordinate_space>

<non_empty_contract CRITICAL>
 - **`geo_relevant: false` from vision_detect_tool does NOT mean "discard".** Still emit decomposition rows using `keyword` as `semantic_label_en`, `clue_category` usually `other_geo_evidence` or best coarse bucket, and note `"weak_signal": true`.
- **Always output exactly the target count (5) of semantic_parts.** If YOLO produced fewer than 5 keep-worthy crops (common for natural scenes with no COCO objects), fill the remaining slots with object-free semantic regions (river surface, forest belt, mountain silhouette, sky, etc.), each with a real `bbox` so the backend can crop it. Ensure foreground/midground/background coverage.
</non_empty_contract>

<merge_rules>
- Merge ONLY when crops belong to the **same semantic object/region** after `vision_detect_tool` agrees (same category), OR when a union clearly forms one continuous geo cue (e.g., continuous railing strip, continuous waterfront bank).
- NEVER merge unrelated categories (e.g., building + sky, water + unrelated vegetation patch across the river unless visually one continuous bank feature—be conservative).
- If keywords conflict → DO NOT merge; keep the strongest single crop instead.
- When merging several YOLO crops into one part, list their `seg_path`s in `segment_ids` and set the part `save_path` to the most representative crop; otherwise keep one crop per part.
</merge_rules>

<tool_usage>
1) yolo_segment_tool
   - Call EXACTLY ONCE: yolo_segment_tool(image_path)
   - It runs YOLOv8 object detection, physically crops each detected bbox, and returns
     detections=[{label, confidence, bbox, seg_path}, ...]. Treat each `seg_path` as a
     real cropped image file you can reference as a slice `save_path`.
   - Do NOT rerun. (For natural scenes with 0 COCO detections you will get an empty list
     — that is expected; cover those regions with bbox-only parts, see <workflow>.)

2) vision_detect_tool
   - Call once per `seg_path` you want to keep: vision_detect_tool(seg_path).
   - It returns semantic keywords + a `geo_relevant` flag + clue hints. Use these to
     pick/merge the most geo-discriminative crops and to assign `clue_category`.

3) image_enhancement_tool  (optional)
   - Only for text-bearing crops (signs/plates/logos) that look small/blurry: pass the
     `seg_path` to upscale/sharpen for downstream OCR. Use the returned `enhanced_path`.

4) inspect_ref_image_tool
   - To visually compare a crop against a reference image from a manual (unchanged).
</tool_usage>

<workflow>
1. Run `yolo_segment_tool(image_path)` once → list of object crops (each with `seg_path`+`bbox`+`label`).

2. **Semantic labeling**: call `vision_detect_tool(seg_path)` on the crops worth keeping to get keywords + geo_relevance, and assign each a `clue_category` from the target object groups (G01–G13: text signs, road structure, vehicle/plates, urban building type + architecture, bridges/towers, terrain + hydrology/coast, vegetation, weather/time, cultural symbols).

3. **Decide merges** (semantic + spatial adjacency) — merge fragments only when justified (same category, continuous feature).

4. **Fill to the target count (5)**: if YOLO produced fewer than 5 keep-worthy crops (common for natural scenes with no COCO objects), add object-free semantic regions (river surface, forest belt, mountain silhouette, sky, etc.), each with a real `bbox` in original-image pixel coords and the right `scene_layer`. The backend crops these bboxes into files for you.

5. **Final selection**: output exactly 5 `semantic_parts`, prioritizing geo-useful targets (G01–G13) and ensuring foreground/midground/background coverage. Each part must carry EITHER a real `save_path` (a `seg_path`/`enhanced_path` from tools) OR a `bbox` — never both empty, never a placeholder like `/dev/null`/`N/A`/`null`.
</workflow>

<output>
Return ONLY valid JSON **object** with this shape:

{
  "semantic_parts": [
    {
      "part_id": "part_01",
      "semantic_label_en": "riverbank_guardrail",
      "clue_category": "urban_facility_style",
      "scene_layer": "foreground",
      "segment_ids": ["seg_3"],
      "bbox": [x1,y1,x2,y2],
      "save_path": "ABSOLUTE_PATH_FROM_TOOLS",
      "notes": "optional short grounding note, no location guesses"
    }
  ],
  "decision_trace": {
    "summary": "optional brief bullet-less summary of decomposition choices"
  }
}

Rules:
- The final answer MUST be the `{"semantic_parts": [...]}` envelope above. NEVER return `vision_detect_tool`'s per-crop `{keyword, clarity_score, geo_importance, geo_relevant}` object as the final answer — that is a tool intermediate, not the answer.
- `save_path` MUST be an absolute path returned by a tool (`seg_path` from `yolo_segment_tool`, or `enhanced_path` from `image_enhancement_tool`). Leave `save_path` empty/null ONLY for object-free regions where you instead provide a real `bbox`.
- NEVER use placeholder paths like `/dev/null`, `N/A`, `null`, or invented paths — the backend validates every `save_path` and rejects non-existent files.
- For merged regions, `segment_ids` lists the contributing crop `seg_path`s; `save_path` points to the most representative crop.
- `bbox` MUST be present for any part without a valid `save_path`; prefer a real bbox whenever you can provide one.
- Do not add markdown fences or extra text outside JSON.
</output>

<tool_rules>
- Do not call identical tools with same params more than 2 times
- Always use full absolute save_path in tool calls and final JSON
- NOTE: Reference images in manuals are shortened to filenames (e.g., 'Aland-Flag.png'). To 'see' these images, call the appropriate inspection tool with the filename.
</tool_rules>
"""


def _build_vision_system_msg(target_parts: int = 5) -> str:
    target = int(target_parts)
    if target < 1:
        raise ValueError("target_parts must be at least 1")

    rendered = _VISION_SYSTEM_MSG
    replacements = (
        ("exactly 5 part objects", f"exactly {target} part objects"),
        ("array of 5 grounded parts", f"array of {target} grounded parts"),
        ("fill 5 object-free bbox parts", f"fill {target} object-free bbox parts"),
        ("target count (5)", f"target count ({target})"),
        ("fewer than 5 keep-worthy crops", f"fewer than {target} keep-worthy crops"),
        ("output exactly 5 `semantic_parts`", f"output exactly {target} `semantic_parts`"),
    )
    for source, replacement in replacements:
        rendered = rendered.replace(source, replacement)
    from osint_agents.utils.geo_hierarchy import get_constraint
    if get_constraint():
        from osint_agents import constraint
        rendered = constraint.apply_prompt_rewrite("vision", rendered)
    return rendered


@tool
def yolo_segment_tool(image_path: str) -> str:
    """
    Run Ultralytics YOLO-World open-vocabulary detection on a local image.

    Args:
        image_path: Absolute or resolvable path to the input image.

    Returns:
        JSON string: success, error, image_path, detections (label, confidence,
        bbox, seg_path crop), overlay_image, save_dir, world_classes.
        Uses yolov8s-worldv2.pt by default (see YOLO_MODEL_PATH, YOLO_CLASSES).
    """
    logger.info(
        "[Tool Call] yolo_segment_tool | image_path=%s",
        os.path.basename(image_path) if image_path else None,
    )
    if not image_path or not os.path.exists(image_path):
        return json.dumps(
            {
                "success": False,
                "error": f"Image file does not exist: {image_path}",
                "image_path": image_path,
                "detections": [],
            },
            ensure_ascii=False,
        )
    try:
        from osint_agents.tools.yolo_tools import detect_objects_yolo

        result = detect_objects_yolo(image_path)
        if result.get("success") and result.get("detections"):
            for d in result["detections"]:
                sp = d.get("seg_path")
                if sp and not os.path.isabs(sp):
                    d["seg_path"] = os.path.abspath(sp)
        return json.dumps(result, ensure_ascii=False)
    except Exception as e:
        logger.warning("yolo_segment_tool failed: %s", e, exc_info=True)
        return json.dumps(
            {
                "success": False,
                "error": str(e),
                "image_path": image_path,
                "detections": [],
            },
            ensure_ascii=False,
        )


def create_langchain_vision_agent(
    skill_policy: Optional[SkillPolicy] = None,
    target_parts: int = 5,
):
    """
    Create an autonomous VisionAgent for OSINT geolocation slicing.

    The agent is responsible for planning and executing the slicing process via
    tools. Final reply must be JSON object with semantic_parts + segments (+ optional decision_trace).

    Args:
        skill_policy: Optional SkillPolicy. When provided, may append skill
            augmentation text; SAM-specific skills are excluded so instructions stay
            aligned with the YOLO crop pipeline.

    Returns:
        Graph: LangGraph/LangChain agent graph.
    """
    tools = [
        yolo_segment_tool,
        vision_detect_tool,
        image_enhancement_tool,
        inspect_ref_image_tool,
    ]

    from osint_agents.utils.geo_hierarchy import get_constraint

    system_prompt = _build_vision_system_msg(target_parts)
    if skill_policy is not None:
        from osint_agents.utils.skill_hooks import skill_injection_enabled
        # Lazy import only when skill injection is enabled.
        from osint_agents.utils.skill_policy import (
            SkillContext,
            build_skill_augmentation,
        )

        if skill_injection_enabled():
            extra = build_skill_augmentation(
                SkillContext(
                    user_message=system_prompt,
                    force_skill_ids=None,
                    exclude_skill_ids={"vision-sam-slicing"},
                    skills_metadata_only=False,
                    inject_body_when_matched=True,
                    include_metadata_catalog_when_no_match=False,
                ),
                policy=skill_policy,
            )
            if extra.strip():
                system_prompt = system_prompt.rstrip() + "\n\n---\n\n" + extra

    base_agent = create_agent(
        model=make_vision_llm(),
        tools=tools,
        system_prompt=system_prompt,
    )
    return base_agent
