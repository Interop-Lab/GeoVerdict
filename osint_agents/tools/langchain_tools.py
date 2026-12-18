"""
LangChain tool wrapper - Wrap all tools into LangChain tools
"""

from langchain.tools import tool
from typing import List, Optional, Union
from urllib.parse import urlparse
from collections import OrderedDict
import copy
import glob
import os
import json
import time
import pathlib
from threading import Lock
from osint_agents.utils.logger import get_logger
from osint_agents.utils.image_manager import reference_image_manager

logger = get_logger(__name__)

from osint_agents.tools.geo_reasoning_tool import geo_reasoning_func
from osint_agents.tools.segmenter import (
    segment_image_auto_json,
    segment_image_point_prompt_joint,
    crop_slices_from_bboxes,
)
from osint_agents.tools.image_search_tools import reverse_image_search
from osint_agents.tools.ocr_tools import extract_text_from_image
from osint_agents.tools.vision_tools import (
    vision_label_detection_func,
    vl_slice_proposal_func,
)
from osint_agents.tools.geo_tools import (
    extract_location_from_text_func,
    forward_geocode,
    overpass_query,
    reverse_geocode,
    search_osm_feature_pairs,
    search_osm_nearby_features,
    search_osm_pois_in_place,
    search_osm_taginfo,
)
from osint_agents.tools.search import search_images_with_imagedl
from osint_agents.tools.lpips_dinov2_image_similar_web import (
    lpips_dinov2_batch_similarity_analysis,
)

# from osint_agents.tools.yolo_tools import detect_objects_yolo
from osint_agents.tools.validation_score_tool import calculate_validation_score
from osint_agents.tools.wiki_tools import query_wikipedia
from osint_agents.tools.license_plate_tool import analyze_license_plate
try:
    from osint_agents.tools.geoclip_tools import predict_image_location_by_geoclip
except Exception:  # GeoCLIP optional dependency
    predict_image_location_by_geoclip = None
from osint_agents.tools.image_enhancement_tool import enhance_image
from osint_agents.tools.exif_tools import extract_exif_info_func
from osint_agents.tools.tavily_tools import search_with_tavily, expand_query_with_llm
from osint_agents.tools.baidu_search_tools import search_with_baidu
from osint_agents.tools.commercial_map_tools import (
    amap_geocode,
    amap_place_nearby_search,
    amap_place_text_search,
    baidu_geocode,
    baidu_place_nearby_search,
    baidu_place_text_search,
    google_geocode,
    google_place_nearby_search,
    google_place_text_search,
)


def _log_tool_call(tool_name: str, **kwargs):
    """Write a compact log entry for one tool invocation."""
    # Keep logs compact so paths and prompts do not flood the run log.
    params_summary = {}
    for key, value in kwargs.items():
        if value is None:
            params_summary[key] = None
        elif isinstance(value, str):
            # Show only the basename for path-like strings.
            if os.path.exists(value) or "/" in value or "\\" in value:
                params_summary[key] = os.path.basename(value) if value else None
            else:
                # Truncate long string arguments.
                params_summary[key] = value[:50] + "..." if len(value) > 50 else value
        elif isinstance(value, (int, float, bool)):
            params_summary[key] = value
        elif isinstance(value, list):
            params_summary[key] = f"List[{len(value)} items]"
        elif isinstance(value, dict):
            params_summary[key] = f"Dict[{len(value)} keys]"
        else:
            params_summary[key] = str(type(value).__name__)

    logger.info(f"[Tool Call] {tool_name} | Parameters: {params_summary}")


def resolve_slice_image_path(image_path: str) -> Optional[str]:
    """
    Resolve crop paths when the agent passes a basename, wrong folder, or relative path.
    Tool outputs are stored under SAM_RESULT_PATH/<image_id>/(vl_slices|point_prompt_joint|...)/.

    Returns:
        Absolute normalized path if a file exists, else None.
    """
    from osint_agents.tools.segmenter import SAM_RESULT_PATH

    raw = (image_path or "").strip().strip('"').strip("'")
    # Resolve a shortened reference name to a URL or local path.
    raw = reference_image_manager.resolve_short_name(raw)

    if not raw:
        return None

    if os.path.isfile(raw):
        return os.path.normpath(os.path.abspath(raw))

    abs_try = os.path.normpath(os.path.abspath(raw))
    if os.path.isfile(abs_try):
        return abs_try

    basename = os.path.basename(raw.replace("\\", "/"))
    if not basename:
        return None

    root = os.path.abspath(SAM_RESULT_PATH)
    patterns = [
        os.path.join(root, "*", "vl_slices", basename),
        os.path.join(root, "*", "point_prompt_joint", basename),
        os.path.join(root, "*", "point_prompt", basename),
        os.path.join(root, "*", basename),
    ]
    for pat in patterns:
        for hit in glob.glob(pat):
            if os.path.isfile(hit):
                return os.path.normpath(hit)

    if basename.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp")):
        for hit in glob.glob(os.path.join(root, "**", basename), recursive=True):
            if os.path.isfile(hit):
                return os.path.normpath(hit)
    return None


def _image_compare_url_reject_reason(url: str) -> Optional[str]:
    """
    Block URLs that models often hallucinate (RFC 2606 / special-use) or that cannot
    host real reference images. Local paths are not passed here.
    """
    s = (url or "").strip()
    if not s.lower().startswith(("http://", "https://")):
        return None
    try:
        parsed = urlparse(s)
    except Exception:
        return "unparseable_url"
    host = (parsed.hostname or "").lower()
    if not host:
        return "missing_host"
    if host == "localhost" or host.startswith("127."):
        return "localhost_or_loopback"
    if host in ("example.com", "example.net", "example.org") or host.endswith(
        ".example.com"
    ):
        return "reserved_example_domain"
    if host.endswith(".example"):
        return "reserved_example_domain"
    if host.endswith(".invalid") or host.endswith(".test"):
        return "reserved_special_use_tld"
    if host.endswith(".localhost"):
        return "reserved_localhost_tld"
    return None


def _normalize_image_compare_paths(
    downloaded_image_paths: Union[str, List[str]],
) -> List[str]:
    if downloaded_image_paths is None:
        return []
    if isinstance(downloaded_image_paths, list):
        return [str(x).strip() for x in downloaded_image_paths if str(x).strip()]
    if isinstance(downloaded_image_paths, str):
        s = downloaded_image_paths.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if str(x).strip()]
            except json.JSONDecodeError:
                pass
        return [s] if s else []
    return [str(downloaded_image_paths).strip()]


# =============================================================================
# Shared duplicate-call guard for agent-facing tools.
# =============================================================================


class ToolCallTracker:
    """Track tool signatures and suppress repeated identical calls."""

    def __init__(self, max_duplicate_calls: int = 2):
        self.max_duplicate_calls = max_duplicate_calls
        self._call_history: dict = {}
        self._lock = False

    def _get_signature(self, tool_name: str, **kwargs) -> str:
        """Build a stable signature from the tool name and arguments."""
        try:
            sorted_args = json.dumps(
                kwargs, sort_keys=True, ensure_ascii=False, default=str
            )
        except (TypeError, ValueError):
            # Fall back to a string representation for non-JSON values.
            sorted_args = str(sorted(kwargs.items()))
        return f"{tool_name}:{sorted_args}"

    def is_duplicate(self, tool_name: str, **kwargs) -> tuple[bool, int]:
        """Return whether this exact tool signature reached the call limit."""
        signature = self._get_signature(tool_name, **kwargs)
        call_count = self._call_history.get(signature, 0)

        if call_count >= self.max_duplicate_calls:
            return True, call_count
        return False, call_count

    def record_call(self, tool_name: str, **kwargs) -> int:
        """Record one call and return the updated count."""
        signature = self._get_signature(tool_name, **kwargs)
        self._call_history[signature] = self._call_history.get(signature, 0) + 1
        return self._call_history[signature]

    def reset(self):
        """Clear all recorded signatures."""
        self._call_history.clear()

    def get_stats(self) -> dict:
        """Return aggregate call statistics."""
        return {
            "unique_signatures": len(self._call_history),
            "total_calls": sum(self._call_history.values()),
            "details": dict(self._call_history),
        }


# One tracker is shared by all decorated tools in the process.
_global_tool_tracker = ToolCallTracker(max_duplicate_calls=2)


def deduplicated_tool(max_calls: int = 2):
    """Decorate a tool with an identical-call limit."""
    tracker = _global_tool_tracker
    tracker.max_duplicate_calls = max_calls

    def decorator(func):
        import functools

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            tool_name = func.__name__

            is_dup, call_count = tracker.is_duplicate(tool_name, **kwargs)

            if is_dup:
                logger.warning(
                    f"[Tool Deduplication] {tool_name} already called "
                    f"{call_count} times; suppressing duplicate (max={max_calls})"
                )
                return f"Error: Duplicate tool call detected. {tool_name} has already been called {call_count} times with the same parameters. Please proceed to final analysis."

            current_count = tracker.record_call(tool_name, **kwargs)
            logger.debug(
                "[Tool Deduplication] %s call #%s", tool_name, current_count
            )
            return func(*args, **kwargs)

        return wrapper

    return decorator


# =============================================================================
# Tool definitions
# =============================================================================

_SKILL_DOC_CACHE_LOCK = Lock()
# Cache loaded skill markdown bodies to avoid repeating large outputs in-context.
# Key: (skill_id, resolved_ref_or_none). Value: (timestamp_monotonic, header_plus_content)
_SKILL_DOC_CACHE: "OrderedDict[tuple[str, Optional[str]], tuple[float, str]]" = OrderedDict()


@tool
def geo_reasoning_tool(image_path: str, user_prompt: Optional[str] = None) -> str:
    """
    Perform geographic reasoning analysis on an image to infer its possible location
    (country, city, street, township, etc.). This tool analyzes visual features,
    landmarks, architecture, and uses search tools to identify the geographic location.
    Returns structured results with candidate locations, confidence scores, and detailed reasoning.

    Args:
        image_path: Path to the input image file
        user_prompt: Optional user prompt that may include image reverse search results or other context information

    Returns:
        str: Geographic analysis results as JSON string containing:
            - candidates: List of candidate locations, each with:
                - location: Dict with street, township, city, county, state, region, country
                - confidence: Confidence score (0.0-1.0)
                - reason: Dict with summary, evidence_list, implicit_reasoning_dimensions, geo_chain_of_reasoning
            - tool_usage: Dict with used (bool) and search_summary (str)
            - raw_response: Raw model response text
    """
    _log_tool_call("geo_reasoning_tool", image_path=image_path, user_prompt=user_prompt)

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file does not exist: {image_path}")

    try:
        result = geo_reasoning_func(image_path=image_path, user_prompt=user_prompt)
        # Convert result to string if it's not already
        if isinstance(result, dict):
            result_str = json.dumps(result, ensure_ascii=False)
        else:
            result_str = str(result)
        return result_str
    except Exception as e:
        error_result = f"Error: {str(e)}"
        return error_result


@tool
def read_skill_tool(skill_id: str, ref_file: Optional[str] = None) -> str:
    """
    Load the detailed markdown content of a specific geographic reasoning skill.
    Use this tool when you need more detailed instructions about a specific country or region after seeing clues.

    Args:
        skill_id: The ID of the skill to load.
                  Must match an ID from your [Installed agent skills] list.
        ref_file: Optional. Regional doc. For geo-evidence-* checklist skills (infrastructure,
                  vegetation, urban massing, ...) omit ref_file and set skill_id to the
                  folder id or short name (e.g. 'geo-evidence-infrastructure-landmarks' or 'geo-infra').

    Returns:
        str: The requested manual content as markdown text (may be truncated).
    """
    _log_tool_call("read_skill_tool", skill_id=skill_id, ref_file=ref_file)

    # Load skill markdown on-demand so any agent can progressively disclose skill bodies.
    # This returns content directly so the model sees the full instructions in the tool output.
    try:
        from osint_agents.utils.skill_registry import SkillRegistry

        registry = SkillRegistry()
        read_req = registry.resolve_read_request(skill_id, ref_file)
        skill = registry.get(read_req.skill_id)
        if not skill:
            return f"Error: Skill '{read_req.skill_id}' not found."

        # -----------------------------
        # Dedup + cache to prevent context blowups
        # -----------------------------
        cache_ttl_sec = float(os.environ.get("OSINT_SKILL_TOOL_CACHE_TTL_SEC", "3600"))
        cache_max_entries = int(os.environ.get("OSINT_SKILL_TOOL_CACHE_MAX_ENTRIES", "128"))
        suppress_duplicates = os.environ.get("OSINT_SKILL_TOOL_SUPPRESS_DUPLICATES", "1") not in (
            "0",
            "false",
            "False",
        )

        resolution = None
        effective_ref = read_req.ref_file
        if effective_ref:
            resolution = registry.resolve_doc_ref_for_skill(
                read_req.skill_id, effective_ref
            )
            display_ref = resolution.path
            cache_key = (read_req.skill_id, display_ref)
        else:
            cache_key = (read_req.skill_id, None)

        now = time.monotonic()
        if suppress_duplicates:
            with _SKILL_DOC_CACHE_LOCK:
                cached = _SKILL_DOC_CACHE.get(cache_key)
                if cached is not None:
                    ts, payload = cached
                    if (now - ts) <= cache_ttl_sec and payload.strip():
                        _SKILL_DOC_CACHE.move_to_end(cache_key)
                        # Do NOT re-emit the full doc; tell the agent to reuse the previous content.
                        # This is the single biggest lever to avoid input token exceeded loops.
                        return (
                            f"--- DUPLICATE_CALL_SUPPRESSED ({read_req.skill_id}, {cache_key[1] or 'MAIN'}) ---\n"
                            "This manual was already returned earlier in this workflow. "
                            "Reuse the previously returned content from conversation context; "
                            "do NOT call read_skill_tool again with the same ref.\n"
                        )

        redirect_header = ""
        if read_req.redirect_reason:
            redirect_header = (
                f"--- SKILL_REDIRECT: {read_req.original_skill_id}"
                f"/{read_req.original_ref_file or ''} -> "
                f"{read_req.skill_id}/SKILL.md ---\n"
                f"{read_req.redirect_reason}\n"
            )

        if effective_ref:
            content, resolution = skill.load_reference_markdown(effective_ref)
            if not content:
                catalog = registry.get_doc_catalog(read_req.skill_id)
                preview = ", ".join(catalog[:15])
                if len(catalog) > 15:
                    preview += ", ..."
                hint = (
                    "Read references/docs-index.md first, then pass an exact ref_file "
                    "from the catalog. For evidence dimensions (infrastructure, vegetation, "
                    "urban, plates) use skill_id='geo-evidence-<topic>' with empty ref_file."
                )
                if resolution and resolution.corrected:
                    hint += (
                        f" Auto-resolve attempted ({resolution.method}): "
                        f"'{resolution.original}' -> '{resolution.path}' but file still missing."
                    )
                return (
                    f"Error: Reference '{effective_ref}' not found for skill '{read_req.skill_id}'. "
                    f"{hint} Available examples: {preview}"
                )
            header = f"--- CONTENT OF {read_req.skill_id}/docs/{display_ref} ---\n"
            if resolution and resolution.corrected:
                header = (
                    f"--- AUTO_RESOLVED: '{resolution.original}' -> '{resolution.path}' "
                    f"({resolution.method}) ---\n"
                    + header
                )
        else:
            content = skill.load_body_markdown()
            header = f"--- CONTENT OF {read_req.skill_id} MAIN MANUAL ---\n"

        header = redirect_header + header

        # Guardrail: avoid runaway context growth. Keep it large enough for real manuals.
        # Default lower than before because repeated manual reads were a major source of
        # "Input token exceeded" failures in Scout loops.
        max_chars = int(os.environ.get("OSINT_SKILL_TOOL_MAX_CHARS", "8000"))
        content = (content or "").strip()
        if len(content) > max_chars:
            content = content[:max_chars].rstrip() + "\n\n[TRUNCATED]"

        payload = header + content
        with _SKILL_DOC_CACHE_LOCK:
            _SKILL_DOC_CACHE[cache_key] = (now, payload)
            _SKILL_DOC_CACHE.move_to_end(cache_key)
            while len(_SKILL_DOC_CACHE) > cache_max_entries:
                _SKILL_DOC_CACHE.popitem(last=False)

        return payload
    except Exception as e:
        return f"Error: Failed to load skill '{skill_id}': {str(e)}"


@tool
def inspect_ref_image_tool(url: str) -> str:
    """
    Load and 'see' a reference image from a URL (e.g., from a manual).
    Use this when you need to visually compare a clue in the main image
    with a standard reference (like a specific license plate or bollard type).

    Args:
        url: The HTTPS URL or the shortened filename (e.g., 'ref_Pole.jpg') of the reference image.

    Returns:
        str: A message indicating the image is being loaded. You will see the image in your next turn.
    """
    # Resolve shortened reference names.
    url = reference_image_manager.resolve_short_name(url)
    
    _log_tool_call("inspect_ref_image_tool", url=url)

    return json.dumps(
        {
            "__tool_action": "inspect_image",
            "url": url,
            "message": "Image queued for visual inspection. You will 'see' it in the next turn.",
        },
        ensure_ascii=False,
    )


_sam_segment_cache: dict[tuple, str] = {}


@tool
def sam_segment_tool(
    image_path: str,
    image_id: Optional[str] = None,
    filter_geo_with_vision: bool = False,
    max_masks: int = 60,
    annotate_with_vision: bool = False,
    return_compact: bool = True,
) -> str:
    """
    Use SAM to segment the image into slices (RGBA cutouts). By default returns ALL
    SAM masks (sorted by area); set filter_geo_with_vision=True to keep only masks
    the VL model marks as geo_relevant (often yields very few slices).

    Args:
        image_path: Path of the original image
        image_id: Optional directory name under SAM results
        filter_geo_with_vision: If True, run per-patch VL filtering (strict). Default False.
            Env SAM_FILTER_GEO_WITH_VISION overrides when set.
        max_masks: Cap number of SAM masks processed (largest first). Lower caps reduce tool output size.
        annotate_with_vision: Compatibility parameter. It is ignored because
            this tool performs segmentation only. Use vision_detect_tool on
            selected segment save_path values for semantics.
        return_compact: If True, return only {id,bbox,save_path,keyword} per segment to keep payload small.

    Returns:
        str: JSON object string: {"segments": [...], "total_segments": N}.
            Each segment has id, bbox, save_path, and keyword when available.
    """
    _log_tool_call(
        "sam_segment_tool",
        image_path=image_path,
        image_id=image_id,
        filter_geo_with_vision=filter_geo_with_vision,
        annotate_with_vision=annotate_with_vision,
        max_masks=max_masks,
    )

    # Guardrail: filter_geo_with_vision is a strict gate that often collapses recall
    # and triggers agents to "retry SAM" multiple times. The VisionAgent workflow
    # is designed to keep filter_geo_with_vision=False and decide relevance later.
    if filter_geo_with_vision:
        return json.dumps(
            {
                "segments": [],
                "total_segments": 0,
                "error": "filter_geo_with_vision_disabled",
                "message": (
                    "Do NOT call sam_segment_tool with filter_geo_with_vision=true in VisionAgent. "
                    "Use filter_geo_with_vision=false, rely on annotate_with_vision and/or "
                    "vision_detect_tool to decide geo relevance, then merge with sam_pointprompt_joint_tool."
                ),
            },
            ensure_ascii=False,
        )

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file does not exist: {image_path}")

    try:
        # Cache by resolved absolute path + key params so accidental repeated calls
        # don't waste time or derail the agent with a hard error.
        cache_key = (
            os.path.normpath(os.path.abspath(image_path)),
            str(image_id) if image_id is not None else None,
            bool(filter_geo_with_vision),
            int(max_masks),
            bool(return_compact),
        )
        cached = _sam_segment_cache.get(cache_key)
        if isinstance(cached, str) and cached.strip():
            logger.warning(
                "[sam_segment_tool] Returning cached SAM segmentation result for identical parameters."
            )
            return cached

        result = segment_image_auto_json(
            image_path,
            image_id=image_id,
            filter_geo_with_vision=filter_geo_with_vision,
            max_masks=max_masks,
        )
        # segment_image_auto_json returns a list of segment dicts - normalize so agents
        # and sam_pointprompt_joint_tool share one contract: {"segments": [...], ...}
        if isinstance(result, list):
            segments = result
        elif isinstance(result, dict) and "segments" in result:
            segments = result.get("segments") or []
        else:
            segments = []

        # NOTE: segmentation-only tool - no vision-model annotation here.
        # The agent should call vision_detect_tool separately for semantics.

        if return_compact and segments:
            compact: List[dict] = []
            for s in segments:
                if not isinstance(s, dict):
                    continue
                compact.append(
                    {
                        "id": s.get("id"),
                        "bbox": s.get("bbox"),
                        "save_path": s.get("save_path"),
                        "keyword": s.get("keyword", "") or "",
                    }
                )
            segments = compact

        payload = {"segments": segments, "total_segments": len(segments)}
        out = json.dumps(payload, ensure_ascii=False)
        _sam_segment_cache[cache_key] = out
        return out
    except Exception as e:
        error_result = json.dumps(
            {"segments": [], "total_segments": 0, "error": str(e)}, ensure_ascii=False
        )
        return error_result


@tool
def sam_pointprompt_joint_tool(
    image_path: str,
    segments_json: Union[str, dict],
    segment_ids: Union[str, List[str]] = None,
    reason: Optional[str] = None,
    use_box: bool = True,
    multimask_output: bool = False,
) -> str:
    """
    Use point prompts derived from existing SAM segments to produce a joint cutout.

    Args:
        image_path: Path to the original image
        segments_json: JSON string or dict: either {"segments": [...]} or a raw list [...] (same segments as sam_segment_tool).
        segment_ids: Optional ids to use (comma-separated string or list). If None, uses all.
        reason: Optional short rationale for the merge request.
        use_box: Whether to use union bbox as box constraint
        multimask_output: Whether to request multimask output from SAM

    Returns:
        str: JSON string containing joint cutout path and metadata.
    """
    _log_tool_call(
        "sam_pointprompt_joint_tool",
        image_path=image_path,
        segment_ids=segment_ids,
        use_box=use_box,
    )

    try:
        if isinstance(segments_json, str):
            segments_data = json.loads(segments_json)
        else:
            segments_data = segments_json
        # Accept list (raw segment array), or {"segments": [...]}, or legacy wrappers
        if isinstance(segments_data, list):
            segments = segments_data
        elif isinstance(segments_data, dict):
            segments = segments_data.get("segments") or []
            if not isinstance(segments, list):
                segments = []
        else:
            segments = []

        # ------------------------------------------------------------------
        # IMPORTANT: coordinate space alignment
        #
        # SAM auto-segmentation may run on a downscaled canvas saved as:
        #   SAM_RESULT_PATH/<image_id>/*_sam_input_resized.png
        # Segment bboxes/prompts live in that canvas coordinates. If we render
        # the joint cutout from a different file (e.g., original 5.jpg), the
        # output will be spatially wrong and look "completely mismatched".
        #
        # Therefore, prefer the manifest's image_path when available.
        # ------------------------------------------------------------------
        effective_image_path = image_path
        try:
            seg0 = segments[0] if segments else None
            seg0_path = seg0.get("save_path") if isinstance(seg0, dict) else None
            save_dir = os.path.dirname(str(seg0_path)) if seg0_path else None
            if save_dir:
                manifest_path = os.path.join(save_dir, "segmentation_results_full.json")
                if os.path.isfile(manifest_path):
                    with open(manifest_path, "r", encoding="utf-8") as f:
                        manifest = json.load(f)
                    mp = manifest.get("image_path")
                    if isinstance(mp, str) and mp and os.path.isfile(mp):
                        effective_image_path = mp
        except Exception:
            effective_image_path = image_path

        if not os.path.exists(effective_image_path):
            raise FileNotFoundError(
                f"Image file does not exist: {effective_image_path} (input={image_path})"
            )

        ids_list: Optional[List[str]] = None
        if segment_ids:
            if isinstance(segment_ids, str):
                ids_list = [s.strip() for s in segment_ids.split(",") if s.strip()]
            else:
                ids_list = [str(s) for s in segment_ids]

        # Guardrails: this tool is for SMALL semantic merges only.
        # Never merge "everything" - that produces a nonsensical joint slice.
        if not ids_list:
            return json.dumps(
                {
                    "success": False,
                    "error": "segment_ids_required",
                    "message": (
                        "sam_pointprompt_joint_tool requires explicit segment_ids. "
                        "Select 2-4 semantically similar segment ids (same object/category)."
                    ),
                },
                ensure_ascii=False,
            )
        if len(ids_list) < 2 or len(ids_list) > 4:
            return json.dumps(
                {
                    "success": False,
                    "error": "invalid_segment_ids_count",
                    "count": len(ids_list),
                    "message": (
                        "sam_pointprompt_joint_tool only supports merging 2-4 segments at a time. "
                        "Cluster by semantic similarity and merge per-cluster."
                    ),
                },
                ensure_ascii=False,
            )

        # Optional semantic sanity check: if keywords are available, they must agree.
        seg_by_id: dict[str, dict] = {}
        for s in segments:
            if isinstance(s, dict) and s.get("id") is not None:
                seg_by_id[str(s.get("id"))] = s
        keywords: List[str] = []
        for sid in ids_list:
            kw = seg_by_id.get(sid, {}).get("keyword")
            if isinstance(kw, str) and kw.strip():
                keywords.append(kw.strip().lower())
        if len(keywords) >= 2 and len(set(keywords)) > 1:
            return json.dumps(
                {
                    "success": False,
                    "error": "semantic_mismatch",
                    "keywords": keywords,
                    "message": (
                        "Selected segment_ids have different keywords. "
                        "Only merge segments with the same semantic category/object."
                    ),
                },
                ensure_ascii=False,
            )

        result = segment_image_point_prompt_joint(
            image_path=effective_image_path,
            segments=segments,
            segment_ids=ids_list,
            use_box=use_box,
            multimask_output=multimask_output,
        )
        if isinstance(result, dict):
            result.setdefault("used_image_path", effective_image_path)
            result.setdefault("input_image_path", image_path)
        return json.dumps(result, ensure_ascii=False)
    except Exception as e:
        error_result = json.dumps(
            {"success": False, "error": str(e)}, ensure_ascii=False
        )
        return error_result


@tool
def vl_slice_proposal_tool(image_path: str) -> str:
    """
    Use VL model to propose geo-relevant slice bboxes and keywords.

    Returns:
        str: JSON string list of slice proposals: [{id,bbox,keyword}, ...]
    """
    _log_tool_call("vl_slice_proposal_tool", image_path=image_path)
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file does not exist: {image_path}")
    try:
        proposals = vl_slice_proposal_func(image_path)
        return json.dumps(proposals, ensure_ascii=False)
    except Exception:
        return json.dumps([], ensure_ascii=False)


@tool
def vl_slice_crop_tool(
    image_path: str,
    slices_json: Union[str, List[dict]],
    image_id: Optional[str] = None,
) -> str:
    """
    Crop slices using LLM-proposed bboxes and return standard slice list format.

    Args:
        image_path: Path to the original image
        slices_json: JSON string or list of {id,bbox,keyword}
        image_id: Optional image id for output directory
    """
    _log_tool_call("vl_slice_crop_tool", image_path=image_path, image_id=image_id)
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file does not exist: {image_path}")
    try:
        if isinstance(slices_json, str):
            slices = json.loads(slices_json)
        else:
            slices = slices_json
        results = crop_slices_from_bboxes(
            image_path=image_path, slices=slices, image_id=image_id
        )
        return json.dumps(results, ensure_ascii=False)
    except Exception:
        return json.dumps([], ensure_ascii=False)


@tool
def image_search_tool(image_path: str) -> str:
    """
    Perform reverse image search to find similar images and related information.
    Input an image path and return a list of results including title, url, and thumbnail.

    IMPORTANT: If the search returns an empty list [], this is a VALID result indicating no similar images were found.
    Do NOT retry the search with the same parameters - accept the empty result and proceed with analysis.
    An empty result is still useful information (e.g., the image may be unique or not widely shared online).

    Args:
        image_path: Path of the image

    Returns:
        str: JSON string containing a list of search results, each containing title, url, thumbnail.
             If no results found, returns an empty list [] - this is a valid result, do not retry.
    """
    _log_tool_call("image_search_tool", image_path=image_path)

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file does not exist: {image_path}")

    try:
        provider = os.getenv("IMAGE_SEARCH_PROVIDER", "auto")
        max_results_raw = os.getenv("IMAGE_SEARCH_MAX_RESULTS", "12")
        retries_raw = os.getenv("IMAGE_SEARCH_RETRIES", "1")
        max_results = int(max_results_raw) if str(max_results_raw).isdigit() else 12
        retries = int(retries_raw) if str(retries_raw).isdigit() else 1

        results = reverse_image_search(
            image_path,
            provider=provider,
            max_results=max_results,
            retries=retries,
        )
        if not results:
            # Return a clear message indicating no results found (this is valid, not an error)
            result_str = json.dumps([], ensure_ascii=False)
            return result_str
        result_str = json.dumps(results, ensure_ascii=False)
        return result_str
    except Exception as e:
        error_result = json.dumps([{"error": str(e)}], ensure_ascii=False)
        return error_result


@tool
def image_compare_tool(
    base_image_path: str,
    downloaded_image_paths: Union[str, List[str]],
    threshold: float = 0.5,
) -> str:
    """
    Compare the similarity between a base image and multiple test images using
    comprehensive similarity analysis including LPIPS and DINOv2.
    Supports both local file paths and image URLs (HTTP/HTTPS).

    CRITICAL: For HTTP(S) URLs you MUST pass real URLs from a previous
    keyword_search_tool response field `image_urls` (verbatim). Never invent,
    create dummy, or guess URLs; they may fail and waste the pipeline.

    Args:
        base_image_path: Path of the original/base image for comparison (local file path)
        downloaded_image_paths: Can be:
            - List of image URLs (List[str]) - use `image_urls` from keyword_search_tool only
            - List of local image file paths (List[str])
            - Directory path containing images (str)
            - Single image file path (str)
        threshold: Similarity threshold (default: 0.5, range 0-1)

    Returns:
        str: JSON string containing similarity score (0-1)
    """
    _log_tool_call(
        "image_compare_tool",
        base_image_path=base_image_path,
        downloaded_image_paths=downloaded_image_paths,
        threshold=threshold,
    )

    try:
        # 0. Resolve a shortened base-image reference.
        base_image_path = reference_image_manager.resolve_short_name(base_image_path)

        if not os.path.exists(base_image_path):
            return json.dumps({"similarity": 0.0, "error": f"Base image not found: {base_image_path}"})

        raw_paths = _normalize_image_compare_paths(downloaded_image_paths)
        # 1. Resolve shortened references in comparison inputs.
        resolved_raw_paths = [reference_image_manager.resolve_short_name(p) for p in raw_paths]

        # 2. Validate the resolved paths before comparison.
        allowed: List[str] = []
        rejected: List[dict] = []
        for p in resolved_raw_paths:
            # Validate remote URLs before downloading them.
            if p.lower().startswith(("http://", "https://")):
                reason = _image_compare_url_reject_reason(p)
                if reason:
                    rejected.append({"input": p, "reason": reason})
                else:
                    allowed.append(p)
            # Validate local paths after reference resolution.
            elif os.path.exists(p):
                allowed.append(p)
            # Reject missing paths and malformed model-generated inputs.
            else:
                rejected.append({"input": p, "reason": "hallucinated_path_or_missing_file"})

        if rejected:
            logger.warning(
                "[image_compare_tool] Rejected %s input(s) (hallucinated or invalid): %s",
                len(rejected),
                rejected,
            )

        if not allowed:
            return json.dumps(
                {
                    "similarity": 0.0,
                    "error": (
                        "No usable image URLs or paths after validation. "
                        "Check if the image URLs are valid or if the filenames exist in documentation. "
                        "Call keyword_search_tool or read_skill_tool first to get valid image references."
                    ),
                    "rejected_inputs": rejected,
                },
                ensure_ascii=False,
            )

        # Run the configured perceptual similarity analysis.
        # similarity_result = batch_similarity_analysis(
        #     base_image_path=base_image_path,
        #     test_image_paths=downloaded_image_paths,
        #     threshold=threshold,
        #     use_comprehensive=True,
        #     use_deep_models=True,
        #     remove_background=False,
        # )

        similarity_result = lpips_dinov2_batch_similarity_analysis(
            base_image_path=base_image_path,
            test_image_paths=allowed,
            threshold=0.5,
        )

        score = similarity_result.get("overall_score", 0.0)
        out: dict = {"similarity": score}
        if rejected:
            out["rejected_placeholder_urls"] = rejected
        result_str = json.dumps(out, ensure_ascii=False)
        return result_str
    except Exception as e:
        error_result = json.dumps(
            {"similarity": 0.0, "error": str(e)}, ensure_ascii=False
        )
        return error_result


@tool
def ocr_extract_tool(image_path: str) -> str:
    """
    OCR tool to extract text from images.
    Input an image path and return recognized text.

    Args:
        image_path: Path of the image

    Returns:
        str: Recognized text from the image
    """
    _log_tool_call("ocr_extract_tool", image_path=image_path)
    # Resolve shortened reference names.
    image_path = reference_image_manager.resolve_short_name(image_path)

    if not os.path.exists(image_path):
        return f"Error: Image file does not exist: {image_path}"

    try:
        text = extract_text_from_image(image_path)
        return text
    except Exception as e:
        error_result = f"Error: {str(e)}"
        return error_result


# Per-image call counter used to suppress repeated vision requests.
_VISION_DETECT_CALL_COUNTS: "OrderedDict[str, int]" = OrderedDict()
_VISION_DETECT_COUNT_LOCK = Lock()
# Cache normalized results so repeated calls can return the prior observation
# without another vision-model request.
_VISION_DETECT_RESULT_CACHE: "OrderedDict[str, str]" = OrderedDict()


def _strip_code_fence(text: str) -> str:
    """Strip a leading/trailing ``` (or ```json) markdown fence. No-op if absent."""
    s = text.strip()
    if s.startswith("```"):
        s = s[3:]
        if s[:4].lower() == "json":
            s = s[4:]
        if s.endswith("```"):
            s = s[:-3]
        return s.strip()
    return s


def _parse_json_lenient(s: str):
    """json.loads after fence-stripping; return parsed value or None on failure."""
    try:
        return json.loads(_strip_code_fence(s).strip())
    except Exception:
        return None


def _normalize_vision_detect_output(out) -> str:
    """Normalize vision-model output to compact, parseable JSON.

    The underlying detector may return fenced JSON, nested JSON strings, a
    list, or an empty/error result. Normalize those forms to one stable list
    contract for the agent.
    """
    if isinstance(out, str):
        parsed = _parse_json_lenient(out)
        if isinstance(parsed, dict):
            return json.dumps([parsed], ensure_ascii=False)
        if isinstance(parsed, list):
            return json.dumps(parsed, ensure_ascii=False)
        return _strip_code_fence(out).strip()
    if isinstance(out, list):
        cleaned = []
        for el in out:
            if isinstance(el, str):
                p = _parse_json_lenient(el)
                cleaned.append(p if p is not None else el)
            else:
                cleaned.append(el)
        return json.dumps(cleaned, ensure_ascii=False)
    try:
        return json.dumps(out, ensure_ascii=False)
    except Exception:
        return "[]"


def _inject_repeat_notice(cached_json: str, notice: str) -> str:
    """Attach a repeat notice while preserving the cached observation."""
    try:
        obj = json.loads(cached_json)
    except Exception:
        return cached_json + f"\nNOTE: {notice}"
    target = None
    if isinstance(obj, list) and obj and isinstance(obj[0], dict):
        target = obj[0]
    elif isinstance(obj, dict):
        target = obj
        obj = [obj]
    if target is not None:
        target["_repeat_notice"] = notice
        return json.dumps(obj, ensure_ascii=False)
    return cached_json + f"\nNOTE: {notice}"


@tool
def vision_detect_tool(image_path: str) -> str:
    """
    Use a vision model to identify objects in an image and return a list of object
    keywords for image search. Input an image path and return a list of object keywords
    (e.g., ['building', 'street sign', 'car', 'traffic light']). These keywords can be
    used for keyword_search tool.

    Args:
        image_path: Path of the image

    Returns:
        str: JSON string containing a list of object keywords
    """
    _log_tool_call("vision_detect_tool", image_path=image_path)

    resolved = resolve_slice_image_path(image_path)
    logger.info(
        "[vision_detect_tool] resolved image path %r -> %r",
        image_path,
        resolved,
    )
    if not resolved:
        _err = json.dumps(
            {
                "error": "image_not_found",
                "input": image_path,
                "message": (
                    "File not found after path resolution. Retry with the exact absolute "
                    '"save_path" from sam_segment_tool / vl_slice_crop_tool / '
                    "sam_pointprompt_joint_tool JSON (do not pass only a basename like vl_3.png)."
                ),
            },
            ensure_ascii=False,
        )
        logger.warning(
            "[vision_detect_tool] image_not_found: %s",
            _err[:300],
        )
        return _err

    # Enforce the duplicate-call limit at the tool boundary. From the third
    # identical request onward, return the cached result with a stop notice.
    with _VISION_DETECT_COUNT_LOCK:
        _call_n = _VISION_DETECT_CALL_COUNTS.get(resolved, 0) + 1
        _VISION_DETECT_CALL_COUNTS[resolved] = _call_n
        cached = _VISION_DETECT_RESULT_CACHE.get(resolved)
    _loop_hint = " [repeated image request]" if _call_n >= 3 else ""
    logger.warning(
        "[vision_detect_tool] call #%s for image_path=%r (resolved=%r)%s",
        _call_n,
        image_path,
        resolved,
        _loop_hint,
    )

    if _call_n >= 3 and cached is not None:
        _notice = (
            f"ALREADY ANALYZED (this is call #{_call_n} for this image). You are repeating "
            f"vision_detect_tool on the same image, which violates <tool_rules> (max 2 calls "
            f"with same params). Do NOT call vision_detect_tool on this image again. Use the "
            f"keyword below and compile your final answer now: a single JSON object "
            f'{{"semantic_parts":[ ...exactly 5 part objects... ], "decision_trace":{{...}}}} '
            f"per <final_answer_contract>."
        )
        result = _inject_repeat_notice(cached, _notice)
        logger.warning(
            "[vision_detect_tool] duplicate call #%s suppressed; returning cached result",
            _call_n,
        )
        logger.info(
            "[vision_detect_tool] returning cached result with repeat notice: %s",
            result[:300],
        )
        return result

    try:
        out = vision_label_detection_func(resolved)
        _out_preview = (out[:300] if isinstance(out, str) else repr(out)[:300])
        logger.info(
            "[vision_detect_tool] detector returned type=%s preview=%r",
            type(out).__name__,
            _out_preview,
        )
        # Normalize fenced and nested JSON before returning it to the agent.
        result = _normalize_vision_detect_output(out)
        with _VISION_DETECT_COUNT_LOCK:
            _VISION_DETECT_RESULT_CACHE[resolved] = result
        logger.info(
            "[vision_detect_tool] returning normalized result: %s",
            result[:300],
        )
        return result
    except Exception as e:
        logger.error(
            "[vision_detect_tool] exception for %r: %s",
            image_path,
            e,
            exc_info=True,
        )
        return json.dumps([], ensure_ascii=False)


@tool
def extract_location_tool(text: str) -> str:
    """
    Extract location names from text. Input OCR-recognized text and return detected
    cities or landmark names.

    Args:
        text: Text content to extract locations from

    Returns:
        str: JSON string containing a list of recognized location names
    """
    _log_tool_call("extract_location_tool", text=text)

    try:
        locations = extract_location_from_text_func(text)
        result_str = json.dumps(locations, ensure_ascii=False)
        return result_str
    except Exception as e:
        error_result = json.dumps([], ensure_ascii=False)
        return error_result


@tool
def reverse_geocode_tool(
    latitude: float, longitude: float, language: str = "en"
) -> str:
    """
    Convert latitude and longitude coordinates to geographic location information
    (country, city, state, etc.). This tool performs reverse geocoding to identify
    the location corresponding to GPS coordinates.

    Args:
        latitude: Latitude coordinate (-90 to 90)
        longitude: Longitude coordinate (-180 to 180)
        language: Language for the returned results, default "en" (English), can be "zh" (Chinese)

    Returns:
        str: JSON string containing geographic location information with:
            - country: Country name
            - city: City name
            - state: State/Province name
            - county: County/District name
            - street: Street/Road name (fine-grained information)
            - road: Road name (if available)
            - address: Full address string
            - latitude: Input latitude
            - longitude: Input longitude
            - success: Whether the geocoding was successful (bool)
            - error: Error message if any
    """
    _log_tool_call(
        "reverse_geocode_tool",
        latitude=latitude,
        longitude=longitude,
        language=language,
    )

    try:
        result = reverse_geocode(
            latitude=latitude, longitude=longitude, language=language
        )
        result_str = json.dumps(result, ensure_ascii=False)
        return result_str
    except Exception as e:
        error_result = json.dumps(
            {
                "country": None,
                "city": None,
                "state": None,
                "county": None,
                "street": None,
                "road": None,
                "address": None,
                "latitude": latitude,
                "longitude": longitude,
                "success": False,
                "error": str(e),
            },
            ensure_ascii=False,
        )
        return error_result


@tool
def forward_geocode_tool(
    query: str,
    limit: int = 5,
    language: str = "en",
    country_codes: Optional[str] = None,
) -> str:
    """
    Convert a place name or address into candidate coordinates using OSM Nominatim.
    Useful when you have a city, landmark, street, or fuzzy location string and need
    structured coordinate candidates plus address metadata.

    Args:
        query: Place text to search, e.g. "Meizhou Jiangnan Xinzhong Road" or "Guangzhou".
        limit: Maximum number of candidate results to return, default 5.
        language: Preferred result language, default "en".
        country_codes: Optional comma-separated ISO country codes to narrow results, e.g. "cn,us".

    Returns:
        str: JSON string with candidate locations, coordinates, address details, and success/error fields.
    """
    _log_tool_call(
        "forward_geocode_tool",
        query=query,
        limit=limit,
        language=language,
        country_codes=country_codes,
    )

    try:
        result = forward_geocode(
            query=query,
            limit=limit,
            language=language,
            country_codes=country_codes,
        )
        return json.dumps(result, ensure_ascii=False)
    except Exception as e:
        return json.dumps(
            {
                "query": query,
                "count": 0,
                "results": [],
                "success": False,
                "error": str(e),
            },
            ensure_ascii=False,
        )


@tool
def osm_taginfo_tool(keyword: str, limit: int = 10) -> str:
    """
    Search OSM Taginfo for likely key/value tags related to a concept.
    This is useful before writing Overpass queries when you only know a human phrase
    such as "wind turbine", "military", or "subway station".

    Args:
        keyword: Human-readable keyword to search in Taginfo.
        limit: Maximum number of tag suggestions to return, default 10.

    Returns:
        str: JSON string with suggested OSM keys/values and usage metadata.
    """
    _log_tool_call("osm_taginfo_tool", keyword=keyword, limit=limit)

    try:
        result = search_osm_taginfo(keyword=keyword, limit=limit)
        return json.dumps(result, ensure_ascii=False)
    except Exception as e:
        return json.dumps(
            {
                "keyword": keyword,
                "count": 0,
                "results": [],
                "success": False,
                "error": str(e),
            },
            ensure_ascii=False,
        )


@tool
def overpass_query_tool(overpass_ql: str, timeout: int = 25, limit: int = 50) -> str:
    """
    Run a raw Overpass QL query against OpenStreetMap data and return formatted elements.
    Use this when you already know the exact Overpass syntax you want to execute.

    Args:
        overpass_ql: Full Overpass QL query text.
        timeout: Request timeout in seconds, default 25.
        limit: Maximum number of formatted elements to return, default 50.

    Returns:
        str: JSON string containing matched OSM elements and any error information.
    """
    _log_tool_call(
        "overpass_query_tool",
        overpass_ql=overpass_ql,
        timeout=timeout,
        limit=limit,
    )

    try:
        result = overpass_query(overpass_ql=overpass_ql, timeout=timeout, limit=limit)
        return json.dumps(result, ensure_ascii=False)
    except Exception as e:
        return json.dumps(
            {
                "query": overpass_ql,
                "count": 0,
                "elements": [],
                "success": False,
                "error": str(e),
            },
            ensure_ascii=False,
        )


@tool
def osm_poi_search_tool(
    place_query: str,
    tag_filters: str,
    limit: int = 20,
    language: str = "en",
) -> str:
    """
    Search OSM POIs inside a named area using simple tag filters.
    This behaves like a lightweight WhatIsWhere workflow: first locate the area,
    then pull all matching POIs from OSM in that area's bounding box.

    Args:
        place_query: Place name or area description, e.g. "Guangzhou" or "Meizhou, Guangdong".
        tag_filters: Semicolon-separated OSM tag filters, e.g.
            "amenity=bank;brand=supermarket" or "landuse=military".
        limit: Maximum number of POIs to return, default 20.
        language: Preferred language for the area lookup, default "en".

    Returns:
        str: JSON string containing the resolved area and matching POI features.
    """
    _log_tool_call(
        "osm_poi_search_tool",
        place_query=place_query,
        tag_filters=tag_filters,
        limit=limit,
        language=language,
    )

    try:
        result = search_osm_pois_in_place(
            place_query=place_query,
            tag_filters=tag_filters,
            limit=limit,
            language=language,
        )
        return json.dumps(result, ensure_ascii=False)
    except Exception as e:
        return json.dumps(
            {
                "place_query": place_query,
                "tag_filters": tag_filters,
                "count": 0,
                "features": [],
                "success": False,
                "error": str(e),
            },
            ensure_ascii=False,
        )


@tool
def osm_nearby_search_tool(
    latitude: float,
    longitude: float,
    radius_m: int,
    tag_filters: str,
    limit: int = 20,
) -> str:
    """
    Search OSM features near a coordinate within a specified radius.
    This is useful when you already have GPS coordinates and want nearby stations,
    banks, military landuse, restaurants, or other tagged features.

    Args:
        latitude: Center latitude.
        longitude: Center longitude.
        radius_m: Search radius in meters.
        tag_filters: Semicolon-separated OSM tag filters, e.g. "railway=station".
        limit: Maximum number of features to return, default 20.

    Returns:
        str: JSON string containing nearby OSM features and distances context.
    """
    _log_tool_call(
        "osm_nearby_search_tool",
        latitude=latitude,
        longitude=longitude,
        radius_m=radius_m,
        tag_filters=tag_filters,
        limit=limit,
    )

    try:
        result = search_osm_nearby_features(
            latitude=latitude,
            longitude=longitude,
            radius_m=radius_m,
            tag_filters=tag_filters,
            limit=limit,
        )
        return json.dumps(result, ensure_ascii=False)
    except Exception as e:
        return json.dumps(
            {
                "center": {"latitude": latitude, "longitude": longitude},
                "radius_m": radius_m,
                "tag_filters": tag_filters,
                "count": 0,
                "features": [],
                "success": False,
                "error": str(e),
            },
            ensure_ascii=False,
        )


@tool
def osm_feature_pair_search_tool(
    place_query: str,
    anchor_tag_filters: str,
    nearby_tag_filters: str,
    radius_m: int = 200,
    limit: int = 20,
    language: str = "en",
) -> str:
    """
    Search for pairs of OSM features that occur near each other inside a named area.
    This is useful for puzzles like "which hotels are near a bank" or
    "which metro stations are within 200m of military landuse".

    Args:
        place_query: Area or city to search in.
        anchor_tag_filters: Semicolon-separated filters for the anchor feature set.
        nearby_tag_filters: Semicolon-separated filters for the nearby feature set.
        radius_m: Maximum distance between the two feature sets, default 200 meters.
        limit: Maximum number of closest pairs to return, default 20.
        language: Preferred language for place lookup, default "en".

    Returns:
        str: JSON string containing closest feature pairs sorted by distance.
    """
    _log_tool_call(
        "osm_feature_pair_search_tool",
        place_query=place_query,
        anchor_tag_filters=anchor_tag_filters,
        nearby_tag_filters=nearby_tag_filters,
        radius_m=radius_m,
        limit=limit,
        language=language,
    )

    try:
        result = search_osm_feature_pairs(
            place_query=place_query,
            anchor_tag_filters=anchor_tag_filters,
            nearby_tag_filters=nearby_tag_filters,
            radius_m=radius_m,
            limit=limit,
            language=language,
        )
        return json.dumps(result, ensure_ascii=False)
    except Exception as e:
        return json.dumps(
            {
                "place_query": place_query,
                "anchor_tag_filters": anchor_tag_filters,
                "nearby_tag_filters": nearby_tag_filters,
                "radius_m": radius_m,
                "pair_count": 0,
                "pairs": [],
                "success": False,
                "error": str(e),
            },
            ensure_ascii=False,
        )


@tool
def amap_geocode_tool(address: str, city: Optional[str] = None) -> str:
    """
    Geocode an address using AMap (Gaode) and return structured candidates.

    Args:
        address: Address or place text to geocode.
        city: Optional city constraint to improve precision.

    Returns:
        str: JSON string containing structured geocode results from AMap.
    """
    _log_tool_call("amap_geocode_tool", address=address, city=city)
    try:
        return json.dumps(amap_geocode(address=address, city=city), ensure_ascii=False)
    except Exception as e:
        return json.dumps(
            {
                "provider": "amap",
                "query": address,
                "count": 0,
                "results": [],
                "success": False,
                "error": str(e),
            },
            ensure_ascii=False,
        )


@tool
def amap_place_search_tool(
    query: str,
    city: Optional[str] = None,
    types: Optional[str] = None,
    city_limit: bool = False,
    page: int = 1,
    offset: int = 10,
) -> str:
    """
    Search POIs (Points of Interest) using AMap (Gaode Maps) text search.
    Highly recommended and extremely accurate for looking up storefront names, shops, restaurants, hotels, local landmarks, or addresses. Prefer this over general web search (Baidu) for specific business/POI lookups.

    Args:
        query: Search keywords.
        city: Optional city or region constraint. Omit or set to None/empty
            for a nationwide search when the city is unknown. Do not guess or
            restrict the city before checking nationwide.
        types: Optional AMap type filter string.
        city_limit: Whether to restrict results to the city.
        page: Result page number.
        offset: Result page size.

    Returns:
        str: JSON string containing normalized AMap POI results.
    """
    _log_tool_call(
        "amap_place_search_tool",
        query=query,
        city=city,
        types=types,
        city_limit=city_limit,
        page=page,
        offset=offset,
    )
    try:
        return json.dumps(
            amap_place_text_search(
                query=query,
                city=city,
                types=types,
                city_limit=city_limit,
                page=page,
                offset=offset,
            ),
            ensure_ascii=False,
        )
    except Exception as e:
        return json.dumps(
            {
                "provider": "amap",
                "query": query,
                "count": 0,
                "results": [],
                "success": False,
                "error": str(e),
            },
            ensure_ascii=False,
        )


@tool
def amap_nearby_search_tool(
    latitude: float,
    longitude: float,
    radius_m: int,
    keywords: Optional[str] = None,
    types: Optional[str] = None,
    page: int = 1,
    offset: int = 10,
) -> str:
    """
    Search nearby POIs with AMap around-search.

    Args:
        latitude: Center latitude.
        longitude: Center longitude.
        radius_m: Search radius in meters.
        keywords: Optional search keywords.
        types: Optional AMap type filter string.
        page: Result page number.
        offset: Result page size.

    Returns:
        str: JSON string containing normalized nearby AMap POIs.
    """
    _log_tool_call(
        "amap_nearby_search_tool",
        latitude=latitude,
        longitude=longitude,
        radius_m=radius_m,
        keywords=keywords,
        types=types,
        page=page,
        offset=offset,
    )
    try:
        return json.dumps(
            amap_place_nearby_search(
                latitude=latitude,
                longitude=longitude,
                radius_m=radius_m,
                keywords=keywords,
                types=types,
                page=page,
                offset=offset,
            ),
            ensure_ascii=False,
        )
    except Exception as e:
        return json.dumps(
            {
                "provider": "amap",
                "count": 0,
                "results": [],
                "success": False,
                "error": str(e),
            },
            ensure_ascii=False,
        )


@tool
def baidu_geocode_tool(address: str, city: Optional[str] = None) -> str:
    """
    Geocode an address using Baidu Maps.

    Args:
        address: Address or place text to geocode.
        city: Optional city constraint.

    Returns:
        str: JSON string containing normalized Baidu geocode results.
    """
    _log_tool_call("baidu_geocode_tool", address=address, city=city)
    try:
        return json.dumps(baidu_geocode(address=address, city=city), ensure_ascii=False)
    except Exception as e:
        return json.dumps(
            {
                "provider": "baidu",
                "query": address,
                "count": 0,
                "results": [],
                "success": False,
                "error": str(e),
            },
            ensure_ascii=False,
        )


@tool
def baidu_place_search_tool(
    query: str,
    region: Optional[str] = None,
    page_num: int = 0,
    page_size: int = 10,
    scope: int = 2,
) -> str:
    """
    Search POIs with Baidu Maps text search.

    Args:
        query: Search keywords.
        region: Optional region constraint. Omit or set to None/empty for a
            nationwide search when the region is unknown. Do not guess or
            restrict the region before checking nationwide.
        page_num: Result page number.
        page_size: Result page size.
        scope: Baidu search scope, usually 1 or 2.

    Returns:
        str: JSON string containing normalized Baidu POI results.
    """
    _log_tool_call(
        "baidu_place_search_tool",
        query=query,
        region=region,
        page_num=page_num,
        page_size=page_size,
        scope=scope,
    )
    try:
        return json.dumps(
            baidu_place_text_search(
                query=query,
                region=region,
                page_num=page_num,
                page_size=page_size,
                scope=scope,
            ),
            ensure_ascii=False,
        )
    except Exception as e:
        return json.dumps(
            {
                "provider": "baidu",
                "query": query,
                "count": 0,
                "results": [],
                "success": False,
                "error": str(e),
            },
            ensure_ascii=False,
        )


@tool
def baidu_nearby_search_tool(
    latitude: float,
    longitude: float,
    radius_m: int,
    query: str,
    page_num: int = 0,
    page_size: int = 10,
    scope: int = 2,
) -> str:
    """
    Search nearby POIs with Baidu Maps.

    Args:
        latitude: Center latitude.
        longitude: Center longitude.
        radius_m: Search radius in meters.
        query: Search keywords.
        page_num: Result page number.
        page_size: Result page size.
        scope: Baidu search scope.

    Returns:
        str: JSON string containing normalized nearby Baidu POI results.
    """
    _log_tool_call(
        "baidu_nearby_search_tool",
        latitude=latitude,
        longitude=longitude,
        radius_m=radius_m,
        query=query,
        page_num=page_num,
        page_size=page_size,
        scope=scope,
    )
    try:
        return json.dumps(
            baidu_place_nearby_search(
                latitude=latitude,
                longitude=longitude,
                radius_m=radius_m,
                query=query,
                page_num=page_num,
                page_size=page_size,
                scope=scope,
            ),
            ensure_ascii=False,
        )
    except Exception as e:
        return json.dumps(
            {
                "provider": "baidu",
                "query": query,
                "count": 0,
                "results": [],
                "success": False,
                "error": str(e),
            },
            ensure_ascii=False,
        )


@tool
def google_geocode_tool(address: str, language: str = "en") -> str:
    """
    Geocode an address using Google Maps Platform.

    Args:
        address: Address or place text to geocode.
        language: Preferred result language.

    Returns:
        str: JSON string containing normalized Google geocode results.
    """
    _log_tool_call("google_geocode_tool", address=address, language=language)
    try:
        return json.dumps(
            google_geocode(address=address, language=language), ensure_ascii=False
        )
    except Exception as e:
        return json.dumps(
            {
                "provider": "google",
                "query": address,
                "count": 0,
                "results": [],
                "success": False,
                "error": str(e),
            },
            ensure_ascii=False,
        )


@tool
def google_place_search_tool(
    query: str,
    region: Optional[str] = None,
    language: str = "en",
) -> str:
    """
    Search POIs with Google Places text search.

    Args:
        query: Search keywords.
        region: Optional region text to append for better precision.
        language: Preferred result language.

    Returns:
        str: JSON string containing normalized Google Places results.
    """
    _log_tool_call(
        "google_place_search_tool",
        query=query,
        region=region,
        language=language,
    )
    try:
        return json.dumps(
            google_place_text_search(query=query, region=region, language=language),
            ensure_ascii=False,
        )
    except Exception as e:
        return json.dumps(
            {
                "provider": "google",
                "query": query,
                "count": 0,
                "results": [],
                "success": False,
                "error": str(e),
            },
            ensure_ascii=False,
        )


@tool
def google_nearby_search_tool(
    latitude: float,
    longitude: float,
    radius_m: int,
    keyword: Optional[str] = None,
    language: str = "en",
) -> str:
    """
    Search nearby POIs with Google Places nearby search.

    Args:
        latitude: Center latitude.
        longitude: Center longitude.
        radius_m: Search radius in meters.
        keyword: Optional search keyword.
        language: Preferred result language.

    Returns:
        str: JSON string containing normalized nearby Google Places results.
    """
    _log_tool_call(
        "google_nearby_search_tool",
        latitude=latitude,
        longitude=longitude,
        radius_m=radius_m,
        keyword=keyword,
        language=language,
    )
    try:
        return json.dumps(
            google_place_nearby_search(
                latitude=latitude,
                longitude=longitude,
                radius_m=radius_m,
                keyword=keyword,
                language=language,
            ),
            ensure_ascii=False,
        )
    except Exception as e:
        return json.dumps(
            {
                "provider": "google",
                "count": 0,
                "results": [],
                "success": False,
                "error": str(e),
            },
            ensure_ascii=False,
        )


@tool
def geoclip_location_tool(image_path: str, top_k: int = 3) -> str:
    """
    Use GeoCLIP model to predict the geographic location (GPS coordinates) of an image.
    GeoCLIP is a vision-language model trained to predict locations from images.
    This tool returns top-k most likely GPS coordinates with confidence scores.

    Args:
        image_path: Path to the input image file
        top_k: Number of top predictions to return (default: 3)

    Returns:
        str: JSON string containing GeoCLIP predictions with:
            - predictions: List of predictions, each containing:
                - latitude: Predicted latitude coordinate
                - longitude: Predicted longitude coordinate
                - probability: Confidence score (0.0-1.0)
            - top_k: Number of predictions returned
    """
    _log_tool_call("geoclip_location_tool", image_path=image_path, top_k=top_k)

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file does not exist: {image_path}")

    try:
        if predict_image_location_by_geoclip is None:
            return json.dumps(
                {
                    "predictions": [],
                    "top_k": 0,
                    "error": "geoclip_unavailable",
                    "message": (
                        "GeoCLIP dependency is not available in this environment. "
                        "Install the 'geoclip' package and its requirements, then retry."
                    ),
                },
                ensure_ascii=False,
            )
        gps_list, prob_list = predict_image_location_by_geoclip(image_path, top_k=top_k)

        # Build the normalized result.
        predictions = []
        for (lat, lon), prob in zip(gps_list, prob_list):
            predictions.append({"latitude": lat, "longitude": lon, "probability": prob})

        result = {"predictions": predictions, "top_k": len(predictions)}

        result_str = json.dumps(result, ensure_ascii=False)
        return result_str
    except Exception as e:
        error_result = json.dumps(
            {
                "predictions": [],
                "top_k": 0,
                "error": str(e),
            },
            ensure_ascii=False,
        )
        return error_result


@tool
async def keyword_search_tool(query: str, limits: int = 10) -> str:
    """
    Search images by keyword using Baidu image search and return image URLs.
    This tool does NOT download images, it only returns a list of image URLs that can be used
    directly with image_compare_tool for similarity analysis.

    Args:
        query: Search keyword. Format: "keyword city country" (with spaces between keyword, city, and country).
               Example: "green taxi London United Kingdom" or "Eiffel Tower Paris France".
               The keyword may contain spaces (e.g., "green taxi", "street sign").
               The search tool will automatically remove all spaces for cache lookup.
        limits: Maximum number of image URLs to return (default: 10)

    Returns:
        str: JSON string containing search results with:
            - success: Whether the search was successful (bool)
            - query: The search query used
            - image_urls: List of image URLs (List[str]) - this is the main result
            - error: Error message if any
    """
    _log_tool_call("keyword_search_tool", query=query, limits=limits)

    try:
        image_urls = await search_images_with_imagedl(query, limits=limits)

        if image_urls is None:
            return json.dumps(
                {
                    "success": False,
                    "error": "Failed to get image URLs",
                    "query": query,
                    "image_urls": [],
                },
                ensure_ascii=False,
            )

        # Normalize unexpected provider output to a list.
        if not isinstance(image_urls, list):
            image_urls = []

        result_str = json.dumps(
            {
                "success": True,
                "query": query,
                "image_urls": image_urls,
            },
            ensure_ascii=False,
        )
        return result_str
    except Exception as e:
        error_result = json.dumps(
            {
                "success": False,
                "error": str(e),
                "query": query,
                "image_urls": [],
            },
            ensure_ascii=False,
        )
        return error_result


# @tool
# def yolo_detect_tool(image_path: str) -> str:
#     """
#     Detect objects using YOLO. Input an image path; returns labels, confidence, and bbox list.

#     Args:
#         image_path: Path of the image

#     Returns:
#         str: JSON string containing detection results with label, confidence, and bbox
#     """
#     if not os.path.exists(image_path):
#         raise FileNotFoundError(f"Image file does not exist: {image_path}")

#     try:
#         result = detect_objects_yolo(image_path)
#         return json.dumps(result, ensure_ascii=False)
#     except Exception as e:
#         return json.dumps({"error": str(e)}, ensure_ascii=False)


@tool
def wiki_query_tool(title: str, language: str = "en", api_type: str = "rest") -> str:
    """
    Query Wikipedia for information about a topic using the official Wikipedia API.
    Supports both REST API (default) and Action API. This tool retrieves a summary,
    thumbnail, coordinates (if available), and links for a Wikipedia page.

    Reference: https://www.mediawiki.org/wiki/API:Action_API

    Args:
        title: The title of the Wikipedia page to query (e.g., "Paris", "Eiffel Tower", "Beijing")
        language: Language code for the Wikipedia version, default "en" (English), can be "zh" (Chinese), etc.
        api_type: API type to use, "rest" (default, uses REST API) or "action" (uses Action API)

    Returns:
        str: JSON string containing Wikipedia page information with:
            - title: Page title
            - extract: Page summary/extract text
            - content_urls: URLs to the full page (desktop and mobile)
            - thumbnail: Thumbnail image information (if available)
            - coordinates: Geographic coordinates (if available)
            - success: Whether the query was successful (bool)
            - error: Error message if any
    """
    _log_tool_call("wiki_query_tool", title=title, language=language, api_type=api_type)

    try:
        result = query_wikipedia(title=title, language=language, api_type=api_type)
        result_str = json.dumps(result, ensure_ascii=False)
        return result_str
    except Exception as e:
        error_result = json.dumps(
            {
                "title": title,
                "extract": None,
                "content_urls": {},
                "thumbnail": None,
                "coordinates": None,
                "success": False,
                "error": str(e),
            },
            ensure_ascii=False,
        )
        return error_result


@tool
def validation_score_tool(
    candidate_locations: Union[str, List[dict]],
    slice_analyses: Union[str, List[dict]],
) -> str:
    """
    Calculate validation scores for candidate locations based on geographic analysis and slice analysis results.
    This tool automatically computes final confidence scores using a predefined algorithm that combines
    geo_confidence (40%), slice_avg_score (60%), and support_bonus.

    Args:
        candidate_locations: JSON string or list of candidate location objects, each containing:
            - location: "CityName, CountryName" or dict with city/country
            - geo_confidence: (optional) confidence score 0-1
        slice_analyses: JSON string or list of slice analysis results, each containing:
            - segment_id: slice ID
            - analysis: JSON string or dict with city_scores

    Returns:
        str: JSON string containing validation results with:
            - location: best location
            - confidence: final confidence (0.0-1.0)
            - geo_confidence: geographic confidence
            - slice_avg_score: average slice score
            - support_count: number of supporting slices
            - reasoning: calculation explanation
            - all_candidates: detailed scores for all candidates
    """
    _log_tool_call(
        "validation_score_tool",
        candidate_locations=candidate_locations,
        slice_analyses=slice_analyses,
    )

    try:
        # Parse inputs if they are JSON strings
        if isinstance(candidate_locations, str):
            candidate_locations = json.loads(candidate_locations)
        if isinstance(slice_analyses, str):
            slice_analyses = json.loads(slice_analyses)

        # Call the calculation function
        result = calculate_validation_score(
            candidate_locations=candidate_locations,
            slice_analyses=slice_analyses,
        )

        # Return as JSON string
        result_str = json.dumps(result, ensure_ascii=False)
        return result_str
    except json.JSONDecodeError as e:
        error_msg = f"Invalid JSON format: {str(e)}"
        error_result = json.dumps(
            {
                "error": error_msg,
                "location": "Unknown",
                "confidence": 0.0,
            },
            ensure_ascii=False,
        )
        return error_result
    except Exception as e:
        error_msg = f"Calculation error: {str(e)}"
        error_result = json.dumps(
            {
                "error": error_msg,
                "location": "Unknown",
                "confidence": 0.0,
            },
            ensure_ascii=False,
        )
        return error_result


@tool
def image_enhancement_tool(
    image_path: str, output_path: Optional[str] = None, mode: str = "auto"
) -> str:
    """
    Enhance image quality for small or blurry images to make them clearer.
    This tool can upscale small images, deblur blurry images, enhance contrast/brightness,
    and denoise images. It automatically detects image issues and applies appropriate enhancements.

    Args:
        image_path: Path to the input image file that needs enhancement
        output_path: Optional path to save the enhanced image. Enhanced images are always
                     written under the results directory (SAM_RESULT_PATH/<image_id>/).
                     If not provided, the file is auto-named "{original_name}_enhanced.{extension}"
                     there. If provided but pointing outside the results directory, only its
                     basename is kept and it is relocated under results/<image_id>/.
        mode: Enhancement mode:
            - "auto": Automatically detect and apply all appropriate enhancements (default)
            - "small": Only upscale small images (super-resolution)
            - "blur": Only deblur and sharpen blurry images
            - "full": Apply all enhancement methods (upscale, deblur, contrast, denoise)

    Returns:
        str: JSON string containing enhancement results with:
            - success: Whether the enhancement was successful (bool)
            - original_path: Path to the original image
            - enhanced_path: Path to the enhanced image
            - original_size: Original image size as (width, height)
            - enhanced_size: Enhanced image size as (width, height)
            - enhancements_applied: List of enhancement methods applied
            - error: Error message if enhancement failed
    """
    _log_tool_call(
        "image_enhancement_tool",
        image_path=image_path,
        output_path=output_path,
        mode=mode,
    )

    resolved = resolve_slice_image_path(image_path)
    if not resolved:
        return json.dumps(
            {
                "success": False,
                "error": "image_not_found",
                "input": image_path,
                "message": (
                    "Retry with the exact absolute save_path from a prior tool JSON output "
                    "(same rule as vision_detect_tool)."
                ),
                "enhanced_path": None,
            },
            ensure_ascii=False,
        )

    try:
        result = enhance_image(image_path=resolved, output_path=output_path, mode=mode)
        result_str = json.dumps(result, ensure_ascii=False)
        return result_str
    except Exception as e:
        error_result = json.dumps(
            {
                "success": False,
                "error": str(e),
                "original_path": image_path,
                "enhanced_path": None,
                "original_size": None,
                "enhanced_size": None,
                "enhancements_applied": [],
            },
            ensure_ascii=False,
        )
        return error_result


@tool
def license_plate_tool(
    image_path: str, candidate_countries: Union[str, List[str]] = None
) -> str:
    """
    Analyze license plates in an image and match them against a knowledge base of global license plate formats
    from worldlicenseplates.com. This tool identifies license plate text, formats, and infers possible countries/regions.

    If candidate_countries are provided, the tool will prioritize matching against these countries for more precise analysis.

    Args:
        image_path: Path to the image file containing license plate(s)
        candidate_countries: Optional candidate countries to prioritize matching.
                            Can be a string (comma-separated) or list of country names (e.g., "FRANCE, GERMANY" or ["FRANCE", "GERMANY"]).
                            If provided, the tool will focus analysis on these countries first.

    Returns:
        str: JSON string containing license plate analysis with:
            - has_license_plate: Whether license plate(s) were detected (bool)
            - detected_plates: List of detected license plate texts
            - vision_analysis: Detailed vision model analysis results
            - ocr_text: OCR-extracted text
            - candidate_countries_provided: Whether candidate countries were provided (bool)
            - candidate_countries: List of candidate countries used for analysis
            - country_matches: List of matches for each detected plate, each containing:
                - plate_text: The detected plate text
                - matches: List of country matches with:
                    - country: Country name
                    - score: Match score (0.0-1.0)
                    - reasons: List of match reasons
                    - is_candidate_country: Whether this country was in candidate list
                    - format_patterns: Matching format patterns
                    - color_schemes: Typical color schemes
                    - identification_tips: Tips for identifying this country's plates
            - top_matches: Top 5 most likely countries based on all plates, each with:
                - country: Country name
                - avg_score: Average match score
                - match_count: Number of plates matching this country
                - plates: List of matching plate texts
                - is_candidate_country: Whether this country was in candidate list
                - detailed_reasons: Detailed match reasons
            - analysis_summary: Summary of the analysis results
    """
    _log_tool_call(
        "license_plate_tool",
        image_path=image_path,
        candidate_countries=candidate_countries,
    )
    # Resolve shortened reference names.
    image_path = reference_image_manager.resolve_short_name(image_path)

    if not os.path.exists(image_path):
        return json.dumps({"error": f"Image file does not exist: {image_path}"}, ensure_ascii=False)

    # Normalize candidate-country input.
    candidate_list = None
    if candidate_countries:
        if isinstance(candidate_countries, str):
            # Accept JSON lists and comma-separated strings.
            try:
                candidate_list = json.loads(candidate_countries)
                if not isinstance(candidate_list, list):
                    candidate_list = [candidate_list]
            except Exception:
                # Treat non-JSON strings as comma-separated values.
                candidate_list = [
                    c.strip().upper()
                    for c in candidate_countries.split(",")
                    if c.strip()
                ]
        elif isinstance(candidate_countries, list):
            candidate_list = [
                c.upper() if isinstance(c, str) else str(c).upper()
                for c in candidate_countries
            ]

    try:
        result = analyze_license_plate(image_path, candidate_list)
        result_str = json.dumps(result, ensure_ascii=False)
        return result_str
    except Exception as e:
        error_result = json.dumps(
            {
                "has_license_plate": False,
                "detected_plates": [],
                "vision_analysis": {},
                "ocr_text": "",
                "country_matches": [],
                "top_matches": [],
                "candidate_countries_provided": False,
                "candidate_countries": [],
                "error": str(e),
            },
            ensure_ascii=False,
        )
        return error_result


@tool
def exif_extract_tool(image_path: str) -> str:
    """
    Extract EXIF metadata from an image file, including GPS coordinates,
    camera information, and shooting time. This is useful for geographic
    location analysis when the image contains embedded location data.

    Args:
        image_path: Path to the image file

    Returns:
        str: JSON string containing EXIF information with:
            - GPS: GPS coordinates (latitude, longitude) if available
            - DateTime/DateTimeOriginal: Shooting time
            - Make/Model: Camera information
            - Other EXIF tags
            - has_exif: Boolean indicating if EXIF data exists
            - gps_available: Boolean indicating if GPS coordinates are available
    """
    _log_tool_call("exif_extract_tool", image_path=image_path)

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file does not exist: {image_path}")

    try:
        result = extract_exif_info_func(image_path)
        return result
    except Exception as e:
        error_result = json.dumps(
            {
                "error": str(e),
                "image_path": image_path,
                "has_exif": False,
                "gps_available": False,
            },
            ensure_ascii=False,
        )
        return error_result


_TAVILY_SEARCH_CACHE: "OrderedDict[str, tuple[float, dict]]" = OrderedDict()
_TAVILY_SEARCH_CACHE_LOCK = Lock()
_TAVILY_SEARCH_CACHE_TTL_SEC = float(
    os.environ.get("OSINT_TAVILY_CACHE_TTL_SEC", "180")
)
_TAVILY_SEARCH_CACHE_MAX_ENTRIES = 256


def _tavily_search_cache_key(
    query: str,
    search_depth: str,
    max_results: int,
    include_answer: bool,
    include_domains_list: Optional[List[str]],
    exclude_domains_list: Optional[List[str]],
) -> str:
    q = " ".join((query or "").split()).casefold()
    inc = ",".join(sorted(include_domains_list or []))
    exc = ",".join(sorted(exclude_domains_list or []))
    return f"{q}|{search_depth}|{max_results}|{include_answer}|{inc}|{exc}"


def _tavily_search_cache_get(key: str) -> Optional[dict]:
    now = time.monotonic()
    with _TAVILY_SEARCH_CACHE_LOCK:
        if key not in _TAVILY_SEARCH_CACHE:
            return None
        expires_at, payload = _TAVILY_SEARCH_CACHE[key]
        if expires_at < now:
            del _TAVILY_SEARCH_CACHE[key]
            return None
        _TAVILY_SEARCH_CACHE.move_to_end(key)
        return copy.deepcopy(payload)


def _tavily_search_cache_set(key: str, payload: dict) -> None:
    if not payload.get("success"):
        return
    expires_at = time.monotonic() + _TAVILY_SEARCH_CACHE_TTL_SEC
    with _TAVILY_SEARCH_CACHE_LOCK:
        _TAVILY_SEARCH_CACHE[key] = (expires_at, copy.deepcopy(payload))
        _TAVILY_SEARCH_CACHE.move_to_end(key)
        while len(_TAVILY_SEARCH_CACHE) > _TAVILY_SEARCH_CACHE_MAX_ENTRIES:
            _TAVILY_SEARCH_CACHE.popitem(last=False)


_BAIDU_SEARCH_CACHE_FILE = None
_BAIDU_SEARCH_CACHE_LOCK = Lock()


def _get_baidu_cache_filepath() -> pathlib.Path:
    workspace_root = pathlib.Path(__file__).parents[2]
    return workspace_root / ".baidu_cache.json"


def _load_baidu_cache() -> dict:
    global _BAIDU_SEARCH_CACHE_FILE
    if _BAIDU_SEARCH_CACHE_FILE is not None:
        return _BAIDU_SEARCH_CACHE_FILE
    cache_path = _get_baidu_cache_filepath()
    if cache_path.exists():
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                _BAIDU_SEARCH_CACHE_FILE = json.load(f)
                return _BAIDU_SEARCH_CACHE_FILE
        except Exception as e:
            logger.warning(f"Failed to read Baidu cache file {cache_path}: {e}")
    _BAIDU_SEARCH_CACHE_FILE = {}
    return _BAIDU_SEARCH_CACHE_FILE


def _save_baidu_cache(cache_data: dict):
    global _BAIDU_SEARCH_CACHE_FILE
    _BAIDU_SEARCH_CACHE_FILE = cache_data
    cache_path = _get_baidu_cache_filepath()
    try:
        temp_path = cache_path.with_suffix(".tmp")
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(cache_data, f, ensure_ascii=False, indent=2)
        if temp_path.exists():
            if cache_path.exists():
                cache_path.unlink()
            temp_path.rename(cache_path)
    except Exception as e:
        logger.warning(f"Failed to write Baidu cache file {cache_path}: {e}")


def _baidu_search_cache_key(
    query: str,
    max_results: int,
) -> str:
    q = " ".join((query or "").split()).casefold()
    return f"{q}|{max_results}"


def _baidu_search_cache_get(key: str) -> Optional[dict]:
    with _BAIDU_SEARCH_CACHE_LOCK:
        cache = _load_baidu_cache()
        if key not in cache:
            return None
        return copy.deepcopy(cache[key])


def _baidu_search_cache_set(key: str, payload: dict) -> None:
    if not payload.get("success"):
        return
    with _BAIDU_SEARCH_CACHE_LOCK:
        cache = _load_baidu_cache()
        cache[key] = copy.deepcopy(payload)
        # Persist a copy of the current cache state.
        _save_baidu_cache(copy.deepcopy(cache))


@tool
def tavily_search_tool(
    query: str,
    search_depth: str = "basic",
    max_results: int = 5,
    include_answer: bool = True,
    include_domains: Optional[str] = None,
    exclude_domains: Optional[str] = None,
    expand_query: bool = False,
    expansion_limit: int = 3,
) -> str:
    """
    Search the web using Tavily API, a search engine designed for AI applications.
    Tavily provides real-time, highly relevant search results with AI-generated answer summaries.
    This tool is useful for finding current information, facts, and context about locations,
    landmarks, events, or any topic that may help with geographic analysis.

    Optional query expansion: If expand_query is True, this tool will rewrite the search keyword
    into multiple synonyms/variations using LLM and run search for all in parallel, returning
    consolidated and deduplicated results.

    Args:
        query: Search query string (e.g., "Eiffel Tower location", "Tokyo landmarks", "Swiss architecture style")
        search_depth: Search depth, "basic" (fast) or "advanced" (deep search), default "basic"
        max_results: Maximum number of results to return, default 5
        include_answer: Whether to include AI-generated answer summary, default True
        include_domains: Comma-separated list of domains to include (e.g., "wikipedia.org,github.com")
        exclude_domains: Comma-separated list of domains to exclude (e.g., "twitter.com,facebook.com")
        expand_query: Whether to rewrite/expand the search query using LLM for broader results, default False
        expansion_limit: Maximum number of search queries to generate when expand_query is True, default 3

    Returns:
        str: JSON string containing search results with:
            - query: The search query used
            - answer: AI-generated answer summary (if include_answer=True)
            - results: List of search results, each containing:
                - title: Result title
                - url: Result URL
                - content: Content summary
                - score: Relevance score
            - success: Whether the search was successful (bool)
            - error: Error message if any
            - expanded_queries: List of generated search queries (if expand_query is True)
    """
    _log_tool_call(
        "tavily_search_tool",
        query=query,
        search_depth=search_depth,
        max_results=max_results,
        include_answer=include_answer,
        expand_query=expand_query,
        expansion_limit=expansion_limit,
    )

    try:
        # Parse optional domain lists.
        include_domains_list = None
        exclude_domains_list = None
        if include_domains:
            include_domains_list = [
                d.strip() for d in include_domains.split(",") if d.strip()
            ]
        if exclude_domains:
            exclude_domains_list = [
                d.strip() for d in exclude_domains.split(",") if d.strip()
            ]

        # Include expansion settings in the cache key.
        cache_key = _tavily_search_cache_key(
            query,
            search_depth,
            max_results,
            include_answer,
            include_domains_list,
            exclude_domains_list,
        )
        if expand_query:
            cache_key = f"{cache_key}|expanded|{expansion_limit}"

        cached = _tavily_search_cache_get(cache_key)
        if cached is not None:
            cached["duplicate_call_suppressed"] = True
            cached["duplicate_call_hint"] = (
                "This query matches a recent successful Tavily search in-process; "
                "do not call tavily_search_tool again with the same query - use these "
                "results and continue to your final JSON output."
            )
            logger.warning(
                "[tavily_search_tool] duplicate query suppressed (no Tavily API call): %s",
                query[:120] + ("..." if len(query) > 120 else ""),
            )
            return json.dumps(cached, ensure_ascii=False)

        # Use the normal Tavily path when expansion is disabled.
        if not expand_query:
            result = search_with_tavily(
                query=query,
                search_depth=search_depth,
                max_results=max_results,
                include_answer=include_answer,
                include_domains=include_domains_list,
                exclude_domains=exclude_domains_list,
                include_raw_content=False,
            )
            _tavily_search_cache_set(cache_key, result)
            result_str = json.dumps(result, ensure_ascii=False)
            return result_str

        # Expanded-query path.
        # 1. Generate expanded queries with the configured language model.
        from osint_agents.utils.models import langchain_llm
        expanded_queries = expand_query_with_llm(query, limit=expansion_limit, llm=langchain_llm)
        logger.info(f"[tavily_search_tool] Expanded query '{query}' to: {expanded_queries}")

        if len(expanded_queries) <= 1:
            result = search_with_tavily(
                query=query,
                search_depth=search_depth,
                max_results=max_results,
                include_answer=include_answer,
                include_domains=include_domains_list,
                exclude_domains=exclude_domains_list,
                include_raw_content=False,
            )
            _tavily_search_cache_set(cache_key, result)
            result_str = json.dumps(result, ensure_ascii=False)
            return result_str

        # 2. Reuse cached subqueries and collect the remaining requests.
        sub_results = {}
        queries_to_search = []

        for q in expanded_queries:
            sub_cache_key = _tavily_search_cache_key(
                q,
                search_depth,
                max_results,
                include_answer,
                include_domains_list,
                exclude_domains_list,
            )
            sub_cached = _tavily_search_cache_get(sub_cache_key)
            if sub_cached is not None:
                sub_results[q] = sub_cached
            else:
                queries_to_search.append((q, sub_cache_key))

        # 3. Fetch uncached subqueries in parallel.
        if queries_to_search:
            from concurrent.futures import ThreadPoolExecutor
            logger.info(f"[tavily_search_tool] Fetching {len(queries_to_search)} queries from Tavily API in parallel")

            with ThreadPoolExecutor(max_workers=len(queries_to_search)) as executor:
                futures = {
                    executor.submit(
                        search_with_tavily,
                        q,
                        search_depth,
                        max_results,
                        include_answer,
                        include_domains_list,
                        exclude_domains_list,
                        False,  # include_raw_content
                    ): (q, sub_key)
                    for q, sub_key in queries_to_search
                }
                for future in futures:
                    q, sub_key = futures[future]
                    try:
                        res = future.result()
                        sub_results[q] = res
                        # Cache each successful subquery.
                        if res.get("success"):
                            _tavily_search_cache_set(sub_key, res)
                    except Exception as e:
                        logger.error(f"Error in parallel search for sub-query '{q}': {e}")
                        sub_results[q] = {
                            "query": q,
                            "answer": None,
                            "results": [],
                            "success": False,
                            "error": str(e),
                        }

        # 4. Merge and deduplicate results.
        combined_results = []
        seen_urls = set()
        answers = []
        errors = []
        success = False

        for q in expanded_queries:
            res = sub_results.get(q, {})
            if res.get("success"):
                success = True
            if res.get("error"):
                errors.append(f"{q}: {res['error']}")
            if res.get("answer"):
                answers.append(f"[{q}] {res['answer']}")

            # Merge result items by normalized URL.
            for item in res.get("results", []):
                url = item.get("url")
                if not url:
                    continue
                norm_url = url.rstrip("/")
                if norm_url not in seen_urls:
                    seen_urls.add(norm_url)
                    combined_results.append(item)

        # Sort by relevance and apply the result limit.
        combined_results.sort(key=lambda x: x.get("score", 0.0), reverse=True)
        combined_results = combined_results[:max_results]

        merged_answer = "\n\n".join(answers) if answers else None

        combined_result = {
            "query": query,
            "expanded_queries": expanded_queries,
            "answer": merged_answer,
            "results": combined_results,
            "success": success,
            "error": "; ".join(errors) if errors else None,
        }

        # Cache the merged result for the main query.
        _tavily_search_cache_set(cache_key, combined_result)

        result_str = json.dumps(combined_result, ensure_ascii=False)
        return result_str

    except Exception as e:
        error_result = json.dumps(
            {
                "query": query,
                "answer": None,
                "results": [],
                "success": False,
                "error": str(e),
            },
            ensure_ascii=False,
        )
        return error_result


@tool
def baidu_search_tool(
    query: str,
    max_results: int = 5,
    search_depth: str = "basic",
) -> str:
    """
    Search the web using Baidu search engine (via python-baidusearch).
    Useful for finding web pages, local information, landmarks, or context.

    Args:
        query: Search query string, such as "Beijing landmark" or
            "West Lake history"
        max_results: Maximum number of results to return, default 5
        search_depth: Accepted search-depth label ("basic" or "advanced").
            The Baidu backend currently uses the same request path for both.

    Returns:
        str: JSON string containing search results with:
            - query: The search query used
            - results: List of search results, each containing:
                - title: Result title
                - url: Result URL
                - content: Content snippet/abstract
            - success: Whether the search was successful (bool)
            - error: Error message if any

    Identical queries within a short TTL reuse the last successful Baidu response to avoid agent retry loops.
    """
    _log_tool_call(
        "baidu_search_tool",
        query=query,
        max_results=max_results,
        search_depth=search_depth,
    )

    try:
        cache_key = _baidu_search_cache_key(query, max_results)
        cached = _baidu_search_cache_get(cache_key)
        if cached is not None:
            cached["duplicate_call_suppressed"] = True
            cached["duplicate_call_hint"] = (
                "This query matches a recent successful Baidu search in-process; "
                "do not call baidu_search_tool again with the same query - use these "
                "results and continue to your final JSON output."
            )
            logger.warning(
                "[baidu_search_tool] duplicate query suppressed (no Baidu API call): %s",
                query[:120] + ("..." if len(query) > 120 else ""),
            )
            return json.dumps(cached, ensure_ascii=False)

        result = search_with_baidu(
            query=query,
            max_results=max_results,
        )
        _baidu_search_cache_set(cache_key, result)
        result_str = json.dumps(result, ensure_ascii=False)
        return result_str
    except Exception as e:
        error_result = json.dumps(
            {
                "query": query,
                "results": [],
                "success": False,
                "error": str(e),
            },
            ensure_ascii=False,
        )
        return error_result


# Export the default shared tool set.
LANGCHAIN_TOOLS = [
    geo_reasoning_tool,
    sam_segment_tool,
    sam_pointprompt_joint_tool,
    vl_slice_proposal_tool,
    vl_slice_crop_tool,
    ocr_extract_tool,
    vision_detect_tool,
    extract_location_tool,
    forward_geocode_tool,
    reverse_geocode_tool,
    osm_taginfo_tool,
    overpass_query_tool,
    osm_poi_search_tool,
    osm_nearby_search_tool,
    osm_feature_pair_search_tool,
    amap_geocode_tool,
    amap_place_search_tool,
    amap_nearby_search_tool,
    baidu_geocode_tool,
    baidu_place_search_tool,
    baidu_nearby_search_tool,
    google_geocode_tool,
    google_place_search_tool,
    google_nearby_search_tool,
    wiki_query_tool,
    license_plate_tool,
    image_enhancement_tool,
    exif_extract_tool,
    tavily_search_tool,
    baidu_search_tool,
    read_skill_tool,
    validation_score_tool,
]
