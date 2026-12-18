# image_processing/segmenter.py
import hashlib
import json
import os
import random
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image as PILImage
from osint_agents.tools.vision_tools import vision_label_detection_func
from osint_agents.tools.image_enhancement_tool import enhance_image
from osint_agents.utils.json_utils import extract_json_from_text
from osint_agents.utils.model_lock import ModelLockTimeoutError, acquired_with_timeout

# SAM imports
from segment_anything import (
    sam_model_registry,
    SamAutomaticMaskGenerator,
    SamPredictor,
)

from dotenv import load_dotenv

load_dotenv()

models_dir = os.getenv("TORCH_HOME") or "."

# --- SAM Configuration ---
default_checkpoint = os.path.join(models_dir, "sam_vit_b_01ec64.pth")
CHECKPOINT_PATH = os.getenv("SAM_CHECKPOINT_PATH", default_checkpoint)
SAM_RESULT_PATH = os.getenv("SAM_RESULT_PATH", "./results/image_caches")
MODEL_TYPE = "vit_b"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Keep the model loaded in memory at the module level for efficiency
_sam_model = None
_sam_predictor: SamPredictor | None = None
sam_lock = Lock()
_SAM_LOCK_TIMEOUT = float(os.getenv("SAM_LOCK_TIMEOUT", "120"))


def _load_sam_model():
    """Loads the SAM model into memory if it hasn't been loaded yet."""
    global _sam_model
    if _sam_model is None:
        from osint_agents.utils.cuda_load_lock import cuda_load_lock
        with cuda_load_lock():
            if _sam_model is not None:
                return
            try:
                print(f"Loading SAM model '{MODEL_TYPE}' from '{CHECKPOINT_PATH}'...")
                _sam_model = sam_model_registry[MODEL_TYPE](checkpoint=CHECKPOINT_PATH).to(
                    device=DEVICE
                )
                print(f"SAM model loaded successfully on {DEVICE}.")
            except Exception as e:
                import traceback

                print(f"[DEBUG] Error loading SAM model: {e}")
                print(f"[DEBUG] Traceback: {traceback.format_exc()}")
                _sam_model = None




def _get_sam_predictor() -> SamPredictor | None:
    """Get (and lazily initialize) a module-level SamPredictor instance."""
    global _sam_predictor
    if _sam_model is None:
        _load_sam_model()
    if _sam_model is None:
        return None
    if _sam_predictor is None:
        try:
            _sam_predictor = SamPredictor(_sam_model)
        except Exception as e:
            print(f"[DEBUG] Error initializing SAM predictor: {e}")
            _sam_predictor = None
    return _sam_predictor


def render_full_segment_map(image_path, masks, alpha=0.5):
    """Render full segment map helper."""
    base_img = PILImage.open(image_path).convert("RGB")
    w, h = base_img.size

    seg_map = PILImage.new("RGBA", (w, h), (0, 0, 0, 0))

    for m in masks:
        seg = m["segmentation"]

        color = [random.randint(0, 255) for _ in range(3)]
        color.append(int(255 * alpha))

        mask_layer = PILImage.new("RGBA", (w, h), tuple(color))
        mask_bool = seg.astype(np.uint8) * 255
        mask_pil = PILImage.fromarray(mask_bool, mode="L")

        seg_map.paste(mask_layer, (0, 0), mask_pil)

    final = PILImage.alpha_composite(base_img.convert("RGBA"), seg_map)
    return final


def render_cutout_from_mask(image_path: str, mask: np.ndarray) -> PILImage:
    """
    Create an RGBA cutout from a full-image boolean mask.
    Background is transparent; foreground keeps original RGB.
    """
    base_img = PILImage.open(image_path).convert("RGB")
    base_np = np.array(base_img)
    rgba = np.zeros((base_np.shape[0], base_np.shape[1], 4), dtype=np.uint8)
    rgba[..., :3][mask] = base_np[mask]
    rgba[..., 3] = mask.astype(np.uint8) * 255
    return PILImage.fromarray(rgba, "RGBA")


def _infer_raw_segment_path(save_path: str) -> str:
    """
    If save_path is "*_enhanced.png", prefer the raw "*.png" if it exists.
    """
    p = Path(save_path)
    if p.stem.endswith("_enhanced"):
        raw_stem = p.stem[: -len("_enhanced")]
        raw_path = p.with_name(f"{raw_stem}{p.suffix}")
        if raw_path.exists():
            return str(raw_path)
    return save_path


def _pick_positive_point_from_segment_rgba(
    seg_rgba_path: str, bbox: List[int]
) -> Tuple[int, int]:
    """
    Pick a robust positive point (x,y in full-image coordinates) from an RGBA segment PNG.
    Uses the alpha channel to find pixels belonging to the object.
    """
    x1, y1, x2, y2 = [int(v) for v in bbox]
    try:
        rgba = PILImage.open(seg_rgba_path).convert("RGBA")
        alpha = rgba.split()[-1]
        a = np.array(alpha)
        ys, xs = (a > 0).nonzero()
        if len(xs) == 0:
            return (x1 + x2) // 2, (y1 + y2) // 2
        mx = int(np.median(xs))
        my = int(np.median(ys))
        return x1 + mx, y1 + my
    except Exception:
        return (x1 + x2) // 2, (y1 + y2) // 2


def _rgba_crop_to_full_mask(
    base_size_wh: Tuple[int, int], bbox: List[int], rgba_path: str
) -> np.ndarray:
    """
    Convert returned RGBA crop (alpha>0) + bbox back to a full-image boolean mask.
    """
    w, h = base_size_wh
    x1, y1, x2, y2 = [int(v) for v in bbox]
    rgba = PILImage.open(rgba_path).convert("RGBA")
    alpha = rgba.split()[-1]
    crop_mask = np.array(alpha) > 0

    full_mask = np.zeros((h, w), dtype=bool)
    crop_h, crop_w = crop_mask.shape[:2]
    target_h = max(0, y2 - y1)
    target_w = max(0, x2 - x1)
    use_h = min(crop_h, target_h)
    use_w = min(crop_w, target_w)
    if use_h == 0 or use_w == 0:
        return full_mask
    full_mask[y1 : y1 + use_h, x1 : x1 + use_w] = crop_mask[:use_h, :use_w]
    return full_mask


def crop_slices_from_bboxes(
    image_path: str,
    slices: List[Dict[str, Any]],
    image_id: Optional[str] = None,
    output_dir: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Crop slices from the original image using LLM-proposed bboxes.
    Returns the same slice format: {id, bbox, save_path, keyword}.
    """
    if image_id is None:
        image_id = os.path.splitext(os.path.basename(image_path))[0]
    if output_dir is None:
        output_dir = os.path.join(SAM_RESULT_PATH, image_id, "vl_slices")
    os.makedirs(output_dir, exist_ok=True)

    base_img = PILImage.open(image_path).convert("RGB")
    w, h = base_img.size

    results: List[Dict[str, Any]] = []
    for idx, s in enumerate(slices):
        bbox = s.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = [int(v) for v in bbox]
        # Clamp to image bounds
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(1, min(x2, w))
        y2 = max(1, min(y2, h))
        if x2 <= x1 or y2 <= y1:
            continue

        crop = base_img.crop((x1, y1, x2, y2))
        slice_id = s.get("id") or f"vl_{idx}"
        keyword = s.get("keyword") or s.get("description") or "vl_slice"
        save_path = os.path.join(output_dir, f"{slice_id}.png")
        crop.save(save_path)

        results.append(
            {
                "id": slice_id,
                "bbox": [x1, y1, x2, y2],
                "save_path": save_path,
                "keyword": keyword,
            }
        )

    return results


def segment_image_point_prompt_joint(
    image_path: str,
    segments: List[Dict[str, Any]],
    segment_ids: Optional[List[str]] = None,
    use_box: bool = True,
    multimask_output: bool = False,
    image_id: str | None = None,
    output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Use multiple point prompts (derived from existing SAM segments) to produce a joint segment.
    Returns metadata and a cutout path for the new joint region.
    """
    from osint_agents.utils.inference_client import is_rpc_enabled, rpc_call
    if is_rpc_enabled():
        return rpc_call("/segment_point_prompt", {
            "image_path": os.path.abspath(image_path),
            "segments": segments,
            "segment_ids": segment_ids,
            "use_box": use_box,
            "multimask_output": multimask_output,
            "image_id": image_id,
            "output_dir": output_dir,
        })
    if image_id is None:
        image_id = os.path.splitext(os.path.basename(image_path))[0]

    if output_dir is None:
        output_dir = os.path.join(SAM_RESULT_PATH, image_id, "point_prompt_joint")
    os.makedirs(output_dir, exist_ok=True)

    seg_by_id: Dict[str, Dict[str, Any]] = {}
    for s in segments:
        sid = s.get("id")
        if sid:
            seg_by_id[str(sid)] = s

    chosen = (
        [seg_by_id[sid] for sid in segment_ids if sid in seg_by_id]
        if segment_ids
        else segments
    )
    if not chosen:
        return {
            "success": False,
            "error": "No segments matched the provided ids.",
            "joint_cutout_path": None,
        }

    base_img = PILImage.open(image_path).convert("RGB")
    base_w, base_h = base_img.size

    point_list: List[Tuple[int, int]] = []
    union_box: Optional[List[int]] = None
    used_ids: List[str] = []

    for s in chosen:
        sid = str(s.get("id"))
        bbox = s.get("bbox")
        save_path = s.get("save_path")
        if not bbox or len(bbox) != 4 or not save_path:
            continue

        seg_rgba_path = _infer_raw_segment_path(str(save_path))
        if not os.path.exists(seg_rgba_path):
            seg_rgba_path = str(save_path)

        px, py = _pick_positive_point_from_segment_rgba(seg_rgba_path, bbox)
        point_list.append((px, py))
        used_ids.append(sid)

        if union_box is None:
            union_box = [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])]
        else:
            union_box[0] = min(union_box[0], int(bbox[0]))
            union_box[1] = min(union_box[1], int(bbox[1]))
            union_box[2] = max(union_box[2], int(bbox[2]))
            union_box[3] = max(union_box[3], int(bbox[3]))

    if not point_list:
        return {
            "success": False,
            "error": "No valid points extracted from segments.",
            "joint_cutout_path": None,
        }

    point_coords = np.array(point_list, dtype=np.float32)
    point_labels = np.ones((len(point_list),), dtype=np.int32)
    box = union_box if use_box else None

    results = segment_image_point_prompt(
        image_path=image_path,
        point_coords=point_coords,
        point_labels=point_labels,
        box=box,
        multimask_output=multimask_output,
        image_id=image_id,
        save_full_map=False,
    )
    if not results:
        return {
            "success": False,
            "error": "No masks returned from point prompt.",
            "joint_cutout_path": None,
        }

    best = max(results, key=lambda r: int(r.get("area", 0)))
    out_bbox = best.get("bbox")
    out_rgba_path = best.get("save_path")
    if not out_bbox or not out_rgba_path or not os.path.exists(out_rgba_path):
        return {
            "success": False,
            "error": "Invalid point prompt output.",
            "joint_cutout_path": None,
        }

    union_mask = _rgba_crop_to_full_mask((base_w, base_h), out_bbox, out_rgba_path)
    if union_mask.sum() == 0:
        return {
            "success": False,
            "error": "Joint mask is empty.",
            "joint_cutout_path": None,
        }

    ids_tag = "_".join(segment_ids) if segment_ids else "all"
    cutout = render_cutout_from_mask(image_path, union_mask)
    joint_cutout_path = os.path.join(
        output_dir, f"{image_id}_joint_{ids_tag}_cutout.png"
    )
    cutout.save(joint_cutout_path)

    return {
        "success": True,
        "image_id": image_id,
        "image_path": image_path,
        "used_ids": used_ids,
        "use_box": use_box,
        "multimask_output": bool(multimask_output),
        "joint_cutout_path": joint_cutout_path,
    }


def calculate_laplacian_variance(image_path: str) -> float:
    """Calculate laplacian variance helper."""
    try:
        image = cv2.imread(image_path)
        if image is None:
            return 0.0

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        laplacian = cv2.Laplacian(gray, cv2.CV_64F)

        variance = laplacian.var()

        return float(variance)
    except Exception as e:
        print(f"[SAM TOOL] Error calculating Laplacian variance: {e}")
        return 0.0


def _segmentation_cache_filename(vision_geo_filtered: bool) -> str:
    """Separate caches: VL geo-filter vs all SAM masks (different segment counts)."""
    return (
        "segmentation_results_filtered.json"
        if vision_geo_filtered
        else "segmentation_results_full.json"
    )


def _read_segmentation_cache(
    save_dir: str, vision_geo_filtered: bool = False
) -> Optional[List[Dict[str, Any]]]:
    primary = os.path.join(save_dir, _segmentation_cache_filename(vision_geo_filtered))
    legacy = os.path.join(save_dir, "segmentation_results.json")
    # Prefer mode-specific file; fall back to legacy segmentation_results.json (old installs).
    for json_path in (primary, legacy):
        if not (os.path.isdir(save_dir) and os.path.isfile(json_path)):
            continue
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                json_data = json.load(f)
                return json_data.get("segments", [])
        except Exception as e:
            print(f"[SAM TOOL] Error reading cached results: {e}, will reprocess")
    return None


def _write_segmentation_cache(
    save_dir: str,
    image_id: str,
    image_path: str,
    results: List[Dict[str, Any]],
    *,
    vision_geo_filtered: bool = False,
) -> None:
    json_path = os.path.join(save_dir, _segmentation_cache_filename(vision_geo_filtered))
    json_output = {
        "image_id": image_id,
        "image_path": image_path,
        "total_segments": len(results),
        "vision_geo_filtered": vision_geo_filtered,
        "segments": results,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_output, f, ensure_ascii=False, indent=2)
    print(f"[SAM TOOL] Segmentation results saved to {json_path}")


def _prepare_auto_segmentation(
    image_path: str,
    image_id: Optional[str],
    points_per_side: int,
    pred_iou_thresh: float,
    stability_score_thresh: float,
    min_mask_region_area: int,
    vision_geo_filtered: bool = False,
) -> Tuple[str, str, Optional[List[Dict[str, Any]]], np.ndarray, str]:
    if _sam_model is None:
        _load_sam_model()
    if _sam_model is None:
        print("[DEBUG] Error: SAM model not loaded.")
        return "", "", [], np.array([]), image_path

    if image_id is None:
        image_id = os.path.splitext(os.path.basename(image_path))[0]

    save_dir = os.path.join(SAM_RESULT_PATH, image_id)
    cached = _read_segmentation_cache(save_dir, vision_geo_filtered=vision_geo_filtered)
    if cached is not None and len(cached) > 0:
        return image_id, save_dir, cached, np.array([]), image_path

    os.makedirs(save_dir, exist_ok=True)
    image_cv = cv2.imread(image_path)
    if image_cv is None:
        print(f"[DEBUG] Error: Could not load image from {image_path}")
        return image_id, save_dir, [], np.array([]), image_path

    image_rgb = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)

    # ---- Memory safety on CPU / large images ----
    # SAM automatic mask generation can explode memory when original_size is huge,
    # especially on CPU (F.interpolate to original_size). To make the pipeline stable,
    # we optionally downscale the input for SAM and slicing.
    max_side_env = os.getenv("SAM_MAX_IMAGE_SIDE", "").strip()
    max_side_default = 1024 if DEVICE == "cpu" else 2048
    max_side = (
        int(max_side_env) if max_side_env.isdigit() else int(max_side_default)
    )
    h0, w0 = image_rgb.shape[:2]
    used_image_path = image_path
    if max_side > 0 and max(h0, w0) > max_side:
        scale = float(max_side) / float(max(h0, w0))
        new_w = max(1, int(round(w0 * scale)))
        new_h = max(1, int(round(h0 * scale)))
        try:
            image_rgb = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
            used_image_path = os.path.join(save_dir, f"{image_id}_sam_input_resized.png")
            PILImage.fromarray(image_rgb).save(used_image_path)
            print(
                f"[SAM TOOL] Downscaled image for SAM: {w0}x{h0} -> {new_w}x{new_h} (SAM_MAX_IMAGE_SIDE={max_side})"
            )
        except Exception as e:
            # If resize fails, proceed with original image_rgb (may OOM).
            print(f"[SAM TOOL] Downscale failed, proceeding original: {e}")
            used_image_path = image_path

    # Reduce points_per_side automatically on CPU to further cap memory.
    if DEVICE == "cpu":
        pps_env = os.getenv("SAM_POINTS_PER_SIDE_CPU", "").strip()
        if pps_env.isdigit():
            points_per_side = int(pps_env)
        else:
            points_per_side = min(int(points_per_side), 16)
    mask_generator = SamAutomaticMaskGenerator(
        model=_sam_model,
        points_per_side=points_per_side,
        pred_iou_thresh=pred_iou_thresh,
        stability_score_thresh=stability_score_thresh,
        min_mask_region_area=min_mask_region_area,
    )
    try:
        with acquired_with_timeout(sam_lock, _SAM_LOCK_TIMEOUT, f"sam/{image_id}"):
            masks = mask_generator.generate(image_rgb)
    except ModelLockTimeoutError as e:
        print(f"[DEBUG] SAM lock timeout for {image_id}: {e}")
        return image_id, save_dir, [], np.array([]), used_image_path
    sorted_masks = sorted(masks, key=lambda m: m["area"], reverse=True)
    return image_id, save_dir, None, sorted_masks, used_image_path


def _auto_segment_iterate(
    image_path: str,
    save_dir: str,
    sorted_masks: List[Dict[str, Any]],
    with_vision: bool,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for idx, mask_ann in enumerate(sorted_masks):
        if (idx + 1) % 10 == 0 or (idx + 1) == len(sorted_masks):
            print(f"[DEBUG] Progress: Processing mask {idx + 1}/{len(sorted_masks)}...")
        bbox = mask_ann["bbox"]
        mask = mask_ann["segmentation"]
        area = mask_ann["area"]
        min_area_threshold = 2000

        x, y, w, h = bbox
        x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)
        roi_full = render_cutout_from_mask(image_path, mask)
        roi_image = roi_full.crop((x1, y1, x2, y2))
        save_path = os.path.join(save_dir, f"seg_{idx}.png")
        roi_image.save(save_path)
        bbox = [x1, y1, x2, y2]

        try:
            BLUR_THRESHOLD = 100.0
            laplacian_variance = calculate_laplacian_variance(save_path)
            is_blurry = laplacian_variance < BLUR_THRESHOLD

            enhanced_path = save_path
            if is_blurry:
                try:
                    enhancement_result = enhance_image(save_path, mode="auto")
                    if enhancement_result.get(
                        "success", False
                    ) and enhancement_result.get("enhanced_path"):
                        enhanced_path = enhancement_result["enhanced_path"]
                except Exception as enhance_error:
                    print(
                        f"[SAM TOOL] Enhancement error for segment {idx}: {enhance_error}, using original image"
                    )
                    enhanced_path = save_path

            final_path = enhanced_path if enhanced_path != save_path else save_path

            if with_vision:
                keyword_response = vision_label_detection_func(enhanced_path)
                if keyword_response and isinstance(keyword_response, str):
                    try:
                        json_str = extract_json_from_text(keyword_response)
                        if json_str:
                            keyword_data = json.loads(json_str)
                        else:
                            keyword_data = json.loads(keyword_response)

                        keyword = keyword_data.get("keyword", "")
                        geo_relevant_raw = keyword_data.get("geo_relevant", False)

                        if isinstance(geo_relevant_raw, bool):
                            geo_relevant = geo_relevant_raw
                        elif isinstance(geo_relevant_raw, str):
                            geo_relevant = geo_relevant_raw.lower() in (
                                "true",
                                "1",
                                "yes",
                            )
                        else:
                            geo_relevant = bool(geo_relevant_raw)

                        if geo_relevant:
                            results.append(
                                {
                                    "id": f"seg_{idx}",
                                    "bbox": bbox,
                                    "save_path": final_path,
                                    "keyword": keyword,
                                }
                            )
                            print(
                                f"[SAM TOOL] Segment {idx} is geo-relevant: {keyword}"
                            )
                    except json.JSONDecodeError as json_error:
                        print(
                            f"[SAM TOOL] Failed to parse vision response for segment {idx}: {json_error}"
                        )
                    except Exception as parse_error:
                        print(
                            f"[SAM TOOL] Error processing vision response for segment {idx}: {parse_error}"
                        )
                elif keyword_response:
                    print(
                        f"[SAM TOOL] Unexpected vision response type for segment {idx}: {type(keyword_response)}"
                    )
            else:
                results.append(
                    {
                        "id": f"seg_{idx}",
                        "bbox": bbox,
                        "save_path": final_path,
                        "keyword": "",
                        "raw_save_path": save_path,
                        "enhanced_path": (
                            enhanced_path if enhanced_path != save_path else None
                        ),
                    }
                )
        except Exception as e:
            print(f"[DEBUG] Error: {e}")
            continue

    return results


def segment_image_auto_json(
    image_path: str, image_id: str = None, **kwargs: Any
) -> list[dict]:
    from osint_agents.utils.inference_client import is_rpc_enabled, rpc_call
    if is_rpc_enabled():
        return rpc_call("/segment_auto", {
            "image_path": os.path.abspath(image_path),
            "image_id": image_id,
            "kwargs": kwargs,
        })

    print("[SAM TOOL] Running SAM segmentation ...")

    try:
        if image_id is None:
            image_id = os.path.splitext(os.path.basename(image_path))[0]

        return segment_image_auto(
            image_path, image_id=image_id, return_metadata=True, **kwargs
        )
    except KeyboardInterrupt:
        return []


def _effective_geo_vision_flag(requested: bool) -> bool:
    """Env SAM_FILTER_GEO_WITH_VISION overrides requested default when set."""
    ev = os.getenv("SAM_FILTER_GEO_WITH_VISION", "").strip().lower()
    if ev in ("1", "true", "yes"):
        return True
    if ev in ("0", "false", "no"):
        return False
    return requested


def segment_image_auto(
    image_path: str,
    image_id: str = None,
    points_per_side: int = 32,
    pred_iou_thresh: float = 0.88,
    stability_score_thresh: float = 0.92,
    min_mask_region_area: int = 1000,
    return_metadata: bool = False,
    *,
    filter_geo_with_vision: bool = False,
    max_masks: Optional[int] = None,
) -> list:
    """
    Segments the input image using SAM, returning TRUE OBJECT SHAPES
    (cropped with mask and transparency), not just bounding boxes.

    filter_geo_with_vision:
        When True, each mask is classified by VL; only segments with geo_relevant=True
        are kept (often yields very few slices). Default False keeps all SAM masks so
        downstream VisionAgent / fusion can decide.
        Override with env SAM_FILTER_GEO_WITH_VISION=true|false.
    max_masks:
        Cap number of masks processed (largest areas first). Default from env SAM_MAX_MASKS (200).
    """
    try:
        vision_filtered = _effective_geo_vision_flag(filter_geo_with_vision)
        image_id, save_dir, cached, sorted_masks, used_image_path = _prepare_auto_segmentation(
            image_path=image_path,
            image_id=image_id,
            points_per_side=points_per_side,
            pred_iou_thresh=pred_iou_thresh,
            stability_score_thresh=stability_score_thresh,
            min_mask_region_area=min_mask_region_area,
            vision_geo_filtered=vision_filtered,
        )
        # Do not treat an empty cached list as a hit (e.g. legacy VL-filter run stored 0 segments).
        if cached is not None and len(cached) > 0:
            return cached
        if sorted_masks is None or len(sorted_masks) == 0:
            return []

        if max_masks is None:
            raw_max = os.getenv("SAM_MAX_MASKS", "200").strip()
            max_masks = int(raw_max) if raw_max.isdigit() else 200
        if max_masks > 0 and len(sorted_masks) > max_masks:
            sorted_masks = sorted_masks[:max_masks]

        results = _auto_segment_iterate(
            image_path=used_image_path,
            save_dir=save_dir,
            sorted_masks=sorted_masks,
            with_vision=vision_filtered,
        )
        _write_segmentation_cache(
            save_dir,
            image_id,
            used_image_path,
            results,
            vision_geo_filtered=vision_filtered,
        )
        return results

    except Exception as e:
        import traceback

        print(f"[DEBUG] Exception: {e}")
        print(traceback.format_exc())
        return []


def segment_image_auto_json_novision(
    image_path: str,
    image_id: str = None,
    points_per_side: int = 32,
    pred_iou_thresh: float = 0.88,
    stability_score_thresh: float = 0.92,
    min_mask_region_area: int = 1000,
) -> list[dict]:

    print("[SAM TOOL] Running SAM segmentation ...")

    try:
        if image_id is None:
            image_id = os.path.splitext(os.path.basename(image_path))[0]

        return segment_image_auto_novision(
            image_path,
            image_id=image_id,
            points_per_side=points_per_side,
            pred_iou_thresh=pred_iou_thresh,
            stability_score_thresh=stability_score_thresh,
            min_mask_region_area=min_mask_region_area,
            return_metadata=True,
        )
    except KeyboardInterrupt:
        return []


def segment_image_auto_novision(
    image_path: str,
    image_id: str = None,
    points_per_side: int = 32,
    pred_iou_thresh: float = 0.88,
    stability_score_thresh: float = 0.92,
    min_mask_region_area: int = 1000,
    return_metadata: bool = False,
) -> list:
    """
    Same as segment_image_auto(..., filter_geo_with_vision=False).
    Kept for backward compatibility.
    """
    return segment_image_auto(
        image_path,
        image_id=image_id,
        points_per_side=points_per_side,
        pred_iou_thresh=pred_iou_thresh,
        stability_score_thresh=stability_score_thresh,
        min_mask_region_area=min_mask_region_area,
        return_metadata=return_metadata,
        filter_geo_with_vision=False,
    )


def segment_image_point_prompt(
    image_path: str,
    point_coords: np.ndarray,
    point_labels: np.ndarray,
    box: Optional[List[int]] = None,
    multimask_output: bool = True,
    image_id: str | None = None,
    save_full_map: bool = True,
    full_map_alpha: float = 0.5,
) -> List[Dict[str, Any]]:
    """Segment image point prompt helper."""
    predictor = _get_sam_predictor()
    if predictor is None:
        print("[DEBUG] SAM predictor not initialized (model not loaded?).")
        return []

    if image_id is None:
        image_id = os.path.splitext(os.path.basename(image_path))[0]

    image_cv = cv2.imread(image_path)
    if image_cv is None:
        print(f"[DEBUG] cv2.imread failed for {image_path}")
        return []

    image_rgb = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)
    try:
        with acquired_with_timeout(sam_lock, _SAM_LOCK_TIMEOUT, f"sam-predict/{image_id}"):
            predictor.set_image(image_rgb)

            try:
                point_coords_np = np.asarray(point_coords, dtype=np.float32)
                point_labels_np = np.asarray(point_labels, dtype=np.int32)
                box_np = None
                if box is not None:
                    box_np = np.asarray(box, dtype=np.float32)
                    if box_np.ndim == 1:
                        box_np = box_np.reshape(1, 4)
                masks, scores, _logits = predictor.predict(
                    point_coords=point_coords_np,
                    point_labels=point_labels_np,
                    box=box_np,
                    multimask_output=multimask_output,
                )
            except Exception as exc:
                print(f"[DEBUG] SAM point prompt segmentation failed: {exc}")
                return []
    except ModelLockTimeoutError as e:
        print(f"[DEBUG] SAM lock timeout for {image_id}: {e}")
        return []

    if masks is None or len(masks) == 0:
        return []

    # Create a stable prompt hash for filenames / JSON.
    h = hashlib.sha1()
    h.update(np.asarray(point_coords).astype(np.float32).tobytes())
    h.update(np.asarray(point_labels).astype(np.int32).tobytes())
    if box is not None:
        h.update(np.asarray(box).astype(np.int32).tobytes())
    h.update(b"1" if multimask_output else b"0")
    prompt_hash = h.hexdigest()[:10]

    save_dir = os.path.join(SAM_RESULT_PATH, image_id, "point_prompt")
    os.makedirs(save_dir, exist_ok=True)

    image_pil = PILImage.open(image_path).convert("RGB")
    image_np = np.array(image_pil)

    # Optional: save full overlay map (global coverage)
    full_map_path = None
    if save_full_map:
        try:
            masks_for_render = [{"segmentation": m} for m in masks]
            full_map = render_full_segment_map(
                image_path, masks_for_render, alpha=float(full_map_alpha)
            )
            full_map_path = os.path.join(save_dir, f"full_map_{prompt_hash}.png")
            full_map.save(full_map_path)
        except Exception as e:
            print(f"[DEBUG] Failed to render full segment map: {e}")
            full_map_path = None

    results: List[Dict[str, Any]] = []
    for idx in range(len(masks)):
        mask = masks[idx]
        score = float(scores[idx]) if scores is not None else 0.0
        if mask is None or mask.sum() == 0:
            continue

        y_indices, x_indices = np.where(mask)
        x1 = int(x_indices.min())
        x2 = int(x_indices.max()) + 1
        y1 = int(y_indices.min())
        y2 = int(y_indices.max()) + 1

        roi_full = render_cutout_from_mask(image_path, mask)
        roi_image = roi_full.crop((x1, y1, x2, y2))

        seg_id = f"pp_{prompt_hash}_{idx}"
        save_path = os.path.join(save_dir, f"{seg_id}.png")
        roi_image.save(save_path)

        results.append(
            {
                "id": seg_id,
                "bbox": [x1, y1, x2, y2],
                "save_path": save_path,
                "area": int(mask.sum()),
                "score": score,
                "prompt_hash": prompt_hash,
                "full_map_path": full_map_path,
            }
        )

    # Save a small JSON report (similar spirit to segment_image_auto)
    try:
        json_path = os.path.join(save_dir, f"point_prompt_results_{prompt_hash}.json")
        json_output = {
            "image_id": image_id,
            "image_path": image_path,
            "prompt_hash": prompt_hash,
            "point_coords": np.asarray(point_coords).tolist(),
            "point_labels": np.asarray(point_labels).tolist(),
            "box": box,
            "multimask_output": bool(multimask_output),
            "full_map_path": full_map_path,
            "total_segments": len(results),
            "segments": results,
            "created_at": datetime.utcnow().isoformat() + "Z",
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(json_output, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"[DEBUG] Failed to write point prompt JSON: {e}")

    return results
