"""YOLO object-detection and bbox-cropping helpers."""

import os
from datetime import datetime
from threading import Lock
from typing import List, Dict, Any
from PIL import Image
from dotenv import load_dotenv

from osint_agents.utils.logger import get_logger
from osint_agents.utils.model_lock import acquired_with_timeout


logger = get_logger(__name__)

load_dotenv()
model_path = os.getenv("YOLO_MODEL_PATH")
yolo_lock = Lock()
_YOLO_LOCK_TIMEOUT = float(os.getenv("YOLO_LOCK_TIMEOUT", "120"))


def _load_yolo_model():
    """Load yolo model helper."""
    try:
        from ultralytics import YOLO  # type: ignore
        from osint_agents.utils.cuda_load_lock import cuda_load_lock

        logger.info(f"Loading YOLO model: {model_path}")
        with cuda_load_lock():
            return YOLO(model_path)
    except ImportError as e:
        logger.error(
            "ultralytics is not installed; install it with: pip install ultralytics",
            exc_info=False,
        )
        raise e
    except Exception as e:
        logger.error(f"Failed to load YOLO model: {e}", exc_info=False)
        raise e


yolo_model = None


def detect_objects_yolo(image_path: str) -> Dict[str, Any]:
    """Detect objects yolo helper."""
    from osint_agents.utils.inference_client import is_rpc_enabled, rpc_call
    if is_rpc_enabled():
        return rpc_call("/yolo", {"image_path": os.path.abspath(image_path)})
    global yolo_model
    if yolo_model is None:
        yolo_model = _load_yolo_model()

    if not os.path.exists(image_path):
        return {
            "success": False,
            "error": f"Image file does not exist: {image_path}",
            "image_path": image_path,
            "detections": [],
        }

    try:
        try:
            original_image = Image.open(image_path)
        except Exception as e:
            logger.error(f"Unable to open image: {e}", exc_info=False)
            return {
                "success": False,
                "error": f"Unable to open image: {e}",
                "image_path": image_path,
                "detections": [],
            }

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = f"./results/yolo_detections/{timestamp}"
        os.makedirs(save_dir, exist_ok=True)

        with acquired_with_timeout(yolo_lock, _YOLO_LOCK_TIMEOUT, f"yolo/{os.path.basename(image_path)}"):
            results = yolo_model(image_path)
        detections: List[Dict[str, Any]] = []

        if results:
            res = results[0]
            names = res.names if hasattr(res, "names") else {}
            for idx, box in enumerate(res.boxes):
                try:
                    cls_id = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                    label = names.get(cls_id, str(cls_id))

                    img_width, img_height = original_image.size
                    x1 = max(0, int(x1))
                    y1 = max(0, int(y1))
                    x2 = min(img_width, int(x2))
                    y2 = min(img_height, int(y2))

                    cropped_image = original_image.crop((x1, y1, x2, y2))

                    seg_filename = f"yolo_bbox_{idx}.png"
                    seg_path = os.path.join(save_dir, seg_filename)
                    cropped_image.save(seg_path)

                    detections.append(
                        {
                            "label": label,
                            "confidence": round(conf, 4),
                            "bbox": [
                                round(x1, 2),
                                round(y1, 2),
                                round(x2, 2),
                                round(y2, 2),
                            ],
                            "seg_path": seg_path,
                        }
                    )
                except Exception as e:
                    logger.warning(f"Failed to parse YOLO detection box: {e}", exc_info=False)

        return {
            "success": True,
            "error": None,
            "image_path": image_path,
            "detections": detections,
        }
    except Exception as e:
        logger.error(f"YOLO detection failed: {e}", exc_info=True)
        return {
            "success": False,
            "error": f"YOLO detection failed: {e}",
            "image_path": image_path,
            "detections": [],
        }
