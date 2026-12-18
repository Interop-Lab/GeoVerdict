"""HTTP service for the image-analysis inference endpoints.

Benchmark workers may call this process through ``OSINT_INFERENCE_URL``.
The service exposes health, segmentation, detection, and similarity routes;
``OSINT_INFERENCE_PORT`` controls its local port.
"""
import asyncio
import os
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict

from fastapi import FastAPI, HTTPException
import uvicorn

# Resolve relative artifact paths from the project root shared by workers.
_PROJECT_ROOT = pathlib.Path(__file__).resolve().parent
os.chdir(_PROJECT_ROOT)
sys.path.insert(0, str(_PROJECT_ROOT))

from osint_agents.tools.segmenter import (  # noqa: E402
    segment_image_auto_json,
    segment_image_point_prompt_joint,
)
from osint_agents.tools.yolo_tools import detect_objects_yolo  # noqa: E402
from osint_agents.tools.lpips_dinov2_image_similar_web import (  # noqa: E402
    lpips_dinov2_batch_similarity_analysis,
)
from osint_agents.utils.logger import get_logger, setup_logging  # noqa: E402

setup_logging(level=os.getenv("OSINT_LOG_LEVEL", "INFO"), log_file="logs/inference_server.log")
logger = get_logger("inference_server")

app = FastAPI(title="OSINT Inference Server")

# Keep model calls serialized within this service process.
_gpu_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu")
_models_loaded = False


@app.on_event("startup")
async def _load_models():
    global _models_loaded
    from osint_agents.tools.segmenter import _load_sam_model
    from osint_agents.tools.yolo_tools import _load_yolo_model
    from osint_agents.tools.lpips_dinov2_image_similar_web import _ensure_models

    def _load_all():
        _load_sam_model()
        _load_yolo_model()
        _ensure_models()

    # Load through the same executor used for inference.
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(_gpu_executor, _load_all)
    _models_loaded = True
    logger.info("all GPU models loaded (SAM / YOLO / DINOv2 / LPIPS)")


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": _models_loaded}


@app.post("/segment_auto")
async def segment_auto(payload: Dict[str, Any]):
    image_path = payload["image_path"]
    image_id = payload.get("image_id")
    kwargs = payload.get("kwargs") or {}
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        _gpu_executor,
        lambda: segment_image_auto_json(image_path, image_id, **kwargs),
    )


@app.post("/segment_point_prompt")
async def segment_point_prompt(payload: Dict[str, Any]):
    image_path = payload["image_path"]
    segments = payload.get("segments") or []
    segment_ids = payload.get("segment_ids")
    use_box = payload.get("use_box", True)
    multimask_output = payload.get("multimask_output", False)
    image_id = payload.get("image_id")
    output_dir = payload.get("output_dir")
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        _gpu_executor,
        lambda: segment_image_point_prompt_joint(
            image_path, segments, segment_ids, use_box, multimask_output, image_id, output_dir
        ),
    )


@app.post("/yolo")
async def yolo(payload: Dict[str, Any]):
    image_path = payload["image_path"]
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        _gpu_executor, lambda: detect_objects_yolo(image_path)
    )


@app.post("/similarity")
async def similarity(payload: Dict[str, Any]):
    base = payload["base_image_path"]
    tests = payload["test_image_paths"]
    threshold = payload.get("threshold", 0.5)
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        _gpu_executor,
        lambda: lpips_dinov2_batch_similarity_analysis(base, tests, threshold),
    )


if __name__ == "__main__":
    port = int(os.getenv("OSINT_INFERENCE_PORT", "8002"))
    print(f"Starting OSINT Inference Server on http://127.0.0.1:{port}")
    print(f"CWD = {os.getcwd()} (shared with workers for results/)")
    uvicorn.run(app, host="127.0.0.1", port=port)
