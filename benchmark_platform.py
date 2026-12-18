"""HTTP and WebSocket control plane for benchmark runs.

The platform serves the dashboard, queues runs, manages checkpoints, and
publishes run state and summary metrics.
"""

import os
import sys
import json
import time
import math
import pathlib
import asyncio
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Set
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn
import requests

from osint_agents.agents.langchain_supervisor_agent import (
    EVIDENTIAL_STATE_MODE_CHRONOLOGICAL_TEXT,
    EVIDENTIAL_STATE_MODE_CHRONOLOGICAL_TEXT_ABLATION2,
    EVIDENTIAL_STATE_MODE_CSG,
    EXTERNAL_TOOLS_MODE_DISABLED,
    EXTERNAL_TOOLS_MODE_FULL,
    HIERARCHICAL_REASONING_MODE_NO_BACKTRACKING,
    HIERARCHICAL_REASONING_MODE_REVOCABLE,
    LOCAL_EVIDENCE_MODE_DETECTOR_SLICING,
    LangChainSupervisorCoordinator,
    classify_experiment_variant,
    normalize_evidential_state_mode,
    normalize_external_tools_mode,
    normalize_hierarchical_reasoning_mode,
    normalize_local_evidence_mode,
)
from osint_agents.agents.dispatch_modes import (
    AUDIT_MODE_DISABLED,
    AUDIT_MODE_ENABLED,
    SUPERVISOR_POLICY_LLM,
    SUPERVISOR_POLICY_UNIFORM_RANDOM_LEGAL,
    normalize_audit_mode,
    normalize_supervisor_policy,
)
from osint_agents.utils.evaluation_coordinates import apply_evaluation_coordinates
from osint_agents.utils.logger import get_logger, setup_logging
from osint_agents.utils.json_utils import make_json_safe
from osint_agents.utils import llm_latency
from benchmark_run_storage import (
    DEFAULT_RUNS_ROOT,
    ensure_run_buckets,
    find_run_dir,
    iter_run_dirs,
    matching_run_dirs,
    run_dir_for_variant,
)

# Keep platform logs available independently of the dashboard process.
setup_logging(level=os.getenv("OSINT_LOG_LEVEL", "INFO"), log_file="logs/benchmark.log")
logger = get_logger(__name__)

app = FastAPI(title="OSINT Geolocation Benchmark Platform")

# Serve benchmark image thumbnails from the local dataset.
app.mount("/images_static", StaticFiles(directory="benchmark/GeoVerdict-Bench/images"), name="images_static")

from osint_agents.utils.models import set_active_providers, thinking_disable_params

# Runtime state and configuration.
# BENCHMARK_CONCURRENCY sets the initial queue concurrency limit.
_concurrency_limit = int(os.getenv("BENCHMARK_CONCURRENCY", "10"))
# Auxiliary work is kept off the main event loop.
_aux_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="aux")
_queue: List[str] = []  # List of run_ids
_task_states: Dict[str, Dict[str, Any]] = {}  # run_id -> dict
# BENCHMARK_EXEC_MODE selects in-process or subprocess execution.
_exec_mode = os.getenv("BENCHMARK_EXEC_MODE", "thread")
# A run may legitimately need more than 30 minutes when upstream VLM latency
# is high.  The watchdog now distinguishes total runtime from lack of progress:
# checkpoint writes refresh ``last_progress_time``.  Both limits are tunable.
_task_max_runtime_seconds = float(
    os.getenv("BENCHMARK_TASK_MAX_RUNTIME_SEC", "14400")
)
_task_stall_timeout_seconds = float(
    os.getenv("BENCHMARK_TASK_STALL_TIMEOUT_SEC", "3600")
)
_recoverable_retry_limit = int(os.getenv("BENCHMARK_RECOVERABLE_RETRIES", "3"))
_recoverable_retry_base_seconds = float(
    os.getenv("BENCHMARK_RECOVERABLE_RETRY_DELAY_SEC", "15")
)




# In-process coordinators keyed by run ID.
_active_coordinators: Dict[str, Any] = {}
# Subprocess workers keyed by run ID.
_active_procs: Dict[str, Any] = {}
_killed_runs: Set[str] = set()
_paused_runs: Set[str] = set()
_ws_connections: Set[WebSocket] = set()
_state_lock = threading.Lock()
_exceptions_log: List[Dict[str, Any]] = []
_providers: List[Dict[str, Any]] = []
_main_loop = None
_enable_prompt_logging = False
_default_vision_target_parts = int(os.getenv("OSINT_VISION_TARGET_PARTS", "5") or "5")

from osint_agents.tools.commercial_map_tools import set_amap_keys
_amap_keys: List[str] = []

_ground_truth_cache: Optional[Dict[str, tuple[float, float, str]]] = None
_run_results_cache: Dict[str, Dict[str, Any]] = {}

# Small run index used for fast dashboard summaries.
_runs_index: Dict[str, Dict[str, Any]] = {}
_runs_index_loaded: bool = False
_runs_index_dirty: bool = False
_runs_index_lock = threading.Lock()


def _checkpoint_local_evidence_mode(checkpoint_path: pathlib.Path) -> str:
    """Read experiment mode from a checkpoint; legacy checkpoints are baseline."""
    try:
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return normalize_local_evidence_mode(
            payload.get("local_evidence_mode")
            or ((payload.get("runner") or {}).get("replay_config") or {}).get(
                "local_evidence_mode"
            )
            or ((payload.get("runner") or {}).get("state") or {}).get(
                "local_evidence_mode"
            )
        )
    except Exception as exc:
        logger.warning("Failed to read local evidence mode from %s: %s", checkpoint_path, exc)
        return LOCAL_EVIDENCE_MODE_DETECTOR_SLICING


def _checkpoint_evidential_state_mode(checkpoint_path: pathlib.Path) -> str:
    """Read evidential-state mode; legacy checkpoints are CSG baseline."""
    try:
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return normalize_evidential_state_mode(
            payload.get("evidential_state_mode")
            or ((payload.get("runner") or {}).get("replay_config") or {}).get(
                "evidential_state_mode"
            )
            or ((payload.get("runner") or {}).get("state") or {}).get(
                "evidential_state_mode"
            )
        )
    except Exception as exc:
        logger.warning(
            "Failed to read evidential state mode from %s: %s",
            checkpoint_path,
            exc,
        )
        return EVIDENTIAL_STATE_MODE_CSG


def _checkpoint_hierarchical_reasoning_mode(checkpoint_path: pathlib.Path) -> str:
    """Read hierarchy mode; historical checkpoints are revocable."""
    try:
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return normalize_hierarchical_reasoning_mode(
            payload.get("hierarchical_reasoning_mode")
            or ((payload.get("runner") or {}).get("replay_config") or {}).get(
                "hierarchical_reasoning_mode"
            )
            or ((payload.get("runner") or {}).get("state") or {}).get(
                "hierarchical_reasoning_mode"
            )
        )
    except Exception as exc:
        logger.warning(
            "Failed to read hierarchical reasoning mode from %s: %s",
            checkpoint_path,
            exc,
        )
        return HIERARCHICAL_REASONING_MODE_REVOCABLE


def _checkpoint_external_tools_mode(checkpoint_path: pathlib.Path) -> str:
    """Read tool policy; historical checkpoints are full-model runs."""
    try:
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return normalize_external_tools_mode(
            payload.get("external_tools_mode")
            or ((payload.get("runner") or {}).get("replay_config") or {}).get(
                "external_tools_mode"
            )
            or ((payload.get("runner") or {}).get("state") or {}).get(
                "external_tools_mode"
            )
        )
    except Exception as exc:
        logger.warning(
            "Failed to read external tools mode from %s: %s",
            checkpoint_path,
            exc,
        )
        return EXTERNAL_TOOLS_MODE_FULL


def _checkpoint_dispatch_config(
    checkpoint_path: pathlib.Path,
) -> tuple[str, str, int]:
    """Read dispatch settings; historical checkpoints use the full policy."""
    try:
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        replay = ((payload.get("runner") or {}).get("replay_config") or {})
        state = ((payload.get("runner") or {}).get("state") or {})
        return (
            normalize_audit_mode(
                payload.get("audit_mode")
                or replay.get("audit_mode")
                or state.get("audit_mode")
            ),
            normalize_supervisor_policy(
                payload.get("supervisor_policy")
                or replay.get("supervisor_policy")
                or state.get("supervisor_policy")
            ),
            int(
                payload.get("supervisor_random_seed")
                if payload.get("supervisor_random_seed") is not None
                else replay.get("supervisor_random_seed", 0)
            ),
        )
    except Exception as exc:
        logger.warning(
            "Failed to read dispatch config from %s: %s",
            checkpoint_path,
            exc,
        )
        return AUDIT_MODE_ENABLED, SUPERVISOR_POLICY_LLM, 0


def _normalize_vision_target_parts(value: Any) -> int:
    target = _default_vision_target_parts if value is None else int(value)
    if not 1 <= target <= 50:
        raise ValueError("vision_target_parts must be between 1 and 50")
    return target


def _validate_external_tools_ablation_profile(
    *,
    local_evidence_mode: str,
    evidential_state_mode: str,
    hierarchical_reasoning_mode: str,
    vision_target_parts: int,
    external_tools_mode: str,
) -> None:
    if external_tools_mode != EXTERNAL_TOOLS_MODE_DISABLED:
        return
    if (
        local_evidence_mode != LOCAL_EVIDENCE_MODE_DETECTOR_SLICING
        or evidential_state_mode != EVIDENTIAL_STATE_MODE_CSG
        or hierarchical_reasoning_mode != HIERARCHICAL_REASONING_MODE_REVOCABLE
        or vision_target_parts != 5
    ):
        raise ValueError(
            "The w/o-external-tools profile requires detector semantic slicing, "
            "CSG, revocable hierarchy, and exactly five image slices."
        )


def _checkpoint_vision_target_parts(checkpoint_path: pathlib.Path) -> int:
    """Read the initial-slice target; legacy checkpoints used five slices."""
    try:
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return _normalize_vision_target_parts(
            payload.get("vision_target_parts")
            or ((payload.get("runner") or {}).get("replay_config") or {}).get(
                "vision_target_parts"
            )
        )
    except Exception as exc:
        logger.warning(
            "Failed to read vision target parts from %s: %s", checkpoint_path, exc
        )
        return 5


def _run_local_evidence_mode(run_path: pathlib.Path) -> str:
    """Resolve a run's mode without loading its potentially large result JSON."""
    for state_mode in (
        EVIDENTIAL_STATE_MODE_CSG,
        EVIDENTIAL_STATE_MODE_CHRONOLOGICAL_TEXT,
        EVIDENTIAL_STATE_MODE_CHRONOLOGICAL_TEXT_ABLATION2,
    ):
        for hierarchy_mode in (
            HIERARCHICAL_REASONING_MODE_REVOCABLE,
            HIERARCHICAL_REASONING_MODE_NO_BACKTRACKING,
        ):
            if run_path.name.endswith(
                f"_holistic_{state_mode}_{hierarchy_mode}"
            ):
                return "holistic"
            if run_path.name.endswith(
                f"_{LOCAL_EVIDENCE_MODE_DETECTOR_SLICING}_{state_mode}_{hierarchy_mode}"
            ):
                return LOCAL_EVIDENCE_MODE_DETECTOR_SLICING
        if run_path.name.endswith(f"_holistic_{state_mode}"):
            return "holistic"
        if run_path.name.endswith(
            f"_{LOCAL_EVIDENCE_MODE_DETECTOR_SLICING}_{state_mode}"
        ):
            return LOCAL_EVIDENCE_MODE_DETECTOR_SLICING
    # Historical ablation-one run IDs ended at the local evidence mode.
    if run_path.name.endswith("_holistic"):
        return "holistic"
    if run_path.name.endswith("_detector_semantic_slicing"):
        return LOCAL_EVIDENCE_MODE_DETECTOR_SLICING
    checkpoint_path = run_path / "checkpoint.json"
    if checkpoint_path.exists():
        return _checkpoint_local_evidence_mode(checkpoint_path)
    entry = _runs_index.get(run_path.name) or {}
    return normalize_local_evidence_mode(entry.get("local_evidence_mode"))


def _run_evidential_state_mode(run_path: pathlib.Path) -> str:
    for hierarchy_mode in (
        HIERARCHICAL_REASONING_MODE_REVOCABLE,
        HIERARCHICAL_REASONING_MODE_NO_BACKTRACKING,
    ):
        if run_path.name.endswith(
            f"_{EVIDENTIAL_STATE_MODE_CHRONOLOGICAL_TEXT_ABLATION2}_{hierarchy_mode}"
        ):
            return EVIDENTIAL_STATE_MODE_CHRONOLOGICAL_TEXT_ABLATION2
        if run_path.name.endswith(
            f"_{EVIDENTIAL_STATE_MODE_CHRONOLOGICAL_TEXT}_{hierarchy_mode}"
        ):
            return EVIDENTIAL_STATE_MODE_CHRONOLOGICAL_TEXT
        if run_path.name.endswith(f"_{EVIDENTIAL_STATE_MODE_CSG}_{hierarchy_mode}"):
            return EVIDENTIAL_STATE_MODE_CSG
    if run_path.name.endswith(
        f"_{EVIDENTIAL_STATE_MODE_CHRONOLOGICAL_TEXT_ABLATION2}"
    ):
        return EVIDENTIAL_STATE_MODE_CHRONOLOGICAL_TEXT_ABLATION2
    if run_path.name.endswith(f"_{EVIDENTIAL_STATE_MODE_CHRONOLOGICAL_TEXT}"):
        return EVIDENTIAL_STATE_MODE_CHRONOLOGICAL_TEXT
    if run_path.name.endswith(f"_{EVIDENTIAL_STATE_MODE_CSG}"):
        return EVIDENTIAL_STATE_MODE_CSG
    checkpoint_path = run_path / "checkpoint.json"
    if checkpoint_path.exists():
        return _checkpoint_evidential_state_mode(checkpoint_path)
    entry = _runs_index.get(run_path.name) or {}
    return normalize_evidential_state_mode(entry.get("evidential_state_mode"))


def _run_hierarchical_reasoning_mode(run_path: pathlib.Path) -> str:
    if run_path.name.endswith(f"_{HIERARCHICAL_REASONING_MODE_NO_BACKTRACKING}"):
        return HIERARCHICAL_REASONING_MODE_NO_BACKTRACKING
    if run_path.name.endswith(f"_{HIERARCHICAL_REASONING_MODE_REVOCABLE}"):
        return HIERARCHICAL_REASONING_MODE_REVOCABLE
    checkpoint_path = run_path / "checkpoint.json"
    if checkpoint_path.exists():
        return _checkpoint_hierarchical_reasoning_mode(checkpoint_path)
    entry = _runs_index.get(run_path.name) or {}
    return normalize_hierarchical_reasoning_mode(
        entry.get("hierarchical_reasoning_mode")
    )


def _run_external_tools_mode(run_path: pathlib.Path) -> str:
    if (
        f"_{EXTERNAL_TOOLS_MODE_DISABLED}_" in run_path.name
        or run_path.name.endswith(f"_{EXTERNAL_TOOLS_MODE_DISABLED}")
    ):
        return EXTERNAL_TOOLS_MODE_DISABLED
    checkpoint_path = run_path / "checkpoint.json"
    if checkpoint_path.exists():
        return _checkpoint_external_tools_mode(checkpoint_path)
    entry = _runs_index.get(run_path.name) or {}
    return normalize_external_tools_mode(entry.get("external_tools_mode"))


def _run_dispatch_config(run_path: pathlib.Path) -> tuple[str, str, int]:
    checkpoint_path = run_path / "checkpoint.json"
    if checkpoint_path.exists():
        return _checkpoint_dispatch_config(checkpoint_path)
    entry = _runs_index.get(run_path.name) or {}
    if entry:
        return (
            normalize_audit_mode(entry.get("audit_mode")),
            normalize_supervisor_policy(entry.get("supervisor_policy")),
            int(entry.get("supervisor_random_seed", 0) or 0),
        )
    if "_without_audit_" in run_path.name:
        return AUDIT_MODE_DISABLED, SUPERVISOR_POLICY_LLM, 0
    if "_random_legal_supervisor_" in run_path.name:
        marker = "_seed"
        seed_text = run_path.name.rsplit(marker, 1)[-1]
        try:
            seed = int(seed_text)
        except ValueError:
            seed = 0
        return (
            AUDIT_MODE_ENABLED,
            SUPERVISOR_POLICY_UNIFORM_RANDOM_LEGAL,
            seed,
        )
    return AUDIT_MODE_ENABLED, SUPERVISOR_POLICY_LLM, 0


def _run_experiment_variant(run_path: pathlib.Path) -> str:
    """Classify both new and historical run directories by actual modes."""
    audit_mode, supervisor_policy, _seed = _run_dispatch_config(run_path)
    return classify_experiment_variant(
        _run_local_evidence_mode(run_path),
        _run_evidential_state_mode(run_path),
        _run_hierarchical_reasoning_mode(run_path),
        _run_external_tools_mode(run_path),
        audit_mode,
        supervisor_policy,
    )


def _build_benchmark_run_id(
    image_id: str,
    timestamp: int,
    local_evidence_mode: str,
    evidential_state_mode: str,
    hierarchical_reasoning_mode: str,
    vision_target_parts: Optional[int] = None,
    external_tools_mode: str = EXTERNAL_TOOLS_MODE_FULL,
    audit_mode: str = AUDIT_MODE_ENABLED,
    supervisor_policy: str = SUPERVISOR_POLICY_LLM,
    supervisor_random_seed: int = 0,
) -> str:
    variant = classify_experiment_variant(
        local_evidence_mode,
        evidential_state_mode,
        hierarchical_reasoning_mode,
        external_tools_mode,
        audit_mode,
        supervisor_policy,
    )
    target = _normalize_vision_target_parts(vision_target_parts)
    return (
        f"{image_id}_run_{timestamp}_slices{target}_{variant}_"
        f"{external_tools_mode}_{local_evidence_mode}_{evidential_state_mode}_"
        f"{hierarchical_reasoning_mode}_audit{audit_mode}_"
        f"supervisor{supervisor_policy}_seed{int(supervisor_random_seed)}"
    )


def _run_dir_for_task(run_id: str) -> pathlib.Path:
    """Resolve an existing run or route a new run to its variant bucket."""

    task_state = _task_states.get(run_id) or {}
    variant = task_state.get("experiment_variant")
    if not variant:
        audit_mode = task_state.get("audit_mode", AUDIT_MODE_ENABLED)
        supervisor_policy = task_state.get(
            "supervisor_policy", SUPERVISOR_POLICY_LLM
        )
        variant = classify_experiment_variant(
            task_state.get(
                "local_evidence_mode", LOCAL_EVIDENCE_MODE_DETECTOR_SLICING
            ),
            task_state.get("evidential_state_mode", EVIDENTIAL_STATE_MODE_CSG),
            task_state.get(
                "hierarchical_reasoning_mode",
                HIERARCHICAL_REASONING_MODE_REVOCABLE,
            ),
            task_state.get("external_tools_mode", EXTERNAL_TOOLS_MODE_FULL),
            audit_mode,
            supervisor_policy,
        )
    return run_dir_for_variant(run_id, variant, DEFAULT_RUNS_ROOT)


def load_amap_keys() -> List[str]:
    global _amap_keys
    keys_file = pathlib.Path("results") / "amap_keys.json"
    if keys_file.exists():
        try:
            with open(keys_file, "r", encoding="utf-8") as f:
                _amap_keys = json.load(f)
                set_amap_keys(_amap_keys)
                return _amap_keys
        except Exception as e:
            logger.error(f"Failed to load amap_keys.json: {e}")
            
    # Fallback to env var keys
    env_keys = os.getenv("AMAP_API_KEYS") or os.getenv("AMAP_API_KEY") or ""
    _amap_keys = [k.strip() for k in env_keys.replace(";", ",").split(",") if k.strip()]
    set_amap_keys(_amap_keys)
    return _amap_keys

def save_amap_keys(keys: List[str]):
    global _amap_keys
    _amap_keys = [k.strip() for k in keys if k.strip()]
    keys_file = pathlib.Path("results") / "amap_keys.json"
    keys_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(keys_file, "w", encoding="utf-8") as f:
            json.dump(_amap_keys, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.error(f"Failed to save amap_keys.json: {e}")
    set_amap_keys(_amap_keys)
    logger.info(f"[AMap] keys pool updated -> {len(_amap_keys)} key(s); live for the next amap call")


def load_providers() -> List[Dict[str, Any]]:
    global _providers
    prov_file = pathlib.Path("results") / "benchmark_providers.json"
    if prov_file.exists():
        try:
            with open(prov_file, "r", encoding="utf-8") as f:
                _providers = [
                    {**provider, "enable_thinking": False}
                    for provider in json.load(f)
                    if isinstance(provider, dict)
                ]
                return _providers
        except Exception as e:
            logger.error(f"Failed to load benchmark_providers.json: {e}")
            
    # Default provider fallback if none configured
    _providers = [
        {
            "id": "prov_default",
            "name": "Default (OpenAI-compatible)",
            "model": os.getenv("OPENAI_MODEL_NAME", "qwen3.6-35b-a3b"),
            "base_url": os.getenv("OPENAI_BASE_URL", ""),
            "api_key": os.getenv("OPENAI_API_KEY", ""),
            "enable_thinking": False,
            "active": True
        }
    ]
    return _providers


def save_providers(providers: List[Dict[str, Any]]):
    global _providers
    _providers = [
        {**provider, "enable_thinking": False}
        for provider in providers
        if isinstance(provider, dict)
    ]
    prov_file = pathlib.Path("results") / "benchmark_providers.json"
    prov_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(prov_file, "w", encoding="utf-8") as f:
            json.dump(_providers, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.error(f"Failed to save benchmark_providers.json: {e}")
    # Sync with models.py
    set_active_providers(_providers)


def add_exception_alert(run_id: str, error_msg: str):
    alert = {
        "timestamp": time.strftime("%H:%M:%S"),
        "run_id": run_id,
        "error": error_msg
    }
    _exceptions_log.append(alert)
    if len(_exceptions_log) > 50:
        _exceptions_log.pop(0)


class TaskPausedException(Exception):
    pass


# In-process coordinator used by thread mode for progress callbacks and
# cooperative pause checks at checkpoint boundaries.
class BenchmarkCoordinator(LangChainSupervisorCoordinator):
    def __init__(self, run_id: str, on_progress_callback, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.run_id = run_id
        self.on_progress_callback = on_progress_callback
        # Each benchmark run must do its own segmentation — never reuse a previous
        # run's cached 5 slices for the same image.
        self._force_fresh_vision = True

    def _write_workflow_checkpoint(self, checkpoint_path, payload):
        # 1. Save checkpoint normally
        super()._write_workflow_checkpoint(checkpoint_path, payload)

        # 2. Invoke progress callback (extract current round)
        try:
            runner = payload.get("runner") or {}
            current_round = max(0, runner.get("next_round", 1) - 1)
            self.on_progress_callback(self.run_id, current_round)
        except Exception as e:
            logger.warning(f"Failed to update progress: {e}")

        # 3. Check if we should pause (cooperative)
        if self.run_id in _paused_runs:
            raise TaskPausedException("Task was requested to pause.")


def calculate_haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0  # Radius of Earth in kilometers
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)
    a = (math.sin(delta_phi / 2.0) ** 2 +
         math.cos(phi1) * math.cos(phi2) * (math.sin(delta_lambda / 2.0) ** 2))
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return R * c


def load_ground_truth() -> Dict[str, tuple[float, float, str]]:
    global _ground_truth_cache
    if _ground_truth_cache is not None:
        return _ground_truth_cache
        
    gt = {}
    csv_path = pathlib.Path("benchmark") / "GeoVerdict-Bench" / "GeoVerdict-Bench.csv"
    if csv_path.exists():
        try:
            import csv
            with open(csv_path, "r", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    # url basename is the on-disk image filename (matches
                    # download_and_blur.py: name = url.rsplit("/", 1)[-1]).
                    img_name = pathlib.Path(row.get("url", "").strip()).name
                    lat_str = row.get("latitude", "").strip()
                    lon_str = row.get("longitude", "").strip()
                    prov = row.get("province", "").strip()
                    city = row.get("prefecture", "").strip()
                    county = row.get("county", "").strip()
                    town = row.get("township", "").strip()
                    tail = row.get("specific site", "").strip()
                    addr = f"{prov}{city}{county}{town}{tail}".strip()

                    if img_name and lat_str and lon_str:
                        gt[img_name] = (float(lat_str), float(lon_str), addr)
            _ground_truth_cache = gt
        except Exception as e:
            logger.error(f"Error reading GeoVerdict-Bench.csv: {e}")
    return gt


def extract_predicted_coordinates(data: Dict[str, Any]) -> Optional[tuple[float, float]]:
    """Return the (lat, lon) of the FINAL prediction only.

    final_location is anchored to a single hypothesis, so its gps is
    consistent with its location text. Do NOT fall back to a different
    hypothesis's gps — that pairs one location's text with another's coordinates
    and produces a misleading distance (e.g. text=HongKong but gps=Zhejiang).
    If the final has no gps, return None (distance will be N/A).
    """
    res_block = data.get("results") or {}
    final_loc = res_block.get("final_location")
    if final_loc and isinstance(final_loc, dict):
        gps = final_loc.get("gps")
        if gps and isinstance(gps, dict):
            lat = gps.get("lat") or gps.get("latitude")
            lon = gps.get("lon") or gps.get("longitude")
            if lat is not None and lon is not None:
                return float(lat), float(lon)
    return None


def _apply_post_inference_coordinate_conversion(
    results: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Run the ablation's single geocode only after workflow completion."""
    if (results.get("metadata") or {}).get("external_tools_mode") != EXTERNAL_TOOLS_MODE_DISABLED:
        return None
    try:
        resolved = apply_evaluation_coordinates(results)
        if resolved:
            logger.info(
                "[EvaluationGeocode] post-inference WGS84 lat=%.6f lon=%.6f",
                resolved["lat"],
                resolved["lon"],
            )
        else:
            logger.warning(
                "[EvaluationGeocode] no coordinate resolved for final textual location"
            )
        return resolved
    except Exception as exc:
        metadata = results.setdefault("metadata", {})
        metadata["evaluation_coordinate_conversion"] = {
            "stage": "post_inference_evaluation",
            "reasoning_visible": False,
            "provider": "amap",
            "success": False,
            "error": str(exc),
        }
        logger.warning("[EvaluationGeocode] failed: %s", exc)
        return None


def load_runs_index() -> None:
    """Read results/runs_index.json into _runs_index (process-global, once)."""
    global _runs_index, _runs_index_loaded
    idx_file = pathlib.Path("results") / "runs_index.json"
    if not idx_file.exists():
        with _runs_index_lock:
            _runs_index_loaded = True
        return
    try:
        with open(idx_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("version") != 1:
            # Drop stale indexes; background rebuild or cold parsing will refill them.
            logger.warning("[runs_index] unknown version, will rebuild from result.json")
            with _runs_index_lock:
                _runs_index = {}
                _runs_index_loaded = True
            return
        with _runs_index_lock:
            _runs_index = data.get("runs") or {}
            _runs_index_loaded = True
        logger.info(f"[runs_index] loaded {len(_runs_index)} entries from disk")
    except Exception as e:
        logger.error(f"Failed to load runs_index.json: {e}")
        with _runs_index_lock:
            _runs_index_loaded = True


def save_runs_index() -> None:
    """Atomically rewrite results/runs_index.json from _runs_index."""
    with _runs_index_lock:
        snapshot = {"version": 1, "runs": dict(_runs_index)}
    idx_file = pathlib.Path("results") / "runs_index.json"
    idx_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = idx_file.with_suffix(".json.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(snapshot, f, ensure_ascii=False)
        os.replace(tmp, idx_file)
    except Exception as e:
        logger.error(f"Failed to save runs_index.json: {e}")
        try:
            if tmp.exists():
                tmp.unlink()
        except Exception:
            pass


def _put_run_index(run_id: str, entry: Dict[str, Any]) -> None:
    """Add/update one run's entry in the in-memory index; mark dirty."""
    global _runs_index_dirty
    with _runs_index_lock:
        _runs_index[run_id] = entry
        _runs_index_dirty = True


def _discard_run_index(run_id: str) -> None:
    """Remove a run's entry from the in-memory index (e.g. on delete); mark dirty."""
    global _runs_index_dirty
    with _runs_index_lock:
        if _runs_index.pop(run_id, None) is not None:
            _runs_index_dirty = True


def flush_runs_index_if_dirty() -> None:
    """Persist the index if it has changed since last flush (bulk-path saver)."""
    global _runs_index_dirty
    with _runs_index_lock:
        if not _runs_index_dirty:
            return
        _runs_index_dirty = False
    save_runs_index()


def rebuild_runs_index_background() -> None:
    """Scan result.json files missing from the index and parse+add them.

    Runs in a daemon thread at startup so a fresh deploy (or a wiped index)
    doesn't block the first dashboard load on 484 synchronous json.load calls.
    Per-file cache fills as this progresses, so a concurrent /api/images
    request benefits from whatever has been built so far.
    """
    if not _runs_index_loaded:
        load_runs_index()
    gt = load_ground_truth()
    if not DEFAULT_RUNS_ROOT.exists():
        return
    built = 0
    for p in iter_run_dirs(DEFAULT_RUNS_ROOT):
        run_id = p.name
        result_file = p / "result.json"
        if not result_file.exists():
            continue
        with _runs_index_lock:
            if run_id in _runs_index:
                continue
        # get_cached_run_result parses once and fills both cache layers on a miss.
        get_cached_run_result(run_id, result_file, gt)
        built += 1
    if built:
        flush_runs_index_if_dirty()
        logger.info(f"[runs_index] background rebuild added {built} entries")


def get_cached_run_result(run_id: str, result_file: pathlib.Path, gt: Dict[str, tuple[float, float, str]], filename: Optional[str] = None) -> Optional[Dict[str, Any]]:
    # Don't read result.json while the run is actively in-flight (queued/
    # running): the file may be mid-write or hold a stale prior-run result,
    # and live status/metrics live in _task_states (callers override with it
    # anyway). Returning None also keeps running runs out of stats aggregation.
    live = _task_states.get(run_id)
    if live and live.get("status") in ("queued", "running"):
        return None
    if run_id in _run_results_cache:
        return _run_results_cache[run_id]

    # Disk index contains ground-truth-independent fields and avoids parsing result.json.
    if not _runs_index_loaded:
        load_runs_index()
    entry = _runs_index.get(run_id)
    if entry is not None:
        if filename is None:
            filename = entry.get("image_filename")
        predicted_lat = entry.get("predicted_lat")
        predicted_lon = entry.get("predicted_lon")
        tokens = entry.get("tokens", 0)
        local_evidence_mode = normalize_local_evidence_mode(
            entry.get("local_evidence_mode")
            or _run_local_evidence_mode(result_file.parent)
        )
        evidential_state_mode = normalize_evidential_state_mode(
            entry.get("evidential_state_mode")
            or _run_evidential_state_mode(result_file.parent)
        )
        hierarchical_reasoning_mode = normalize_hierarchical_reasoning_mode(
            entry.get("hierarchical_reasoning_mode")
            or _run_hierarchical_reasoning_mode(result_file.parent)
        )
        external_tools_mode = normalize_external_tools_mode(
            entry.get("external_tools_mode")
            or _run_external_tools_mode(result_file.parent)
        )
        audit_mode = normalize_audit_mode(entry.get("audit_mode"))
        supervisor_policy = normalize_supervisor_policy(
            entry.get("supervisor_policy")
        )
        supervisor_random_seed = int(
            entry.get("supervisor_random_seed", 0) or 0
        )
        distance = None
        if predicted_lat is not None and predicted_lon is not None and filename:
            gt_info = gt.get(filename)
            if gt_info:
                true_lat, true_lon, _ = gt_info
                distance = calculate_haversine_distance(
                    predicted_lat, predicted_lon, true_lat, true_lon
                )
        res = {
            "image_filename": filename,
            "predicted_lat": predicted_lat,
            "predicted_lon": predicted_lon,
            "distance": distance,
            "tokens": tokens,
            "local_evidence_mode": local_evidence_mode,
            "evidential_state_mode": evidential_state_mode,
            "hierarchical_reasoning_mode": hierarchical_reasoning_mode,
            "external_tools_mode": external_tools_mode,
            "audit_mode": audit_mode,
            "supervisor_policy": supervisor_policy,
            "supervisor_random_seed": supervisor_random_seed,
            "experiment_variant": classify_experiment_variant(
                local_evidence_mode,
                evidential_state_mode,
                hierarchical_reasoning_mode,
                external_tools_mode,
                audit_mode,
                supervisor_policy,
            ),
        }
        _run_results_cache[run_id] = res
        return res

    # Cold parse only when the disk index has no entry.
    if not result_file.exists():
        return None
    try:
        with open(result_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            
        if filename is None:
            image_path_val = data.get("image_path", "")
            filename = pathlib.Path(image_path_val.replace("\\", "/")).name
            
        coords = extract_predicted_coordinates(data)
        predicted_lat = coords[0] if coords else None
        predicted_lon = coords[1] if coords else None
        
        distance = None
        if coords:
            gt_info = gt.get(filename)
            if gt_info:
                true_lat, true_lon, _ = gt_info
                distance = calculate_haversine_distance(
                    predicted_lat, predicted_lon, true_lat, true_lon
                )
                
        meta = data.get("metadata") or {}
        token_usage = meta.get("token_usage") or {}
        tokens = token_usage.get("totals", {}).get("total_tokens", 0)
        local_evidence_mode = normalize_local_evidence_mode(
            meta.get("local_evidence_mode")
            or _run_local_evidence_mode(result_file.parent)
        )
        evidential_state_mode = normalize_evidential_state_mode(
            meta.get("evidential_state_mode")
            or _run_evidential_state_mode(result_file.parent)
        )
        hierarchical_reasoning_mode = normalize_hierarchical_reasoning_mode(
            meta.get("hierarchical_reasoning_mode")
            or _run_hierarchical_reasoning_mode(result_file.parent)
        )
        external_tools_mode = normalize_external_tools_mode(
            meta.get("external_tools_mode")
            or _run_external_tools_mode(result_file.parent)
        )
        fallback_audit, fallback_supervisor, fallback_seed = (
            _run_dispatch_config(result_file.parent)
        )
        audit_mode = normalize_audit_mode(
            meta.get("audit_mode") or fallback_audit
        )
        supervisor_policy = normalize_supervisor_policy(
            meta.get("supervisor_policy") or fallback_supervisor
        )
        supervisor_random_seed = int(
            meta.get("supervisor_random_seed", fallback_seed) or 0
        )
        
        res = {
            "image_filename": filename,
            "predicted_lat": predicted_lat,
            "predicted_lon": predicted_lon,
            "distance": distance,
            "tokens": tokens,
            "local_evidence_mode": local_evidence_mode,
            "evidential_state_mode": evidential_state_mode,
            "hierarchical_reasoning_mode": hierarchical_reasoning_mode,
            "external_tools_mode": external_tools_mode,
            "audit_mode": audit_mode,
            "supervisor_policy": supervisor_policy,
            "supervisor_random_seed": supervisor_random_seed,
            "experiment_variant": classify_experiment_variant(
                local_evidence_mode,
                evidential_state_mode,
                hierarchical_reasoning_mode,
                external_tools_mode,
                audit_mode,
                supervisor_policy,
            ),
        }
        _run_results_cache[run_id] = res
        # Backfill the disk index for faster later reads.
        _put_run_index(run_id, {
            "image_filename": filename,
            "predicted_lat": predicted_lat,
            "predicted_lon": predicted_lon,
            "tokens": tokens,
            "local_evidence_mode": local_evidence_mode,
            "evidential_state_mode": evidential_state_mode,
            "hierarchical_reasoning_mode": hierarchical_reasoning_mode,
            "external_tools_mode": external_tools_mode,
            "audit_mode": audit_mode,
            "supervisor_policy": supervisor_policy,
            "supervisor_random_seed": supervisor_random_seed,
            "experiment_variant": classify_experiment_variant(
                local_evidence_mode,
                evidential_state_mode,
                hierarchical_reasoning_mode,
                external_tools_mode,
                audit_mode,
                supervisor_policy,
            ),
        })
        return res
    except Exception as e:
        logger.error(f"Error parsing result in {result_file}: {e}")
        return None

def resolve_image_filename_for_run(run_id: str) -> Optional[str]:
    """Best-effort reverse-map a run_id back to its source image filename.

    run_id is built as '{image_id}_run_{timestamp}' where image_id is the
    image file's stem (see /api/run). We split off the last '_run_' segment
    (rsplit, so image_ids that themselves contain '_run_' still resolve) and
    glob the benchmark dir for the matching image file. Returns None when
    there's no unique match — the caller then skips resuming that run, since
    _queue_loop needs a real image_filename to dispatch it.
    """
    if "_run_" not in run_id:
        return None
    image_id = run_id.rsplit("_run_", 1)[0]
    image_roots = (
        (pathlib.Path("benchmark") / "GeoVerdict-Bench" / "images", ""),
        (pathlib.Path("benchmark") / "MAPBench-V2-100" / "images", ""),
    )
    matches = []
    for images_dir, filename_prefix in image_roots:
        if not images_dir.exists():
            continue
        matches.extend(
            (p, filename_prefix)
            for p in images_dir.glob(f"{image_id}.*")
            if p.suffix.lower() in (".jpg", ".jpeg", ".png") and p.stem == image_id
        )
    if len(matches) == 1:
        image_path, filename_prefix = matches[0]
        return f"{filename_prefix}{image_path.name}"
    return None


def get_runs_for_image(filename: str, gt: Dict[str, tuple[float, float, str]], run_paths: Optional[List[pathlib.Path]] = None) -> List[Dict[str, Any]]:
    image_id = pathlib.Path(filename).stem
    runs = []
    
    if run_paths is None:
        run_paths = matching_run_dirs(image_id, DEFAULT_RUNS_ROOT)
            
    for p in run_paths:
        run_id = p.name
        result_file = p / "result.json"

        # Skip dead run folders that have neither a result nor a resumable checkpoint.
        # Active runs are exempted via _task_states because their artifacts may not
        # have been written yet.
        if not result_file.exists() and not (p / "checkpoint.json").exists():
            ts = _task_states.get(run_id)
            if not ts or ts.get("status") not in ("running", "queued"):
                continue

        status = "unknown"
        duration = 0.0
        tokens = 0
        predicted_lat = None
        predicted_lon = None
        distance = None
        local_evidence_mode = _checkpoint_local_evidence_mode(p / "checkpoint.json") if (p / "checkpoint.json").exists() else LOCAL_EVIDENCE_MODE_DETECTOR_SLICING
        evidential_state_mode = _checkpoint_evidential_state_mode(p / "checkpoint.json") if (p / "checkpoint.json").exists() else EVIDENTIAL_STATE_MODE_CSG
        hierarchical_reasoning_mode = _checkpoint_hierarchical_reasoning_mode(p / "checkpoint.json") if (p / "checkpoint.json").exists() else HIERARCHICAL_REASONING_MODE_REVOCABLE
        external_tools_mode = _checkpoint_external_tools_mode(p / "checkpoint.json") if (p / "checkpoint.json").exists() else _run_external_tools_mode(p)
        audit_mode, supervisor_policy, supervisor_random_seed = (
            _run_dispatch_config(p)
        )

        if (p / "checkpoint.json").exists():
            status = "paused"

        if result_file.exists():
            cached = get_cached_run_result(run_id, result_file, gt, filename)
            if cached:
                status = "succeeded"
                predicted_lat = cached["predicted_lat"]
                predicted_lon = cached["predicted_lon"]
                distance = cached["distance"]
                tokens = cached["tokens"]
                local_evidence_mode = cached.get(
                    "local_evidence_mode", LOCAL_EVIDENCE_MODE_DETECTOR_SLICING
                )
                evidential_state_mode = cached.get(
                    "evidential_state_mode", EVIDENTIAL_STATE_MODE_CSG
                )
                hierarchical_reasoning_mode = cached.get(
                    "hierarchical_reasoning_mode",
                    HIERARCHICAL_REASONING_MODE_REVOCABLE,
                )
                external_tools_mode = cached.get(
                    "external_tools_mode", EXTERNAL_TOOLS_MODE_FULL
                )
                audit_mode = cached.get("audit_mode", AUDIT_MODE_ENABLED)
                supervisor_policy = cached.get(
                    "supervisor_policy", SUPERVISOR_POLICY_LLM
                )
                supervisor_random_seed = int(
                    cached.get("supervisor_random_seed", 0) or 0
                )
            else:
                status = "failed"

        # Override with active state if present
        if run_id in _task_states:
            ts = _task_states[run_id]
            status = ts["status"]
            duration = ts.get("duration", 0.0)
            tokens = ts.get("tokens", 0)
            predicted_lat = ts.get("predicted_lat")
            predicted_lon = ts.get("predicted_lon")
            distance = ts.get("distance")
            local_evidence_mode = ts.get(
                "local_evidence_mode", LOCAL_EVIDENCE_MODE_DETECTOR_SLICING
            )
            evidential_state_mode = ts.get(
                "evidential_state_mode", EVIDENTIAL_STATE_MODE_CSG
            )
            hierarchical_reasoning_mode = ts.get(
                "hierarchical_reasoning_mode",
                HIERARCHICAL_REASONING_MODE_REVOCABLE,
            )
            external_tools_mode = ts.get(
                "external_tools_mode", EXTERNAL_TOOLS_MODE_FULL
            )
            audit_mode = ts.get("audit_mode", AUDIT_MODE_ENABLED)
            supervisor_policy = ts.get(
                "supervisor_policy", SUPERVISOR_POLICY_LLM
            )
            supervisor_random_seed = int(
                ts.get("supervisor_random_seed", 0) or 0
            )

        runs.append({
            "run_id": run_id,
            "status": status,
            "predicted_lat": predicted_lat,
            "predicted_lon": predicted_lon,
            "distance_km": distance,
            "duration_sec": duration,
            "total_tokens": tokens,
            "local_evidence_mode": local_evidence_mode,
            "evidential_state_mode": evidential_state_mode,
            "hierarchical_reasoning_mode": hierarchical_reasoning_mode,
            "external_tools_mode": external_tools_mode,
            "audit_mode": audit_mode,
            "supervisor_policy": supervisor_policy,
            "supervisor_random_seed": supervisor_random_seed,
            "experiment_variant": classify_experiment_variant(
                local_evidence_mode,
                evidential_state_mode,
                hierarchical_reasoning_mode,
                external_tools_mode,
                audit_mode,
                supervisor_policy,
            ),
        })
    return runs


def init_completed_runs_log():
    log_file = pathlib.Path("results") / "completed_runs.json"
    if log_file.exists():
        return
    
    runs_log = []
    if DEFAULT_RUNS_ROOT.exists():
        for p in iter_run_dirs(DEFAULT_RUNS_ROOT):
            result_file = p / "result.json"
            if result_file.exists():
                mtime = result_file.stat().st_mtime
                runs_log.append({
                    "run_id": p.name,
                    "status": "succeeded",
                    "timestamp": mtime
                })
    
    # Sort by timestamp
    runs_log.sort(key=lambda x: x["timestamp"])
    
    log_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(log_file, "w", encoding="utf-8") as f:
            json.dump(runs_log, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.error(f"Failed to initialize completed_runs.json: {e}")


def log_run_completion(run_id: str, status: str, end_time: float):
    log_file = pathlib.Path("results") / "completed_runs.json"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    
    runs_log = []
    if log_file.exists():
        try:
            with open(log_file, "r", encoding="utf-8") as f:
                runs_log = json.load(f)
        except Exception as e:
            logger.error(f"Failed to load completed_runs.json: {e}")
            
    runs_log.append({
        "run_id": run_id,
        "status": status,
        "timestamp": end_time
    })
    
    try:
        with open(log_file, "w", encoding="utf-8") as f:
            json.dump(runs_log, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.error(f"Failed to save completed_runs.json: {e}")


def remove_run_from_log(run_id: str):
    log_file = pathlib.Path("results") / "completed_runs.json"
    if log_file.exists():
        try:
            with open(log_file, "r", encoding="utf-8") as f:
                runs_log = json.load(f)
            runs_log = [r for r in runs_log if r.get("run_id") != run_id]
            with open(log_file, "w", encoding="utf-8") as f:
                json.dump(runs_log, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Failed to remove run {run_id} from completed_runs.json: {e}")


def get_hourly_runs() -> List[Dict[str, Any]]:
    log_file = pathlib.Path("results") / "completed_runs.json"
    runs_log = []
    if log_file.exists():
        try:
            with open(log_file, "r", encoding="utf-8") as f:
                runs_log = json.load(f)
        except Exception as e:
            logger.error(f"Failed to load completed_runs.json: {e}")
            
    import datetime
    local_now = datetime.datetime.now()
    buckets = []
    
    for i in range(23, -1, -1):
        dt = local_now - datetime.timedelta(hours=i)
        start_dt = dt.replace(minute=0, second=0, microsecond=0)
        end_dt = start_dt + datetime.timedelta(hours=1)
        
        start_ts = start_dt.timestamp()
        end_ts = end_dt.timestamp()
        
        count = 0
        for run in runs_log:
            ts = run.get("timestamp")
            if ts and start_ts <= ts < end_ts:
                count += 1
                
        label = start_dt.strftime("%H:00")
        buckets.append({
            "label": label,
            "count": count,
            "start_ts": start_ts,
            "end_ts": end_ts
        })
        
    return buckets


async def _broadcast_state():
    if not _ws_connections:
        return
    loop = asyncio.get_running_loop()
    stats = await loop.run_in_executor(_aux_executor, calculate_global_stats)
    hourly_runs = await loop.run_in_executor(_aux_executor, get_hourly_runs)
    llm_latency_series = await loop.run_in_executor(_aux_executor, llm_latency.series)
    state_payload = {
        "concurrency": _concurrency_limit,
        "queue_size": len(_queue),
        "task_states": list(_task_states.values()),
        "stats": stats,
        "exceptions": _exceptions_log,
        "providers": _providers,
        "amap_keys": _amap_keys,
        "hourly_runs": hourly_runs,
        "llm_latency": llm_latency_series
    }
    dead_conns = set()
    for ws in _ws_connections:
        try:
            await ws.send_json(state_payload)
        except Exception:
            dead_conns.add(ws)
    if dead_conns:
        _ws_connections.difference_update(dead_conns)


def calculate_global_stats() -> Dict[str, Any]:
    gt = load_ground_truth()
    all_distances = []
    best_distances_per_image = {}

    total_tokens = 0
    total_duration = 0.0
    runs_count = 0

    if DEFAULT_RUNS_ROOT.exists():
        try:
            for p in iter_run_dirs(DEFAULT_RUNS_ROOT):
                run_id = p.name
                result_file = p / "result.json"
                if result_file.exists():
                    cached = get_cached_run_result(run_id, result_file, gt)
                    if cached:
                        image_filename = cached["image_filename"]
                        dist = cached["distance"]
                        total_tokens += cached["tokens"]
                        
                        # Duration
                        if run_id in _task_states:
                            total_duration += _task_states[run_id].get("duration", 0.0)
                        
                        runs_count += 1

                        if dist is not None and image_filename in gt:
                            all_distances.append(dist)
                            # Best of run logic
                            if image_filename not in best_distances_per_image or dist < best_distances_per_image[image_filename]:
                                best_distances_per_image[image_filename] = dist
        except Exception as e:
            logger.error(f"Error scanning directories in calculate_global_stats: {e}")

    thresholds = [1, 25, 200, 750, 2500]
    avg_rates = {}
    best_rates = {}

    for t in thresholds:
        # Average rate
        avg_rates[f"within_{t}km"] = (
            (sum(1 for d in all_distances if d <= t) / len(all_distances) * 100.0)
            if all_distances else 0.0
        )
        # Best of rate
        best_vals = list(best_distances_per_image.values())
        best_rates[f"within_{t}km"] = (
            (sum(1 for d in best_vals if d <= t) / len(best_vals) * 100.0)
            if best_vals else 0.0
        )

    flush_runs_index_if_dirty()
    return {
        "avg_accuracy": avg_rates,
        "best_accuracy": best_rates,
        "average_tokens": total_tokens / runs_count if runs_count else 0,
        "average_duration": total_duration / runs_count if runs_count else 0.0,
        "total_runs": runs_count
    }


def _update_task_progress(run_id: str, current_round: int):
    with _state_lock:
        if run_id in _task_states:
            _task_states[run_id]["progress"] = current_round
            _task_states[run_id]["last_progress_time"] = time.time()
    if _main_loop:
        asyncio.run_coroutine_threadsafe(_broadcast_state(), _main_loop)


def _is_recoverable_task_error(error: Any) -> bool:
    """Return True for transient upstream/network failures safe to resume."""

    text = f"{type(error).__name__}: {error}".casefold()
    return any(
        marker in text
        for marker in (
            "connection error",
            "apiconnectionerror",
            "server disconnected",
            "connection reset",
            "connection refused",
            "temporarily unavailable",
            "rate limit",
            "too many requests",
            "bad gateway",
            "service unavailable",
            "gateway timeout",
            "502",
            "503",
            "504",
        )
    )


async def _requeue_after_recoverable_error(run_id: str, delay_seconds: float):
    await asyncio.sleep(max(0.0, delay_seconds))
    with _state_lock:
        state = _task_states.get(run_id)
        if not state or state.get("status") != "retrying":
            return
        state["status"] = "queued"
        state["start_time"] = 0.0
        state["end_time"] = 0.0
        state["last_progress_time"] = 0.0
        if run_id not in _queue:
            _queue.append(run_id)
    await _broadcast_state()


def _schedule_recoverable_retry(
    run_id: str,
    error: Any,
    checkpoint_file: pathlib.Path,
) -> bool:
    """Schedule bounded checkpoint resume; pause instead of losing the run."""

    if not checkpoint_file.exists() or not _is_recoverable_task_error(error):
        return False
    state = _task_states.get(run_id)
    if state is None:
        return False
    retry_count = int(state.get("recoverable_retry_count") or 0) + 1
    state["recoverable_retry_count"] = retry_count
    state["last_recoverable_error"] = str(error)
    state["end_time"] = time.time()
    state["duration"] = state["end_time"] - float(state.get("start_time") or state["end_time"])

    if retry_count > _recoverable_retry_limit:
        state["status"] = "paused"
        state["error"] = (
            f"Transient provider error persisted after {_recoverable_retry_limit} "
            f"automatic checkpoint retries: {error}"
        )
        with _state_lock:
            _paused_runs.add(run_id)
        logger.error("Task %s exhausted recoverable retries; paused", run_id)
        return True

    delay = _recoverable_retry_base_seconds * (2 ** (retry_count - 1))
    state["status"] = "retrying"
    state["error"] = str(error)
    state["retry_at"] = time.time() + delay
    logger.warning(
        "Task %s hit transient provider error; checkpoint retry %d/%d in %.1fs: %s",
        run_id,
        retry_count,
        _recoverable_retry_limit,
        delay,
        error,
    )
    asyncio.create_task(_requeue_after_recoverable_error(run_id, delay))
    return True


def _task_watchdog_reason(task_state: Dict[str, Any], now: float) -> str:
    start_time = float(task_state.get("start_time") or 0.0)
    if start_time <= 0:
        return ""
    runtime = now - start_time
    last_progress = float(task_state.get("last_progress_time") or start_time)
    idle_time = now - last_progress
    if _task_max_runtime_seconds > 0 and runtime > _task_max_runtime_seconds:
        return (
            f"maximum runtime {runtime:.1f}s exceeded "
            f"({_task_max_runtime_seconds:.0f}s limit)"
        )
    if _task_stall_timeout_seconds > 0 and idle_time > _task_stall_timeout_seconds:
        return (
            f"no checkpoint progress for {idle_time:.1f}s "
            f"({_task_stall_timeout_seconds:.0f}s stall limit)"
        )
    return ""


def _render_run_visualization(run_id: str, run_dir: pathlib.Path):
    """Render the evolution visualization (HTML/PNG/MD) into the run's folder.

    Invoked after a run succeeds. Runs ``visualize_evolution.py`` as a
    subprocess so matplotlib rendering stays off the server's event loop and
    avoids pyplot thread-safety issues under concurrent runs. Any failure is
    logged only and never affects the run's success state.
    """
    evolution_log = run_dir / "evolution_log.json"
    result_json = run_dir / "result.json"
    if not evolution_log.exists() or not result_json.exists():
        logger.warning(
            f"[Viz] Skipping {run_id}: missing "
            f"evolution_log.json={evolution_log.exists()} "
            f"result.json={result_json.exists()}"
        )
        return

    # evolution_log.json carries the rounds; result.json is the companion used
    # to attach per-round overlays. Run-folder filenames (result.json /
    # evolution_log.json) do not match the *_result.json sidecar convention, so
    # the companion is passed explicitly via -c.
    cmd = [
        sys.executable, "visualize_evolution.py",
        "-l", str(evolution_log),
        "-c", str(result_json),
        "-o", str(run_dir),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        logger.error(f"[Viz] {run_id} visualization timed out after 300s")
        return
    except Exception as e:
        logger.error(f"[Viz] {run_id} visualization failed to launch: {e}")
        return

    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-2000:]
        logger.error(f"[Viz] {run_id} visualization exited {proc.returncode}: {tail}")
    else:
        logger.info(f"[Viz] {run_id} visualization saved to {run_dir}")


async def _run_task_thread(run_id: str):
    """Run one task in the platform process."""
    ts = _task_states[run_id]
    ts["status"] = "running"
    ts["start_time"] = time.time()
    ts["last_progress_time"] = ts["start_time"]
    ts["error"] = None
    ts["last_progress_time"] = ts["start_time"]
    ts["error"] = None
    await _broadcast_state()

    image_filename = ts["image_filename"]
    image_path = f"benchmark/GeoVerdict-Bench/images/{image_filename}"
    run_dir = _run_dir_for_task(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    output_file = run_dir / "result.json"
    checkpoint_file = run_dir / "checkpoint.json"
    evolution_log_path = run_dir / "evolution_log.json"

    try:
        coordinator = BenchmarkCoordinator(
            run_id=run_id,
            on_progress_callback=_update_task_progress,
            local_evidence_mode=ts.get(
                "local_evidence_mode", LOCAL_EVIDENCE_MODE_DETECTOR_SLICING
            ),
            evidential_state_mode=ts.get(
                "evidential_state_mode", EVIDENTIAL_STATE_MODE_CSG
            ),
            hierarchical_reasoning_mode=ts.get(
                "hierarchical_reasoning_mode",
                HIERARCHICAL_REASONING_MODE_REVOCABLE,
            ),
            vision_target_parts=ts.get(
                "vision_target_parts", _default_vision_target_parts
            ),
            external_tools_mode=ts.get(
                "external_tools_mode", EXTERNAL_TOOLS_MODE_FULL
            ),
            audit_mode=ts.get("audit_mode", AUDIT_MODE_ENABLED),
            supervisor_policy=ts.get(
                "supervisor_policy", SUPERVISOR_POLICY_LLM
            ),
            supervisor_random_seed=int(
                ts.get("supervisor_random_seed", 0) or 0
            ),
        )
        _active_coordinators[run_id] = coordinator
        results = await coordinator.execute_workflow(
            IMG_ID=pathlib.Path(image_filename).stem,
            image_path=image_path,
            checkpoint_path=str(checkpoint_file),
            auto_resume=True,
        )
        _apply_post_inference_coordinate_conversion(results)

        # Atomically write result.json.
        tmp_path = output_file.with_name(output_file.name + ".tmp")
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(make_json_safe(results), f, ensure_ascii=False, indent=2)
            tmp_path.replace(output_file)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise

        # Atomically write evolution_log.json.
        evolution_log = coordinator.build_evolution_log(results)
        evo_tmp = evolution_log_path.with_name(evolution_log_path.name + ".tmp")
        try:
            with open(evo_tmp, "w", encoding="utf-8") as f:
                json.dump(make_json_safe(evolution_log), f, ensure_ascii=False, indent=2)
            evo_tmp.replace(evolution_log_path)
        except Exception:
            if evo_tmp.exists():
                evo_tmp.unlink()
            raise

        # Clear checkpoint on success.
        if checkpoint_file.exists():
            checkpoint_file.unlink()
        failure_log = run_dir / "run_failure.log"
        if failure_log.exists():
            failure_log.unlink()

        # Compute metrics.
        coords = extract_predicted_coordinates(results)
        dist = None
        if coords:
            gt = load_ground_truth()
            if image_filename in gt:
                t_lat, t_lon, _ = gt[image_filename]
                dist = calculate_haversine_distance(coords[0], coords[1], t_lat, t_lon)

        ts["status"] = "succeeded"
        ts["end_time"] = time.time()
        ts["duration"] = ts["end_time"] - ts["start_time"]
        ts["predicted_lat"] = coords[0] if coords else None
        ts["predicted_lon"] = coords[1] if coords else None
        ts["distance"] = dist

        meta = results.get("metadata") or {}
        token_usage = meta.get("token_usage") or {}
        ts["tokens"] = token_usage.get("totals", {}).get("total_tokens", 0)

        _put_run_index(run_id, {
            "image_filename": image_filename,
            "predicted_lat": coords[0] if coords else None,
            "predicted_lon": coords[1] if coords else None,
            "tokens": ts["tokens"],
            "local_evidence_mode": ts.get(
                "local_evidence_mode", LOCAL_EVIDENCE_MODE_DETECTOR_SLICING
            ),
            "evidential_state_mode": ts.get(
                "evidential_state_mode", EVIDENTIAL_STATE_MODE_CSG
            ),
            "hierarchical_reasoning_mode": ts.get(
                "hierarchical_reasoning_mode",
                HIERARCHICAL_REASONING_MODE_REVOCABLE,
            ),
            "external_tools_mode": ts.get(
                "external_tools_mode", EXTERNAL_TOOLS_MODE_FULL
            ),
            "audit_mode": ts.get("audit_mode", AUDIT_MODE_ENABLED),
            "supervisor_policy": ts.get(
                "supervisor_policy", SUPERVISOR_POLICY_LLM
            ),
            "supervisor_random_seed": int(
                ts.get("supervisor_random_seed", 0) or 0
            ),
            "experiment_variant": classify_experiment_variant(
                ts.get("local_evidence_mode", LOCAL_EVIDENCE_MODE_DETECTOR_SLICING),
                ts.get("evidential_state_mode", EVIDENTIAL_STATE_MODE_CSG),
                ts.get(
                    "hierarchical_reasoning_mode",
                    HIERARCHICAL_REASONING_MODE_REVOCABLE,
                ),
                ts.get("external_tools_mode", EXTERNAL_TOOLS_MODE_FULL),
                ts.get("audit_mode", AUDIT_MODE_ENABLED),
                ts.get("supervisor_policy", SUPERVISOR_POLICY_LLM),
            ),
        })
        save_runs_index()

        log_run_completion(run_id, "succeeded", ts["end_time"])

        # Render visualization through the auxiliary executor.
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(_aux_executor, _render_run_visualization, run_id, run_dir)

    except TaskPausedException:
        logger.info(f"Task {run_id} successfully paused.")
        ts["status"] = "paused"
        ts["end_time"] = time.time()
        ts["duration"] = ts["end_time"] - ts["start_time"]
    except asyncio.CancelledError:
        pause_reason = ts.get("watchdog_reason") or "watchdog timeout"
        logger.info(f"Task {run_id} was cancelled due to {pause_reason}. Actively pausing.")
        ts["status"] = "paused"
        ts["error"] = pause_reason
        ts["end_time"] = time.time()
        ts["duration"] = ts["end_time"] - ts["start_time"]
        with _state_lock:
            _paused_runs.add(run_id)
    except Exception as e:
        logger.error(f"Task {run_id} failed: {e}", exc_info=True)
        if not _schedule_recoverable_retry(run_id, e, checkpoint_file):
            ts["status"] = "failed"
            ts["error"] = str(e)
            ts["end_time"] = time.time()
            ts["duration"] = ts["end_time"] - ts["start_time"]
            add_exception_alert(run_id, str(e))
            log_run_completion(run_id, "failed", ts["end_time"])
            try:
                import traceback as _tb
                failure_log = run_dir / "run_failure.log"
                with open(failure_log, "w", encoding="utf-8") as f:
                    f.write(f"run_id: {run_id}\n")
                    f.write(f"image: {image_filename}\n")
                    f.write(f"failed_at: {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
                    f.write(f"error: {e}\n")
                    f.write("\n--- traceback ---\n")
                    f.write(_tb.format_exc())
            except Exception as log_e:
                logger.error(f"Failed to write run_failure.log for {run_id}: {log_e}")
    finally:
        _active_coordinators.pop(run_id, None)
        await _broadcast_state()


async def _run_task(run_id: str):
    """Dispatch a run according to ``BENCHMARK_EXEC_MODE``."""
    if _exec_mode == "process":
        return await _run_task_process(run_id)
    return await _run_task_thread(run_id)


async def _run_task_process(run_id: str):
    ts = _task_states[run_id]
    ts["status"] = "running"
    ts["start_time"] = time.time()
    await _broadcast_state()

    image_filename = ts["image_filename"]
    image_path = f"benchmark/GeoVerdict-Bench/images/{image_filename}"
    run_dir = _run_dir_for_task(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    output_file = run_dir / "result.json"
    checkpoint_file = run_dir / "checkpoint.json"

    evolution_log_path = run_dir / "evolution_log.json"

    try:
        # Subprocess mode keeps each run behind a separate process boundary.
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-u", "benchmark_worker.py",
            "--run-id", run_id,
            "--image", image_path,
            "--image-id", pathlib.Path(image_filename).stem,
            "--run-dir", str(run_dir),
            "--checkpoint", str(checkpoint_file),
            "--output", str(output_file),
            "--evolution-log", str(evolution_log_path),
            "--local-evidence-mode", ts.get(
                "local_evidence_mode", LOCAL_EVIDENCE_MODE_DETECTOR_SLICING
            ),
            "--evidential-state-mode", ts.get(
                "evidential_state_mode", EVIDENTIAL_STATE_MODE_CSG
            ),
            "--hierarchical-reasoning-mode", ts.get(
                "hierarchical_reasoning_mode",
                HIERARCHICAL_REASONING_MODE_REVOCABLE,
            ),
            "--vision-target-parts", str(
                ts.get("vision_target_parts", _default_vision_target_parts)
            ),
            "--external-tools-mode", ts.get(
                "external_tools_mode", EXTERNAL_TOOLS_MODE_FULL
            ),
            "--audit-mode", ts.get("audit_mode", AUDIT_MODE_ENABLED),
            "--supervisor-policy", ts.get(
                "supervisor_policy", SUPERVISOR_POLICY_LLM
            ),
            "--supervisor-random-seed", str(
                int(ts.get("supervisor_random_seed", 0) or 0)
            ),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        _active_procs[run_id] = proc
        logger.info(f"[{run_id}] worker subprocess started (pid={proc.pid})")

        # Drain worker stdout so progress sentinels and logs arrive promptly.
        while True:
            line_bytes = await proc.stdout.readline()
            if not line_bytes:
                break
            line = line_bytes.decode("utf-8", errors="replace").rstrip("\n")
            if line.startswith("__PROGRESS__:"):
                try:
                    round_no = int(line.split(":", 1)[1])
                    _update_task_progress(run_id, round_no)
                except Exception:
                    pass
                continue
            if line == "__DONE__" or line.startswith("__FAILED__"):
                continue
            print(f"[{run_id[:16]}] {line}", flush=True)

        returncode = await proc.wait()

        if returncode == 0:
            # The worker has written artifacts and cleared the checkpoint.
            try:
                with open(output_file, "r", encoding="utf-8") as f:
                    results = json.load(f)
            except Exception as e:
                logger.error(f"[{run_id}] failed to read result.json: {e}")
                raise
            _apply_post_inference_coordinate_conversion(results)
            tmp_path = output_file.with_name(output_file.name + ".tmp")
            try:
                with open(tmp_path, "w", encoding="utf-8") as f:
                    json.dump(make_json_safe(results), f, ensure_ascii=False, indent=2)
                tmp_path.replace(output_file)
            except Exception:
                if tmp_path.exists():
                    tmp_path.unlink()
                raise

            coords = extract_predicted_coordinates(results)
            dist = None
            if coords:
                gt = load_ground_truth()
                if image_filename in gt:
                    t_lat, t_lon, _ = gt[image_filename]
                    dist = calculate_haversine_distance(coords[0], coords[1], t_lat, t_lon)

            ts["status"] = "succeeded"
            ts["end_time"] = time.time()
            ts["duration"] = ts["end_time"] - ts["start_time"]
            ts["predicted_lat"] = coords[0] if coords else None
            ts["predicted_lon"] = coords[1] if coords else None
            ts["distance"] = dist

            meta = results.get("metadata") or {}
            token_usage = meta.get("token_usage") or {}
            ts["tokens"] = token_usage.get("totals", {}).get("total_tokens", 0)
            failure_log = run_dir / "run_failure.log"
            if failure_log.exists():
                failure_log.unlink()

            # Incrementally update the disk index for the new run.
            _put_run_index(run_id, {
                "image_filename": image_filename,
                "predicted_lat": coords[0] if coords else None,
                "predicted_lon": coords[1] if coords else None,
                "tokens": ts["tokens"],
                "local_evidence_mode": ts.get(
                    "local_evidence_mode", LOCAL_EVIDENCE_MODE_DETECTOR_SLICING
                ),
                "evidential_state_mode": ts.get(
                    "evidential_state_mode", EVIDENTIAL_STATE_MODE_CSG
                ),
                "hierarchical_reasoning_mode": ts.get(
                    "hierarchical_reasoning_mode",
                    HIERARCHICAL_REASONING_MODE_REVOCABLE,
                ),
                "external_tools_mode": ts.get(
                    "external_tools_mode", EXTERNAL_TOOLS_MODE_FULL
                ),
                "audit_mode": ts.get("audit_mode", AUDIT_MODE_ENABLED),
                "supervisor_policy": ts.get(
                    "supervisor_policy", SUPERVISOR_POLICY_LLM
                ),
                "supervisor_random_seed": int(
                    ts.get("supervisor_random_seed", 0) or 0
                ),
                "experiment_variant": classify_experiment_variant(
                    ts.get("local_evidence_mode", LOCAL_EVIDENCE_MODE_DETECTOR_SLICING),
                    ts.get("evidential_state_mode", EVIDENTIAL_STATE_MODE_CSG),
                    ts.get(
                        "hierarchical_reasoning_mode",
                        HIERARCHICAL_REASONING_MODE_REVOCABLE,
                    ),
                    ts.get("external_tools_mode", EXTERNAL_TOOLS_MODE_FULL),
                    ts.get("audit_mode", AUDIT_MODE_ENABLED),
                    ts.get("supervisor_policy", SUPERVISOR_POLICY_LLM),
                ),
            })
            save_runs_index()

            log_run_completion(run_id, "succeeded", ts["end_time"])

            # Visualization remains in the parent process via the auxiliary executor.
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(_aux_executor, _render_run_visualization, run_id, run_dir)

        elif run_id in _killed_runs:
            # Watchdog or pause killed the worker; keep the checkpoint resumable.
            logger.info(f"[{run_id}] worker killed (watchdog/pause) -> paused")
            ts["status"] = "paused"
            ts["error"] = ts.get("watchdog_reason")
            ts["end_time"] = time.time()
            ts["duration"] = ts["end_time"] - ts["start_time"]
            with _state_lock:
                _paused_runs.add(run_id)
        else:
            # Worker exited non-zero; read run_failure.log for details.
            err_msg = f"worker exited code={returncode}"
            failure_log = run_dir / "run_failure.log"
            try:
                if failure_log.exists():
                    err_msg = failure_log.read_text(encoding="utf-8")[-2000:]
            except Exception:
                pass
            logger.error(f"[{run_id}] {err_msg}")
            if not _schedule_recoverable_retry(run_id, err_msg, checkpoint_file):
                ts["status"] = "failed"
                ts["error"] = err_msg
                ts["end_time"] = time.time()
                ts["duration"] = ts["end_time"] - ts["start_time"]
                add_exception_alert(run_id, err_msg)
                log_run_completion(run_id, "failed", ts["end_time"])
    except Exception as e:
        logger.error(f"Task {run_id} failed: {e}", exc_info=True)
        if not _schedule_recoverable_retry(run_id, e, checkpoint_file):
            ts["status"] = "failed"
            ts["error"] = str(e)
            ts["end_time"] = time.time()
            ts["duration"] = ts["end_time"] - ts["start_time"]
            add_exception_alert(run_id, str(e))
            log_run_completion(run_id, "failed", ts["end_time"])
    finally:
        _active_procs.pop(run_id, None)
        _killed_runs.discard(run_id)
        await _broadcast_state()


async def _queue_loop():
    active_tasks: Dict[str, asyncio.Task] = {}
    while True:
        try:
            # 1. Clean done tasks & check timeouts
            now = time.time()
            done_runs = []
            for rid, t in list(active_tasks.items()):
                if t.done():
                    done_runs.append(rid)
                else:
                    ts = _task_states.get(rid)
                    if ts and ts.get("status") == "running" and ts.get("start_time"):
                        watchdog_reason = _task_watchdog_reason(ts, now)
                        if watchdog_reason:
                            ts["watchdog_reason"] = watchdog_reason
                            if _exec_mode == "process":
                                logger.warning(
                                    "Task %s watchdog triggered: %s. Killing worker subprocess.",
                                    rid,
                                    watchdog_reason,
                                )
                                _killed_runs.add(rid)
                                proc = _active_procs.get(rid)
                                if proc is not None:
                                    proc.kill()
                            else:
                                logger.warning(
                                    "Task %s watchdog triggered: %s. Cancelling (thread mode).",
                                    rid,
                                    watchdog_reason,
                                )
                                t.cancel()

            for rid in done_runs:
                active_tasks.pop(rid)

            # 2. Add tasks if slots available
            while len(active_tasks) < _concurrency_limit and _queue:
                next_run = _queue.pop(0)
                # Skip if deleted/cancelled
                if next_run not in _task_states or _task_states[next_run]["status"] == "paused":
                    continue
                task = asyncio.create_task(_run_task(next_run))
                active_tasks[next_run] = task
        except Exception as e:
            logger.error(f"Queue loop error: {e}", exc_info=True)
        await asyncio.sleep(0.5)


def auto_queue_unrun_images(
    local_evidence_mode: str = LOCAL_EVIDENCE_MODE_DETECTOR_SLICING,
    evidential_state_mode: str = EVIDENTIAL_STATE_MODE_CSG,
    hierarchical_reasoning_mode: str = HIERARCHICAL_REASONING_MODE_REVOCABLE,
    external_tools_mode: str = EXTERNAL_TOOLS_MODE_FULL,
    audit_mode: str = AUDIT_MODE_ENABLED,
    supervisor_policy: str = SUPERVISOR_POLICY_LLM,
    supervisor_random_seed: int = 0,
) -> int:
    """Queue every benchmark image that has no execution records yet.

    Returns the number of images added to the queue. Triggered on demand via
    the /api/queue_unrun endpoint (no longer called automatically at startup).
    """
    images_dir = pathlib.Path("benchmark") / "images"
    if not images_dir.exists():
        return 0

    unrun_filenames = []

    for p in sorted(images_dir.glob("*")):
        if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            filename = p.name
            image_id = p.stem

            # Check if there are any folders matching {image_id}_run_*
            has_records = False
            for run_folder in matching_run_dirs(image_id, DEFAULT_RUNS_ROOT):
                if (
                    _run_local_evidence_mode(run_folder)
                    == local_evidence_mode
                    and _run_evidential_state_mode(run_folder)
                    == evidential_state_mode
                    and _run_hierarchical_reasoning_mode(run_folder)
                    == hierarchical_reasoning_mode
                    and _run_external_tools_mode(run_folder)
                    == external_tools_mode
                    and _run_dispatch_config(run_folder)
                    == (
                        audit_mode,
                        supervisor_policy,
                        supervisor_random_seed,
                    )
                ):
                    has_records = True
                    break

            if not has_records:
                unrun_filenames.append(filename)

    if not unrun_filenames:
        logger.info("[AutoQueue] No unrun images found.")
        return 0

    logger.info(f"[AutoQueue] Found {len(unrun_filenames)} images with no execution records. Adding to queue...")
    now_ts = int(time.time())
    for idx, fname in enumerate(unrun_filenames):
        image_id = pathlib.Path(fname).stem
        run_id = _build_benchmark_run_id(
            image_id,
            now_ts + idx,
            local_evidence_mode,
            evidential_state_mode,
            hierarchical_reasoning_mode,
            5,
            external_tools_mode,
            audit_mode,
            supervisor_policy,
            supervisor_random_seed,
        )

        with _state_lock:
            _task_states[run_id] = {
                "run_id": run_id,
                "image_filename": fname,
                "local_evidence_mode": local_evidence_mode,
                "evidential_state_mode": evidential_state_mode,
                "hierarchical_reasoning_mode": hierarchical_reasoning_mode,
                "external_tools_mode": external_tools_mode,
                "audit_mode": audit_mode,
                "supervisor_policy": supervisor_policy,
                "supervisor_random_seed": supervisor_random_seed,
                "vision_target_parts": 5,
                "experiment_variant": classify_experiment_variant(
                    local_evidence_mode,
                    evidential_state_mode,
                    hierarchical_reasoning_mode,
                    external_tools_mode,
                    audit_mode,
                    supervisor_policy,
                ),
                "status": "queued",
                "progress": 0,
                "start_time": 0.0,
                "end_time": 0.0,
                "duration": 0.0,
                "tokens": 0,
                "predicted_lat": None,
                "predicted_lon": None,
                "distance": None,
                "error": None
            }
            if run_id not in _queue:
                _queue.append(run_id)
    logger.info(f"[AutoQueue] Successfully queued {len(unrun_filenames)} images.")
    return len(unrun_filenames)


def _cleanup_empty_run_dirs() -> int:
    """Remove empty run directories left by interrupted startup attempts."""
    if not DEFAULT_RUNS_ROOT.exists():
        return 0
    removed = 0
    try:
        for p in iter_run_dirs(DEFAULT_RUNS_ROOT):
            try:
                if not any(p.iterdir()):
                    p.rmdir()
                    removed += 1
                    logger.info(f"[startup] removed empty run dir: {p.name}")
            except Exception as e:
                logger.warning(f"[startup] failed to check/remove {p.name}: {e}")
    except Exception as e:
        logger.warning(f"[startup] cleanup_empty_run_dirs error: {e}")
    return removed


@app.on_event("startup")
async def startup_event():
    global _main_loop
    _main_loop = asyncio.get_running_loop()
    ensure_run_buckets(DEFAULT_RUNS_ROOT)
    # Remove empty run folders left by the previous process.
    removed = _cleanup_empty_run_dirs()
    if removed:
        logger.info(f"[startup] cleaned {removed} empty run dir(s)")
    llm_latency.mark_startup()
    load_providers()
    set_active_providers(_providers)
    load_amap_keys()
    init_completed_runs_log()
    # Load the disk index before first dashboard reads.
    load_runs_index()
    # Rebuild missing index entries in the background without blocking startup.
    threading.Thread(target=rebuild_runs_index_background, daemon=True, name="runs_index_rebuild").start()
    # Unrun images are no longer auto-queued at startup — the dashboard's
    # "Queue All Unrun Images" button triggers it on demand instead.
    asyncio.create_task(_queue_loop())


@app.get("/")
def get_dashboard():
    html_path = pathlib.Path(__file__).parent / "benchmark_platform.html"
    if html_path.exists():
        return HTMLResponse(html_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h3>Error: benchmark_platform.html not found!</h3>")


@app.get("/api/hourly_runs")
def get_hourly_runs_endpoint():
    return get_hourly_runs()


@app.get("/api/llm_latency")
def get_llm_latency_endpoint():
    return llm_latency.series()


@app.get("/api/images")
def get_images():
    images_dir = pathlib.Path("benchmark") / "images"
    
    runs_by_image = {}
    if DEFAULT_RUNS_ROOT.exists():
        try:
            for p in iter_run_dirs(DEFAULT_RUNS_ROOT):
                image_id = p.name.split("_run_")[0]
                runs_by_image.setdefault(image_id, []).append(p)
        except Exception as e:
            logger.error(f"Failed to scan runs directory: {e}")
            
    images = []
    gt = load_ground_truth()
    if images_dir.exists():
        try:
            for p in sorted(images_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    filename = p.name
                    image_id = p.stem
                    lat, lon, addr = gt.get(filename, (None, None, ""))
                    
                    run_paths = runs_by_image.get(image_id, [])
                    runs = get_runs_for_image(filename, gt, run_paths)
                    
                    images.append({
                        "filename": filename,
                        "thumbnail_url": f"/images_static/{filename}",
                        "true_lat": lat,
                        "true_lon": lon,
                        "true_address": addr,
                        "runs": runs
                    })
        except Exception as e:
            logger.error(f"Error listing images: {e}")
    flush_runs_index_if_dirty()
    return images


@app.post("/api/run")
async def start_run(payload: Dict[str, Any]):
    filenames = payload.get("images") or []
    if not filenames:
        raise HTTPException(status_code=400, detail="No images specified")
    try:
        local_evidence_mode = normalize_local_evidence_mode(
            payload.get("local_evidence_mode")
        )
        evidential_state_mode = normalize_evidential_state_mode(
            payload.get("evidential_state_mode")
        )
        hierarchical_reasoning_mode = normalize_hierarchical_reasoning_mode(
            payload.get("hierarchical_reasoning_mode")
        )
        vision_target_parts = _normalize_vision_target_parts(
            payload.get("vision_target_parts")
        )
        external_tools_mode = normalize_external_tools_mode(
            payload.get("external_tools_mode")
        )
        audit_mode = normalize_audit_mode(payload.get("audit_mode"))
        supervisor_policy = normalize_supervisor_policy(
            payload.get("supervisor_policy")
        )
        supervisor_random_seed = int(
            payload.get("supervisor_random_seed", 0) or 0
        )
        if (
            external_tools_mode == EXTERNAL_TOOLS_MODE_DISABLED
            or audit_mode == AUDIT_MODE_DISABLED
            or supervisor_policy
            == SUPERVISOR_POLICY_UNIFORM_RANDOM_LEGAL
        ):
            vision_target_parts = 5
        _validate_external_tools_ablation_profile(
            local_evidence_mode=local_evidence_mode,
            evidential_state_mode=evidential_state_mode,
            hierarchical_reasoning_mode=hierarchical_reasoning_mode,
            vision_target_parts=vision_target_parts,
            external_tools_mode=external_tools_mode,
        )
        classify_experiment_variant(
            local_evidence_mode,
            evidential_state_mode,
            hierarchical_reasoning_mode,
            external_tools_mode,
            audit_mode,
            supervisor_policy,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    for fname in filenames:
        image_id = pathlib.Path(fname).stem
        run_id = _build_benchmark_run_id(
            image_id,
            int(time.time() * 1000),
            local_evidence_mode,
            evidential_state_mode,
            hierarchical_reasoning_mode,
            vision_target_parts,
            external_tools_mode,
            audit_mode,
            supervisor_policy,
            supervisor_random_seed,
        )
        
        paused_runs = []
        for p in matching_run_dirs(image_id, DEFAULT_RUNS_ROOT):
            if (
                (p / "checkpoint.json").exists()
                and not (p / "result.json").exists()
                and _checkpoint_local_evidence_mode(p / "checkpoint.json")
                == local_evidence_mode
                and _checkpoint_evidential_state_mode(p / "checkpoint.json")
                == evidential_state_mode
                and _checkpoint_hierarchical_reasoning_mode(p / "checkpoint.json")
                == hierarchical_reasoning_mode
                and _checkpoint_external_tools_mode(p / "checkpoint.json")
                == external_tools_mode
                and _checkpoint_vision_target_parts(p / "checkpoint.json")
                == vision_target_parts
                and _checkpoint_dispatch_config(p / "checkpoint.json")
                == (audit_mode, supervisor_policy, supervisor_random_seed)
            ):
                paused_runs.append(p.name)
        
        if paused_runs:
            run_id = sorted(paused_runs)[-1]
            if run_id in _paused_runs:
                _paused_runs.remove(run_id)

        # Resume is honest about its state: the task is re-queued (not running
        # yet). It becomes "running" only when _queue_loop dispatches it via
        # _run_task_* (which sets start_time and broadcasts). The frontend
        # optimistically flips the badge to QUEUED on click for instant feedback.
        with _state_lock:
            _task_states[run_id] = {
                "run_id": run_id,
                "image_filename": fname,
                "local_evidence_mode": local_evidence_mode,
                "evidential_state_mode": evidential_state_mode,
                "hierarchical_reasoning_mode": hierarchical_reasoning_mode,
                "external_tools_mode": external_tools_mode,
                "audit_mode": audit_mode,
                "supervisor_policy": supervisor_policy,
                "supervisor_random_seed": supervisor_random_seed,
                "vision_target_parts": vision_target_parts,
                "experiment_variant": classify_experiment_variant(
                    local_evidence_mode,
                    evidential_state_mode,
                    hierarchical_reasoning_mode,
                    external_tools_mode,
                    audit_mode,
                    supervisor_policy,
                ),
                "status": "queued",
                "progress": 0,
                "start_time": 0.0,
                "end_time": 0.0,
                "duration": 0.0,
                "tokens": 0,
                "predicted_lat": None,
                "predicted_lon": None,
                "distance": None,
                "error": None
            }
            if run_id not in _queue:
                _queue.append(run_id)

    await _broadcast_state()
    return {
        "status": "queued",
        "count": len(filenames),
        "local_evidence_mode": local_evidence_mode,
        "evidential_state_mode": evidential_state_mode,
        "hierarchical_reasoning_mode": hierarchical_reasoning_mode,
        "external_tools_mode": external_tools_mode,
        "audit_mode": audit_mode,
        "supervisor_policy": supervisor_policy,
        "supervisor_random_seed": supervisor_random_seed,
        "vision_target_parts": vision_target_parts,
        "experiment_variant": classify_experiment_variant(
            local_evidence_mode,
            evidential_state_mode,
            hierarchical_reasoning_mode,
            external_tools_mode,
            audit_mode,
            supervisor_policy,
        ),
    }


@app.post("/api/queue_unrun")
async def queue_unrun_images(payload: Optional[Dict[str, Any]] = None):
    # On-demand trigger for auto-queueing every image with no execution
    # records. This used to run at startup; it is now a manual action so the
    # server doesn't flood the queue without an explicit user request.
    try:
        local_evidence_mode = normalize_local_evidence_mode(
            (payload or {}).get("local_evidence_mode")
        )
        evidential_state_mode = normalize_evidential_state_mode(
            (payload or {}).get("evidential_state_mode")
        )
        hierarchical_reasoning_mode = normalize_hierarchical_reasoning_mode(
            (payload or {}).get("hierarchical_reasoning_mode")
        )
        external_tools_mode = normalize_external_tools_mode(
            (payload or {}).get("external_tools_mode")
        )
        audit_mode = normalize_audit_mode((payload or {}).get("audit_mode"))
        supervisor_policy = normalize_supervisor_policy(
            (payload or {}).get("supervisor_policy")
        )
        supervisor_random_seed = int(
            (payload or {}).get("supervisor_random_seed", 0) or 0
        )
        _validate_external_tools_ablation_profile(
            local_evidence_mode=local_evidence_mode,
            evidential_state_mode=evidential_state_mode,
            hierarchical_reasoning_mode=hierarchical_reasoning_mode,
            vision_target_parts=5,
            external_tools_mode=external_tools_mode,
        )
        classify_experiment_variant(
            local_evidence_mode,
            evidential_state_mode,
            hierarchical_reasoning_mode,
            external_tools_mode,
            audit_mode,
            supervisor_policy,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    loop = asyncio.get_running_loop()
    queued = await loop.run_in_executor(
        _aux_executor,
        auto_queue_unrun_images,
        local_evidence_mode,
        evidential_state_mode,
        hierarchical_reasoning_mode,
        external_tools_mode,
        audit_mode,
        supervisor_policy,
        supervisor_random_seed,
    )
    await _broadcast_state()
    return {
        "status": "queued",
        "queued": queued,
        "local_evidence_mode": local_evidence_mode,
        "evidential_state_mode": evidential_state_mode,
        "hierarchical_reasoning_mode": hierarchical_reasoning_mode,
        "external_tools_mode": external_tools_mode,
        "audit_mode": audit_mode,
        "supervisor_policy": supervisor_policy,
        "supervisor_random_seed": supervisor_random_seed,
        "experiment_variant": classify_experiment_variant(
            local_evidence_mode,
            evidential_state_mode,
            hierarchical_reasoning_mode,
            external_tools_mode,
            audit_mode,
            supervisor_policy,
        ),
    }


@app.post("/api/pause")
async def pause_run(payload: Dict[str, Any]):
    run_id = payload.get("run_id")
    if not run_id:
        raise HTTPException(status_code=400, detail="No run_id specified")
    
    with _state_lock:
        _paused_runs.add(run_id)
        if run_id in _queue:
            _queue.remove(run_id)
        if run_id in _task_states:
            _task_states[run_id]["status"] = "paused"

    # Process mode kills the worker; thread mode relies on cooperative pause checks.
    if _exec_mode == "process":
        proc = _active_procs.get(run_id)
        if proc is not None:
            _killed_runs.add(run_id)
            try:
                proc.kill()
            except Exception as e:
                logger.warning(f"Failed to kill worker for {run_id}: {e}")
            
    await _broadcast_state()
    return {"status": "paused", "run_id": run_id}


@app.post("/api/resume_all")
async def resume_all_paused():
    """Resume every paused task: both live ones in _task_states AND paused
    run dirs on disk that aren't tracked live (e.g. interrupted before/at a
    server restart, so they never made it into _task_states — they only
    surface in the image grid's historical trials).

    A run dir counts as paused/resumable when it has checkpoint.json but no
    result.json yet. We skip any that are actually live (running/queued) right
    now. For live tasks we preserve progress/tokens (they reflect the
    checkpoint the coordinator reloads); only timing fields reset so a queued
    task doesn't show a stale duration. The scheduler dispatches everything
    on the next _queue_loop tick (0.5s).
    """
    # Discover paused run dirs on disk and resolve their source image
    # filename — both touch the filesystem, so do it before taking the
    # state lock.
    disk_paused = []
    if DEFAULT_RUNS_ROOT.exists():
        for p in iter_run_dirs(DEFAULT_RUNS_ROOT):
            if (p / "checkpoint.json").exists() and not (p / "result.json").exists():
                fname = resolve_image_filename_for_run(p.name)
                if fname:
                    (
                        audit_mode,
                        supervisor_policy,
                        supervisor_random_seed,
                    ) = _checkpoint_dispatch_config(p / "checkpoint.json")
                    disk_paused.append(
                        (
                            p.name,
                            fname,
                            _checkpoint_local_evidence_mode(p / "checkpoint.json"),
                            _checkpoint_evidential_state_mode(p / "checkpoint.json"),
                            _checkpoint_hierarchical_reasoning_mode(p / "checkpoint.json"),
                            _checkpoint_vision_target_parts(p / "checkpoint.json"),
                            _checkpoint_external_tools_mode(p / "checkpoint.json"),
                            audit_mode,
                            supervisor_policy,
                            supervisor_random_seed,
                        )
                    )

    with _state_lock:
        resumed = []
        seen = set()
        # 1. Live paused tasks tracked in _task_states (in-flight session).
        for run_id, ts in list(_task_states.items()):
            if ts.get("status") != "paused" or run_id in seen:
                continue
            seen.add(run_id)
            _paused_runs.discard(run_id)
            ts["status"] = "queued"
            ts["start_time"] = 0.0
            ts["end_time"] = 0.0
            ts["duration"] = 0.0
            ts["error"] = None
            if run_id not in _queue:
                _queue.append(run_id)
            resumed.append(run_id)
        # 2. Paused run dirs on disk not tracked in _task_states (prior
        #    session / post-restart). Skip any that are live right now.
        for (
            run_id,
            fname,
            local_evidence_mode,
            evidential_state_mode,
            hierarchical_reasoning_mode,
            vision_target_parts,
            external_tools_mode,
            audit_mode,
            supervisor_policy,
            supervisor_random_seed,
        ) in disk_paused:
            if run_id in seen:
                continue
            ts = _task_states.get(run_id)
            if ts and ts.get("status") in ("running", "queued"):
                continue
            seen.add(run_id)
            _paused_runs.discard(run_id)
            _task_states[run_id] = {
                "run_id": run_id,
                "image_filename": fname,
                "local_evidence_mode": local_evidence_mode,
                "evidential_state_mode": evidential_state_mode,
                "hierarchical_reasoning_mode": hierarchical_reasoning_mode,
                "vision_target_parts": vision_target_parts,
                "external_tools_mode": external_tools_mode,
                "audit_mode": audit_mode,
                "supervisor_policy": supervisor_policy,
                "supervisor_random_seed": supervisor_random_seed,
                "experiment_variant": classify_experiment_variant(
                    local_evidence_mode,
                    evidential_state_mode,
                    hierarchical_reasoning_mode,
                    external_tools_mode,
                    audit_mode,
                    supervisor_policy,
                ),
                "status": "queued",
                "progress": 0,
                "start_time": 0.0,
                "end_time": 0.0,
                "duration": 0.0,
                "tokens": 0,
                "predicted_lat": None,
                "predicted_lon": None,
                "distance": None,
                "error": None,
            }
            if run_id not in _queue:
                _queue.append(run_id)
            resumed.append(run_id)
        # Orphan pause flags for runs we couldn't resurrect (no dir / no
        # resolvable image): just drop the flag — nothing to re-queue.
        for run_id in [r for r in list(_paused_runs) if r not in _task_states]:
            _paused_runs.discard(run_id)
    await _broadcast_state()
    return {"status": "resumed", "count": len(resumed), "run_ids": resumed}


@app.post("/api/concurrency")
async def update_concurrency(payload: Dict[str, Any]):
    global _concurrency_limit
    limit = int(payload.get("concurrency", 2))
    if limit < 1:
        limit = 1
    _concurrency_limit = limit
    await _broadcast_state()
    return {"concurrency": _concurrency_limit}


@app.post("/api/runs/delete")
async def delete_run(payload: Dict[str, Any]):
    run_id = payload.get("run_id")
    if not run_id:
        raise HTTPException(status_code=400, detail="No run_id specified")

    run_dir = find_run_dir(run_id, DEFAULT_RUNS_ROOT)
    loop = asyncio.get_running_loop()
    if run_dir is not None and run_dir.exists():
        try:
            import shutil
            await loop.run_in_executor(_aux_executor, shutil.rmtree, run_dir)
            
            with _state_lock:
                _task_states.pop(run_id, None)
                if run_id in _queue:
                    _queue.remove(run_id)
                _paused_runs.discard(run_id)
                _run_results_cache.pop(run_id, None)  # Remove from cache
            # Remove the deleted run from the disk index as well.
            _discard_run_index(run_id)

            await loop.run_in_executor(_aux_executor, remove_run_from_log, run_id)
            await loop.run_in_executor(_aux_executor, flush_runs_index_if_dirty)
            await _broadcast_state()
            return {"status": "deleted"}
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to delete directory: {e}")
    raise HTTPException(status_code=404, detail="Run directory not found")


@app.get("/api/providers")
def get_providers():
    return load_providers()


@app.post("/api/providers")
async def update_providers(payload: List[Dict[str, Any]]):
    save_providers(payload)
    await _broadcast_state()
    return {"status": "saved", "count": len(payload)}


@app.post("/api/providers/test")
async def test_provider(payload: Dict[str, Any]):
    model = payload.get("model")
    base_url = payload.get("base_url")
    api_key = payload.get("api_key")
    enable_thinking = False

    if not model or not base_url or not api_key:
        raise HTTPException(status_code=400, detail="Missing model, base_url or api_key")

    try:
        from langchain_openai import ChatOpenAI
        from langchain_core.messages import HumanMessage

        # Match benchmark runtime thinking-parameter materialization.
        extra_body, max_tokens_override = thinking_disable_params(model, enable_thinking)

        test_llm = ChatOpenAI(
            model=model,
            base_url=base_url,
            api_key=api_key,
            temperature=1.0,
            extra_body=extra_body or None,
            max_tokens=max_tokens_override,
            max_retries=1
        )
        
        t0 = time.time()
        loop = asyncio.get_running_loop()
        def run_call():
            return test_llm.invoke([HumanMessage(content="test")])
            
        await loop.run_in_executor(_aux_executor, run_call)
        t1 = time.time()
        latency = (t1 - t0) * 1000.0
        return {"success": True, "latency_ms": latency}
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.post("/api/prompt_logging")
def set_prompt_logging(payload: Dict[str, Any]):
    global _enable_prompt_logging
    _enable_prompt_logging = bool(payload.get("enable_logging", False))
    return {"enable_logging": _enable_prompt_logging}


@app.get("/api/prompt_logging")
def get_prompt_logging():
    return {"enable_logging": _enable_prompt_logging}


@app.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "DELETE"])
async def proxy_endpoint(request: Request, path: str):
    import prompt_proxy
    
    headers = dict(request.headers)
    upstream_base = headers.pop("x-upstream-base-url", None)
    if not upstream_base:
        upstream_base = prompt_proxy.UPSTREAM_URL
        
    headers.pop("host", None)
    headers.pop("content-length", None)
    
    base_clean = upstream_base.rstrip("/")
    path_clean = path.lstrip("/")
    url = f"{base_clean}/{path_clean}"
    
    body = await request.body()
    
    if path == "chat/completions" and request.method == "POST":
        prompt_proxy.ENABLE_LOGGING = _enable_prompt_logging
        try:
            req_json = json.loads(body)
            prompt_proxy.log_prompt(req_json)
        except Exception as e:
            logger.error(f"Failed to log prompt: {e}")
            
    req = prompt_proxy.client.build_request(
        method=request.method,
        url=url,
        headers=headers,
        content=body,
        params=request.query_params
    )
    
    r = await prompt_proxy.client.send(req, stream=True)
    
    exclude_headers = {
        "content-length",
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade"
    }
    response_headers = {k: v for k, v in r.headers.items() if k.lower() not in exclude_headers}
    
    from fastapi.responses import StreamingResponse
    return StreamingResponse(
        r.aiter_raw(),
        status_code=r.status_code,
        headers=response_headers
    )


@app.get("/api/amap_keys")
def get_amap_keys_endpoint():
    return load_amap_keys()


@app.post("/api/amap_keys")
async def update_amap_keys_endpoint(payload: List[str]):
    save_amap_keys(payload)
    await _broadcast_state()
    return {"status": "saved", "count": len(payload)}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    _ws_connections.add(websocket)
    try:
        loop = asyncio.get_running_loop()
        stats = await loop.run_in_executor(_aux_executor, calculate_global_stats)
        hourly_runs = await loop.run_in_executor(_aux_executor, get_hourly_runs)
        llm_latency_series = await loop.run_in_executor(_aux_executor, llm_latency.series)
        await websocket.send_json({
            "concurrency": _concurrency_limit,
            "queue_size": len(_queue),
            "task_states": list(_task_states.values()),
            "stats": stats,
            "exceptions": _exceptions_log,
            "providers": _providers,
            "amap_keys": _amap_keys,
            "hourly_runs": hourly_runs,
            "llm_latency": llm_latency_series
        })
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        _ws_connections.discard(websocket)


if __name__ == "__main__":
    print(f"exec_mode = {_exec_mode}", flush=True)
    # Preserve line-buffered output when stdout is redirected.
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    # Workers inherit the optional inference-service URL from the environment.
    os.environ.setdefault("OSINT_INFERENCE_URL", "http://127.0.0.1:8002")
    uvicorn.run("benchmark_platform:app", host="0.0.0.0", port=8001, reload=False)
