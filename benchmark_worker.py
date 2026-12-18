"""Run one benchmark task in a subprocess.

The parent platform consumes progress sentinels from stdout and reads the
result, evolution log, and checkpoint from the run directory.
"""
# Enable native crash diagnostics before importing modules that may load models.
import faulthandler
faulthandler.enable()

import argparse
import asyncio
import json
import os
import pathlib
import sys
import time
import traceback

from osint_agents.agents.langchain_supervisor_agent import LangChainSupervisorCoordinator
from osint_agents.utils.json_utils import make_json_safe
from osint_agents.utils.logger import get_logger, setup_logging

# Sentinels parsed by the parent's _drain_stdout. Keep them on a line by
# themselves so they never collide with normal log output.
PROGRESS_SENTINEL = "__PROGRESS__:"
DONE_SENTINEL = "__DONE__"
FAILED_SENTINEL = "__FAILED__:"

logger = get_logger("benchmark_worker")


class _WorkerCoordinator(LangChainSupervisorCoordinator):
    """Coordinator variant that reports workflow progress to the parent."""

    def __init__(self, run_id: str, **kwargs):
        super().__init__(**kwargs)
        self.run_id = run_id
        # Each benchmark run must perform its own segmentation.
        self._force_fresh_vision = True

    def _write_workflow_checkpoint(self, checkpoint_path, payload):
        super()._write_workflow_checkpoint(checkpoint_path, payload)
        try:
            runner = payload.get("runner") or {}
            current_round = max(0, runner.get("next_round", 1) - 1)
            print(f"{PROGRESS_SENTINEL}{current_round}", flush=True)
        except Exception as e:
            logger.warning(f"[{self.run_id}] progress report failed: {e}")


def _atomic_write(path: pathlib.Path, payload) -> None:
    """Write an artifact through a temporary file and atomic replacement."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(make_json_safe(payload), f, ensure_ascii=False, indent=2)
        tmp.replace(path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


async def _amain(args: argparse.Namespace):
    coord = _WorkerCoordinator(
        run_id=args.run_id,
        local_evidence_mode=args.local_evidence_mode,
        evidential_state_mode=args.evidential_state_mode,
        hierarchical_reasoning_mode=args.hierarchical_reasoning_mode,
        vision_target_parts=args.vision_target_parts,
        external_tools_mode=args.external_tools_mode,
        audit_mode=args.audit_mode,
        supervisor_policy=args.supervisor_policy,
        supervisor_random_seed=args.supervisor_random_seed,
    )
    results = await coord.execute_workflow(
        IMG_ID=args.image_id,
        image_path=args.image,
        checkpoint_path=args.checkpoint,
        auto_resume=True,
    )
    return coord, results


def main() -> None:
    parser = argparse.ArgumentParser(description="OSINT benchmark worker subprocess")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--image-id", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--evolution-log", required=True)
    parser.add_argument(
        "--local-evidence-mode",
        choices=("detector_semantic_slicing", "holistic"),
        default="detector_semantic_slicing",
    )
    parser.add_argument(
        "--evidential-state-mode",
        choices=(
            "csg",
            "chronological_structured_text",
            "chronological_structured_text_ablation2",
        ),
        default="csg",
    )
    parser.add_argument(
        "--hierarchical-reasoning-mode",
        choices=("revocable", "no_backtracking"),
        default="revocable",
    )
    parser.add_argument(
        "--external-tools-mode",
        choices=("full", "disabled"),
        default="full",
    )
    parser.add_argument(
        "--audit-mode",
        choices=("enabled", "disabled"),
        default="enabled",
    )
    parser.add_argument(
        "--supervisor-policy",
        choices=("llm", "uniform_random_legal"),
        default="llm",
    )
    parser.add_argument("--supervisor-random-seed", type=int, default=0)
    parser.add_argument("--vision-target-parts", type=int, default=5)
    args = parser.parse_args()

    run_dir = pathlib.Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    # The parent captures stdout live; run.log keeps the per-run record.
    setup_logging(level=os.getenv("OSINT_LOG_LEVEL", "INFO"), log_file=str(run_dir / "run.log"))

    try:
        coord, results = asyncio.run(_amain(args))

        # The parent reads these artifacts after a successful exit.
        _atomic_write(pathlib.Path(args.output), results)
        evolution_log = coord.build_evolution_log(results)
        _atomic_write(pathlib.Path(args.evolution_log), evolution_log)

        # Clear checkpoint on success (matches the in-process path's semantics).
        ckpt = pathlib.Path(args.checkpoint)
        if ckpt.exists():
            ckpt.unlink()

        logger.info(f"[{args.run_id}] worker done")
        print(DONE_SENTINEL, flush=True)
        sys.exit(0)

    except Exception as e:
        # Persist the full traceback so the parent can surface it on the
        # dashboard (the parent only sees exit code != 0 + this file).
        try:
            failure_log = run_dir / "run_failure.log"
            with open(failure_log, "w", encoding="utf-8") as f:
                f.write(f"run_id: {args.run_id}\n")
                f.write(f"image: {args.image}\n")
                f.write(f"failed_at: {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
                f.write(f"error: {e}\n")
                f.write("\n--- traceback ---\n")
                f.write(traceback.format_exc())
        except Exception as log_e:
            logger.error(f"[{args.run_id}] failed to write run_failure.log: {log_e}")

        logger.error(f"[{args.run_id}] worker failed: {e}", exc_info=True)
        print(f"{FAILED_SENTINEL}{e}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
