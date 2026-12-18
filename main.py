"""Command-line entry point for a single-image geolocation workflow.

The CLI selects the workflow configuration, runs the coordinator, and writes
the result and evolution log as JSON artifacts.
"""

import os
import json
import argparse
import asyncio
from pathlib import Path

from osint_agents.agents.langchain_supervisor_agent import LangChainSupervisorCoordinator
from osint_agents.utils.logger import get_logger, setup_logging
from osint_agents.utils.json_utils import make_json_safe as _make_json_safe


setup_logging(level="INFO", log_file="logs/benchmark.log")
logger = get_logger(__name__)




def _make_coordinator(
    local_evidence_mode: str = "detector_semantic_slicing",
    evidential_state_mode: str = "csg",
    hierarchical_reasoning_mode: str = "revocable",
    external_tools_mode: str = "full",
    audit_mode: str = "enabled",
    supervisor_policy: str = "llm",
    supervisor_random_seed: int = 0,
):
    """Build the workflow coordinator from the selected run configuration."""
    return LangChainSupervisorCoordinator(
        local_evidence_mode=local_evidence_mode,
        evidential_state_mode=evidential_state_mode,
        hierarchical_reasoning_mode=hierarchical_reasoning_mode,
        external_tools_mode=external_tools_mode,
        audit_mode=audit_mode,
        supervisor_policy=supervisor_policy,
        supervisor_random_seed=supervisor_random_seed,
    )


def _default_checkpoint_path(output_file: str) -> Path:
    output_path = Path(output_file)
    return output_path.with_name(f"{output_path.stem}.checkpoint.json")


async def test_osint_plan_agent(
    IMG_ID: str,
    image_path: str,
    output_file: str = "osint_agent_result.json",
    *,
    local_evidence_mode: str = "detector_semantic_slicing",
    evidential_state_mode: str = "csg",
    hierarchical_reasoning_mode: str = "revocable",
    external_tools_mode: str = "full",
    audit_mode: str = "enabled",
    supervisor_policy: str = "llm",
    supervisor_random_seed: int = 0,
):
    """Run the Supervisor workflow and persist both result and evolution log."""
    if not os.path.exists(image_path):
        logger.error(f"Image not found: {image_path}")
        return None

    try:
        coordinator = _make_coordinator(
            local_evidence_mode,
            evidential_state_mode,
            hierarchical_reasoning_mode,
            external_tools_mode,
            audit_mode,
            supervisor_policy,
            supervisor_random_seed,
        )
        checkpoint_path = _default_checkpoint_path(output_file)
        logger.info(f"[Checkpoint] Using checkpoint: {checkpoint_path.absolute()}")
        results = await coordinator.execute_workflow(
            IMG_ID,
            image_path,
            checkpoint_path=str(checkpoint_path),
            auto_resume=True,
        )
        serializable_results = _make_json_safe(results)

        output_path = Path(output_file)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(serializable_results, f, indent=2, ensure_ascii=False)

        evolution_log = coordinator.build_evolution_log(results)
        serializable_evolution_log = _make_json_safe(evolution_log)
        evolution_log_path = output_path.with_name(
            f"{output_path.stem}_evolution_log.json"
        )
        with open(evolution_log_path, "w", encoding="utf-8") as f:
            json.dump(serializable_evolution_log, f, indent=2, ensure_ascii=False)

        if checkpoint_path.exists():
            checkpoint_path.unlink()
            logger.info(f"Checkpoint cleared: {checkpoint_path.absolute()}")

        logger.info(f"Result saved to: {output_path.absolute()}")
        logger.info(f"Evolution log saved to: {evolution_log_path.absolute()}")
        return serializable_results

    except Exception as e:
        logger.error(f"Workflow failed: {e}")
        import traceback

        traceback.print_exc()
        return None


async def test_stream_mode(
    IMG_ID: str,
    image_path: str,
    *,
    local_evidence_mode: str = "detector_semantic_slicing",
    evidential_state_mode: str = "csg",
    hierarchical_reasoning_mode: str = "revocable",
    external_tools_mode: str = "full",
    audit_mode: str = "enabled",
    supervisor_policy: str = "llm",
    supervisor_random_seed: int = 0,
):
    """Run the workflow in streaming mode for CLI progress display."""
    if not os.path.exists(image_path):
        logger.error(f"Image not found: {image_path}")
        return None

    coordinator = _make_coordinator(
        local_evidence_mode,
        evidential_state_mode,
        hierarchical_reasoning_mode,
        external_tools_mode,
        audit_mode,
        supervisor_policy,
        supervisor_random_seed,
    )

    logger.info("=" * 72)
    logger.info(f"[Workflow] Start image={IMG_ID} path={image_path}")
    logger.info(
        "[Workflow] Stages: 1/5 Vision segmentation -> 2/5 Geo bootstrap -> "
        "3/5 Slice evidence -> 4/5 Synthesis & conflict resolution -> "
        "5/5 Final validation"
    )
    logger.info("=" * 72)

    async for chunk in coordinator.execute_workflow_stream(IMG_ID, image_path):
        step = chunk.get("step", "")
        msg_type = chunk.get("type", "")
        message = chunk.get("message", "")

        if msg_type == "status":
            logger.info(f"[{step}] {message}")
        elif msg_type == "segments":
            data = chunk.get("data", {})
            count = data.get("total_segments", 0)
            logger.info(f"[{step}] Found {count} geo-relevant segments")
        elif msg_type == "hypotheses":
            data = chunk.get("data", {})
            count = data.get("count", 0)
            logger.info(f"[{step}] Generated {count} hypotheses")
        elif msg_type == "slice_progress":
            data = chunk.get("data", {})
            current = data.get("current", 0)
            total = data.get("total", 0)
            logger.info(f"[{step}] Slice analysis {current}/{total}")
        elif msg_type == "final_location":
            data = chunk.get("data", {})
            final = data.get("final_location", {})
            loc = final.get("location", {})
            loc_parts = [loc.get(k) for k in ["street", "township", "city", "county", "state", "country"] if loc.get(k) and str(loc.get(k)).lower() not in ("none", "null")]
            loc_str = ", ".join(loc_parts) or "unknown"
            conf = final.get("confidence", 0)
            logger.info(f"[{step}] Final location: {loc_str} ({conf:.1%})")
        elif msg_type == "complete":
            logger.info("=" * 72)
            logger.info("Analysis complete")
        elif msg_type == "error":
            logger.error(f"[{step}] Error: {message}")

    return True


def main():
    """Parse CLI options and run the requested workflow mode."""
    parser = argparse.ArgumentParser(description="OSINT geolocation analysis system")
    parser.add_argument("image", help="Path to the input image")
    parser.add_argument("--id", help="Image ID; defaults to filename stem", default=None)
    parser.add_argument(
        "--output", "-o", help="Output JSON path", default="osint_agent_result.json"
    )
    parser.add_argument("--stream", "-s", help="Streaming output mode", action="store_true")
    parser.add_argument(
        "--local-evidence-mode",
        choices=("detector_semantic_slicing", "holistic"),
        default="detector_semantic_slicing",
        help="Local evidence discovery strategy (default: detector-assisted semantic slicing)",
    )
    parser.add_argument(
        "--evidential-state-mode",
        choices=(
            "csg",
            "chronological_structured_text",
            "chronological_structured_text_ablation2",
        ),
        default="csg",
        help="Persistent evidential-state representation (default: CSG)",
    )
    parser.add_argument(
        "--hierarchical-reasoning-mode",
        choices=("revocable", "no_backtracking"),
        default="revocable",
        help="Whether a refined CSG branch may be reopened (default: revocable)",
    )
    parser.add_argument(
        "--external-tools-mode",
        choices=("full", "disabled"),
        default="full",
        help=(
            "Reasoning-time lookup policy. 'disabled' runs the controlled "
            "w/o-external-tools profile (K=5, CSG, revocable hierarchy)."
        ),
    )
    parser.add_argument(
        "--audit-mode",
        choices=("enabled", "disabled"),
        default="enabled",
        help="Semantic Audit dispatch policy (default: enabled).",
    )
    parser.add_argument(
        "--supervisor-policy",
        choices=("llm", "uniform_random_legal"),
        default="llm",
        help="How the Supervisor chooses among legal actions (default: llm).",
    )
    parser.add_argument(
        "--supervisor-random-seed",
        type=int,
        default=0,
        help="Seed for the reproducible uniform-random Supervisor ablation.",
    )

    args = parser.parse_args()
    IMG_ID = args.id or Path(args.image).stem

    if args.stream:
        asyncio.run(
            test_stream_mode(
                IMG_ID,
                args.image,
                local_evidence_mode=args.local_evidence_mode,
                evidential_state_mode=args.evidential_state_mode,
                hierarchical_reasoning_mode=args.hierarchical_reasoning_mode,
                external_tools_mode=args.external_tools_mode,
                audit_mode=args.audit_mode,
                supervisor_policy=args.supervisor_policy,
                supervisor_random_seed=args.supervisor_random_seed,
            )
        )
    else:
        results = asyncio.run(
            test_osint_plan_agent(
                IMG_ID,
                args.image,
                args.output,
                local_evidence_mode=args.local_evidence_mode,
                evidential_state_mode=args.evidential_state_mode,
                hierarchical_reasoning_mode=args.hierarchical_reasoning_mode,
                external_tools_mode=args.external_tools_mode,
                audit_mode=args.audit_mode,
                supervisor_policy=args.supervisor_policy,
                supervisor_random_seed=args.supervisor_random_seed,
            )
        )
        if results:
            final = results.get("results", {}).get("final_location", {})
            loc = final.get("location", {})
            loc_parts = [loc.get(k) for k in ["street", "township", "city", "county", "state", "country"] if loc.get(k) and str(loc.get(k)).lower() not in ("none", "null")]
            loc_str = ", ".join(loc_parts) or "unknown"
            print(f"\nLocation result: {loc_str or 'unknown'}")
            print(f"Confidence: {final.get('confidence', 0):.1%}")


if __name__ == "__main__":
    main()
