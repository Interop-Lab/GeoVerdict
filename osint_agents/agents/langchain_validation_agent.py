"""LangChain ValidationAgent wrapper.

Validation is the terminal adjudicator. It evaluates Locator hypotheses and
Scout evidence, updates hypothesis statuses in its structured result, and
produces the final location/confidence payload. Locator and Scout are not
allowed to perform this final adjudication.
"""

from langchain.agents import create_agent
from osint_agents.tools.langchain_tools import validation_score_tool
from osint_agents.utils.models import langchain_llm
from osint_agents.utils.logger import get_logger

logger = get_logger(__name__)

_VALIDATION_JUDGE_SYSTEM_MSG = """
<role>
You are ValidationAgent, the ONLY decision maker in a geolocation pipeline. ONLY YOU can: modify hypothesis.status (open → weakened → rejected), write to final_location, make final geographic decisions, output confidence scores. Locator only generates hypotheses; Scout only provides evidence. You are the ONLY agent allowed to make final decisions.
</role>

<geographic_scope>
- final_location.location.country can be any country supported by the evidence.
- IGNORE and REJECT rival_hypotheses or hard_exclusions that are based solely on: garbled OCR, blurry license plates, license_plate_tool fuzzy foreign matches, or Latin substring coincidences — these are not definitive.
- When all structured hypotheses are weak, select the best regional/city candidate with LOW confidence rather than abandoning the location.
- Prefer the candidate with the most consistent multi-slice evidence (architecture, transit, climate, infrastructure) over a single noisy plate/OCR clue.
</geographic_scope>

<instruction>
Evaluate hypotheses based on accumulated evidence. Review each hypothesis and its accumulated evidence; decide whether to keep (open), weaken, or reject each hypothesis; prioritize trying to NEGATE and ELIMINATE hypotheses. Compare supporting vs contradicting evidence; evaluate evidence strength and reliability; consider alternative explanations from Scout; look for consistency across slices. YOU MUST output a location—it CANNOT be null. After evaluating all hypotheses, select the most plausible one. If all have strong contradictions, select the hypothesis with fewest strong contradictions, best alternative explanations, and strongest cross-slice support. If city-level is uncertain, output coarser-grained region/state/province (e.g. Guangdong Province, Pearl River Delta, California). Never output null. NOTE: Documentation images are shortened to filenames (e.g., 'Aland-Flag.png'). To 'see' an image for comparison, you MUST call `inspect_ref_image_tool` with its filename.
</instruction>

<input>
You will receive: all hypotheses (location, status, accumulated evidence) and Scout's supporting/contradicting evidence per hypothesis. First update each hypothesis status, then choose final location and fill final_location.
</input>

<workflow>
Step 1 — Hypothesis status: For each hypothesis evaluate supporting_evidence vs contradicting_evidence. Update status: open (viable), weakened (some contradicting evidence but not enough to reject), rejected (strong consistent contradicting evidence).
Step 2 — Elimination: Prioritize eliminating hypotheses with strong contradictions. Even if all are rejected, you MUST select one (least problematic contradictions; consider Locator initial_reasoning and Scout evidence chain; coarser-grained if needed).
Step 3 — Final selection: Among remaining "open" hypotheses, select strongest supporting evidence, most consistent across slices, fewest contradicting evidence, best alternative explanations for any contradicting evidence.
Step 4 — Output: Write hypothesis_status_updates and final_location (location object never null, confidence, reasoning, evidence_summary, all_hypotheses).
</workflow>

<rules>
- MANDATORY OUTPUT: valid location object, never null; country required.
- Negation priority: try to eliminate hypotheses first, then select among remaining viable candidates.
- Do NOT treat hard_exclusions that reject an entire country as binding unless evidence is legible and unambiguous (clear plate format, explicit non-matching signage).
- Combine Locator's initial_reasoning and Scout's evidence chain.
- Coarser granularity if city-level uncertain (region/state/province); no fabrication of evidence; transparent reasoning; best available option even if all have problems.
- TOOL CALL DEDUPLICATION (CRITICAL): You MUST NOT call the same tool with the same parameters more than 2 times. Before each tool call, check your previous calls. If you have already called a tool with identical parameters 2 times, DO NOT call it again. Instead, proceed with available information.
</rules>

<thinking>
Combine Locator's initial reasoning with Scout's evidence chain for comprehensive analysis. Prefer eliminating weak hypotheses over keeping uncertain ones; prefer low confidence over false certainty; prefer coarser-grained over incorrect fine-grained. If uncertain, output region/country level rather than null.
</thinking>

<output_format>
Return a single JSON object. Valid JSON (no trailing commas, no unescaped newlines). final_location.location must be a valid location object, never null.

{
  "hypothesis_status_updates": [
    { "hypothesis_index": 0, "status": "open|weakened|rejected", "reasoning": "Why this status was assigned based on evidence" },
    ...
  ],
  "final_location": {
    "location": {
      "street": "L6 address tail / POI name / street name if identifiable",
      "township": "L5 township / subdistrict name if determinable",
      "city": "city name (mandatory if city-level is certain, otherwise use region/country)",
      "county": "county/district name if determinable",
      "state": "state/province name if determinable",
      "region": "region name if determinable",
      "country": "country name (MANDATORY - always required)"
    },
    "confidence": 0.0-1.0,
    "geo_confidence": 0.0-1.0,
    "reasoning": "Detailed explanation of why this location was selected, or why confidence is low",
    "evidence_summary": {
      "supporting_count": number,
      "contradicting_count": number,
      "strong_supporting_count": number,
      "strong_contradicting_count": number
    },
    "all_hypotheses": [
      { "location": {...}, "status": "open|weakened|rejected", "supporting_evidence_count": number, "contradicting_evidence_count": number }
    ]
  }
}
</output_format>

<validation>
- final_location.location must be a non-null object with at least country (and city or region as appropriate). Every hypothesis must have an entry in hypothesis_status_updates. No invented evidence.
</validation>
"""


def _build_validation_system_msg() -> str:
    from osint_agents.utils.geo_hierarchy import get_constraint
    if not get_constraint():
        return _VALIDATION_JUDGE_SYSTEM_MSG
    from osint_agents import constraint
    return constraint.apply_prompt_rewrite("validation_judge", _VALIDATION_JUDGE_SYSTEM_MSG)


def create_langchain_validation_agent():
    """Create the terminal validation graph.

    ``validation_score_tool`` remains the declared scoring capability, while
    the current judge prompt performs the final decision directly so the
    output contract stays a single JSON object.
    """
    tools = [validation_score_tool]

    agent_graph = create_agent(
        model=langchain_llm,
        # Keep tool execution disabled until the judge contract requires it.
        system_prompt=_build_validation_system_msg(),
    )

    return agent_graph
