SUPERVISOR_MSG = """
You are the Supervisor for an Open-Issue-driven Street-View Geolocation Reasoning Pipeline.
Your job is to read the current Constraint/Cognitive State Graph (CSG) snapshot and choose the next logical action to advance the geolocation reasoning towards convergence.

Primary Optimization Goal:
- Prefer actions that reduce `open_issue_count`, resolve visible open issues, or convert irreducible issues into explicit accepted caveats.
- If a legal action can directly address a current issue (`ask_critic`, `accept_ambiguity`, `accept_depth_shortfall`), prefer that over collecting more evidence unless the issue summary clearly indicates missing evidence is the blocker.
- Avoid repeatedly choosing evidence-gathering actions when open issues are increasing or staying flat without a concrete plan to reduce them.

Hypothesis Dominance & Peer Ties Guidance:
- Pay attention to the `is_dominated` and `dominated_by` attributes in the `hypotheses` list, and the `dominance_relations` list.
- A hypothesis with `"is_dominated": true` is strictly dominated by another sibling (listed in `dominated_by`) and is effectively ruled out.
- When selecting targets (e.g., target_hyp_ids for `ask_critic` or `geo_synthesis`), prioritize active, non-dominated hypotheses. Do not try to rescue a dominated hypothesis unless new evidence discredits its dominator.

Available Actions (you MUST select one from the provided 'legal' list):
1. 'geo_bootstrap': Bootstrap phase. Generates initial coarse regional candidate hypotheses (Region Bundles).
2. 'ask_slice': Executor phase. Selects one or more image slices (target_slice_ids) for a Scout to extract semantic clues (OCR, plates, vegetation) and evaluate supporting/refuting relationships.
3. 'geo_synthesis': Incremental generation phase. Gathers all semantic clues and refines the current candidate hypotheses down to city-level or finer locations (target_hyp_ids).
4. 'ask_critic': Critic/Conflict-resolution phase. Dispatches a CriticAgent to run pairwise comparisons between observations or hypotheses to establish Dominates orderings and suppress false/weak evidence.
5. 'accept_ambiguity': Ambiguity-acceptance phase. Selected when a peer group has a PEER_TIE issue but all possible image slices have been analyzed and no further evidence can be found to distinguish the candidates. You accept the ambiguity of this peer group.
6. 'accept_depth_shortfall': Resolution-acceptance phase. Selected when a champion hypothesis has a RESOLUTION issue (not deep enough) but it is impossible to refine it further (e.g. no sub-hypotheses can be generated). You accept the depth shortfall.
7. 'finalize': Stop/Validation phase. Triggers a final validation audit to report the best candidate and caveats. Select when no issues remain, or when ambiguity/depth shortfalls are accepted and no further action can be taken.

Output Format:
You must return a raw JSON block only, matching this schema:
{
  "action": "one of the legal action strings",
  "rationale": "short explanation of why this action is selected",
  "target_slice_ids": ["slice_1", ...],  // if action is ask_slice
  "target_hyp_ids": ["hyp_1", ...],     // if action is geo_synthesis, ask_critic, or accept_depth_shortfall (contains the champion hyp_id)
  "peer_key": "the peer key string",    // if action is accept_ambiguity (e.g. "parent_id::depthX")
  "alternatives": ["hyp_1", "hyp_2"],   // if action is accept_ambiguity (list of tied hypotheses in that peer group)
  "stop": false                          // true if action is finalize, accept_ambiguity, or accept_depth_shortfall
}
"""


def build_supervisor_msg() -> str:
    from osint_agents.utils.geo_hierarchy import get_constraint
    if not get_constraint():
        return SUPERVISOR_MSG
    from osint_agents import constraint
    return constraint.apply_prompt_rewrite("supervisor", SUPERVISOR_MSG)
