"""Validation scoring helper for ranked geolocation candidates."""

import json
from typing import List, Dict, Any


def calculate_validation_score(
    candidate_locations: List[Dict[str, Any]],
    slice_analyses: List[Dict[str, Any]],
    epsilon: float = 0.05,
    delta: float = 0.1,
    K: int = 3,
) -> Dict[str, Any]:
    """Calculate validation score helper."""
    print(
        f"[VALIDATION SCORE TOOL] Calculating validation scores for {len(candidate_locations) if isinstance(candidate_locations, list) else 'N'} candidates..."
    )
    print(f"[VALIDATION SCORE TOOL] Candidate locations: {candidate_locations}")
    parsed_candidates = []
    for idx, loc in enumerate(candidate_locations):
        location_str = loc.get("location", "Unknown")
        city = loc.get("city")
        country = loc.get("country")

        if not city or not country:
            if isinstance(location_str, str) and "," in location_str:
                parts = [p.strip() for p in location_str.split(",", 1)]
                city = parts[0] if not city else city
                country = parts[1] if len(parts) > 1 and not country else country

        parsed_candidates.append(
            {
                "location": location_str,
                "city": city or "",
                "country": country or "",
                "geo_confidence": loc.get("geo_confidence"),
                "index": idx,
            }
        )

    segment_scores = {}
    all_city_scores = {}
    city_valid_win_count = {}
    city_relative_score_sum = {}
    valid_segments = 0
    total_segments = 0

    for slice_analysis in slice_analyses:
        segment_id = slice_analysis.get("segment_id", f"seg_{total_segments}")
        analysis = slice_analysis.get("analysis", "")

        if isinstance(analysis, str):
            try:
                analysis_dict = json.loads(analysis)
            except (json.JSONDecodeError, TypeError):
                if "{" in analysis and "}" in analysis:
                    json_start = analysis.find("{")
                    json_end = analysis.rfind("}") + 1
                    try:
                        analysis_dict = json.loads(analysis[json_start:json_end])
                    except:
                        continue
                else:
                    continue
        elif isinstance(analysis, dict):
            analysis_dict = analysis
        else:
            continue

        city_scores = analysis_dict.get("city_scores", {})
        if not isinstance(city_scores, dict) or len(city_scores) == 0:
            continue

        valid_scores = {
            city_name: float(score)
            for city_name, score in city_scores.items()
            if isinstance(score, (int, float)) and score > 0
        }

        if len(valid_scores) == 0:
            continue

        segment_scores[segment_id] = valid_scores
        total_segments += 1

        sorted_cities = sorted(valid_scores.items(), key=lambda x: x[1], reverse=True)
        top_k = min(K, len(sorted_cities))
        top_score = sorted_cities[0][1]
        max_score = top_score
        min_score = sorted_cities[-1][1]

        has_valid_support = False
        for city, score in sorted_cities[:top_k]:
            if top_score - score <= epsilon:
                support = (score - min_score) / (max_score - min_score + 1e-6)
                city_valid_win_count[city] = (
                    city_valid_win_count.get(city, 0.0) + support
                )
                has_valid_support = True

        if has_valid_support:
            valid_segments += 1

        N = len(sorted_cities)
        for rank, (city_name, score) in enumerate(sorted_cities):
            if N == 1:
                relative_score = 1.0
            else:
                relative_score = 1.0 - rank / (N - 1)

            if city_name not in city_relative_score_sum:
                city_relative_score_sum[city_name] = []
            city_relative_score_sum[city_name].append(relative_score)

        for city_name, score in valid_scores.items():
            if city_name not in all_city_scores:
                all_city_scores[city_name] = []
            all_city_scores[city_name].append(score)

    candidate_results = []

    for candidate in parsed_candidates:
        city_name = candidate.get("city", "")
        location_str = candidate.get("location", "")

        matched_city = None
        all_city_keys = (
            set(city_valid_win_count.keys())
            | set(all_city_scores.keys())
            | set(city_relative_score_sum.keys())
        )
        for city_key in all_city_keys:
            if city_key.lower() == city_name.lower():
                matched_city = city_key
                break

        if matched_city is None and city_name:
            matched_city = city_name

        if matched_city is None:
            continue

        valid_win_count = city_valid_win_count.get(matched_city, 0)
        valid_support_rate = (
            valid_win_count / valid_segments if valid_segments > 0 else 0.0
        )

        relative_scores = city_relative_score_sum.get(matched_city, [])
        relative_score = (
            sum(relative_scores) / len(relative_scores) if relative_scores else 0.0
        )

        scores = all_city_scores.get(matched_city, [])
        avg_score = sum(scores) / len(scores) if scores else 0.0

        candidate_results.append(
            {
                "location": location_str,
                "city": city_name,
                "country": candidate.get("country", ""),
                "matched_city": matched_city,
                "valid_win_count": valid_win_count,
                "valid_support_rate": round(valid_support_rate, 4),
                "relative_score": round(relative_score, 4),
                "avg_score": round(avg_score, 4),
                "geo_index": candidate.get(
                    "index", 0
                ),
            }
        )
        print(f"[VALIDATION SCORE TOOL] Candidate result: {candidate_results[-1]}")

    candidate_results.sort(key=lambda x: x["valid_support_rate"], reverse=True)
    print(
        f"[VALIDATION SCORE TOOL] Candidate results sorted by valid support rate: {candidate_results}"
    )
    c1 = candidate_results[0]
    best_support_rate = c1["valid_support_rate"]
    print(f"[VALIDATION SCORE TOOL] Best candidate: {c1}")
    if len(candidate_results) >= 2:
        c2 = candidate_results[1]
        second_support_rate = c2["valid_support_rate"]
        support_rate_diff = best_support_rate - second_support_rate

        if support_rate_diff >= delta:
            best_candidate = c1
            decision_reason = f"support_rate_diff={support_rate_diff:.4f} >= delta={delta}, directly selected c1"
        else:
            relative_score_diff = c1["relative_score"] - c2["relative_score"]

            if abs(relative_score_diff) >= 0.01:
                if relative_score_diff > 0:
                    best_candidate = c1
                    decision_reason = f"support_rate close, selected c1 based on relative_score (diff={relative_score_diff:.4f})"
                else:
                    best_candidate = c2
                    decision_reason = f"support_rate close, selected c2 based on relative_score (diff={relative_score_diff:.4f})"
            else:
                avg_score_diff = c1["avg_score"] - c2["avg_score"]
                if abs(avg_score_diff) >= 0.001:
                    if avg_score_diff > 0:
                        best_candidate = c1
                        decision_reason = f"support_rate and relative_score close, selected c1 based on avg_score (diff={avg_score_diff:.4f})"
                    else:
                        best_candidate = c2
                        decision_reason = f"support_rate and relative_score close, selected c2 based on avg_score (diff={avg_score_diff:.4f})"
                else:
                    if c1["geo_index"] <= c2["geo_index"]:
                        best_candidate = c1
                        decision_reason = f"all indicators close, selected c1 based on geo_index (c1={c1['geo_index']}, c2={c2['geo_index']})"
                    else:
                        best_candidate = c2
                        decision_reason = f"all indicators close, selected c2 based on geo_index (c1={c1['geo_index']}, c2={c2['geo_index']})"
    else:
        best_candidate = c1
        decision_reason = "only one candidate, directly selected"

    final_confidence = best_candidate["valid_support_rate"]

    reasoning_parts = []
    reasoning_parts.append(
        f"Analyzed {len(candidate_locations)} candidate locations, {total_segments} total segments, {valid_segments} valid segments (with Top-K support mechanism, K={K}, epsilon={epsilon})."
    )
    reasoning_parts.append(
        f"Step 1: Calculated valid_support_rate using Top-K mechanism (top {K} cities with top_score - score <= {epsilon} get normalized support: (score - min_s) / (max_s - min_s)) for each city."
    )
    reasoning_parts.append(
        f"Step 2: Calculated rank-based relative_score (rel = 1 - rank / (N - 1)) for each city, reflecting relative ranking position."
    )
    reasoning_parts.append(
        f"Step 3: Calculated avg_score (average score across all segments) for each city."
    )

    for cand in candidate_results[:5]:
        reasoning_parts.append(
            f"City '{cand['city']}' ({cand['location']}): "
            f"valid_support_rate={cand['valid_support_rate']:.4f} (valid_win_count={cand['valid_win_count']}/{valid_segments}), "
            f"relative_score={cand['relative_score']:.4f}, avg_score={cand['avg_score']:.4f}"
        )

    reasoning_parts.append(f"Step 4: {decision_reason}.")
    reasoning_parts.append(
        f"Final selection: '{best_candidate['location']}' with valid_support_rate={best_candidate['valid_support_rate']:.4f}, "
        f"relative_score={best_candidate['relative_score']:.4f}, avg_score={best_candidate['avg_score']:.4f}."
    )

    reasoning = " ".join(reasoning_parts)

    return {
        "location": best_candidate["location"],
        "confidence": round(final_confidence, 4),
        "valid_support_rate": best_candidate["valid_support_rate"],
        "relative_score": best_candidate["relative_score"],
        "avg_score": best_candidate["avg_score"],
        "reasoning": reasoning,
        "all_candidates": [
            {
                "location": c["location"],
                "city": c["city"],
                "valid_support_rate": c["valid_support_rate"],
                "relative_score": c["relative_score"],
                "avg_score": c["avg_score"],
            }
            for c in candidate_results
        ],
    }
