"""License-plate matching helpers for visual recognition and country inference."""

import os
import json
import re
from pathlib import Path
from typing import Dict, Any, List, Optional
from osint_agents.utils.logger import get_logger
from osint_agents.utils.models import call_vl
from osint_agents.tools.ocr_tools import extract_text_from_image

logger = get_logger(__name__)

# parent.parent == osint_agents）。
_LP_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "license_plates"
KNOWLEDGE_BASE_FILE = _LP_DATA_DIR / "license_plate_knowledge_base.json"
FEATURES_FILE = _LP_DATA_DIR / "license_plate_features.json"


class LicensePlateMatcher:
    """Licenseplatematcher implementation."""

    def __init__(
        self,
        features_file: Path = FEATURES_FILE,
        knowledge_base_file: Path = KNOWLEDGE_BASE_FILE,
    ):
        """Init helper."""
        self.features_file = features_file
        self.knowledge_base_file = knowledge_base_file
        self.features: Dict[str, Any] = {}
        self.knowledge_base: Dict[str, Any] = {}
        self.load_features()

    def load_features(self) -> bool:
        """Load features helper."""
        if self.features_file.exists():
            try:
                with open(self.features_file, "r", encoding="utf-8") as f:
                    self.features = json.load(f)
                logger.info(f"Loaded feature file: {len(self.features)} countries")
                return True
            except Exception as e:
                logger.error(f"Failed to load feature file: {e}")
                return self._load_knowledge_base_fallback()

        logger.warning(f"Feature file does not exist: {self.features_file}")
        logger.warning("Trying to load the knowledge-base file as fallback...")
        return self._load_knowledge_base_fallback()

    def _load_knowledge_base_fallback(self) -> bool:
        """Load knowledge base fallback helper."""
        if not self.knowledge_base_file.exists():
            logger.warning(f"Knowledge-base file also does not exist: {self.knowledge_base_file}")
            logger.warning(
                "Run preprocess_license_plate_features.py first to generate this file."
            )
            return False

        try:
            with open(self.knowledge_base_file, "r", encoding="utf-8") as f:
                self.knowledge_base = json.load(f)
            logger.info(f"Loaded fallback knowledge-base file: {len(self.knowledge_base)} countries")
            return True
        except Exception as e:
            logger.error(f"Failed to load knowledge-base file: {e}")
            return False

    def extract_license_plate_text(self, image_path: str) -> str:
        """Extract license plate text helper."""
        try:
            text = extract_text_from_image(image_path)
            cleaned = re.sub(r"[^A-Z0-9\s\-]", "", text.upper())
            return cleaned.strip()
        except Exception as e:
            logger.error(f"OCR extraction failed: {e}")
            return ""

    def extract_license_plate_with_vision(
        self,
        image_path: str,
        candidate_countries: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Extract license plate with vision helper."""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file does not exist: {image_path}")

        prompt_parts = [
            "<role>",
            "Analyze this image and identify any license plates visible. Provide a detailed analysis in the JSON structure below.",
            "</role>",
            "",
            "<instruction>",
            "Extract license plate text, format pattern, and visual characteristics; output only the JSON object per <output_format>.",
            "</instruction>",
            "",
            "<output_format>",
            "{",
            '    "license_plates": [',
            "        {",
            "            \"text\": \"extracted license plate text (e.g., 'ABC-1234', 'MMI-842')\",",
            '            "format": "format pattern if identifiable (e.g., \'XXX-####\')",',
            '            "confidence": 0.0-1.0,',
            '            "bbox": [x1, y1, x2, y2] if detectable',
            "        }",
            "    ],",
            '    "has_license_plate": true/false,',
            '    "description": "description of the license plate(s) including colors, style, etc."',
            "}",
            "</output_format>",
            "",
            "<rules>",
            "Focus on:",
            "- Extracting the exact text/numbers on the license plate",
            "- Identifying the format pattern (letters, numbers, separators)",
            "- Describing visual characteristics (colors, style, design elements)",
            "- Providing confidence scores",
            "</rules>",
        ]

        if candidate_countries:
            country_features = self._collect_country_features(candidate_countries)
            if country_features:
                prompt_parts.extend(
                    [
                        "",
                        "<input>",
                        "[Candidate Countries License Plate Features]",
                        "Use the following candidate-country plate features as reference:",
                        "",
                    ]
                )

                for country, features in country_features.items():
                    country_info = [f"[{country}]"]

                    if self.features:
                        characteristics = features.get("characteristics", {})
                        format_patterns = characteristics.get("format_patterns", [])
                        color_schemes = characteristics.get("color_schemes", [])
                        text_styles = characteristics.get("text_styles", [])
                        design_elements = characteristics.get("design_elements", [])
                        special_features = characteristics.get("special_features", [])
                        visual_description = features.get("visual_description", "")
                        identification_tips = features.get("identification_tips", [])

                        if format_patterns:
                            country_info.append(
                                f"Format patterns: {', '.join(format_patterns[:5])}"
                            )
                        if color_schemes:
                            country_info.append(
                                f"Color schemes: {', '.join(color_schemes[:3])}"
                            )
                        if text_styles:
                            country_info.append(
                                f"Text styles: {', '.join(text_styles[:3])}"
                            )
                        if design_elements:
                            country_info.append(
                                f"Design elements: {', '.join(design_elements[:3])}"
                            )
                        if special_features:
                            country_info.append(
                                f"Special features: {', '.join(special_features[:3])}"
                            )
                        if visual_description:
                            country_info.append(
                                f"Visual description: {visual_description[:200]}"
                            )
                        if identification_tips:
                            country_info.append(
                                f"Identification tips: {', '.join(identification_tips[:2])}"
                            )
                    else:
                        formats = features.get("formats", [])
                        description = features.get("description", "")
                        text_content = features.get("text_content", "")

                        if formats:
                            country_info.append(f"Formats: {', '.join(formats[:5])}")
                        if description:
                            country_info.append(f"Description: {description[:200]}")
                        if text_content:
                            country_info.append(f"Text content: {text_content[:200]}")

                    prompt_parts.append("\n".join(country_info))
                    prompt_parts.append("")

                prompt_parts.extend(
                    [
                        "When identifying the license plate, please consider these features and match them with the candidate countries.",
                        "If the license plate matches any of these countries' features, mention it in the description.",
                        "</input>",
                    ]
                )

        prompt_parts.append("")
        prompt_parts.append("<validation>")
        prompt_parts.append(
            "Return ONLY valid JSON, no markdown, no explanations outside the JSON object."
        )
        prompt_parts.append("</validation>")

        prompt_text = "\n".join(prompt_parts)

        messages = [
            {
                "role": "user",
                "content": [
                    {"image": image_path},
                    {"text": prompt_text},
                ],
            }
        ]

        try:
            text = call_vl(messages=messages) or ""

            if text:
                json_str = text.strip()

                if "```json" in json_str:
                    json_start = json_str.find("```json") + 7
                    json_end = json_str.find("```", json_start)
                    if json_end > json_start:
                        json_str = json_str[json_start:json_end].strip()
                elif "```" in json_str:
                    json_start = json_str.find("```") + 3
                    json_end = json_str.find("```", json_start)
                    if json_end > json_start:
                        json_str = json_str[json_start:json_end].strip()

                if "{" in json_str and "}" in json_str:
                    start_idx = json_str.find("{")
                    end_idx = json_str.rfind("}") + 1
                    json_str = json_str[start_idx:end_idx]

                try:
                    result = json.loads(json_str)
                    if not isinstance(result, dict):
                        raise ValueError("Result is not a dictionary")

                    result.setdefault("license_plates", [])
                    result.setdefault("has_license_plate", False)
                    result.setdefault("description", text)

                    return result
                except json.JSONDecodeError as e:
                    logger.warning(f"JSON parsing failed; using raw text: {e}")
                    return {
                        "license_plates": [],
                        "has_license_plate": False,
                        "description": text,
                    }

            return {
                "license_plates": [],
                "has_license_plate": False,
                "description": "No response from model",
            }

        except Exception as e:
            logger.error(f"Vision recognition failed: {e}", exc_info=True)
            return {
                "license_plates": [],
                "has_license_plate": False,
                "description": f"Error: {str(e)}",
            }

    def normalize_plate_text(self, text: str) -> str:
        """Normalize plate text helper."""
        normalized = re.sub(r"[\s\-_\.]", "", text.upper())
        return normalized

    def match_plate_format(
        self, plate_text: str, candidate_countries: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """Match plate format helper."""
        if not plate_text:
            return []

        normalized_text = self.normalize_plate_text(plate_text)
        matches = []

        data_source = self.features if self.features else self.knowledge_base
        if not data_source:
            return []

        countries_to_check = []
        if candidate_countries:
            for candidate in candidate_countries:
                candidate_upper = candidate.upper()
                if candidate_upper in data_source:
                    countries_to_check.append(
                        (candidate_upper, True)
                    )
                for country in data_source.keys():
                    if (
                        candidate_upper in country.upper()
                        or country.upper() in candidate_upper
                    ):
                        if country not in [c[0] for c in countries_to_check]:
                            countries_to_check.append((country, True))
        else:
            countries_to_check = [(country, False) for country in data_source.keys()]

        for country, is_priority in countries_to_check:
            info = data_source[country]
            score = 0.0
            match_reasons = []

            if self.features:
                characteristics = info.get("characteristics", {})
                format_patterns = characteristics.get("format_patterns", [])
                color_schemes = characteristics.get("color_schemes", [])
                text_styles = characteristics.get("text_styles", [])
                design_elements = characteristics.get("design_elements", [])
                special_features = characteristics.get("special_features", [])
                visual_description = info.get("visual_description", "").upper()
                identification_tips = info.get("identification_tips", [])

                priority_multiplier = 1.5 if is_priority else 1.0
                min_score_threshold = 0.05 if is_priority else 0.1

                best_pattern_match = 0.0
                best_pattern = None
                for fmt in format_patterns:
                    pattern_score = self._match_format_pattern(normalized_text, fmt)
                    if pattern_score > best_pattern_match:
                        best_pattern_match = pattern_score
                        best_pattern = fmt

                if best_pattern_match > 0:
                    pattern_weight = 0.7 if is_priority else 0.6
                    score += best_pattern_match * pattern_weight * priority_multiplier
                    match_reasons.append(
                        f"Format pattern matches: {best_pattern} (score: {best_pattern_match:.2f})"
                    )

                    if best_pattern_match > 0.9:
                        score += 0.15 * priority_multiplier
                        match_reasons.append("Strong format pattern match (>90%)")

                if format_patterns:
                    typical_lengths = [
                        len(re.sub(r"[\s\-_\.]", "", p.upper()))
                        for p in format_patterns
                    ]
                    plate_length = len(normalized_text)
                    if plate_length in typical_lengths:
                        score += 0.1 * priority_multiplier
                        match_reasons.append(
                            f"Plate length ({plate_length}) matches typical formats"
                        )

                for feature in special_features:
                    feature_upper = feature.upper()
                    plate_upper = plate_text.upper()
                    if plate_upper in feature_upper:
                        score += 0.15 * priority_multiplier
                        match_reasons.append(
                            f"Text found in special features: {feature[:50]}"
                        )
                    elif any(
                        char in feature_upper for char in plate_upper if char.isalnum()
                    ):
                        score += 0.05 * priority_multiplier

                if plate_text.upper() in visual_description:
                    score += 0.1 * priority_multiplier
                    match_reasons.append("Text found in visual description")

                for tip in identification_tips:
                    tip_upper = tip.upper()
                    if any(
                        keyword in tip_upper
                        for keyword in [plate_text.upper(), normalized_text[:3]]
                    ):
                        score += 0.05 * priority_multiplier
                        match_reasons.append(f"Matches identification tip: {tip[:50]}")

            else:
                formats = info.get("formats", [])
                for fmt in formats:
                    normalized_fmt = self.normalize_plate_text(fmt)
                    if len(normalized_text) == len(normalized_fmt):
                        score += 0.3
                        match_reasons.append(f"Format length matches: {fmt}")

                    if self._pattern_similarity(normalized_text, normalized_fmt) > 0.5:
                        score += 0.4
                        match_reasons.append(f"Pattern similar to: {fmt}")

                text_content = info.get("text_content", "").upper()
                description = info.get("description", "").upper()
                if (
                    plate_text.upper() in text_content
                    or plate_text.upper() in description
                ):
                    score += 0.2
                    match_reasons.append("Text found in country description")

            threshold = min_score_threshold if is_priority else 0.1

            if score > threshold:
                match_info = {
                    "country": country,
                    "score": min(score, 1.0),
                    "reasons": match_reasons,
                    "is_candidate_country": is_priority,
                }

                if self.features:
                    characteristics = info.get("characteristics", {})
                    match_info["format_patterns"] = characteristics.get(
                        "format_patterns", []
                    )[:5]
                    match_info["color_schemes"] = characteristics.get(
                        "color_schemes", []
                    )[:3]
                    match_info["text_styles"] = characteristics.get("text_styles", [])[
                        :3
                    ]
                    match_info["design_elements"] = characteristics.get(
                        "design_elements", []
                    )[:3]
                    match_info["identification_tips"] = info.get(
                        "identification_tips", []
                    )[:3]
                    match_info["visual_description"] = info.get(
                        "visual_description", ""
                    )
                    match_info["confidence"] = info.get("confidence", 0.0)
                else:
                    match_info["formats"] = info.get("formats", [])[:5]
                    match_info["url"] = info.get("url", "")

                matches.append(match_info)

        matches.sort(
            key=lambda x: (
                x.get("is_candidate_country", False),
                x["score"],
            ),
            reverse=True,
        )
        return matches[:10]

    def _match_format_pattern(self, text: str, pattern: str) -> float:
        """Match format pattern helper."""
        if not pattern:
            return 0.0

        pattern_clean = re.sub(r"[\s\-_\.]", "", pattern.upper())
        text_clean = text

        if len(text_clean) != len(pattern_clean):
            return 0.0

        pattern_types = []
        for char in pattern_clean:
            if char == "X":
                pattern_types.append("LETTER")
            elif char == "#":
                pattern_types.append("DIGIT")
            elif char.isalpha():
                pattern_types.append(("LETTER", char))
            elif char.isdigit():
                pattern_types.append(("DIGIT", char))
            else:
                pattern_types.append(("OTHER", char))

        matches = 0
        for i, char in enumerate(text_clean):
            if i >= len(pattern_types):
                break

            expected = pattern_types[i]

            if expected == "LETTER":
                if char.isalpha():
                    matches += 1
            elif expected == "DIGIT":
                if char.isdigit():
                    matches += 1
            elif isinstance(expected, tuple):
                expected_type, expected_char = expected
                if expected_type == "LETTER" and char == expected_char:
                    matches += 1
                elif expected_type == "DIGIT" and char == expected_char:
                    matches += 1
                elif expected_type == "OTHER" and char == expected_char:
                    matches += 1
                else:
                    if (expected_type == "LETTER" and char.isalpha()) or (
                        expected_type == "DIGIT" and char.isdigit()
                    ):
                        matches += 0.3

        return matches / len(text_clean) if text_clean else 0.0

    def _pattern_similarity(self, text1: str, text2: str) -> float:
        """Pattern similarity helper."""
        if len(text1) != len(text2):
            return 0.0

        matches = 0
        for c1, c2 in zip(text1, text2):
            if (c1.isalpha() and c2.isalpha()) or (c1.isdigit() and c2.isdigit()):
                matches += 1

        return matches / len(text1) if text1 else 0.0

    def _collect_country_features(
        self, candidate_countries: List[str]
    ) -> Dict[str, Dict[str, Any]]:
        """Collect country features helper."""
        country_features = {}
        data_source = self.features if self.features else self.knowledge_base

        if not data_source:
            return country_features

        for candidate in candidate_countries:
            candidate_upper = candidate.upper()
            if candidate_upper in data_source:
                country_features[candidate_upper] = data_source[candidate_upper]
            else:
                for country in data_source.keys():
                    if (
                        candidate_upper in country.upper()
                        or country.upper() in candidate_upper
                    ):
                        if country not in country_features:
                            country_features[country] = data_source[country]
                        break

        return country_features

    def _analyze_with_llm(
        self,
        plate_description_text: str,
        candidate_countries: List[str],
        country_features: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Analyze with llm helper."""
        if not plate_description_text:
            return {
                "analysis": "No plate description provided",
                "top_matches": [],
                "confidence": 0.0,
            }

        country_descriptions = []
        for country in candidate_countries:
            country_upper = country.upper()
            features = country_features.get(country_upper)

            if not features:
                for key in country_features.keys():
                    if country_upper in key.upper() or key.upper() in country_upper:
                        features = country_features[key]
                        country_upper = key
                        break

            if features:
                desc_parts = [f"【{country_upper}】"]

                if self.features:
                    characteristics = features.get("characteristics", {})
                    format_patterns = characteristics.get("format_patterns", [])
                    color_schemes = characteristics.get("color_schemes", [])
                    text_styles = characteristics.get("text_styles", [])
                    design_elements = characteristics.get("design_elements", [])
                    special_features = characteristics.get("special_features", [])
                    visual_description = features.get("visual_description", "")
                    identification_tips = features.get("identification_tips", [])

                    if format_patterns:
                        desc_parts.append(f"Format patterns: {', '.join(format_patterns[:5])}")
                    if color_schemes:
                        desc_parts.append(f"Color schemes: {', '.join(color_schemes[:3])}")
                    if text_styles:
                        desc_parts.append(f"Text styles: {', '.join(text_styles[:3])}")
                    if design_elements:
                        desc_parts.append(f"Design elements: {', '.join(design_elements[:3])}")
                    if special_features:
                        desc_parts.append(
                            f"Special features: {', '.join(special_features[:3])}"
                        )
                    if visual_description:
                        desc_parts.append(f"Visual description: {visual_description[:200]}")
                    if identification_tips:
                        desc_parts.append(
                            f"Identification tips: {', '.join(identification_tips[:3])}"
                        )
                else:
                    formats = features.get("formats", [])
                    description = features.get("description", "")
                    text_content = features.get("text_content", "")

                    if formats:
                        desc_parts.append(f"Format: {', '.join(formats[:5])}")
                    if description:
                        desc_parts.append(f"Description: {description[:200]}")
                    if text_content:
                        desc_parts.append(f"Text content: {text_content[:200]}")

                country_descriptions.append("\n".join(desc_parts))

        prompt = f"""<role>
You are a license-plate recognition expert. Based on the provided license-plate description text and the candidate countries' plate features, determine which candidate country is most likely.
</role>

<instruction>
Carefully compare the features in the license-plate description text (format, color, style, design elements, etc.) against each candidate country's plate features. Return the result as JSON using the structure defined in <output_format>.
</instruction>

<input>
[License-plate description text]
{plate_description_text}

[Candidate countries' license-plate features]
{chr(10).join(country_descriptions) if country_descriptions else 'No candidate-country feature information'}
</input>

<output_format>
{{
    "analysis": "detailed analysis and reasoning",
    "top_matches": [
        {{
            "country": "country name",
            "confidence": 0.0-1.0,
            "reasons": ["matching reason 1", "matching reason 2", ...]
        }}
    ],
    "best_match": {{
        "country": "best-matching country",
        "confidence": 0.0-1.0,
        "reasoning": "why this country is the best match"
    }}
}}
</output_format>

<validation>
Return only JSON and no additional explanation.
</validation>"""

        try:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"text": prompt}
                    ],
                }
            ]
            response_text = call_vl(messages=messages) or ""

            json_str = response_text.strip()
            if "```json" in json_str:
                json_start = json_str.find("```json") + 7
                json_end = json_str.find("```", json_start)
                if json_end > json_start:
                    json_str = json_str[json_start:json_end].strip()
            elif "```" in json_str:
                json_start = json_str.find("```") + 3
                json_end = json_str.find("```", json_start)
                if json_end > json_start:
                    json_str = json_str[json_start:json_end].strip()

            if "{" in json_str and "}" in json_str:
                start_idx = json_str.find("{")
                end_idx = json_str.rfind("}") + 1
                json_str = json_str[start_idx:end_idx]

            result = json.loads(json_str)
            return result

        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse JSON returned by LLM: {e}")
            logger.warning(f"Raw response: {response_text[:500]}")
            return {
                "analysis": f"JSON parsing failed: {str(e)}",
                "raw_response": response_text[:500],
                "top_matches": [],
                "confidence": 0.0,
            }
        except Exception as e:
            logger.error(f"LLM analysis failed: {e}", exc_info=True)
            return {
                "analysis": f"LLM analysis failed: {str(e)}",
                "top_matches": [],
                "confidence": 0.0,
            }

    def analyze_license_plate(
        self,
        image_path: Optional[str] = None,
        candidate_countries: Optional[List[str]] = None,
        plate_description_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Analyze license plate helper."""
        if plate_description_text and candidate_countries:
            logger.info("Using LLM to analyze license-plate description text")
            logger.info(f"Candidate countries: {candidate_countries}")
            logger.info(f"Plate description: {plate_description_text[:100]}...")

            country_features = self._collect_country_features(candidate_countries)

            if not country_features:
                logger.warning("No license-plate feature information found for candidate countries")
                return {
                    "has_license_plate": True,
                    "detected_plates": [],
                    "country_matches": [],
                    "top_matches": [],
                    "analysis_summary": "No license-plate feature information found for candidate countries",
                    "llm_analysis": None,
                }

            llm_result = self._analyze_with_llm(
                plate_description_text, candidate_countries, country_features
            )

            result = {
                "has_license_plate": True,
                "detected_plates": [],
                "country_matches": [],
                "top_matches": llm_result.get("top_matches", []),
                "llm_analysis": llm_result,
                "candidate_countries_provided": True,
                "candidate_countries": candidate_countries,
            }

            best_match = llm_result.get("best_match")
            if best_match:
                result["analysis_summary"] = (
                    f"LLM analysis result: the most likely matching country is '{best_match.get('country', 'Unknown')}' "
                    f"(confidence: {best_match.get('confidence', 0.0):.2f})。"
                    f"{best_match.get('reasoning', '')}"
                )
            elif llm_result.get("top_matches"):
                best = llm_result["top_matches"][0]
                result["analysis_summary"] = (
                    f"LLM analysis result: the most likely matching country is '{best.get('country', 'Unknown')}' "
                    f"(confidence: {best.get('confidence', 0.0):.2f})"
                )
            else:
                result["analysis_summary"] = "LLM analysis found no matching country"

            return result

        if not image_path or not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file does not exist: {image_path}")

        logger.info(f"Starting license-plate analysis: {image_path}")
        if candidate_countries:
            logger.info(f"Candidate countries: {candidate_countries} (match candidate countries only)")

        vision_result = self.extract_license_plate_with_vision(
            image_path, candidate_countries=candidate_countries
        )

        all_plate_texts = []
        vision_has_text = False
        if vision_result.get("license_plates"):
            for plate in vision_result["license_plates"]:
                plate_text = plate.get("text", "").strip()
                if plate_text:
                    all_plate_texts.append(plate_text)
                    vision_has_text = True

        ocr_text = ""
        if not vision_has_text:
            logger.info("Vision model did not extract plate text; using OCR as supplemental recognition")
            ocr_text = self.extract_license_plate_text(image_path)
            if ocr_text:
                all_plate_texts.append(ocr_text)
        else:
            logger.info("Vision model extracted plate text; skipping OCR")

        unique_plates = list(set([p for p in all_plate_texts if p]))

        all_matches = []
        for plate_text in unique_plates:
            matches = self.match_plate_format(plate_text, candidate_countries)
            if matches:
                all_matches.append(
                    {
                        "plate_text": plate_text,
                        "matches": matches,
                    }
                )

        result = {
            "has_license_plate": vision_result.get("has_license_plate", False)
            or len(unique_plates) > 0,
            "detected_plates": unique_plates,
            "vision_analysis": vision_result,
            "ocr_text": ocr_text,
            "country_matches": all_matches,
            "top_matches": [],
            "candidate_countries_provided": candidate_countries is not None,
            "candidate_countries": candidate_countries or [],
        }

        country_scores = {}
        for match_group in all_matches:
            for match in match_group["matches"]:
                country = match["country"]
                is_candidate = match.get("is_candidate_country", False)

                if country not in country_scores:
                    country_scores[country] = {
                        "country": country,
                        "total_score": 0.0,
                        "match_count": 0,
                        "plates": [],
                        "is_candidate_country": is_candidate,
                        "detailed_reasons": [],
                    }

                country_scores[country]["total_score"] += match["score"]
                country_scores[country]["match_count"] += 1
                country_scores[country]["plates"].append(match_group["plate_text"])
                country_scores[country]["detailed_reasons"].extend(
                    match.get("reasons", [])
                )

        for country_data in country_scores.values():
            country_data["avg_score"] = (
                country_data["total_score"] / country_data["match_count"]
                if country_data["match_count"] > 0
                else 0.0
            )
            country_data["detailed_reasons"] = list(
                set(country_data["detailed_reasons"])
            )

        result["top_matches"] = sorted(
            country_scores.values(),
            key=lambda x: (
                x.get("is_candidate_country", False),
                x["avg_score"],
            ),
            reverse=True,
        )[:5]

        if candidate_countries and result["top_matches"]:
            best_match = result["top_matches"][0]
            if best_match.get("is_candidate_country", False):
                result["analysis_summary"] = (
                    f"License plate matched candidate country '{best_match['country']}'. "
                    f"Match score: {best_match['avg_score']:.2f}. "
                    f"Matched plates: {', '.join(best_match['plates'])}"
                )
            else:
                result["analysis_summary"] = (
                    f"No strong match found within candidate countries; "
                    f"the most likely match is '{best_match['country']}' "
                    f"(score: {best_match['avg_score']:.2f})"
                )
        elif result["top_matches"]:
            best_match = result["top_matches"][0]
            result["analysis_summary"] = (
                f"Most likely matching country: '{best_match['country']}' "
                f"(score: {best_match['avg_score']:.2f})"
            )
        else:
            result["analysis_summary"] = "No matching country found"

        return result


def analyze_license_plate(
    image_path: Optional[str] = None,
    candidate_countries: Optional[List[str]] = None,
    plate_description_text: Optional[str] = None,
) -> Dict[str, Any]:
    """Analyze license plate helper."""
    matcher = LicensePlateMatcher()
    return matcher.analyze_license_plate(
        image_path=image_path,
        candidate_countries=candidate_countries,
        plate_description_text=plate_description_text,
    )
