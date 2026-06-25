"""
facedna_extractor.py — Natural language → structured FaceDNA JSON via Groq LLM.
Supports English, Hindi, and Hinglish with metaphor pre-processing.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from copy import deepcopy
from typing import Any

from groq import Groq

log = logging.getLogger("facestory.facedna_extractor")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL_NAME = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
MAX_RETRIES = 3
RETRY_DELAY_SEC = 1.5

_METAPHOR_PATH = os.path.join(os.path.dirname(__file__), "metaphor_map.json")

DEFAULT_ATTRIBUTES: dict[str, float] = {
    "face_roundness": 0.5, "face_width": 0.5, "face_length": 0.5,
    "jaw_strength": 0.5, "jaw_width": 0.5, "jaw_taper": 0.5,
    "chin_softness": 0.5, "chin_pointiness": 0.5, "cheek_fullness": 0.5,
    "cheekbone_prominence": 0.5, "cheekbone_height": 0.5, "forehead_height": 0.5,
    "forehead_width": 0.5, "eye_size": 0.65, "eye_roundness": 0.6,
    "eye_elongation": 0.5, "eye_openness": 0.7, "eye_depth": 0.5,
    "eye_softness": 0.6, "eye_brightness": 0.6, "interocular_distance": 0.5,
    "eyebrow_thickness": 0.5, "eyebrow_density": 0.5, "eyebrow_arch": 0.5,
    "nose_width": 0.45, "nose_length": 0.5, "nose_tip_roundness": 0.5,
    "nose_bridge_height": 0.5, "nose_projection": 0.5, "upper_lip_fullness": 0.6,
    "lower_lip_fullness": 0.6, "mouth_width": 0.5, "cupid_bow_definition": 0.5,
    "beard_density": 0.0, "mustache_density": 0.0, "hair_volume": 0.7,
    "hair_density": 0.7, "hair_length": 0.6, "wrinkle_density": 0.1,
}

FACEDNA_JSON_SCHEMA = """
Return ONLY valid JSON with this exact structure:
{
  "gender_presentation": "feminine" | "masculine" | "neutral",
  "age_range": "child" | "teens" | "20s" | "30s" | "40s" | "50s+",
  "skin_tone": "fair" | "medium" | "olive" | "dark" | "deep",
  "face_shape": "oval" | "round" | "square" | "heart" | "long" | "diamond",
  "hair_color": "black" | "brown" | "blonde" | "red" | "gray" | "white" | "other",
  "hair_style": "short" | "long" | "curly" | "straight" | "wavy" | "bald" | "ponytail" | "braid" | "medium length",
  "eye_color": "brown" | "blue" | "green" | "hazel" | "black" | "gray",
  "expression": "gentle smile" | "neutral" | "serious" | "laughing" | "soft smile",
  "specific_features": ["list of short literal feature phrases from the description"],
  "attributes": { all numeric keys 0.0-1.0 },
  "needs_clarification": ["optional ambiguous terms"]
}
"""

SYSTEM_PROMPT = f"""You are FaceDNA Extractor for FaceStory AI.
Extract facial attributes from user descriptions in English, Hindi, or Hinglish.

Rules:
1. Detect gender carefully from pronouns and words.
2. Map metaphors to numeric attributes.
3. Numeric attributes use 0.0 (minimal) to 1.0 (maximum).
4. If user says "fat nose" or "bada naak", set nose_width >= 0.85 and add to specific_features.
5. If user says "big forehead", set forehead_height >= 0.88.
6. Feminine descriptions must NEVER default to masculine.
7. Be literal — if user says green eyes, eye_color must be green.
8. Never invent features not mentioned; use sensible defaults only for unstated attributes.

{FACEDNA_JSON_SCHEMA}
"""

def _load_metaphor_map() -> dict[str, dict[str, Any]]:
    try:
        with open(_METAPHOR_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        log.info("Loaded %s metaphor entries", len(data))
        return data
    except OSError as exc:
        log.warning("Could not load metaphor_map.json: %s", exc)
        return {}

METAPHOR_MAP = _load_metaphor_map()

def _get_client() -> Groq:
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY environment variable is not set.")
    return Groq(api_key=GROQ_API_KEY)

def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())

def _detect_gender_heuristic(text: str) -> str | None:
    # ADD "feminine" to this list:
    feminine = [
        "she", "her", "girl", "woman", "female", "ladki", "beti", 
        "aurat", "mahila", "uski", "prettier", "beautiful girl", 
        "pretty girl", "sundar ladki", "feminine"
    ]
    # ADD "masculine" to this list:
    masculine = [
        "he", "his", "him", "boy", "man", "male", "ladka", "beta", 
        "aadmi", "uska", "handsome boy", "handsome man", "masculine"
    ]
    t = _normalize_text(text)
    f_score = sum(1 for w in feminine if w in t)
    m_score = sum(1 for w in masculine if w in t)
    if f_score > m_score:
        return "feminine"
    if m_score > f_score:
        return "masculine"
    return None

def _apply_metaphors(description: str, facedna: dict[str, Any]) -> dict[str, Any]:
    text = _normalize_text(description)
    attrs = facedna.setdefault("attributes", {})
    matched: list[str] = []

    for key, mapping in METAPHOR_MAP.items():
        key_norm = key.replace("_", " ")
        if key in text or key_norm in text:
            matched.append(key)
            for attr, value in mapping.items():
                if attr == "_gender_hint": facedna["gender_presentation"] = value
                elif attr == "_skin_tone_hint": facedna["skin_tone"] = value
                elif attr == "_age_hint": facedna["age_range"] = value
                elif attr == "_hair_color_hint": facedna["hair_color"] = value
                elif attr == "_hair_style_hint": facedna["hair_style"] = value
                elif isinstance(value, (int, float)): attrs[attr] = float(value)

    # ADDITION: Flag for the image generator router
    facedna["is_metaphor"] = len(matched) > 0

    if matched:
        log.debug("Metaphors matched: %s", matched)
        features = facedna.setdefault("specific_features", [])
        for m in matched:
            phrase = m.replace("_", " ")
            if phrase not in features:
                features.append(phrase)

    return facedna

def _clamp_attributes(attrs: dict[str, Any]) -> dict[str, float]:
    result = deepcopy(DEFAULT_ATTRIBUTES)
    for key, default in DEFAULT_ATTRIBUTES.items():
        val = attrs.get(key, default)
        try: result[key] = max(0.0, min(1.0, float(val)))
        except (TypeError, ValueError): result[key] = default
    return result

def _validate_facedna(raw: dict[str, Any], description: str) -> dict[str, Any]:
    facedna: dict[str, Any] = {
        "gender_presentation": raw.get("gender_presentation", "neutral"),
        "age_range": raw.get("age_range", "20s"),
        "skin_tone": raw.get("skin_tone", "medium"),
        "face_shape": raw.get("face_shape", "oval"),
        "hair_color": raw.get("hair_color", "black"),
        "hair_style": raw.get("hair_style", "medium length"),
        "eye_color": raw.get("eye_color", "brown"),
        "expression": raw.get("expression", "gentle smile"),
        "specific_features": list(raw.get("specific_features") or []),
        "attributes": _clamp_attributes(raw.get("attributes") or {}),
        "needs_clarification": list(raw.get("needs_clarification") or []),
        "original_description": description.strip(),
    }

    valid_genders = {"feminine", "masculine", "neutral"}
    if facedna["gender_presentation"] not in valid_genders:
        facedna["gender_presentation"] = "neutral"

    heuristic = _detect_gender_heuristic(description)
    if heuristic:
        facedna["gender_presentation"] = heuristic

    if facedna["gender_presentation"] == "feminine":
        attrs = facedna["attributes"]
        attrs["beard_density"] = min(attrs.get("beard_density", 0.0), 0.05)
        attrs["mustache_density"] = min(attrs.get("mustache_density", 0.0), 0.05)

    facedna = _apply_metaphors(description, facedna)
    facedna = _apply_keyword_overrides(description, facedna)
    return facedna

def _apply_keyword_overrides(description: str, facedna: dict[str, Any]) -> dict[str, Any]:
    text = _normalize_text(description)
    attrs = facedna["attributes"]
    features = facedna.setdefault("specific_features", [])

    # CORRECTED TUPLE SYNTAX
    keyword_rules: list[tuple[list[str], callable]] = [
        (["green eye", "green eyes", "hari aankh", "hari aankhein"], lambda: facedna.update({"eye_color": "green"})),
        (["blue eye", "blue eyes", "neeli aankh"], lambda: facedna.update({"eye_color": "blue"})),
        (["fat nose", "big nose", "wide nose", "moti naak", "badi naak", "mota naak"], lambda: (_set(attrs, "nose_width", 0.88), _add(features, "wide prominent nose"))),
        (["small nose", "patli naak", "choti naak"], lambda: (_set(attrs, "nose_width", 0.22), _add(features, "small narrow nose"))),
        (["big forehead", "large forehead", "bada forehead", "bada maatha"], lambda: (_set(attrs, "forehead_height", 0.92), _add(features, "large prominent forehead"))),
        (["small forehead", "chota maatha", "chota forehead"], lambda: (_set(attrs, "forehead_height", 0.2), _add(features, "small low forehead"))),
        (["big eye", "big eyes", "badi aankh", "badi aankhein"], lambda: _set(attrs, "eye_size", 0.92)),
        (["chubby", "gol chehra", "round face", "full cheeks"], lambda: (_set(attrs, "face_roundness", 0.85), _set(attrs, "cheek_fullness", 0.85))),
        (["spectacles", "glasses", "chashma", "sunglasses"], lambda: _add(features, "wearing glasses, spectacles")),
    ]

    for phrases, action in keyword_rules:
        if any(p in text for p in phrases):
            action()

    return facedna

def _set(attrs: dict, key: str, value: float) -> None: attrs[key] = value
def _add(features: list, phrase: str) -> None:
    if phrase not in features: features.append(phrase)

def _call_groq(description: str) -> dict[str, Any]:
    client = _get_client()
    last_error: Exception | None = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Extract FaceDNA from this description:\n\n{description}\n\nReturn ONLY the JSON object."}
                ],
                temperature=0.15,
                max_tokens=1800,
                response_format={"type": "json_object"},
            )
            content = response.choices[0].message.content or "{}"
            return json.loads(content)
        except Exception as exc:
            last_error = exc
            time.sleep(RETRY_DELAY_SEC * attempt)

    raise RuntimeError(f"FaceDNA extraction failed: {last_error}")

def _fallback_facedna(description: str) -> dict[str, Any]:
    gender = _detect_gender_heuristic(description) or "neutral"
    return _validate_facedna({
        "gender_presentation": gender, "age_range": "20s", "skin_tone": "medium",
        "face_shape": "oval", "hair_color": "black", "hair_style": "medium length",
        "eye_color": "brown", "expression": "gentle smile", "specific_features": [],
        "attributes": deepcopy(DEFAULT_ATTRIBUTES), "needs_clarification": [],
    }, description)

def extract_facedna(description: str) -> dict[str, Any]:
    if not description or not description.strip(): raise ValueError("Description cannot be empty.")
    try: raw = _call_groq(description)
    except Exception as exc:
        log.error("LLM extraction failed: %s", exc)
        raw = {}
    if not raw: return _fallback_facedna(description)
    return _validate_facedna(raw, description)

def check_needs_clarification(facedna: dict[str, Any]) -> list[str]:
    return list(facedna.get("needs_clarification") or [])

def generate_clarification_question(unclear_terms: list[str]) -> str | None:
    if not unclear_terms: return None
    joined = ", ".join(f'"{t}"' for t in unclear_terms[:3])
    return f"Could you describe {joined} more clearly? For example, size, shape, or color."