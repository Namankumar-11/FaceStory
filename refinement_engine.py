"""
refinement_engine.py — Deterministic FaceDNA edits from natural-language feedback.
Avoids LLM calls for common refinements (eyes bigger, more feminine, younger, etc.).
Includes a catch-all injector for unrecognized specific features.
"""

from __future__ import annotations

import logging
import re
from copy import deepcopy
from typing import Any, Callable

log = logging.getLogger("facestory.refinement_engine")

DELTA = 0.18
STRONG_DELTA = 0.28


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def _bump(attrs: dict[str, float], key: str, amount: float) -> None:
    attrs[key] = _clamp(attrs.get(key, 0.5) + amount)


def _set_min(attrs: dict[str, float], key: str, minimum: float) -> None:
    attrs[key] = max(attrs.get(key, 0.5), minimum)


def _set_max(attrs: dict[str, float], key: str, maximum: float) -> None:
    attrs[key] = min(attrs.get(key, 0.5), maximum)


Rule = tuple[re.Pattern[str], Callable[[dict[str, Any], re.Match[str]], None]]


class RefinementEngine:
    """Apply user feedback by editing only relevant FaceDNA fields."""

    RULES: list[Rule] = []

    def __init__(self) -> None:
        self._register_rules()

    def _register_rules(self) -> None:
        if RefinementEngine.RULES:
            return

        def add(pattern: str, handler: Callable[[dict[str, Any], re.Match[str]], None]) -> None:
            RefinementEngine.RULES.append((re.compile(pattern, re.IGNORECASE), handler))
        # Gender / appeal
        
        # ADD THESE TWO NEW RULES:
        add(
            r"\b(girl|woman|female|ladki|aurat|mahila|feminine)\b",
            lambda d, _: _apply_feminine(d),
        )
        add(
            r"\b(boy|man|male|ladka|aadmi|masculine)\b",
            lambda d, _: _apply_masculine(d),
        )
        
        # Keep the existing ones below them:
        add(
            r"(more\s*feminine|prettier|prettiest|cuter|cutest|sundar|beautiful\s*woman|ladki\s*jaisi)",
            lambda d, _: _apply_feminine(d),
        )
        add(
            r"(more\s*masculine|manly|handsome\s*man|mardana|ladka\s*jaisa)",
            lambda d, _: _apply_masculine(d),
        )
        # Eyes
        add(
            r"(bigger|large|badi|bade)\s*(eyes|aankh|aankhein|aankhen)",
            lambda d, _: (_bump(d["attributes"], "eye_size", STRONG_DELTA), _bump(d["attributes"], "eye_openness", 0.1)),
        )
        add(
            r"(smaller|choti|chote)\s*(eyes|aankh|aankhein|aankhen)",
            lambda d, _: (_bump(d["attributes"], "eye_size", -STRONG_DELTA),),
        )
        add(
            r"(round|gol)\s*(eyes|aankh|aankhein)",
            lambda d, _: (_set_min(d["attributes"], "eye_roundness", 0.85),),
        )
        add(
            r"(cat|fox)\s*eyes",
            lambda d, _: (_set_min(d["attributes"], "eye_elongation", 0.88), _set_max(d["attributes"], "eye_openness", 0.55)),
        )

        # Nose
        add(
            r"(bigger|bada|badi|mota|moti|wider|wide)\s*(nose|naak|nak)",
            lambda d, _: (
                _set_min(d["attributes"], "nose_width", 0.88),
                _add_feature(d, "wide prominent nose"),
            ),
        )
        add(
            r"(smaller|chota|choti|patli|patla|narrow)\s*(nose|naak|nak)",
            lambda d, _: (
                _set_max(d["attributes"], "nose_width", 0.22),
                _add_feature(d, "small narrow nose"),
            ),
        )
        add(
            r"(longer|lamba|lambi)\s*(nose|naak|nak)",
            lambda d, _: _set_min(d["attributes"], "nose_length", 0.85),
        )
        add(
            r"(shorter|chota)\s*(nose|naak|nak)",
            lambda d, _: _set_max(d["attributes"], "nose_length", 0.25),
        )

        # Lips
        add(
            r"(fuller|bigger|mote|moti|plump)\s*(lips|lip|honth)",
            lambda d, _: (
                _set_min(d["attributes"], "upper_lip_fullness", 0.85),
                _set_min(d["attributes"], "lower_lip_fullness", 0.88),
            ),
        )
        add(
            r"(thinner|patle|patli)\s*(lips|lip|honth)",
            lambda d, _: (
                _set_max(d["attributes"], "upper_lip_fullness", 0.2),
                _set_max(d["attributes"], "lower_lip_fullness", 0.22),
            ),
        )

        # Jaw / face shape
        add(
            r"(stronger|sharp|tikha|defined)\s*(jaw|jawline|line)",
            lambda d, _: (
                _set_min(d["attributes"], "jaw_strength", 0.88),
                _set_max(d["attributes"], "chin_softness", 0.25),
            ),
        )
        add(
            r"(softer|soft|naram)\s*(jaw|jawline|chehra|face)",
            lambda d, _: (
                _set_max(d["attributes"], "jaw_strength", 0.3),
                _set_min(d["attributes"], "chin_softness", 0.75),
            ),
        )
        add(
            r"(chubby|round|gol|fuller)\s*(face|cheeks|chehra|gaal)",
            lambda d, _: (
                _set_min(d["attributes"], "face_roundness", 0.85),
                _set_min(d["attributes"], "cheek_fullness", 0.85),
            ),
        )
        add(
            r"(slim|slimmer|thin|patla|patli)\s*(face|cheeks|chehra|gaal)",
            lambda d, _: (
                _set_max(d["attributes"], "face_roundness", 0.3),
                _set_max(d["attributes"], "cheek_fullness", 0.25),
                _set_max(d["attributes"], "face_width", 0.35),
            ),
        )

        # Forehead
        add(
            r"(bigger|bada|badi|large|tall|high)\s*(forehead|maatha|matha)",
            lambda d, _: (
                _set_min(d["attributes"], "forehead_height", 0.92),
                _add_feature(d, "large prominent forehead"),
            ),
        )
        add(
            r"(smaller|chota|choti|low)\s*(forehead|maatha|matha)",
            lambda d, _: _set_max(d["attributes"], "forehead_height", 0.22),
        )

        # Gender / appeal
        add(
            r"(more\s*feminine|prettier|prettiest|cuter|cutest|sundar|beautiful\s*woman|ladki\s*jaisi)",
            lambda d, _: _apply_feminine(d),
        )
        add(
            r"(more\s*masculine|manly|handsome\s*man|mardana|ladka\s*jaisa)",
            lambda d, _: _apply_masculine(d),
        )

        # Age
        add(
            r"\b(younger|jawan|young\s*looking)\b",
            lambda d, _: (
                d.update({"age_range": "teens"}),
                _set_max(d["attributes"], "wrinkle_density", 0.05),
            ),
        )
        add(
            r"\b(older|buddha|budha|mature|aged)\b",
            lambda d, _: (
                d.update({"age_range": "50s+"}),
                _set_min(d["attributes"], "wrinkle_density", 0.65),
            ),
        )

        # Cheekbones
        add(
            r"(higher|high|prominent|sharp)\s*(cheekbone|cheekbones|gaal\s*ki\s*haddi)",
            lambda d, _: _set_min(d["attributes"], "cheekbone_prominence", 0.9),
        )

        # Eyebrows
        add(
            r"(thicker|moti|motee|bold)\s*(eyebrow|eyebrows|brow|bhow|bhau)",
            lambda d, _: _set_min(d["attributes"], "eyebrow_thickness", 0.88),
        )
        add(
            r"(thinner|patli|patle)\s*(eyebrow|eyebrows|brow|bhow|bhau)",
            lambda d, _: _set_max(d["attributes"], "eyebrow_thickness", 0.18),
        )

        # Beard & Accessories (NEW: Glasses, Piercings, etc.)
        add(
            r"(more\s*beard|thick\s*beard|ghani\s*dadhi|dadhi)",
            lambda d, _: (
                d.update({"gender_presentation": "masculine"}),
                _set_min(d["attributes"], "beard_density", 0.85),
            ),
        )
        add(
            r"(clean\s*shav|no\s*beard|bina\s*dadhi)",
            lambda d, _: (
                _set_max(d["attributes"], "beard_density", 0.0),
                _set_max(d["attributes"], "mustache_density", 0.0),
            ),
        )
        add(
            r"(spectacles|glasses|chashma|sunglasses)",
            lambda d, _: _add_feature(d, "wearing glasses, spectacles"),
        )
        add(
            r"(freckles|beauty mark|mole|til)",
            lambda d, m: _add_feature(d, m.group(1)),
        )

        # Skin
        add(
            r"\b(fairer|gora|fair\s*skin)\b",
            lambda d, _: d.update({"skin_tone": "fair"}),
        )
        add(
            r"\b(darker|kaala|kaali|dark\s*skin|gehra\s*rang)\b",
            lambda d, _: d.update({"skin_tone": "dark"}),
        )

    def refine(self, current_facedna: dict[str, Any], feedback: str) -> tuple[dict[str, Any], list[str]]:
        if not feedback or not feedback.strip():
            return current_facedna, []

        facedna = deepcopy(current_facedna)
        facedna.setdefault("attributes", {})
        facedna.setdefault("specific_features", [])

        applied: list[str] = []
        text = feedback.strip()

        # 1. Try to match specific deterministic rules
        for pattern, handler in self.RULES:
            match = pattern.search(text)
            if match:
                handler(facedna, match)
                applied.append(pattern.pattern)

        # 2. Try simple modifiers
        if not applied:
            applied.extend(self._apply_simple_modifiers(facedna, text))

        # 3. THE CATCH-ALL: If we STILL didn't match anything, inject the text directly 
        # so SDXL can handle it natively (e.g., "add a red bandana")
        if not applied and text:
            _add_feature(facedna, text)
            applied.append("catch-all-injector")

        if applied:
            log.info("Refinement applied %s rule(s): %s", len(applied), applied[:5])
        else:
            log.info("No deterministic refinement matched: %s", text[:80])

        return facedna, applied

    @staticmethod
    def _apply_simple_modifiers(facedna: dict[str, Any], text: str) -> list[str]:
        """Fallback single-word modifiers."""
        applied: list[str] = []
        lower = text.lower()
        attrs = facedna["attributes"]

        if "prettier" in lower or "prettiest" in lower:
            _apply_feminine(facedna)
            applied.append("prettier")
        if "cuter" in lower or "cutest" in lower:
            _apply_feminine(facedna)
            _set_min(attrs, "eye_size", 0.82)
            _set_min(attrs, "cheek_fullness", 0.65)
            applied.append("cuter")

        return applied


def _apply_feminine(d: dict[str, Any]) -> None:
    d["gender_presentation"] = "feminine"
    attrs = d["attributes"]
    _set_max(attrs, "jaw_strength", 0.38)
    _set_min(attrs, "eye_size", 0.78)
    _set_min(attrs, "chin_softness", 0.65)
    _set_max(attrs, "beard_density", 0.0)
    _set_max(attrs, "mustache_density", 0.0)


def _apply_masculine(d: dict[str, Any]) -> None:
    d["gender_presentation"] = "masculine"
    attrs = d["attributes"]
    _set_min(attrs, "jaw_strength", 0.72)
    _set_max(attrs, "chin_softness", 0.35)


def _add_feature(d: dict[str, Any], phrase: str) -> None:
    features = d.setdefault("specific_features", [])
    if phrase not in features:
        features.append(phrase)


_engine: RefinementEngine | None = None


def get_refinement_engine() -> RefinementEngine:
    global _engine
    if _engine is None:
        _engine = RefinementEngine()
    return _engine


def refine_facedna(current_facedna: dict[str, Any], feedback: str) -> dict[str, Any]:
    updated, _ = get_refinement_engine().refine(current_facedna, feedback)
    return updated