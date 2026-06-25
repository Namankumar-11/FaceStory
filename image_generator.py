"""
image_generator.py — FaceDNA → SDXL prompt builder and image generation.
"""

from __future__ import annotations
import logging
import random
from typing import Any
from PIL import Image, ImageEnhance
from pipeline import generate_image

Mode = str

log = logging.getLogger("facestory.image_generator")

def _bucket(value: float, low: str, mid: str, high: str, lo: float = 0.33, hi: float = 0.67) -> str:
    if value <= lo: return low
    if value >= hi: return high
    return mid

class PromptBuilder:
    GENDER_POSITIVE = {
        "feminine": "portrait of one adult woman, female person, feminine face, soft feminine facial features, woman, female, girl, no beard, no mustache",
        "masculine": "portrait of one adult man, male person, masculine face, masculine jawline, man, male, boy, no makeup, no lipstick",
        "neutral": "portrait of one androgynous young adult, gender-neutral face, soft balanced features",
    }
    GENDER_NEGATIVE = {
        "feminine": "man, male, masculine, boy, beard, mustache, stubble, adam's apple, male jaw",
        "masculine": "woman, female, feminine, girl, makeup, lipstick, long eyelashes, breasts",
        "neutral": "",
    }
    AGE_MAP = {
        "child": "child around 10 years old, youthful innocent face", "teens": "teenager around 16 years old, youthful face",
        "20s": "young adult in their twenties, 25 years old appearance", "30s": "adult in their thirties, mature but youthful",
        "40s": "adult in their forties, mature face", "50s+": "older adult over fifty, visible age lines, mature skin",
    }
    SKIN_MAP = {
        "fair": "fair light skin tone, porcelain complexion", "medium": "medium wheatish brown skin tone, warm complexion",
        "olive": "olive tan skin tone, Mediterranean complexion", "dark": "deep brown skin tone, rich melanin complexion",
        "deep": "very dark ebony skin tone, deep rich complexion",
    }
    FACE_SHAPE_MAP = {
        "oval": "oval face shape, balanced proportions", "round": "round full face shape, soft rounded cheeks",
        "square": "square face shape, wide strong jaw", "heart": "heart-shaped face, wider forehead tapering to chin",
        "long": "long narrow face shape, elongated face", "diamond": "diamond face shape, prominent cheekbones",
    }
    HAIR_COLOR_MAP = {
        "black": "black hair", "brown": "brown hair", "blonde": "blonde hair",
        "red": "red hair", "gray": "gray hair", "white": "white hair", "other": "unusual hair color",
    }

    @classmethod
    def build(cls, facedna: dict[str, Any], mode: Mode) -> tuple[str, str]:
        is_metaphor = facedna.get("is_metaphor", False)
        raw_description = facedna.get("original_description", "")
        
        # --- BRANCH A: METAPHOR MATCH (Cute/Stylized) ---
        if is_metaphor:
            positive = (
                f"3D animation style, cute, funny, visually appealing illustration. "
                f"Concept: {raw_description}. "
                f"vibrant colors, Pixar style character, masterpiece, best quality, clean background"
            )
            negative = "photo, photorealistic, ugly, grotesque, horror, noisy, oversaturated, deformed, distorted, bad anatomy"
            return positive, negative

        # --- BRANCH B: EXACT DESCRIPTIVE MATCH ---
        attrs = facedna.get("attributes") or {}
        gender = facedna.get("gender_presentation", "neutral")
        age = facedna.get("age_range", "20s")
        skin = facedna.get("skin_tone", "medium")
        face_shape = facedna.get("face_shape", "oval")
        specific = facedna.get("specific_features") or []

        segments: list[str] = []
        segments.append(cls.GENDER_POSITIVE.get(gender, cls.GENDER_POSITIVE["neutral"]))
        segments.append(cls.AGE_MAP.get(age, cls.AGE_MAP["20s"]))
        segments.append(cls.SKIN_MAP.get(skin, cls.SKIN_MAP["medium"]))
        segments.append(cls.FACE_SHAPE_MAP.get(face_shape, cls.FACE_SHAPE_MAP["oval"]))
        segments.append(cls._eyes_description(attrs, facedna.get("eye_color", "brown")))
        segments.append(cls._hair_description(attrs, facedna.get("hair_color", "brown"), facedna.get("hair_style", "medium")))

        # Inject specific features explicitly (e.g. "wearing glasses") so SDXL prioritizes them
        if specific:
            segments.append(", ".join(str(f) for f in specific))

        style_positive, style_negative = cls._style_block(mode)
        segments.insert(0, style_positive)

        structured_part = ", ".join(s for s in segments if s)
        
        positive = (
            f"{structured_part}. "
            f"Additional facial details exactly as described: {raw_description}. "
            f"Follow the facial description accurately. single person, solo portrait, masterpiece, high quality portrait, highly detailed"
        )
        
        negative_parts = [
            style_negative,
            cls.GENDER_NEGATIVE.get(gender, ""),
            "two faces, multiple people, duplicate face, extra eyes, extra nose, extra mouth",
            "deformed, distorted, disfigured, bad anatomy, wrong proportions, asymmetry",
            "blurry, low quality, watermark, text, logo, cropped head, out of frame",
            "child, toddler, baby, chibi, loli"
        ]
        negative = ", ".join(p for p in negative_parts if p)
        
        return positive, negative

    # Helper methods remain the same
    @classmethod
    def _eyes_description(cls, attrs: dict, eye_color: str) -> str:
        size = _bucket(attrs.get("eye_size", 0.65), "small narrow eyes", "medium sized eyes", "very large expressive eyes")
        roundness = _bucket(attrs.get("eye_roundness", 0.6), "almond shaped eyes", "balanced eye shape", "big round eyes")
        return f"{size}, {roundness}, {eye_color} colored eyes".replace(", ,", ",")

    @classmethod
    def _hair_description(cls, attrs: dict, hair_color: str, hair_style: str) -> str:
        color = cls.HAIR_COLOR_MAP.get(hair_color, f"{hair_color} hair")
        length = _bucket(attrs.get("hair_length", 0.6), "short hair", "medium length hair", "long flowing hair")
        if hair_style and hair_style not in ("medium length", "medium"): length = hair_style
        return f"{color}, {length}"

    @classmethod
    def _style_block(cls, mode: Mode) -> tuple[str, str]:
        if mode == "caricature": return ("caricature, cute appealing caricature portrait, clean illustration, masterpiece, studio lighting", "photo, photorealistic, ugly, grotesque, noisy")
        if mode == "cartoon": return ("cute cartoon portrait, 3d pixar style character, bright friendly colors, masterpiece", "realistic photo, ugly, scary, gritty, noisy")
        return ("professional portrait photograph, photorealistic, 85mm lens, sharp detailed skin texture, masterpiece", "cartoon, anime, caricature, illustration, ugly, waxy skin")


def generate(facedna: dict[str, Any], mode: str = "caricature", seed: int | None = None) -> tuple[Image.Image, int, str, str]:
    prompt, negative = PromptBuilder.build(facedna, mode)
    if seed is None: seed = random.randint(0, 2_147_483_647)
    image = generate_image(prompt, negative, mode=mode, seed=seed)
    if mode in ("caricature", "cartoon"):
        image = ImageEnhance.Color(image).enhance(1.15)
        image = ImageEnhance.Contrast(image).enhance(1.08)
        image = ImageEnhance.Sharpness(image).enhance(1.05)
    return image, seed, prompt, negative

def get_image_generator():
    class _Gen: generate = staticmethod(generate)
    return _Gen()

def generate_face(facedna: dict[str, Any], mode: str = "caricature", seed: int | None = None) -> tuple[Image.Image, int]:
    image, seed, _, _ = generate(facedna, mode, seed)
    return image, seed