"""
app.py — FaceStory AI Streamlit application.
"""

from __future__ import annotations
import io
import logging
import traceback
import streamlit as st
from PIL import Image

from facedna_extractor import check_needs_clarification, extract_facedna, generate_clarification_question
from image_generator import get_image_generator
from refinement_engine import get_refinement_engine

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s — %(message)s")
log = logging.getLogger("facestory.app")

st.set_page_config(page_title="FaceStory AI", page_icon="🎭", layout="wide")

_DEFAULTS = {
    "facedna": None, "image": None, "seed": None, "mode": "caricature",
    "last_prompt": "", "last_negative": "", "description": "",
    "refinement_log": [], "error": None,
}
for key, val in _DEFAULTS.items():
    if key not in st.session_state: st.session_state[key] = val

def _run_generation(facedna: dict, mode: str, seed: int | None = None, label: str = "generate") -> bool:
    try:
        st.session_state.error = None
        gen = get_image_generator()
        image, used_seed, prompt, negative = gen.generate(facedna, mode=mode, seed=seed)

        st.session_state.facedna = facedna
        st.session_state.image = image
        st.session_state.seed = used_seed
        st.session_state.mode = mode
        st.session_state.last_prompt = prompt
        st.session_state.last_negative = negative
        log.info("%s OK — seed=%s mode=%s", label, used_seed, mode)
        return True
    except Exception as exc:
        st.session_state.error = str(exc)
        log.error("%s failed: %s\n%s", label, exc, traceback.format_exc())
        return False

with st.sidebar:
    st.header("Settings")
    mode = st.selectbox("Portrait style", ["caricature", "cartoon", "realistic"], index=["caricature", "cartoon", "realistic"].index(st.session_state.mode))
    st.caption("Model: Juggernaut-XL-v9")
    st.divider()
    if st.session_state.seed is not None: st.caption(f"Current seed: `{st.session_state.seed}`")
    if st.button("Clear session", use_container_width=True):
        for key, val in _DEFAULTS.items(): st.session_state[key] = val if not isinstance(val, list) else []
        st.rerun()

st.title("🎭 FaceStory AI")
st.caption("Describe a face in English, Hindi, or Hinglish → get a cute, consistent portrait.")

col_input, col_output = st.columns([1, 1])

with col_input:
    st.subheader("1. Describe the face")
    description = st.text_area("Face description", value=st.session_state.description, placeholder="Example: Ladki with spectacles, green eyes, and messy bangs", height=140, key="description_input")

    gen_col1, gen_col2 = st.columns(2)
    with gen_col1: generate_btn = st.button("✨ Generate portrait", type="primary", use_container_width=True)
    with gen_col2: new_variation_btn = st.button("🎲 New variation", use_container_width=True, disabled=st.session_state.facedna is None)

    if generate_btn:
        if not description.strip():
            st.warning("Please enter a face description.")
        else:
            st.session_state.description = description
            with st.spinner("Extracting FaceDNA and generating portrait…"):
                try:
                    facedna = extract_facedna(description)
                    
                    # UI ROUTING INDICATOR
                    if facedna.get("is_metaphor"):
                        st.toast("🎭 Metaphor detected! Generating stylized image...", icon="✨")
                    else:
                        st.toast("📏 Exact description detected! Enforcing strict details.", icon="🔍")
                        
                    unclear = check_needs_clarification(facedna)
                    if unclear: st.info(generate_clarification_question(unclear))
                    
                    ok = _run_generation(facedna, mode, seed=None, label="initial_generate")
                    if ok: st.success("Portrait generated!")
                    else: st.error(f"Generation failed: {st.session_state.error}")
                except Exception as exc:
                    st.error(f"Extraction failed: {exc}")
                    log.exception("Extract failed")

    if new_variation_btn and st.session_state.facedna:
        with st.spinner("Creating new variation…"):
            if _run_generation(st.session_state.facedna, mode, seed=None, label="new_variation"): st.success("New variation ready!")
            else: st.error(st.session_state.error)

    st.subheader("2. Refine features")
    refinement = st.text_input("Refinement feedback", placeholder="eyes bigger, more feminine, younger…", key="refinement_input")

    ref_col1, ref_col2 = st.columns(2)
    with ref_col1: refine_btn = st.button("🔧 Apply refinement", use_container_width=True)
    with ref_col2: regen_same_btn = st.button("♻️ Regenerate (same FaceDNA)", use_container_width=True, disabled=st.session_state.facedna is None)

    quick_refs = ["eyes bigger", "nose smaller", "more feminine", "younger", "cuter", "stronger jawline", "chubby cheeks", "bigger forehead"]
    st.caption("Quick refinements:")
    qcols = st.columns(4)
    quick_clicked = None
    for i, label in enumerate(quick_refs):
        if qcols[i % 4].button(label, key=f"quick_{label}"): quick_clicked = label

    active_feedback = quick_clicked or (refinement if refine_btn else None)

    if active_feedback and st.session_state.facedna:
        engine = get_refinement_engine()
        updated, applied = engine.refine(st.session_state.facedna, active_feedback)
        st.session_state.refinement_log.append({"feedback": active_feedback, "rules": applied, "facedna": updated})
        with st.spinner(f"Applying «{active_feedback}» and regenerating…"):
            if _run_generation(updated, mode, seed=None, label="refine_regenerate"): st.success(f"Refined: {active_feedback}")
            else: st.error(st.session_state.error)

    elif regen_same_btn and st.session_state.facedna:
        with st.spinner("Regenerating with current FaceDNA…"):
            if _run_generation(st.session_state.facedna, mode, seed=None, label="regenerate_same_facedna"): st.success("Regenerated!")
            else: st.error(st.session_state.error)

with col_output:
    st.subheader("Portrait")
    if st.session_state.image:
        st.image(st.session_state.image, use_container_width=True)
        buf = io.BytesIO()
        st.session_state.image.save(buf, format="PNG")
        st.download_button("⬇️ Download PNG", data=buf.getvalue(), file_name="facestory_portrait.png", mime="image/png", use_container_width=True)
    else:
        st.info("Your generated portrait will appear here.")

with st.expander("🔍 Debug — FaceDNA, prompts & logs", expanded=False):
    if st.session_state.facedna:
        st.markdown("**FaceDNA JSON**")
        st.json(st.session_state.facedna)
    if st.session_state.last_prompt:
        st.markdown("**Positive prompt** (exact text sent to SDXL)")
        st.code(st.session_state.last_prompt, language=None)
    if st.session_state.last_negative:
        st.markdown("**Negative prompt**")
        st.code(st.session_state.last_negative, language=None)