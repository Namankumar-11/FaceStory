"""
pipeline.py — Load SDXL once, generate images safely.
Optimized for Juggernaut-XL-v9 using DPM++ 2M Karras.
"""

from __future__ import annotations

import gc
import logging
import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLPipeline

log = logging.getLogger("facestory.pipeline")

MODEL_ID = "RunDiffusion/Juggernaut-XL-v9"

# Juggernaut XL sweet spot is usually 30-35 steps for Karras schedulers
STYLE_SETTINGS = {
    "caricature": {"steps": 30, "guidance": 7.0, "width": 832, "height": 1024},
    "cartoon": {"steps": 30, "guidance": 7.0, "width": 832, "height": 1024},
    "realistic": {"steps": 30, "guidance": 7.5, "width": 832, "height": 1024},
}

_pipe: StableDiffusionXLPipeline | None = None


def load_pipeline() -> StableDiffusionXLPipeline:
    """Load model only the first time. After that, reuse it."""
    global _pipe

    if _pipe is not None:
        return _pipe

    log.info("Loading SDXL model: %s (first run downloads ~6GB)", MODEL_ID)

    _pipe = StableDiffusionXLPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
        # low_cpu_mem_usage is True by default in recent Diffusers versions
    )

    # OPTIMIZATION: Juggernaut XL strongly prefers DPM++ 2M Karras.
    # This ensures exact details (like glasses or beauty marks) are rendered sharply.
    _pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        _pipe.scheduler.config,
        use_karras_sigmas=True,
        algorithm_type="dpmsolver++"
    )

    _pipe = _pipe.to("cuda")

    # VRAM Optimizations
    _pipe.enable_attention_slicing()
    _pipe.vae.enable_slicing()
    _pipe.vae.enable_tiling()
    
    log.info("Model loaded successfully on CUDA")
    return _pipe


def reset_scheduler() -> None:
    """
    Reset scheduler state to prevent index bugs during successive generations.
    Maintains the Karras configuration.
    """
    global _pipe
    if _pipe is not None:
        _pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            _pipe.scheduler.config,
            use_karras_sigmas=True,
            algorithm_type="dpmsolver++"
        )


def cleanup_gpu() -> None:
    """Aggressive memory clearing after generation."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def generate_image(
    prompt: str,
    negative_prompt: str,
    mode: str = "caricature",
    seed: int = 42,
):
    """Run SDXL with the given prompts and return a PIL image."""
    pipe = load_pipeline()
    reset_scheduler()

    settings = STYLE_SETTINGS.get(mode, STYLE_SETTINGS["caricature"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = torch.Generator(device=device).manual_seed(seed)

    log.info("Generating — mode=%s seed=%s steps=%s", mode, seed, settings["steps"])

    with torch.inference_mode():
        # Optional debug prints to ensure tensors are on the GPU
        # print("UNET:", next(pipe.unet.parameters()).device)
        # print("VAE:", next(pipe.vae.parameters()).device)
        
        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=settings["steps"],
            guidance_scale=settings["guidance"],
            width=settings["width"],
            height=settings["height"],
            generator=generator,
        )

    cleanup_gpu()
    return result.images[0]