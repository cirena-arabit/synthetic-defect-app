"""Local (free) AI refinement of a placed defect with Stable Diffusion 1.5 inpainting.

The classical composite already has the real defect in the right place, size and
direction. This model redraws only the masked area around it, partly (strength < 1),
so the result keeps that shape but gains depth, edges and lighting that suit the target
panel. Everything outside the mask is pasted back from the original photo afterwards.
"""
from __future__ import annotations

import threading

import cv2
import numpy as np
from PIL import Image

from app.config import INPAINT_DTYPE, LCM_LORA, LOCAL_INPAINTER
from app.local_vision import device

SIZE = 512
NEGATIVE = ("text, watermark, logo, drawing, cartoon, painting, blurry, oversaturated, "
            "red marks, outline, circle, frame")

_lock = threading.Lock()
_pipe = None


def pipe():
    global _pipe
    with _lock:
        if _pipe is None:
            import torch
            from diffusers import StableDiffusionInpaintPipeline

            dev = device()
            dtype = torch.float16 if (dev == "cuda" and INPAINT_DTYPE == "float16") else torch.float32
            p = StableDiffusionInpaintPipeline.from_pretrained(
                LOCAL_INPAINTER, variant="fp16", torch_dtype=dtype,
                safety_checker=None, requires_safety_checker=False)
            # LCM-LoRA: good results in ~4-6 steps instead of ~30, without the
            # (2x cost) classifier-free guidance pass. Big speed-up on small GPUs.
            from diffusers import LCMScheduler
            p.scheduler = LCMScheduler.from_config(p.scheduler.config)
            p.load_lora_weights(LCM_LORA)
            p.fuse_lora()
            if dev == "cuda":
                # 4 GB GPUs: keep only the active part of the model on the GPU
                p.enable_model_cpu_offload()
                p.enable_attention_slicing()
                p.vae.enable_slicing()
            else:
                p = p.to(dev)
            p.set_progress_bar_config(disable=True)
            _pipe = p
        return _pipe


def prompt_for(scenario) -> str:
    bits = [scenario.appearance, scenario.orientation, scenario.size]
    desc = ", ".join(b.lower() for b in bits if b)
    return (f"close-up photo of a {scenario.defect_type.lower()} on a solid phenolic toilet "
            f"partition panel, {desc}, realistic material damage, sharp focus, natural light")


def refine(crop_bgr: np.ndarray, region: np.ndarray, scenario, seed: int,
           strength: float = 0.5, steps: int = 8) -> np.ndarray:
    """Redraw the masked region of `crop_bgr` (square). Returns a crop of the same size."""
    import torch

    side = crop_bgr.shape[0]
    img = Image.fromarray(cv2.cvtColor(cv2.resize(crop_bgr, (SIZE, SIZE),
                                                  interpolation=cv2.INTER_AREA),
                                       cv2.COLOR_BGR2RGB))
    m = cv2.resize((region > 0).astype(np.uint8) * 255, (SIZE, SIZE),
                   interpolation=cv2.INTER_NEAREST)
    gen = torch.Generator("cpu").manual_seed(seed)
    out = pipe()(prompt=prompt_for(scenario), negative_prompt=NEGATIVE, image=img,
                 mask_image=Image.fromarray(m), strength=strength,
                 num_inference_steps=steps, guidance_scale=1.0, generator=gen,
                 height=SIZE, width=SIZE).images[0]
    out = cv2.cvtColor(np.asarray(out), cv2.COLOR_RGB2BGR)
    return cv2.resize(out, (side, side), interpolation=cv2.INTER_LANCZOS4)
