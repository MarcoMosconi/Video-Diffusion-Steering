"""Paired generation: CPU-seeded initial noise + precomputed embeddings + optional hooks."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch


def latent_shape(tier: dict, z_dim: int = 16, vae_t: int = 4, vae_s: int = 8) -> tuple[int, ...]:
    f_lat = (tier["num_frames"] - 1) // vae_t + 1
    return (1, z_dim, f_lat, tier["height"] // vae_s, tier["width"] // vae_s)


def init_latents(seed: int, tier: dict, z_dim: int = 16) -> torch.Tensor:
    """Device-independent initial noise: same seed => same noise on Colab, Pelle and CPU tests."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randn(latent_shape(tier, z_dim), generator=g, dtype=torch.float32)


@torch.no_grad()
def generate(pipe, cond: torch.Tensor, uncond: torch.Tensor | None, seed: int, tier: dict,
             hooks=None, output_type: str = "np", callback=None,
             callback_tensor_inputs: list[str] | None = None) -> tuple[np.ndarray | torch.Tensor, dict]:
    """Run one video. `cond`/`uncond` must already be padded and in transformer dtype/device.

    Returns (frames (F, H, W, 3) float in [0,1] — or latents if output_type="latent", info dict).
    """
    z_dim = pipe.transformer.config.in_channels
    latents = init_latents(seed, tier, z_dim)
    if hooks is not None:
        hooks.reset()
        hooks.set_branch_embeds(cond, uncond)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    out = pipe(
        prompt_embeds=cond,
        negative_prompt_embeds=uncond,
        height=tier["height"],
        width=tier["width"],
        num_frames=tier["num_frames"],
        num_inference_steps=tier["steps"],
        guidance_scale=tier["guidance_scale"],
        latents=latents,
        output_type=output_type,
        callback_on_step_end=callback,
        callback_on_step_end_tensor_inputs=callback_tensor_inputs or ["latents"],
    ).frames
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    info = {"seed": seed, "wall_s": round(time.time() - t0, 2)}
    if torch.cuda.is_available():
        info["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    video = out[0]
    if output_type == "np":
        info["finite"] = bool(np.isfinite(video).all())
    return video, info


@torch.no_grad()
def decode_latents(pipe, latents: torch.Tensor) -> np.ndarray:
    """Same un-normalisation + VAE decode as WanPipeline.__call__ (diffusers 0.43.0). Returns (F, H, W, 3)."""
    vae = pipe.vae
    lat = latents.to(next(vae.parameters()).device, vae.dtype)
    mean = torch.tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1).to(lat)
    inv_std = 1.0 / torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to(lat)
    video = vae.decode(lat / inv_std + mean, return_dict=False)[0]
    return pipe.video_processor.postprocess_video(video, output_type="np")[0]


def save_mp4(frames: np.ndarray, path: str | Path, fps: int = 16) -> Path:
    import imageio.v3 as iio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = (np.clip(frames, 0, 1) * 255).round().astype(np.uint8)
    iio.imwrite(path, u8, fps=fps, codec="libx264", macro_block_size=1)
    return path
