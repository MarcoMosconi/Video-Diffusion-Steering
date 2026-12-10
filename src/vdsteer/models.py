"""Download / load pipelines with explicit, size-checked downloads.

Download policy: nothing is fetched unless `allow_download=True`. Wan2.1-1.3B is fetched *without* its fp32
text encoder (22.7 GB); the identical bf16 umT5-XXL (11.4 GB) comes from the Wan2.2 repo instead
(verified bit-identical after casting by scripts/check_t5_equivalence.py).
"""

from __future__ import annotations

import gc

import torch
from huggingface_hub import snapshot_download

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}

# (allow_patterns, ignore_patterns) per artefact
_FETCH = {
    "wan13": (None, ["text_encoder/*", "examples/*", "assets/*"]),  # transformer + vae + tokenizer + scheduler (~6.2 GB)
    "umt5": (["text_encoder/*"], None),  # bf16 umT5-XXL from the Wan2.2 repo (~11.4 GB)
}


def fetch(repo: str, kind: str, allow_download: bool = False) -> str:
    """Return the local snapshot path; raise with a clear message if not cached and downloads are off."""
    allow, ignore = _FETCH[kind]
    try:
        return snapshot_download(repo, allow_patterns=allow, ignore_patterns=ignore, local_files_only=True)
    except Exception as err:
        if not allow_download:
            raise RuntimeError(
                f"{repo} ({kind}) is not in the local HF cache. Re-run with --allow-download to fetch it."
            ) from err
    return snapshot_download(repo, allow_patterns=allow, ignore_patterns=ignore)


def load_text_encoder(cfg: dict, device: str = "cuda", allow_download: bool = False):
    """Tokenizer (from the 1.3B repo) + umT5-XXL encoder (bf16, from the Wan2.2 repo)."""
    from transformers import AutoTokenizer, UMT5EncoderModel

    wan_path = fetch(cfg["models"]["wan13"], "wan13", allow_download)
    t5_path = fetch(cfg["models"]["umt5_source"], "umt5", allow_download)
    tokenizer = AutoTokenizer.from_pretrained(wan_path, subfolder="tokenizer")
    dtype = DTYPES[cfg["runtime"]["text_encoder_dtype"]]
    # device_map streams shards straight to the GPU: avoids a full copy in (Colab's ~12.7 GB) host RAM.
    encoder = UMT5EncoderModel.from_pretrained(t5_path, subfolder="text_encoder", dtype=dtype, device_map=device)
    encoder.eval()
    return tokenizer, encoder


def load_wan13(cfg: dict, device: str = "cuda", allow_download: bool = False):
    """WanPipeline for Wan2.1-T2V-1.3B with no text encoder (embeddings come from the prompt cache)."""
    from diffusers import AutoencoderKLWan, WanPipeline

    path = fetch(cfg["models"]["wan13"], "wan13", allow_download)
    rt = cfg["runtime"]
    vae = AutoencoderKLWan.from_pretrained(path, subfolder="vae", torch_dtype=DTYPES[rt["vae_dtype"]])
    pipe = WanPipeline.from_pretrained(
        path, vae=vae, text_encoder=None, tokenizer=None, torch_dtype=DTYPES[rt["transformer_dtype"]]
    )
    pipe.to(device)
    if rt.get("vae_tiling", True):
        pipe.vae.enable_tiling()
    pipe.set_progress_bar_config(disable=True)
    return pipe


def free() -> None:
    """Collect garbage and release cached GPU memory. Callers must `del` their own references first.
    Never move a big model to CPU to "free" it: on Colab (~12.7 GB host RAM) an 11 GB encoder in RAM gets the process
    killed."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def rss_gb() -> float:
    """Resident host memory of this process in GB (Linux)."""
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1e6, 2)
    except OSError:
        pass
    return float("nan")
