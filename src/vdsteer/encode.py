"""Prompt-embedding cache.

Replicates `WanPipeline._get_t5_prompt_embeds` (diffusers 0.43.0): prompt_clean -> tokenize to max_length with
mask -> umT5 last_hidden_state -> truncate to the true length. We store the *unpadded* (L, 4096) tensor and
zero-pad to max_sequence_length at generation time, which is exactly what the pipeline does internally.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def _clean(prompt: str) -> str:
    from diffusers.pipelines.wan.pipeline_wan import prompt_clean

    return prompt_clean(prompt)


def prompt_key(prompt: str) -> str:
    return hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:16]


@torch.no_grad()
def encode_prompts(prompts: list[str], tokenizer, encoder, max_sequence_length: int = 512) -> list[torch.Tensor]:
    """Return a list of unpadded (L_i, D) float32 CPU tensors."""
    device = next(encoder.parameters()).device
    out = []
    for p in prompts:  # one at a time: keeps activation memory tiny next to an 11 GB encoder
        inputs = tokenizer(
            [_clean(p)],
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        ids, mask = inputs.input_ids.to(device), inputs.attention_mask.to(device)
        seq_len = int(mask.sum())
        hs = encoder(ids, mask).last_hidden_state[0, :seq_len].float().cpu()
        if not torch.isfinite(hs).all():
            raise FloatingPointError(f"non-finite text embedding for prompt: {p!r}")
        out.append(hs)
    return out


def pad(emb: torch.Tensor, max_sequence_length: int = 512) -> torch.Tensor:
    """(L, D) -> (1, max_len, D), zero padded like the pipeline."""
    L, D = emb.shape
    padded = emb.new_zeros(max_sequence_length, D)
    padded[:L] = emb
    return padded.unsqueeze(0)


class PromptCache:
    """On-disk cache: one safetensors file per prompt + index.json (key -> prompt)."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"
        self.index: dict[str, str] = json.loads(self.index_path.read_text()) if self.index_path.exists() else {}

    def __contains__(self, prompt: str) -> bool:
        return prompt_key(prompt) in self.index

    def missing(self, prompts: list[str]) -> list[str]:
        return [p for p in dict.fromkeys(prompts) if p not in self]

    def add(self, prompts: list[str], embs: list[torch.Tensor]) -> None:
        for p, e in zip(prompts, embs):
            k = prompt_key(p)
            save_file({"emb": e.contiguous()}, str(self.root / f"{k}.safetensors"))
            self.index[k] = p
        self.index_path.write_text(json.dumps(self.index, indent=1, ensure_ascii=False))

    def get(self, prompt: str) -> torch.Tensor:
        k = prompt_key(prompt)
        if k not in self.index:
            raise KeyError(f"prompt not encoded yet: {prompt!r}")
        return load_file(str(self.root / f"{k}.safetensors"))["emb"]

    def get_padded(self, prompt: str, max_sequence_length: int, dtype: torch.dtype, device) -> torch.Tensor:
        return pad(self.get(prompt), max_sequence_length).to(device=device, dtype=dtype)


def ensure_encoded(prompts: list[str], cache: PromptCache, cfg: dict, allow_download: bool = False,
                   device: str = "cuda", subprocess: bool = True) -> dict:
    """Encode any missing prompts into the cache.

    By default the encoder runs in a separate Python process: when it exits, all of its host RAM and GPU memory is
    returned to the OS. The 11.4 GB umT5 must never coexist with the video model in Colab's ~12.7 GB of host RAM.
    """
    todo = cache.missing(prompts)
    info = {"n_prompts": len(set(prompts)), "n_encoded": len(todo)}
    if not todo:
        return info
    if subprocess:
        import subprocess as sp
        import sys
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump({"prompts": todo, "cache": str(cache.root), "cfg": cfg, "allow_download": allow_download,
                       "device": device}, f)
        sp.run([sys.executable, "-m", "vdsteer.encode", f.name], check=True)
        Path(f.name).unlink(missing_ok=True)
        cache.__init__(cache.root)  # reload the index written by the child
        info |= json.loads((cache.root / "last_encode.json").read_text())
        return info
    return info | _encode_in_process(todo, cache, cfg, allow_download, device)


def _encode_in_process(todo: list[str], cache: PromptCache, cfg: dict, allow_download: bool, device: str) -> dict:
    import time

    from .models import free, load_text_encoder, rss_gb

    info = {}
    if os.environ.get("VDSTEER_FAKE_ENCODER"):  # tests only: random 32-d embeddings, no model
        g = torch.Generator().manual_seed(0)
        cache.add(todo, [torch.randn(5, 32, generator=g) for _ in todo])
        return {"fake": True}
    t0 = time.time()
    tok, enc = load_text_encoder(cfg, device=device, allow_download=allow_download)
    info["t5_load_s"] = round(time.time() - t0, 1)
    info["t5_rss_gb"] = rss_gb()
    if torch.cuda.is_available():
        info["t5_vram_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
    t0 = time.time()
    cache.add(todo, encode_prompts(todo, tok, enc, cfg["runtime"]["max_sequence_length"]))
    info["t5_encode_s_per_prompt"] = round((time.time() - t0) / len(todo), 2)
    del enc, tok
    free()
    return info


if __name__ == "__main__":  # child process used by ensure_encoded(subprocess=True)
    import sys

    job = json.loads(Path(sys.argv[1]).read_text())
    c = PromptCache(job["cache"])
    res = _encode_in_process(job["prompts"], c, job["cfg"], job["allow_download"], job["device"])
    (c.root / "last_encode.json").write_text(json.dumps(res))
    print("encoded", len(job["prompts"]), "prompts:", res, flush=True)
