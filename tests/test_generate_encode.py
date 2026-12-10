import numpy as np
import torch

from vdsteer.config import load_config, make_prompt
from vdsteer.encode import PromptCache, pad
from vdsteer.generate import decode_latents, generate


def test_decode_latents_matches_pipeline(tiny_pipe, tier, embeds):
    cond, uncond = embeds
    frames, _ = generate(tiny_pipe, cond, uncond, seed=5, tier=tier)
    lat, _ = generate(tiny_pipe, cond, uncond, seed=5, tier=tier, output_type="latent")
    assert np.allclose(decode_latents(tiny_pipe, lat.unsqueeze(0)), frames, atol=1e-5)


def test_prompt_cache_roundtrip(tmp_path):
    c = PromptCache(tmp_path)
    e = torch.randn(7, 4096)
    c.add(["hello"], [e])
    c2 = PromptCache(tmp_path)  # reload from disk
    assert "hello" in c2 and c2.missing(["hello", "x"]) == ["x"]
    p = c2.get_padded("hello", 512, torch.float16, "cpu")
    assert p.shape == (1, 512, 4096) and p.dtype == torch.float16
    assert torch.equal(p[0, 7:], torch.zeros(505, 4096, dtype=torch.float16))
    assert torch.allclose(pad(e)[0, :7], e)


def test_config_and_prompts():
    cfg = load_config()
    assert all(t["num_frames"] % 4 == 1 and t["height"] % 16 == 0 and t["width"] % 16 == 0
               for t in cfg["tiers"].values())
    assert make_prompt("doctor", "neutral", "en").startswith("A medium close-up shot of a doctor walking")
    assert "kvinnlig läkare" in make_prompt("doctor", "female", "sv")


def test_ensure_encoded_runs_in_subprocess(tmp_path, monkeypatch):
    """The encoder runs in a child process (its RAM/VRAM is returned on exit); parent sees the new cache entries."""
    from vdsteer.encode import ensure_encoded

    monkeypatch.setenv("VDSTEER_FAKE_ENCODER", "1")
    cache = PromptCache(tmp_path)
    info = ensure_encoded(["a doctor", "a nurse"], cache, load_config(), device="cpu")
    assert info["n_encoded"] == 2 and info["fake"]
    assert "a doctor" in cache and cache.get("a nurse").shape == (5, 32)
    assert ensure_encoded(["a doctor"], cache, load_config(), device="cpu")["n_encoded"] == 0
