"""CPU tests on a tiny random Wan pipeline: no downloads, no GPU. These run the real WanPipeline.__call__."""

import numpy as np
import torch

from vdsteer.generate import generate, init_latents, latent_shape
from vdsteer.hooks import SteerSpec, WanHooks, bucket_of, random_like

EDGES = [1000, 900, 750, 500, 250, 0]


def test_bucket_of():
    assert bucket_of(1000, EDGES) == 0
    assert bucket_of(999, EDGES) == 0
    assert bucket_of(800, EDGES) == 1
    assert bucket_of(300, EDGES) == 3
    assert bucket_of(0, EDGES) == 4


def test_latents_paired_and_shape(tier):
    assert latent_shape(tier) == (1, 16, 3, 4, 6)
    assert torch.equal(init_latents(7, tier), init_latents(7, tier))
    assert not torch.equal(init_latents(7, tier), init_latents(8, tier))


def test_call_structure_and_capture_shapes(tiny_pipe, tier, embeds):
    cond, uncond = embeds
    with WanHooks(tiny_pipe.transformer, EDGES, capture_layers=[0, 2], log_calls=True) as hk:
        generate(tiny_pipe, cond, uncond, seed=0, tier=tier, hooks=hk, output_type="latent")
    calls = hk.calls
    # CFG = two separate passes per step, cond first
    assert len(calls) == 2 * tier["steps"]
    assert [c["branch"] for c in calls] == ["cond", "uncond"] * tier["steps"]
    assert [c["step"] for c in calls] == [s for s in range(tier["steps"]) for _ in range(2)]
    assert calls[0]["grid"] == (3, 2, 3)
    assert calls[0]["hidden_states"] == (1, 16, 3, 4, 6)
    assert calls[0]["timestep"] == (1,)
    # timesteps strictly decreasing across steps
    ts = [c["t"] for c in calls[::2]]
    assert all(a > b for a, b in zip(ts, ts[1:]))
    means = hk.capture.means()
    for (branch, layer, bucket), m in means.items():
        assert branch in ("cond", "uncond") and layer in (0, 2)
        assert m.shape == (3, 24)  # (latent frames, D = 2 heads * 12)


def test_alpha_zero_is_identity_and_steering_changes_output(tiny_pipe, tier, embeds):
    cond, uncond = embeds
    base, _ = generate(tiny_pipe, cond, uncond, seed=3, tier=tier, output_type="latent")
    vecs = random_like({1: torch.ones(5, 24)}, seed=0)
    for k in vecs:
        vecs[k] *= 10
    with WanHooks(tiny_pipe.transformer, EDGES, steer=SteerSpec(vecs, alpha=0.0)) as hk:
        same, _ = generate(tiny_pipe, cond, uncond, seed=3, tier=tier, hooks=hk, output_type="latent")
    assert torch.equal(base, same)
    with WanHooks(tiny_pipe.transformer, EDGES, steer=SteerSpec(vecs, alpha=1.0, branch="cond")) as hk:
        steered, _ = generate(tiny_pipe, cond, uncond, seed=3, tier=tier, hooks=hk, output_type="latent")
    assert (steered - base).abs().mean() > 1e-4
    assert len(hk.steer_log[1]) == tier["steps"]  # cond only: once per step
    # hooks are removed on exit
    again, _ = generate(tiny_pipe, cond, uncond, seed=3, tier=tier, output_type="latent")
    assert torch.equal(base, again)


def test_first_k_steps_and_branch_selection(tiny_pipe, tier, embeds):
    cond, uncond = embeds
    vecs = {0: torch.randn(24) * 5}
    with WanHooks(tiny_pipe.transformer, EDGES, steer=SteerSpec(vecs, branch="both", steps=(0, 1))) as hk:
        generate(tiny_pipe, cond, uncond, seed=0, tier=tier, hooks=hk, output_type="latent")
    assert len(hk.steer_log[0]) == 2  # step 0 only, both branches
    with WanHooks(tiny_pipe.transformer, EDGES, steer=SteerSpec(vecs, branch="uncond")) as hk:
        generate(tiny_pipe, cond, uncond, seed=0, tier=tier, hooks=hk, output_type="latent")
    assert len(hk.steer_log[0]) == tier["steps"]


def test_per_frame_vector_hits_only_that_frame(tiny_pipe, tier, embeds):
    """Steer latent frame 1 only at layer 0; capture at layer 0 (post-steer) must shift only frame 1."""
    cond, uncond = embeds
    with WanHooks(tiny_pipe.transformer, EDGES, capture_layers=[0]) as hk:
        generate(tiny_pipe, cond, uncond, seed=0, tier=tier, hooks=hk, output_type="latent")
    m0 = hk.capture.means()
    v = torch.zeros(1, 3, 24)
    v[0, 1] = 3.0
    with WanHooks(tiny_pipe.transformer, EDGES, capture_layers=[0],
                  steer=SteerSpec({0: v}, alpha=1.0, branch="cond", steps=(0, 1))) as hk:
        generate(tiny_pipe, cond, uncond, seed=0, tier=tier, hooks=hk, output_type="latent")
    m1 = hk.capture.means()
    key = ("cond", 0, 0)  # bucket 0 (t >= 900) contains only step 0 for this 3-step schedule
    d = (m1[key] - m0[key]).abs().mean(-1)
    assert d[1] > 1.0 and d[0] < 1e-5


def test_decode_runs(tiny_pipe, tier, embeds):
    cond, uncond = embeds
    frames, info = generate(tiny_pipe, cond, uncond, seed=0, tier=tier)
    assert frames.shape == (9, 32, 48, 3) and info["finite"]
    assert np.all((frames >= 0) & (frames <= 1))


def test_load_without_text_encoder_folder(tiny_pipe, tmp_path):
    """Mirrors models.load_wan13: model_index lists umT5 but text_encoder/ was never downloaded."""
    import json

    from diffusers import WanPipeline

    tiny_pipe.save_pretrained(tmp_path)
    idx = json.loads((tmp_path / "model_index.json").read_text())
    idx["text_encoder"] = ["transformers", "UMT5EncoderModel"]
    idx["tokenizer"] = ["transformers", "T5TokenizerFast"]
    (tmp_path / "model_index.json").write_text(json.dumps(idx))
    assert not (tmp_path / "text_encoder").exists()
    pipe = WanPipeline.from_pretrained(tmp_path, text_encoder=None, tokenizer=None)
    assert pipe.text_encoder is None and len(pipe.transformer.blocks) == 3
