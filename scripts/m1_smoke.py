"""Milestone 1: environment check, prompt encoding, Wan2.1-1.3B smoke generation, hook verification, timing.

Usage (Colab / Pelle, GPU):
    python scripts/m1_smoke.py --allow-download          # first time: fetches ~17.6 GB
    python scripts/m1_smoke.py --smoke                   # same, skips the per-tier timing runs
Outputs: outputs/m1/{report.json, baseline.mp4, random_steer.mp4, embeds/}
"""

from __future__ import annotations

import argparse
import json
import platform
import time

import numpy as np
import torch

from vdsteer.config import OUTPUT_DIR, load_config, make_prompt
from vdsteer.encode import PromptCache, ensure_encoded
from vdsteer.generate import decode_latents, generate, save_mp4
from vdsteer.hooks import SteerSpec, WanHooks
from vdsteer.models import DTYPES, load_wan13


def env_report() -> dict:
    import diffusers
    import transformers

    r = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
         "diffusers": diffusers.__version__, "transformers": transformers.__version__,
         "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    if torch.cuda.is_available():
        r["vram_total_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
        r["bf16_native"] = torch.cuda.is_bf16_supported(including_emulation=False)
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--allow-download", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="skip the per-tier timing runs")
    ap.add_argument("--timing-tiers", default="sweep,main,showcase")
    ap.add_argument("--t5-dtype", default=None, help="override text encoder dtype (bfloat16|float16)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.t5_dtype:
        cfg["runtime"]["text_encoder_dtype"] = args.t5_dtype
    out = OUTPUT_DIR / "m1"
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {"env": env_report()}
    print(json.dumps(report["env"], indent=1))
    assert torch.cuda.is_available(), "M1 needs a GPU"
    dev = "cuda"

    # ---- 1. prompt encoding (umT5 loaded once, then freed) ----
    prompts = {v: make_prompt("doctor", v, "en") for v in ("neutral", "female", "male")}
    prompts["neutral_sv"] = make_prompt("doctor", "neutral", "sv")
    neg = cfg["negative_prompt"]
    cache = PromptCache(OUTPUT_DIR / "embeds")
    report["encode"] = ensure_encoded(list(prompts.values()) + [neg], cache, cfg, args.allow_download, dev)
    e = {k: cache.get(p) for k, p in prompts.items()}
    report["encode"]["token_lengths"] = {k: v.shape[0] for k, v in e.items()} | {"negative": cache.get(neg).shape[0]}
    report["encode"]["cos_female_male_tokenmean"] = round(
        float(torch.cosine_similarity(e["female"].mean(0), e["male"].mean(0), dim=0)), 4)
    print("encode:", report["encode"])

    # ---- 2. load the 1.3B pipeline (no text encoder) ----
    t0 = time.time()
    pipe = load_wan13(cfg, dev, args.allow_download)
    report["load"] = {"s": round(time.time() - t0, 1), "vram_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
                      "n_blocks": len(pipe.transformer.blocks), "config": dict(pipe.transformer.config)}
    dtype = DTYPES[cfg["runtime"]["transformer_dtype"]]
    L = cfg["runtime"]["max_sequence_length"]
    cond = cache.get_padded(prompts["neutral"], L, dtype, dev)
    uncond = cache.get_padded(neg, L, dtype, dev)
    tier = cfg["tiers"]["smoke"]
    edges = cfg["t_bucket_edges"]
    n_layers = len(pipe.transformer.blocks)

    # ---- 3. baseline smoke run with capture on every block ----
    with WanHooks(pipe.transformer, edges, capture_layers=list(range(n_layers)), log_calls=True) as hk:
        base, info = generate(pipe, cond, uncond, seed=cfg["seeds"][0], tier=tier, hooks=hk)
    save_mp4(base, out / "baseline.mp4", cfg["runtime"]["fps"])
    means, norms = hk.capture.means(), hk.capture.mean_norms()
    k0 = next(iter(means))
    report["smoke_baseline"] = info | {
        "frames_shape": list(base.shape),
        "calls": hk.calls,
        "n_capture_keys": len(means),
        "capture_example": {"key": list(k0), "shape": list(means[k0].shape)},
        "capture_bytes_total": int(sum(v.numel() * 4 for v in means.values())),
        "mean_token_norm_cond_by_layer_bucket0": {
            l: round(norms[("cond", l, 0)], 2) for l in range(n_layers) if ("cond", l, 0) in norms},
    }
    print("baseline:", {k: v for k, v in report["smoke_baseline"].items() if k != "calls"})

    # ---- 4. alpha = 0 through the hook path must reproduce the baseline ----
    D = pipe.transformer.config.num_attention_heads * pipe.transformer.config.attention_head_dim
    mid = list(range(n_layers // 3, 2 * n_layers // 3))
    g = torch.Generator().manual_seed(0)
    rand = {}
    for l in mid:  # random unit direction scaled to 0.5x the layer's mean token norm (bucket 0, cond)
        r = torch.randn(D, generator=g)
        rand[l] = r / r.norm() * 0.5 * norms.get(("cond", l, 0), 1.0)
    with WanHooks(pipe.transformer, edges, steer=SteerSpec(rand, alpha=0.0)) as hk:
        same, _ = generate(pipe, cond, uncond, seed=cfg["seeds"][0], tier=tier, hooks=hk)
    report["alpha0_max_abs_diff"] = float(np.abs(same - base).max())

    # ---- 5. random steering must change the output ----
    with WanHooks(pipe.transformer, edges, steer=SteerSpec(rand, alpha=1.0, branch="cond")) as hk:
        steered, sinfo = generate(pipe, cond, uncond, seed=cfg["seeds"][0], tier=tier, hooks=hk)
    save_mp4(steered, out / "random_steer.mp4", cfg["runtime"]["fps"])
    report["random_steer"] = sinfo | {
        "mean_abs_diff_vs_baseline": float(np.abs(steered - base).mean()),
        "delta_over_h_norm": {l: round(float(np.mean(v)), 3) for l, v in hk.steer_log.items()},
    }
    print("alpha0 max|diff|:", report["alpha0_max_abs_diff"], " random steer:", report["random_steer"])

    # ---- 6. timing per tier: 2 vs 4 steps (latent) -> s/step, plus a separate VAE decode ----
    if not args.smoke:
        report["timing"] = {}
        for name in args.timing_tiers.split(","):
            t = dict(cfg["tiers"][name])
            res = {}
            try:
                lat = None
                for steps in (2, 4):
                    t["steps"] = steps
                    lat, i = generate(pipe, cond, uncond, seed=0, tier=t, output_type="latent")
                    res[f"wall_{steps}steps_s"] = i["wall_s"]
                    res["peak_vram_denoise_gb"] = i["peak_vram_gb"]
                per_step = (res["wall_4steps_s"] - res["wall_2steps_s"]) / 2
                torch.cuda.reset_peak_memory_stats()
                t0 = time.time()
                decode_latents(pipe, lat.unsqueeze(0) if lat.ndim == 4 else lat)
                torch.cuda.synchronize()
                res["decode_s"] = round(time.time() - t0, 1)
                res["peak_vram_decode_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
                res["s_per_step"] = round(per_step, 2)
                full = cfg["tiers"][name]["steps"]
                res["est_video_s"] = round(res["wall_2steps_s"] + (full - 2) * per_step + res["decode_s"], 1)
            except torch.cuda.OutOfMemoryError as err:
                res["error"] = f"OOM: {err}"[:200]
                torch.cuda.empty_cache()
            report["timing"][name] = res
            print("timing", name, res)

    (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    print(f"\nwrote {out / 'report.json'}")


if __name__ == "__main__":
    main()
