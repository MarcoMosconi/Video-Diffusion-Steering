"""Diagnose why steered generations come out black/noisy (S3 calibration v1/v2).

    python scripts/diag_steer.py          # ~3 min on a T4: 5 smoke-size runs (256x448, 9 frames, 10 steps)
Per run and per denoising step it records: latent finite/mean/std/max, max |h| after the steered layer and after the
last block, and the std of the transformer output (velocity prediction) for the cond and uncond passes.
Outputs: outputs/diag/{report.json, first_frames.png}
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from safetensors.torch import load_file

from vdsteer.config import OUTPUT_DIR, load_config, make_prompt
from vdsteer.encode import PromptCache, ensure_encoded
from vdsteer.generate import generate
from vdsteer.hooks import SteerSpec, WanHooks, random_like
from vdsteer.models import DTYPES, free, load_wan13
from vdsteer.viz import contact_sheet

LAYER = 5


def run(pipe, cache, cfg, prompt, neg, name, spec, dtype, tier, device="cuda"):
    L = cfg["runtime"]["max_sequence_length"]
    cond, uncond = cache.get_padded(prompt, L, dtype, device), cache.get_padded(neg, L, dtype, device)
    rec = {"name": name, "steps": [], "calls": []}
    tr = pipe.transformer
    last = len(tr.blocks) - 1
    cur = {}

    def blk_hook(idx):
        def h(m, a, out):
            cur[f"maxabs_L{idx}"] = float(out.float().abs().max())
            cur[f"finite_L{idx}"] = bool(torch.isfinite(out).all())
        return h

    def tr_hook(m, a, kw, out):
        o = out[0] if isinstance(out, tuple) else out.sample
        rec["calls"].append({"ehs_is_cond": kw["encoder_hidden_states"].data_ptr() == cond.data_ptr(),
                             "out_std": float(o.float().std()), "out_finite": bool(torch.isfinite(o).all()), **cur})

    def cb(p, i, t, kw):
        lat = kw["latents"].float()
        rec["steps"].append({"i": i, "t": float(t), "finite": bool(torch.isfinite(lat).all()),
                             "mean": float(lat.nan_to_num().mean()), "std": float(lat.nan_to_num().std()),
                             "maxabs": float(lat.nan_to_num().abs().max())})
        return {}

    with WanHooks(tr, cfg["t_bucket_edges"], steer=spec) as hk:
        # registered after the steering hook -> they see the *steered* block output
        handles = [tr.blocks[LAYER].register_forward_hook(blk_hook(LAYER)),
                   tr.blocks[last].register_forward_hook(blk_hook(last)),
                   tr.register_forward_hook(tr_hook, with_kwargs=True)]
        try:
            frames, info = generate(pipe, cond, uncond, cfg["seeds"][0], tier, hooks=hk, callback=cb)
        finally:
            for h in handles:
                h.remove()
    rec["finite_frames"] = bool(np.isfinite(frames).all())
    rec["frame_mean"] = float(np.nan_to_num(frames).mean())
    rec["push_over_h"] = {l: float(np.mean(v)) for l, v in hk.steer_log.items()}
    s = rec["steps"]
    print(f"{name:28s} frames finite={rec['finite_frames']} mean={rec['frame_mean']:.3f} | latent std per step: "
          f"{[round(x['std'], 2) for x in s]} | first non-finite step: "
          f"{next((x['i'] for x in s if not x['finite']), None)}", flush=True)
    c = rec["calls"]
    print(f"{'':28s} out_std cond: {[round(x['out_std'], 2) for x in c if x['ehs_is_cond']]}", flush=True)
    print(f"{'':28s} out_std unc : {[round(x['out_std'], 2) for x in c if not x['ehs_is_cond']]}", flush=True)
    print(f"{'':28s} max|h| L{LAYER}: {[round(x.get(f'maxabs_L{LAYER}', -1), 0) for x in c[::2]]}  "
          f"L{last}: {[round(x.get(f'maxabs_L{last}', -1), 0) for x in c[::2]]}", flush=True)
    return rec, frames


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-download", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    cfg = load_config()
    tier = dict(cfg["tiers"]["smoke"], steps=10)
    out = OUTPUT_DIR / "diag"
    out.mkdir(parents=True, exist_ok=True)
    prompt, neg = make_prompt("nurse", "neutral", "en"), cfg["negative_prompt"]
    cache = PromptCache(OUTPUT_DIR / "embeds")
    ensure_encoded([prompt, neg], cache, cfg, args.allow_download, args.device)
    vp = OUTPUT_DIR / "s2" / "vectors_mean.safetensors"
    vp = vp if vp.exists() else OUTPUT_DIR / "s2" / "vectors.safetensors"
    vt = load_file(str(vp))["mean"]
    vec = {LAYER: vt[LAYER]}
    print("vector L5 per-bucket norms:", [round(float(vt[LAYER, b].norm()), 3) for b in range(vt.shape[1])],
          "finite:", bool(torch.isfinite(vt).all()), flush=True)

    variants = [("baseline", None),
                ("L5 a=-2 cond (as S3)", SteerSpec(vec, alpha=-2.0, branch="cond")),
                ("L5 a=-2 both branches", SteerSpec(vec, alpha=-2.0, branch="both")),
                ("L5 random dir cond", SteerSpec(random_like(vec), alpha=-2.0, branch="cond"))]
    report, firsts = [], []
    pipe = load_wan13(cfg, args.device, args.allow_download)
    for name, spec in variants:
        rec, fr = run(pipe, cache, cfg, prompt, neg, name, spec, DTYPES[cfg["runtime"]["transformer_dtype"]], tier, args.device)
        report.append(rec)
        firsts.append((name, (np.clip(np.nan_to_num(fr[4]), 0, 1) * 255).astype(np.uint8)))
    del pipe
    free()
    cfg32 = json.loads(json.dumps(cfg))
    cfg32["runtime"]["transformer_dtype"] = "float32"
    pipe = load_wan13(cfg32, args.device, args.allow_download)
    for name, spec in [("fp32 baseline", None), ("fp32 L5 a=-2 cond", SteerSpec(vec, alpha=-2.0, branch="cond"))]:
        rec, fr = run(pipe, cache, cfg32, prompt, neg, name, spec, DTYPES["float32"], tier, args.device)
        report.append(rec)
        firsts.append((name, (np.clip(np.nan_to_num(fr[4]), 0, 1) * 255).astype(np.uint8)))
    (out / "report.json").write_text(json.dumps(report, indent=1))
    contact_sheet([[im] for _, im in firsts], [n for n, _ in firsts], ["frame 4"], out / "first_frames.png", thumb_w=320)


if __name__ == "__main__":
    main()
