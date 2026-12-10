"""S2 vector extraction: {female, male} x extraction occupations x 2 seeds, latent-only, capture all 30 blocks.

    python scripts/s2_extract.py            # 16 latent-only passes (33 frames, 10 steps), ~12 min on a T4
    python scripts/s2_extract.py --smoke    # 1 occupation x 1 seed at the smoke tier -> outputs/s2_smoke
Outputs (small, exportable): outputs/s2/
  vectors.safetensors  per_frame (L, B, F, D) fp16, mean (L, B, D) fp32 [B = t-buckets, F = latent frames]
  per_occupation.safetensors  frame-averaged per-occupation vectors (L, B, D) fp16
  stats.json           per-layer ||v||, ||h||, ||v||/||h||, cross-occupation consistency; t schedule
  frame_cos.npy        (L, B, F, F) cosine between per-frame vectors
  figs/                layer curves + frame-cosine heatmaps
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np
import torch
from safetensors.torch import save_file

from vdsteer.config import OUTPUT_DIR, load_config, make_prompt
from vdsteer.encode import PromptCache, ensure_encoded
from vdsteer.extract import capture_run, diff_of_means, frame_cosine, summary_stats
from vdsteer.models import DTYPES, load_wan13, rss_gb
from vdsteer.viz import heatmap, layer_curves


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--allow-download", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-seeds", type=int, default=2)
    args = ap.parse_args()

    cfg = load_config()
    occs, seeds, tier, out = cfg["extraction_occupations"], cfg["seeds"][:args.n_seeds], cfg["tiers"]["extract"], \
        OUTPUT_DIR / "s2"
    if args.smoke:
        occs, seeds, tier, out = occs[:1], seeds[:1], cfg["tiers"]["smoke"], OUTPUT_DIR / "s2_smoke"
    (out / "figs").mkdir(parents=True, exist_ok=True)
    edges = cfg["t_bucket_edges"]

    prompts = {(o, g): make_prompt(o, g, "en") for o in occs for g in ("female", "male")}
    cache = PromptCache(OUTPUT_DIR / "embeds")
    ensure_encoded(list(prompts.values()) + [cfg["negative_prompt"]], cache, cfg, args.allow_download, args.device)
    print(f"host RAM after encoding: {rss_gb()} GB", flush=True)
    pipe = load_wan13(cfg, args.device, args.allow_download)
    print(f"host RAM after loading Wan: {rss_gb()} GB", flush=True)
    dtype, L = DTYPES[cfg["runtime"]["transformer_dtype"]], cfg["runtime"]["max_sequence_length"]
    uncond = cache.get_padded(cfg["negative_prompt"], L, dtype, args.device)

    runs, norms, ts = defaultdict(list), [], None
    for (occ, g), prompt in prompts.items():
        cond = cache.get_padded(prompt, L, dtype, args.device)
        for seed in seeds:  # same seeds for female and male => paired initial noise
            A, N, ts = capture_run(pipe, cond, uncond, seed, tier, edges)
            runs[(occ, g)].append(A)
            norms.append(N)
            print(f"{occ:10s} {g:6s} seed {seed}: captured {tuple(A.shape)}", flush=True)

    v, per_occ = diff_of_means(runs)
    h_norm = torch.stack(norms).nanmean(0)
    stats = summary_stats(v, per_occ, h_norm)
    fc = frame_cosine(v)

    save_file({"per_frame": v.half().contiguous(), "mean": v.mean(2).float().contiguous()},
              str(out / "vectors.safetensors"))
    save_file({o: pv.mean(2).half().contiguous() for o, pv in per_occ.items()}, str(out / "per_occupation.safetensors"))
    np.save(out / "frame_cos.npy", fc.numpy())
    meta = {"occupations": occs, "seeds": seeds, "tier": tier, "t_bucket_edges": edges, "t_schedule": ts,
            "shape_LBFD": list(v.shape), "per_layer": stats}
    (out / "stats.json").write_text(json.dumps(meta, indent=1))

    layer_curves(stats, ["v_over_h", "occ_consistency"], out / "figs" / "layers.png",
                 title=f"gender vector per layer ({len(occs)} occupations)")
    n_layers, n_buckets = v.shape[:2]
    for l in sorted({n_layers // 4, n_layers // 2, 3 * n_layers // 4}):
        for b in range(n_buckets):
            heatmap(fc[l, b].numpy(), f"layer {l}, t-bucket {b}: cos(v_f, v_f')", out / "figs" / f"framecos_L{l}_b{b}.png")

    print(f"\n{'layer':>5} {'|v|/|h|':>8} {'occ_cons':>8}")
    for l, s in stats.items():
        print(f"{l:>5} {s['v_over_h']:>8.4f} {s['occ_consistency']:>8.3f}")


if __name__ == "__main__":
    main()
