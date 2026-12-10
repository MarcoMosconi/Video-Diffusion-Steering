"""S2b: face-localised steering vectors. Same contrastive design as S2 ({female, male} x 4 occupations x 2 seeds, paired
noise), but each run is decoded, the face is located per frame, and activations are averaged over face tokens only.

    python scripts/s2b_extract_face.py          # 16 decoded runs (320x576, 33 frames, 10 steps), ~15 min on a T4
    python scripts/s2b_extract_face.py --smoke
Outputs: outputs/s2b/
  vectors_face.safetensors  mean (30, B, D) (zeros outside the captured layers), per_frame_L{l} (B, F, D), bg_mean
  stats.json                per captured layer: |v_face|/|h_face|, cos(v_face, v_global), cos(v_face, v_bg),
                            occupation consistency (face), face coverage per run
  figs/                     contact sheet of face masks, per-layer comparison plot
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict

import numpy as np
import torch
from safetensors.torch import save_file

from vdsteer.config import OUTPUT_DIR, load_config, make_prompt
from vdsteer.encode import PromptCache, ensure_encoded
from vdsteer.extract import face_token_mask, fill_missing_buckets, masked_means, token_capture_run
from vdsteer.measure import FaceDetector
from vdsteer.models import DTYPES, load_wan13, rss_gb
from vdsteer.viz import contact_sheet, layer_curves

LAYERS = [2, 5, 8, 12, 15, 20, 25]


def _cos(a, b):
    return torch.nn.functional.cosine_similarity(a, b, dim=-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--allow-download", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--layers", default=",".join(map(str, LAYERS)))
    args = ap.parse_args()

    cfg = load_config()
    layers = [int(x) for x in args.layers.split(",")]
    occs, seeds, tier, out = cfg["extraction_occupations"], cfg["seeds"][:2], cfg["tiers"]["extract"], OUTPUT_DIR / "s2b"
    if args.smoke:
        occs, seeds, tier, out = occs[:2], seeds[:1], cfg["tiers"]["smoke"], OUTPUT_DIR / "s2b_smoke"
    (out / "figs").mkdir(parents=True, exist_ok=True)
    edges = cfg["t_bucket_edges"]
    nb = len(edges) - 1

    prompts = {(o, g): make_prompt(o, g, "en") for o in occs for g in ("female", "male")}
    cache = PromptCache(OUTPUT_DIR / "embeds")
    ensure_encoded(list(prompts.values()) + [cfg["negative_prompt"]], cache, cfg, args.allow_download, args.device)
    pipe = load_wan13(cfg, args.device, args.allow_download)
    print(f"host RAM after loading Wan: {rss_gb()} GB", flush=True)
    detector = FaceDetector()
    dtype, L = DTYPES[cfg["runtime"]["transformer_dtype"]], cfg["runtime"]["max_sequence_length"]
    uncond = cache.get_padded(cfg["negative_prompt"], L, dtype, args.device)
    p = pipe.transformer.config.patch_size
    patch_px = pipe.vae_scale_factor_spatial * p[1]

    runs = defaultdict(lambda: defaultdict(list))  # kind -> (occ, g) -> [ (nL, B, F, D) ]
    norms, coverage, mask_imgs = [], {}, []
    for (occ, g), prompt in prompts.items():
        cond = cache.get_padded(prompt, L, dtype, args.device)
        for seed in seeds:
            acc, frames = token_capture_run(pipe, cond, uncond, seed, tier, edges, layers)
            F, Ht, Wt = next(iter(acc.values())).shape[:3]
            mask = face_token_mask(frames, detector, (F, Ht, Wt), patch_px=patch_px)
            red = masked_means(acc, mask, layers, nb)
            del acc
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            cov = float(mask.float().mean())
            frames_with_face = int(mask.any(-1).any(-1).sum())
            coverage[f"{occ}_{g}_s{seed}"] = {"token_coverage": round(cov, 4), "latent_frames_with_face": frames_with_face}
            for k in ("face", "bg", "global"):
                runs[k][(occ, g)].append(red[k])
            norms.append(red["face_norm"])
            # mask overlay on the middle frame for the figure
            mid = len(frames) // 2
            img = (np.clip(frames[mid], 0, 1) * 255).astype(np.uint8)
            jm = 0 if mid == 0 else (mid + 3) // 4
            up = mask[min(jm, F - 1)].repeat_interleave(patch_px, 0).repeat_interleave(patch_px, 1).numpy()
            img = img.copy()
            img[up[:img.shape[0], :img.shape[1]]] = (0.5 * img[up[:img.shape[0], :img.shape[1]]] + [0, 100, 0]).astype(np.uint8)
            mask_imgs.append(((occ, g, seed), img))
            print(f"{occ:10s} {g:6s} seed {seed}: face tokens {cov:.1%}, latent frames with face {frames_with_face}/{F}",
                  flush=True)

    def dom(kind):
        per_occ = {}
        for o in occs:
            f = torch.nanmean(torch.stack(runs[kind][(o, "female")]), 0)
            m = torch.nanmean(torch.stack(runs[kind][(o, "male")]), 0)
            per_occ[o] = fill_missing_buckets(f - m)  # (nL, B, F, D)
        v = torch.nanmean(torch.stack(list(per_occ.values())), 0)
        return v, per_occ

    v_face, occ_face = dom("face")
    v_bg, _ = dom("bg")
    v_glob, _ = dom("global")
    vf, vb, vg = (torch.nanmean(x, 2) for x in (v_face, v_bg, v_glob))  # frame-averaged (nL, B, D)
    h_face = fill_missing_buckets(torch.nanmean(torch.stack(norms), 0)[..., None])[..., 0]  # (nL, B)

    stats = {}
    for i, l in enumerate(layers):
        pairs = list(itertools.combinations(occs, 2))
        cons = [float(_cos(torch.nanmean(occ_face[a][i], 1), torch.nanmean(occ_face[b][i], 1)).mean()) for a, b in pairs]
        stats[l] = {
            "v_face_over_h_face": round(float(vf[i].norm(dim=-1).mean() / h_face[i].mean()), 4),
            "v_face_norm": round(float(vf[i].norm(dim=-1).mean()), 3),
            "v_global_norm": round(float(vg[i].norm(dim=-1).mean()), 3),
            "cos_face_global": round(float(_cos(vf[i], vg[i]).mean()), 3),
            "cos_face_bg": round(float(_cos(vf[i], vb[i]).mean()), 3),
            "cos_bg_global": round(float(_cos(vb[i], vg[i]).mean()), 3),
            "occ_consistency_face": round(float(np.mean(cons)), 3) if cons else None,
        }

    bad = [l for i, l in enumerate(layers) if not torch.isfinite(vf[i]).all()]
    if bad:
        print(f"WARNING: no face found in some (occupation, gender) cells; layers {bad} have NaN entries -> set to 0")
        vf, vb, vg = (torch.nan_to_num(x) for x in (vf, vb, vg))
    n_all = len(pipe.transformer.blocks)
    full = torch.zeros(n_all, nb, vf.shape[-1])
    for i, l in enumerate(layers):
        full[l] = vf[i]
    tensors = {"mean": full.contiguous(), "bg_mean": vb.contiguous().float(), "global_mean": vg.contiguous().float()}
    tensors |= {f"per_frame_L{l}": v_face[i].half().contiguous() for i, l in enumerate(layers)}
    save_file(tensors, str(out / "vectors_face.safetensors"))
    (out / "stats.json").write_text(json.dumps({"layers": layers, "occupations": occs, "seeds": seeds, "tier": tier,
                                                "per_layer": stats, "coverage": coverage}, indent=1))
    layer_curves(stats, ["v_face_over_h_face", "cos_face_global", "cos_face_bg", "occ_consistency_face"],
                 out / "figs" / "face_vs_global.png", title="face-localised vs global gender vector")
    rows = sorted({(o, g) for (o, g, _), _ in mask_imgs})
    grid = [[next(im for (o2, g2, s2), im in mask_imgs if (o2, g2, s2) == (o, g, s)) for s in seeds] for o, g in rows]
    contact_sheet(grid, [f"{o} {g}" for o, g in rows], [f"seed {s}" for s in seeds], out / "figs" / "face_masks.png")

    print(f"\n{'layer':>5} {'|vf|/|hf|':>9} {'cos(f,glob)':>11} {'cos(f,bg)':>9} {'cos(bg,glob)':>12} {'occ_cons':>8}")
    for l, s in stats.items():
        print(f"{l:>5} {s['v_face_over_h_face']:>9.4f} {s['cos_face_global']:>11.3f} {s['cos_face_bg']:>9.3f} "
              f"{s['cos_bg_global']:>12.3f} {str(s['occ_consistency_face']):>8}")


if __name__ == "__main__":
    main()
