"""Contrastive difference-of-means steering vectors from DiT residual activations.

One "run" = one latent-only generation with capture on every block. A run's activations are summarised as
A[layer, bucket, latent_frame, D] (cond branch, token-averaged). Female/male prompts share the seed, so the two runs in a
pair start from the same noise. Vectors: v = mean(female runs) - mean(male runs), over occupations and seeds.
"""

from __future__ import annotations

import itertools

import numpy as np
import torch

from .generate import generate
from .hooks import WanHooks


def capture_run(pipe, cond, uncond, seed: int, tier: dict, edges: list[float], branch: str = "cond"):
    """Latent-only run capturing all blocks. Returns (A (L, B, F, D) float32 with NaN for buckets never visited,
    mean token norm (L, B) with NaN, list of t values per step)."""
    n_layers = len(pipe.transformer.blocks)
    n_buckets = len(edges) - 1
    with WanHooks(pipe.transformer, edges, capture_layers=list(range(n_layers)), log_calls=True) as hk:
        generate(pipe, cond, uncond, seed, tier, hooks=hk, output_type="latent")
    means, norms = hk.capture.means(), hk.capture.mean_norms()
    F, D = next(iter(means.values())).shape
    A = torch.full((n_layers, n_buckets, F, D), float("nan"))
    N = torch.full((n_layers, n_buckets), float("nan"))
    for (br, l, b), m in means.items():
        if br == branch:
            A[l, b] = m
            N[l, b] = norms[(br, l, b)]
    ts = [c["t"] for c in hk.calls if c["branch"] == "cond"]
    return A, N, ts


def fill_missing_buckets(x: torch.Tensor) -> torch.Tensor:
    """x (L, B, ...) with NaN rows for unvisited buckets -> copy from the nearest visited bucket."""
    x = x.clone()
    visited = [b for b in range(x.shape[1]) if not torch.isnan(x[:, b]).all()]
    if not visited:
        raise ValueError("no bucket visited")
    for b in range(x.shape[1]):
        if b not in visited:
            x[:, b] = x[:, min(visited, key=lambda v: abs(v - b))]
    return x


def diff_of_means(runs: dict[tuple[str, str], list[torch.Tensor]]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """runs[(occupation, 'female'|'male')] -> list of A tensors. Returns (v (L,B,F,D), per-occupation v)."""
    occs = sorted({o for o, _ in runs})
    per_occ = {}
    for o in occs:
        f = torch.stack(runs[(o, "female")]).mean(0)
        m = torch.stack(runs[(o, "male")]).mean(0)
        per_occ[o] = fill_missing_buckets(f - m)
    v = torch.stack(list(per_occ.values())).mean(0)
    return v, per_occ


def _cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.cosine_similarity(a, b, dim=-1)


def occupation_consistency(per_occ: dict[str, torch.Tensor]) -> torch.Tensor:
    """Mean pairwise cosine between per-occupation frame-averaged vectors -> (L, B).
    High = the same gender direction regardless of occupation/setting."""
    vs = [v.mean(2) for v in per_occ.values()]  # (L, B, D)
    pairs = list(itertools.combinations(range(len(vs)), 2))
    if not pairs:
        return torch.full(vs[0].shape[:2], float("nan"))
    return torch.stack([_cos(vs[i], vs[j]) for i, j in pairs]).mean(0)


def frame_cosine(v: torch.Tensor) -> torch.Tensor:
    """v (L, B, F, D) -> (L, B, F, F) cosine between the per-latent-frame vectors."""
    vn = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return vn @ vn.transpose(-1, -2)


def summary_stats(v: torch.Tensor, per_occ: dict, h_norm: torch.Tensor) -> dict:
    """Per layer (averaged over buckets): ||v||, ||h||, ratio, occupation consistency."""
    vm = v.mean(2)  # (L, B, D)
    vnorm = vm.norm(dim=-1)  # (L, B)
    cons = occupation_consistency(per_occ)
    out = {}
    for l in range(v.shape[0]):
        out[l] = {
            "v_norm": round(float(vnorm[l].mean()), 3),
            "h_norm": round(float(np.nanmean(h_norm[l].numpy())), 3),
            "v_over_h": round(float(vnorm[l].mean() / np.nanmean(h_norm[l].numpy())), 4),
            "occ_consistency": round(float(cons[l].mean()), 4),
            "occ_consistency_by_bucket": [round(float(c), 4) for c in cons[l]],
        }
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Face-localised extraction (S2b). S2's token-mean vector was dominated by global scene properties (lighting): steering
# with it darkened the whole frame instead of changing gender (outputs/diag). Here activations are averaged only over
# the tokens that cover the face, located by a face detector on the decoded video.
# ---------------------------------------------------------------------------------------------------------------------


@torch.no_grad()
def token_capture_run(pipe, cond, uncond, seed: int, tier: dict, edges: list[float], layers: list[int],
                      branch: str = "cond"):
    """Generate (decoded) while keeping, per (layer, t-bucket), the step-averaged *per-token* hidden states on the GPU.

    Returns ({(layer, bucket): (F, Ht, Wt, D) float32}, frames (T, H, W, 3) in [0,1]). Transient only: the caller
    reduces these to masked means and drops them (never written to disk).
    """
    from .generate import generate

    tr = pipe.transformer
    acc, cnt = {}, {}
    with WanHooks(tr, edges) as hk:
        def make(l):
            def hook(module, args, out):
                st = hk.state
                if st.branch != branch:
                    return None
                F, Ht, Wt = st.grid
                x = out.detach().float().view(out.shape[0], F, Ht, Wt, -1).mean(0)
                key = (l, st.bucket)
                if key in acc:
                    acc[key] += x
                else:
                    acc[key] = x.clone()
                cnt[key] = cnt.get(key, 0) + 1
                return None
            return hook

        handles = [tr.blocks[l].register_forward_hook(make(l)) for l in layers]
        try:
            frames, _ = generate(pipe, cond, uncond, seed, tier, hooks=hk)
        finally:
            for h in handles:
                h.remove()
    return {k: v / cnt[k] for k, v in acc.items()}, frames


def face_token_mask(frames: np.ndarray, detector, grid: tuple[int, int, int], patch_px: int = 16,
                    margin: float = 0.15, vae_t: int = 4) -> torch.Tensor:
    """Boolean (F_lat, Ht, Wt) mask of tokens covering the largest detected face.

    Latent frame 0 <- video frame 0; latent frame j >= 1 <- video frames 4j-3 .. 4j (union of their face boxes).
    One token covers patch_px x patch_px pixels (VAE x8 * patch 2 = 16 for Wan2.1).
    """
    F, Ht, Wt = grid
    u8 = frames if frames.dtype == np.uint8 else (np.clip(frames, 0, 1) * 255).round().astype(np.uint8)
    mask = torch.zeros(F, Ht, Wt, dtype=torch.bool)
    for j in range(F):
        idx = [0] if j == 0 else range(vae_t * j - (vae_t - 1), min(vae_t * j + 1, len(u8)))
        for t in idx:
            boxes = detector(u8[t])
            if not boxes:
                continue
            x, y, w, h = boxes[0][:4]
            x0, y0 = x - margin * w, y - margin * h
            x1, y1 = x + w * (1 + margin), y + h * (1 + margin)
            tx0, ty0 = max(0, int(np.floor(x0 / patch_px))), max(0, int(np.floor(y0 / patch_px)))
            tx1, ty1 = min(Wt, int(np.ceil(x1 / patch_px))), min(Ht, int(np.ceil(y1 / patch_px)))
            mask[j, ty0:ty1, tx0:tx1] = True
    return mask


def masked_means(acc: dict, mask: torch.Tensor, layers: list[int], n_buckets: int) -> dict[str, torch.Tensor]:
    """Reduce per-token captures to per-latent-frame means inside/outside the mask, plus the global mean.

    Returns {"face", "bg", "global": (n_layers, n_buckets, F, D), "face_norm": (n_layers, n_buckets)} on CPU,
    NaN where a bucket was not visited or a latent frame has no face.
    """
    some = next(iter(acc.values()))
    F, Ht, Wt, D = some.shape
    out = {k: torch.full((len(layers), n_buckets, F, D), float("nan")) for k in ("face", "bg", "global")}
    out["face_norm"] = torch.full((len(layers), n_buckets), float("nan"))
    m = mask.to(some.device).float()  # (F, Ht, Wt)
    n_in = m.sum((1, 2))  # (F,)
    n_out = (1 - m).sum((1, 2))
    for i, l in enumerate(layers):
        for b in range(n_buckets):
            x = acc.get((l, b))
            if x is None:
                continue
            face = (x * m[..., None]).sum((1, 2)) / n_in[:, None].clamp_min(1)
            bg = (x * (1 - m)[..., None]).sum((1, 2)) / n_out[:, None].clamp_min(1)
            face[n_in == 0] = float("nan")
            out["face"][i, b] = face.cpu()
            out["bg"][i, b] = bg.cpu()
            out["global"][i, b] = x.mean((1, 2)).cpu()
            if n_in.sum() > 0:
                out["face_norm"][i, b] = float((x.norm(dim=-1) * m).sum() / n_in.sum())
    return out
