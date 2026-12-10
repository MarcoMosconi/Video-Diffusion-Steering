"""Activation capture + steering hooks for WanTransformer3DModel (diffusers 0.43.0).

Facts this relies on (see NOTES.md §1):
- `transformer.blocks[l](hidden_states, encoder_hidden_states, temb, rotary_emb)` returns the residual stream
  (B, N, D); tokens are ordered (latent_frame, h, w) row-major after the (1, 2, 2) patchify.
- WanPipeline calls the transformer with keyword args, cond pass first then uncond pass, once each per step.
- `timestep` is (B,) for Wan2.1 and (B, N) for Wan2.2-TI2V (first latent frame has t=0).

Nothing here stores full activations: capture keeps running sums of per-latent-frame token means.
"""

from __future__ import annotations

import warnings
from collections import defaultdict
from dataclasses import dataclass, field

import torch

BRANCHES = ("cond", "uncond")


def bucket_of(t: float, edges: list[float]) -> int:
    """edges descending, e.g. [1000, 900, 750, 500, 250, 0] -> 5 buckets; t=999 -> 0, t=100 -> 4."""
    return sum(t < e for e in edges[1:-1])


@dataclass
class StepState:
    step: int = -1  # denoising step index (increments when t changes)
    call_in_step: int = 0  # 0 = first transformer call of this step
    t: float | None = None
    bucket: int = 0
    branch: str = "unknown"
    grid: tuple[int, int, int] | None = None  # (F_lat, H_tok, W_tok)


@dataclass
class SteerSpec:
    """h_l <- h_l + alpha * w_f * v_l[bucket] (w_f: optional per-latent-frame weight).

    vectors: layer -> tensor of shape (D,), (n_buckets, D) or (n_buckets, F, D).
    branch: which CFG pass to steer: "cond" | "uncond" | "both".
    steps: optional [start, stop) denoising-step window (e.g. (0, k) = "first k steps").
    """

    vectors: dict[int, torch.Tensor]
    alpha: float = 1.0
    branch: str = "cond"
    steps: tuple[int, int] | None = None
    frame_weights: torch.Tensor | None = None  # (F,)

    def active(self, st: StepState) -> bool:
        if self.alpha == 0.0:
            return False
        if self.branch != "both" and st.branch != self.branch:
            return False
        if self.steps is not None and not (self.steps[0] <= st.step < self.steps[1]):
            return False
        return True


@dataclass
class Capture:
    """Running sums of per-latent-frame token means, keyed by (branch, layer, bucket)."""

    layers: list[int]
    sums: dict = field(default_factory=dict)  # key -> (F, D) float32 sum over calls*batch
    counts: dict = field(default_factory=lambda: defaultdict(int))
    norm_sums: dict = field(default_factory=lambda: defaultdict(float))  # key -> sum of mean token L2 norm

    def add(self, key, frame_means: torch.Tensor, mean_norm: torch.Tensor) -> None:
        s = frame_means.sum(0)  # over batch -> (F, D)
        self.sums[key] = self.sums[key] + s if key in self.sums else s
        self.counts[key] += frame_means.shape[0]
        self.norm_sums[key] += float(mean_norm.sum())

    def means(self) -> dict:
        """key -> (F, D) float32 CPU mean over calls."""
        return {k: (v / self.counts[k]).cpu() for k, v in self.sums.items()}

    def mean_norms(self) -> dict:
        return {k: self.norm_sums[k] / self.counts[k] for k in self.counts}

    def reset(self) -> None:
        self.sums.clear()
        self.counts.clear()
        self.norm_sums.clear()


class WanHooks:
    """Attach to a WanTransformer3DModel; use as a context manager so hooks are always removed.

    Branch detection: if `set_branch_embeds(cond, uncond)` was given the exact tensors passed to the pipeline (already
    in transformer dtype/device), the pre-hook compares data pointers. Otherwise it falls back to call order within
    a step (first call = cond), which matches WanPipeline 0.43.0.
    """

    def __init__(self, transformer, t_bucket_edges: list[float], capture_layers: list[int] | None = None,
                 steer: SteerSpec | None = None, log_calls: bool = False):
        self.tr = transformer
        self.edges = list(t_bucket_edges)
        self.capture = Capture(list(capture_layers)) if capture_layers else None
        self.steer = steer
        self.state = StepState()
        self.log_calls = log_calls
        self.calls: list[dict] = []
        self.steer_log: dict = defaultdict(list)  # layer -> list of ||alpha v|| / mean||h||
        self._ptrs: dict[int, str] = {}
        self._handles: list = []
        self._warned = False

    # ---------- setup ----------
    def set_branch_embeds(self, cond: torch.Tensor, uncond: torch.Tensor | None) -> None:
        self._ptrs = {cond.data_ptr(): "cond"}
        if uncond is not None:
            self._ptrs[uncond.data_ptr()] = "uncond"

    def reset(self) -> None:
        """Call between generations (resets step counter, keeps hooks attached)."""
        self.state = StepState()
        self.calls.clear()
        self.steer_log.clear()

    def __enter__(self):
        self._handles.append(self.tr.register_forward_pre_hook(self._pre, with_kwargs=True))
        layers = set(self.capture.layers if self.capture else []) | set(self.steer.vectors if self.steer else [])
        for l in sorted(layers):
            self._handles.append(self.tr.blocks[l].register_forward_hook(self._make_post(l)))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    # ---------- hooks ----------
    def _pre(self, module, args, kwargs):
        hs = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        ts = kwargs["timestep"] if "timestep" in kwargs else args[1]
        ehs = kwargs["encoder_hidden_states"] if "encoder_hidden_states" in kwargs else args[2]
        p_t, p_h, p_w = module.config.patch_size
        _, _, F, H, W = hs.shape
        t = float(ts.max()) if ts.ndim == 2 else float(ts.reshape(-1)[0])  # TI2V: frame 0 has t=0

        st = self.state
        if st.t is None or t != st.t:
            st.step += 1
            st.call_in_step = 0
        else:
            st.call_in_step += 1
        st.t = t
        st.bucket = bucket_of(t, self.edges)
        st.grid = (F // p_t, H // p_h, W // p_w)
        if ehs.data_ptr() in self._ptrs:
            st.branch = self._ptrs[ehs.data_ptr()]
        else:
            if self._ptrs and not self._warned:
                warnings.warn("encoder_hidden_states not recognised; falling back to call-order branch detection")
                self._warned = True
            st.branch = BRANCHES[st.call_in_step] if st.call_in_step < 2 else "unknown"
        if self.log_calls:
            self.calls.append(dict(step=st.step, t=t, bucket=st.bucket, branch=st.branch, grid=st.grid,
                                   hidden_states=tuple(hs.shape), timestep=tuple(ts.shape),
                                   encoder_hidden_states=tuple(ehs.shape)))
        return None

    def _make_post(self, layer: int):
        def post(module, args, output):
            st = self.state
            F, Ht, Wt = st.grid
            B, N, D = output.shape
            assert N == F * Ht * Wt, f"token count {N} != grid {st.grid}"
            out = output
            sp = self.steer
            if sp is not None and layer in sp.vectors and sp.active(st):
                v = _select(sp.vectors[layer], st.bucket, F).to(device=out.device, dtype=torch.float32)  # (F, D)
                if sp.frame_weights is not None:
                    v = v * sp.frame_weights.to(v.device, v.dtype)[:, None]
                delta = (sp.alpha * v)[None, :, None, :]  # (1, F, 1, D)
                h = out.view(B, F, Ht * Wt, D)
                self.steer_log[layer].append(float(delta.norm(dim=-1).mean() / h.float().norm(dim=-1).mean()))
                out = (h.float() + delta).to(out.dtype).view(B, N, D)
            if self.capture is not None and layer in self.capture.layers:
                h = out.view(B, F, Ht * Wt, D).float()
                self.capture.add((st.branch, layer, st.bucket), h.mean(2), h.norm(dim=-1).mean((1, 2)))
            return out if out is not output else None

        return post


def _select(v: torch.Tensor, bucket: int, n_frames: int) -> torch.Tensor:
    """Normalise any supported vector shape to (F, D) for the current bucket."""
    if v.ndim == 1:
        return v[None].expand(n_frames, -1)
    if v.ndim == 2:  # (n_buckets, D)
        return v[min(bucket, v.shape[0] - 1)][None].expand(n_frames, -1)
    if v.ndim == 3:  # (n_buckets, F, D)
        vb = v[min(bucket, v.shape[0] - 1)]
        if vb.shape[0] != n_frames:
            raise ValueError(f"per-frame vector has {vb.shape[0]} frames, video has {n_frames} latent frames")
        return vb
    raise ValueError(f"unsupported steering vector shape {tuple(v.shape)}")


def random_like(vectors: dict[int, torch.Tensor], seed: int = 0) -> dict[int, torch.Tensor]:
    """Random-direction control with the same norm as each vector (per layer/bucket/frame row)."""
    g = torch.Generator().manual_seed(seed)
    out = {}
    for l, v in vectors.items():
        r = torch.randn(v.shape, generator=g)
        out[l] = r / r.norm(dim=-1, keepdim=True) * v.float().norm(dim=-1, keepdim=True)
    return out
