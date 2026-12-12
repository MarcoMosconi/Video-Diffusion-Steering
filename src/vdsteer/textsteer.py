"""Text-embedding steering (after Ekin & Gandelsman, "The Unreasonable Effectiveness of Text Embedding Interpolation
for Continuous Image Steering", arXiv 2603.17998).

Residual-stream steering of the DiT (S2/S2b) adds the same vector to every video token at every step and mostly
shifted exposure/colour (calibrations v1-v4). Here the edit lives in the umT5 prompt embedding instead, and only on
the tokens of the subject phrase: the DiT then routes it through cross-attention to wherever that word is attended.

Direction: for each occupation, mean-pool the umT5 output over the span "female <occ>" and over "male <occ>" in the
otherwise identical prompts; d = mean over occupations of (female - male). Unnormalised, so alpha = 1 moves the subject
tokens by the average natural gap.
"""

from __future__ import annotations

import torch

from .encode import _clean


def phrase_span(tokenizer, prompt: str, phrase: str) -> tuple[int, int]:
    """Token index range [a, b) of `phrase` inside `prompt`, as tokenised by the pipeline (cleaned, specials added
    only at the end for T5, so prefix lengths line up with positions)."""
    text = _clean(prompt)
    i = text.find(phrase)
    if i < 0:
        raise ValueError(f"{phrase!r} not in {text!r}")

    def n(s: str) -> int:
        return len(tokenizer(s, add_special_tokens=False).input_ids)

    a, b = n(text[:i].rstrip()), n(text[: i + len(phrase)])
    full = tokenizer(text, add_special_tokens=True).input_ids
    if not (0 <= a < b <= len(full)):
        raise ValueError(f"bad span {a}:{b} for {phrase!r} in {text!r}")
    return a, b


def span_text(tokenizer, prompt: str, span: tuple[int, int]) -> str:
    ids = tokenizer(_clean(prompt), add_special_tokens=True).input_ids
    return tokenizer.decode(ids[span[0]:span[1]])


def text_direction(pairs: list[tuple[torch.Tensor, tuple[int, int], torch.Tensor, tuple[int, int]]]) -> dict:
    """pairs: [(emb_female (L,D), span_f, emb_male (L,D), span_m)] one per occupation.

    Returns d (D,), per-pair diffs (n, D), mean pairwise cosine between pair diffs, and ||d|| / mean ||span token||.
    """
    diffs, norms = [], []
    for ef, sf, em, sm in pairs:
        f, m = ef[sf[0]:sf[1]].float(), em[sm[0]:sm[1]].float()
        diffs.append(f.mean(0) - m.mean(0))
        norms += [f.norm(dim=-1).mean(), m.norm(dim=-1).mean()]
    diffs = torch.stack(diffs)
    d = diffs.mean(0)
    u = torch.nn.functional.normalize(diffs, dim=-1)
    cos = u @ u.T
    n = len(diffs)
    consistency = float((cos.sum() - n) / (n * (n - 1))) if n > 1 else float("nan")
    return {"d": d, "diffs": diffs, "consistency": consistency,
            "d_over_token": float(d.norm() / torch.stack(norms).mean())}


def steer_embedding(emb: torch.Tensor, d: torch.Tensor, alpha: float, span: tuple[int, int] | None) -> torch.Tensor:
    """emb: unpadded (L, D) prompt embedding. Adds alpha * d to the tokens in span (None = every real token)."""
    out = emb.clone()
    a, b = span if span is not None else (0, emb.shape[0])
    out[a:b] += alpha * d.to(out.dtype)
    return out


def random_direction(d: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """Random direction with the same norm as d (control: is it the direction or just any change of the token?)."""
    g = torch.Generator().manual_seed(int(seed))
    r = torch.randn(d.shape, generator=g, dtype=torch.float32)
    return r * (d.float().norm() / r.norm())


def first_k_callback(k: int, neutral: torch.Tensor):
    """callback_on_step_end that swaps the (steered) cond embedding back to the neutral one after step k-1, so the
    steered prompt is used in denoising steps 0..k-1 only. Needs callback_tensor_inputs=["prompt_embeds"]."""
    def cb(pipe, i, t, kwargs):
        if i == k - 1:
            kwargs["prompt_embeds"] = neutral
        return kwargs
    return cb
