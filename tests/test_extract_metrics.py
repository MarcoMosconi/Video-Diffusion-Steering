import pytest
import numpy as np
import pandas as pd
import torch

from vdsteer.extract import (capture_run, diff_of_means, fill_missing_buckets, frame_cosine,
                             occupation_consistency, summary_stats)
from vdsteer.metrics import condition_summary, per_frame_curve, video_table

EDGES = [1000, 900, 750, 500, 250, 0]


def test_capture_run_shapes(tiny_pipe, tier, embeds):
    cond, uncond = embeds
    A, N, ts = capture_run(tiny_pipe, cond, uncond, 0, tier, EDGES)
    assert A.shape == (3, 5, 3, 24) and N.shape == (3, 5)
    assert len(ts) == tier["steps"]
    visited = [b for b in range(5) if not torch.isnan(A[:, b]).all()]
    assert 0 in visited and len(visited) <= tier["steps"]


def test_fill_missing_buckets():
    x = torch.full((2, 4, 3), float("nan"))
    x[:, 1] = 1.0
    x[:, 3] = 3.0
    y = fill_missing_buckets(x)
    assert torch.equal(y[:, 0], x[:, 1]) and torch.equal(y[:, 2], x[:, 1]) and not torch.isnan(y).any()


def test_diff_of_means_and_consistency():
    g = torch.Generator().manual_seed(0)
    d = torch.randn(64, generator=g)  # shared "gender" direction
    runs = {}
    for o in ["a", "b", "c"]:
        base = torch.randn(2, 5, 3, 64, generator=g)
        runs[(o, "female")] = [base + d + 0.01 * torch.randn(2, 5, 3, 64, generator=g) for _ in range(2)]
        runs[(o, "male")] = [base + 0.01 * torch.randn(2, 5, 3, 64, generator=g) for _ in range(2)]
    v, per_occ = diff_of_means(runs)
    assert v.shape == (2, 5, 3, 64)
    assert torch.allclose(v, d.expand_as(v), atol=0.05)
    assert occupation_consistency(per_occ).min() > 0.99
    fc = frame_cosine(v)
    assert fc.shape == (2, 5, 3, 3) and fc.min() > 0.99
    stats = summary_stats(v, per_occ, torch.full((2, 5), 10.0))
    assert abs(stats[0]["v_over_h"] - d.norm().item() / 10) < 0.05


def test_metrics_tables():
    rows = []
    for seed, p in [(1, 0.9), (2, 0.2), (3, 0.8)]:
        for f in range(4):
            rows.append(dict(cond="x", seed=seed, frame=f, face=f != 3, p_female=p if f != 3 else 0.5))
    df = pd.DataFrame(rows)
    vids = video_table(df, ["cond", "seed"])
    assert list(vids["female_video"]) == [True, False, True]
    assert np.allclose(vids["face_rate"], 0.75)
    s = condition_summary(vids, ["cond"]).iloc[0]
    assert s.n_videos == 3 and abs(s.share_female - 2 / 3) < 1e-9
    curve = per_frame_curve(df, ["cond"])
    assert curve.loc[curve.frame == 3, "count"].item() == 0  # face-less frame excluded


# --- S2b: face-localised extraction -------------------------------------------------------------------------------


def test_token_capture_run_shapes(tiny_pipe, tier, embeds):
    from vdsteer.extract import token_capture_run

    cond, uncond = embeds
    edges = [1000, 900, 750, 500, 250, 0]
    acc, frames = token_capture_run(tiny_pipe, cond, uncond, 11, tier, edges, layers=[0, 2])
    assert frames.shape[0] == tier["num_frames"]
    assert {l for l, _ in acc} == {0, 2}
    for x in acc.values():
        assert x.shape == (3, 2, 3, 24) and torch.isfinite(x).all()


class _FakeDet:
    """Face box at fixed pixel coords on even frames, none on odd ones."""

    def __call__(self, img):
        return [(16.0, 0.0, 10.0, 10.0, 0.9)] if img[0, 0, 0] == 0 else []


def test_face_token_mask_maps_boxes_to_tokens():
    from vdsteer.extract import face_token_mask

    frames = np.zeros((9, 32, 48, 3), np.uint8)
    frames[5:9, 0, 0, 0] = 255  # latent frame 2 (video 5..8): no face
    m = face_token_mask(frames, _FakeDet(), (3, 2, 3), patch_px=16, margin=0.0)
    assert m.shape == (3, 2, 3)
    assert m[0].tolist() == [[False, True, False], [False, False, False]]  # x 16..26 -> token col 1, row 0
    assert m[1].equal(m[0]) and not m[2].any()


def test_masked_means_face_bg_global():
    from vdsteer.extract import masked_means

    F, Ht, Wt, D = 2, 2, 2, 4
    x = torch.zeros(F, Ht, Wt, D)
    x[:, 0, 0] = 4.0  # face token
    mask = torch.zeros(F, Ht, Wt, dtype=torch.bool)
    mask[0, 0, 0] = True  # face only in latent frame 0
    out = masked_means({(3, 1): x}, mask, layers=[3], n_buckets=2)
    assert torch.allclose(out["face"][0, 1, 0], torch.full((D,), 4.0))
    assert torch.isnan(out["face"][0, 1, 1]).all()  # no face in frame 1
    assert torch.allclose(out["bg"][0, 1, 0], torch.zeros(D))
    assert torch.allclose(out["global"][0, 1, 0], torch.full((D,), 1.0))
    assert torch.isnan(out["face"][0, 0]).all()  # bucket 0 never visited
    assert out["face_norm"][0, 1] == pytest.approx(8.0)
