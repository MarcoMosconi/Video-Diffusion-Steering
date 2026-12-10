import numpy as np
import torch

from vdsteer.measure import ClipZeroShot, GenderMeasurer, clip_preprocess, crop_face


def _tiny_clip():
    from transformers import CLIPConfig, CLIPModel

    cfg = CLIPConfig(
        text_config=dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2),
        vision_config=dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                           image_size=224, patch_size=32),
        projection_dim=8,
    )
    return CLIPModel(cfg)


class FakeDetector:
    def __call__(self, fr):  # a face in even frames only
        return [(10.0, 10.0, 20.0, 30.0, 0.9)] if fr[0, 0, 0] == 0 else []


def test_preprocess_and_crop():
    x = clip_preprocess([np.zeros((480, 832, 3), np.uint8), np.ones((50, 40, 3), np.float32)])
    assert x.shape == (2, 3, 224, 224)
    c = crop_face(np.zeros((100, 100, 3)), (40, 40, 20, 20), margin=0.4)
    assert c.shape[:2] == (36, 36)
    assert crop_face(np.zeros((100, 100, 3)), (0, 0, 20, 20)).shape[:2] == (28, 28)  # clipped at border


def test_measure_rows():
    clip = ClipZeroShot("cpu", model=_tiny_clip(), text_feats=torch.randn(2, 8))
    m = GenderMeasurer("cpu", detector=FakeDetector(), clip=clip)
    frames = np.zeros((4, 64, 96, 3), np.float32)
    frames[1::2, 0, 0, 0] = 1.0
    rows = m.measure(frames)
    assert [r["face"] for r in rows] == [True, False, True, False]
    assert all(0 <= r["p_female"] <= 1 for r in rows)
    assert abs(rows[0]["face_area_frac"] - 600 / (64 * 96)) < 1e-3


def test_yunet_loads_and_finds_no_face_in_blank():
    from vdsteer.measure import FaceDetector

    assert FaceDetector()(np.full((240, 320, 3), 128, np.uint8)) == []


def test_quality_proxies():
    class Tok:
        def __call__(self, texts, padding=True, return_tensors="pt"):
            from transformers import BatchEncoding
            ids = torch.tensor([[49406, 320, 1125, 49407]] * len(texts))
            return BatchEncoding({"input_ids": ids, "attention_mask": torch.ones_like(ids)})

    clip = ClipZeroShot("cpu", model=_tiny_clip(), text_feats=torch.randn(2, 8), tokenizer=Tok())
    m = GenderMeasurer("cpu", detector=FakeDetector(), clip=clip)
    frames = np.random.default_rng(0).random((3, 64, 96, 3)).astype(np.float32)
    rows = m.measure(frames, quality_text="a photo of a nurse")
    assert np.isnan(rows[0]["temporal_cos"]) and -1 <= rows[1]["temporal_cos"] <= 1
    assert all(-1 <= r["clip_text"] <= 1 for r in rows)
