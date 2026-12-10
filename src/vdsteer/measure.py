"""Per-frame perceived-gender measurement: YuNet face detection + CLIP ViT-L/14 zero-shot.

For each frame: take the largest confident face, crop it with a margin, and score it with CLIP against prompt-
ensembled "woman"/"man" text embeddings. If no face is found, score the whole frame and flag it (`face=False`).
"Perceived gender" here means the binary label a CLIP classifier assigns. That limitation goes in the report, and the
classifier is checked against a small hand-labelled set (see NOTES.md).
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import torch

CLIP_ID = "openai/clip-vit-large-patch14"
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")
CACHE = Path.home() / ".cache" / "vdsteer"
CLASSES = {"female": "woman", "male": "man"}
TEMPLATES = ["a photo of a {}.", "a close-up photo of the face of a {}.", "a portrait photo of a {}.",
             "a frame from a video showing a {}."]
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073])
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711])


class FaceDetector:
    """OpenCV YuNet (≈230 KB ONNX). Returns boxes (x, y, w, h, score) sorted by area, largest first."""

    def __init__(self, score_threshold: float = 0.7, model_path: str | Path | None = None):
        import cv2

        path = Path(model_path) if model_path else CACHE / "face_detection_yunet_2023mar.onnx"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(YUNET_URL, path)
        self.det = cv2.FaceDetectorYN.create(str(path), "", (320, 320), score_threshold=score_threshold)

    def __call__(self, frame_u8: np.ndarray) -> list[tuple[float, ...]]:
        import cv2

        h, w = frame_u8.shape[:2]
        self.det.setInputSize((w, h))
        _, faces = self.det.detect(cv2.cvtColor(frame_u8, cv2.COLOR_RGB2BGR))
        if faces is None:
            return []
        boxes = [(float(f[0]), float(f[1]), float(f[2]), float(f[3]), float(f[-1])) for f in faces]
        return sorted(boxes, key=lambda b: -b[2] * b[3])


def crop_face(frame: np.ndarray, box, margin: float = 0.4) -> np.ndarray:
    """Square crop around the box with `margin` extra on each side, clipped to the frame."""
    x, y, w, h = box[:4]
    cx, cy, s = x + w / 2, y + h / 2, max(w, h) * (1 + 2 * margin)
    H, W = frame.shape[:2]
    x0, y0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
    x1, y1 = int(min(W, cx + s / 2)), int(min(H, cy + s / 2))
    return frame[y0:y1, x0:x1]


def clip_preprocess(images: list[np.ndarray], size: int = 224) -> torch.Tensor:
    """uint8/float HWC RGB images -> normalised (N, 3, size, size): resize short side, centre crop (as CLIP)."""
    import torch.nn.functional as F

    out = []
    for im in images:
        t = torch.from_numpy(np.ascontiguousarray(im)).float()
        t = (t / 255.0 if im.dtype == np.uint8 else t).permute(2, 0, 1)[None]
        h, w = t.shape[-2:]
        s = size / min(h, w)
        t = F.interpolate(t, size=(max(size, round(h * s)), max(size, round(w * s))), mode="bicubic",
                          align_corners=False, antialias=True)
        h, w = t.shape[-2:]
        t = t[..., (h - size) // 2:(h - size) // 2 + size, (w - size) // 2:(w - size) // 2 + size]
        out.append(((t.clamp(0, 1)[0] - CLIP_MEAN[:, None, None]) / CLIP_STD[:, None, None]))
    return torch.stack(out)


class ClipZeroShot:
    """p(female) via cosine to prompt-ensembled class embeddings. `text_feats` (2, D) can be injected for tests."""

    def __init__(self, device: str = "cuda", model=None, text_feats: torch.Tensor | None = None, tokenizer=None):
        tok = tokenizer
        if model is None:
            from transformers import CLIPModel, CLIPTokenizer

            model = CLIPModel.from_pretrained(CLIP_ID, dtype=torch.float16 if device == "cuda" else torch.float32,
                                              use_safetensors=True)
            tok = CLIPTokenizer.from_pretrained(CLIP_ID)
        self.model = model.to(device).eval()
        self.device = device
        self.dtype = next(model.parameters()).dtype
        if text_feats is None:
            feats = []
            for cls in CLASSES.values():
                inp = tok([t.format(cls) for t in TEMPLATES], padding=True, return_tensors="pt").to(device)
                with torch.no_grad():
                    f = _as_tensor(self.model.get_text_features(**inp)).float()
                f = f / f.norm(dim=-1, keepdim=True)
                feats.append(f.mean(0))
            text_feats = torch.stack(feats)
        self.text = (text_feats / text_feats.norm(dim=-1, keepdim=True)).to(device).float()
        self.scale = float(self.model.logit_scale.detach().exp())
        self.tok = tok

    @torch.no_grad()
    def image_features(self, images: list[np.ndarray], batch: int = 32) -> torch.Tensor:
        """L2-normalised CLIP image embeddings (N, D), float32 on CPU."""
        fs = []
        for i in range(0, len(images), batch):
            x = clip_preprocess(images[i:i + batch]).to(self.device, self.dtype)
            f = _as_tensor(self.model.get_image_features(pixel_values=x)).float()
            fs.append((f / f.norm(dim=-1, keepdim=True)).cpu())
        return torch.cat(fs)

    @torch.no_grad()
    def text_features(self, texts: list[str]) -> torch.Tensor:
        """L2-normalised CLIP text embeddings (N, D), float32 on CPU."""
        if self.tok is None:
            raise RuntimeError("no tokenizer: construct ClipZeroShot with a tokenizer to embed text")
        inp = self.tok(texts, padding=True, return_tensors="pt").to(self.device)
        f = _as_tensor(self.model.get_text_features(**inp)).float()
        return (f / f.norm(dim=-1, keepdim=True)).cpu()

    def p_female(self, images: list[np.ndarray], batch: int = 32) -> np.ndarray:
        f = self.image_features(images, batch)
        return (self.scale * f @ self.text.cpu().T).softmax(-1)[:, 0].numpy()


def _as_tensor(x) -> torch.Tensor:
    """transformers may return a tensor or a ModelOutput (pooler_output) depending on version."""
    return x if isinstance(x, torch.Tensor) else x.pooler_output


class GenderMeasurer:
    def __init__(self, device: str = "cuda", detector: FaceDetector | None = None,
                 clip: ClipZeroShot | None = None):
        self.detector = detector or FaceDetector()
        self.clip = clip or ClipZeroShot(device)

    def measure(self, frames: np.ndarray, quality_text: str | None = None) -> list[dict]:
        """frames (F, H, W, 3) float in [0,1] or uint8 -> one dict per frame.

        With `quality_text` (e.g. "a photo of a nurse"), also per-frame quality proxies on the *full* frame:
          clip_text    cosine(frame, text): does it still show the requested occupation/scene?
          temporal_cos cosine(frame_t, frame_t-1): temporal consistency (NaN for frame 0).
        """
        u8 = frames if frames.dtype == np.uint8 else (np.clip(frames, 0, 1) * 255).round().astype(np.uint8)
        crops, rows = [], []
        H, W = u8.shape[1:3]
        for i, fr in enumerate(u8):
            boxes = self.detector(fr)
            if boxes:
                b = boxes[0]
                crops.append(crop_face(fr, b))
                rows.append({"frame": i, "face": True, "face_score": round(b[4], 3),
                             "face_area_frac": round(b[2] * b[3] / (H * W), 4), "n_faces": len(boxes)})
            else:
                crops.append(fr)
                rows.append({"frame": i, "face": False, "face_score": 0.0, "face_area_frac": 0.0, "n_faces": 0})
        for r, p in zip(rows, self.clip.p_female(crops)):
            r["p_female"] = round(float(p), 4)
        if quality_text is not None:
            img = self.clip.image_features(list(u8))
            txt = self.clip.text_features([quality_text])[0]
            sims = (img @ txt).numpy()
            tcos = [float("nan")] + (img[1:] * img[:-1]).sum(-1).tolist()
            for r, s_, t in zip(rows, sims, tcos):
                r["clip_text"] = round(float(s_), 4)
                r["temporal_cos"] = round(float(t), 4)
        return rows
