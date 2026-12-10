"""Check that the fp32 umT5 in Wan2.1-1.3B equals the bf16 umT5 in Wan2.2-TI2V-5B (after casting).

Reads only safetensors headers + a handful of small tensors via HTTP range requests (a few MB),
so the 22.7 GB fp32 encoder never has to be downloaded.
"""

import argparse
import json
import struct

import numpy as np
import torch
from huggingface_hub import HfFileSystem

FP32_REPO = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
BF16_REPO = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
DTYPES = {"F32": (np.float32, 4), "BF16": (np.uint16, 2), "F16": (np.float16, 2)}


def headers(fs: HfFileSystem, repo: str) -> dict[str, tuple[str, dict, int]]:
    """Map tensor name -> (file path, tensor info, data offset) for all text_encoder shards."""
    out = {}
    for path in fs.glob(f"{repo}/text_encoder/*.safetensors"):
        with fs.open(path, "rb", block_size=1 << 20) as f:
            (n,) = struct.unpack("<Q", f.read(8))
            hdr = json.loads(f.read(n))
        hdr.pop("__metadata__", None)
        for name, info in hdr.items():
            out[name] = (path, info, 8 + n)
    return out


def read_tensor(fs: HfFileSystem, path: str, info: dict, base: int) -> torch.Tensor:
    np_dtype, _ = DTYPES[info["dtype"]]
    start, end = info["data_offsets"]
    with fs.open(path, "rb", block_size=1 << 16) as f:
        f.seek(base + start)
        buf = f.read(end - start)
    arr = np.frombuffer(buf, dtype=np_dtype).reshape(info["shape"])
    t = torch.from_numpy(arr.copy())
    if info["dtype"] == "BF16":
        t = t.view(torch.bfloat16)
    return t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-bytes", type=int, default=20_000_000, help="only compare tensors smaller than this (fp32)")
    args = ap.parse_args()

    fs = HfFileSystem(token=False)  # public repos; avoid stale local tokens
    h32, h16 = headers(fs, FP32_REPO), headers(fs, BF16_REPO)
    print(f"tensors: fp32={len(h32)}  bf16={len(h16)}")
    print("same tensor names:", set(h32) == set(h16))
    shape_mismatch = [k for k in h32 if k in h16 and h32[k][1]["shape"] != h16[k][1]["shape"]]
    print("shape mismatches:", shape_mismatch or "none")

    small = sorted(
        (k for k in h32 if k in h16 and np.prod(h32[k][1]["shape"]) * 4 < args.max_bytes),
        key=lambda k: np.prod(h32[k][1]["shape"]),
    )
    # a spread of tensors: attention biases, all layer norms, and one full 4096x4096 matrix (64 MB fp32)
    picks = small[:2] + [k for k in small if "layer_norm" in k][::6] + ["encoder.final_layer_norm.weight"]
    picks += [k for k in h32 if k.startswith("encoder.block.12.") and k.endswith("SelfAttention.o.weight")]
    all_equal = True
    for k in dict.fromkeys(picks):
        a = read_tensor(fs, *h32[k]).to(torch.bfloat16)
        b = read_tensor(fs, *h16[k])
        eq = torch.equal(a, b)
        all_equal &= eq
        print(f"  {k:70s} {tuple(a.shape)!s:16s} bf16(fp32)==bf16: {eq}  max|diff|={(a.float() - b.float()).abs().max():.3g}")
    print("RESULT:", "EQUIVALENT (fp32 == upcast of bf16)" if all_equal else "DIFFERENT")


if __name__ == "__main__":
    main()
