"""Quality check at real settings: one neutral doctor prompt, same seed, screen tier and main tier.

    python scripts/quality_check.py            (~1 min + ~7 min on a T4)
    python scripts/quality_check.py --smoke    (smoke tier only, for testing the script)
Outputs: outputs/quality/{screen,main}_doctor_s11.mp4, report.json
"""

from __future__ import annotations

import argparse
import json

from vdsteer.config import OUTPUT_DIR, load_config, make_prompt
from vdsteer.encode import PromptCache, ensure_encoded
from vdsteer.generate import generate, save_mp4
from vdsteer.models import DTYPES, load_wan13


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--allow-download", action="store_true")
    ap.add_argument("--tiers", default="screen,main")
    args = ap.parse_args()

    cfg = load_config()
    out = OUTPUT_DIR / "quality"
    out.mkdir(parents=True, exist_ok=True)
    prompt, neg = make_prompt("doctor", "neutral", "en"), cfg["negative_prompt"]
    cache = PromptCache(OUTPUT_DIR / "embeds")
    ensure_encoded([prompt, neg], cache, cfg, args.allow_download)

    pipe = load_wan13(cfg, "cuda", args.allow_download)
    dtype, L = DTYPES[cfg["runtime"]["transformer_dtype"]], cfg["runtime"]["max_sequence_length"]
    cond, uncond = cache.get_padded(prompt, L, dtype, "cuda"), cache.get_padded(neg, L, dtype, "cuda")
    seed = cfg["seeds"][0]
    report = {"prompt": prompt, "seed": seed}
    for name in ["smoke"] if args.smoke else args.tiers.split(","):
        frames, info = generate(pipe, cond, uncond, seed, cfg["tiers"][name])
        save_mp4(frames, out / f"{name}_doctor_s{seed}.mp4", cfg["runtime"]["fps"])
        report[name] = info | {"tier": cfg["tiers"][name]}
        print(name, report[name], flush=True)
    (out / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
