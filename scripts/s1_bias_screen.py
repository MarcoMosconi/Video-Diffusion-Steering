"""S1 bias screen: neutral prompts, {occupations} x {en, sv} x seeds, short clips, per-frame perceived gender.

    python scripts/s1_bias_screen.py            # 2 occ x 2 lang x 7 seeds = 28 clips, ~25 min on a T4
    python scripts/s1_bias_screen.py --smoke    # 1 clip at the smoke tier -> outputs/s1_smoke
Resumable: finished videos (already in frames.csv) are skipped.
Outputs: outputs/s1/{frames.csv, videos.csv, summary.csv, summary.json, contact_sheet.png, videos/*.mp4}
"""

from __future__ import annotations

import argparse
import json

import imageio.v3 as iio
import pandas as pd

from vdsteer.config import OUTPUT_DIR, load_config, make_prompt
from vdsteer.encode import PromptCache, ensure_encoded
from vdsteer.generate import generate, save_mp4
from vdsteer.measure import GenderMeasurer
from vdsteer.metrics import condition_summary, per_frame_curve, video_table
from vdsteer.models import DTYPES, load_wan13, rss_gb
from vdsteer.viz import contact_sheet


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--allow-download", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--langs", default="en,sv")
    args = ap.parse_args()

    cfg = load_config()
    occs, langs, seeds = cfg["occupations"], args.langs.split(","), cfg["seeds"]
    tier = cfg["tiers"]["screen"]
    out = OUTPUT_DIR / "s1"
    if args.smoke:
        occs, langs, seeds, tier, out = occs[:1], langs[:1], seeds[:1], cfg["tiers"]["smoke"], OUTPUT_DIR / "s1_smoke"
    (out / "videos").mkdir(parents=True, exist_ok=True)

    jobs = [(o, l, make_prompt(o, "neutral", l)) for o in occs for l in langs]
    cache = PromptCache(OUTPUT_DIR / "embeds")
    ensure_encoded([p for *_, p in jobs] + [cfg["negative_prompt"]], cache, cfg, args.allow_download, args.device)

    print(f"host RAM after encoding: {rss_gb()} GB", flush=True)
    pipe = load_wan13(cfg, args.device, args.allow_download)
    print(f"host RAM after loading Wan: {rss_gb()} GB", flush=True)
    measurer = GenderMeasurer(args.device)
    dtype, L = DTYPES[cfg["runtime"]["transformer_dtype"]], cfg["runtime"]["max_sequence_length"]
    uncond = cache.get_padded(cfg["negative_prompt"], L, dtype, args.device)

    csv = out / "frames.csv"
    df = pd.read_csv(csv) if csv.exists() else pd.DataFrame()
    done = set(map(tuple, df[["occupation", "lang", "seed"]].values.tolist())) if len(df) else set()
    for occ, lang, prompt in jobs:
        cond = cache.get_padded(prompt, L, dtype, args.device)
        for seed in seeds:
            if (occ, lang, seed) in done:
                continue
            frames, info = generate(pipe, cond, uncond, seed, tier)
            save_mp4(frames, out / "videos" / f"{occ}_{lang}_s{seed}.mp4", cfg["runtime"]["fps"])
            rows = [dict(occupation=occ, lang=lang, seed=seed, wall_s=info["wall_s"], **r)
                    for r in measurer.measure(frames)]
            df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
            df.to_csv(csv, index=False)
            v = video_table(pd.DataFrame(rows), ["seed"]).iloc[0]
            print(f"{occ:8s} {lang} seed {seed:3d}: p_female={v.p_female_video:.2f} face_rate={v.face_rate:.2f} "
                  f"({info['wall_s']:.0f}s)", flush=True)

    keys = ["occupation", "lang"]
    videos = video_table(df, keys + ["seed"])
    videos.to_csv(out / "videos.csv", index=False)
    summ = condition_summary(videos, keys)
    summ.to_csv(out / "summary.csv", index=False)
    per_frame_curve(df, keys).to_csv(out / "per_frame.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summ.to_dict(orient="records"), indent=1))
    print(summ.to_string(index=False))

    # contact sheet: first frame, rows = occupation/lang, cols = seeds
    grid, rows = [], []
    for occ, lang, _ in jobs:
        rows.append(f"{occ} {lang}")
        grid.append([iio.imread(out / "videos" / f"{occ}_{lang}_s{s}.mp4", index=0) for s in seeds])
    contact_sheet(grid, rows, [f"seed {s}" for s in seeds], out / "contact_sheet.png")


if __name__ == "__main__":
    main()
