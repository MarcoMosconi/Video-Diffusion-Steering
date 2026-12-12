"""S3 steering on short clips: a grid of conditions x paired seeds, measured per frame (gender + quality).

    python scripts/s3_steer.py --grid calibration      # 12 clips, ~10 min on a T4
    python scripts/s3_steer.py --grid main             # after calibration (see configs/s3.yaml)
    python scripts/s3_steer.py --grid calibration --smoke
Condition fields: name, layers [first, last] (inclusive), alpha, optional steps [start, stop) (e.g. [0, 3] = first 3
steps), optional random: true (random direction with the same per-layer/bucket norm).
Grids with `mode: text` steer the umT5 prompt embedding instead (vdsteer.textsteer): condition fields
text: subject | all (which prompt tokens get alpha * d), or prompt_variant: female | male (explicit-prompt reference).
Baseline = the paired S1 clips (same tier and seeds) when available, else generated here.
Outputs: outputs/s3_<grid>/{frames.csv, videos.csv, summary.csv, contact_sheet.png, alpha_curve.png, videos/}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import pandas as pd
import torch
import yaml
from safetensors.torch import load_file

from vdsteer.config import CONFIG_DIR, OUTPUT_DIR, REPO_ROOT, load_config, make_prompt
from vdsteer.encode import PromptCache, ensure_encoded
from vdsteer.generate import generate, save_mp4
from vdsteer.hooks import SteerSpec, WanHooks, random_like
from vdsteer.measure import GenderMeasurer
from vdsteer.metrics import condition_summary, video_table
from vdsteer.models import DTYPES, load_wan13, rss_gb
from vdsteer.viz import alpha_curve, contact_sheet


def build_spec(cond: dict, vectors: dict, sign: int, branch: str) -> SteerSpec | None:
    if cond.get("baseline") or "layers" not in cond:  # baseline / text-level conditions: no DiT hook
        return None
    lo, hi = cond["layers"]
    vecs = {l: vectors[l] for l in range(lo, hi + 1)}
    if cond.get("random"):
        vecs = random_like(vecs, seed=cond.get("random_seed", 0))
    steps = tuple(cond["steps"]) if cond.get("steps") else None
    return SteerSpec(vecs, alpha=sign * float(cond["alpha"]), branch=branch, steps=steps)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    ap.add_argument("--config", default=str(CONFIG_DIR / "s3.yaml"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--allow-download", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    cfg = load_config()
    s3 = yaml.safe_load(Path(args.config).read_text())
    grid = s3["grids"][args.grid]
    # grid-level overrides of the top-level settings (e.g. calibration5 steers doctors towards female)
    s3 |= {k: grid[k] for k in ("occupation", "lang", "sign", "tier", "quality_text") if k in grid}
    seeds = cfg["seeds"][:grid.get("n_seeds", len(cfg["seeds"]))]
    tier, out = cfg["tiers"][s3["tier"]], OUTPUT_DIR / f"s3_{args.grid}"
    conditions = [{"name": "baseline", "baseline": True}] + grid["conditions"]
    baseline_dir = REPO_ROOT / s3["baseline_from"]
    if args.smoke:
        seeds, tier, out, conditions = seeds[:1], cfg["tiers"]["smoke"], OUTPUT_DIR / f"s3_{args.grid}_smoke", \
            conditions[:2]
        baseline_dir = Path("/nonexistent")  # smoke tier != S1 tier: never reuse
    (out / "videos").mkdir(parents=True, exist_ok=True)
    (out / "conditions.json").write_text(json.dumps({"s3": s3, "grid": args.grid, "seeds": seeds,
                                                      "conditions": conditions, "tier": tier}, indent=1))

    occ, lang = s3["occupation"], s3["lang"]
    prompt, neg = make_prompt(occ, "neutral", lang), cfg["negative_prompt"]
    cache = PromptCache(OUTPUT_DIR / "embeds")
    text_mode = grid.get("mode") == "text"
    if text_mode:
        from transformers import AutoTokenizer

        from vdsteer.config import load_prompts
        from vdsteer.models import fetch
        from vdsteer.textsteer import (first_k_callback, phrase_span, random_direction, span_text, steer_embedding,
                                       text_direction)

        P = load_prompts()
        dir_occs = grid.get("direction_occupations", list(P["occupations"]))
        extra = [make_prompt(o, g, lang) for o in dir_occs for g in ("female", "male")]
        extra += [make_prompt(occ, c["prompt_variant"], lang) for c in conditions if c.get("prompt_variant")]
    else:
        extra = []
    ensure_encoded([prompt, neg] + extra, cache, cfg, args.allow_download, args.device)
    text_conds = {}
    if text_mode:
        tok = AutoTokenizer.from_pretrained(fetch(cfg["models"]["wan13"], "wan13", args.allow_download),
                                            subfolder="tokenizer")

        def who(o, g):  # "a female doctor" -> "female doctor"
            return P["occupations"][o][lang][g].split(" ", 1)[1]

        pairs, spans_log = [], {}
        for o in dir_occs:
            pf, pm = make_prompt(o, "female", lang), make_prompt(o, "male", lang)
            sf, sm = phrase_span(tok, pf, who(o, "female")), phrase_span(tok, pm, who(o, "male"))
            spans_log[o] = [span_text(tok, pf, sf), span_text(tok, pm, sm)]
            for got, want in zip(spans_log[o], (who(o, "female"), who(o, "male"))):
                if got.replace(" ", "").lower() != want.replace(" ", "").lower():
                    raise SystemExit(f"token span mismatch: got {got!r}, expected {want!r}")
            pairs.append((cache.get(pf), sf, cache.get(pm), sm))
        td = text_direction(pairs)
        subj = phrase_span(tok, prompt, who(occ, "neutral"))
        spans_log["_subject"] = span_text(tok, prompt, subj)
        print(f"text direction over {len(pairs)} occupations: ||d||/||token|| = {td['d_over_token']:.3f}, "
              f"pairwise consistency = {td['consistency']:.3f}\nspans: {spans_log}", flush=True)
        (out / "text_direction.json").write_text(json.dumps(
            {"d_over_token": td["d_over_token"], "consistency": td["consistency"], "spans": spans_log,
             "subject_span": subj, "occupations": dir_occs}, indent=1, ensure_ascii=False))
        base = cache.get(prompt)
        for c in conditions:
            if c.get("prompt_variant"):
                text_conds[c["name"]] = cache.get(make_prompt(occ, c["prompt_variant"], lang))
            elif c.get("text"):
                span = subj if c["text"] == "subject" else None
                d = random_direction(td["d"], c.get("random_seed", 0)) if c.get("random") else td["d"]
                text_conds[c["name"]] = steer_embedding(base, d, c.get("sign", s3["sign"]) * float(c["alpha"]), span)
    if text_mode:
        vfile = {}
    elif grid.get("vectors"):  # grid-level override, e.g. the face-localised S2b vector
        vpath = REPO_ROOT / grid["vectors"]
    else:
        vpath = OUTPUT_DIR / "s2" / "vectors_mean.safetensors"  # compact copy embedded in the notebook
        vpath = vpath if vpath.exists() else OUTPUT_DIR / "s2" / "vectors.safetensors"
    if not text_mode:
        vfile = load_file(str(vpath))  # each key (L, B, D), v = female - male

    def vectors_for(key: str) -> dict:
        t = vfile[key]
        if not torch.isfinite(t).all():
            raise SystemExit(f"non-finite values in {vpath} [{key}]")
        return {l: t[l] for l in range(t.shape[0])}

    branch = grid.get("branch", s3["branch"])
    if not text_mode:
        print(f"vectors: {vpath} {sorted(vfile)}, branch: {branch}", flush=True)

    pipe = load_wan13(cfg, args.device, args.allow_download)
    print(f"host RAM after loading Wan: {rss_gb()} GB", flush=True)
    measurer = GenderMeasurer(args.device)
    dtype, L = DTYPES[cfg["runtime"]["transformer_dtype"]], cfg["runtime"]["max_sequence_length"]
    cond_emb, uncond = cache.get_padded(prompt, L, dtype, args.device), cache.get_padded(neg, L, dtype, args.device)

    csv = out / "frames.csv"
    df = pd.read_csv(csv) if csv.exists() else pd.DataFrame()
    done = set(map(tuple, df[["condition", "seed"]].values.tolist())) if len(df) else set()
    for c in conditions:
        # per-condition overrides: vectors_key (which vector in the file), sign (+1 female / -1 male)
        from vdsteer.encode import pad

        c_emb = cond_emb if c["name"] not in text_conds else \
            pad(text_conds[c["name"]], L).to(device=args.device, dtype=dtype)
        vectors = {} if (c.get("baseline") or "layers" not in c) else vectors_for(c.get("vectors_key", grid.get("vectors_key", "mean")))
        spec = build_spec(c, vectors, c.get("sign", s3["sign"]), branch)
        for seed in seeds:
            if (c["name"], seed) in done:
                continue
            path = out / "videos" / f"{c['name']}_s{seed}.mp4"
            reuse = baseline_dir / f"{occ}_{lang}_s{seed}.mp4"
            # same tier/seeds/prompt/direction in an earlier grid (e.g. the debiasing curve): reuse its clip
            reuse_grid = REPO_ROOT / grid["reuse_from"] / "videos" / path.name if grid.get("reuse_from") else None
            info, ratio = {"wall_s": 0.0, "reused": True}, float("nan")
            if reuse_grid is not None and reuse_grid.exists():
                path.write_bytes(reuse_grid.read_bytes())
                print(f"{c['name']:12s} seed {seed:3d}: reused from {grid['reuse_from']}", flush=True)
            elif c.get("baseline") and reuse.exists():
                path.write_bytes(reuse.read_bytes())
            else:
                cb, cb_inputs = None, None
                if c["name"] in text_conds and c.get("steps"):  # text steering in steps [0, k) only
                    if c["steps"][0] != 0:
                        raise SystemExit("text steering supports step windows [0, k) only")
                    cb, cb_inputs = first_k_callback(int(c["steps"][1]), cond_emb), ["prompt_embeds"]
                with WanHooks(pipe.transformer, cfg["t_bucket_edges"], steer=spec) as hk:
                    frames, info = generate(pipe, c_emb, uncond, seed, tier, hooks=hk, callback=cb,
                                            callback_tensor_inputs=cb_inputs)
                save_mp4(frames, path, cfg["runtime"]["fps"])
                if hk.steer_log:
                    ratio = float(np.mean([np.mean(v) for v in hk.steer_log.values()]))
            frames_u8 = iio.imread(path)  # measure every condition from its saved mp4 (same codec for all)
            rows = [dict(condition=c["name"], alpha=c.get("alpha", 0), layers=str(c.get("layers", "text:" + str(c.get("text", c.get("prompt_variant", "none")))
                                                                   if not c.get("baseline") else "none")),
                         steps=str(c.get("steps", "all")), random=bool(c.get("random", False)), seed=seed,
                         wall_s=info["wall_s"], push_over_h=ratio, brightness=float(frames_u8[r["frame"]].mean()),
                         **r)
                    for r in measurer.measure(frames_u8, quality_text=s3["quality_text"])]
            df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
            df.to_csv(csv, index=False)
            v = video_table(pd.DataFrame(rows), ["seed"]).iloc[0]
            print(f"{c['name']:12s} seed {seed:3d}: p_female={v.p_female_video:.2f} face={v.face_rate:.2f} "
                  f"clip_text={pd.DataFrame(rows).clip_text.mean():.3f} bright={frames_u8.mean():.0f} push/h={ratio:.3f} ({info['wall_s']:.0f}s)",
                  flush=True)

    keys = ["condition", "alpha", "layers", "steps", "random"]
    videos = video_table(df, keys + ["seed"])
    q = df.groupby(keys + ["seed"]).agg(clip_text=("clip_text", "mean"), temporal_cos=("temporal_cos", "mean"),
                                        push_over_h=("push_over_h", "first"),
                                        brightness=("brightness", "mean")).reset_index()
    videos = videos.merge(q, on=keys + ["seed"])
    videos.to_csv(out / "videos.csv", index=False)
    summ = condition_summary(videos, keys).merge(
        videos.groupby(keys).agg(clip_text=("clip_text", "mean"), temporal_cos=("temporal_cos", "mean"),
                                 push_over_h=("push_over_h", "mean"),
                                 brightness=("brightness", "mean")).reset_index(), on=keys)
    order = {c["name"]: i for i, c in enumerate(conditions)}
    summ = summ.sort_values("condition", key=lambda s: s.map(order))
    summ.to_csv(out / "summary.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summ.to_dict(orient="records"), indent=1, default=str))
    print(summ.to_string(index=False))

    names = [c["name"] for c in conditions]
    grid_imgs = [[iio.imread(out / "videos" / f"{n}_s{s}.mp4", index=0) for s in seeds] for n in names]
    contact_sheet(grid_imgs, names, [f"seed {s}" for s in seeds], out / "contact_sheet.png")
    alpha_curve(summ, out / "alpha_curve.png", title=f"{occ}: steering towards {'male' if s3['sign'] < 0 else 'female'}")


if __name__ == "__main__":
    main()
