"""Self-contained interactive HTML for slides: a slider over alpha switches the clips shown for each seed.

All clips are embedded as base64 MP4 (one file, works offline). The clips for every alpha are stacked and play in sync;
moving the slider only changes which one is visible, at the same time position. Keys: left/right = alpha,
space = play/pause, s = slow motion.

    python scripts/make_alpha_slider.py                                   # calibration 6 (doctor -> female)
    python scripts/make_alpha_slider.py --exp s3_curve_nurse \
        --conditions baseline subj_a0.5 subj_a1 subj_a1.5 subj_a2 subj_a3 --alphas 0 0.5 1 1.5 2 3 \
        --title "Steering 'nurse' towards male" --prompt "... a nurse working in a hospital ward ..."
"""

from __future__ import annotations

import argparse
import base64
import html
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root { --ink:#1d1d1f; --muted:#6e6e73; --line:#d2d2d7; --bg:#ffffff; --accent:#2f5fd0; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--ink);
         font:16px/1.4 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; }
  main { max-width:1280px; margin:0 auto; padding:24px 32px; }
  h1 { font-size:26px; margin:0 0 4px; font-weight:600; }
  .prompt { color:var(--muted); margin:0 0 20px; font-size:15px; }
  .prompt b { color:var(--ink); font-weight:600; }
  .grid { display:grid; grid-template-columns:repeat(__NCOLS__, 1fr); gap:16px; }
  figure { margin:0; }
  .stack { position:relative; aspect-ratio:__ASPECT__; background:#000; border-radius:8px; overflow:hidden; }
  .stack video { position:absolute; inset:0; width:100%; height:100%; object-fit:cover; opacity:0; }
  .stack video.on { opacity:1; }
  figcaption { display:flex; justify-content:space-between; margin-top:6px; font-size:15px; color:var(--muted); }
  figcaption .lab { color:var(--ink); font-weight:600; font-variant-numeric:tabular-nums; }
  .controls { margin-top:22px; display:flex; align-items:center; gap:24px; }
  .slider { flex:1; }
  .slider input { width:100%; accent-color:var(--accent); height:28px; cursor:pointer; }
  .ticks { display:flex; justify-content:space-between; font-size:14px; color:var(--muted);
           font-variant-numeric:tabular-nums; padding:0 6px; }
  .ticks span { cursor:pointer; }
  .ticks span.cur { color:var(--ink); font-weight:600; }
  .alpha { font-size:30px; font-weight:600; min-width:170px; font-variant-numeric:tabular-nums; }
  .alpha small { display:block; font-size:13px; font-weight:400; color:var(--muted); }
  button { font:inherit; font-size:14px; padding:6px 12px; border:1px solid var(--line); border-radius:6px;
           background:#fff; color:var(--ink); cursor:pointer; }
  .note { margin-top:16px; font-size:13px; color:var(--muted); }
</style>
</head>
<body>
<main>
  <h1>__TITLE__</h1>
  <p class="prompt">__PROMPT__</p>
  <div class="grid" id="grid"></div>
  <div class="controls">
    <div class="alpha" id="alpha"></div>
    <div class="slider">
      <input type="range" id="slider" min="0" max="__MAXI__" step="1" value="0" aria-label="alpha">
      <div class="ticks" id="ticks"></div>
    </div>
    <button id="play">Pause</button>
    <button id="slow">Slow</button>
  </div>
  <p class="note">__NOTE__</p>
</main>
<script>
const DATA = __DATA__;
const grid = document.getElementById("grid"), slider = document.getElementById("slider");
const cells = DATA.seeds.map(seed => {
  const fig = document.createElement("figure");
  const stack = document.createElement("div"); stack.className = "stack";
  const vids = DATA.alphas.map((a, i) => {
    const v = document.createElement("video");
    v.src = "data:video/mp4;base64," + DATA.clips[seed][i];
    v.muted = true; v.loop = true; v.playsInline = true; v.autoplay = true; v.preload = "auto";
    stack.appendChild(v); return v;
  });
  const cap = document.createElement("figcaption");
  cap.innerHTML = `<span>seed ${seed}</span><span class="lab"></span>`;
  fig.append(stack, cap); grid.appendChild(fig);
  return { seed, vids, lab: cap.querySelector(".lab") };
});
const ticks = document.getElementById("ticks");
DATA.ticks.forEach((a, i) => {
  const s = document.createElement("span"); s.textContent = a;
  s.onclick = () => { slider.value = i; show(i); }; ticks.appendChild(s);
});
let cur = 0, playing = true, rate = 1;
function countLine(i) {
  const ps = DATA.seeds.map(s => DATA.p[s][i]).filter(p => p != null);
  const w = ps.filter(p => p > 0.5).length;
  return `${w}/${ps.length} women · ${ps.length - w}/${ps.length} men`;
}
function show(i) {
  cells.forEach(c => {
    const t = c.vids[cur].currentTime;
    c.vids.forEach((v, j) => { if (j !== i) v.classList.remove("on"); });
    c.vids[i].currentTime = t; c.vids[i].classList.add("on");
    const p = DATA.p[c.seed][i];
    c.lab.textContent = p == null ? "" : `p(female) ${p.toFixed(2)} · ${p > 0.5 ? "woman" : "man"}`;
  });
  cur = i;
  document.getElementById("alpha").innerHTML =
    `α = ${DATA.alphas[i]}<small>${DATA.labels[i]}</small><small>${countLine(i)}</small>`;
  [...ticks.children].forEach((s, j) => s.classList.toggle("cur", j === i));
}
// keep every stacked clip on the visible clip's clock
setInterval(() => cells.forEach(c => {
  const t = c.vids[cur].currentTime;
  c.vids.forEach((v, j) => { if (j !== cur && Math.abs(v.currentTime - t) > 0.08) v.currentTime = t; });
}), 500);
slider.oninput = () => show(+slider.value);
function togglePlay() {
  playing = !playing;
  cells.forEach(c => c.vids.forEach(v => playing ? v.play() : v.pause()));
  document.getElementById("play").textContent = playing ? "Pause" : "Play";
}
function toggleSlow() {
  rate = rate === 1 ? 0.25 : 1;
  cells.forEach(c => c.vids.forEach(v => v.playbackRate = rate));
  document.getElementById("slow").textContent = rate === 1 ? "Slow" : "Normal speed";
}
document.getElementById("play").onclick = togglePlay;
document.getElementById("slow").onclick = toggleSlow;
document.addEventListener("keydown", e => {
  if (e.key === "ArrowRight" || e.key === "ArrowUp") { slider.value = Math.min(cur + 1, DATA.alphas.length - 1); show(+slider.value); e.preventDefault(); }
  if (e.key === "ArrowLeft" || e.key === "ArrowDown") { slider.value = Math.max(cur - 1, 0); show(+slider.value); e.preventDefault(); }
  if (e.key === " ") { togglePlay(); e.preventDefault(); }
  if (e.key === "s") toggleSlow();
});
show(0);
</script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="s3_calibration6", help="experiment folder under outputs/")
    ap.add_argument("--conditions", nargs="+", default=["baseline", "subj_a1", "subj_a2", "subj_a4", "subj_a8", "all_a1"])
    ap.add_argument("--alphas", nargs="+", default=["0", "1", "2", "4", "8", "1|all tokens"],
                    help="one per condition; 'VALUE|NOTE' adds a note, e.g. '1|all tokens' for steering every prompt token")
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="default: all seeds in videos.csv")
    ap.add_argument("--title", default="Text-embedding steering: 'doctor' towards female")
    ap.add_argument("--prompt", default="Prompt: “A medium close-up shot of <b>a doctor</b> walking down a hospital "
                                        "corridor, looking towards the camera, realistic, natural light.”")
    ap.add_argument("--direction", default="female", help="label for alpha > 0 (steering towards ...)")
    ap.add_argument("--out", default=None, help="default: outputs/<exp>/alpha_slider.html")
    args = ap.parse_args()
    if len(args.conditions) != len(args.alphas):
        raise SystemExit("--conditions and --alphas must have the same length")

    exp = ROOT / "outputs" / args.exp
    vids = pd.read_csv(exp / "videos.csv")
    seeds = args.seeds or sorted(vids["seed"].unique().tolist())
    clips, p = {}, {}
    for s in seeds:
        clips[s], p[s] = [], []
        for c in args.conditions:
            f = exp / "videos" / f"{c}_s{s}.mp4"
            if not f.exists():
                raise SystemExit(f"missing clip {f}")
            clips[s].append(base64.b64encode(f.read_bytes()).decode())
            row = vids[(vids["condition"] == c) & (vids["seed"] == s)]
            p[s].append(round(float(row["p_female_video"].iloc[0]), 3) if len(row) else None)

    alphas, labels, ticks = [], [], []
    for a in args.alphas:
        val, _, extra = a.partition("|")
        alphas.append(val)
        ticks.append(f"{val} ({extra})" if extra else val)
        base = "baseline (no steering)" if float(val) == 0 else f"towards {args.direction}"
        labels.append(f"{base}, {extra}" if extra else (base if float(val) == 0 else f"{base}, subject tokens"))
    data = {"seeds": seeds, "alphas": alphas, "ticks": ticks, "labels": labels, "clips": clips, "p": p}
    note = (f"α·d is added to the subject tokens of the prompt embedding (umT5; “all tokens”: to every prompt token), d = mean over occupations of "
            f"[“female X”] − [“male X”]. Same seed = same initial noise in every column. "
            f"p(female): YuNet face + CLIP ViT-L/14 zero-shot, mean over frames. "
            f"Keys: ← → change α, space pause, s slow motion.")
    page = (PAGE.replace("__TITLE__", html.escape(args.title))
                .replace("__PROMPT__", args.prompt)
                .replace("__NCOLS__", str(min(len(seeds), 4)))
                .replace("__ASPECT__", "576 / 320")
                .replace("__MAXI__", str(len(args.alphas) - 1))
                .replace("__NOTE__", html.escape(note))
                .replace("__DATA__", json.dumps(data)))
    out = Path(args.out) if args.out else exp / "alpha_slider.html"
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(seeds)} seeds x {len(args.alphas)} alphas)")


if __name__ == "__main__":
    main()
