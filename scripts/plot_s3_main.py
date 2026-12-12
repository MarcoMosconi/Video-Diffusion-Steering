"""S3 main figures: first-k curve (share male vs number of steered denoising steps) and per-frame p(female).

    python scripts/plot_s3_main.py      # reads outputs/s3_main/{videos,frames}.csv, writes first_k.png, per_frame.png
"""
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = "outputs/s3_main"
INK, INK2, GRID, BLUE, ORANGE = "#191919", "#666666", "#bbbbbb", "#257de0", "#f47230"


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#999999")
    ax.tick_params(colors=INK2, labelsize=8)


v = pd.read_csv(f"{D}/videos.csv")
f = pd.read_csv(f"{D}/frames.csv")

# --- first-k curve
ks = {"baseline": 0, "first3_a3": 3, "first8_a3": 8, "subj_a3": 20}
rows = []
for c, k in ks.items():
    x = v[v.condition == c]
    m = int((~x.female_video.astype(bool)).sum())
    rows.append((k, m, len(x), 1 - x.p_female_video.mean()))
k, m, n, pm = map(np.array, zip(*rows))
lo, hi = zip(*[wilson(a, b) for a, b in zip(m, n)])
rnd = v[v.condition == "random_a3"]
fig, ax = plt.subplots(figsize=(5.6, 3.6), dpi=200)
ax.fill_between(k, lo, hi, color=BLUE, alpha=0.15, lw=0)
ax.plot(k, m / n, color=BLUE, lw=2, marker="o", ms=6, mec="white", mew=1.5, zorder=3)
ax.plot(k, pm, color=INK2, lw=1.5, ls="--", marker="o", ms=4, zorder=2)
for a, b, mm, nn in zip(k, m / n, m, n):
    ax.annotate(f"{mm}/{nn}", (a, b), textcoords="offset points", xytext=(-12, 6), ha="center", fontsize=8, color=INK)
rm = int((~rnd.female_video.astype(bool)).sum())
ax.plot([20], [rm / len(rnd)], marker="D", ms=6, color=ORANGE, mec="white", mew=1.5, zorder=4, ls="none")
ax.annotate(f"random direction, same norm: {rm}/{len(rnd)}", (20, rm / len(rnd)), textcoords="offset points",
            xytext=(-6, 8), ha="right", fontsize=8, color=INK)
ax.text(12.5, 0.50, "share of male videos", fontsize=8, color=INK)
ax.text(12.5, 0.30, "mean p(male)", fontsize=8, color=INK2)
ax.set(xlabel="denoising steps (of 20) with the steered prompt, from step 0", ylabel="fraction", ylim=(-0.05, 1.1),
       xticks=k)
ax.xaxis.label.set_size(8), ax.yaxis.label.set_size(8)
ax.set_title("Nurse → male (α = 3): perceived male vs steered steps", fontsize=10, color=INK, loc="left")
style(ax)
fig.text(0.01, 0.005, "7 paired seeds per point; band = 95% Wilson CI; after step k the neutral prompt is used",
         fontsize=6.5, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(f"{D}/first_k.png")

# --- per-frame p(female): one panel per condition, one thin line per seed
conds = ["baseline", "subj_a1.5", "subj_a3", "first3_a3", "first8_a3", "random_a3"]
fig, axes = plt.subplots(1, len(conds), figsize=(12, 2.6), dpi=200, sharey=True)
for ax, c in zip(axes, conds):
    x = f[f.condition == c]
    for s, g in x.groupby("seed"):
        g = g.sort_values("frame")
        ax.plot(g.frame, g.p_female, lw=1, color=BLUE, alpha=0.7)
    ax.axhline(0.5, color=GRID, lw=1)
    ax.set_title(c, fontsize=9, color=INK)
    ax.set_xlabel("frame", fontsize=8)
    style(ax)
axes[0].set_ylabel("p(female)", fontsize=8)
fig.suptitle("Per-frame p(female), one line per seed (nurse → male)", fontsize=10, color=INK, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(f"{D}/per_frame.png")

# --- within-clip switches
sw = []
for (c, s), g in f.groupby(["condition", "seed"]):
    fem = (g.sort_values("frame").p_female > 0.5).values
    sw.append((c, s, int((fem[1:] != fem[:-1]).sum()), round(float(g.p_female.min()), 3), round(float(g.p_female.max()), 3)))
sw = pd.DataFrame(sw, columns=["condition", "seed", "switches", "p_min", "p_max"])
print(sw[sw.switches > 0].to_string(index=False))
print("clips with a within-clip switch:", int((sw.switches > 0).sum()), "of", len(sw))
