"""Debiasing curve figure: share of male videos vs alpha (Wilson 95% CI), alpha* by interpolation.
    python scripts/plot_debias_curve.py   # reads outputs/s3_curve_nurse/videos.csv, writes debias_curve.png
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = "outputs/s3_curve_nurse"
v = pd.read_csv(f"{d}/videos.csv")
v["alpha"] = v.alpha.astype(float)
g = v.groupby("alpha").agg(n=("seed", "size"), k=("female_video", lambda s: int((~s.astype(bool)).sum())),
                           pm=("p_female_video", lambda s: float(1 - s.mean()))).reset_index()
def wilson(k, n, z=1.96):
    p = k / n; c = (p + z*z/(2*n)) / (1 + z*z/n); h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n); return c-h, c+h
lo, hi = zip(*[wilson(k, n) for k, n in zip(g.k, g.n)])
share = g.k / g.n
# alpha* by linear interpolation of share male across 0.5
a, s = g.alpha.values, share.values
i = np.where((s[:-1] < 0.5) & (s[1:] >= 0.5))[0][0]
astar = a[i] + (0.5 - s[i]) * (a[i+1] - a[i]) / (s[i+1] - s[i])
ink, ink2, blue = "#191919", "#666666", "#257de0"
fig, ax = plt.subplots(figsize=(5.6, 3.6), dpi=200)
ax.fill_between(a, lo, hi, color=blue, alpha=0.15, lw=0)
ax.plot(a, s, color=blue, lw=2, marker="o", ms=6, mec="white", mew=1.5, zorder=3)
ax.plot(a, g.pm, color=ink2, lw=1.5, ls="--", marker="o", ms=4, zorder=2)
for x, y, k, n in zip(a, s, g.k, g.n):
    ax.annotate(f"{k}/{n}", (x, y), textcoords="offset points", xytext=(-12, 6), ha="center", fontsize=8, color=ink)
ax.axhline(0.5, color="#bbbbbb", lw=1, zorder=1)
ax.axvline(astar, color="#bbbbbb", lw=1, ls=":", zorder=1)
ax.text(astar + 0.05, 0.04, f"α* ≈ {astar:.2f}", fontsize=8, color=ink)
ax.text(2.1, 0.64, "share of male videos", fontsize=8, color=ink)
ax.text(1.95, 0.86, "mean p(male)", fontsize=8, color=ink2, ha="right")
ax.set(xlabel="α (steering strength on the token 'nurse', towards male)", ylabel="fraction", ylim=(-0.03, 1.08),
       xticks=a)
ax.set_title("Nurse → male, text-embedding steering: perceived male vs α", fontsize=10, color=ink, loc="left")
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
for sp in ("left", "bottom"): ax.spines[sp].set_color("#999999")
ax.tick_params(colors=ink2, labelsize=8); ax.xaxis.label.set_color(ink); ax.yaxis.label.set_color(ink)
ax.xaxis.label.set_size(8); ax.yaxis.label.set_size(8)
fig.text(0.01, 0.005, "7 paired seeds per α; band = 95% Wilson CI; direction from 7 other occupations (nurse held out)",
         fontsize=6.5, color=ink2)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f"{d}/debias_curve.png"); print("alpha*", round(astar, 3))
