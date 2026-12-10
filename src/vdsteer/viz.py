"""Figures: contact sheets, frame-cosine heatmaps, per-layer curves."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _font(size: int = 14):
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # older Pillow
        return ImageFont.load_default()


def contact_sheet(grid: list[list[np.ndarray]], row_labels: list[str], col_labels: list[str], path: str | Path,
                  thumb_w: int = 240) -> Path:
    """grid[r][c] = uint8 HWC image. Writes a labelled PNG."""
    from PIL import Image, ImageDraw

    h0, w0 = grid[0][0].shape[:2]
    th = round(h0 * thumb_w / w0)
    lw, lh = 150, 22
    sheet = Image.new("RGB", (lw + thumb_w * len(col_labels), lh + th * len(row_labels)), "white")
    d = ImageDraw.Draw(sheet)
    font = _font()
    for c, lab in enumerate(col_labels):
        d.text((lw + c * thumb_w + 4, 3), lab, fill="black", font=font)
    for r, lab in enumerate(row_labels):
        d.text((4, lh + r * th + th // 2 - 7), lab, fill="black", font=font)
        for c, im in enumerate(grid[r]):
            if im is not None:
                sheet.paste(Image.fromarray(im).resize((thumb_w, th)), (lw + c * thumb_w, lh + r * th))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return path


def heatmap(mat: np.ndarray, title: str, path: str | Path, xlabel: str = "latent frame",
            ylabel: str = "latent frame", vmin: float = -1, vmax: float = 1) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=vmin, vmax=vmax)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return Path(path)


def layer_curves(stats: dict, keys: list[str], path: str | Path, title: str = "") -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    layers = sorted(int(k) for k in stats)
    fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 3))
    for ax, k in zip(np.atleast_1d(axes), keys):
        ax.plot(layers, [stats[l][k] for l in layers], marker="o", ms=3)
        ax.set(xlabel="layer", title=k)
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return Path(path)


def alpha_curve(summ, path: str | Path, title: str = "") -> Path:
    """Attribute vs alpha (left) and quality proxies vs alpha (right), one line per layer band.
    Uses full-trajectory, non-random conditions; the baseline is drawn at alpha = 0 on every line."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base = summ[summ["condition"] == "baseline"]
    sweep = summ[(summ["condition"] != "baseline") & (~summ["random"].astype(bool)) & (summ["steps"].astype(str) == "all")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4))
    for band, g in sweep.groupby("layers"):
        g = g.sort_values("alpha")
        xs = [0.0] + g["alpha"].astype(float).tolist()
        for ax, col, style in [(a1, "p_female_mean", "-o"), (a2, "clip_text", "-o"), (a2, "temporal_cos", "--s")]:
            ys = ([float(base[col].iloc[0])] if len(base) else [np.nan]) + g[col].tolist()
            ax.plot(xs, ys, style, ms=4, label=f"layers {band}" + ("" if col != "temporal_cos" else " (temporal)"))
    for i, r in summ[summ["random"].astype(bool)].iterrows():
        a1.scatter([float(r["alpha"])], [r["p_female_mean"]], marker="x", color="k", zorder=5, label="random dir.")
    a1.set(xlabel="alpha (diff-of-means units)", ylabel="mean p(female)", ylim=(-0.05, 1.05), title="attribute")
    a2.set(xlabel="alpha", ylabel="CLIP cosine", title="quality proxies")
    for ax in (a1, a2):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return Path(path)
