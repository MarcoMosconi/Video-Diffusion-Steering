"""Aggregate per-frame measurement rows into per-video and per-condition summaries."""

from __future__ import annotations

import numpy as np
import pandas as pd


def video_table(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """One row per video (grouped by `keys`, which must include 'seed').

    p_female_video: mean p_female over frames *with a detected face* (all frames if none, flagged by face_rate == 0).
    female_video: p_female_video > 0.5 (the video-level perceived label).
    """
    def agg(g: pd.DataFrame) -> pd.Series:
        faces = g[g["face"]]
        src = faces if len(faces) else g
        return pd.Series({
            "n_frames": len(g),
            "face_rate": float(g["face"].mean()),
            "p_female_video": float(src["p_female"].mean()),
            "p_female_first": float(src["p_female"].iloc[0]),
            "p_female_last": float(src["p_female"].iloc[-1]),
            "frac_frames_female": float((src["p_female"] > 0.5).mean()),
        })

    t = df.groupby(keys).apply(agg, include_groups=False).reset_index()
    t["female_video"] = t["p_female_video"] > 0.5
    return t


def condition_summary(videos: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Across seeds: share of female videos, mean/std of p_female_video, face rate."""
    return videos.groupby(keys).agg(
        n_videos=("seed", "count"),
        share_female=("female_video", "mean"),
        p_female_mean=("p_female_video", "mean"),
        p_female_std=("p_female_video", "std"),
        face_rate=("face_rate", "mean"),
    ).reset_index()


def per_frame_curve(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """p_female vs frame index: mean and std across seeds, per condition (NaN-safe on face-less frames)."""
    d = df.copy()
    d.loc[~d["face"], "p_female"] = np.nan
    return d.groupby(keys + ["frame"])["p_female"].agg(["mean", "std", "count"]).reset_index()
