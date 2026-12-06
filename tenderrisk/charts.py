"""Matplotlib chart builders shared by the Streamlit app."""
from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from . import benford as bf

matplotlib.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False,
                            "font.size": 10})
INK, BLUE, RED, GREY, GREEN = "#1f2a44", "#2b6cb0", "#b3362f", "#8a94a6", "#2f855a"


def benford_chart(result: dict):
    k = result["k"]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.bar(result["digits"], result["obs_share"] * 100, color=BLUE, width=0.8 if k == 1 else 0.9, label="Observed")
    ax.plot(result["digits"], result["exp_share"] * 100, color=RED, lw=1.8,
            marker="o" if k == 1 else None, ms=3, label="Benford expected")
    ax.set_xlabel("Leading digit" if k == 1 else "Leading two digits")
    ax.set_ylabel("% of tenders")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def risk_gauge(score: float, band: str):
    color = {"Low": GREEN, "Medium": "#c9a227", "High": RED}[band]
    fig, ax = plt.subplots(figsize=(4.6, 0.9))
    ax.barh([0], [100], color="#e7ebf1", height=0.55)
    ax.barh([0], [score], color=color, height=0.55)
    for cut in (80, 95):
        ax.axvline(cut, color="white", lw=1.5)
    ax.set_xlim(0, 100)
    ax.set_yticks([])
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


def score_hist(scores: np.ndarray, cuts=(80, 95)):
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.hist(scores, bins=40, color=BLUE)
    for cut, name in zip(cuts, ("Medium", "High")):
        ax.axvline(cut, color=RED, ls="--", lw=1)
        ax.text(cut + 0.5, ax.get_ylim()[1] * 0.9, name, color=RED, fontsize=8)
    ax.set_xlabel("Risk score (0-100)")
    ax.set_ylabel("Tenders")
    fig.tight_layout()
    return fig
