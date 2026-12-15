# -*- coding: utf-8 -*-
"""Shared visual language for the five core main figures."""
import sys
from pathlib import Path

FIG_SCRIPTS = Path(__file__).resolve().parents[1]
if str(FIG_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(FIG_SCRIPTS))

import matplotlib as mpl
import matplotlib.pyplot as plt

from _style import PROJECT, set_style, FULLW, INK

CORE_DIR = PROJECT / "figures" / "core"

# muted premium palette
NAVY = "#14213D"
TEAL = "#1B7F79"
CORAL = "#C8553D"
GOLD = "#D9A441"
SAGE = "#7E9E6B"
PLUM = "#7B5EA7"
CREAM = "#F7F4EC"
MUTED = "#5F6B7A"
GRID = "#D7DDE4"

CLUSTER_COLORS = {
    "C01": "#1F4E79",
    "C02": "#D1495B",
    "C03": "#1B7F79",
    "C04": "#D4A017",
    "C05": "#5FA8D3",
    "C06": "#9C4F96",
    "C07": "#7F8C8D",
}
CLUSTER_ORDER = ["C01", "C02", "C03", "C04", "C05", "C06", "C07"]

MODEL_FAMILY_COLORS = {
    "seasonal": "#7F8C8D",
    "linear": "#1F4E79",
    "tree": "#1B7F79",
    "deep": "#7B5EA7",
    "transformer": "#D1495B",
    "pretrained": "#D9A441",
}

TRANSITION_COLORS = {
    "2025-10-01": "#14213D",
    "2025-12-01": "#1B7F79",
    "2026-02-01": "#D9A441",
    "2026-07-01": "#C8553D",
}


def set_core_style():
    set_style()
    mpl.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 9.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.2,
        "axes.edgecolor": "#2B2B2B",
        "axes.labelcolor": "#2B2B2B",
        "xtick.color": "#2B2B2B",
        "ytick.color": "#2B2B2B",
        "axes.linewidth": 0.75,
    })


def soft_grid(ax, axis="x", alpha=0.28):
    ax.grid(axis=axis, color="#AEB7C2", lw=0.55, ls=(0, (3, 3)), alpha=alpha, zorder=0)
    ax.set_axisbelow(True)


def panel_label(ax, label, x=-0.14, y=1.06):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=11, fontweight="bold",
            va="top", ha="left", color=INK, zorder=10)


def save_core(fig, name):
    CORE_DIR.mkdir(parents=True, exist_ok=True)
    for ext in (".pdf", ".png"):
        fig.savefig(CORE_DIR / f"{name}{ext}", dpi=300, bbox_inches="tight",
                    facecolor="white")
    plt.close(fig)
    print(name, "ok")
