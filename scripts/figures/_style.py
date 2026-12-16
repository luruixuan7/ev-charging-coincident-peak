# -*- coding: utf-8 -*-
"""Shared publication style for Energy Policy figures.

Consistent, colorblind-safe palette; Arial-like typography; vector PDF +
300-dpi PNG output. All figure scripts import set_style() and save_fig().
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parents[2]
FIGDIR = PROJECT / "figures"

# ---------------------------------------------------------------- palette --
# Cluster palette (Tol 'bright', colorblind-safe, print-friendly).
CLUSTER_COLORS = {
    "C01": "#4477AA",  # blue
    "C02": "#EE6677",  # red
    "C03": "#228833",  # green  (heterogeneous cluster, always highlighted)
    "C04": "#CCBB44",  # olive
    "C05": "#66CCEE",  # cyan
    "C06": "#AA3377",  # magenta
    "C07": "#BBBBBB",  # gray
}
CLUSTER_ORDER = ["C01", "C02", "C03", "C04", "C05", "C06", "C07"]

SEASON_COLORS = {
    "winter": "#5B8DB8",
    "spring": "#7FB069",
    "summer": "#D66A5B",
    "autumn": "#C9A24B",
}
SEASON_ORDER = ["winter", "spring", "summer", "autumn"]

MODEL_FAMILY_COLORS = {
    "seasonal": "#8A97A8",
    "linear": "#3E6B9C",
    "tree": "#4E9B8C",
    "deep": "#7B5EA7",
    "transformer": "#C0504D",
    "pretrained": "#C98A3D",
}

# Semantic colors.
RISK = "#B03A2E"        # underestimation / capacity risk
CALIB = "#1B7837"       # calibrated / controlled
REF = "#555555"         # reference lines
PRIMARY = "#3E6B9C"     # primary dataset
JIAXING = "#DD8452"     # external Jiaxing dataset
INK = "#222222"

TEXTW = 3.5   # single-column width (in)
FULLW = 7.2   # full text width (in)

# ---------------------------------------------------------------- helpers --
def set_style():
    mpl.rcParams.update({
        "font.family": ["Arial", "DejaVu Sans"],
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.7,
        "axes.edgecolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "dejavusans",
        "mathtext.default": "regular",
        "svg.fonttype": "none",
    })


def new_fig(w, h, nrows=1, ncols=1, **kwargs):
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(w, h),
        constrained_layout=kwargs.pop("constrained_layout", True), **kwargs)
    return fig, axes


def panel_label(ax, label, x=-0.16, y=1.06, size=10.5):
    """Bold lowercase panel tag in the upper-left outside corner."""
    ax.text(x, y, label, transform=ax.transAxes, fontsize=size,
            fontweight="bold", va="top", ha="left", color=INK)


def light_grid(ax, axis="y", alpha=0.22, zorder=0):
    ax.grid(axis=axis, color="#9AA3AE", lw=0.6, ls=(0, (3, 3)), alpha=alpha, zorder=zorder)
    ax.set_axisbelow(True)


def vline(ax, x, color=REF, ls=(0, (4, 3)), lw=0.9, label=None, zorder=3):
    ax.axvline(x, color=color, ls=ls, lw=lw, zorder=zorder)
    if label:
        ax.text(x, 1.015, label, transform=ax.get_xaxis_transform(),
                color=color, fontsize=7.5, ha="center", va="bottom")


def save_fig(fig, name, close=True):
    FIGDIR.mkdir(exist_ok=True)
    for ext in (".pdf", ".png"):
        fig.savefig(FIGDIR / (name + ext), dpi=300, bbox_inches="tight",
                    facecolor="white")
    if close:
        plt.close(fig)


def check_text_fit(fig, pairs, tol=1.0):
    """Print overflow warnings for (patch, text) pairs after a draw.

    Used by the hand-laid-out diagram figures to verify that every label
    stays inside its intended rounded box.
    """
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    problems = 0
    printed_debug = False
    for i, (patch, text) in enumerate(pairs):
        pb = patch.get_window_extent(ren)
        tb = text.get_window_extent(ren)
        dx = max(tb.x1 - pb.x1, 0.0) + max(pb.x0 - tb.x0, 0.0)
        dy = max(tb.y1 - pb.y1, 0.0) + max(pb.y0 - tb.y0, 0.0)
        if dx < -tol or dy < -tol:
            problems += 1
            if not printed_debug:
                print(f"  debug pair {i}: patch=({pb.x0:.0f},{pb.y0:.0f})-({pb.x1:.0f},{pb.y1:.0f})"
                      f" text=({tb.x0:.0f},{tb.y0:.0f})-({tb.x1:.0f},{tb.y1:.0f})")
                printed_debug = True
            print(f"  [OVERFLOW] pair {i}: {ascii(text.get_text()[:30])} "
                  f"dx={dx:.0f}pt dy={dy:.0f}pt")
    if not problems:
        print("  text-fit check: all labels inside their boxes")
    return problems
