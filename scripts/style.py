"""Shared figure style."""

import matplotlib.pyplot as plt

FIRE = "#c2410c" 
BASE = "#1a1a1a" 
WINDOW = "#fbeee4" 
INK = "#1a1a1a"

plt.rcParams.update({
    "font.size": 9,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 9,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def fire_label(name):
    """evros2023 -> Evros 2023"""
    return f"{name[:-4].title()} {name[-4:]}"
