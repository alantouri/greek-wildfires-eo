"""Shared figure style for maps and charts."""

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource, LinearSegmentedColormap

INK = "#1a1a1a"
MUTED = "#6b6b6b"
FIRE = "#b94a48"
DRY = "#9a3a0a"
MOIST = "#0d5a52"
NEUTRAL = "#f5f2ea"
DRYNESS = LinearSegmentedColormap.from_list("dryness", [DRY, "#e0874a", NEUTRAL, "#68ad9c", MOIST])
SEVERITY = LinearSegmentedColormap.from_list(
    "severity", ["#fdf3ab", "#f1c25a", "#e89852", "#e0704f", "#b94a48", "#743830"])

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
    "savefig.pad_inches": 0.05,
})


def fire_label(name):
    """evros2023 -> Evros 2023"""
    return f"{name[:-4].title()} {name[-4:]}"


def basemap(dem, res):
    """Light hillshade, sea in white."""
    z = np.nan_to_num(dem)
    hs = LightSource(azdeg=315, altdeg=40).hillshade(z, vert_exag=1.5, dx=res, dy=res)
    rgb = np.dstack([0.81 + 0.14 * hs] * 3)
    rgb[z <= 0.5] = 1.0
    return rgb


def map_figure(data, extent, base, base_extent, outline, cmap, vmin, vmax, ticks, label, ends, title, subtitle,
               source, path):
    """Square map over a hillshade with a thin outline, colour bar, scale bar and source below it.
    extent and base_extent: (x0, x1, y0, y1) in metres. ends: ((low word, colour), (high word, colour))."""
    x0, x1, y0, y1 = base_extent
    side = max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_axes([0.093, 0.11, 0.814, 0.814])
    ax.imshow(base, extent=base_extent, interpolation="bilinear")
    im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, extent=extent, interpolation="none")
    gpd.GeoSeries([outline]).boundary.plot(ax=ax, color=INK, lw=0.3, alpha=0.8)
    ax.set_xlim(cx - side / 2, cx + side / 2)
    ax.set_ylim(cy - side / 2, cy + side / 2)
    ax.set_axis_off()
    ax.annotate(subtitle, (0, 1), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points",
                va="bottom", color=MUTED)
    ax.annotate(title, (0, 1), xycoords="axes fraction", xytext=(0, 19), textcoords="offset points",
                va="bottom", fontsize=13, fontweight="bold")

    cax = fig.add_axes([0.093, 0.045, 0.36, 0.011])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=ticks, extend="both")
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, width=0.5, labelsize=7)
    (low, low_c), (high, high_c) = ends
    cb.ax.text(0, 1.8, low, transform=cb.ax.transAxes, fontsize=7.5, color=low_c)
    cb.ax.text(0.5, 1.8, label, transform=cb.ax.transAxes, fontsize=7.5, ha="center")
    cb.ax.text(1, 1.8, high, transform=cb.ax.transAxes, fontsize=7.5, ha="right", color=high_c)

    km = next(k for k in (50, 20, 10, 5, 2, 1) if k * 1000 <= side / 5)
    bar = 0.814 * km * 1000 / side 
    fig.add_artist(plt.Line2D([0.907 - bar, 0.907], [0.075, 0.075], color=INK, lw=1, solid_capstyle="butt"))
    fig.text(0.907 - bar - 0.008, 0.075, f"{km} km", ha="right", va="center", fontsize=7)
    fig.text(0.907, 0.022, source, ha="right", va="bottom", fontsize=5.8, color=MUTED, linespacing=1.4)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches=fig.bbox_inches) 
    plt.close(fig)
