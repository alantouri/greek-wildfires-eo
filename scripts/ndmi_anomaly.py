"""Pre-fire NDMI anomaly map (fire year vs the baseline years) and its relation to burn severity.

Usage:
    uv run scripts/ndmi_anomaly.py --fire evros2023

For each year, the per-pixel median NDMI over the full-coverage dates of the pre-fire window
(taken from s2_timeseries.csv). Anomaly = fire year minus the mean of the other years.
Pixels that burned between two of these windows (NBR drop) are left out, because their
baseline is not comparable. The severity table is made only for fires with a damage-grade product.
"""

import argparse

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import planetary_computer
import rasterio
from odc.geo.geobox import GeoBox
from odc.stac import configure_rio
from pystac_client import Client
from rasterio.features import geometry_mask, rasterize

import fires
from style import INK, fire_label

from s2_timeseries import CRS, RESOLUTION, STAC_URL, load_indices, search_items

NBR_DROP = 0.27  # dNBR lower bound of moderate-low severity (Key & Benson 2006)
SEVERITY = ["Negligible to slight damage", "Moderate damage", "High damage", "Destroyed"]


def composite_dates(fire):
    """Full-coverage dates in the window, grouped by year (same selection as plot_prefire.py).

    The year before the baseline is added only to detect fires that burned just before it."""
    years = [fire["years"][0] - 1] + fire["years"]
    df = pd.read_csv(fire["processed"] / "s2_timeseries.csv", parse_dates=["date"])
    md = df["date"].dt.strftime("%m-%d")
    w = fire["window"]
    df = df[(df["valid_fraction"] >= fires.MIN_CLEAR) & (md >= w[0]) & (md <= w[1])
            & df["date"].dt.year.isin(years)]
    return df.groupby(df["date"].dt.year)["date"].apply(lambda s: set(s.dt.date)).to_dict()


def composite(dates, items, geobox):
    """Per-pixel median NDMI and NBR over the clear observations of the given dates."""
    ndmi, nbr = [], []
    for d in sorted(dates):
        indices = load_indices(items[d], geobox) if d in items else None
        if indices is None:
            continue
        n, _, b, clear = indices
        ndmi.append(np.where(clear, n, np.nan))
        nbr.append(np.where(clear, b, np.nan))
    with np.errstate(all="ignore"):
        return np.nanmedian(ndmi, axis=0), np.nanmedian(nbr, axis=0), len(ndmi)


def plot_map(anomaly, bounds, aoi, fire, subtitle, path):
    """Brown = drier than usual, green = wetter."""
    x0, y0, x1, y1 = bounds
    fig, ax = plt.subplots(figsize=(8, 8 * (y1 - y0) / (x1 - x0) + 1.2))
    im = ax.imshow(anomaly, cmap="BrBG", vmin=-0.1, vmax=0.1, extent=(x0, x1, y0, y1), interpolation="none")
    gpd.GeoSeries([aoi]).boundary.plot(ax=ax, color=INK, lw=0.3)
    ax.plot([x0, x0 + 10_000], [y0, y0], color=INK, lw=2, solid_capstyle="butt")  # 10 km scale bar (UTM metres)
    ax.text(x0, y0 + 600, "10 km", va="bottom")
    ax.set_axis_off()
    ax.set_title(f"{fire_label(fire['name'])}: vegetation moisture before the fire", fontsize=12, pad=18)
    ax.text(0, 1.01, subtitle, transform=ax.transAxes, color="#6b6b6b")
    cbar = fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.45, pad=0.02, aspect=30, extend="both")
    cbar.outline.set_visible(False)
    cbar.set_label("NDMI anomaly", labelpad=2)
    cbar.ax.text(0, 1.3, "drier than usual", transform=cbar.ax.transAxes, ha="left", color="#8c510a")
    cbar.ax.text(1, 1.3, "wetter", transform=cbar.ax.transAxes, ha="right", color="#01665e")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fire", required=True, choices=fires.FIRES)
    fire = fires.get(parser.parse_args().fire)

    configure_rio(cloud_defaults=True)
    aoi = fires.read_aoi(fire, CRS)
    geobox = GeoBox.from_bbox(aoi.bounds, crs=CRS, resolution=RESOLUTION)
    aoi_mask = geometry_mask([aoi], out_shape=geobox.shape, transform=geobox.affine, invert=True)
    bbox = gpd.GeoSeries([aoi], crs=CRS).to_crs(4326).total_bounds.tolist()
    catalog = Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)

    medians, nbr = {}, {}
    for year, dates in sorted(composite_dates(fire).items()):
        items = search_items(catalog, bbox, year, fire["season"])
        medians[year], nbr[year], n = composite(dates, items, geobox)
        print(f"{year}: median of {n} dates")

    # Burned between two consecutive windows: large NBR drop from one year to the next
    years = sorted(nbr)
    with np.errstate(invalid="ignore"):
        burned = np.any([nbr[a] - nbr[b] > NBR_DROP for a, b in zip(years, years[1:])], axis=0)
    print(f"Left out as burned before the fire: {(burned & aoi_mask).sum() / aoi_mask.sum():.1%} of the area")

    medians = {y: m for y, m in medians.items() if y in fire["years"]}
    with np.errstate(all="ignore"):
        baseline = np.nanmean([m for y, m in medians.items() if y != fire["year"]], axis=0)
    anomaly = np.where(aoi_mask & ~burned, medians[fire["year"]] - baseline, np.nan).astype("float32")

    # GeoTIFF for QGIS / the web map
    tif = fire["processed"] / "ndmi_anomaly.tif"
    tif.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(tif, "w", driver="GTiff", height=anomaly.shape[0], width=anomaly.shape[1], count=1,
                       dtype="float32", crs=CRS, transform=geobox.affine, nodata=np.nan) as dst:
        dst.write(anomaly, 1)

    others = [y for y in medians if y != fire["year"]]
    w0, w1 = (pd.Timestamp(f"{fire['year']}-{d}") for d in fire["window"])
    subtitle = f"{w0.day} {w0:%b} to {w1.day} {w1:%b %Y}, compared with the same days in {others[0]}-{others[-1]}"
    plot_map(anomaly, geobox.boundingbox, aoi, fire, subtitle, fire["reports"] / "figures" / "ndmi_anomaly_map.png")

    if "severity" not in fire:
        return

    # Anomaly per damage grade (independent product, from post-fire dNBR)
    sev = gpd.read_file(fire["severity"]).to_crs(CRS)
    codes = sev["damage_gra"].map({name: i + 1 for i, name in enumerate(SEVERITY)})
    grade = rasterize(zip(sev.geometry, codes), out_shape=geobox.shape, transform=geobox.affine, fill=0)

    rows = []
    for i, name in enumerate(SEVERITY, start=1):
        a = anomaly[(grade == i) & np.isfinite(anomaly)]
        rows.append({"severity": name, "pixels": a.size, "mean_anomaly": a.mean(), "median_anomaly": np.median(a),
                     "share_drier": (a < 0).mean()})
    table = pd.DataFrame(rows).round(4)
    table.to_csv(fire["reports"] / "ndmi_anomaly_by_severity.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
