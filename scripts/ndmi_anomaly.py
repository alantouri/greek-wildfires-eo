"""Pre-fire NDMI anomaly map (2023 vs 2020-2022) and its relation to burn severity.

Usage:
    uv run scripts/ndmi_anomaly.py --aoi <polygon> --exclude <polygon> --severity <EMSN166 GRA_dNBR geojson>

For each year, the per-pixel median NDMI over the full-coverage dates of 10 Jul - 18 Aug
(taken from s2_timeseries.csv) is computed. Anomaly = 2023 minus the mean of 2020-2022.
"""

import argparse
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import planetary_computer
import rasterio
from odc.geo.geobox import GeoBox
from odc.stac import configure_rio, load
from pystac_client import Client
from rasterio.features import geometry_mask, rasterize

from s2_timeseries import BANDS, CRS, RESOLUTION, SCL_KEEP, STAC_URL, read_aoi, search_items

S2_CSV = "data/processed/s2_timeseries.csv"
FULL_TILES = "35TLF+35TMF"
MIN_FULL_FRACTION = 0.85
WINDOW = ("07-10", "08-18")
BASE_YEARS = [2020, 2021, 2022]
FIRE_YEAR = 2023
SEVERITY = ["Negligible to slight damage", "Moderate damage", "High damage", "Destroyed"]


def composite_dates():
    """Full-coverage dates in the window, grouped by year (same selection as plot_prefire.py)."""
    df = pd.read_csv(S2_CSV, parse_dates=["date"])
    md = df["date"].dt.strftime("%m-%d")
    df = df[(df["tiles"] == FULL_TILES) & (df["valid_fraction"] >= MIN_FULL_FRACTION)
            & (md >= WINDOW[0]) & (md <= WINDOW[1])]
    return df.groupby(df["date"].dt.year)["date"].apply(lambda s: set(s.dt.date)).to_dict()


def ndmi(entries, geobox):
    """NDMI for one date, NaN where SCL is not vegetation/bare soil."""
    offset = 1000 if entries[0][0] >= 4.0 else 0
    ds = load([it for _, it in entries], bands=BANDS, geobox=geobox, groupby="solar_day", pool=8).isel(time=0)
    nir, swir = ((ds[b].values.astype("float32") - offset) / 10000 for b in ["B8A", "B11"])
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (nir - swir) / (nir + swir)
    out[~np.isin(ds["SCL"].values, SCL_KEEP)] = np.nan
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--aoi", required=True)
    parser.add_argument("--exclude")
    parser.add_argument("--severity", required=True)
    args = parser.parse_args()

    configure_rio(cloud_defaults=True)
    aoi = read_aoi(args.aoi, args.exclude)
    geobox = GeoBox.from_bbox(aoi.bounds, crs=CRS, resolution=RESOLUTION)
    aoi_mask = geometry_mask([aoi], out_shape=geobox.shape, transform=geobox.affine, invert=True)
    bbox = gpd.GeoSeries([aoi], crs=CRS).to_crs(4326).total_bounds.tolist()
    catalog = Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)

    medians = {}
    for year, dates in sorted(composite_dates().items()):
        items = search_items(catalog, bbox, year)
        stack = [ndmi(items[d], geobox) for d in sorted(dates) if d in items]
        with np.errstate(all="ignore"):
            medians[year] = np.nanmedian(stack, axis=0)
        print(f"{year}: median of {len(stack)} dates")

    with np.errstate(all="ignore"):
        baseline = np.nanmean([medians[y] for y in BASE_YEARS], axis=0)
    anomaly = np.where(aoi_mask, medians[FIRE_YEAR] - baseline, np.nan).astype("float32")

    # GeoTIFF for QGIS / the web map later
    tif = Path("data/processed/ndmi_anomaly_2023.tif")
    tif.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(tif, "w", driver="GTiff", height=anomaly.shape[0], width=anomaly.shape[1], count=1,
                       dtype="float32", crs=CRS, transform=geobox.affine, nodata=np.nan) as dst:
        dst.write(anomaly, 1)

    # Map: brown = drier than usual, green = wetter
    fig_dir = Path("reports/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    x0, y0, x1, y1 = geobox.boundingbox
    fig, ax = plt.subplots(figsize=(7, 7))
    im = ax.imshow(anomaly, cmap="BrBG", vmin=-0.1, vmax=0.1, extent=(x0, x1, y0, y1))
    gpd.GeoSeries([aoi], crs=CRS).boundary.plot(ax=ax, color="#333333", lw=0.5)
    ax.set_axis_off()
    ax.set_title("NDMI anomaly, 10 Jul - 18 Aug 2023 vs 2020-2022", fontsize=10, loc="left")
    fig.colorbar(im, ax=ax, shrink=0.6, label="NDMI difference")
    fig.tight_layout()
    fig.savefig(fig_dir / "ndmi_anomaly_map.png", dpi=200)
    plt.close(fig)

    # Anomaly per EMSN166 severity class (independent product, from post-fire dNBR)
    sev = gpd.read_file(args.severity).to_crs(CRS)
    codes = sev["damage_gra"].map({name: i + 1 for i, name in enumerate(SEVERITY)})
    grade = rasterize(zip(sev.geometry, codes), out_shape=geobox.shape, transform=geobox.affine, fill=0)

    rows = []
    for i, name in enumerate(SEVERITY, start=1):
        a = anomaly[(grade == i) & np.isfinite(anomaly)]
        rows.append({"severity": name, "pixels": a.size, "mean_anomaly": a.mean(), "median_anomaly": np.median(a),
                     "share_drier": (a < 0).mean()})
    table = pd.DataFrame(rows).round(4)
    table.to_csv("reports/ndmi_anomaly_by_severity.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
