"""Mean NDMI and NDVI per Sentinel-2 date over a polygon (May to mid-August).

Usage:
    uv run scripts/s2_timeseries.py --aoi <polygon> [--exclude <polygon>] [--years 2023 2022]

Rows are appended to the CSV as they are computed; a re-run skips dates already saved.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import planetary_computer
from odc.geo.geobox import GeoBox
from odc.stac import configure_rio, load
from pystac_client import Client
from rasterio.features import geometry_mask

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
CRS = "EPSG:32635"  # UTM 35N, native CRS of tiles 35TLF/35TMF
RESOLUTION = 20  # m, native resolution of B8A and B11
YEARS = [2023, 2022, 2021, 2020]
SEASON = ("05-01", "08-18")  # fire started 19 Aug 2023
MAX_SCENE_CLOUD = 30  # %
MIN_VALID_FRACTION = 0.3
BANDS = ["B04", "B8A", "B11", "SCL"]
SCL_KEEP = [4, 5]  # vegetation, not vegetated


def read_aoi(aoi_path, exclude_path=None):
    aoi = gpd.read_file(aoi_path).to_crs(CRS).union_all()
    if exclude_path:
        aoi = aoi.difference(gpd.read_file(exclude_path).to_crs(CRS).union_all())
    return aoi


def search_items(catalog, bbox, year):
    """Return {date: [(baseline, item), ...]}, keeping the newest baseline per date and tile."""
    items = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime=f"{year}-{SEASON[0]}/{year}-{SEASON[1]}",
        query={"eo:cloud_cover": {"lt": MAX_SCENE_CLOUD}},
    ).item_collection()

    newest = {}
    for it in items:
        key = (it.datetime.date(), it.properties["s2:mgrs_tile"])
        baseline = float(it.properties.get("s2:processing_baseline", "0"))
        if key not in newest or baseline > newest[key][0]:
            newest[key] = (baseline, it)

    by_date = defaultdict(list)
    for (date, _), entry in newest.items():
        by_date[date].append(entry)
    return dict(sorted(by_date.items()))


def date_stats(date, entries, geobox, aoi_mask):
    baselines = {b >= 4.0 for b, _ in entries}
    if len(baselines) > 1:
        print(f"  {date}: mixed processing baselines, skipped")
        return None
    offset = 1000 if baselines.pop() else 0  # baseline >= 04.00 adds 1000 to DN

    ds = load([it for _, it in entries], bands=BANDS, geobox=geobox, groupby="solar_day", pool=8)
    ds = ds.isel(time=0)
    red, nir, swir = ((ds[b].values.astype("float32") - offset) / 10000 for b in ["B04", "B8A", "B11"])

    valid = aoi_mask & np.isin(ds["SCL"].values, SCL_KEEP)
    frac = valid.sum() / aoi_mask.sum()
    if frac < MIN_VALID_FRACTION:
        print(f"  {date}: only {frac:.0%} of AOI clear, skipped")
        return None

    with np.errstate(divide="ignore", invalid="ignore"):
        ndmi = (nir - swir) / (nir + swir)
        ndvi = (nir - red) / (nir + red)

    return {
        "date": pd.Timestamp(date),
        "tiles": "+".join(sorted(it.properties["s2:mgrs_tile"] for _, it in entries)),
        "valid_fraction": round(float(frac), 3),
        "ndmi_mean": float(np.nanmean(ndmi[valid])),
        "ndmi_median": float(np.nanmedian(ndmi[valid])),
        "ndvi_mean": float(np.nanmean(ndvi[valid])),
        "ndvi_median": float(np.nanmedian(ndvi[valid])),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--aoi", required=True)
    parser.add_argument("--exclude")
    parser.add_argument("--years", type=int, nargs="+", default=YEARS)
    parser.add_argument("--out", default="data/processed/s2_timeseries.csv")
    args = parser.parse_args()

    configure_rio(cloud_defaults=True)  # GDAL settings for remote COGs

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(out, parse_dates=["date"])["date"].dt.date) if out.exists() else set()

    aoi = read_aoi(args.aoi, args.exclude)
    geobox = GeoBox.from_bbox(aoi.bounds, crs=CRS, resolution=RESOLUTION)
    aoi_mask = geometry_mask([aoi], out_shape=geobox.shape, transform=geobox.affine, invert=True)
    bbox = gpd.GeoSeries([aoi], crs=CRS).to_crs(4326).total_bounds.tolist()
    print(f"AOI: {aoi.area / 1e4:,.0f} ha")

    catalog = Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)
    for year in args.years:
        todo = {d: e for d, e in search_items(catalog, bbox, year).items() if d not in done}
        print(f"{year}: {len(todo)} dates to process")
        for date, entries in todo.items():
            row = date_stats(date, entries, geobox, aoi_mask)
            if row:
                pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
                print(f"  {date}: NDMI {row['ndmi_mean']:.3f}, NDVI {row['ndvi_mean']:.3f}")


if __name__ == "__main__":
    main()
