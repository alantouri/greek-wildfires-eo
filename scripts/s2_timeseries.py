"""Mean NDMI and NDVI per Sentinel-2 date over a burned area, from May to the day before the fire.

Usage:
    uv run scripts/s2_timeseries.py --fire evros2023 [--years 2023 2022]
"""

import argparse
from collections import defaultdict

import geopandas as gpd
import numpy as np
import pandas as pd
import planetary_computer
from odc.geo.geobox import GeoBox
from odc.stac import configure_rio, load
from pystac_client import Client
from rasterio.features import geometry_mask

import fires

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
CRS = "EPSG:32635"  # UTM 35N, native CRS of tiles 35TLF/35TMF
RESOLUTION = 20  # m, native resolution of B8A, B11 and B12
MAX_SCENE_CLOUD = 30  # %
MIN_VALID_FRACTION = 0.3
BANDS = ["B04", "B8A", "B11", "B12"]  # red, narrow NIR, SWIR1, SWIR2
SCL_KEEP = [4, 5]  # vegetation, not vegetated


def search_items(catalog, bbox, year, season):
    """Return {date: [(baseline, item), ...]}, keeping the newest baseline per date and tile."""
    items = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime=f"{year}-{season[0]}/{year}-{season[1]}",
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


def load_reflectance(entries, geobox):
    """Surface reflectance of BANDS and clear-pixel mask for one date, or None if tiles mix processing baselines."""
    baselines = {b >= 4.0 for b, _ in entries}
    if len(baselines) > 1:
        return None
    offset = 1000 if baselines.pop() else 0  # baseline >= 04.00 adds 1000 to DN

    ds = load([it for _, it in entries], bands=BANDS + ["SCL"], geobox=geobox, groupby="solar_day", pool=8).isel(time=0)
    bands = [(ds[b].values.astype("float32") - offset) / 10000 for b in BANDS]
    return bands, np.isin(ds["SCL"].values, SCL_KEEP)


def load_indices(entries, geobox):
    """NDMI, NDVI, NBR and clear-pixel mask for one date, or None if tiles mix processing baselines."""
    loaded = load_reflectance(entries, geobox)
    if loaded is None:
        return None
    (red, nir, swir1, swir2), clear = loaded
    with np.errstate(divide="ignore", invalid="ignore"):
        ndmi = (nir - swir1) / (nir + swir1)
        ndvi = (nir - red) / (nir + red)
        nbr = (nir - swir2) / (nir + swir2)
    return ndmi, ndvi, nbr, clear


def date_stats(date, entries, geobox, aoi_mask):
    indices = load_indices(entries, geobox)
    if indices is None:
        print(f"  {date}: mixed processing baselines, skipped")
        return None
    ndmi, ndvi, _, clear = indices

    valid = aoi_mask & clear
    frac = valid.sum() / aoi_mask.sum()
    if frac < MIN_VALID_FRACTION:
        print(f"  {date}: only {frac:.0%} of AOI clear, skipped")
        return None

    return {
        "date": pd.Timestamp(date),
        "valid_fraction": round(float(frac), 3),
        "ndmi_mean": float(np.nanmean(ndmi[valid])),
        "ndvi_mean": float(np.nanmean(ndvi[valid])),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fire", required=True, choices=fires.FIRES)
    parser.add_argument("--years", type=int, nargs="+")
    args = parser.parse_args()
    fire = fires.get(args.fire)

    configure_rio(cloud_defaults=True)  # GDAL settings for remote COGs

    out = fire["processed"] / "s2_timeseries.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(out, parse_dates=["date"])["date"].dt.date) if out.exists() else set()

    aoi = fires.read_aoi(fire, CRS)
    geobox = GeoBox.from_bbox(aoi.bounds, crs=CRS, resolution=RESOLUTION)
    aoi_mask = geometry_mask([aoi], out_shape=geobox.shape, transform=geobox.affine, invert=True)
    bbox = gpd.GeoSeries([aoi], crs=CRS).to_crs(4326).total_bounds.tolist()
    print(f"AOI: {aoi.area / 1e4:,.0f} ha")

    catalog = Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)
    for year in args.years or sorted(fire["years"], reverse=True):
        todo = {d: e for d, e in search_items(catalog, bbox, year, fire["season"]).items() if d not in done}
        print(f"{year}: {len(todo)} dates to process")
        for date, entries in todo.items():
            row = date_stats(date, entries, geobox, aoi_mask)
            if row:
                pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
                print(f"  {date}: NDMI {row['ndmi_mean']:.3f}, NDVI {row['ndvi_mean']:.3f}")


if __name__ == "__main__":
    main()
