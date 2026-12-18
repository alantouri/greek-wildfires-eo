"""Pre- and post-fire Sentinel-2 reflectance composites: the input of the U-Net.

Usage:
    uv run scripts/s2_composite.py --fire evros2023

Per-pixel median reflectance of BANDS over the same pre- and post-fire windows and the same grid
as rbr.py. Output: one 8-band GeoTIFF (pre B04, B8A, B11, B12, then post).
"""

import argparse

import geopandas as gpd
import numpy as np
import pandas as pd
import planetary_computer
import rasterio
from odc.geo.geobox import GeoBox
from odc.stac import configure_rio
from pystac_client import Client

import fires
from rbr import MARGIN, POST_DAYS
from s2_timeseries import BANDS, CRS, RESOLUTION, STAC_URL, load_reflectance, search_items


def median_reflectance(catalog, bbox, year, season, geobox):
    """Per-band median over the clear observations of all dates in the season."""
    stack = []
    for entries in search_items(catalog, bbox, year, season).values():
        loaded = load_reflectance(entries, geobox)
        if loaded is not None:
            bands, clear = loaded
            stack.append(np.where(clear, bands, np.nan))
    print(f"  {season[0]} to {season[1]}: {len(stack)} dates")
    with np.errstate(all="ignore"):
        return np.nanmedian(stack, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fire", required=True, choices=fires.FIRES)
    fire = fires.get(parser.parse_args().fire)

    configure_rio(cloud_defaults=True)
    area = fires.read_aoi(fire, CRS).buffer(MARGIN)
    geobox = GeoBox.from_bbox(area.bounds, crs=CRS, resolution=RESOLUTION)
    bbox = gpd.GeoSeries([area], crs=CRS).to_crs(4326).total_bounds.tolist()
    catalog = Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)

    start = pd.Timestamp(fire["start"])
    post = tuple((start + pd.Timedelta(days=d)).strftime("%m-%d") for d in POST_DAYS)
    pre = median_reflectance(catalog, bbox, fire["year"], fire["window"], geobox)
    after = median_reflectance(catalog, bbox, fire["year"], post, geobox)
    stack = np.concatenate([pre, after]).astype("float32")

    tif = fire["processed"] / "s2_prepost.tif"
    with rasterio.open(tif, "w", driver="GTiff", height=stack.shape[1], width=stack.shape[2], count=len(stack),
                       dtype="float32", crs=CRS, transform=geobox.affine, nodata=np.nan, compress="deflate") as dst:
        dst.write(stack)
        dst.descriptions = tuple(f"{when}_{b}" for when in ("pre", "post") for b in BANDS)


if __name__ == "__main__":
    main()
