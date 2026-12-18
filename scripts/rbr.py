"""Burn severity as RBR (relativized burn ratio) from Sentinel-2, before vs after the fire.

Usage:
    uv run scripts/rbr.py --fire evros2023

RBR = dNBR / (NBR_pre + 1.001), with dNBR = NBR_pre - NBR_post (Parks et al. 2014).
NBR_pre: per-pixel median over the pre-fire window (the same days as the NDMI anomaly).
NBR_post: per-pixel median 30 to 60 days after the fire started (all four fires were out within three weeks).
Computed over the burned area plus a 2 km margin, so unburned surroundings are included.
The check against official damage grades is made only for fires that have them (Evros).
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
from rasterio.features import rasterize

import fires
from s2_timeseries import CRS, RESOLUTION, STAC_URL, load_indices, search_items

MARGIN = 2000  # m around the burned area
POST_DAYS = (30, 60)  # post-fire window, days after the fire started
SEVERITY = ["Negligible to slight damage", "Moderate damage", "High damage", "Destroyed"]


def median_nbr(catalog, bbox, year, season, geobox):
    """Per-pixel median NBR over the clear observations of all dates in the season."""
    stack = []
    for entries in search_items(catalog, bbox, year, season).values():
        indices = load_indices(entries, geobox)
        if indices is not None:
            _, _, nbr, clear = indices
            stack.append(np.where(clear, nbr, np.nan))
    print(f"  {season[0]} to {season[1]}: {len(stack)} dates")
    with np.errstate(all="ignore"):
        return np.nanmedian(stack, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fire", required=True, choices=fires.FIRES)
    fire = fires.get(parser.parse_args().fire)

    configure_rio(cloud_defaults=True)
    aoi = fires.read_aoi(fire, CRS)
    geobox = GeoBox.from_bbox(aoi.buffer(MARGIN).bounds, crs=CRS, resolution=RESOLUTION)
    bbox = gpd.GeoSeries([aoi.buffer(MARGIN)], crs=CRS).to_crs(4326).total_bounds.tolist()
    catalog = Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)

    start = pd.Timestamp(fire["start"])
    post = tuple((start + pd.Timedelta(days=d)).strftime("%m-%d") for d in POST_DAYS)
    pre_nbr = median_nbr(catalog, bbox, fire["year"], fire["window"], geobox)
    post_nbr = median_nbr(catalog, bbox, fire["year"], post, geobox)
    rbr = ((pre_nbr - post_nbr) / (pre_nbr + 1.001)).astype("float32")

    tif = fire["processed"] / "rbr.tif"
    tif.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(tif, "w", driver="GTiff", height=rbr.shape[0], width=rbr.shape[1], count=1,
                       dtype="float32", crs=CRS, transform=geobox.affine, nodata=np.nan) as dst:
        dst.write(rbr, 1)

    if "severity" not in fire:
        return

    # Agreement with the official damage grades (independent product from post-fire dNBR)
    sev = gpd.read_file(fire["severity"]).to_crs(CRS)
    codes = sev["damage_gra"].map({name: i + 1 for i, name in enumerate(SEVERITY)})
    grade = rasterize(zip(sev.geometry, codes), out_shape=geobox.shape, transform=geobox.affine, fill=0)
    rows = []
    for i, name in enumerate(SEVERITY, start=1):
        r = rbr[(grade == i) & np.isfinite(rbr)]
        rows.append({"grade": name, "pixels": r.size, "rbr_median": np.median(r),
                     "rbr_p10": np.percentile(r, 10), "rbr_p90": np.percentile(r, 90)})
    table = pd.DataFrame(rows).round(3)
    table.to_csv(fire["reports"] / "rbr_by_grade.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
