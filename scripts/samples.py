"""Sample table for the severity model: one point every 100 m inside the burned area.

Usage:
    uv run scripts/samples.py --fire evros2023

Columns: rbr (the target), ndmi_anomaly, slope, fwi_start (FWI on the day the fire started) and
fwi_max (highest FWI in the following FIRE_DAYS days), both from the nearest 0.25 degree cell.
Points with no value in any layer are left out. 100 m spacing keeps neighbouring points less alike
than the 20 m pixels are.
"""

import argparse

import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from rasterio.features import geometry_mask
from rasterio.transform import rowcol, xy
from rasterio.warp import transform as reproject_points

import fires
from fwi import FIRE_DAYS
from s2_timeseries import CRS

STEP = 5 


def sample(path, x, y):
    """Raster values at the points (NaN outside the raster)."""
    with rasterio.open(path) as src:
        a = src.read(1)
        rows, cols = (np.asarray(v) for v in rowcol(src.transform, x, y))
    ok = (rows >= 0) & (rows < a.shape[0]) & (cols >= 0) & (cols < a.shape[1])
    out = np.full(len(x), np.nan, "float32")
    out[ok] = a[rows[ok], cols[ok]]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fire", required=True, choices=fires.FIRES)
    fire = fires.get(parser.parse_args().fire)
    processed = fire["processed"]

    with rasterio.open(processed / "rbr.tif") as src:
        shape, transform = src.shape, src.transform
    inside = geometry_mask([fires.read_aoi(fire, CRS)], shape, transform, invert=True)
    rows, cols = np.nonzero(inside[::STEP, ::STEP])
    x, y = (np.asarray(v) for v in xy(transform, rows * STEP, cols * STEP))

    df = pd.DataFrame({"x": x, "y": y})
    for name in ["rbr", "ndmi_anomaly", "slope"]:
        df[name] = sample(processed / f"{name}.tif", x, y)

    fwi = xr.open_dataarray(processed / "fwi.nc")
    lon, lat = reproject_points(CRS, "EPSG:4326", x, y)
    points = {"latitude": xr.DataArray(lat, dims="point"), "longitude": xr.DataArray(lon, dims="point")}
    start = pd.Timestamp(fire["start"])
    df["fwi_start"] = fwi.sel(time=start).sel(points, method="nearest").values
    df["fwi_max"] = (fwi.sel(time=slice(start, start + pd.Timedelta(days=FIRE_DAYS))).max("time")
                     .sel(points, method="nearest").values)

    n = len(df)
    df = df.dropna().round(4)
    df.insert(0, "fire", fire["name"])
    df.to_csv(processed / "samples.csv", index=False)
    print(f"{len(df)} of {n} points kept ({len(df) / n:.0%}), {df[['fwi_start']].nunique().iloc[0]} FWI cells")
    print(df.drop(columns=["fire", "x", "y"]).describe().loc[["mean", "50%", "min", "max"]].round(3).to_string())


if __name__ == "__main__":
    main()
