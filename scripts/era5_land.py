"""Daily ERA5-Land weather and soil moisture over a burned area, from May to the day before the fire.

Usage:
    uv run scripts/era5_land.py --fire evros2023

Downloads two hours per day from the hourly dataset (needs a CDS key in ~/.cdsapirc):
12:00 UTC for temperature, dewpoint and soil water; 00:00 UTC for precipitation,
which ERA5-Land accumulates from 00:00, so the value at 00:00 of day D+1 is the total of day D.
"""

import argparse
import zipfile
from pathlib import Path

import cdsapi
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import xarray as xr

import fires

DAYS = [f"{d:02d}" for d in range(1, 32)]
BUFFER = 0.15  # degrees around the AOI
VARIABLES = ["2m_temperature", "2m_dewpoint_temperature", "volumetric_soil_water_layer_1",
             "volumetric_soil_water_layer_2", "total_precipitation"]


def read_aoi(aoi_path, exclude_path=None):
    aoi = gpd.read_file(aoi_path).to_crs(4326).union_all()
    if exclude_path:
        aoi = aoi.difference(gpd.read_file(exclude_path).to_crs(4326).union_all())
    return aoi


def download(client, raw_dir, year, months, area):
    target = raw_dir / f"hourly_{year}.download"
    if not target.exists():
        print(f"  requesting {year}")
        client.retrieve("reanalysis-era5-land", {
            "variable": VARIABLES,
            "year": str(year), "month": months, "day": DAYS,
            "time": ["00:00", "12:00"],
            "data_format": "netcdf",
            "download_format": "unarchived",
            "area": area,
        }, str(target))
    return target


def open_download(path):
    """The CDS returns either one netCDF or a ZIP of netCDFs."""
    if zipfile.is_zipfile(path):
        folder = path.with_suffix("")
        with zipfile.ZipFile(path) as z:
            z.extractall(folder)
        return xr.merge([xr.open_dataset(f) for f in sorted(folder.glob("*.nc"))], compat="override")
    return xr.open_dataset(path)


def area_mean(ds, aoi):
    """Mean over the grid cells whose centre lies inside the AOI (or within 0.05 deg if none)."""
    lon, lat = np.meshgrid(ds["longitude"].values, ds["latitude"].values)
    inside = shapely.contains_xy(aoi, lon, lat)
    if not inside.any():  # small fires: use the cells near the AOI
        inside = shapely.contains_xy(aoi.buffer(0.05), lon, lat)
    inside = xr.DataArray(inside, dims=("latitude", "longitude"))
    return ds.where(inside).mean(dim=["latitude", "longitude"]), int(inside.sum())


def saturation_vp(t_c):
    """Saturation vapour pressure in kPa (Tetens, FAO-56)."""
    return 0.6108 * np.exp(17.27 * t_c / (t_c + 237.3))


def summer_table(path, aoi):
    ds, n_cells = area_mean(open_download(path), aoi)
    tname = "valid_time" if "valid_time" in ds.dims else "time"
    df = ds.to_dataframe().reset_index().rename(columns={tname: "time"})

    noon = df[df["time"].dt.hour == 12]
    out = pd.DataFrame({"date": noon["time"].dt.normalize().values})
    out["t2m_12utc_c"] = noon["t2m"].values - 273.15
    out["d2m_12utc_c"] = noon["d2m"].values - 273.15
    out["vpd_12utc_kpa"] = saturation_vp(out["t2m_12utc_c"]) - saturation_vp(out["d2m_12utc_c"])
    out["swvl1"] = noon["swvl1"].values
    out["swvl2"] = noon["swvl2"].values

    midnight = df[df["time"].dt.hour == 0]
    rain = pd.Series(midnight["tp"].values * 1000,  # m -> mm
                     index=midnight["time"].dt.normalize() - pd.Timedelta(days=1))
    out["precip_mm"] = out["date"].map(rain)
    out["n_cells"] = n_cells
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fire", required=True, choices=fires.FIRES)
    args = parser.parse_args()
    fire = fires.get(args.fire)
    season = fire["season"]
    months = [f"{m:02d}" for m in range(int(season[0][:2]), int(season[1][:2]) + 1)]

    aoi = read_aoi(fire["aoi"], fire.get("exclude"))
    w, s, e, n = aoi.bounds
    area = [round(v, 2) for v in (n + BUFFER, w - BUFFER, s - BUFFER, e + BUFFER)]  # N, W, S, E

    raw_dir = Path("data/raw/era5land") / fire["name"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client()

    tables = []
    for year in fire["years"]:
        tab = summer_table(download(client, raw_dir, year, months, area), aoi)
        tab = tab[(tab["date"] >= f"{year}-{season[0]}") & (tab["date"] <= f"{year}-{season[1]}")]
        print(f"{year}: {len(tab)} days, {tab['n_cells'].iloc[0]} cells")
        tables.append(tab)

    out = fire["processed"] / "era5land_daily.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(tables).round(4).to_csv(out, index=False)


if __name__ == "__main__":
    main()
