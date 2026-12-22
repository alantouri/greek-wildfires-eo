"""Daily Fire Weather Index (FWI) around a fire, from the CEMS fire danger reanalysis (EWDS).

Usage:
    uv run scripts/fwi.py --fire evros2023

Needs the same ECMWF key as era5_land.py (~/.cdsapirc) and the dataset licence accepted on
https://ewds.climate.copernicus.eu/datasets/cems-fire-historical-v1. FWI is given for local noon
on a 0.25 degree grid. Kept from the start of the pre-fire window to FIRE_DAYS after the fire started.
"""

import argparse
from pathlib import Path

import cdsapi
import pandas as pd
import xarray as xr

import fires

EWDS_URL = "https://ewds.climate.copernicus.eu/api"
BUFFER = 0.5 
FIRE_DAYS = 21


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fire", required=True, choices=fires.FIRES)
    fire = fires.get(parser.parse_args().fire)

    start = pd.Timestamp(fire["start"])
    first = pd.Timestamp(f"{fire['year']}-{fire['window'][0]}")
    last = start + pd.Timedelta(days=FIRE_DAYS)
    w, s, e, n = fires.read_aoi(fire, 4326).bounds
    area = [round(v, 2) for v in (n + BUFFER, w - BUFFER, s - BUFFER, e + BUFFER)]  # N, W, S, E

    raw = Path("data/raw/fwi") / f"{fire['name']}.nc"
    raw.parent.mkdir(parents=True, exist_ok=True)
    if not raw.exists():
        cdsapi.Client(url=EWDS_URL).retrieve("cems-fire-historical-v1", {
            "product_type": "reanalysis",
            "variable": "fire_weather_index",
            "dataset_type": "consolidated_dataset",
            "system_version": "4_1",
            "year": str(fire["year"]),
            "month": [f"{m:02d}" for m in range(first.month, last.month + 1)],
            "day": [f"{d:02d}" for d in range(1, 32)],
            "grid": "0.25/0.25",
            "area": area,
            "data_format": "netcdf",
        }, str(raw))

    ds = xr.open_dataset(raw)
    tname = "valid_time" if "valid_time" in ds.dims else "time"
    fwi = ds[list(ds.data_vars)[0]].rename({tname: "time"}).sel(time=slice(first, last)).rename("fwi")
    out = fire["processed"] / "fwi.nc"
    fwi.to_netcdf(out)

    daily = fwi.mean(dim=["latitude", "longitude"]).to_series()
    print(f"{fwi.sizes['latitude']} x {fwi.sizes['longitude']} cells, {len(daily)} days -> {out}")
    print(f"Mean FWI over the area: fire start {daily[start]:.1f}, "
          f"max in the next {FIRE_DAYS} days {daily[start:last].max():.1f}")


if __name__ == "__main__":
    main()
