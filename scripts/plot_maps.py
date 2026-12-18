"""Maps of the pre-fire NDMI anomaly and the burn severity (RBR), in the shared style.

Usage:
    uv run scripts/plot_maps.py --fire evros2023

Reads the GeoTIFFs written by ndmi_anomaly.py, rbr.py and slope.py (dem.tif, for the hillshade);
nothing is downloaded.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask

import fires
from rbr import POST_DAYS
from s2_timeseries import CRS
from style import DRY, DRYNESS, MOIST, SEVERITY, basemap, fire_label, map_figure


def read(path):
    """Band 1, its extent (x0, x1, y0, y1) and transform."""
    with rasterio.open(path) as src:
        b = src.bounds
        return src.read(1).astype("float32"), (b.left, b.right, b.bottom, b.top), src.transform


def days(a, b, year=True):
    """'8 Jun – 17 Jul 2023'"""
    return f"{a.day} {a:%b} – {b.day} {b:%b}" + (f" {b.year}" if year else "")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fire", required=True, choices=fires.FIRES)
    fire = fires.get(parser.parse_args().fire)
    out = fire["reports"] / "figures"

    dem, base_extent, dem_transform = read(fire["processed"] / "dem.tif")
    base = basemap(dem, dem_transform.a)
    aoi = fires.read_aoi(fire, CRS)
    ems = Path(fire["aoi"]).name.split("_")[0]
    source = f"Sentinel-2 L2A · Copernicus DEM GLO-30\nburned area: Copernicus EMS {ems}"
    name = fire_label(fire["name"])

    start = pd.Timestamp(fire["start"])
    w0, w1 = (pd.Timestamp(f"{fire['year']}-{d}") for d in fire["window"])
    p0, p1 = (start + pd.Timedelta(days=d) for d in POST_DAYS)
    base_years = f"{fire['years'][0]}–{fire['year'] - 1}"

    anomaly, extent, _ = read(fire["processed"] / "ndmi_anomaly.tif")
    map_figure(anomaly, extent, base, base_extent, aoi, DRYNESS, -0.08, 0.08, [-0.08, -0.04, 0, 0.04, 0.08],
               "NDMI anomaly", (("drier", DRY), ("wetter", MOIST)), f"{name}: pre-fire vegetation moisture anomaly",
               f"NDMI, {days(w0, w1)} minus the same days in {base_years} (medians)",
               source, out / "ndmi_anomaly_map.png")

    rbr, extent, transform = read(fire["processed"] / "rbr.tif")
    rbr[geometry_mask([aoi], rbr.shape, transform)] = np.nan  # burned area only
    map_figure(rbr, extent, base, base_extent, aoi, SEVERITY, 0, 0.5, [0, 0.1, 0.2, 0.3, 0.4, 0.5], "RBR",
               (("low", "#e89852"), ("high", "#743830")), f"{name}: burn severity",
               f"Sentinel-2 RBR, before {days(w0, w1, year=False)} vs after {days(p0, p1)}",
               source, out / "rbr_map.png")
    print(f"Maps saved in {out}")


if __name__ == "__main__":
    main()
