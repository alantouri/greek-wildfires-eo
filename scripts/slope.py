"""Elevation and terrain slope from the Copernicus DEM (GLO-30).

slope.tif is on the same 20 m grid as rbr.py. dem.tif, used for the hillshade under the maps, covers
a square around the same area. Open sea has no DEM tiles and stays empty.

Usage:
    uv run scripts/slope.py --fire evros2023
"""

import argparse

import geopandas as gpd
import numpy as np
import planetary_computer
import rasterio
from odc.geo.geobox import GeoBox
from odc.stac import configure_rio, load
from pystac_client import Client
from rasterio.features import geometry_mask

import fires
from rbr import MARGIN
from s2_timeseries import CRS, RESOLUTION, STAC_URL


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fire", required=True, choices=fires.FIRES)
    fire = fires.get(parser.parse_args().fire)

    configure_rio(cloud_defaults=True)
    aoi = fires.read_aoi(fire, CRS)
    area = aoi.buffer(MARGIN)
    geobox = GeoBox.from_bbox(area.bounds, crs=CRS, resolution=RESOLUTION)
    catalog = Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)

    x0, y0, x1, y1 = area.bounds
    half = max(x1 - x0, y1 - y0) / 2
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    square = GeoBox.from_bbox((cx - half, cy - half, cx + half, cy + half), crs=CRS, resolution=RESOLUTION)
    bbox = gpd.GeoSeries([square.extent.geom], crs=CRS).to_crs(4326).total_bounds.tolist()
    items = catalog.search(collections=["cop-dem-glo-30"], bbox=bbox).item_collection()

    def load_dem(grid):
        return load(items, bands=["data"], geobox=grid, resampling="bilinear").isel(time=0)["data"].values

    dem = load_dem(geobox)
    dy, dx = np.gradient(dem.astype("float32"), RESOLUTION)
    slope = np.degrees(np.arctan(np.hypot(dx, dy))).astype("float32")
    inside = geometry_mask([aoi], out_shape=geobox.shape, transform=geobox.affine, invert=True)
    print(f"{len(items)} DEM tiles, median slope in the burned area {np.nanmedian(slope[inside]):.1f} degrees")

    for name, grid, array in [("slope", geobox, slope), ("dem", square, load_dem(square))]:
        with rasterio.open(fire["processed"] / f"{name}.tif", "w", driver="GTiff", height=array.shape[0],
                           width=array.shape[1], count=1, dtype="float32", crs=CRS, transform=grid.affine,
                           nodata=np.nan, compress="deflate") as dst:
            dst.write(array.astype("float32"), 1)


if __name__ == "__main__":
    main()
