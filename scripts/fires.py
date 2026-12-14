"""Fire events and the settings shared by all scripts."""

from pathlib import Path

import geopandas as gpd
import pandas as pd

EMSN166 = "data/raw/emsn166/Geospatial_data/Geojson/AOI01/P07WFR/EMSN166_STD_AOI01_P07WFR_"

FIRES = {
    "evros2023": {
        "start": "2023-08-19",
        "aoi": EMSN166 + "WildfireDEL_v01.geojson",
        "exclude": "data/raw/emsr605/EMSR605_AOI01_GRA_PRODUCT_observedEventA_r1_v1.json",  # July 2022 fire
        "severity": EMSN166 + "WildfireGRA_dNBR_v01.geojson",
    },
    "rhodes2023": {
        "start": "2023-07-18",
        "aoi": "data/raw/emsr675/EMSR675_AOI01_GRA_PRODUCT_observedEventA_v1.json",
    },
    "evia2021": {
        "start": "2021-08-03",
        "aoi": "data/raw/emsr527/EMSR527_AOI01_GRA_PRODUCT_observedEventA_r2_v1.json",
    },
    "attica2024": {
        "start": "2024-08-11",
        "aoi": "data/raw/emsr746/EMSR746_AOI01_GRA_PRODUCT_observedEventA_v1.json",
        "exclude": "data/raw/emsr746/EMSR746_AOI01_GRA_PRODUCT_previousObservedEventA_v1.json",
    },
}

SEASON_START = "05-01"
BASELINE_START = 2019  # NDMI in 2017-2018 shows a step down in all fires
WINDOW_DAYS = 40  # last days before the fire, used for the comparison
MIN_CLEAR = 0.85  # Sentinel-2 dates compared across years must be at least this clear


def get(name):
    """Fire settings plus derived dates and output folders."""
    fire = dict(FIRES[name], name=name)
    start = pd.Timestamp(fire["start"])
    last = start - pd.Timedelta(days=1)
    fire["year"] = start.year
    fire["years"] = list(range(BASELINE_START, start.year + 1))
    fire["season"] = (SEASON_START, last.strftime("%m-%d"))
    fire["window"] = ((last - pd.Timedelta(days=WINDOW_DAYS - 1)).strftime("%m-%d"), last.strftime("%m-%d"))
    fire["processed"] = Path("data/processed") / name
    fire["reports"] = Path("reports") / name
    return fire


def read_aoi(fire, crs):
    """Burned area as one geometry, minus the exclusion area if any."""
    aoi = gpd.read_file(fire["aoi"]).to_crs(crs).union_all()
    if "exclude" in fire:
        aoi = aoi.difference(gpd.read_file(fire["exclude"]).to_crs(crs).union_all())
    return aoi
