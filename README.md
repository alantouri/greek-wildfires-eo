# Greek wildfires from space: before the 2023 Evros fire

Was the vegetation already drier before the 2023 Evros (Dadia) wildfire, the largest fire recorded in the EU?
This first part compares summer 2023 with 2020–2022 over the area that later burned, using
Sentinel-2 (canopy water and greenness) and ERA5-Land (weather and soil moisture).

## Data

| Source | Use | Access |
|---|---|---|
| Copernicus EMS **EMSN166** | Burned-area outline of the 2023 fire (study area) | [mapping.emergency.copernicus.eu](https://mapping.emergency.copernicus.eu/activations/EMSN166/) |
| Copernicus EMS **EMSR605** | July 2022 fire, removed from the study area | [mapping.emergency.copernicus.eu](https://mapping.emergency.copernicus.eu/activations/EMSR605/) |
| Sentinel-2 L2A | NDMI (canopy water), NDVI (greenness), 20 m | Microsoft Planetary Computer STAC |
| ERA5-Land | Temperature, dewpoint, soil moisture, rain, ~9 km | Copernicus Climate Data Store |

Study area: 90,742 ha (EMSN166 outline minus the 2022 burn). Period: 1 May – 18 August, the day before ignition.

## Method

- **Sentinel-2:** for each date, mask clouds and shadows with the scene classification layer (SCL),
  then average NDMI and NDVI over the study area. Only dates that cover the whole area are compared;
  on single-tile dates only the eastern part is visible and its NDMI is systematically lower.
- **ERA5-Land:** values at 12:00 UTC (15:00 local), averaged over the 13 cells inside the area.
  Vapour pressure deficit (VPD) is computed from temperature and dewpoint.

## Results

![NDMI and NDVI](reports/figures/prefire_ndmi_ndvi.png)
![ERA5-Land](reports/figures/prefire_era5.png)

Means for 10 July – 18 August ([prefire_summary.csv](reports/prefire_summary.csv)):

| Year | S2 dates | NDMI | NDVI | VPD (kPa) | Rain since 1 May (mm) |
|---|---|---|---|---|---|
| 2020 | 6 | 0.203 | 0.679 | 3.19 | 147 |
| 2021 | 6 | 0.207 | 0.684 | 3.31 | 181 |
| 2022 | 3 | 0.198 | 0.664 | 3.09 | 116 |
| 2023 | 5 | **0.184** | 0.673 | 3.13 | 135 |

- From mid-July, canopy water (NDMI) in 2023 was the lowest of the four summers on every comparable date.
  Greenness (NDVI) was not different.
- The NDMI drop in 2023 coincides with the July heatwave (VPD mostly above 3.5 kPa from 12 to 23 July).
- Overall, the 2023 weather was not more extreme than 2020–2022: VPD, soil moisture and rain are within the range
  of the other years, and 2021 had a longer heatwave with higher NDMI. Weather alone does not explain the difference.

## Limitations

- Four summers only: 2023 is the lowest, not a statistically established anomaly.
- 3–6 comparable Sentinel-2 dates per year in the late-summer window.
- SCL cloud masking can miss thin clouds and smoke (e.g. 24 July 2022, during the nearby Dadia fire).
- ERA5-Land is ~9 km, much coarser than the vegetation signal.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and a free CDS account (API key in `~/.cdsapirc`).
Download EMSN166 and EMSR605 into `data/raw/`, then:

```
uv sync
uv run scripts/s2_timeseries.py --aoi <EMSN166 WildfireDEL geojson> --exclude <EMSR605 observedEventA json>
uv run scripts/era5_land.py     --aoi <same> --exclude <same>
uv run scripts/plot_prefire.py
```

Data: © European Union, Copernicus Emergency Management Service; Copernicus Sentinel-2 data;
ERA5-Land, Copernicus Climate Change Service (C3S).
