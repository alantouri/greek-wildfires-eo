# Greek wildfires from space

This repository studies large forest fires in Greece with satellite and reanalysis data,
before and after the fire: how vegetation water stress builds up in the weeks before ignition,
and how the burned area can be mapped afterwards, with attention to evaluation, uncertainty and interpretability.

## Aims

- Track pre-fire vegetation water stress with Sentinel-2, ERA5-Land and SMAP, and compare it across fires and years.
- Map burned areas in post-fire Sentinel-2 images with a deep-learning segmentation model (PyTorch).
- Quantify the uncertainty of the burned-area maps and explain what drives the model's predictions.
- Evaluate all results against independent data, such as the official Copernicus EMS fire outlines,
  including fires the model has not seen.
- Present the results on an interactive web map.

## Data

| Source | Use | Access |
|---|---|---|
| Copernicus EMS (e.g. EMSN166, EMSR605) | Official burned-area outlines and damage grades | [mapping.emergency.copernicus.eu](https://mapping.emergency.copernicus.eu/) |
| Sentinel-2 L2A | NDMI (canopy water), NDVI (greenness), 20 m | Microsoft Planetary Computer STAC |
| ERA5-Land | Temperature, dewpoint, soil moisture, rain, ~9 km | Copernicus Climate Data Store |

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and a free CDS account (API key in `~/.cdsapirc`).
Download EMSN166 and EMSR605 into `data/raw/`, then:

```
uv sync
uv run scripts/s2_timeseries.py --aoi <EMSN166 WildfireDEL geojson> --exclude <EMSR605 observedEventA json>
uv run scripts/era5_land.py     --aoi <same> --exclude <same>
uv run scripts/plot_prefire.py
uv run scripts/ndmi_anomaly.py  --aoi <same> --exclude <same> --severity <EMSN166 WildfireGRA_dNBR geojson>
```

## Results

### Evros 2023: before the fire

Was the vegetation already drier before the 2023 Evros (Dadia) wildfire, the largest fire recorded in the EU?
Summer 2023 is compared with 2020–2022 over the area that later burned: the EMSN166 outline minus the July 2022 fire
(EMSR605), 90,742 ha, from 1 May to 18 August, the day before ignition.

- **Sentinel-2:** clouds and shadows masked with the scene classification layer (SCL); NDMI and NDVI averaged over the area.
  Only dates covering the whole area are compared; on single-tile dates only the eastern part is visible
  and its NDMI is systematically lower.
- **ERA5-Land:** values at 12:00 UTC (15:00 local), averaged over the 13 cells inside the area;
  vapour pressure deficit (VPD) from temperature and dewpoint.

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

**Where was it drier, and did it burn more severely there?** Per pixel, the median NDMI of 10 July – 18 August 2023
minus the mean of the same composite for 2020–2022, compared with the EMSN166 damage grades (from post-fire dNBR).

![NDMI anomaly map](reports/figures/ndmi_anomaly_map.png)

| EMSN166 damage grade | Pixels (20 m) | Mean NDMI anomaly | Share of pixels drier than 2020–22 |
|---|---|---|---|
| Negligible to slight | 728,702 | -0.021 | 75% |
| Moderate | 553,616 | -0.015 | 71% |
| High | 871,257 | -0.016 | 72% |
| Destroyed | 114,651 | -0.011 | 72% |

- About three quarters of the area was drier than in 2020–2022, in every damage grade.
- Areas that burned more severely were **not** drier beforehand: the anomaly is similar across grades,
  and slightly larger where damage was lowest. Pre-fire canopy dryness alone does not explain burn severity here;
  fuel type, wind and fire behaviour, not analysed here, are likely to matter more.

**Limitations**

- Four summers only: 2023 is the lowest, not a statistically established anomaly.
- 3–6 comparable Sentinel-2 dates per year in the late-summer window.
- SCL cloud masking can miss thin clouds and smoke (e.g. 24 July 2022, during the nearby Dadia fire).
- ERA5-Land is ~9 km, much coarser than the vegetation signal.

Data: © European Union, Copernicus Emergency Management Service; Copernicus Sentinel-2 data;
ERA5-Land, Copernicus Climate Change Service (C3S).
