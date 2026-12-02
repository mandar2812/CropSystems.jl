# Example Site and Weather Data

This directory contains two anonymized site-years of daily weather and soil properties used by `CropSystems.simulate` and the interactive Pluto notebook (`notebooks/crop_model_explorer.jl`).

## Files

- `sites.csv` — Soil texture, organic matter, hydraulic properties (`fc`, `wp`, `sat`, `ksat`, `gw_depth`, `cap_max`), rounded latitude, and default planting/harvest day-of-year for two contrasting Midwest sites:
  - `site_A`: coarse sandy soil (`65.4%` sand, `14.6%` clay, `1.82%` organic matter, lower available water capacity) with lower growing-season rainfall (~427 mm between DOY 120 and 270).
  - `site_B`: silty clay loam (`18.3%` sand, `29.3%` clay, `3.14%` organic matter, higher available water capacity) with higher growing-season rainfall (~631 mm between DOY 120 and 270).
- `weather_site_A_2024.csv`, `weather_site_B_2024.csv` — 365 daily rows of 2024 meteorological forcing variables:
  - `DOY`: day of year (`1` to `365`)
  - `T2M`, `T2M_MIN`, `T2M_MAX`: daily mean, minimum, and maximum 2 m air temperature (°C)
  - `PRECTOTCORR`: corrected daily precipitation (mm/day)
  - `ALLSKY_SFC_SW_DWN`: all-sky surface shortwave downward irradiance (MJ/m²/day)
  - `ALLSKY_SFC_SW_DIFF`: all-sky surface diffuse shortwave irradiance (MJ/m²/day)
  - `RH2M`: 2 m relative humidity (%)
  - `WS2M`: 2 m wind speed (m/s)

## Anonymization Procedure

Administrative labels and precise coordinates were removed from the site records, and latitudes were rounded to the nearest whole degree (`42.0°N` and `43.0°N`, retained only for daylength and solar elevation calculations). Note that anonymization removes labels rather than making a meteorological series cryptographically unmatchable to a reanalysis grid cell; the purpose is to provide a self-contained physical example rather than a benchmark dataset for any particular region.
