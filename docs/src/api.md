```@meta
CurrentModule = CropSystems
```

# Simulation & Data API

`CropSystems.jl` includes two lightweight runtime helpers (`src/weather.jl` and `src/simulate.jl`) for loading the shipped anonymized site/weather CSVs and running single-season simulations.

## Simulation Entry Points

```@docs
simulate
baseline
```

## Weather & Site Loading

```@docs
load_site
load_weather
seasonal_gdd
calc_vpd
solar_geometry
```
