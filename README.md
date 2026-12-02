# CropSystems.jl

[![CI](https://github.com/mandar2812/CropSystems.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/mandar2812/CropSystems.jl/actions/workflows/CI.yml)
[![Docs](https://github.com/mandar2812/CropSystems.jl/actions/workflows/docs.yml/badge.svg)](https://mandar2812.github.io/CropSystems.jl/dev/)
[![License: MPL 2.0](https://img.shields.io/badge/License-MPL_2.0-brightgreen.svg)](https://opensource.org/licenses/MPL-2.0)

Mechanistic soybean and corn crop-soil ordinary differential equation (`ODESystem`) models in Julia, built with [ModelingToolkit.jl](https://github.com/SciML/ModelingToolkit.jl).

`CropSystems.jl` provides:
- **Composable crop-soil subsystems** for phenology, 5-point Gaussian sunlit/shaded canopy assimilation, maintenance respiration, biomass partitioning, two-layer soil water and nitrogen balance, FAO-56 Penman–Monteith evapotranspiration, water stress, and plant nitrogen dynamics (including rhizobial nitrogen fixation for soybean and DVS-triggered fertilizer pulses for corn).
- **Pre-compiled model instances** for soybean (`soysys`) and corn (`cornsys`) where every state, observed variable, and parameter carries a prose description at its declaration site.
- **Anonymized Midwest weather and soil datasets** (`site_A` coarse sandy soil and `site_B` silty clay loam, with 2024 daily NASA POWER meteorology) and a fast `simulate` entry point.
- **An interactive Pluto.jl notebook** (`notebooks/crop_model_explorer.jl`) with sliders for planting date, temperature, rainfall, radiation, atmospheric $\text{CO}_2$, and physiological traits (`Amax`, `SLA0`, `k_sen_max`, `VPD_crit`).

> **Note on default parameters:** This package ships literature-plausible `@parameters` declaration defaults and structural crop overrides (`PMAP`), not a regional calibration. Absolute yield values are illustrative; the informative signal is the directional and dynamical response when weather, soil, management, or physiological traits change.

## Architecture

```
PhenologySystemSoybean / ──► DVS, DayLength
PhenologySystemCorn          (soybean photoperiod-sensitive; corn day-neutral)
                     │
AssimilationSystem ◄─┤ (DVS, WSTF, NSTF)
    │ A_gross        │
    ▼                │
RespirationSystem ◄──┤ (DayLength)
    │ R_m            │
    ▼                │
BiomassSystem / ─────┤ (DVS, A_g, R_m, WSTF, NSTF, F_c)
BiomassSystemCorn    │
    │                │
    ├─► LAI ─────────┤
    ├─► Root_Depth ──┤
    ▼                ▼
SoilSystem     WaterStressSystem
    │                │
    ├─► N_uptake ────┤
    ├─► N_root ──────┤
    ▼                ▼
NitrogenSystem / ────┤ (W_lv, W_st, W_so, W_rt, Root_Depth, NPP, T_soil)
NitrogenSystemCorn   │   NitrogenSystem has N_fixation;
                     │   NitrogenSystemCorn does not.
```

## Installation

```julia
using Pkg
Pkg.add(url="https://github.com/mandar2812/CropSystems.jl")
```

Once registered in the Julia General registry:

```julia
using Pkg
Pkg.add("CropSystems")
```

## Quick Start

```julia
using CropSystems

# Run a single-season simulation on anonymized site_A (sandy) or site_B (silty clay loam)
res = simulate(:soybean, "site_A"; planting_doy=125)

# Perturb weather (+2 °C warming, 30% reduced rainfall) and physiological traits
res_dry = simulate(
    :soybean,
    "site_A";
    planting_doy=125,
    co2=450.0,
    weather_scale=(T=2.0, rain=0.7, rad=1.0),
    overrides=Dict(:Amax => 1.6, :VPD_crit => 1.8),
)

println("Baseline yield:  ", round(res.yield_bu_ac; digits=1), " bu/ac")
println("Perturbed yield: ", round(res_dry.yield_bu_ac; digits=1), " bu/ac")
```

## Running the Interactive Pluto Notebook

```bash
julia --project=notebooks -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=notebooks -e 'using Pluto; Pluto.run(notebook="notebooks/crop_model_explorer.jl")'
```

## Data Attribution & License

- **Code:** Mozilla Public License 2.0 (`LICENSE`).
- **Example Data:** Meteorological forcing from NASA POWER and soil properties derived from ISRIC SoilGrids 2.0 (CC BY 4.0); see [`data/DATA_LICENSES.md`](data/DATA_LICENSES.md) and [`data/README.md`](data/README.md).
