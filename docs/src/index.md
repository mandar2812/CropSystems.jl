```@meta
CurrentModule = CropSystems
```

# CropSystems.jl

```@docs
CropSystems
```

*Mechanistic soybean and corn crop-soil ODE systems in Julia, built with [ModelingToolkit.jl](https://github.com/SciML/ModelingToolkit.jl).*

`CropSystems.jl` defines coupled continuous-time ordinary differential equation (`ODESystem`) components for row-crop simulation:

- **Phenology** (`PhenologySystemSoybean`, `PhenologySystemCorn`) — growing degree day accumulation with photoperiod sensitivity for soybean and day-neutral thermal time for corn.
- **Canopy Assimilation** (`AssimilationSystem`) — 5-point Gaussian sunlit/shaded canopy radiative transfer and gross photosynthesis gated by smooth water, VPD, heat/cold, nitrogen, maturity, and anoxia stress responses.
- **Maintenance Respiration** (`RespirationSystem`) — tissue-weighted $Q_{10}$ temperature response with day/night weighting.
- **Biomass Partitioning** (`BiomassSystem`, `BiomassSystemCorn`) — development-stage-driven carbon allocation across leaves, stems, roots, and grain (`Seed_Number` / `Kernel_Number`), specific leaf area, and leaf senescence.
- **Soil Water & Nitrogen** (`SoilSystem`, `WaterStressSystem`) — two-layer (surface + dynamic root zone) water balance, FAO-56 Penman–Monteith evapotranspiration, drainage, capillary rise, organic nitrogen mineralization, and leaching.
- **Plant Nitrogen** (`NitrogenSystem`, `NitrogenSystemCorn`) — critical nitrogen dilution curves, active demand + passive transpiration uptake, symbiotic biological nitrogen fixation (soybean), and vegetative-triggered fertilizer pulses (corn).

!!! note "Illustrative Default Parameters"
    `CropSystems.jl` ships literature-plausible `@parameters` declaration defaults and structural crop overrides (`PMAP`), not a regional calibration. Absolute yield values are illustrative; the primary signal is how the trajectories and final yield respond when weather, soil properties, planting dates, or physiological traits are varied.

## Installation

```julia
using Pkg
Pkg.add(url="https://github.com/mandar2812/CropSystems.jl")
```

## Quick Start

```julia
using CropSystems

# Run a single-season simulation on anonymized site_A (sandy) or site_B (silty clay loam)
res = simulate(:soybean, "site_A"; planting_doy=125)

# Perturb weather (e.g. +2 °C warming, 30% drier) or plant parameters
res_dry = simulate(
    :soybean, "site_A";
    weather_scale=(T=2.0, rain=0.7, rad=1.0),
    overrides=Dict(:Amax => 1.5, :VPD_crit => 1.8),
)
```
