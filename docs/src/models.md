```@meta
CurrentModule = CropSystems
```

# Crop & Soil Systems

The `CropSystems` module defines mechanistic crop-soil systems as a collection of coupled `ODESystem`s built with [ModelingToolkit.jl](https://github.com/SciML/ModelingToolkit.jl).

## Architecture

Seven subsystems (with crop-specific variants of phenology, biomass, and nitrogen) compose into a crop-specific `PlantSystem`:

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

## ODE Subsystems

```@docs
PhenologySystemSoybean
PhenologySystemCorn
AssimilationSystem
RespirationSystem
BiomassSystem
BiomassSystemCorn
SoilSystem
WaterStressSystem
NitrogenSystem
NitrogenSystemCorn
PlantSystem
```

## Pre-built Compiled Instances & Constants

```@docs
soymodel
soysys
cornmodel
cornsys
U0
PMAP
CROP_SYSTEMS
CROP_T_BASE
CROP_T_CAP
YIELD_FACTORS
```

## Physiological & Soil Physics Helpers

```@docs
eval_itp
damped_response
damped_response_power
hill_damped_response
smooth_clamp
smooth_max
smooth_min
lat_to_mg_global
gdd_to_mg
fao56_pm_et0
aerodynamic_resistance
penman_monteith_etc
k_drain_func
alpha_rad_func
```
