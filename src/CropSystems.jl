"""
    CropSystems

Mechanistic crop-soil ODE system definitions and single-season simulation helpers for
soybean and corn, built with [ModelingToolkit.jl](https://github.com/SciML/ModelingToolkit.jl).

Defines coupled `ODESystem`s for phenology, canopy assimilation, maintenance respiration,
biomass partitioning, soil water and nitrogen dynamics, and water/nitrogen stress. Provides
pre-built compiled model instances for soybean (`soysys`) and corn (`cornsys`), anonymized
Midwest weather and soil datasets (`site_A` and `site_B`), and a single-season `simulate`
entry point.
"""
module CropSystems

using CSV
using DataInterpolations
using Dates
using IfElse
using ModelingToolkit
using OrdinaryDiffEqTsit5
using SymbolicIndexingInterface: parameter_index, variable_index, set_parameter!

export PhenologySystemSoybean,
    PhenologySystemCorn,
    AssimilationSystem,
    RespirationSystem,
    BiomassSystem,
    BiomassSystemCorn,
    SoilSystem,
    WaterStressSystem,
    NitrogenSystem,
    NitrogenSystemCorn,
    PlantSystem,
    soymodel,
    cornmodel,
    soysys,
    cornsys,
    U0,
    PMAP,
    CROP_SYSTEMS,
    CROP_T_BASE,
    CROP_T_CAP,
    YIELD_FACTORS,
    load_site,
    load_weather,
    seasonal_gdd,
    simulate,
    baseline

include("models.jl")
include("weather.jl")
include("simulate.jl")

end
