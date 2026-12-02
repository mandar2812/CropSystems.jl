# Interactive Pluto Notebook

The repository includes an interactive [Pluto.jl](https://plutojl.org/) notebook at `notebooks/crop_model_explorer.jl` that lets you vary crop, soil site, planting date, seasonal weather perturbations, atmospheric $\text{CO}_2$, and physiological traits and inspect the resulting trajectories against the unperturbed site baseline.

## Running the Notebook

From the root of a `CropSystems.jl` clone:

```bash
julia --project=notebooks -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=notebooks -e 'using Pluto; Pluto.run(notebook="notebooks/crop_model_explorer.jl")'
```

The first load compiles the ModelingToolkit ODE systems (`soysys` and `cornsys`). Once compiled, the runtime template problem is cached in memory and each simulation solve completes in ~20 ms.

## Interactive Controls

| Group | Control | Description |
|---|---|---|
| **Setup** | Crop | `:soybean` (C3, photoperiod-sensitive, N-fixing) or `:corn` (C4, day-neutral, fertilizer pulses) |
| **Setup** | Site | `"site_A"` (coarse sandy soil, lower water-holding capacity) or `"site_B"` (silty clay loam, higher water-holding capacity) |
| **Management** | Planting day (`planting_doy`) | Day of year of planting (`100` to `160`) |
| **Weather** | Temperature offset (`ΔT`) | Additive shift applied to daily `T2M`, `T2M_MIN`, and `T2M_MAX` (`-3` to `+5 °C`) |
| **Weather** | Rainfall multiplier | Multiplicative scaling of daily precipitation (`0.4×` to `1.6×`) |
| **Weather** | Radiation multiplier | Multiplicative scaling of global and diffuse shortwave radiation (`0.8×` to `1.2×`) |
| **Atmosphere** | Ambient $\text{CO}_2$ (`Ca`) | Atmospheric $\text{CO}_2$ concentration (`350` to `600 ppm`) |
| **Plant traits** | `Amax` | Potential light-saturated photosynthesis rate |
| **Plant traits** | `SLA0` | Specific leaf area at emergence ($\text{m}^2/\text{kg}$) |
| **Plant traits** | `k_sen_max` | Maximum age-based leaf senescence rate ($\text{day}^{-1}$) |
| **Plant traits** | `VPD_crit` | Vapour pressure deficit half-maximal stress threshold ($\text{kPa}$) |

## Six-Panel Diagnostic Output

Every panel overlays the **perturbed simulation (solid line)** against the **site baseline (dashed line)**:

1. **Phenology (`DVS`)** — progression from emergence (`0.0`) through flowering/silking (`1.0`) to maturity (`1.9`).
2. **Canopy (`LAI`)** — leaf area expansion, peak canopy closure, and senescence.
3. **Biomass compartments (`W_lv`, `W_st`, `W_so`, `W_rt`)** — carbon allocation across leaves, stems, storage organ (grain), and roots.
4. **Soil moisture (`W_surface`, `W_root`)** — volumetric water content relative to the site's field capacity (`FC`) and wilting point (`WP`).
5. **Stress factors (`WSTF`, `NSTF`)** — water and nitrogen stress trajectories (`1.0` = no stress, `0.0` = severe stress).
6. **Harvest summary** — illustrative grain yield (bu/ac) and grain protein (%) comparing baseline and perturbed conditions.
