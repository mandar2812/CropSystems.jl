### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# This Pluto notebook uses @bind for interactivity. When running this notebook outside of Pluto, the following 'mock version' of @bind gives bound variables a default value (instead of an error).
macro bind(def, element)
    #! format: off
    return quote
        local iv = try Base.loaded_modules[Base.PkgId(Base.UUID("6e696c72-6542-2067-7265-42206c756150"), "AbstractPlutoDingetjes")].Bonds.initial_value catch; b -> missing; end
        local el = $(esc(element))
        global $(esc(def)) = Core.applicable(Base.get, el) ? Base.get(el) : iv(el)
        el
    end
    #! format: on
end

# ╔═╡ 10000001-0000-4000-8000-000000000001
begin
    using Pkg
    Pkg.activate(@__DIR__)
    using CropSystems
    using Plots
    using PlutoUI
    using Printf
end

# ╔═╡ 10000002-0000-4000-8000-000000000002
md"""
# 🌱 CropSystems.jl — Interactive Crop & Soil Explorer

Explore how **soybean** (`soysys`, C3, photoperiod-sensitive, nitrogen-fixing) and **corn** (`cornsys`, C4, day-neutral, fertilizer-pulsed) respond to soil properties, planting timing, seasonal weather perturbations, atmospheric $\text{CO}_2$, and physiological traits.

> **Note on default parameters:** `CropSystems.jl` ships literature-plausible `@parameters` declaration defaults and structural crop overrides (`PMAP`), not a regional calibration. Absolute yield values are illustrative; focus on the **relative change between the solid perturbed curves and the dashed site baseline**.
"""

# ╔═╡ 10000003-0000-4000-8000-000000000003
md"""
### 1. Crop, Site, and Planting Window

- Crop: $(@bind crop_sel Select([:soybean => "Soybean (C3, N-fixing)", :corn => "Corn (C4, fertilizer pulses)"]))
- Site: $(@bind site_sel Select(["site_A" => "site_A — Coarse sandy soil (drier, low AWC)", "site_B" => "site_B — Silty clay loam (wetter, high AWC)"]))
- Planting day of year (`DOY`): $(@bind planting_doy Slider(100:1:160, default=125, show_value=true))
"""

# ╔═╡ 10000004-0000-4000-8000-000000000004
md"""
### 2. Seasonal Weather & Atmospheric Perturbations

- Temperature offset $\Delta T$ (°C): $(@bind temp_offset Slider(-3.0:0.5:5.0, default=0.0, show_value=true))
- Rainfall multiplier ($\times$): $(@bind rain_mult Slider(0.4:0.05:1.6, default=1.0, show_value=true))
- Solar radiation multiplier ($\times$): $(@bind rad_mult Slider(0.8:0.05:1.2, default=1.0, show_value=true))
- Ambient $\text{CO}_2$ (`Ca`, ppm): $(@bind co2_ppm Slider(350.0:10.0:600.0, default=420.0, show_value=true))
"""

# ╔═╡ 10000005-0000-4000-8000-000000000005
md"""
### 3. Physiological Trait Overrides

- Light-saturated photosynthesis (`Amax`): $(@bind amax_val Slider(1.0:0.05:3.0, default=1.3, show_value=true))
- Specific leaf area at emergence (`SLA0`, $\text{m}^2/\text{kg}$): $(@bind sla0_val Slider(8.0:0.5:25.0, default=15.0, show_value=true))
- Maximum leaf senescence rate (`k_sen_max`, $\text{d}^{-1}$): $(@bind ksen_val Slider(0.005:0.005:0.10, default=0.04, show_value=true))
- VPD half-stress threshold (`VPD_crit`, kPa): $(@bind vpd_crit_val Slider(1.0:0.1:2.5, default=1.5, show_value=true))
"""

# ╔═╡ 10000006-0000-4000-8000-000000000006
begin
    t0 = time()
    base_res = baseline(crop_sel, site_sel)
    pert_res = simulate(
        crop_sel,
        site_sel;
        planting_doy=planting_doy,
        co2=co2_ppm,
        weather_scale=(T=temp_offset, rain=rain_mult, rad=rad_mult),
        overrides=Dict(
            :Amax => amax_val,
            :SLA0 => sla0_val,
            :k_sen_max => ksen_val,
            :VPD_crit => vpd_crit_val,
        ),
    )
    elapsed_ms = (time() - t0) * 1000.0
    Δyield = pert_res.yield_bu_ac - base_res.yield_bu_ac
    mat_str = pert_res.matured ? "Reached maturity (DVS ≥ 1.9)" : "Season ended before maturity"

    # Interpolate first, then parse as Markdown. In an `md"""` string the `$`
    # markers survive into the Markdown parser, which pairs `$...$` LaTeX spans
    # with the `$` of `$(...)` and silently drops the values from the output.
    Markdown.parse("""
    **Simulation status:** $mat_str in **$(round(Int, pert_res.duration_days)) days** |
    **GDD budget:** $(round(Int, pert_res.gdd_budget)) °C·d |
    **Illustrative yield:** $(@sprintf("%.1f", pert_res.yield_bu_ac)) bu/ac
    (baseline: $(@sprintf("%.1f", base_res.yield_bu_ac)) bu/ac, Δ = $(@sprintf("%+.1f", Δyield)) bu/ac) |
    **Grain protein:** $(@sprintf("%.1f", pert_res.protein_pct))% |
    **Solve time (2 runs):** $(@sprintf("%.1f", elapsed_ms)) ms
    """)
end

# ╔═╡ 10000007-0000-4000-8000-000000000007
begin
    p1 = plot(
        base_res.doy,
        base_res.dvs;
        label="Baseline DVS",
        linestyle=:dash,
        color=:gray40,
        linewidth=1.5,
        xlabel="Day of Year",
        ylabel="DVS (0–2)",
        title="1. Phenology (DVS)",
        legend=:topleft,
    )
    plot!(p1, pert_res.doy, pert_res.dvs; label="Perturbed DVS", color=:forestgreen, linewidth=2.2)
    hline!(p1, [1.0, 1.9]; linestyle=:dot, color=:black, label="")

    p2 = plot(
        base_res.doy,
        base_res.lai;
        label="Baseline LAI",
        linestyle=:dash,
        color=:gray40,
        linewidth=1.5,
        xlabel="Day of Year",
        ylabel="LAI (m²/m²)",
        title="2. Canopy Leaf Area Index",
        legend=:topright,
    )
    plot!(p2, pert_res.doy, pert_res.lai; label="Perturbed LAI", color=:darkgreen, linewidth=2.2)

    p3 = plot(
        pert_res.doy,
        pert_res.w_so;
        label="Grain (W_so)",
        color=:goldenrod,
        linewidth=2.2,
        xlabel="Day of Year",
        ylabel="Biomass (kg C/m²)",
        title="3. Biomass Partitioning",
        legend=:topleft,
    )
    plot!(p3, pert_res.doy, pert_res.w_lv; label="Leaf (W_lv)", color=:seagreen, linewidth=1.8)
    plot!(p3, pert_res.doy, pert_res.w_st; label="Stem (W_st)", color=:olivedrab, linewidth=1.8)
    plot!(p3, pert_res.doy, pert_res.w_rt; label="Root (W_rt)", color=:saddlebrown, linewidth=1.5)
    plot!(p3, base_res.doy, base_res.w_so; label="Baseline Grain", linestyle=:dash, color=:gray40, linewidth=1.5)

    p4 = plot(
        base_res.doy,
        base_res.w_root;
        label="Baseline W_root",
        linestyle=:dash,
        color=:gray40,
        linewidth=1.5,
        xlabel="Day of Year",
        ylabel="Vol. Water (m³/m³)",
        title="4. Root & Surface Soil Moisture",
        legend=:bottomleft,
    )
    plot!(p4, pert_res.doy, pert_res.w_root; label="Root zone (W_root)", color=:royalblue, linewidth=2.2)
    plot!(p4, pert_res.doy, pert_res.w_surface; label="Surface (W_surface)", color=:deepskyblue, linewidth=1.4)
    hline!(p4, [pert_res.fc, pert_res.wp]; linestyle=:dot, color=:black, label="FC / WP")

    p5 = plot(
        pert_res.doy,
        pert_res.wstf;
        label="Water (WSTF)",
        color=:dodgerblue,
        linewidth=2.0,
        ylims=(0.0, 1.05),
        xlabel="Day of Year",
        ylabel="Stress Factor (1 = none)",
        title="5. Water & Nitrogen Stress",
        legend=:bottomleft,
    )
    plot!(p5, pert_res.doy, pert_res.nstf; label="Nitrogen (NSTF)", color=:darkorange, linewidth=2.0)
    plot!(p5, base_res.doy, base_res.wstf; label="Baseline WSTF", linestyle=:dash, color=:gray40, linewidth=1.4)

    p6 = bar(
        ["Baseline", "Perturbed"],
        [base_res.yield_bu_ac, pert_res.yield_bu_ac];
        color=[:gray70, :goldenrod],
        ylabel="Illustrative Yield (bu/ac)",
        title="6. Grain Yield Comparison",
        legend=false,
    )

    plot(p1, p2, p3, p4, p5, p6; layout=(3, 2), size=(980, 920), margin=4Plots.mm)
end

# ╔═╡ Cell order:
# ╟─10000001-0000-4000-8000-000000000001
# ╟─10000002-0000-4000-8000-000000000002
# ╟─10000003-0000-4000-8000-000000000003
# ╟─10000004-0000-4000-8000-000000000004
# ╟─10000005-0000-4000-8000-000000000005
# ╟─10000006-0000-4000-8000-000000000006
# ╟─10000007-0000-4000-8000-000000000007
