# Lazy runtime cache for template ODEProblems and index maps per crop.
# Populated at runtime on first `simulate` call (never at precompile time,
# because RuntimeGeneratedFunctions do not survive precompile cache serialization).
const _RUNTIME_TEMPLATES = Dict{Symbol,Any}()

const PLANTING_MINERAL_N_FRAC = 0.03

function _build_runtime_template(crop::Symbol)
    haskey(CROP_SYSTEMS, crop) ||
        throw(ArgumentError("Unsupported crop :$crop. Expected :soybean or :corn."))
    sys = CROP_SYSTEMS[crop]
    u0_pairs = U0[crop]
    p_map = Dict(PMAP[crop])

    site_cfg = load_site("site_A")
    w = load_weather(
        default_weather_path("site_A", 2024); latitude=site_cfg.latitude
    )
    itps = w.interpolants
    gdd0 = seasonal_gdd(
        w,
        site_cfg.planting_doy,
        site_cfg.harvest_doy,
        CROP_T_BASE[crop],
        CROP_T_CAP[crop],
    )

    p_template = [
        sys.p_temp_shared => itps[3],
        sys.p_rad_shared => itps[2],
        sys.p_rain_shared => itps[1],
        sys.p_vpd_shared => itps[4],
        sys.p_wind_shared => itps[5],
        sys.p_rad_diff_shared => itps[6],
        sys.p_temp_max_shared => itps[7],
        sys.p_temp_min_shared => itps[8],
        sys.p_ss_shared => itps[9],
        sys.p_cc_shared => itps[10],
        sys.p_daylength_shared => itps[11],
        sys.Lat_shared => site_cfg.latitude,
        sys.gdd_shared => gdd0,
        sys.assim.Ca => 420.0,
        sys.d0_shared => Float64(site_cfg.planting_doy),
        p_map...,
    ]

    tspan = (0.0, Float64(site_cfg.harvest_doy - site_cfg.planting_doy))
    prob = ODEProblem(sys, merge(Dict(u0_pairs), Dict(p_template)), tspan)

    p_idx = (
        temp=parameter_index(prob, sys.p_temp_shared),
        rad=parameter_index(prob, sys.p_rad_shared),
        rain=parameter_index(prob, sys.p_rain_shared),
        vpd=parameter_index(prob, sys.p_vpd_shared),
        wind=parameter_index(prob, sys.p_wind_shared),
        rdif=parameter_index(prob, sys.p_rad_diff_shared),
        tmax=parameter_index(prob, sys.p_temp_max_shared),
        tmin=parameter_index(prob, sys.p_temp_min_shared),
        ss=parameter_index(prob, sys.p_ss_shared),
        cc=parameter_index(prob, sys.p_cc_shared),
        dl=parameter_index(prob, sys.p_daylength_shared),
        d0=parameter_index(prob, sys.d0_shared),
        lat=parameter_index(prob, sys.Lat_shared),
        gdd=parameter_index(prob, sys.gdd_shared),
        s_fc=parameter_index(prob, sys.soil.FC),
        w_fc=parameter_index(prob, sys.water.FC),
        s_wp=parameter_index(prob, sys.soil.WP),
        w_wp=parameter_index(prob, sys.water.WP),
        ksat=parameter_index(prob, sys.soil.Ksat),
        gw=parameter_index(prob, sys.soil.GW_Depth),
        cap=parameter_index(prob, sys.soil.Cap_Max),
        sat=parameter_index(prob, sys.soil.SAT),
        sand=parameter_index(prob, sys.sand_shared),
        clay=parameter_index(prob, sys.clay_shared),
        om=parameter_index(prob, sys.om_shared),
        ph=parameter_index(prob, sys.ph_shared),
        co2=parameter_index(prob, sys.assim.Ca),
    )

    u_idx = (
        root=variable_index(prob, sys.soil.W_root),
        surf=variable_index(prob, sys.soil.W_surface),
        n_org=variable_index(prob, sys.soil.N_org_pool),
        n_surface=variable_index(prob, sys.soil.N_surface),
        n_root=variable_index(prob, sys.soil.N_root),
        w_lv=variable_index(prob, sys.biom.W_lv),
        w_st=variable_index(prob, sys.biom.W_st),
        w_so=variable_index(prob, sys.biom.W_so),
        w_rt=variable_index(prob, sys.biom.W_rt),
        w_so_harvest=variable_index(prob, sys.biom.W_so_harvest),
        dvs=variable_index(prob, sys.pheno.DVS),
        t_mat=variable_index(prob, sys.pheno.t_mat),
        lai=variable_index(prob, sys.biom.LAI),
        n_grain=variable_index(prob, sys.nitro.N_grain),
        n_amount=variable_index(prob, sys.nitro.N_amount),
    )

    # Parameter lookup map supporting full names ("assim₊Amax", "assim.Amax") and
    # unambiguous leaf names ("Amax", "SLA0", "k_sen_max", "VPD_crit", ...).
    param_lookup = Dict{String,Any}()
    leaf_counts = Dict{String,Int}()
    for sym in parameters(sys)
        sname = string(Symbol(sym))
        leaf = split(sname, '₊')[end]
        leaf_counts[leaf] = get(leaf_counts, leaf, 0) + 1
    end
    for sym in parameters(sys)
        idx = parameter_index(prob, sym)
        idx === nothing && continue
        sname = string(Symbol(sym))
        param_lookup[sname] = idx
        param_lookup[replace(sname, '₊' => '.')] = idx
        leaf = split(sname, '₊')[end]
        if get(leaf_counts, leaf, 0) == 1
            param_lookup[leaf] = idx
        end
    end

    obs_fns = (
        wstf=ModelingToolkit.build_explicit_observed_function(sys, sys.water.WSTF),
        nstf=ModelingToolkit.build_explicit_observed_function(sys, sys.nitro.NSTF),
        protein=ModelingToolkit.build_explicit_observed_function(
            sys, sys.nitro.Protein_Content
        ),
        a_gross=ModelingToolkit.build_explicit_observed_function(sys, sys.assim.A_gross),
        npp=ModelingToolkit.build_explicit_observed_function(sys, sys.biom.NPP),
    )

    tmpl = (
        sys=sys,
        prob=prob,
        p_idx=p_idx,
        u_idx=u_idx,
        param_lookup=param_lookup,
        obs_fns=obs_fns,
    )
    _RUNTIME_TEMPLATES[crop] = tmpl
    return tmpl
end

function _get_runtime_template(crop::Symbol)
    return get!(() -> _build_runtime_template(crop), _RUNTIME_TEMPLATES, crop)
end

function _apply_overrides!(prob, tmpl, overrides)
    isempty(overrides) && return nothing
    p = prob.p
    pairs_iter = overrides isa NamedTuple ? pairs(overrides) : overrides
    for (k, v) in pairs_iter
        val = Float64(v)
        idx = if k isa Symbol || k isa AbstractString
            get(tmpl.param_lookup, String(k), nothing)
        else
            parameter_index(prob, k)
        end
        if idx === nothing
            @warn "Unknown parameter override '$k' ignored"
        else
            set_parameter!(p, val, idx)
        end
    end
    return nothing
end

"""
    simulate(crop::Symbol, site::AbstractString="site_A";
             year::Int=2024,
             planting_doy::Union{Nothing,Int}=nothing,
             harvest_doy::Union{Nothing,Int}=nothing,
             co2::Real=420.0,
             overrides=Dict{Symbol,Float64}(),
             weather_scale=(T=0.0, rain=1.0, rad=1.0),
             saveat::Real=0.25,
             sites_path::AbstractString=default_sites_path(),
             weather_path::Union{Nothing,AbstractString}=nothing)

Build and solve a single-season crop-soil ODE simulation for `crop` (`:soybean` or `:corn`)
on anonymized `site` (`"site_A"` or `"site_B"`).

Note: `CropSystems.jl` uses literature-plausible `@parameters` declaration defaults and
structural `PMAP` crop traits (not a regional calibration), so absolute yields are
illustrative and relative responses to weather, soil, and trait changes are the primary
signal.

# Keyword Arguments
- `planting_doy`: Day of year of planting (defaults to the site's `planting_doy`).
- `harvest_doy`: Maximum harvest day of year safety bound (defaults to the site's `harvest_doy`).
- `co2`: Ambient atmospheric CO₂ concentration in ppm (default `420.0`).
- `overrides`: Parameter overrides as a `Dict`, `NamedTuple`, or vector of `Pair`s. Keys may
  be unambiguous short parameter names (`:Amax`, `:SLA0`, `:k_sen_max`, `:VPD_crit`),
  subsystem-qualified names (`:assim₊Amax`, `"assim.Amax"`), or ModelingToolkit symbolic parameters.
- `weather_scale`: NamedTuple `(T=0.0, rain=1.0, rad=1.0)` applying an additive temperature
  offset (°C) and multiplicative rainfall and solar radiation scaling factors.
- `saveat`: Output save step in days (default `0.25` = 6 hours to resolve the diurnal cycle).

# Returns
A `NamedTuple` with fields:
- `crop`, `site`, `planting_doy`, `harvest_doy`, `gdd_budget`
- `yield_bu_ac`: Final grain yield in bushels/acre (illustrative uncalibrated default scale)
- `protein_pct`: Final grain protein percentage
- `matured`: `true` if `DVS` reached physiological maturity (`DVS ≥ 1.9`)
- `duration_days`: Simulated days from planting to harvest/termination
- `t`, `doy`: Time since planting (days) and calendar day of year vectors
- `dvs`, `lai`: Development stage (`0` to `2`) and leaf area index (m²/m²) trajectories
- `w_lv`, `w_st`, `w_so`, `w_rt`: Leaf, stem, storage/grain, and root carbon biomass (kg C/m²)
- `w_surface`, `w_root`: Surface and root-zone volumetric soil water content (m³/m³)
- `wstf`, `nstf`: Water stress and nitrogen stress trajectories (`0` to `1`, where `1` = no stress)
- `n_grain`, `n_amount`: Grain and vegetative shoot nitrogen trajectories (kg N/m²)
- `fc`, `wp`: Site field capacity and wilting point (m³/m³)
"""
function simulate(
    crop::Symbol,
    site::AbstractString="site_A";
    year::Int=2024,
    planting_doy::Union{Nothing,Int}=nothing,
    harvest_doy::Union{Nothing,Int}=nothing,
    co2::Real=420.0,
    overrides=Dict{Symbol,Float64}(),
    weather_scale::NamedTuple=(T=0.0, rain=1.0, rad=1.0),
    saveat::Real=0.25,
    sites_path::AbstractString=default_sites_path(),
    weather_path::Union{Nothing,AbstractString}=nothing,
)
    tmpl = _get_runtime_template(crop)
    site_cfg = load_site(site; sites_path=sites_path)
    wpath = weather_path === nothing ? default_weather_path(site, year) : String(weather_path)
    w = load_weather(wpath; latitude=site_cfg.latitude, weather_scale=weather_scale)

    d0 = planting_doy === nothing ? site_cfg.planting_doy : Int(planting_doy)
    d_end = harvest_doy === nothing ? site_cfg.harvest_doy : Int(harvest_doy)
    d_end > d0 || throw(ArgumentError("harvest_doy ($d_end) must be greater than planting_doy ($d0)"))

    gdd_budget = seasonal_gdd(w, d0, d_end, CROP_T_BASE[crop], CROP_T_CAP[crop])

    # Clone template problem parameter buffer so overrides never mutate the cached template
    prob = remake(
        tmpl.prob;
        p=deepcopy(tmpl.prob.p),
        u0=copy(tmpl.prob.u0),
        tspan=(0.0, max(60.0, Float64(d_end - d0))),
    )
    p = prob.p
    p_idx = tmpl.p_idx
    u_idx = tmpl.u_idx
    itps = w.interpolants

    set_parameter!(p, itps[3], p_idx.temp)
    set_parameter!(p, itps[2], p_idx.rad)
    set_parameter!(p, itps[1], p_idx.rain)
    set_parameter!(p, itps[4], p_idx.vpd)
    set_parameter!(p, itps[5], p_idx.wind)
    set_parameter!(p, itps[6], p_idx.rdif)
    set_parameter!(p, itps[7], p_idx.tmax)
    set_parameter!(p, itps[8], p_idx.tmin)
    set_parameter!(p, itps[9], p_idx.ss)
    set_parameter!(p, itps[10], p_idx.cc)
    set_parameter!(p, itps[11], p_idx.dl)
    set_parameter!(p, Float64(d0), p_idx.d0)
    set_parameter!(p, site_cfg.latitude, p_idx.lat)
    set_parameter!(p, gdd_budget, p_idx.gdd)
    set_parameter!(p, site_cfg.fc, p_idx.s_fc)
    set_parameter!(p, site_cfg.fc, p_idx.w_fc)
    set_parameter!(p, site_cfg.wp, p_idx.s_wp)
    set_parameter!(p, site_cfg.wp, p_idx.w_wp)
    set_parameter!(p, site_cfg.ksat, p_idx.ksat)
    set_parameter!(p, site_cfg.gw_depth, p_idx.gw)
    set_parameter!(p, site_cfg.cap_max, p_idx.cap)
    set_parameter!(p, site_cfg.sat, p_idx.sat)
    set_parameter!(p, site_cfg.sand, p_idx.sand)
    set_parameter!(p, site_cfg.clay, p_idx.clay)
    set_parameter!(p, site_cfg.om, p_idx.om)
    set_parameter!(p, site_cfg.ph, p_idx.ph)
    set_parameter!(p, Float64(co2), p_idx.co2)

    _apply_overrides!(prob, tmpl, overrides)

    # Site-consistent initial soil moisture and mineral/organic N pools
    awc = site_cfg.fc - site_cfg.wp
    doy_idx = clamp(d0, 1, length(w.rain_10d_mm))
    spring_rain_10d = w.rain_10d_mm[doy_idx]
    texture_adj = clamp(1.0 + 0.5 * (site_cfg.sand / 100.0) - 0.3 * (site_cfg.clay / 100.0), 0.5, 1.5)
    w_scale = clamp((spring_rain_10d * texture_adj - 5.0) / 35.0, 0.0, 1.0)
    root_frac = 0.60 + 0.40 * w_scale
    surf_frac = 0.20 + 0.60 * w_scale

    total_mineral = site_cfg.n_org_pool * PLANTING_MINERAL_N_FRAC
    u0 = copy(prob.u0)
    u0[u_idx.root] = site_cfg.wp + root_frac * awc
    u0[u_idx.surf] = site_cfg.wp + surf_frac * awc
    u0[u_idx.n_org] = site_cfg.n_org_pool * (1.0 - PLANTING_MINERAL_N_FRAC)
    u0[u_idx.n_surface] = total_mineral / 3.0
    u0[u_idx.n_root] = 2.0 * total_mineral / 3.0

    prob = remake(prob; u0=u0)
    idx_dvs = u_idx.dvs
    cb = DiscreteCallback((u, t, int) -> u[idx_dvs] >= 1.9, terminate!)

    sol = solve(
        prob,
        Tsit5();
        callback=cb,
        saveat=Float64(saveat),
        save_start=true,
        save_end=true,
        abstol=1e-5,
        reltol=1e-4,
    )

    t = collect(Float64, sol.t)
    doy = t .+ Float64(d0)
    n_pts = length(t)

    wstf = Vector{Float64}(undef, n_pts)
    nstf = Vector{Float64}(undef, n_pts)
    @inbounds for i in 1:n_pts
        ui = sol.u[i]
        ti = t[i]
        wstf[i] = tmpl.obs_fns.wstf(ui, sol.prob.p, ti)
        nstf[i] = tmpl.obs_fns.nstf(ui, sol.prob.p, ti)
    end

    u_end = sol.u[end]
    t_end = t[end]
    final_w_so = u_end[u_idx.w_so]
    yield_bu_ac = final_w_so * YIELD_FACTORS[crop][1]
    protein_pct = tmpl.obs_fns.protein(u_end, sol.prob.p, t_end)
    final_dvs = u_end[u_idx.dvs]

    return (
        crop=crop,
        site=String(site),
        planting_doy=d0,
        harvest_doy=d_end,
        gdd_budget=gdd_budget,
        yield_bu_ac=yield_bu_ac,
        protein_pct=protein_pct,
        matured=final_dvs >= 1.89,
        duration_days=t_end,
        t=t,
        doy=doy,
        dvs=sol[u_idx.dvs, :],
        lai=sol[u_idx.lai, :],
        w_lv=sol[u_idx.w_lv, :],
        w_st=sol[u_idx.w_st, :],
        w_so=sol[u_idx.w_so, :],
        w_rt=sol[u_idx.w_rt, :],
        w_surface=sol[u_idx.surf, :],
        w_root=sol[u_idx.root, :],
        wstf=wstf,
        nstf=nstf,
        n_grain=sol[u_idx.n_grain, :],
        n_amount=sol[u_idx.n_amount, :],
        fc=site_cfg.fc,
        wp=site_cfg.wp,
    )
end

"""
    baseline(crop::Symbol, site::AbstractString="site_A"; year::Int=2024, kwargs...)

Run `simulate(crop, site; year=year, kwargs...)` with unperturbed default parameters and
weather as a reference baseline.
"""
function baseline(crop::Symbol, site::AbstractString="site_A"; year::Int=2024, kwargs...)
    return simulate(crop, site; year=year, kwargs...)
end
