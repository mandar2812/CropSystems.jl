"""
    load_site(site::AbstractString="site_A"; sites_path=default_sites_path()) -> NamedTuple

Load an anonymized site configuration row (`site_A` or `site_B`) from `data/sites.csv`.
Returns a `NamedTuple` containing soil texture (`sand`, `clay`, `om`, `ph`), organic
nitrogen stock (`n_org_pool`), hydraulic parameters (`fc`, `wp`, `sat`, `ksat`,
`gw_depth`, `cap_max`), rounded `latitude`, and default `planting_doy` and `harvest_doy`.
"""
function load_site(site::AbstractString="site_A"; sites_path::AbstractString=default_sites_path())
    rows = CSV.File(sites_path)
    for r in rows
        if String(r.site) == String(site)
            return (
                site=String(r.site),
                latitude=Float64(r.latitude),
                sand=Float64(r.sand),
                clay=Float64(r.clay),
                om=Float64(r.om),
                ph=Float64(r.ph),
                n_org_pool=Float64(r.n_org_pool),
                fc=Float64(r.fc),
                wp=Float64(r.wp),
                sat=Float64(r.sat),
                ksat=Float64(r.ksat),
                gw_depth=Float64(r.gw_depth),
                cap_max=Float64(r.cap_max),
                planting_doy=Int(r.planting_doy),
                harvest_doy=Int(r.harvest_doy),
            )
        end
    end
    throw(ArgumentError("Unknown site '$site' in $sites_path"))
end

default_data_dir() = normpath(joinpath(@__DIR__, "..", "data"))
default_sites_path() = joinpath(default_data_dir(), "sites.csv")
default_weather_path(site::AbstractString, year::Int=2024) =
    joinpath(default_data_dir(), "weather_$(site)_$(year).csv")

"""
    calc_vpd(T::Real, RH::Real) -> Float64

Vapour pressure deficit (kPa) from air temperature `T` (°C) and relative humidity `RH` (%).
"""
calc_vpd(T::Real, RH::Real) =
    0.6108 * exp((17.27 * T) / (T + 237.3)) * (1.0 - clamp(Float64(RH), 0.0, 100.0) / 100.0)

"""
    solar_geometry(doy::Real, latitude::Real) -> (ss, cc, daylength_sec)

Compute the daily solar elevation sine/cosine coefficients (`ss`, `cc`) and
astronomical day length in seconds for day of year `doy` and `latitude` (degrees north).
"""
function solar_geometry(doy::Real, latitude::Real)
    d2r = π / 180.0
    lat_rad = Float64(latitude) * d2r
    delta = 23.45 * d2r * sin(d2r * (360.0 / 365.0) * (284.0 + Float64(doy)))
    ss = sin(lat_rad) * sin(delta)
    cc = cos(lat_rad) * cos(delta)
    hs = acos(clamp(-ss / (cc + 1e-9), -1.0, 1.0))
    daylength_sec = hs * (86400.0 / π)
    return (ss=ss, cc=cc, daylength_sec=daylength_sec)
end

"""
    load_weather(path::AbstractString; latitude::Real, weather_scale=(T=0.0, rain=1.0, rad=1.0))

Read a daily weather CSV with columns `DOY, T2M, T2M_MIN, T2M_MAX, PRECTOTCORR,
ALLSKY_SFC_SW_DWN, ALLSKY_SFC_SW_DIFF, RH2M, WS2M`, apply optional additive temperature
(`T`, °C) and multiplicative rainfall/radiation (`rain`, `rad`) perturbations, and return
a `NamedTuple` containing:
- `interpolants`: 11-tuple of `DataInterpolations.LinearInterpolation` objects with
  `ExtrapolationType.Constant` ordered as
  `(rain, rad, temp, vpd, wind, rad_diff, temp_max, temp_min, ss, cc, daylength)`
- `rain_10d_mm`: 10-day running precipitation total (mm) used for planting soil moisture initialization
- `doy`, `temp`, `temp_min`, `temp_max`, `rain_mm`, `rad_mj`, `vpd`, `daylength_hr`: raw daily vectors
"""
function load_weather(
    path::AbstractString;
    latitude::Real,
    weather_scale::NamedTuple=(T=0.0, rain=1.0, rad=1.0),
)
    rows = CSV.File(path)
    n = length(rows)
    n >= 2 || throw(ArgumentError("Weather CSV at $path must contain at least 2 daily rows"))

    t_off = Float64(get(weather_scale, :T, 0.0))
    rain_mult = Float64(get(weather_scale, :rain, 1.0))
    rad_mult = Float64(get(weather_scale, :rad, 1.0))

    doys = Vector{Int}(undef, n)
    temp = Vector{Float64}(undef, n)
    temp_min = Vector{Float64}(undef, n)
    temp_max = Vector{Float64}(undef, n)
    rain_mm = Vector{Float64}(undef, n)
    rain_m = Vector{Float64}(undef, n)
    rad_mj = Vector{Float64}(undef, n)
    rad_j = Vector{Float64}(undef, n)
    rad_diff_j = Vector{Float64}(undef, n)
    rh = Vector{Float64}(undef, n)
    wind = Vector{Float64}(undef, n)
    vpd = Vector{Float64}(undef, n)
    ss_vals = Vector{Float64}(undef, n)
    cc_vals = Vector{Float64}(undef, n)
    dl_vals = Vector{Float64}(undef, n)

    for (i, r) in enumerate(rows)
        d = Int(r.DOY)
        if i > 1 && d <= doys[i - 1]
            throw(ArgumentError("Weather DOY column must be strictly increasing (row $i: $d)"))
        end
        doys[i] = d
        temp[i] = Float64(r.T2M) + t_off
        temp_min[i] = Float64(r.T2M_MIN) + t_off
        temp_max[i] = Float64(r.T2M_MAX) + t_off
        rain_mm[i] = max(0.0, Float64(r.PRECTOTCORR) * rain_mult)
        rain_m[i] = rain_mm[i] / 1000.0
        rad_mj[i] = max(0.0, Float64(r.ALLSKY_SFC_SW_DWN) * rad_mult)
        rad_j[i] = rad_mj[i] * 1e6
        rad_diff_j[i] = max(0.0, Float64(r.ALLSKY_SFC_SW_DIFF) * rad_mult) * 1e6
        rh[i] = Float64(r.RH2M)
        wind[i] = max(0.0, Float64(r.WS2M))
        vpd[i] = calc_vpd(temp[i], rh[i])
        sg = solar_geometry(d, latitude)
        ss_vals[i] = sg.ss
        cc_vals[i] = sg.cc
        dl_vals[i] = sg.daylength_sec
    end

    rain_10d_mm = [sum(@view rain_mm[max(1, j - 9):j]) for j in 1:n]
    days = collect(0.0:1.0:(n - 1))
    mk(v) = LinearInterpolation(v, days; extrapolation=DataInterpolations.ExtrapolationType.Constant)

    itps = (
        mk(rain_m),
        mk(rad_j),
        mk(temp),
        mk(vpd),
        mk(wind),
        mk(rad_diff_j),
        mk(temp_max),
        mk(temp_min),
        mk(ss_vals),
        mk(cc_vals),
        mk(dl_vals),
    )

    return (
        interpolants=itps,
        rain_10d_mm=rain_10d_mm,
        doy=doys,
        temp=temp,
        temp_min=temp_min,
        temp_max=temp_max,
        rain_mm=rain_mm,
        rad_mj=rad_mj,
        vpd=vpd,
        daylength_hr=dl_vals ./ 3600.0,
    )
end

"""
    seasonal_gdd(weather, planting_doy::Int, harvest_doy::Int, T_base::Real, T_cap::Real) -> Float64

Accumulate daily growing degree days between `planting_doy` and `harvest_doy` using base
temperature `T_base` and cap temperature `T_cap`:

    GDD_day = max(0, (min(T_max, T_cap) + max(T_min, T_base)) / 2 - T_base)
"""
function seasonal_gdd(weather, planting_doy::Int, harvest_doy::Int, T_base::Real, T_cap::Real)
    tb = Float64(T_base)
    tc = Float64(T_cap)
    n = length(weather.doy)
    i1 = clamp(planting_doy, 1, n)
    i2 = clamp(max(planting_doy + 1, harvest_doy), 1, n)
    total = 0.0
    @inbounds for i in i1:i2
        t_eff = (min(weather.temp_max[i], tc) + max(weather.temp_min[i], tb)) / 2.0
        total += max(0.0, t_eff - tb)
    end
    return max(total, 400.0)
end
