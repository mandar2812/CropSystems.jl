"""
    eval_itp(itp, t)

A helper function to evaluate a `LinearInterpolation` at time `t`.
"""
eval_itp(itp, t) = itp(t)
@register_symbolic eval_itp(itp, t)

# Small offset used to keep power/root terms differentiable at zero. The ODE
# states (DVS, LAI, WSTF, NSTF, ...) start at or can reach exactly zero, where
# `0^negative` and `sqrt(0)` have infinite derivatives. Adding AD_EPS inside the
# base/radicand gives a finite ForwardDiff derivative while changing the value
# by O(1e-12).
const AD_EPS = 1e-12
sqrt_safe(x) = sqrt(max(x, 0.0) + AD_EPS)

"""
    damped_response(x, x0, k, L)

A generic damped response function that models the physiological response to a stimulus.

```
L + ((1.0 - L) / (1.0 + exp(k * (x - x0))))
````

# Arguments
- `x`: The stressor or trigger variable (e.g., soil moisture, temperature, developmental stage).
- `x0`: Midpoint or threshold value where the function output is halfway between 1 and `L`.
- `k`: Steepness of the curve. Higher values make the transition sharper.
- `L`: Lower bound of the function output. For example, `L=0.8` means the maximum reduction is 20%.

# Returns
- A value between `L` and `1.0` representing the damped effect of stress.

"""
damped_response(x, x0, k, L) = L + ((1.0 - L) / (1.0 + exp(k * (x - x0))))

"""
    damped_response_power(x, x0, k, L; α=1.0, β=0.0)

A generic damped power response function that models the physiological response to a stimulus.

```
L + ((1.0 - L) / (1.0 + exp(k*(x/x0)^α + β)))
````

# Arguments
- `x`: The stressor or trigger variable (e.g., soil moisture, temperature, developmental stage).
- `x0`: Threshold value for the response. For example, `x0` could be the point where stress starts to occur.
- `k`: Steepness of the curve. Higher values make the transition sharper.
- `L`: Lower bound of the function output. For example, `L=0.8` means the maximum reduction is 20%.
- `α`: Exponent controlling the shape of the curve.
- `β`: Offset parameter to shift the curve.

# Returns
- A value between `L` and `1.0` representing the damped effect of stress.

"""
function damped_response_power(x, x0, k, L; α=1.0, β=0.0)
    L + ((1.0 - L) / (1.0 + exp(k * (x / x0)^α + β)))
end

"""
    hill_damped_response(x, x0, k, L; U=1.0)

A Hill function based damped response implementation.

`L + ((U - L) / (1.0 + (x / x0)^k))`

# Arguments
- `x`: The stressor or trigger variable (e.g., soil moisture, temperature, developmental stage).
- `x0`: Midpoint or threshold value where the function output is halfway between `L` and `U`.
- `k`: Steepness of the curve. Higher values make the transition sharper.
- `L`: Lower bound of the function output. For example, `L=0.8` means the maximum reduction is 20%.
- `U`: Upper bound of the function output (default is 1.0).

# Returns
- A value between `L` and `U` representing the damped effect of stress.

"""
function hill_damped_response(x, x0, k, L; U=1.0, ε=AD_EPS)
    # Negative k is common here (e.g. Root_Death age_sen, N/W stress). At x=0
    # (x/x0)^k is Inf and ForwardDiff would produce NaN partials even though the
    # mathematical limit is finite. Evaluate the base strictly above zero and
    # use the branch-free, overflow-safe identity
    #     1/(1 + r^k) = (1 - tanh(k·log(r)/2)) / 2
    # which is valid for either sign of k. For k < 0 and r → 0 the tanh
    # saturates smoothly, so both the value and its derivative stay finite
    # (the naive r^k form overflows to Inf and gives Inf/Inf partials).
    x_safe = max(x, 0.0) + ε
    z = 0.5 * k * log(x_safe / x0)
    return L + (U - L) * 0.5 * (1.0 - tanh(z))
end

"""
    smooth_clamp(x, lo, hi; x_t=0.5, k=8.0)

A smooth approximation to a clamp function that transitions from `lo` to `hi` around a threshold `x_t`.
    Expressed as `lo + (hi - lo) / (1.0 + exp(-k * (x - x_t)))`
"""
smooth_clamp(x, lo, hi; x_t=0.5, k=8.0) = lo + (hi - lo) / (1.0 + exp(-k * (x - x_t)))

"""
    smooth_max(a, b; p=6)

A smooth approximation of `max(a, b)` using the Lehmer mean of order `p`.
As `p → ∞`, this approaches `max(a, b)`. At `p=6`, it is nearly identical
to the maximum while remaining C^∞ smooth — no cusp at the crossover point.

    L_p(a, b) = (a^p + b^p) / (a^(p-1) + b^(p-1))
"""
function smooth_max(a, b; p=6)
    return (a^p + b^p) / (a^(p-1) + b^(p-1) + 1e-10)
end

"""
Maps Latitude (degrees) to a suggested Maturity Group (MG).
Calibrated to the US latitudinal bands:
46°N ≈ MG 0
38°N ≈ MG III
30°N ≈ MG V
"""
function lat_to_mg_global(lat)
    abs_lat = abs(lat)

    # Adjusted Parameters:
    # L (10.0): The maximum Maturity Group (for tropical regions).
    # k (0.18): Steepness calibrated to move 1 MG per ~3.5 degrees lat.
    # x0 (33.0): The latitude where MG is 5.0 (midpoint).
    return 10.0 / (1.0 + exp(0.18 * (abs_lat - 33.0)))
end

"""
    gdd_to_mg(gdd_total)

Maps total seasonal Accumulated GDD (10/30°C method) to a suggested 
Maturity Group (MG).

Reference points:
~2100 GDD ≈ MG 0.5 (far northern regions)
~2700 GDD ≈ MG III (mid-latitude regions)
~3400 GDD ≈ MG VI  (southern regions)
"""
function gdd_to_mg(gdd_total)
    # L (8.0): The practical upper limit for MGs in the US.
    # k (0.003): The growth rate / steepness of the MG transition per GDD.
    # x0 (2800.0): The GDD midpoint where MG is approximately 4.0.

    mg = 8.0 / (1.0 + exp(-0.003 * (gdd_total - 2800.0)))

    # Optional: Clamp to 0.0 for extreme northern edge cases
    return max(0.0, mg)
end

"""
    fao56_pm_et0(Rad, T_avg, T_max, T_min, VPD, Wind, Lat, doy)

FAO-56 Penman-Monteith reference evapotranspiration (mm/day).
Rad in J/m²/day (converted internally to MJ/m²/day ÷1e6).
T_avg/T_max/T_min in °C, VPD in kPa, Wind in m/s, Lat in decimal degrees.
"""
function fao56_pm_et0(Rad, T_avg, T_max, T_min, VPD, Wind, Lat, doy)
    J = doy
    es = 0.6108 * exp(17.27 * T_avg / (T_avg + 237.3))
    Δ = 4098 * es / (T_avg + 237.3)^2
    γ = 0.665e-3 * 101.3
    ea = max(es - VPD, 0.01)
    φ = Lat * π / 180
    dr = 1 + 0.033 * cos(2π * J / 365)
    δ = 0.409 * sin(2π * J / 365 - 1.39)
    ωs = acos(max(-tan(φ) * tan(δ), -1.0))
    ωs = min(ωs, π)
    Gsc = 0.0820
    Ra = (24 * 60 / π) * Gsc * dr * (ωs * sin(φ) * sin(δ) + cos(φ) * cos(δ) * sin(ωs))
    Rs_mj = Rad / 1e6
    Rns = 0.77 * Rs_mj
    Rso = 0.75 * Ra
    Rs_ratio = min(max(Rs_mj / Rso, 0.3), 1.0)
    T_max_K = T_max + 273.16
    T_min_K = T_min + 273.16
    Rnl =
        4.903e-9 *
            ((T_max_K^4 + T_min_K^4) / 2) *
            (0.34 - 0.14 * sqrt(ea)) *
            (1.35 * Rs_ratio - 0.35)
    Rn = max(Rns - Rnl, 0)
    Wind_2m = Wind * 0.75
    rad_term = 0.408 * Δ * Rn
    aero_term = γ * (900 / (T_avg + 273.0)) * Wind_2m * max(VPD, 0.01)
    denom = Δ + γ * (1 + 0.34 * Wind_2m)
    return (rad_term + aero_term) / max(denom, 0.01)
end

"""
    smooth_min(a, b, θ)

Quadratic smooth minimum (smooth approximation to `min(a, b)`).

`smooth_min(a, b, θ) = (a + b - √((a+b)² - 4θ·a·b)) / (2θ)`

- `θ = 1`: exact minimum
- `θ = 0`: zero  
- `θ ∈ (0, 1)`: smooth approximation above the minimum

Used for co-limitation of photosynthetic rates in Farquhar/Collatz models.
Returns `a` (fallback) when `θ ≤ 0` or the radicand is non-positive.
"""
function smooth_min(a, b, θ; ε=1e-12)
    return ifelse(
        θ > 0 && a >= 0 && b >= 0,
        let
            s = a + b
            d = s^2 - 4θ * a * b
            d_safe = ifelse(d < 0, 0.0, d)
            (s - sqrt_safe(d_safe)) / (2θ + ε)
        end,
        a,
    )
end

"""
    arrhenius(f25, Ea, T)

Arrhenius temperature response function.

`f(T) = f₂₅ × exp(Ea × (T − 298) / (R × T × 298))`

Parameters:
- `f25`: Rate at 25°C
- `Ea`: Activation energy (J/mol)  
- `T`: Leaf temperature (K)

Returns the temperature-scaled value.
"""
function arrhenius(f25, Ea, T)
    R = 8.314
    return f25 * exp(Ea * (T - 298.0) / (R * T * 298.0))
end

"""
    peaked_arrhenius(f25, Ea, Hd, ΔS, T)

Peaked (modified) Arrhenius temperature response with high-temperature
deactivation.

`f(T) = f₂₅ × exp(Ea·(T−298)/(R·T·298)) × (1+exp((298·ΔS−Hd)/(R·298))) / (1+exp((T·ΔS−Hd)/(R·T)))`

Parameters:
- `f25`: Rate at 25°C
- `Ea`: Activation energy (J/mol)
- `Hd`: Deactivation energy (J/mol)
- `ΔS`: Entropy term (J/mol/K)
- `T`: Leaf temperature (K)

Common values for C3: Ea_Vcmax≈58320, Hd_Vcmax≈150000, ΔS_Vcmax≈490
"""
function peaked_arrhenius(f25, Ea, Hd, ΔS, T)
    R = 8.314
    exp_term = exp(Ea * (T - 298.0) / (R * T * 298.0))
    num = 1.0 + exp((298.0 * ΔS - Hd) / (R * 298.0))
    den = 1.0 + exp((T * ΔS - Hd) / (R * T))
    return f25 * exp_term * num / den
end

"""
    aerodynamic_resistance(Wind, crop_height)

Aerodynamic resistance (s/m) for the Penman-Monteith equation,
computed from wind speed at 10m and crop height.

Uses the log-profile formula (FAO56 Eq. 4):
`r_a = ln((z_w−d)/z_om) · ln((z_w−d)/z_oh) / (k² · u_z)`

Parameters:
- `d = 0.67 · h` (zero-plane displacement)
- `z_om = 0.123 · h` (roughness length for momentum)
- `z_oh = 0.0123 · h` (roughness length for heat/vapor)
- `z_w = 10.0` (wind measurement height, m)
- `k = 0.41` (von Kármán constant)
"""
function aerodynamic_resistance(Wind, crop_height)
    return ifelse(
        crop_height <= 0.01,
        208.0 / max(Wind * 0.75, 0.1),
        begin
            d = 0.67 * crop_height
            z_om = 0.123 * crop_height
            z_oh = 0.1 * z_om
            k = 0.41
            z_w = 10.0
            z_eff = max(z_w - d, 0.01)
            ln_zm = log(z_eff / max(z_om, 0.001))
            ln_zh = log(z_eff / max(z_oh, 0.0001))
            ln_zm * ln_zh / (k^2 * max(Wind, 0.1))
        end,
    )
end

"""
    penman_monteith_etc(Rad, T_avg, T_max, T_min, VPD, Wind, Lat, doy, r_s, r_a)

Generalized Penman-Monteith evapotranspiration (mm/day) with variable
surface resistance `r_s` (s/m) and aerodynamic resistance `r_a` (s/m).

Same meteorological calculations as `fao56_pm_et0` but accepts arbitrary
`r_s` and `r_a` instead of the fixed grass reference values (r_s=70, r_a=208/u₂).
"""
function penman_monteith_etc(Rad, T_avg, T_max, T_min, VPD, Wind, Lat, doy, r_s, r_a)
    J = doy
    es = 0.6108 * exp(17.27 * T_avg / (T_avg + 237.3))
    Δ = 4098 * es / (T_avg + 237.3)^2
    γ = 0.665e-3 * 101.3
    ea = max(es - VPD, 0.01)
    φ = Lat * π / 180
    dr = 1 + 0.033 * cos(2π * J / 365)
    δ = 0.409 * sin(2π * J / 365 - 1.39)
    ωs = acos(max(-tan(φ) * tan(δ), -1.0))
    ωs = min(ωs, π)
    Gsc = 0.0820
    Ra = (24 * 60 / π) * Gsc * dr * (ωs * sin(φ) * sin(δ) + cos(φ) * cos(δ) * sin(ωs))
    Rs_mj = Rad / 1e6
    Rns = 0.77 * Rs_mj
    Rso = 0.75 * Ra
    Rs_ratio = min(max(Rs_mj / Rso, 0.3), 1.0)
    T_max_K = T_max + 273.16
    T_min_K = T_min + 273.16
    Rnl =
        4.903e-9 *
            ((T_max_K^4 + T_min_K^4) / 2) *
            (0.34 - 0.14 * sqrt(ea)) *
            (1.35 * Rs_ratio - 0.35)
    Rn = max(Rns - Rnl, 0)
    Wind_2m = Wind * 0.75
    rad_term = 0.408 * Δ * Rn
    aero_term = γ * (900 / (T_avg + 273.0)) * Wind_2m * max(VPD, 0.01)
    denom = Δ + γ * (1 + r_s / max(r_a, 1.0))
    return (rad_term + aero_term) / max(denom, 0.01)
end

"""
    k_drain_func(sand, clay, om)

Calculates the drainage coefficient based on soil texture and organic matter content.

# Arguments
- `sand`: Percentage of sand in the soil.
- `clay`: Percentage of clay in the soil.
- `om`: Organic matter content in the soil.

# Returns
- A drainage coefficient value clamped between 20.0 and 80.0.
"""
function k_drain_func(sand, clay, om)
    # Base drainage at 15% sand, 25% clay
    base = 45.0
    # Higher sand increases permeability; higher clay decreases it
    texture_mod = (sand / 15.0) - (clay / 25.0)
    # OM helps structure, slightly increasing macropore flow
    om_mod = (om / 3.0)

    return clamp(base * (1.0 + 0.3 * texture_mod + 0.1 * om_mod), 20.0, 80.0)
end

"""
    alpha_rad_func(sand, clay, om, W_surface; base_alpha=0.15)

Calculates a dynamic soil heating coefficient (C per MJ/m2) based on soil texturing, 
organic matter, and current surface soil moisture.
"""
function alpha_rad_func(sand, clay, om, W_surface; base_alpha=0.15)
    # 1. Normalize your components (percentages normalized to 0.0-1.0)
    f_sand = sand / 100.0
    f_clay = clay / 100.0
    f_om = om / 100.0

    # 2. Thermal Capacity Index (dimensionless scaling factor)
    # Sand lowers the capacity (increases heating), Clay/OM drastically increase it.
    # W_surface introduces dynamic damping—wet soils resist heating via sensible heat partitioning.
    thermal_capacity_index =
        1.0 - (0.3 * f_sand) + (0.6 * f_clay) + (2.0 * f_om) + (1.5 * W_surface)

    # 3. Scale the base alpha inversely to the thermal capacity index
    # We use a safe floor to ensure alpha never drops to an unrealistic 0 under waterlogged conditions
    alpha_calc = base_alpha / max(0.4, thermal_capacity_index)

    return alpha_calc
end

"""
    PhenologySystemSoybean(; name, t)

Soybean phenology ODE system. Tracks development stage (DVS) from emergence
through maturity using Growing Degree Days (GDD) with a base/cap temperature
model. `λ_mat` splits the seasonal thermal-time budget into vegetative
(`TSUM1`) and reproductive (`TSUM2`) phases.

Soybean is photoperiod-sensitive: `f_photo` (via `P_sens`, `P_crit`) modulates
development inside the `DVS_photo_on`–`DVS_photo_off` window. DVS = 1 is
flowering and DVS = 2 is physiological maturity.
"""
function PhenologySystemSoybean(; name, t)
    @variables begin
        DVS(t) = 0.0, [description = "Development stage of the soybean canopy: 0 at emergence, 1 at flowering, 2 at physiological maturity; integrates the temperature-driven GDD rate scaled by the effective photoperiod factor."]
        T_avg(t), [description = "Daily mean air temperature in degrees Celsius at model time t, sampled from the shared temperature interpolant shifted by the planting day d0."]
        T_max(t), [description = "Daily maximum air temperature in degrees Celsius from the shared temperature interpolant."]
        T_min(t), [description = "Daily minimum air temperature in degrees Celsius from the shared temperature interpolant."]
        T_day(t), [description = "Estimated daytime air temperature in degrees Celsius, T_max minus a quarter of the diurnal range."]
        DayLength(t), [description = "Day length in hours, read from the shared daylength interpolant and converted from seconds."]
    end
    @variables begin
        f_photo(t), [description = "Photoperiod response factor for soybean development: a Hill-type response of day length to the critical photoperiod P_crit, floored at f_min so development never stalls completely."]
        f_photo_eff(t), [description = "Effective photoperiod factor actually applied to the development rate: f_photo inside the sensitive window and 1 outside it; soybean is photoperiod-sensitive, corn is day-neutral."]
        photo_window(t), [description = "Smooth 0-to-1 window that opens between DVS_photo_on and DVS_photo_off, restricting photoperiod sensitivity to the early reproductive phase."]
    end
    # Smooth maturity clock: integral of a sigmoid around DVS_mat. At t_end,
    # t_end - t_mat is a differentiable proxy for the time DVS reaches maturity.
    @variables t_mat(t) = 0.0 [description = "Smooth maturity clock: the time integral of a sigmoid centred on DVS_mat, so that t_end minus t_mat is an AD-friendly proxy for days until maturity."]
    @parameters T_base = 10.0 [description = "Base temperature in degrees Celsius (10 for soybean) below which growing degree days do not accumulate."]
    @parameters T_opt_gdd = 30.0 [description = "GDD cap temperature in degrees Celsius (30 for soybean): the daily maximum is capped here before the development rate is computed, so the daily cap agrees with the seasonal GDD budget passed in as `gdd`."]
    @parameters begin
        DVS_mat = 1.9, [description = "Development stage treated as physiological maturity (1.9), used by the maturity clock and by the harvest gating of grain biomass."]
        k_mat = 80.0, [description = "Steepness of the sigmoid maturity clock around DVS_mat."]
    end
    @parameters begin
        Lat
        d0
        gdd
        P0 = 16.4, [description = "Base critical photoperiod in hours for the maturity-group response, referenced to 45 degrees latitude."]
    end
    @parameters begin
        f_min = 0.7, [description = "Lower bound of the photoperiod response factor (0.7), the worst-case relative development rate under very long or very short days."]
        P_sens = 2.5, [tunable = true; bounds = (2.0, 3.0); description = "Photoperiod sensitivity, i.e. the steepness of the f_photo Hill curve; tunable for soybean within bounds 2.0 to 3.0."]
        λ_mat = 0.45, [tunable = true; bounds = (0.42, 0.55); description = "Fraction of the seasonal GDD budget spent in the vegetative phase (TSUM1); the remainder is the reproductive phase (TSUM2). Tunable within 0.42 to 0.55."]
        λ_pc = 0.5, [description = "Latitude slope of the critical photoperiod: P_crit equals P0 minus lambda_pc times (45 minus latitude), so southern sites flower under shorter days."]
        DVS_photo_on = 0.2, [description = "Development stage at which the photoperiod-sensitive window opens (0.2)."]
        DVS_photo_off = 0.65, [description = "Development stage at which the photoperiod-sensitive window closes (0.65)."]
    end

    @parameters (p_temp::LinearInterpolation)(..)
    @parameters (p_temp_max::LinearInterpolation)(..)
    @parameters (p_temp_min::LinearInterpolation)(..)
    @parameters (p_daylength::LinearInterpolation)(..)

    D = Differential(t)

    # gdd is the seasonal GDD budget for the site
    TSUM_total = gdd

    # Use λ_mat to decide how much of that time is spent in Vegetative (TSUM1)
    # vs Reproductive (TSUM2) stages.
    # Typically, TSUM1 is ~40-45% of total time.
    TSUM1_adj = TSUM_total * λ_mat
    TSUM2_adj = TSUM_total * (1.0 - λ_mat)

    # As latitude decreases (moving south), farmers use higher Maturity Groups,
    # which have lower critical photoperiods (stay vegetative longer under long days).
    P_crit = P0 - λ_pc * (45.0 - Lat)

    eqs = [
        T_avg ~ eval_itp(p_temp, t + d0),
        T_max ~ eval_itp(p_temp_max, t + d0),
        T_min ~ eval_itp(p_temp_min, t + d0),
        # Estimate the temperature while the sun is actually up
        T_day ~ T_max - 0.25 * (T_max - T_min),
        DayLength ~ eval_itp(p_daylength, t + d0) / 3600.0, # Convert sec to hours

        # 3. Photoperiod Factor (symmetric: accelerates in north, slows in south)
        f_photo ~ hill_damped_response(DayLength, P_crit, P_sens, f_min; U=2.0 - f_min),

        # 4. Photoperiod sensitive window (DVS_photo_on to DVS_photo_off).
        # Negative slopes make each sigmoid rise/fall in the right direction:
        # the window is ~1 for DVS in (DVS_photo_on, DVS_photo_off) and ~0
        # outside. Positive slopes would give a falling sigmoid times another
        # falling sigmoid, which never opens, so both slopes are negative.
        photo_window ~
            damped_response(DVS, DVS_photo_on, -20.0, 0.0) *
            (1.0 - damped_response(DVS, DVS_photo_off, -20.0, 0.0)),

        # 5. Effective photoperiod: only active inside sensitive window
        f_photo_eff ~ 1.0 + photo_window * (f_photo - 1.0),
    ]

    # 6. Final Development Rate
    dvs_rate = let
        # Standard daily GDD rate with base and cap temperatures:
        #   GDD = max(0, (min(Tmax, T_cap) + max(Tmin, T_base)) / 2 - T_base)
        # where T_cap = T_opt_gdd = 30°C for soybean
        gdd_rate = max(
            0.0, ((min(T_max, T_opt_gdd) + max(T_min, T_base)) / 2.0) - T_base
        )
        # Smooth switch at DVS 1.0 (Flowering)
        sw = 1.0 / (1.0 + exp(100.0 * (DVS - 1.0)))
        sw * gdd_rate * f_photo_eff / TSUM1_adj + (1.0 - sw) * gdd_rate / TSUM2_adj
    end
    push!(eqs, D(DVS) ~ dvs_rate)
    push!(eqs, D(t_mat) ~ 1.0 / (1.0 + exp(-k_mat * (DVS - DVS_mat))))

    return System(eqs, t; name=name)
end

# ── Symbol descriptions ──────────────────────────────────────────────────────
# Every unknown, observed and parameter carries its prose description as MTK
# metadata at its declaration site (`[description = "..."]`, alongside any
# `tunable`/`bounds` metadata) so every symbol is self-documenting on the compiled system.
"""
    PhenologySystemCorn(; name, t)

Corn phenology ODE system. Same DVS 0→2 convention as soybean (DVS = 1 is
silking/anthesis, DVS = 2 is physiological maturity) and the same GDD-based
development rate, but **day-neutral**: US Corn Belt hybrids do not respond to
photoperiod for maturity, so `f_photo_eff ≡ 1.0` and development is pure GDD.

`P_sens` and the photoperiod diagnostic equations are retained as non-tunable
declarations so `PhenologySystemCorn` and `PhenologySystemSoybean` share the
same parameter signature. They have no effect on DVS for corn.
"""
function PhenologySystemCorn(; name, t)
    @variables begin
        DVS(t) = 0.0, [description = "Development stage of the corn canopy: 0 at emergence, 1 at silking or anthesis, 2 at physiological maturity; integrates the temperature-driven GDD rate (day-neutral)."]
        T_avg(t), [description = "Daily mean air temperature in degrees Celsius at model time t, sampled from the shared temperature interpolant shifted by the planting day d0."]
        T_max(t), [description = "Daily maximum air temperature in degrees Celsius from the shared temperature interpolant."]
        T_min(t), [description = "Daily minimum air temperature in degrees Celsius from the shared temperature interpolant."]
        T_day(t), [description = "Estimated daytime air temperature in degrees Celsius, T_max minus a quarter of the diurnal range."]
        DayLength(t), [description = "Day length in hours, read from the shared daylength interpolant and converted from seconds; diagnostic for corn, which is day-neutral."]
    end
    @variables begin
        f_photo(t), [description = "Photoperiod response diagnostic: a Hill-type response of day length to the critical photoperiod P_crit; computed for diagnostics only and never applied to corn development."]
        f_photo_eff(t), [description = "Effective photoperiod factor applied to the development rate; identically 1.0 for corn because US Corn Belt hybrids are day-neutral, so development is pure GDD."]
        photo_window(t), [description = "Photoperiod-sensitive window diagnostic between DVS_photo_on and DVS_photo_off; kept live so latitude and photoperiod parameters remain in the compiled system, with no effect on corn DVS."]
    end
    @variables t_mat(t) = 0.0 [description = "Smooth maturity clock: the time integral of a sigmoid centred on DVS_mat, so that t_end minus t_mat is an AD-friendly proxy for days until maturity."]
    @parameters T_base = 8.0 [description = "Base temperature in degrees Celsius (8 for corn) below which growing degree days do not accumulate."]
    @parameters T_opt_gdd = 34.0 [description = "GDD cap temperature in degrees Celsius (34 for corn): the daily maximum is capped here before the development rate is computed."]
    @parameters begin
        DVS_mat = 1.9, [description = "Development stage treated as physiological maturity (1.9), used by the maturity clock and by the harvest gating of grain biomass."]
        k_mat = 80.0, [description = "Steepness of the sigmoid maturity clock around DVS_mat."]
    end
    @parameters begin
        Lat
        d0
        gdd
        P0 = 16.4, [description = "Base critical photoperiod in hours for the maturity-group response, referenced to 45 degrees latitude; diagnostic for corn."]
    end
    @parameters begin
        f_min = 0.7, [description = "Lower bound of the photoperiod response diagnostic (0.7); has no effect on corn development."]
        # Day-neutral: no effect on DVS. Kept non-tunable for cross-crop signature consistency.
        P_sens = 2.5, [tunable = false; bounds = (2.0, 3.0); description = "Photoperiod sensitivity parameter retained for cross-crop parameter-signature consistency; non-tunable and without effect on corn development."]
        λ_mat = 0.45, [tunable = true; bounds = (0.42, 0.55); description = "Fraction of the seasonal GDD budget spent in the vegetative phase (TSUM1); the remainder is the reproductive phase (TSUM2). Tunable within 0.42 to 0.55."]
        λ_pc = 0.5, [description = "Latitude slope of the critical photoperiod: P_crit equals P0 minus lambda_pc times (45 minus latitude); diagnostic for day-neutral corn."]
        DVS_photo_on = 0.2, [description = "Development stage at which the photoperiod-sensitive window would open (0.2); diagnostic for day-neutral corn."]
        DVS_photo_off = 0.65, [description = "Development stage at which the photoperiod-sensitive window would close (0.65); diagnostic for day-neutral corn."]
    end

    @parameters (p_temp::LinearInterpolation)(..)
    @parameters (p_temp_max::LinearInterpolation)(..)
    @parameters (p_temp_min::LinearInterpolation)(..)
    @parameters (p_daylength::LinearInterpolation)(..)

    D = Differential(t)

    TSUM_total = gdd
    TSUM1_adj = TSUM_total * λ_mat
    TSUM2_adj = TSUM_total * (1.0 - λ_mat)

    P_crit = P0 - λ_pc * (45.0 - Lat)

    eqs = [
        T_avg ~ eval_itp(p_temp, t + d0),
        T_max ~ eval_itp(p_temp_max, t + d0),
        T_min ~ eval_itp(p_temp_min, t + d0),
        T_day ~ T_max - 0.25 * (T_max - T_min),
        DayLength ~ eval_itp(p_daylength, t + d0) / 3600.0,

        # Diagnostic only (see docstring): no effect on f_photo_eff below.
        f_photo ~ hill_damped_response(DayLength, P_crit, P_sens, f_min; U=2.0 - f_min),
        photo_window ~
            damped_response(DVS, DVS_photo_on, 20.0, 0.0) *
            (1.0 - damped_response(DVS, DVS_photo_off, 20.0, 0.0)),

        # Day-neutral: development is pure GDD.
        f_photo_eff ~ 1.0,
    ]

    dvs_rate = let
        gdd_rate = max(
            0.0, ((min(T_max, T_opt_gdd) + max(T_min, T_base)) / 2.0) - T_base
        )
        sw = 1.0 / (1.0 + exp(100.0 * (DVS - 1.0)))
        sw * gdd_rate * f_photo_eff / TSUM1_adj + (1.0 - sw) * gdd_rate / TSUM2_adj
    end
    push!(eqs, D(DVS) ~ dvs_rate)
    push!(eqs, D(t_mat) ~ 1.0 / (1.0 + exp(-k_mat * (DVS - DVS_mat))))

    return System(eqs, t; name=name)
end

"""
    AssimilationSystem(; name, t)

Canopy assimilation ODE system. Models gross photosynthesis using a
Farquhar-type biochemical model scaled to canopy level via LAI and the
extinction coefficient `k_bl_base`. Shared by both crops; `k_bl_base`
defaults to 0.5 (soybean spherical canopy) and is overridden to 0.35
for corn (erectophile canopy) via `PMAP[:corn]`.
"""
function AssimilationSystem(; name, t)
    @variables begin
        A_gross(t), [description = "Gross canopy photosynthesis per day, from a five-point Gaussian sunlit/shaded canopy integration gated by the nitrogen, heat, maturity, water-times-VPD and anoxia stress factors; zero when the sun is below the horizon."]
        LAI(t), [description = "Leaf area index copied from the biomass subsystem; scales light interception, canopy conductance and evaporation."]
        DVS(t), [description = "Development stage copied from the phenology subsystem through PlantSystem connections."]
        Rad(t), [description = "Global solar radiation per day in joules per square metre from the shared radiation interpolant."]
        Rad_diff(t), [description = "Diffuse solar radiation per day in joules per square metre from the shared diffuse-radiation interpolant."]
        WSTF(t), [description = "Water stress factor (0 to 1) copied from the water-stress subsystem; enters both the combined stress term and canopy conductance."]
        T_avg(t), [description = "Daily mean air temperature in degrees Celsius from the shared temperature interpolant."]
        T_max(t), [description = "Daily maximum air temperature in degrees Celsius from the shared temperature interpolant."]
        T_min(t), [description = "Daily minimum air temperature in degrees Celsius from the shared temperature interpolant."]
        T_day(t), [description = "Estimated daytime air temperature in degrees Celsius, T_max minus a quarter of the diurnal range."]
        NSTF(t), [description = "Nitrogen stress factor (0 to 1) copied from the nitrogen subsystem, used to build the nitrogen stress term of Amax."]
        VPD(t), [description = "Vapour pressure deficit in kilopascals from the shared VPD interpolant."]
        VSF(t), [description = "Vapour pressure deficit stress factor: a Hill response of VPD above VPD_crit, floored at L_vsf, damping photosynthesis on dry days."]
        HSF(t), [description = "Heat and cold stress factor on Amax: the product of a cold damping below tcold and a heat response above the 30 degree daytime threshold."]
        DVSF(t), [description = "Development-stage stress factor that damps Amax as the crop approaches maturity."]
        Φ_s(t), [description = "Combined water and VPD stress factor, a power mean of WSTF_eff and VSF with exponent k_σ, multiplying canopy assimilation."]
        Φ_n(t), [description = "Nitrogen stress factor on Amax: a Hill response of NSTF above the threshold ns_t, floored at L_nstf."]
        Φ_anoxia(t), [description = "Waterlogging anoxia stress factor on Amax: full while root-zone saturation stays below 0.7 and damped down to 0.3 under a severe flood."]
        θ_sat_root(t), [description = "Root-zone saturation index (0 at field capacity, 1 at saturation) copied from the soil subsystem; drives the anoxia stress."]
    end
    @variables begin
        G_c(t), [description = "Canopy conductance built from reference stomatal conductance, LAI and VPD stress, floored at 1e-10; feeds the Penman-Monteith evapotranspiration term."]
        r_s(t), [description = "Canopy surface resistance in seconds per metre for the Penman-Monteith ET term, the reciprocal of canopy conductance times a unit conversion."]
    end
    # --- Solar Geometry Variables ---
    @variables begin
        doy(t), [description = "Day of year: the planting day d0 plus model time t."]
        daylength_sec(t), [description = "Day length in seconds from the shared interpolant; converts instantaneous leaf rates into daily canopy totals."]
        sinβ(t), [description = "Sine of the solar elevation angle reconstructed from the shared solar-geometry interpolants and the hour of day; assimilation is set to zero when it falls below 0.01 at night."]
        hod(t), [description = "Hour of day (0 to 24) taken from the fractional part of model time; drives the phase of the solar-geometry terms."]
    end
    xs = [0.0469101, 0.237318, 0.5, 0.762682, 0.953089]
    ws = [0.1184635, 0.239314, 0.284444, 0.239314, 0.1184635]

    # Physical & Light Parameters
    @parameters begin
        # k = 0.8
        σ = 0.15, [description = "Leaf scattering coefficient of the canopy radiative transfer model."]
        k_df = 0.715, [description = "Extinction coefficient for diffuse radiation inside the canopy."]
        ρ_df = 0.0507, [description = "Leaf reflectance to diffuse radiation in the canopy radiative transfer model."]
        Amax = 1.3, [tunable = true; bounds = (1.0, 1.75); description = "Potential light-saturated photosynthesis rate before the stress multipliers; tunable within bounds 1.0 to 1.75."]
        eff = 1.2e-2, [tunable = false; bounds = (1.0e-2, 1.35e-2); description = "Light-use efficiency of the leaf response: the exponent coefficient in the rectangular hyperbola 1 minus exp of minus eff times intensity over Amax_eff."]
        Ca = 420.0, [description = "Ambient CO2 concentration in parts per million used in the CO2 fertilisation multiplier."]
        CO2_k = 350.0, [tunable = false; bounds = (50.0, 500.0); description = "Half-saturation constant in parts per million of the CO2 fertilisation response."]
        CO2_ref = 420.0, [tunable = false; description = "Reference CO2 concentration in parts per million that normalises the CO2 multiplier to one at its baseline."]
        g_s_ref = 0.3, [tunable = false; description = "Reference stomatal conductance per unit leaf area index used to assemble canopy conductance."]
        k_bl_base = 0.5,
        [
            tunable = false;
            bounds = (0.3, 0.7);
            description = "Leaf angle distribution: 0.5 spherical (soy), ~0.35 erectophile (corn)"
        ]
    end
    # Stress Parameters
    @parameters begin
        VPD_crit = 1.5, [tunable = true; bounds = (1.0, 2.5); description = "Vapour pressure deficit in kilopascals at which VSF is half maximal; tunable within bounds 1.0 to 2.5."]
        k_vsf = 2.0, [description = "Steepness of the vapour pressure deficit stress Hill response VSF."]
        L_vsf = 0.5, [description = "Floor of the vapour pressure deficit stress factor VSF."]
        l_wstf_base = 0.12, [tunable = false; bounds = (0.05, 0.25); description = "Base value of the effective water-stress floor before soil texture adjustment."]
        l_wstf_clay = 0.40, [tunable = false; bounds = (0.00, 0.60); description = "Clay-content term added to the water-stress floor, per percent clay in the soil."]
        l_wstf_sand = 0.08, [tunable = false; bounds = (0.00, 0.20); description = "Sand-content term subtracted from the water-stress floor, per percent sand in the soil."]
        k_hsf = 0.8, [tunable = true; bounds = (0.5, 4.0); description = "Steepness of the heat and cold stress responses inside HSF."]
        L_hsf = 0.5, [tunable = true; bounds = (0.2, 0.7); description = "Floor of the heat and cold stress factor HSF: the fraction of Amax retained under extreme temperatures."]
        tcold = 18.0, [tunable = true; bounds = (12.0, 24.0); description = "Cold threshold in degrees Celsius daytime above which the cold branch stops damping Amax; tunable within bounds 12 to 24."]
        hs_t = 1.0, [description = "Heat-stress onset scalar: the warming branch of HSF is centred at hs_t times 30 degrees Celsius."]
        L_nstf = 0.15, [tunable = true; bounds = (0.1, 0.5); description = "Floor of the nitrogen stress factor Phi_n."]
        ns_t = 0.35, [description = "Nitrogen stress threshold: NSTF at which Phi_n is half maximal."]
        k_nstf = 3.0, [description = "Steepness of the nitrogen stress Hill response Phi_n."]
    end
    @parameters begin
        k_wstf = 2.0, [tunable = true; bounds = (1.0, 4.0); description = "Steepness of the water stress Hill response that feeds the combined stress term; tunable within bounds 1.0 to 4.0."]
        ws_t = 0.3, [tunable = true; bounds = (0.25, 0.5); description = "Water stress threshold: WSTF at which the water stress term entering Phi_s is half maximal."]
        k_σ = 4.0, [tunable = false; bounds = (1.0, 10.0); description = "Exponent of the power mean combining water and VPD stress into Phi_s; larger values approximate a minimum."]
    end

    @parameters begin
        d0 # Start Day of Planting (Days since Jan 1)
    end

    @parameters sand clay

    # Interpolations
    @parameters (p_temp::LinearInterpolation)(..)
    @parameters (p_temp_max::LinearInterpolation)(..)
    @parameters (p_temp_min::LinearInterpolation)(..)
    @parameters (p_rad::LinearInterpolation)(..)
    @parameters (p_rad_diff::LinearInterpolation)(..)
    @parameters (p_vpd::LinearInterpolation)(..)
    @parameters (p_ss::LinearInterpolation)(..)
    @parameters (p_cc::LinearInterpolation)(..)
    @parameters (p_daylength::LinearInterpolation)(..)

    function canopy_assimilation(ϕ_dir, ϕ_diff, sβ, Amax_eff, k_bl_base)
        # Physics Constants
        # Note: k_bl (extinction of direct beam) is 0.5 / sinβ for spherical leaf dist
        # We use max(sβ, 0.01) to prevent DivisionByZero at night
        sβ_safe = max(sβ, 0.01)
        k_bl = k_bl_base / sβ_safe
        k_prime = k_bl * sqrt_safe(1.0 - σ)
        ρ = (1 - sqrt_safe(1 - σ)) / (1 + sqrt_safe(1 - σ))
        ρ_c = ρ * 2 / (1 + 1.1 * sβ_safe) # Goudriaan standard uses 1.1

        # Daily Assimilation via 5-point Gaussian Integration
        # We manually sum to avoid "ArgumentError: invalid index: _1"
        A_sum = 0.0
        # Guard: LAI<0 (transient D(LAI) undershoot) must not produce a
        # negative canopy depth L — negative L makes I_scat hugely negative
        # via exp(-k_bl*L) = exp(+huge) and overflows A_gross to -1e245.
        # max(LAI, 0.0) is IEEE-exact identity for valid states (LAI >= 0).
        lai_safe = max(LAI, 0.0)

        for i in 1:5
            L = xs[i] * lai_safe
            # Sunlit fraction at depth L (Beer's law for direct beam)
            f_sun = exp(-k_bl * L)

            # Intensity components at depth L
            I_df = ϕ_diff * k_df * (1 - ρ_df) * exp(-k_df * L)
            I_av = ϕ_dir * k_prime * (1 - ρ_c) * exp(-k_prime * L)

            # Shaded leaves: Diffuse + Scattered Direct
            # Scat = Total Direct - Unscattered Direct
            I_scat = I_av - (exp(-k_bl * L) * ϕ_dir * k_bl * (1 - σ))
            I_shaded = I_df + I_scat

            # Sunlit leaves: Shaded component + direct beam
            # The direct beam intensity is constant (on sun-facing leaves)
            I_direct_beam = ϕ_dir * k_bl * (1 - σ)
            I_sunlit = I_shaded + I_direct_beam

            # Instantaneous assimilation at point i, weighted by sunlit/shaded fractions
            A_sun = 1.0 - exp(-eff * I_sunlit / Amax_eff)
            A_sha = 1.0 - exp(-eff * I_shaded / Amax_eff)
            A_sum += ws[i] * (f_sun * A_sun + (1.0 - f_sun) * A_sha)
        end

        A_tot = A_sum * lai_safe * Amax_eff
        return A_tot * 1e-6 * daylength_sec
    end

    CO2_mult = (Ca / (Ca + CO2_k)) * ((CO2_ref + CO2_k) / CO2_ref)

    eqs = [
        Rad ~ eval_itp(p_rad, t + d0),
        Rad_diff ~ eval_itp(p_rad_diff, t + d0),
        T_avg ~ eval_itp(p_temp, t + d0),
        T_max ~ eval_itp(p_temp_max, t + d0),
        T_min ~ eval_itp(p_temp_min, t + d0),
        T_day ~ T_max - 0.25 * (T_max - T_min),
        VPD ~ eval_itp(p_vpd, t + d0),

        # --- STRESS FACTORS ---
        Φ_n ~ hill_damped_response(NSTF, ns_t, -k_nstf, L_nstf),
        HSF ~ let
            phi_cold = damped_response(T_day, tcold, -k_hsf, L_hsf)
            phi_heat = damped_response(T_day, hs_t * 30.0, k_hsf, L_hsf)
            phi_cold * phi_heat
        end,
        DVSF ~ damped_response(DVS, 2.0, 4.0, 0.0),
        let
            L_wstf_eff = clamp(
                l_wstf_base + l_wstf_clay * (clay / 100.0) - l_wstf_sand * (sand / 100.0),
                0.01,
                0.60,
            )
            WSTF_eff = hill_damped_response(WSTF, ws_t, -k_wstf, L_wstf_eff)
            [
                VSF ~ hill_damped_response(VPD, VPD_crit, k_vsf, L_vsf),
                Φ_s ~ (2^(1 / k_σ) * WSTF_eff * VSF / (WSTF_eff^k_σ + VSF^k_σ)^(1 / k_σ)),
            ]
        end...,
        # Waterlogging (anoxia) stress based on root zone relative wetness.
        # Anoxia starts clamping assimilation as θ_sat_root climbs past 0.7 (70% saturated macro-pores)
        # It can drop Amax down to a lower bound of 0.30 (70% reduction) during a severe flood.
        Φ_anoxia ~ hill_damped_response(θ_sat_root, 0.7, 4.0, 0.3),

        # Solar Geometry
        doy ~ d0 + t,
        hod ~ (t - floor(t)) * 24,
        daylength_sec ~ eval_itp(p_daylength, t + d0),
        sinβ ~ eval_itp(p_ss, t + d0) + eval_itp(p_cc, t + d0) * cos(2π * (hod + 12) / 24),
        A_gross ~ let Amax_eff = Amax * Φ_n * HSF * DVSF * CO2_mult
            ifelse(
                sinβ > 0.01,
                Φ_s *
                    Φ_anoxia *
                    canopy_assimilation(
                        (0.4 * (Rad - Rad_diff)) / daylength_sec,
                        0.6 * Rad_diff / daylength_sec,
                        sinβ,
                        Amax_eff,
                        k_bl_base,
                    ),
                0.0,
            )
        end,

        # Canopy conductance and resistance for Penman-Monteith ET
        G_c ~ max(g_s_ref * LAI * VSF, 1e-10),
        r_s ~ 1.0 / (G_c * 0.0240 + 1e-10),
    ]
    return System(eqs, t; name=name)
end

"""
    RespirationSystem(; name, t, resp_tunable=false)

Maintenance respiration ODE system. Computes `R_m` from tissue biomass
(W_lv, W_st, W_so, W_rt) and temperature using a Q₁₀ relationship.
Shared by both soybean and corn models.

With `resp_tunable=true` (corn only) the four tissue coefficients
`k_lv/k_st/k_so/k_rt` and `Q10` are exposed as tunable parameters with
physiological bounds. Respiration is the main carbon cost deciding how
much assimilation reaches yield, so those bounds span a wide range of
plausible tissue maintenance rates. Soybean keeps fixed coefficients.

Corn only: the grain term is a blend
`R_grain = (1-f_grain_resp)·k_so·W_so + f_grain_resp·k_fill·W_so_growth_lag`
between standing-mass maintenance (k_so·W_so) and growth-proportional
maintenance (McCree 1970) on the τ_n-lagged grain C growth rate
(`W_so_growth_lag` = N_demand_d/n_so, connected in PlantSystem — the
instantaneous W_so_growth contains f_so(NPP), which would make NPP an
implicit DAE unknown and produce a mass-matrix system the solver cannot
integrate). `k_fill` is dimensionless (the lag is a rate, kg C/m²/d);
near 1.3 the two forms contribute comparable totals over a season. The
default `f_grain_resp=0` is pure standing-mass maintenance, so the blend
can be switched off entirely. Soybean's R_grain stays purely k_so·W_so
via the f_grain_resp=0 default and its non-tunable metadata.
"""
function RespirationSystem(; name, t, resp_tunable::Bool=false)
    @variables begin
        R_m(t), [description = "Total maintenance respiration per day: tissue coefficients times biomass, summed over leaf, stem, grain and root, times the day-night weighted Q10 factor."]
        T_day(t), [description = "Estimated daytime air temperature in degrees Celsius, T_max minus a quarter of the diurnal range."]
        T_night(t), [description = "Estimated nighttime air temperature in degrees Celsius, T_min plus a quarter of the diurnal range."]
        T_max(t), [description = "Daily maximum air temperature in degrees Celsius from the shared temperature interpolant."]
        T_min(t), [description = "Daily minimum air temperature in degrees Celsius from the shared temperature interpolant."]
        W_lv(t), [description = "Leaf biomass in kilograms of carbon per square metre, copied from the biomass subsystem."]
        W_st(t), [description = "Stem biomass in kilograms of carbon per square metre, copied from the biomass subsystem."]
        W_so(t), [description = "Grain biomass in kilograms of carbon per square metre, copied from the biomass subsystem."]
        W_rt(t), [description = "Root biomass in kilograms of carbon per square metre, copied from the biomass subsystem."]
    end
    @variables DayLength(t) [description = "Day length in hours copied from phenology; weights day versus night respiration in the Q10 temperature response."]  # Passed from Phenology
    @variables W_so_growth_lag(t) [description = "Tau_n-lagged grain carbon growth rate in kilograms of carbon per square metre per day, fed from the nitrogen demand state so the growth-proportional grain respiration term cannot form an algebraic cycle."]  # τ_n-lagged grain C growth RATE [kg C/m²/d]; observed (= N_demand_d/n_so) — no initial value, its t0 is fixed by N_demand_d(0)

    @parameters begin
        Q10 = 2.0, [tunable = resp_tunable; bounds = (1.4, 2.1); description = "Temperature sensitivity of maintenance respiration: the factor by which respiration rises per 10 degrees above the reference; tunable for corn within bounds 1.4 to 2.1, fixed at 2.0 for soybean."]
    end
    @parameters T_ref = 25.0 [description = "Reference temperature in degrees Celsius (25) of the Q10 respiration response."]
    @parameters begin
        # Bounds bracket the defaults (0.01..0.03) and extend down to
        # 0.005, about half the default leaf coefficient.
        k_lv = 0.03, [tunable = resp_tunable; bounds = (0.005, 0.04); description = "Maintenance respiration coefficient of leaf biomass per day at the reference temperature; tunable for corn within bounds 0.005 to 0.04."]
        k_st = 0.015, [tunable = resp_tunable; bounds = (0.005, 0.04); description = "Maintenance respiration coefficient of stem biomass per day at the reference temperature; tunable for corn within bounds 0.005 to 0.04."]
        k_so = 0.01, [tunable = resp_tunable; bounds = (0.005, 0.04); description = "Maintenance respiration coefficient of grain biomass per day at the reference temperature; tunable for corn within bounds 0.005 to 0.04."]
        k_rt = 0.015, [tunable = resp_tunable; bounds = (0.005, 0.04); description = "Maintenance respiration coefficient of root biomass per day at the reference temperature; tunable for corn within bounds 0.005 to 0.04."]
        # Blend fraction of grain maintenance taken from the growth-proportional
        # form instead of standing mass. k_fill is DIMENSIONLESS (it scales a
        # rate: W_so_growth_lag is a τ_n-lagged rate, N_demand_d/n_so, in
        # kg C/m²/d). A value near 1.3 makes the growth-proportional and
        # standing-mass terms contribute comparable totals over a season;
        # 0 → 0.65 → 1.3 → 3.0 spans none → lean → parity →
        # about 2.3× the standing-mass term.
        f_grain_resp = 0.0, [tunable = resp_tunable; bounds = (0.0, 1.0); description = "Blend fraction of grain maintenance taken from the growth-proportional McCree form instead of standing mass; 0 reproduces the original standing-mass model exactly. Tunable for corn within bounds 0 to 1."]
        k_fill = 1.3, [tunable = resp_tunable; bounds = (0.0, 3.0); description = "Dimensionless multiplier on the lagged grain growth rate in the growth-proportional grain respiration term; near 1.3 it matches the magnitude of the standing-mass term. Tunable for corn within bounds 0 to 3."]
    end

    @parameters (p_temp_max::LinearInterpolation)(..)
    @parameters (p_temp_min::LinearInterpolation)(..)
    @parameters d0

    eqs = [
        T_max ~ eval_itp(p_temp_max, t + d0),
        T_min ~ eval_itp(p_temp_min, t + d0),

        # Physics: Estimate the thermal regimes
        T_day ~ T_max - 0.25 * (T_max - T_min),
        T_night ~ T_min + 0.25 * (T_max - T_min),
        let
            # Weighting by daylength (approx. hours/24)
            f_day = DayLength / 24.0
            R_day = Q10^((T_day - T_ref) / 10.0)
            R_night = Q10^((T_night - T_ref) / 10.0)
            # Grain term: f_grain_resp=0 → standing-mass k_so·W_so;
            # f_grain_resp=1 → growth-proportional k_fill·W_so_growth_lag
            # (McCree form on the τ_n-lagged fill rate).
            R_grain =
                (1.0 - f_grain_resp) * k_so * W_so + f_grain_resp * k_fill * W_so_growth_lag

            R_m ~
                (k_lv * W_lv + k_st * W_st + R_grain + k_rt * W_rt) *
                (f_day * R_day + (1.0 - f_day) * R_night)
        end,
    ]
    return System(eqs, t; name=name)
end

"""
    BiomassSystem(; name, t)

Soybean biomass partitioning ODE system. Partitions NPP into leaf, stem,
pod (grain), and root compartments. Uses oil-heavy conversion efficiency
(cvf_so = 0.485). Reproductive stress window at DVS 1.0–1.3 (flowering/pod set).
"""
function BiomassSystem(; name, t)
    @variables begin
        W_lv(t) = 0.001, [description = "Leaf biomass in kilograms of carbon per square metre; integrates leaf partitioning of NPP minus leaf senescence."]
        W_st(t) = 0.0001, [description = "Stem biomass in kilograms of carbon per square metre; integrates the stem share of NPP with no senescence term."]
        W_so(t) = 0.0, [description = "Grain (seed) biomass in kilograms of carbon per square metre; integrates the grain share of NPP and is the yield state."]
        W_rt(t) = 0.001, [description = "Root biomass in kilograms of carbon per square metre; integrates root partitioning of NPP minus root death."]
    end
    # Grain biomass accumulated up to maturity only. With the smooth gate this
    # is insensitive to post-maturity growth, so AD can run to a fixed t_end
    # without a terminating callback.
    @variables W_so_harvest(t) = 0.0 [description = "Harvestable grain biomass in kilograms of carbon per square metre: grain growth weighted by a smooth maturity gate so only pre-maturity fill counts."]
    @variables begin
        A_g(t), [description = "Gross assimilation copied from the assimilation subsystem; the carbon source for NPP after respiration and the fixation cost."]
        R_m(t), [description = "Maintenance respiration copied from the respiration subsystem, deducted from assimilation in NPP."]
        DVS(t), [description = "Development stage copied from the phenology subsystem."]
        LAI(t) = 0.05, [description = "Leaf area index state: growth from SLA times leaf-area production minus leaf death; drives light interception, canopy conductance and evaporation."]
        NPP(t), [description = "Net primary production per day: gross assimilation minus maintenance respiration and the nitrogen cost, floored at zero."]
        F_c(t), [description = "Carbon cost of nitrogen acquisition copied from the nitrogen subsystem: fixation plus uptake carbon costs, deducted from NPP."]
        NSTF(t), [description = "Nitrogen stress factor (0 to 1) copied from the nitrogen subsystem; damps SLA and leaf senescence."]
    end
    @variables begin
        f_rt(t), [description = "Fraction of NPP partitioned to roots: halves smoothly as development approaches flowering (DVS 1)."]
        f_sh(t), [description = "Fraction of NPP partitioned to the shoot, one minus the root fraction."]
        f_lv(t), [description = "Fraction of shoot growth partitioned to leaves: declines as the grain pull strengthens after flowering."]
        f_st(t), [description = "Fraction of shoot growth partitioned to stem, the residual after leaf and grain shares."]
        f_so(t), [description = "Fraction of shoot growth partitioned to grain: a smooth minimum of the supply cap (phenology bell times sink capacity times GDD factor) and the remaining fill demand."]
    end
    @variables begin
        Leaf_Death(t), [description = "Daily leaf senescence rate: shading above a LAI of about 3.2, age-based senescence after DVS 1.35, and an N-stress accelerator, times leaf biomass."]
        Root_Death(t), [description = "Daily root senescence rate: an age trigger after DVS 1.15 plus a mild N-stress term, times root biomass."]
        Root_Depth(t) = 0.2, [description = "Root depth in metres: logistic expansion toward a texture-scaled maximum, shut down after flowering; feeds water extraction and nitrogen uptake reach."]
    end
    @variables begin
        SLA(t), [description = "Specific leaf area in square metres per kilogram: declines from SLA0 through vegetative growth and is further reduced by water and nitrogen stress."]
        WSTF(t), [description = "Water stress factor (0 to 1) copied from the water-stress subsystem; a driver of reproductive stress and SLA reduction."]
    end
    @variables Sink_Capacity(t) = 1.0 [description = "Irreversible reproductive sink capacity (fraction of potential), decays one-way under reproductive stress; observed as a constant in the compiled soybean system because its stress window never opens."]  # Starts at 100% potential
    @variables Reproductive_Stress(t) [description = "Reproductive stress dose in the flowering and pod-set window (DVS 1.0 to 1.3): the window times squared VPD relative to vpd_limit plus the water deficit; drives irreversible sink and seed loss."]
    @variables VPD(t) [description = "Vapour pressure deficit in kilopascals from the shared VPD interpolant, a driver of reproductive stress."]
    @variables gdd_sink_factor(t) [description = "Seasonal-GDD scaling of sink strength: a smooth clamp of season GDD around gdd_sink_ref between L_sink_gdd and U_sink_gdd, with a small LAI modulation."]
    @variables Seed_Number(t) = 0.0 [description = "Seeds per square metre set during the R1 to R3 pod-set window from canopy growth, reduced by reproductive stress and saturating toward seed_max."]  # Seeds per m², set during critical window (R1–R3)
    @variables Grain_Demand(t) [description = "Remaining grain fill demand: the seed-fill target Seed_Number times wtpsd minus grain already accumulated; fill stops as it approaches zero."]

    @parameters c_m = 20 / 1000
    @parameters k = 0.7
    @parameters begin
        cvf_veg = 0.68, [description = "Carbon conversion efficiency of vegetative tissue (0.68): the share of growth that becomes leaf, stem and root carbon."]
        cvf_so = 0.485, [description = "Carbon conversion efficiency of grain (0.485 for oil-heavy soybean grain): the share of grain growth that becomes harvested carbon."]
    end
    @parameters begin
        RD_max = 1.2, [description = "Maximum root depth in metres for soybean (1.2), before texture scaling."]
        W_rt_ref = 0.1
        k_sen_rt = 0.003, [description = "Base root senescence rate per day applied to root biomass."]
    end
    @parameters begin
        DVS_mat = 1.9, [description = "Development stage treated as physiological maturity (1.9) for the harvest gate."]
        k_mat = 80.0, [description = "Steepness of the maturity gate that stops harvestable grain accumulation at DVS_mat."]
    end
    @parameters sand, [tunable = false]
    @parameters clay, [tunable = false]
    @parameters om, [tunable = false]
    @parameters begin
        k_rd_sand = 0.4, [tunable = false; bounds = (0.0, 1.0); description = "Texture response of root depth to sand content, a tanh-scaled correction to the maximum rooting depth."]
        k_rd_clay = -0.3, [tunable = false; bounds = (-1.0, 0.0); description = "Texture response of root depth to clay content, a tanh-scaled correction to the maximum rooting depth."]
        k_rd_om = 0.2, [tunable = false; bounds = (0.0, 0.5); description = "Texture response of root depth to organic matter content, a tanh-scaled correction to the maximum rooting depth."]
    end
    @parameters begin
        k_sen_max = 0.04, [tunable = true; bounds = (0.005, 0.12); description = "Maximum age-based leaf senescence rate per day; tunable within 0.005 to 0.12."]
    end
    @parameters begin
        SLA0 = 15.0, [tunable = true; bounds = (8.0, 22.0); description = "Potential specific leaf area in square metres per kilogram at emergence (15 for soybean); tunable within 8 to 22."]
        f_sla = 0.8, [tunable = true; bounds = (0.5, 0.9); description = "Fraction of SLA0 retained after the vegetative SLA transition (0.8); tunable within 0.5 to 0.9."]
    end
    @parameters k_abort = 0.05 [tunable = true; bounds = (0.01, 0.1); description = "Sensitivity of the irreversible sink and seed-set loss to reproductive stress: the daily decay rate per unit stress dose."]
    @parameters k_sha = 0.02 [tunable = true; bounds = (0.001, 0.05); description = "Shading-induced leaf death coefficient: daily leaf loss once LAI exceeds about 3.2; tunable within 0.001 to 0.05."]
    @parameters vpd_limit = 1.5 [description = "Vapour pressure deficit in kilopascals at which the quadratic reproductive stress term reaches one (1.5 for soybean); a fixed, non-tunable threshold in the flowering and pod-set window."]  # VPD threshold for abortion
    @parameters (p_vpd::LinearInterpolation)(..)
    @parameters d0
    @parameters begin
        gdd
        gdd_sink_ref = 1350.0, [tunable = true; bounds = (1100.0, 1700.0); description = "Centre of the season-GDD sink ramp in growing degree days (1350 for soybean); tunable within 1100 to 1700."]
        L_sink_gdd = 0.80, [tunable = true; bounds = (0.5, 0.95); description = "Lower bound of the season-GDD window, as a fraction of gdd_sink_ref, below which sink strength is scaled down for short seasons; tunable within 0.5 to 0.95."]
        U_sink_gdd = 1.12, [tunable = true; bounds = (1.0, 1.25); description = "Upper bound of the season-GDD window, as a fraction of gdd_sink_ref, above which sink strength saturates; tunable within 1.0 to 1.25."]
    end
    @parameters k_sink_steep = 0.02 [description = "Steepness of the smooth GDD clamp in the sink-strength factor."]
    @parameters k_lai_sink = 0.15 [description = "Strength of the LAI modulation of sink strength around a reference LAI of 4."]  # LAI modulation of sink strength
    @parameters begin
        # --- SOURCE-SINK (DSSAT/APSIM-style) GENETIC COEFFICIENTS ---
        # These are per-cultivar constants in DSSAT (fixed for a variety, not
        # varied by environment), so they are deliberately NON-TUNABLE. Keeping
        # them fixed keeps the full-seed sink target inside a realistic range,
        # so the emergent yield ceiling and the stressed low-seed floor both
        # stay active.
        # seed_max: genetic ceiling on seeds per m² (soy ~2600–3200 seeds/m²).
        #   Must sit ABOVE the yield the model can source so demand, not the
        #   ceiling, drives the result.
        #   With k_seed_set = 1.2e4 the ODE saturates near 2530 seeds, leaving
        #   headroom below this ceiling in good years.
        seed_max = 2600.0, [tunable = false; bounds = (1500.0, 5000.0); description = "Genetic ceiling on seeds per square metre (about 2600 for soybean); must sit above observed maximum yield so demand, not the ceiling, binds. Non-tunable."]
        # k_seed_set: growth→seed coupling. NPP during the pod-set window is
        #   ~0.01–0.02 kgC/m²/day, so k_seed_set ≈ 1.2e4 saturates toward
        #   seed_max by the end of the window in good years while
        #   stressed/aborted windows (seed_abort < 1) stay below seed_max.
        k_seed_set = 12000.0, [tunable = false; bounds = (1000.0, 40000.0); description = "Growth-to-seed coupling: seeds set per unit NPP during the pod-set window; saturates the seed number ODE toward seed_max in good years. Non-tunable genetic coefficient."]
        # wtpsd: potential (target) weight per seed [kg C / seed] — DSSAT
        #   WTPSD analog. Final sink = Seed_Number × wtpsd; grain fill stops
        #   when this target is reached, so high-seed years absorb more carbon
        #   (the ceiling becomes emergent) and stressed low-seed years fill less.
        #   Fixed at 2.2e-4: the full-seed target sits above the yield the model
        #   can normally source, so the top of the range is never clipped by the
        #   smooth-min taper, while stressed low-seed years remain sink-bound.
        wtpsd = 2.2e-4, [tunable = false; bounds = (1.2e-4, 3.0e-4); description = "Potential weight per seed in kilograms of carbon: the grain fill target is Seed_Number times wtpsd, making the yield ceiling emergent from seed set. Non-tunable."]
    end
    @parameters begin
        L_seed_win = 0.9, [description = "Lower DVS edge of the seed-set window (0.9) during which canopy growth sets seed number."]
        U_seed_win = 1.3, [description = "Upper DVS edge of the seed-set window (1.3) after which seed number is fixed."]
        # Seed-set critical window (R1–R3 pod set) in DVS
    end
    @parameters xfr_max = 0.85 [description = "Maximum daily fraction of growth transferable to grain (DSSAT XFRT analogue, 0.85), the top of the grain supply cap."]  # DSSAT XFRT-style max daily fraction of growth to grain
    D = Differential(t)
    eqs = [
        VPD ~ eval_itp(p_vpd, t + d0),
        NPP ~ max(0.0, A_g - R_m - F_c),
        # --- SMOOTHED SLA LOGIC ---
        # Instead of a linear piecewise ramp, we use a sigmoid centered at DVS 0.5.
        # This transitions from SLA0 to f_sla*SLA0 over the vegetative phase.
        SLA ~
            SLA0 *
            hill_damped_response(DVS, 0.5, 4.0, f_sla) *
            hill_damped_response(WSTF, 0.2, -10.0, 0.8) *
            hill_damped_response(NSTF, 0.3, -5.0, 0.5),
        gdd_sink_factor ~
            smooth_clamp(gdd, L_sink_gdd, U_sink_gdd; x_t=gdd_sink_ref, k=k_sink_steep) *
            (1.0 + k_lai_sink * (LAI - 4.0)),
        D(LAI) ~ SLA * (NPP * f_sh * f_lv * cvf_veg - Leaf_Death),

        # 1. Stress Trigger during the Critical Window (DVS 1.0 - 1.3)
        # Short episodes of high VPD and low water supply land inside this window
        Reproductive_Stress ~ let
            # Window factor: 1.0 only between DVS 1.0 and 1.3
            # 1. Rising from 0 to 1 around DVS = 1.0
            rising = 1.0 - hill_damped_response(DVS, 1.0, 50.0, 0.0)
            # 2. Falling from 1 to 0 around DVS = 1.3
            falling = hill_damped_response(DVS, 1.3, 50.0, 0.0)
            # Window is active (approx 1.0) only between 1.0 and 1.3
            window = rising * falling
            # Stress drivers: High VPD and low water availability
            stress = (VPD / vpd_limit)^2 + (1.0 - WSTF)
            window * stress
        end,

        # 2. Irreversible Sink reduction (The "One-Way Valve")
        # This prevents the plant from "recovering" yield potential later
        D(Sink_Capacity) ~ -k_abort * Reproductive_Stress * Sink_Capacity,

        # --- EMERGENT SOURCE-SINK (DSSAT/APSIM-STYLE) ---
        # Seed number is set by canopy growth during the critical pod-set
        # window (R1–R3 ≈ DVS 0.9–1.3). High source in this window → more
        # seeds → higher grain demand → the yield ceiling becomes emergent
        # instead of a fixed 0.75 DVS-bell cap (Monzon et al. 2021). Stress
        # during the window aborts pod/seed set via Reproductive_Stress. The
        # window is EARLIER than fill so seeds are mostly set before the
        # grain-fill bell ramps up (DSSAT sets pods before seed fill begins).
        D(Seed_Number) ~ let
            seed_window =
                damped_response(DVS, L_seed_win, -8.0, 0.0) *
                    (1.0 - damped_response(DVS, U_seed_win, -8.0, 0.0))
            seed_abort = 1.0 - k_abort * Reproductive_Stress
            k_seed_set * NPP * seed_window * seed_abort * (1.0 - Seed_Number / seed_max)
        end,
        # Grain-fill demand = remaining sink capacity: the seed-fill target
        # (Seed_Number × wtpsd) minus grain already accumulated. Fill stops
        # once the target is reached. Water/N stress during fill acts via the
        # seed-abort path (window) and reduced source (A_g).
        Grain_Demand ~ max(0.0, Seed_Number * wtpsd - W_so),

        # --- TIERED PARTITIONING ---
        # 1. SMOOTHED ROOT-SHOOT PARTITIONING
        # In WOFOST, f_rt decreases smoothly until anthesis (DVS=1.0)
        # Using a sigmoid to gracefully reach 0.0 at DVS=1.0
        f_rt ~ 0.5 * damped_response(DVS, 0.5, 12.0, 0.0),
        f_sh ~ 1.0 - f_rt,

        # 2. SMOOTHED SHOOT SUB-PARTITIONING (SOURCE-SINK BALANCE)
        # f_so is the smooth minimum of:
        #   (a) supply cap — the DVS-bell ceiling × Sink_Capacity × gdd_sink_factor
        #   (b) demand — remaining seed-fill sink (target − W_so) normalized by
        #       available growth (NPP × f_sh). Early fill has huge remaining
        #       sink → the cap binds; as seeds fill toward Seed_Number×wtpsd,
        #       demand → 0 and fill stops. High-seed years absorb more carbon
        #       (ceiling is emergent); stressed low-seed years fill less.
        # Quadratic smooth-min (θ=0.5) inlined: with a,b ≥ 0 the radicand is
        # a²+b² ≥ 0, so it is safe under symbolic evaluation (Symbolics.Num).
        f_so ~ let
            f_so_pot =
                xfr_max *
                    damped_response(DVS, 1.05, -8.0, 0.0) *
                    damped_response(DVS, 1.8, 15.0, 0.0)
            supply = f_so_pot * Sink_Capacity * gdd_sink_factor
            demand_frac = Grain_Demand / (NPP * f_sh + 1e-9)
            s = supply + demand_frac
            (s - sqrt_safe(s^2 - 2 * supply * demand_frac)) / (1.0 + 1e-12)
        end,
        # f_lv: Leaf partitioning drops off as stems and then grain take over.
        # This ensures leaves stop being built once the grain pull is strong.
        # The steepness 7.0 gives a gradual hand-off from leaves to stems/grain
        f_lv ~ (1.0 - f_so) * damped_response(DVS, 1.1, 7.0, 0.0),
        f_st ~ 1.0 - f_lv - f_so,

        # --- ROOT DYNAMICS ---
        D(Root_Depth) ~ let
            rd_scale =
                1.0 +
                    k_rd_sand * tanh((sand / 100 - 0.5) / 0.3) +
                    k_rd_clay * tanh((clay / 100 - 0.2) / 0.2) +
                    k_rd_om * tanh((om / 100 - 0.02) / 0.02)
            rd_max_eff = RD_max * rd_scale
            expansion_potential = hill_damped_response(
                Root_Depth / rd_max_eff, 1.0, 5.0, 0.0
            )
            dvs_shutdown = hill_damped_response(DVS, 1.1, 15.0, 0.0)
            0.05 * expansion_potential * dvs_shutdown
        end,

        # Senescence triggered by maturity OR severe Nitrogen Stress
        Root_Death ~ let
            # Soften the age-based trigger: a steeper sigmoid centred later (DVS ~1.1)
            # keeps roots functional longer so they can still take up N during fill.
            age_sen = hill_damped_response(DVS, 1.15, -15.0, 0.0)

            # Reduce the impact of N-stress on root physical death
            # Roots usually lose N before they lose structural biomass.
            n_stress_impact = (1.0 - NSTF) * 0.2

            # Conservative base senescence rate (0.005 per day)
            k_sen_rt * W_rt * (age_sen + n_stress_impact)
        end,
        Leaf_Death ~ let
            # 1. Shading: Usually caps at a 2-3% loss per day
            shading_death = k_sha * hill_damped_response(LAI, 3.2, -6.0, 0.0)

            # 2. Functional Senescence (The Age Clock)
            # Age-based senescence, scaled by a realistic maximum rate (about 8% per day)
            age_trigger = k_sen_max * damped_response(DVS, 1.35, -6.0, 0.0)

            # 3. Smoothed N-Stress Accelerator
            # High N-stress might add another 5% loss per day
            n_stress_ramp = 0.04 * damped_response(NSTF, 0.2, 20.0, 0.0)

            # 4. Total Death Rate
            # The sum peaks around 0.13 (13% loss/day) under the worst conditions
            (1e-5 + shading_death + age_trigger + n_stress_ramp) * W_lv
        end,

        # Differential Equations using tiered NPP logic
        D(W_rt) ~ NPP * f_rt * cvf_veg - Root_Death,
        D(W_lv) ~ NPP * f_sh * f_lv * cvf_veg - Leaf_Death,
        D(W_st) ~ NPP * f_sh * f_st * cvf_veg,
        D(W_so) ~ NPP * f_sh * f_so * cvf_so,
        D(W_so_harvest) ~
            NPP * f_sh * f_so * cvf_so * (1.0 / (1.0 + exp(k_mat * (DVS - DVS_mat)))),
    ]
    return System(eqs, t; name=name)
end

"""
    BiomassSystemCorn(; name, t)

Corn biomass partitioning ODE system. Partitions NPP into leaf, stem,
grain, and root compartments with starch-heavy conversion efficiency
(cvf_so = 0.75). Key differences from soybean:

- `cvf_so = 0.75`: Corn grain is starch-rich (~72% starch, ~4% oil).
  Conversion efficiency is higher than soybean's oil-heavy grain
  because starch requires ~1.2 g glucose/g vs ~2.8 g glucose/g for oil.
- `SLA0 = 25.0`: Higher specific leaf area than soybean (15.0).
  Typical corn SLA ranges from 20–35 m²/kg, declining during grain fill.
- Reproductive stress window centred on silking (DVS 0.80–1.25).
  Kernel number is set in this ~2-week window; stress causes barren
  ears or tip kernel abortion — irreversible loss of sink capacity.
- Source-driven kernel set: `Kernel_Number` accumulates in proportion
  to NPP over the R1–R2 window (`k_kernel_set`), with `kernel_max` only
  a high, non-binding guard rail. High-NPP sites therefore set a larger
  sink than low-NPP sites instead of all sites saturating at a common
  ceiling.
- `RD_max = 1.5 m`: Deeper rooting than soybean (1.2 m), reflecting
  corn's greater drought avoidance.
"""
function BiomassSystemCorn(; name, t)
    # ========== CORN DRY MATTER PRODUCTION & PARTITIONING ==========
    # Corn (maize) is a C4 grass with fundamentally different growth
    # architecture from soybean (C3 legume). Key differences:
    #
    #   • cvf_so = 0.75: Corn grain is starch-rich (~72% starch, ~4% oil).
    #     The conversion efficiency is higher than soybean's oil-heavy grain
    #     (cvf_so = 0.485) because starch requires ~1.2 g glucose/g vs
    #     ~2.8 g glucose/g for oil.
    #
    #   • SLA0 = 25.0: Corn leaves have higher specific leaf area
    #     (thinner, wider blades) than soybean (SLA0 = 15.0).
    #
    #   • Reproductive stress window DVS 0.80–1.25: Corn's critical
    #     yield-determining period is silking and pollination (V15–VT–R1).
    #     This ~2-week window is when kernel number is set. Heat or water
    #     stress here causes barren ears or tip kernel abortion — an
    #     irreversible loss of sink capacity.
    #
    #     By contrast, soybean's critical window is flowering/pod-set at
    #     DVS 1.0–1.3. Corn's window occurs earlier in thermal time
    #     because the reproductive phase (silking) happens at ~50-55% of
    #     total GDD to maturity, vs ~45% for soybean flowering.
    #
    #   • Root partitioning (f_rt): Corn roots maintain deeper growth
    #     (RD_max = 1.5 m vs 1.2 m) and decline more slowly in early
    #     reproductive stages, reflecting corn's greater drought
    #     avoidance via deep rooting.
    # ================================================================
    @variables begin
        W_lv(t) = 0.001, [description = "Leaf biomass in kilograms of carbon per square metre; integrates leaf partitioning of NPP minus leaf senescence."]
        W_st(t) = 0.0001, [description = "Stem biomass in kilograms of carbon per square metre; integrates the stem share of NPP with no senescence term."]
        W_so(t) = 0.0, [description = "Grain biomass in kilograms of carbon per square metre; integrates the grain share of NPP and is the yield state."]
        W_rt(t) = 0.001, [description = "Root biomass in kilograms of carbon per square metre; integrates root partitioning of NPP minus root death."]
    end
    @variables W_so_harvest(t) = 0.0 [description = "Harvestable grain biomass in kilograms of carbon per square metre: grain growth weighted by a smooth maturity gate so only pre-maturity fill counts."]
    @variables begin
        A_g(t), [description = "Gross assimilation copied from the assimilation subsystem; the carbon source for NPP after respiration and the nitrogen cost."]
        R_m(t), [description = "Maintenance respiration copied from the respiration subsystem, deducted from assimilation in NPP."]
        DVS(t), [description = "Development stage copied from the phenology subsystem."]
        LAI(t) = 0.05, [description = "Leaf area index state: growth from SLA times leaf-area production minus leaf death; drives light interception, canopy conductance and evaporation."]
        NPP(t), [description = "Net primary production per day: gross assimilation minus maintenance respiration and the nitrogen cost, floored at zero."]
        F_c(t), [description = "Nitrogen acquisition carbon cost copied from the nitrogen subsystem (uptake cost only for corn), deducted from NPP."]
        NSTF(t), [description = "Nitrogen stress factor (0 to 1) copied from the nitrogen subsystem; damps SLA and accelerates leaf senescence."]
    end
    @variables begin
        f_rt(t), [description = "Fraction of NPP partitioned to roots: declines more slowly than soybean, maintaining root activity deeper into reproduction."]
        f_sh(t), [description = "Fraction of NPP partitioned to the shoot, one minus the root fraction."]
        f_lv(t), [description = "Fraction of shoot growth partitioned to leaves: declines earlier than soybean because corn builds most leaf area by V10 to V12."]
        f_st(t), [description = "Fraction of shoot growth partitioned to stem, the residual after leaf and grain shares."]
        f_so(t), [description = "Fraction of shoot growth partitioned to grain: onset at silking (DVS 1.0) through black layer, a smooth minimum of the supply cap and the tau_pull-scaled fill demand, capped at 1.0."]
    end
    @variables begin
        Leaf_Death(t), [description = "Daily leaf senescence rate: shading above a LAI of about 3.2, age-based senescence after DVS 1.35, and an N-stress ramp centred at NSTF 0.60, times leaf biomass."]
        Root_Death(t), [description = "Daily root senescence rate: an age trigger after DVS 1.25 plus a mild N-stress term, times root biomass; delayed relative to soybean so roots support late fill."]
        Root_Depth(t) = 0.2, [description = "Root depth in metres: logistic expansion toward a texture-scaled maximum (1.5 m for corn), shut down after DVS 1.1; feeds water extraction and nitrogen uptake reach."]
    end
    @variables begin
        SLA(t), [description = "Specific leaf area in square metres per kilogram: declines from SLA0 through vegetative growth and is further reduced by water and nitrogen stress."]
        WSTF(t), [description = "Water stress factor (0 to 1) copied from the water-stress subsystem; drives silking stress, SLA reduction and kernel set."]
    end
    @variables Sink_Capacity(t) = 1.0 [description = "Irreversible reproductive sink capacity (fraction of potential); decays one-way under silking and heat stress, the kernel-abortion valve that cannot recover."]
    @variables begin
        Reproductive_Stress(t), [description = "Silking-window stress dose (DVS 0.80 to 1.25): squared VPD relative to vpd_limit plus the water deficit, optionally capped by rep_stress_cap; drives irreversible sink and kernel loss."]
        Heat_Kernel_Stress(t), [description = "Heat stress dose during the silking window: day temperature above t_heat_thresh, steeply damped, times the window; reduces kernel set independently of water stress."]
    end
    @variables begin
        VPD(t), [description = "Vapour pressure deficit in kilopascals from the shared VPD interpolant, a driver of silking stress."]
        T_max(t), [description = "Daily maximum air temperature in degrees Celsius from the shared temperature interpolant, a driver of heat stress at silking."]
    end
    @variables gdd_sink_factor(t) [description = "Seasonal-GDD scaling of sink strength: a smooth clamp of season GDD around gdd_sink_ref between L_sink_gdd and U_sink_gdd, with a weak LAI modulation."]
    @variables Kernel_Number(t) = 0.0 [description = "Kernels per square metre set across the R1 to R2 window from NPP, scaled by water status and reduced by silking and heat stress, saturating toward kernel_max."]
    @variables Grain_Demand(t) [description = "Remaining grain fill demand: the kernel target Kernel_Number times wt_kernel minus grain already accumulated; fill stops as it approaches zero."]

    @parameters c_m = 20 / 1000
    @parameters k = 0.7
    @parameters begin
        cvf_veg = 0.70, [description = "Carbon conversion efficiency of vegetative tissue (0.70): the share of growth that becomes leaf, stem and root carbon."]
        cvf_so = 0.75, [description = "Carbon conversion efficiency of grain (0.75 for starch-rich corn grain): the share of grain growth that becomes harvested carbon."]
    end
    # RD_max = 1.5: Corn roots can reach 1.5–2.0 m in deep soils,
    # though the majority of uptake is in the top 0.6–1.0 m.
    @parameters begin
        RD_max = 1.5, [description = "Maximum root depth in metres for corn (1.5), before texture scaling; deeper than soybean for drought avoidance."]
        W_rt_ref = 0.1
        k_sen_rt = 0.003, [description = "Base root senescence rate per day applied to root biomass."]
    end
    @parameters begin
        DVS_mat = 1.9, [description = "Development stage treated as physiological maturity (1.9) for the harvest gate."]
        k_mat = 80.0, [description = "Steepness of the maturity gate that stops harvestable grain accumulation at DVS_mat."]
    end
    @parameters sand, [tunable = false]
    @parameters clay, [tunable = false]
    @parameters om, [tunable = false]
    @parameters begin
        k_rd_sand = 0.4, [tunable = false; bounds = (0.0, 1.0); description = "Texture response of root depth to sand content, a tanh-scaled correction to the maximum rooting depth."]
        k_rd_clay = -0.3, [tunable = false; bounds = (-1.0, 0.0); description = "Texture response of root depth to clay content, a tanh-scaled correction to the maximum rooting depth."]
        k_rd_om = 0.2, [tunable = false; bounds = (0.0, 0.5); description = "Texture response of root depth to organic matter content, a tanh-scaled correction to the maximum rooting depth."]
    end
    @parameters begin
        k_sen_max = 0.06, [tunable = true; bounds = (0.01, 0.15); description = "Maximum age-based leaf senescence rate per day (0.06 for corn, faster than soybean after black layer); tunable within 0.01 to 0.15."]
    end
    @parameters begin
        # SLA0 = 25.0: Higher than soybean (15.0). Typical corn
        # specific leaf area ranges from 20–35 m²/kg, declining
        # during grain fill.
        SLA0 = 25.0, [tunable = true; bounds = (10.0, 35.0); description = "Potential specific leaf area in square metres per kilogram at emergence (25 for corn, thinner wider blades than soybean); tunable within 10 to 35."]
        f_sla = 0.8, [tunable = true; bounds = (0.5, 0.9); description = "Fraction of SLA0 retained after the vegetative SLA transition (0.8); tunable within 0.5 to 0.9."]
    end
    # k_abort: daily irreversible sink-loss rate per unit silking stress.
    # The Reproductive_Stress window drives kernel abortion through it, so it
    # is tunable. Default 0.02: a ~14-day window at unit stress gives a dose
    # of ~0.28 (about a quarter of the sink in a typical season, more under
    # drought), which still leaves most of the sink intact.
    @parameters k_abort = 0.02 [tunable = true; bounds = (0.005, 0.3); description = "Daily irreversible sink and kernel loss rate per unit silking stress; tunable within 0.005 to 0.3 so a typical year loses about a quarter of the sink rather than all of it."]
    # k_wstf_kernel: kernel-set water sensitivity. Without it the kernel-set
    # ODE is driven solely by NPP, which is essentially radiation and thermal
    # time, so kernel number would carry no soil-moisture signal at all.
    # Scaling the set rate by (1 - k_wstf_kernel*(1-WSTF)) injects variance
    # that depends on soil texture and rainfall timing. k=0 recovers the
    # pure-NPP law exactly (IEEE-safe).
    @parameters k_wstf_kernel = 0.3 [tunable = true; bounds = (0.0, 1.0); description = "Kernel-set water sensitivity: scales the set rate by water status so kernel number carries soil-moisture variance beyond radiation; 0 recovers the pure-NPP law. Tunable within 0 to 1."]
    @parameters t_heat_thresh = 35.0 [description = "Daytime temperature threshold in degrees Celsius (35) above which pollen viability and kernel set decline at silking."]
    @parameters k_heat_steep = 3.0 [tunable = true; bounds = (1.0, 4.0); description = "Steepness of the heat dose response above t_heat_thresh in the silking window; tunable within 1 to 4."]
    @parameters k_heat_abort = 0.5 [tunable = true; bounds = (0.0, 1.5); description = "Weight of heat stress relative to water-plus-VPD stress in the kernel abortion and sink decay; tunable within 0 to 1.5."]
    @parameters k_sha = 0.02 [tunable = true; bounds = (0.001, 0.05); description = "Shading-induced leaf death coefficient: daily leaf loss once LAI exceeds about 3.2; tunable within 0.001 to 0.05."]
    # vpd_limit: VPD at which the quadratic silking-stress term reaches 1.0.
    # Tunable so the stress dose can be adjusted within a plausible range.
    @parameters vpd_limit = 2.5 [tunable = true; bounds = (1.5, 4.0); description = "Vapour pressure deficit in kilopascals at which the quadratic silking stress term reaches one; tunable within 1.5 to 4.0."]
    # Optional cap on the per-day silking stress dose fed into Sink_Capacity /
    # Kernel_Number loss. Default Inf is IEEE-exact identity: min(x, Inf) == x.
    # Set it finite (e.g. 3.0) to soften the (VPD/vpd_limit)^2 + (1-WSTF) dose
    # during the silking window.
    @parameters rep_stress_cap = Inf [tunable = false; bounds = (1.0, 20.0); description = "Optional cap on the per-day silking stress dose; default Inf is an exact identity, set finite only to soften the abortion dose. Non-tunable."]
    @parameters (p_vpd::LinearInterpolation)(..)
    @parameters (p_temp_max::LinearInterpolation)(..)
    @parameters d0
    @parameters begin
        gdd
        # gdd_sink_ref: centre of the GDD → sink-strength ramp. Season GDD
        # (planting→harvest, base 8°C / cap 34°C) spans roughly 1500–2400 for
        # the example sites, so the ramp is centred at 1950 and
        # k_sink_steep ≈ 0.005 spans that whole range instead of saturating
        # at the upper bound.
        gdd_sink_ref = 1950.0, [tunable = true; bounds = (1500.0, 2500.0); description = "Centre of the season-GDD sink ramp in growing degree days (1950 for corn, near the middle of the season GDD range of the example sites); tunable within 1500 to 2500."]
        L_sink_gdd = 0.70, [tunable = true; bounds = (0.5, 0.90); description = "Lower bound of the season-GDD window, as a fraction of gdd_sink_ref, below which sink strength is scaled down for short seasons; tunable within 0.5 to 0.90."]
        U_sink_gdd = 1.20, [tunable = true; bounds = (1.05, 1.30); description = "Upper bound of the season-GDD window, as a fraction of gdd_sink_ref, above which sink strength saturates; tunable within 1.05 to 1.30."]
    end
    @parameters k_sink_steep = 0.005 [tunable = true; bounds = (0.002, 0.02); description = "Steepness of the smooth GDD clamp in the sink-strength factor; tunable within 0.002 to 0.02 so the clamp is not saturated over the season-GDD range."]
    # A coupling of 0.15 would multiply sink strength by ~1.9 at LAI 10, and
    # LAI can be inflated far beyond corn's typical 5–7 peak. A weak 0.05
    # coupling keeps a small LAI effect without letting unrealistically large
    # canopies buy sink capacity.
    @parameters k_lai_sink = 0.05 [description = "Weak coupling of sink strength to LAI around a reference of 4; deliberately small so unrealistically tall canopies cannot buy sink capacity."]  # LAI modulation of sink strength
    # tau_pull: timescale (days) over which grain demand is allowed to
    # consume the day's assimilate. demand_frac = (Grain_Demand/tau_pull)/
    # (NPP*f_sh) is the smooth-min demand side of f_so: it binds once the
    # residual demand falls below tau_pull days of potential fill, giving a
    # terminal taper that approaches KN*wt_kernel asymptotically. A short
    # tau (around 1 day) would only activate below ~1% residual demand, so
    # the pull would never bind in practice.
    @parameters tau_pull = 7.0 [tunable = true; bounds = (2.0, 14.0); description = "Timescale in days over which grain demand may consume the day's assimilate in the smooth-min fill equation; binds the demand side and tapers fill asymptotically. Tunable within 2 to 14."]
    # Kernel-set window centred on the phenology DVS=1 silking point (0.85–1.15),
    # so Kernel_Number accumulates across R1–R2 rather than being fixed before
    # flowering.
    @parameters begin
        L_kernel_win = 0.85, [description = "Lower DVS edge of the kernel-set window (0.85) centred on silking at DVS 1."]
        U_kernel_win = 1.15, [description = "Upper DVS edge of the kernel-set window (1.15) after which kernel number is fixed."]
    end
    # Silking stress window centred on the phenology DVS=1 silking point
    # (0.80–1.25, slope −10). A window peaking well before silking would
    # integrate the abortion dose before the crop actually silked; the width
    # is wide enough that mid-season drought and VPD still register.
    @parameters begin
        L_silk = 0.80, [description = "Lower DVS edge of the silking stress window (0.80); the abortion dose is integrated only around actual silking."]
        U_silk = 1.25, [description = "Upper DVS edge of the silking stress window (1.25), closing the abortion dose after pollination."]
    end
    @parameters begin
        # Kernel set is source-driven: kernels per unit NPP accumulated
        # across the R1–R2 window rather than a saturating approach to a
        # shared ceiling. A large k_kernel_set would push every site to
        # kernel_max, turning sink capacity into a uniform cap that erases
        # site-to-site differences; at 6000 a good season sets a large
        # fraction of kernel_max and a poor one much less, so NPP
        # differences survive into kernel number and final yield.
        k_kernel_set = 6000.0, [tunable = true; bounds = (2000.0, 12000.0); description = "Kernels set per unit NPP accumulated across the R1 to R2 window; source-driven so site-to-site NPP differences survive into kernel number. Tunable within 2000 to 12000."]
        # Guard rail only, fixed (non-tunable), so a common ceiling cannot
        # re-enter through tuning. 9000 is far above the kernel number a good
        # season sets (~3000–4000), so (1 - KN/kernel_max) cannot bind in any
        # realistic trajectory, but stays finite so a pathological NPP cannot
        # blow KN up.
        kernel_max = 9000.0, [tunable = false; bounds = (7000.0, 12000.0); description = "High non-binding guard rail on kernels per square metre (9000), fixed so a common yield ceiling cannot re-enter through tuning; far above the 3000 to 4000 a good season sets."]
        wt_kernel = 3.2e-4, [tunable = true; bounds = (2.5e-4, 4.0e-4); description = "Weight per kernel in kilograms of carbon: the grain fill target is Kernel_Number times wt_kernel; tunable within 2.5e-4 to 4.0e-4."]
    end
    D = Differential(t)
    eqs = [
        VPD ~ eval_itp(p_vpd, t + d0),
        T_max ~ eval_itp(p_temp_max, t + d0),
        NPP ~ max(0.0, A_g - R_m - F_c),
        # SLA declines from SLA0 to f_sla*SLA0 during vegetative
        # growth (DVS ~0.5), with further reductions under water or
        # N stress.
        SLA ~
            SLA0 *
            hill_damped_response(DVS, 0.5, 4.0, f_sla) *
            hill_damped_response(WSTF, 0.2, -10.0, 0.8) *
            hill_damped_response(NSTF, 0.3, -5.0, 0.5),
        # Genetic yield potential scales with seasonal GDD: shorter
        # season hybrids have lower ceiling yields.
        gdd_sink_factor ~
            smooth_clamp(gdd, L_sink_gdd, U_sink_gdd; x_t=gdd_sink_ref, k=k_sink_steep) *
            (1.0 + k_lai_sink * (LAI - 4.0)),
        D(LAI) ~ SLA * (NPP * f_sh * f_lv * cvf_veg - Leaf_Death),

        # ========== REPRODUCTIVE STRESS — SILKING WINDOW (DVS 0.80–1.25) ==========
        # Corn kernel number is determined during the ~2-week window
        # bracketing silking (R1 stage). Stress at this point causes:
        #   1. Aborted kernels (tip die-back)
        #   2. Unfertilized ovules (poor pollination from desiccated silks)
        #   3. Reduced kernel depth potential
        #
        # Stress drivers are the same as soybean (VPD² + (1-WSTF)).
        # DVS=1 is silking in the phenology system (same convention for both
        # crops), so the window is centred on 1.0; a window peaking earlier
        # would integrate the abortion dose before the crop silked.
        #
        # The window function is a logistic bell (damped_response product)
        # over L_silk–U_silk (0.80–1.25, slope −10), wide enough that
        # mid-season dips still register.
        Reproductive_Stress ~ let
            window =
                damped_response(DVS, L_silk, -10.0, 0.0) *
                    (1.0 - damped_response(DVS, U_silk, -10.0, 0.0))
            stress = (VPD / vpd_limit)^2 + (1.0 - WSTF)
            window * min(stress, rep_stress_cap)
        end,

        # Heat stress at silking: T_max > threshold during the silking
        # window reduces kernel set independently of water stress. Corn
        # pollen loses viability above 35°C, causing poor pollination even
        # when well-watered. This is distinct from the water+VPD stress
        # above. Shares the same L_silk–U_silk window.
        Heat_Kernel_Stress ~ let
            window =
                damped_response(DVS, L_silk, -10.0, 0.0) *
                    (1.0 - damped_response(DVS, U_silk, -10.0, 0.0))
            t_excess = max(0.0, T_max - t_heat_thresh)
            window * hill_damped_response(t_excess, 0.5, -k_heat_steep, 0.0)
        end,

        # Sink capacity is irreversibly reduced by kernel abortion.
        # Once a kernel is aborted, it cannot be recovered — this
        # "one-way valve" is critical for corn because kernel number
        # is the primary determinant of final yield.
        D(Sink_Capacity) ~
            -k_abort *
            smooth_max(Reproductive_Stress, k_heat_abort * Heat_Kernel_Stress) *
            Sink_Capacity,
        D(Kernel_Number) ~ let
            kernel_window =
                damped_response(DVS, L_kernel_win, -8.0, 0.0) *
                    (1.0 - damped_response(DVS, U_kernel_win, -8.0, 0.0))
            kernel_abort = max(
                0.0,
                1.0 -
                    k_abort *
                    smooth_max(Reproductive_Stress, k_heat_abort * Heat_Kernel_Stress),
            )
            # Modulate the set rate by water status so KN carries
            # soil-moisture variance beyond NPP. k_wstf_kernel=0
            # recovers the pure-NPP law (IEEE-exact identity).
            water_set = 1.0 - k_wstf_kernel * (1.0 - WSTF)
            k_kernel_set *
                NPP *
                kernel_window *
                kernel_abort *
                water_set *
                (1.0 - Kernel_Number / kernel_max)
        end,
        Grain_Demand ~ max(0.0, Kernel_Number * wt_kernel - W_so),

        # ========== DRY MATTER PARTITIONING ==========
        # Corn partitioning follows a grass-like pattern:
        #   - Roots dominate early (up to V6), then shoot takes over.
        #   - Stem (stover) accumulates through vegetative and into
        #     grain fill.
        #   - Grain fill (ear + kernel) begins at silking (DVS ~1.0)
        #     and continues through maturity.
        #
        # Grain fill spans DVS ~1.0 to ~2.0, the same convention the
        # phenology system uses for both crops (DVS=1 flowering, 2 maturity).

        # Root-shoot: slower decline than soybean — corn maintains
        # root activity deeper into reproduction.
        f_rt ~ 0.5 * damped_response(DVS, 0.6, 10.0, 0.0),
        f_sh ~ 1.0 - f_rt,

        # Grain sink: onset at silking (DVS 1.0), matching the phenology
        # staging. The upper tail extends to DVS 2.0 (black layer).
        f_so ~ let
            f_so_pot =
                0.75 *
                    damped_response(DVS, 1.0, -6.0, 0.0) *
                    damped_response(DVS, 2.0, 12.0, 0.0)
            raw = f_so_pot * Sink_Capacity * gdd_sink_factor
            # Smooth cap at 1.0 (Symbolics/autodiff-safe, ε = 1e-3): the
            # k_lai_sink*(LAI-4) multiplier can push gdd_sink_factor well
            # above 1 in a tall canopy, which would drive f_so above 1 and
            # make f_lv/f_st negative for a day.
            supply =
                raw - 0.5 * ((raw - 1.0) + sqrt((raw - 1.0)^2 + 1.0e-6))
            demand_frac = (Grain_Demand / tau_pull) / (NPP * f_sh + 1e-9)
            s = supply + demand_frac
            (s - sqrt_safe(s^2 - 2 * supply * demand_frac)) / (1.0 + 1e-12)
        end,
        # Leaf partitioning declines earlier than in soybean —
        # corn produces most of its leaf area by V10–V12 (DVS ~0.4).
        f_lv ~ (1.0 - f_so) * damped_response(DVS, 0.7, 6.0, 0.0),
        f_st ~ 1.0 - f_lv - f_so,

        # Root depth expansion: same functional form as soybean
        # but deeper maximum (RD_max = 1.5 m).
        D(Root_Depth) ~ let
            rd_scale =
                1.0 +
                    k_rd_sand * tanh((sand / 100 - 0.5) / 0.3) +
                    k_rd_clay * tanh((clay / 100 - 0.2) / 0.2) +
                    k_rd_om * tanh((om / 100 - 0.02) / 0.02)
            rd_max_eff = RD_max * rd_scale
            expansion_potential = hill_damped_response(
                Root_Depth / rd_max_eff, 1.0, 5.0, 0.0
            )
            dvs_shutdown = hill_damped_response(DVS, 1.1, 15.0, 0.0)
            0.05 * expansion_potential * dvs_shutdown
        end,

        # Root senescence: delayed relative to soybean (age_sen center
        # at DVS 1.25 vs 1.15) — corn roots stay functional through
        # late grain fill to support water and N uptake.
        Root_Death ~ let
            age_sen = hill_damped_response(DVS, 1.25, -15.0, 0.0)
            n_stress_impact = (1.0 - NSTF) * 0.2
            k_sen_rt * W_rt * (age_sen + n_stress_impact)
        end,

        # Leaf senescence: similar three-factor model as soybean
        # (shading + age + N stress), but with higher max rate
        # (k_sen_max = 0.06 vs 0.04) — corn canopy senesces more
        # rapidly after black layer.
        Leaf_Death ~ let
            shading_death = k_sha * hill_damped_response(LAI, 3.2, -6.0, 0.0)
            age_trigger = k_sen_max * damped_response(DVS, 1.35, -6.0, 0.0)
            # NSTF is an NNI (~1 at critical N, <0.8 when deficient), so the
            # N-death ramp is centred at 0.60; a threshold of 0.20 would be
            # saturated in every season, adding a constant ~4%/day leaf loss
            # independent of N supply.
            n_stress_ramp = 0.04 * damped_response(NSTF, 0.60, 20.0, 0.0)
            (1e-5 + shading_death + age_trigger + n_stress_ramp) * W_lv
        end,

        # Mass balance equations (same structure as soybean)
        D(W_rt) ~ NPP * f_rt * cvf_veg - Root_Death,
        D(W_lv) ~ NPP * f_sh * f_lv * cvf_veg - Leaf_Death,
        D(W_st) ~ NPP * f_sh * f_st * cvf_veg,
        D(W_so) ~ NPP * f_sh * f_so * cvf_so,
        D(W_so_harvest) ~
            NPP * f_sh * f_so * cvf_so * (1.0 / (1.0 + exp(k_mat * (DVS - DVS_mat)))),
    ]
    return System(eqs, t; name=name)
end

"""
    SoilSystem(; name, t, mineralization_tunable=false)

Two-layer soil water and nitrogen ODE system. Tracks surface and root-zone
moisture, soil temperature, organic nitrogen pools, and mineral N dynamics.
Includes evaporation, transpiration, drainage, capillary rise, and N
leaching. Shared by both soybean and corn models.

`mineralization_tunable=true` (set for corn only) exposes `k_min` and
`k_om_norg` as tunable parameters so the rate of soil N supply can be
adjusted for corn; the soybean path keeps `tunable=false` defaults.
"""
function SoilSystem(; name, t, mineralization_tunable::Bool=false)
    # --- State Variables ---
    @variables begin
        W_surface(t) = 0.30, [description = "Volumetric water content of the surface layer (0 to 1): rainfall plus irrigation minus evaporation and surface drainage, over the 0.1 m top layer."]
        W_root(t) = 0.35, [description = "Volumetric water content of the root zone: infiltration plus capillary rise minus transpiration and deep drainage, over the layer below the surface."]
        W_content(t), [description = "Profile-average volumetric water content: the surface and root-zone contents weighted by their layer thicknesses."]
    end
    @variables begin
        N_surface(t) = 0.005, [description = "Mineral nitrogen in the surface layer in kilograms per square metre: uptake and leaching plus the fertilizer pulse, exchanged with the root zone by mixing."]
        N_root(t) = 0.010, [description = "Mineral nitrogen in the root zone in kilograms per square metre: surface leaching in, mineralization produced, uptake and deep leaching out."]
        N_soil(t), [description = "Total mineral nitrogen in the profile, surface plus root zone."]
    end
    @variables N_org_pool(t) = 0.6 [description = "Organic nitrogen reservoir in kilograms per square metre (0.6), depleted only by mineralization into the root-zone mineral pool."]  # kg N / m²
    @variables T_soil(t) = 15.0 [description = "Soil temperature in degrees Celsius: relaxes toward an air-temperature target with radiation heating, VPD cooling under shade, and a texture-dependent thermal inertia."]  # Dynamic soil temperature
    # --- Fluxes & Intermediate Variables ---
    @variables begin
        Rain_Rate(t), [description = "Rainfall rate in millimetres per day from the shared rainfall interpolant."]
        Evaporation(t), [description = "Soil evaporation per day: the unintercepted ET fraction scaled by squared surface wetness."]
        Transpiration(t), [description = "Transpiration per day: canopy ET scaled by water stress when wstress_extract is active (corn), exactly canopy ET otherwise (soybean)."]
    end
    @variables begin
        Drain_Surf(t), [description = "Surface drainage flux: saturated conductivity times a smooth excess of surface water above field capacity."]
        Drain_Deep(t), [description = "Deep drainage flux out of the root zone: saturated conductivity times a smooth excess above field capacity."]
        Capillary_Rise(t), [description = "Capillary rise from the water table into the root zone: driven by the unsaturated suction gradient, damped by the distance to the water table and by soil texture."]
        θ_rel_root(t), [description = "Root-zone wetness relative to the available water band between wilting point and field capacity, clamped to 0 to 1.5."]
        θ_sat_root(t), [description = "Root-zone aeration index: 0 at field capacity and 1 at saturation; drives the anoxia stress in photosynthesis."]
    end
    @variables begin
        N_uptake(t), [description = "Plant nitrogen uptake demand copied from the nitrogen subsystem, split between the surface and root layers by uptake_surf_frac."]
        N_leach_surf(t), [description = "Nitrogen leached from the surface layer: surface drainage times surface mineral N times the leaching coefficient."]
        N_leach_deep(t), [description = "Nitrogen leached below the root zone: deep drainage times root-zone mineral N times the leaching coefficient."]
        N_min(t), [description = "Daily net nitrogen mineralization from the organic pool: base rate times the organic reservoir, organic-matter multiplier, soil-temperature, moisture, clay-protection and sand factors."]
    end
    @variables begin
        Rad(t), [description = "Global solar radiation per day in joules per square metre from the shared radiation interpolant; heats the soil surface."]
        Root_Depth(t), [description = "Root depth in metres copied from the biomass subsystem; bounds the root-zone layer and water-table distance."]
        LAI(t), [description = "Leaf area index copied from the biomass subsystem; sets interception, shading and canopy height."]
        VPD(t), [description = "Vapour pressure deficit in kilopascals from the shared VPD interpolant; cools the soil surface under shade."]
        Wind(t), [description = "Wind speed in metres per second from the shared wind interpolant; feeds aerodynamic resistance."]
        T_avg(t), [description = "Daily mean air temperature in degrees Celsius from the shared temperature interpolant."]
        T_max(t), [description = "Daily maximum air temperature in degrees Celsius from the shared temperature interpolant."]
        T_min(t), [description = "Daily minimum air temperature in degrees Celsius from the shared temperature interpolant."]
        DVS(t), [description = "Development stage copied from the phenology subsystem; sets canopy height."]
    end
    @variables begin
        r_s(t), [description = "Canopy surface resistance in seconds per metre copied from the assimilation subsystem."]
        doy(t), [description = "Day of year: the planting day d0 plus model time t."]
        ET_c(t), [description = "Reference crop evapotranspiration per day from the Penman-Monteith equation with canopy and aerodynamic resistances."]
        ET_c_eff(t), [description = "Canopy-transpiration portion of ET: reference ET times the intercepted fraction one minus exp of minus K_ext times LAI."]
        r_a(t), [description = "Aerodynamic resistance in seconds per metre from wind speed and canopy height."]
        crop_height(t), [description = "Crop canopy height in metres: a monotonic saturating function of development stage, no senescence shrinkage; feeds aerodynamic resistance."]
    end
    @variables WSTF(t) [description = "Water stress factor (0 to 1) copied from the water-stress subsystem; scales transpiration extraction for corn."]  # Water stress factor, connected from WaterStressSystem in PlantSystem
    # Smooth fertilizer pulse (kg N/m²/day). Defaults are zero for soybean;
    # PlantSystem binds these to NitrogenSystemCorn for corn.
    @variables Fert_source(t) [description = "Smooth fertilizer nitrogen pulse into the surface layer; connected to the crop nitrogen system's Fert_source for corn and held at zero for soybean."]

    # --- Parameters: Hydraulic & Physical ---
    @parameters begin
        Irrigation_Rate = 0.0, [description = "Supplemental irrigation rate in millimetres per day added to rainfall; zero in current scenarios."]
        K_ext = 0.6, [description = "Canopy light extinction coefficient for the interception fraction one minus exp of minus K_ext times LAI."]
        FC = 0.35, [description = "Field capacity volumetric water content of the soil."]
        WP = 0.12, [description = "Wilting point volumetric water content, the lower anchor of available water."]
        SAT = 0.45, [description = "Saturated volumetric water content of the soil, the upper anchor of the aeration index."]
    end
    @parameters begin
        Ksat = 0.05, [description = "Saturated hydraulic conductivity scaling both surface and deep drainage."]
        Z_top = 0.1, [description = "Thickness in metres of the surface soil layer that stores surface water."]
        Z_total = 1.5, [description = "Total soil profile depth in metres over which profile-average water content is computed."]
        k_leach = 0.5, [description = "Fraction of drained water's mineral nitrogen that is leached with the drainage flux."]
    end
    @parameters sand clay om
    @parameters begin
        GW_Depth = 4.0, [description = "Depth to the groundwater table in metres."]
        Cap_Max = 0.003, [description = "Maximum capillary rise flux from the water table in millimetres per day."]
    end
    @parameters begin
        h_max = 1.0, [description = "Maximum canopy height in metres reached at maturity in the height function."]
        Lat = 40.0, [description = "Site latitude in degrees, bound to the shared latitude parameter; enters the Penman-Monteith day-length term."]
    end

    # --- Parameters: Thermal & Mineralization ---
    @parameters tau_base = 1.5 [description = "Soil thermal inertia in days before soil temperature tracks its target, increased by clay and organic matter."]  # Days (Thermal inertia)
    @parameters beta_vpd = 0.8 [description = "Soil surface cooling coefficient in degrees Celsius per kilopascal of VPD under full shade."]  # Cooling coeff (C per kPa)
    @parameters begin
        k_min = 3e-4, [tunable = mineralization_tunable; bounds = (5e-5, 5e-4); description = "Base soil nitrogen mineralization rate per day; tunable for corn within 5e-5 to 5e-4, fixed for soybean."]  # Base mineralization rate
    end
    @parameters k_om_norg = 1.7 [tunable = mineralization_tunable; bounds = (0.0, 2.0); description = "Multiplier of the organic-matter contribution to mineralization; tunable for corn within 0 to 2, fixed for soybean."]
    @parameters uptake_surf_frac [tunable = false; bounds = (0.05, 0.40)]
    @parameters Q10 = 2.0 [description = "Temperature sensitivity of soil nitrogen mineralization, the factor per 10 degrees above 25 C."]
    # Scale transpiration by WSTF: Transpiration = ET_c_eff/1000 * (1 - wstress_extract*(1-WSTF)).
    # wstress_extract=1.0 (corn): potential-rate pumping is cut by water stress,
    # so at the WSTF floor (~0.10) extraction drops to ~0.1*ET_c and the soil can recover.
    # wstress_extract=0.0 (soybean, default): the factor is exactly 1.0 (IEEE), so
    # Transpiration ~ ET_c_eff/1000 holds exactly.
    @parameters wstress_extract = 0.0 [tunable = false; bounds = (0.0, 1.0); description = "Degree to which water stress scales back transpiration extraction: 1 for corn so the soil can recover at the WSTF floor, 0 for soybean so extraction equals canopy ET exactly."]

    # --- Interpolations ---
    @parameters (p_rain::LinearInterpolation)(..)
    @parameters (p_vpd::LinearInterpolation)(..)
    @parameters (p_wind::LinearInterpolation)(..)
    @parameters (p_temp::LinearInterpolation)(..)
    @parameters (p_rad::LinearInterpolation)(..)
    @parameters (p_temp_max::LinearInterpolation)(..)
    @parameters (p_temp_min::LinearInterpolation)(..)
    @parameters d0

    D = Differential(t)

    # Helper function for numerically stable Softplus inside the ODE
    stable_softplus(u, k) = ifelse(k * u > 20.0, u, log1p(exp(k * u)) / k)
    k_drain = k_drain_func(sand, clay, om)

    eqs = [
        # 1. Environmental Inputs
        Rain_Rate ~ eval_itp(p_rain, t + d0),
        VPD ~ eval_itp(p_vpd, t + d0),
        Wind ~ eval_itp(p_wind, t + d0),
        T_avg ~ eval_itp(p_temp, t + d0),
        T_max ~ eval_itp(p_temp_max, t + d0),
        T_min ~ eval_itp(p_temp_min, t + d0),
        Rad ~ eval_itp(p_rad, t + d0),
        doy ~ d0 + t,

        # 2. Thermal Dynamics (Rad is in J/m²/day from data; convert to MJ/m²/day for sensible heat)
        let shade = exp(-0.5 * LAI), alpha_rad = alpha_rad_func(sand, clay, om, W_surface), T_target =
                T_avg + (alpha_rad * Rad * shade / 1e6) - (beta_vpd * VPD * (1.0 - shade)), tau = max(1.0, tau_base * (1.0 + 0.5 * (clay / 100.0) + 0.5 * (om / 5.0)))

            [D(T_soil) ~ (T_target - T_soil) / tau]
        end...,

        # Clamped boundaries: raw physical parameters keep the indices inside their physical range
        θ_rel_root ~ clamp((W_root - WP) / (FC - WP + 1e-6), 0.0, 1.5),
        # Aeration index: 0 = Field Capacity, 1 = Completely Saturated
        θ_sat_root ~ clamp((W_root - FC) / (SAT - FC + 1e-6), 0.0, 1.0),

        # 3. Canopy height from DVS (monotonic, no senescence shrinkage)
        crop_height ~ h_max * (1.0 - exp(-3.0 * max(DVS, 0.0))),

        # 4. Penman-Monteith ET_c with canopy conductance
        r_a ~ aerodynamic_resistance(Wind, crop_height),
        ET_c ~ penman_monteith_etc(Rad, T_avg, T_max, T_min, VPD, Wind, Lat, doy, r_s, r_a),

        # 5. Hydraulic Properties
        let θ_rel_surf = clamp((W_surface - WP) / (FC - WP + 1e-6), 0.0, 1.5)
            [
                W_content ~ (W_surface * Z_top + W_root * (Z_total - Z_top)) / Z_total,

                # CAPILLARY RISE (Cleaned up boundary handling, no Sponge_Factor)
                Capillary_Rise ~ let
                    h_e = 0.1 + 0.8 * (FC - 0.1)
                    dist = max(0.01, GW_Depth - h_e - Root_Depth)
                    suction_drive = max(0.0, 1.0 - θ_rel_root)
                    b_phys = 1.0 + 2.0 * (sand / 100.0)
                    a_phys = 1.0 + 0.5 * (clay / 100.0)
                    Cap_Max * suction_drive * (1.0 / (1.0 + a_phys * (dist / h_e)^b_phys))
                end,
                ET_c_eff ~ ET_c * (1.0 - exp(-K_ext * LAI)),
                Evaporation ~ ET_c * exp(-K_ext * LAI) * (θ_rel_surf^2) / 1000,
                # Corn (wstress_extract=1): scale extraction by WSTF so floor-day
                # pumping is ~0.1*ET_c and recharge can rebuild W_root. Soybean
                # (wstress_extract=0) keeps (1 - 0*(1-WSTF)) == 1.0 (IEEE).
                Transpiration ~ (ET_c_eff / 1000) * (1.0 - wstress_extract * (1.0 - WSTF)),

                # SIMPLE DRAINAGE — Ksat × stable_softplus above FC
                # Ksat already provides the full clay–sand texture gradient.
                # No relative-conductivity scaling needed for daily crop water balance.
                Drain_Surf ~ Ksat * stable_softplus(W_surface - FC, k_drain),
                Drain_Deep ~ Ksat * stable_softplus(W_root - FC, k_drain),

                # 6. NITROGEN DYNAMICS
                let
                    # Cap fT so it doesn't explode above 40C
                    T_adj = clamp(T_soil, 0.0, 40.0)
                    fT = Q10^((T_adj - 25.0) / 10.0)
                    fW = exp(-(W_root - FC)^2 / (2 * 0.15^2))
                    f_protect = 1.0 - 0.3 * (clay / 100.0)
                    f_sand = 1.0 - 0.4 * (sand / 100.0)
                    N_min ~
                        k_min *
                        N_org_pool *
                        (1.0 + k_om_norg * om / 10.0) *
                        fT *
                        fW *
                        f_protect *
                        f_sand
                end,

                # RESERVOIR DEPLETION
                D(N_org_pool) ~ -N_min,
                N_soil ~ N_surface + N_root,
                N_leach_surf ~ Drain_Surf * N_surface * k_leach,
                N_leach_deep ~ Drain_Deep * N_root * k_leach,

                # MIXING (water ratio capped to prevent cubic blowup)
                let
                    D_base = 0.08
                    w_ratio = min(2.0, W_root / (FC + 1e-6))
                    eff_mixing = D_base * w_ratio^3
                    N_uptake_surf = uptake_surf_frac * N_uptake
                    N_uptake_root = (1.0 - uptake_surf_frac) * N_uptake

                    [
                        D(N_surface) ~
                            -N_leach_surf -
                            eff_mixing * (N_surface - N_root) -
                            N_uptake_surf + Fert_source,
                        D(N_root) ~
                            N_leach_surf + eff_mixing * (N_surface - N_root) + N_min -
                            N_uptake_root - N_leach_deep,
                    ]
                end...,

                # 7. WATER MASS BALANCE
                D(W_surface) ~
                    (Rain_Rate + Irrigation_Rate - Evaporation - Drain_Surf) / Z_top,
                D(W_root) ~
                    (Drain_Surf + Capillary_Rise - Transpiration - Drain_Deep) /
                    (Z_total - Z_top),
            ]
        end...,
    ]
    return System(eqs, t; name=name)
end

"""
    WaterStressSystem(; name, t)

Water stress factor ODE system. Computes `WSTF` from root-zone water
content relative to field capacity and wilting point, driving stomatal
closure and growth reduction. Shared by both soybean and corn models.
"""
function WaterStressSystem(; name, t)
    @variables begin
        WSTF(t), [description = "Water stress factor (0.10 floor to 1): fractional transpirable soil water relative to the depletion threshold, driving stomatal closure, photosynthesis and grain stress."]
        W_root(t), [description = "Root-zone volumetric water content copied from the soil subsystem; the water pool the stress factor is computed from."]
        Root_Depth(t), [description = "Root depth in metres copied from the biomass subsystem; scales the transpirable soil water store."]
    end
    @variables begin
        ET_c(t), [description = "Canopy-transpiration ET demand copied from the soil subsystem; raises the depletion threshold on high-demand days."]
        TAW(t), [description = "Total available water in millimetres: root-zone wetness above wilting point times rooting depth."]
        CP_eff(t), [description = "Critical point of depletion: the root-zone water content at which transpiration starts to be limited, wilting point plus the unfractioned band below p_threshold."]
        p_threshold(t), [description = "Fraction of available water usable before stress, adjusted for ET demand and soil texture and clamped to 0.01 to 0.7."]
    end

    @parameters begin
        FC = 0.35, [description = "Field capacity volumetric water content of the soil."]
        WP = 0.12, [description = "Wilting point volumetric water content of the soil."]
    end
    @parameters sand clay om
    @parameters p_base = 0.50 [tunable = true; bounds = (0.2, 0.8); description = "Base fraction of available water usable before stress appears (FAO-style p); tunable within 0.2 to 0.8."]
    @parameters WSTF_floor = 0.10 [description = "Floor of the water stress factor (0.10): the residual stomatal activity at complete depletion, so the crop recovers rather than flatlining."]
    @parameters λ_p = 0.04 [description = "Slope translating daily ET demand into the depletion threshold: higher demand means stress starts earlier."]
    @parameters c_sand = 0.15 [tunable = true; bounds = (0.05, 0.35); description = "Sand-content adjustment raising the depletion threshold; tunable within 0.05 to 0.35."]
    @parameters c_clay = 0.05 [tunable = true; bounds = (0.0, 0.15); description = "Clay-content adjustment lowering the depletion threshold; tunable within 0 to 0.15."]
    @parameters c_om = 0.03 [tunable = true; bounds = (0.0, 0.10); description = "Organic-matter adjustment lowering the depletion threshold; tunable within 0 to 0.10."]

    eqs = [
        TAW ~ max(0.0, (W_root - WP) * Root_Depth),
        let awc = FC - WP
            FAW = TAW / (awc * Root_Depth + 1e-6)
            texture_adj =
                c_sand * (sand / 100.0) - c_clay * (clay / 100.0) - c_om * (om / 10.0)

            [
                p_threshold ~ clamp(p_base + λ_p * (5.0 - ET_c) + texture_adj, 0.01, 0.7),
                CP_eff ~ WP + (1.0 - p_threshold) * awc,
                WSTF ~ let
                    ratio = FAW / (1.0 - p_threshold)
                    Ks = min(ratio, 1.0)
                    WSTF_floor + (1.0 - WSTF_floor) * Ks
                end,
            ]
        end...,
    ]
    return System(eqs, t; name=name)
end

"""
    NitrogenSystem(; name, t)

Soybean nitrogen dynamics ODE system. Tracks plant N uptake, biological
N fixation via rhizobia symbiosis, N translocation to grain, and
N stress factor (NSTF). Fixation incurs a carbon cost (`Fixation_Cost`)
deducted from NPP.
"""
function NitrogenSystem(; name, t)
    @variables begin
        N_amount(t) = 5e-3, [description = "Plant nitrogen pool in kilograms of nitrogen per square metre: uptake plus fixation minus translocation to grain."]
        NSTF(t), [description = "Nitrogen stress factor (0 to 1): a logistic of tissue nitrogen concentration against the declining critical dilution curve; damps photosynthesis and SLA."]
        N_uptake(t), [description = "Root nitrogen uptake rate: Michaelis-Menten scavenging from both soil layers, scaled by soil temperature, plant fullness, root depth reach and tissue capacity."]
        Translocation(t), [description = "Nitrogen flux to grain: mobile vegetative nitrogen times pod readiness and a grain-N demand gate, the drain that builds grain protein."]
        N_root(t), [description = "Root-zone mineral nitrogen concentration copy from the soil subsystem, one of the two scavenging layers."]
        N_surface(t), [description = "Surface-layer mineral nitrogen concentration copy from the soil subsystem, the other scavenging layer weighted by uptake_surf_frac."]
    end
    @variables begin
        N_grain(t) = 0.0, [description = "Grain nitrogen pool in kilograms of nitrogen per square metre: accumulates only via translocation; drives protein content."]
        Protein_Content(t), [description = "Grain protein content in percent: grain nitrogen over grain biomass times 6.25 times 100 (the standard N-to-protein factor)."]
    end
    @variables begin
        W_rt(t), [description = "Root biomass copied from the biomass subsystem; gates nodule vitality for fixation."]
        W_st(t), [description = "Stem biomass copied from the biomass subsystem; sets the stem nitrogen capacity."]
        W_lv(t), [description = "Leaf biomass copied from the biomass subsystem; sets the vegetative nitrogen capacity."]
        W_so(t), [description = "Grain biomass copied from the biomass subsystem; sets the grain nitrogen capacity and pod readiness."]
        Root_Depth(t), [description = "Root depth in metres copied from the biomass subsystem; scales the volumetric reach of uptake."]
        DVS(t), [description = "Development stage copied from the phenology subsystem; shuts down fixation near maturity."]
        NPP(t), [description = "Net primary production copied from the biomass subsystem; the growth pull behind nitrogen demand."]
        NPP_d(t) = 0.0, [description = "Nitrogen demand-smoothed NPP: a tau_n-lagged copy of net primary production used by demand-driven uptake and fixation so those paths stay acyclic."]
    end
    @variables N_fixation(t) [description = "Biological nitrogen fixation rate: demand-driven, gated by root nodule vitality, soil temperature, pH and maturity shutdown, capped by n_fix_max."]
    @variables Fixation_Cost(t) [description = "Carbon cost of nitrogen acquisition per day: fixation times the glucose cost per N plus uptake times the uptake cost per N; deducted from NPP."]
    @variables T_soil(t) [description = "Soil temperature in degrees Celsius copied from the soil subsystem; sets the uptake and fixation temperature responses."]
    @variables begin
        W_so_growth(t), [description = "Grain carbon growth rate: smoothed NPP times shoot, grain and conversion shares, the driver of grain nitrogen demand."]
        N_demand_grain(t), [description = "Grain nitrogen demand: grain carbon growth times the grain nitrogen fraction n_so; gates translocation to grain and feeds the demand pull behind fixation."]
        N_demand_d(t) = 0.0, [description = "Tau_n-lagged grain nitrogen demand, smoothing N_demand_grain so the fixation carbon cost cannot form an algebraic cycle with NPP."]
    end

    @parameters begin
        n_max = 0.05, [description = "Nitrogen concentration of leaf tissue at full nutrition, the capacity term of the shared nitrogen pool."]
        n_max_st = 0.035, [description = "Nitrogen concentration of stem tissue at full nutrition."]
        n_min = 0.015
        n_so = 0.06, [description = "Nitrogen fraction of grain dry matter (0.06 for soybean, about 35 percent protein)."]
    end
    @parameters begin
        k_uptake = 0.02, [tunable = true; bounds = (0.01, 0.08); description = "Base nitrogen uptake rate per day; tunable within 0.01 to 0.08."]
        k_trans = 0.05, [tunable = true; bounds = (0.04, 0.08); description = "Maximum translocation rate of mobile nitrogen to grain per day; tunable within 0.04 to 0.08."]
    end
    @parameters T_uptake_opt = 22.0 [description = "Soil temperature in degrees Celsius at which nitrogen uptake is fastest (22), damped away quadratically."]
    @parameters begin
        k_uptake_T = 0.4, [tunable = false; bounds = (0.1, 1.0); description = "Steepness of the soil temperature damping of uptake around T_uptake_opt."]
        L_uptake_T = 0.2, [tunable = false; bounds = (0.05, 0.5); description = "Lower bound of the soil temperature response to uptake, the relative uptake retained at cold soil temperatures."]
    end
    @parameters RD_max = 1.2 [description = "Maximum root depth in metres used to normalise the volumetric reach of nitrogen uptake (1.2 for soybean)."]
    @parameters begin
        glucose_cost_per_n = 3.5, [description = "Glucose cost in carbon units per kilogram of nitrogen fixed by rhizobia."]
        uptake_cost_per_n = 1.2, [description = "Carbon cost in carbon units per kilogram of nitrogen taken up from the soil."]
    end

    # NEW SCAVENGING PARAMETERS
    @parameters K_m = 0.005 [description = "Michaelis constant: the soil mineral nitrogen concentration at half-maximal scavenging uptake."]  # Michaelis constant (soil N concentration for half-max uptake)
    @parameters k_smooth = 75.0, [tunable = false; bounds = (50.0, 250.0); description = "Steepness of the logistic nitrogen stress response around the critical dilution curve."]
    @parameters ncrit_max = 0.025, [tunable = false; bounds = (0.020, 0.045); description = "Critical leaf nitrogen concentration at emergence above which the crop is not N stressed."]
    @parameters ncrit_min = 0.015, [tunable = false; bounds = (0.008, 0.022); description = "Critical leaf nitrogen concentration at maturity, the floor of the declining dilution curve."]
    @parameters kncrit_dil = 0.5, [tunable = false; bounds = (0.2, 1.5); description = "Decline rate of the critical nitrogen dilution curve with development stage (Justes-style exponential)."]
    @parameters k_fix_base = 0.1, [tunable = true; bounds = (0.05, 0.20); description = "Base fixation rate coefficient multiplying the demand pull; tunable within 0.05 to 0.20."]
    @parameters n_fix_max = 0.0004, [tunable = true; bounds = (0.0001, 0.0008); description = "Cap on biological fixation rate in kilograms of nitrogen per square metre per day; tunable within 1e-4 to 8e-4."]
    @parameters k_half_trans = 6.0e-5 [description = "Half-saturation of the grain nitrogen demand gate: below this demand, translocation to grain slows so the canopy keeps nitrogen late in the season."]  # Half-saturation of grain N demand gating translocation
    @parameters uptake_surf_frac [tunable = false; bounds = (0.05, 0.40)]
    @parameters τ_n = 1.0 [description = "Relaxation time in days of the demand-smoothing states NPP_d and N_demand_d, keeping the fixation cost loop acyclic."]
    @parameters ph [tunable = false] # soil pH (SoilGrids phh2o); bound from ph_shared
    @parameters ph_half = 5.8 [tunable = false; bounds = (5.2, 6.2); description = "Soil pH at which the fixation pH response is half maximal (5.8); rhizobial nodulation is acid-sensitive below about 6."]
    @parameters k_ph = 8.0 [tunable = false; bounds = (3.0, 15.0); description = "Steepness of the soil pH suppression of fixation, the sigmoid that shuts nodulation down below about 5.8 pH."]

    D = Differential(t)

    eqs = [
        D(NPP_d) ~ (NPP - NPP_d) / τ_n,  # Smoothed NPP for demand-driven processes
        # 1. Smooth NSTF (Logistic with critical N dilution curve)
        # ncrit_eff = critical N concentration declining with DVS
        # (Justes et al. 1994 dilution curve formulation)
        let
            total_mass = W_lv + W_st + 1e-9
            conc = N_amount / total_mass
            ncrit_eff = (ncrit_max - ncrit_min) * exp(-kncrit_dil * DVS) + ncrit_min
            NSTF ~ 1.0 / (1.0 + exp(-k_smooth * (conc - ncrit_eff)))
        end,

        # 2. Root-Limited Uptake with Scavenging (Michaelis-Menten)
        # 
        N_uptake ~ let
            shared_cap = (W_lv * n_max) + (W_st * n_max_st) + (W_so * n_so) + 1e-9
            fullness = N_amount / shared_cap
            satiety = max(0.0, 1.0 - fullness^2)

            # Split root access between surface and root zone
            scavenging_root = N_root / (K_m + N_root)
            scavenging_surf = N_surface / (K_m + N_surface)
            scavenging =
                (1.0 - uptake_surf_frac) * scavenging_root +
                    uptake_surf_frac * scavenging_surf

            # Volumetric root expansion
            root_depth_ratio = Root_Depth / RD_max
            fractal_reach = root_depth_ratio^1.5

            k_uptake *
                damped_response(T_soil, T_uptake_opt, -k_uptake_T, L_uptake_T) *
                scavenging *
                shared_cap *
                satiety *
                fractal_reach
        end,

        # 3. Fixation (demand-driven: growth pull + grain N demand pull)
        N_fixation ~ let
            # GROWTH DEMAND (The "Pull")
            # Scales with the smoothed growth demand (NPP_d) plus the smoothed
            # grain N demand; the fixed weight of 3.0 balances the two terms.
            demand_pull = NPP_d * n_max * 3.0 + N_demand_d

            shared_cap = (W_lv * n_max) + (W_st * n_max_st) + (W_so * n_so) + 1e-9
            fullness = N_amount / shared_cap
            satiety = max(0.0, 1.0 - fullness^4)

            # ROOT INFRASTRUCTURE (The "Gatekeeper")
            # We use a squared Hill function to ensure fixation stays near zero 
            # until W_rt is significant (around t=20 to 30)
            km_nodules = 0.05
            vitality = (W_rt^2) / (W_rt^2 + km_nodules^2)

            # MATURITY SHUTDOWN
            # Fixation stays active through most of pod-fill (soybeans fix N
            # heavily during R3–R6) and only tapers near maturity (DVS 1.9),
            # so the supply does not run out exactly when grain N demand is
            # highest.
            age_shutdown = 1.0 / (1.0 + exp(10.0 * (DVS - 1.9)))
            fT_fix = exp(-(T_soil - 28.0)^2 / (2 * 5.0^2))
            # SOIL pH: Rhizobium nodulation is acid-sensitive; suppress fixation
            # below ~6.0 (sigmoid centered on ph_half). Near-neutral pH ~ f_pH=1.
            f_pH = 1.0 / (1.0 + exp(-k_ph * (ph - ph_half)))
            k_fix = k_fix_base * fT_fix * f_pH

            raw_fix = k_fix * demand_pull * satiety * vitality * age_shutdown
            n_fix_max * tanh(raw_fix / n_fix_max)
        end,

        # 4. Translocation — demand-gated: N only moves to grain at the rate
        #    grain carbon is actually accumulating (N_demand_grain = W_so_growth
        #    × n_so). Draining mobile N at k_trans×mobile regardless of need
        #    would deplete N_amount (→ low NSTF → assimilation collapse) even
        #    in good years. Gating on grain demand keeps vegetative N high
        #    during fill while still supplying grain N.
        Translocation ~ let
            # Keep the soft-start trigger for when pods first appear
            sink_readiness = W_so^2 / (W_so^2 + 0.005^2)

            # Vegetative structural retention, set slightly low to mimic canopy yellowing
            structural_N = (W_lv + W_st) * 0.006 + (W_rt * 0.004)
            mobile_N = max(0.0, N_amount - structural_N)

            # Grain-N-demand gate: fast fill (high W_so_growth) pulls N fast,
            # but as grain growth tapers the drain shuts off so the canopy
            # keeps assimilating N late in the season.
            demand_gate = N_demand_grain / (N_demand_grain + k_half_trans)

            k_trans * mobile_N * sink_readiness * demand_gate
        end,
        Fixation_Cost ~ (N_fixation * glucose_cost_per_n) + (N_uptake * uptake_cost_per_n),
        D(N_amount) ~ N_uptake + N_fixation - Translocation,
        D(N_grain) ~ Translocation,

        # Grain N demand follows grain carbon growth at the grain N fraction
        # (n_so ≈ 6% N in soybean grain). W_so_growth is connected to
        # nitro.NPP_d*f_sh*f_so*cvf_so in the soybean system connections.
        N_demand_grain ~ W_so_growth * n_so,
        # Smooth the grain-N demand through a state so the fixation path
        # (demand_pull → N_fixation → Fixation_Cost → NPP → f_so →
        # W_so_growth → N_demand_grain) is not an algebraic cycle. N_demand_d
        # lags by τ_n (~1 d), which is negligible at fill time scales.
        D(N_demand_d) ~ (N_demand_grain - N_demand_d) / τ_n,

        # Smooth Protein Content Calculation
        Protein_Content ~ (N_grain / (W_so + 1e-6)) * 6.25 * 100,
    ]
    return System(eqs, t; name=name)
end

"""
    NitrogenSystemCorn(; name, t)

Corn nitrogen dynamics ODE system. Tracks plant N uptake and translocation
to grain, but unlike `NitrogenSystem` for soybean, there is NO biological
N fixation. Corn (C4 grass) does not host Rhizobium symbiosis.

Key differences from soybean's `NitrogenSystem`:
1. No N fixation — all N comes from soil uptake.
2. `Fixation_Cost` carries only the uptake carbon cost
   (`N_uptake * uptake_cost_per_n`); no fixation term.
3. Wider critical N concentrations reflecting corn's higher N demand
   (n_so = 0.015, n_max = 0.04 vs soybean's 0.06/0.05).
4. Grain-N translocation is demand-gated on grain carbon growth and
   mass-balance-capped at (1 + delta_trans)·n_so·W_so_growth;
   satiety counts N_grain so total season
   N uptake is capped by whole-plant tissue N.
"""
function NitrogenSystemCorn(; name, t)
    # ========== CORN NITROGEN DYNAMICS ==========
    # Corn is a grass (C4) with NO biological N fixation — unlike
    # soybean (C3 legume) which hosts Rhizobium nodules. This is the
    # single biggest structural difference in the N system.
    #
    # Key differences from soybean's N system:
    #
    #   1. No N fixation: All N comes from soil uptake. No rhizobia
    #      symbiosis — Fixation_Cost charges only root uptake cost.
    #
    #   2. D(N_amount) ~ N_uptake - Translocation: The N_fixation
    #      term is dropped entirely.
    #
    #   3. Lower grain N concentration (n_so = 0.015): Corn grain is
    #      ~1.2% N (≈7.5% protein) vs soybean's ~6% N (≈35% protein).
    #      This is because corn grain is starch-dominant while soybean
    #      grain is protein-and-oil dominant.
    #
    #   4. Lower vegetative N fractions (n_max = 0.04, n_max_st = 0.02):
    #      Corn leaves and stems have lower N content per unit dry
    #      matter than soybean leaves.
    #
    #   5. Higher uptake rate (k_uptake = 0.03): Corn is an aggressive
    #      N scavenger with a dense, fibrous root system. It typically
    #      takes up 150–250 kg N/ha over a season vs soybean's
    #      ~200–300 kg N/ha (of which ~50% is fixed).
    #
    #   6. Lower ncrit_max (0.030 vs 0.040): Corn's critical N
    #      concentration (the point at which N stress becomes half-max)
    #      is lower, reflecting its ability to maintain function at
    #      lower tissue N concentrations.
    #
    # The Protein_Content formula (N_grain / W_so × 6.25 × 100) is the
    # same, but with n_so = 0.015 it naturally produces ~7.5% grain
    # protein instead of soybean's ~35%.
    # ===============================================================

    @variables begin
        N_amount(t) = 5e-3, [description = "Plant nitrogen pool in kilograms of nitrogen per square metre: soil uptake minus translocation to grain; corn has no fixation term."]
        NSTF(t), [description = "Nitrogen nutrition index (0 to 1): a Hill response of tissue nitrogen relative to the critical dilution curve, mapped through nni_half and k_smooth; damps photosynthesis and accelerates senescence."]
        N_uptake(t), [description = "Root nitrogen uptake rate: Michaelis-Menten scavenging from both soil layers plus a homeostatic demand pull that holds tissue nitrogen at the critical concentration while soil supply lasts; whole-plant satiety counts grain N so uptake cannot run unbounded."]
        Translocation(t), [description = "Nitrogen flux to grain: demand-gated mobile nitrogen draw, floored at grain_floor times demand and capped at (1 plus delta_trans) times demand and at the draw rate itself."]
        N_root(t), [description = "Root-zone mineral nitrogen concentration copy from the soil subsystem, one of the two scavenging layers."]
        N_surface(t), [description = "Surface-layer mineral nitrogen concentration copy from the soil subsystem, the other scavenging layer weighted by uptake_surf_frac."]
        DVS(t), [description = "Development stage copied from the phenology subsystem; times the fertilizer pulses."]
    end
    @variables begin
        N_grain(t) = 0.0, [description = "Grain nitrogen pool in kilograms of nitrogen per square metre: accumulates only via translocation; drives protein content and caps whole-plant uptake."]
        Protein_Content(t), [description = "Grain protein content in percent: grain nitrogen over grain biomass times 6.25 times 100; about 7.5 percent at the corn grain N fraction."]
    end
    @variables begin
        W_rt(t), [description = "Root biomass copied from the biomass subsystem; enters the structural nitrogen retained in the canopy."]
        W_st(t), [description = "Stem biomass copied from the biomass subsystem; sets the stem nitrogen capacity."]
        W_lv(t), [description = "Leaf biomass copied from the biomass subsystem; sets the vegetative nitrogen capacity."]
        W_so(t), [description = "Grain biomass copied from the biomass subsystem; sets the grain nitrogen capacity and sink readiness."]
        Root_Depth(t), [description = "Root depth in metres copied from the biomass subsystem; scales the volumetric reach of uptake."]
        NPP(t), [description = "Net primary production copied from the biomass subsystem; the driver of the demand pull and grain growth."]
        NPP_d(t) = 0.0, [description = "Nitrogen demand-smoothed NPP: a tau_n-lagged copy of net primary production used by the demand-driven uptake pull so the path stays acyclic."]
    end
    @variables begin
        W_so_growth(t), [description = "Grain carbon growth rate: smoothed NPP times shoot, grain and conversion shares, the driver of grain nitrogen demand."]
        N_demand_grain(t), [description = "Grain nitrogen demand: grain carbon growth times the grain nitrogen fraction n_so."]
        N_demand_d(t) = 0.0, [description = "Tau_n-lagged grain nitrogen demand, smoothing N_demand_grain for the uptake pull, the translocation gate and grain respiration."]
    end
    @variables begin
        Fixation_Cost(t), [description = "Carbon cost of nitrogen acquisition per day: root uptake times the uptake cost per nitrogen; charged because corn has no free fixation."]
        Fert_source(t), [description = "Smooth fertilizer nitrogen pulse per day: the derivative of steep sigmas at the two DVS crossings, scaled by Fert_scale, delivering exactly N_Fert_1 and N_Fert_2 over each crossing."]
    end
    @variables T_soil(t) [description = "Soil temperature in degrees Celsius copied from the soil subsystem; sets the uptake temperature response."]

    # N fractions: lower than soybean across the board
    @parameters begin
        n_max = 0.04, [description = "Nitrogen concentration of leaf tissue at full nutrition (0.04 for corn), the capacity term of the shared nitrogen pool."]
        n_max_st = 0.02, [description = "Nitrogen concentration of stem tissue at full nutrition (0.02 for corn)."]
        n_min = 0.008
        n_so = 0.015, [description = "Nitrogen fraction of grain dry matter (0.015 for corn, about 7.5 percent protein)."]
    end
    @parameters begin
        k_uptake = 0.03, [tunable = true; bounds = (0.01, 0.25); description = "Base nitrogen uptake rate per day for corn's aggressive fibrous root scavenging; tunable within 0.01 to 0.25."]
        k_trans = 0.05, [tunable = true; bounds = (0.04, 0.08); description = "Maximum translocation rate of mobile nitrogen to grain per day; tunable within 0.04 to 0.08."]
        # Demand-driven uptake ("pull"): the plant takes up N to hold tissue
        # N at the critical dilution concentration whenever the soil can
        # supply it. Without it corn's supply-limited uptake cannot keep up
        # with early canopy growth: tissue N dilutes below critical, NSTF
        # collapses, and the plant shrinks its canopy to conserve N (a peak
        # LAI around 4 instead of corn's typical 5–7). The pull is
        # proportional to the N deficit below critical and gated by the
        # soil's available N, so it can never create N from nothing.
        k_demand = 0.1, [tunable = true; bounds = (0.0, 2.0); description = "Strength of the homeostatic demand pull: nitrogen uptake proportional to the tissue nitrogen deficit below the critical concentration, gated by soil availability; prevents early canopy growth from diluting below critical. Tunable within 0 to 2."]
    end
    @parameters T_uptake_opt = 22.0 [description = "Soil temperature in degrees Celsius at which nitrogen uptake is fastest (22), damped away quadratically."]
    @parameters begin
        k_uptake_T = 0.4, [tunable = false; bounds = (0.1, 1.0); description = "Steepness of the soil temperature damping of uptake around T_uptake_opt."]
        L_uptake_T = 0.2, [tunable = false; bounds = (0.05, 0.5); description = "Lower bound of the soil temperature response to uptake, the relative uptake retained at cold soil temperatures."]
    end
    @parameters RD_max = 1.2 [description = "Maximum root depth in metres used to normalise the volumetric reach of nitrogen uptake."]
    @parameters begin
        glucose_cost_per_n = 3.5
        uptake_cost_per_n = 1.2, [description = "Carbon cost in carbon units per kilogram of nitrogen taken up from the soil."]
    end
    @parameters begin
        # Half-saturation of grain N demand gating translocation.
        # N_demand_grain is typically 1.5-3e-4, so a small half-saturation
        # (6e-5) saturates the gate at 0.77-0.85 and makes Translocation
        # supply-bound at k_trans·mobile_N. The default 2e-4 keeps the gate
        # in its responsive mid-range (about 0.43-0.60 at typical demand),
        # where grain N responds to demand instead of either saturating or
        # closing.
        k_half_trans = 2.0e-4, [tunable = true; bounds = (1.0e-4, 2.0e-3); description = "Half-saturation of the grain nitrogen demand gate on translocation; 2e-4 keeps the gate in its responsive mid-range over typical grain N demand. Tunable within 1e-4 to 2e-3."]
        # Grain-N mass-balance slack: Translocation is capped at
        # (1 + delta_trans) × n_so·W_so_growth (see the Translocation eq).
        # 0 = strict mass balance (protein asymptotes to n_so·6.25 ≈ 9.4%);
        # 1 = allow 2× concurrent-growth N (headroom for genuine remobilization).
        delta_trans = 0.5, [tunable = true; bounds = (0.0, 1.0); description = "Grain-N mass-balance slack: translocation may exceed concurrent grain growth by this fraction; 0 is strict mass balance, 1 allows a 2x remobilisation headroom. Tunable within 0 to 1."]
        # Grain protein floor: Translocation is also floored at
        # grain_floor × N_demand_grain (see the Translocation eq), so grain N
        # cannot fall below grain_floor·n_so·6.25·100 ≈ 8.06% protein no
        # matter where k_half_trans or k_trans land. Without it a large
        # k_half_trans shrinks `demand_gate` while the growth-proportional
        # respiration term inflates the W_so denominator, and
        # Protein_Content = N_grain/W_so·625 collapses toward zero.
        # Not tunable: a guard rail, like N_Fert_*.
        grain_floor = 0.86, [tunable = false; description = "Lower bound on translocation as a fraction of grain nitrogen demand, guaranteeing grain protein cannot collapse below about 8 percent no matter where the other gates land. Guard rail, not tunable."]
    end
    # Fixed fertilizer pulses (kg N/m² at DVS crossings), applied by
    # smooth DVS sigmoids during the ODE integration. Not
    # tunable: agronomic prescriptions rather than fitted quantities.
    @parameters k_fert = 80.0 [description = "Steepness of the fertilizer pulse sigmas in DVS: the pulse width at each prescribed crossing."]
    @parameters N_Fert_1 = 0.003 [tunable = false; description = "Size of the first fertilizer pulse in kilograms of nitrogen per square metre, applied as a smooth DVS-triggered integral. Agronomic prescription, not tunable."]
    @parameters N_Fert_2 = 0.012 [tunable = false; description = "Size of the second fertilizer pulse in kilograms of nitrogen per square metre. Agronomic prescription, not tunable."]
    # Per-scenario management multiplier on the two fertilizer pulses
    # (the pulses' base total is 150 kg N/ha). Fixed at 1.0 for the shipped
    # scenarios; it is the hook a user sets to change N management for their
    # own run.
    @parameters Fert_scale = 1.0 [tunable = false; description = "Per-scenario management multiplier on both fertilizer pulses; 1.0 keeps the base 150 kg N per hectare. Non-tunable."]
    @parameters Fert_DVS_1 = 0.15 [tunable = false; description = "Development stage of the first fertilizer pulse (0.15, early vegetative)."]
    @parameters Fert_DVS_2 = 0.55 [tunable = false; description = "Development stage of the second fertilizer pulse (0.55, before rapid nitrogen uptake)."]
    @parameters K_m = 0.005 [description = "Michaelis constant: the soil mineral nitrogen concentration at half-maximal scavenging uptake."]
    @parameters k_smooth = 75.0, [tunable = true; bounds = (10.0, 40.0); description = "Steepness of the nitrogen nutrition index Hill response; tunable within 10 to 40 to set how sharp the N stress transition is."]
    # NNI midpoint and floor for the NSTF Hill response. At NNI = nni_half
    # the crop is halfway between the floor and full N sufficiency; the
    # steepness is `k_smooth` above. Fixed: they define the NNI scale, while
    # k_smooth sets how sharp the transition is.
    @parameters nni_half = 0.70 [tunable = false; description = "Nitrogen nutrition index at which the stress response is halfway between its floor and full sufficiency; fixed because it defines the NNI scale. Non-tunable."]
    @parameters nni_floor = 0.0 [tunable = false; description = "Floor of the nitrogen nutrition index stress response (0 for corn). Non-tunable."]
    @parameters ncrit_max = 0.030, [tunable = false; bounds = (0.020, 0.045); description = "Critical leaf nitrogen concentration at emergence above which the crop is not N stressed (0.030 for corn, lower than soybean)."]
    @parameters ncrit_min = 0.008, [tunable = false; bounds = (0.005, 0.015); description = "Critical leaf nitrogen concentration at maturity, the floor of the declining dilution curve."]
    @parameters kncrit_dil = 0.8, [tunable = false; bounds = (0.3, 2.0); description = "Decline rate of the critical nitrogen dilution curve with development stage (Justes-style exponential)."]
    @parameters uptake_surf_frac [tunable = false; bounds = (0.05, 0.40)]
    @parameters τ_n = 1.0 [description = "Relaxation time in days of the demand-smoothing states NPP_d and N_demand_d, keeping the demand loops acyclic."]
    D = Differential(t)

    σ1 = 1.0 / (1.0 + exp(-k_fert * (DVS - Fert_DVS_1)))
    σ2 = 1.0 / (1.0 + exp(-k_fert * (DVS - Fert_DVS_2)))

    eqs = [
        # Smoothed NPP for demand-driven processes (same as soybean)
        D(NPP_d) ~ (NPP - NPP_d) / τ_n,

        # NSTF: nitrogen nutrition index (NNI) against the critical N
        # dilution curve. The plant regulates tissue N concentration onto
        # `ncrit_eff`, so `conc/ncrit_eff` is the meaningful quantity: a
        # logistic evaluated exactly at its inflection (conc ≈ ncrit_eff)
        # would sit near 0.45 whatever the N supply, making N a fixed
        # assimilation tax that fertilizer cannot move. The Hill form maps
        # NNI ≈ 1 (at/above critical) to ~1.0 and falls smoothly toward zero
        # when the plant is genuinely deficient.
        let
            total_mass = W_lv + W_st + 1e-9
            conc = N_amount / total_mass
            ncrit_eff = (ncrit_max - ncrit_min) * exp(-kncrit_dil * DVS) + ncrit_min
            nni = conc / (ncrit_eff + 1e-9)
            NSTF ~ hill_damped_response(nni, nni_half, -k_smooth, nni_floor)
        end,

        # Root N uptake: Michaelis-Menten scavenging from two soil
        # layers. Same formula as soybean but with lower shared_cap
        # (reflecting lower tissue N fractions) and higher k_uptake.
        # Satiety counts N_grain too: vegetative fullness alone never sees
        # N already locked in grain, so uptake could run without bound.
        # With N_grain in the numerator the whole-plant pool caps near
        # shared_cap.
        N_uptake ~ let
            shared_cap = (W_lv * n_max) + (W_st * n_max_st) + (W_so * n_so) + 1e-9
            fullness = (N_amount + N_grain) / shared_cap
            satiety = max(0.0, 1.0 - fullness^2)
            scavenging_root = N_root / (K_m + N_root)
            scavenging_surf = N_surface / (K_m + N_surface)
            scavenging =
                (1.0 - uptake_surf_frac) * scavenging_root +
                    uptake_surf_frac * scavenging_surf
            root_depth_ratio = Root_Depth / RD_max
            fractal_reach = root_depth_ratio^1.5
            supply =
                k_uptake *
                    damped_response(T_soil, T_uptake_opt, -k_uptake_T, L_uptake_T) *
                    scavenging *
                    shared_cap *
                    satiety *
                    fractal_reach
            # --- Demand pull (homeostatic uptake) ---
            # Tissue N is held at the critical dilution concentration when
            # the soil can supply it, exactly as a well-fertilized field
            # behaves. The pull is proportional to the N deficit below
            # critical and gated by the soil's available N (so it vanishes as
            # the soil pool empties and can never create N from nothing).
            # All clamps are smooth (soft positive part) to stay AD-safe.
            total_mass = W_lv + W_st + 1e-9
            conc = N_amount / total_mass
            ncrit_eff = (ncrit_max - ncrit_min) * exp(-kncrit_dil * DVS) + ncrit_min
            deficit_raw = ncrit_eff - conc
            deficit = 0.5 * (deficit_raw + sqrt_safe(deficit_raw * deficit_raw))
            n_tot = N_root + N_surface
            n_avail = 0.5 * (n_tot + sqrt_safe(n_tot * n_tot))
            avail_frac = n_avail / (K_m + n_avail)
            supply + k_demand * deficit * total_mass * avail_frac * fractal_reach
        end,

        # No biological N fixation — corn relies entirely on
        # soil N uptake. This means:
        #   • No demand_pull from NPP
        #   • No nodule vitality term
        #   • No age_shutdown of fixation
        #   • Fixation_Cost carries only the uptake carbon cost

        # N translocation to grain. Sink_readiness activates once
        # grain biomass exists (W_so > threshold ~0.005 kg/m²).
        # Demand-gated: N moves to grain only as fast as grain carbon is
        # actually accumulating. The mass-balance cap limits the flux to
        # (1 + delta_trans) × N_demand_grain = (1 + δ)·n_so·W_so_growth —
        # the N that concurrent grain-C growth can physically carry. An
        # uncapped flux can exceed that by a factor of two or more over
        # fill (when the demand gate saturates), which drains canopy N and
        # inflates grain protein. Hard min, consistent with the hard max
        # already used in the NPP and mobile_N equations. The floor keeps
        # the gate from under-supplying grain N; supply_N keeps the flux
        # inside the k_trans·mobile_N draw rate that keeps N_amount
        # positive.
        Translocation ~ let
            sink_readiness = W_so^2 / (W_so^2 + 0.005^2)
            structural_N = (W_lv + W_st) * 0.006 + (W_rt * 0.004)
            mobile_N = max(0.0, N_amount - structural_N)
            demand_gate = N_demand_grain / (N_demand_grain + k_half_trans)
            raw = k_trans * mobile_N * sink_readiness * demand_gate
            cap_N = (1.0 + delta_trans) * N_demand_grain
            floor_N = grain_floor * N_demand_grain * sink_readiness
            supply_N = k_trans * mobile_N
            min(max(raw, floor_N), cap_N, supply_N)
        end,

        # No fixation, but root uptake is not free: charge the per-N
        # carbon cost (soybean charges uptake + fixation; corn charges
        # uptake only, so a missing charge would make N uptake free and
        # let it run without bound).
        Fixation_Cost ~ N_uptake * uptake_cost_per_n,

        # N mass balance: no fixation term
        D(N_amount) ~ N_uptake - Translocation,
        D(N_grain) ~ Translocation,

        # Grain N demand follows grain carbon growth at corn's grain N
        # fraction (n_so = 0.015). W_so_growth is connected to
        # nitro.NPP_d * f_sh * f_so * cvf_so in PlantSystem; N_demand_d
        # lags by τ_n to keep the path acyclic.
        N_demand_grain ~ W_so_growth * n_so,
        D(N_demand_d) ~ (N_demand_grain - N_demand_d) / τ_n,

        # Protein content: N × 6.25 × 100 converts to %.
        # With n_so = 0.015, this naturally produces ~7.5%
        # grain protein (vs ~35% for soybean).
        Protein_Content ~ (N_grain / (W_so + 1e-6)) * 6.25 * 100,

        # Fertilizer is delivered as the derivative of a steep sigmoid in DVS,
        # so the integral over each crossing equals N_Fert_i exactly while the
        # source remains smooth (and ForwardDiff-safe). The combined source is
        # connected to soil.N_surface in PlantSystem for corn (and to zero for
        # soybean).
        Fert_source ~
            Fert_scale *
            (N_Fert_1 * k_fert * σ1 * (1.0 - σ1) +
                N_Fert_2 * k_fert * σ2 * (1.0 - σ2)) * D(DVS),
    ]
    return System(eqs, t; name=name)
end

"""
    PlantSystem(; name, crop_type=:soybean)

Top-level composed crop-soil ODE system. Selects the appropriate biomass
and nitrogen subsystems based on `crop_type`:

- `:soybean` → `BiomassSystem` + `NitrogenSystem` (with N fixation)
- `:corn` → `BiomassSystemCorn` + `NitrogenSystemCorn` (no fixation)

Phenology is crop-specific (`PhenologySystemSoybean` / `PhenologySystemCorn`).
All other subsystems (assimilation, respiration, soil, water stress) are
shared. The DVS connection to the nitrogen system is conditionally omitted for
corn since `NitrogenSystemCorn` receives DVS indirectly via biomass variables.
"""
function PlantSystem(; name, crop_type=:soybean)
    @independent_variables t
    @parameters d0_shared [description = "Day of planting as days since January 1; the time offset that shifts every weather interpolant to the scenario's calendar."]
    @parameters (p_temp_shared::LinearInterpolation)(..) [description = "Interpolant of daily mean air temperature in degrees Celsius; bound into phenology, assimilation, respiration and soil."]
    @parameters (p_rad_shared::LinearInterpolation)(..) [description = "Interpolant of global solar radiation in joules per square metre per day; bound into assimilation and soil."]
    @parameters (p_rain_shared::LinearInterpolation)(..) [description = "Interpolant of rainfall rate in millimetres per day; bound into the soil water balance."]
    @parameters (p_vpd_shared::LinearInterpolation)(..) [description = "Interpolant of vapour pressure deficit in kilopascals; bound into assimilation, soil and biomass stress terms."]
    @parameters (p_wind_shared::LinearInterpolation)(..) [description = "Interpolant of wind speed in metres per second; bound into the soil aerodynamic resistance."]
    @parameters (p_rad_diff_shared::LinearInterpolation)(..) [description = "Interpolant of diffuse solar radiation in joules per square metre per day; bound into assimilation."]
    @parameters (p_temp_max_shared::LinearInterpolation)(..) [description = "Interpolant of daily maximum air temperature in degrees Celsius; bound into phenology, assimilation, respiration, soil and corn biomass."]
    @parameters (p_temp_min_shared::LinearInterpolation)(..) [description = "Interpolant of daily minimum air temperature in degrees Celsius; bound into phenology, assimilation, respiration and soil."]
    @parameters (p_ss_shared::LinearInterpolation)(..) [description = "Solar-geometry sine coefficient interpolant; with the cosine term it reconstructs the solar elevation sine through the day."]
    @parameters (p_cc_shared::LinearInterpolation)(..) [description = "Solar-geometry cosine coefficient interpolant; with the sine term it reconstructs the solar elevation sine through the day."]
    @parameters (p_daylength_shared::LinearInterpolation)(..) [description = "Interpolant of day length in seconds; bound into phenology photoperiod and respiration day weighting."]
    @parameters Lat_shared = 40.0 [description = "Site latitude in degrees north; bound into phenology for the maturity-group photoperiod calculation and into soil for Penman-Monteith."]
    @parameters gdd_shared = 2000.0 [description = "Expected seasonal growing degree days for the site (base and cap per crop); the thermal-time budget that phenology splits into vegetative and reproductive phases and the centre of the biomass sink ramp."]
    @parameters sand_shared = 15.0 [description = "Soil sand content in percent; bound into soil, water stress, assimilation and biomass texture responses."]
    @parameters clay_shared = 27.0 [description = "Soil clay content in percent; bound into soil, water stress, assimilation and biomass texture responses."]
    @parameters om_shared = 3.5 [description = "Soil organic matter content in percent; bound into soil mineralization, drainage and root-depth texture responses."]
    @parameters ph_shared = 6.5 [description = "Soil pH from SoilGrids; bound into the soybean nitrogen system where it gates rhizobial fixation (corn has no fixation and does not bind it)."]
    @parameters uptake_surf_frac_shared = 0.15 [description = "Fraction of nitrogen uptake drawn from the surface layer rather than the root zone (bounds 0.05 to 0.40); bound into both soil and nitrogen systems."]

    if crop_type == :corn
        @named pheno = PhenologySystemCorn(; t=t)
    else
        @named pheno = PhenologySystemSoybean(; t=t)
    end
    @named assim = AssimilationSystem(; t=t)
    @named resp = RespirationSystem(; t=t, resp_tunable=(crop_type == :corn))
    @named soil = SoilSystem(;
        t=t, mineralization_tunable=(crop_type == :corn)
    )
    if crop_type == :corn
        @named biom = BiomassSystemCorn(; t=t)
    else
        @named biom = BiomassSystem(; t=t)
    end
    @named water = WaterStressSystem(; t=t)
    if crop_type == :corn
        @named nitro = NitrogenSystemCorn(; t=t)
    else
        @named nitro = NitrogenSystem(; t=t)
    end

    connections = [
        water.W_root ~ soil.W_root,
        water.Root_Depth ~ biom.Root_Depth,
        water.ET_c ~ soil.ET_c_eff,
        soil.WSTF ~ water.WSTF,
        assim.WSTF ~ water.WSTF,
        assim.DVS ~ pheno.DVS,
        soil.LAI ~ biom.LAI,
        biom.A_g ~ assim.A_gross,
        assim.LAI ~ biom.LAI,
        biom.DVS ~ pheno.DVS,
        biom.R_m ~ resp.R_m,
        biom.F_c ~ nitro.Fixation_Cost,
        biom.NSTF ~ nitro.NSTF,
        biom.WSTF ~ water.WSTF,
        resp.W_lv ~ biom.W_lv,
        resp.W_st ~ biom.W_st,
        resp.W_so ~ biom.W_so,
        resp.W_rt ~ biom.W_rt,
        resp.DayLength ~ pheno.DayLength,
        nitro.W_so ~ biom.W_so,
        nitro.W_rt ~ biom.W_rt,
        assim.NSTF ~ nitro.NSTF,
        nitro.W_lv ~ biom.W_lv,
        nitro.W_st ~ biom.W_st,
        nitro.N_uptake ~ soil.N_uptake,
        nitro.N_root ~ soil.N_root,
        nitro.N_surface ~ soil.N_surface,
        nitro.Root_Depth ~ biom.Root_Depth,
        soil.Root_Depth ~ biom.Root_Depth,
        nitro.DVS ~ pheno.DVS,
        assim.θ_sat_root ~ soil.θ_sat_root,
        soil.DVS ~ pheno.DVS,
        soil.r_s ~ assim.r_s,
        nitro.NPP ~ biom.NPP,
        nitro.T_soil ~ soil.T_soil,
        # Grain C growth feeds the N-demand gate (corn) and fixation
        # demand (soy) for BOTH crops: uses smoothed NPP (nitro.NPP_d)
        # because NPP depends on Fixation_Cost, which depends on
        # N_demand_grain, which depends on grain growth — an algebraic
        # cycle. NPP_d lags by τ_n (~1 d), negligible at fill time scales.
        nitro.W_so_growth ~ nitro.NPP_d * biom.f_sh * biom.f_so * biom.cvf_so,
        # Feed respiration the τ_n-lagged grain C growth
        # (N_demand_d / n_so ≈ lagged W_so_growth). Both crops have
        # N_demand_d; soybean's f_grain_resp=0 default leaves its R_m
        # unchanged. NOT wired to instantaneous nitro.W_so_growth: that
        # path contains f_so(NPP), which would make NPP an implicit DAE
        # unknown (a mass-matrix system the solver cannot integrate).
        resp.W_so_growth_lag ~ nitro.N_demand_d / nitro.n_so,
        (
            crop_type == :corn ? [soil.Fert_source ~ nitro.Fert_source] :
            [soil.Fert_source ~ 0.0]
        )...,
    ]

    p_bindings = Dict(
        assim.d0 => d0_shared,
        pheno.d0 => d0_shared,
        resp.d0 => d0_shared,
        biom.d0 => d0_shared,
        soil.d0 => d0_shared,
        pheno.p_temp => p_temp_shared,
        assim.p_temp => p_temp_shared,
        resp.p_temp_max => p_temp_max_shared,
        resp.p_temp_min => p_temp_min_shared,
        assim.p_rad => p_rad_shared,
        assim.p_rad_diff => p_rad_diff_shared,
        soil.p_rain => p_rain_shared,
        assim.p_vpd => p_vpd_shared,
        soil.p_vpd => p_vpd_shared,
        soil.p_wind => p_wind_shared,
        soil.p_temp => p_temp_shared,
        soil.p_rad => p_rad_shared,
        assim.p_temp_max => p_temp_max_shared,
        assim.p_temp_min => p_temp_min_shared,
        pheno.p_temp_max => p_temp_max_shared,
        pheno.p_temp_min => p_temp_min_shared,
        biom.p_vpd => p_vpd_shared,
        (crop_type == :corn ? [biom.p_temp_max => p_temp_max_shared] : [])...,
        assim.p_ss => p_ss_shared,
        assim.p_cc => p_cc_shared,
        assim.p_daylength => p_daylength_shared,
        pheno.p_daylength => p_daylength_shared,
        soil.p_temp_max => p_temp_max_shared,
        soil.p_temp_min => p_temp_min_shared,
        pheno.Lat => Lat_shared,
        pheno.gdd => gdd_shared,
        biom.gdd => gdd_shared,
        soil.sand => sand_shared,
        soil.clay => clay_shared,
        soil.om => om_shared,
        water.sand => sand_shared,
        water.clay => clay_shared,
        water.om => om_shared,
        assim.sand => sand_shared,
        assim.clay => clay_shared,
        soil.uptake_surf_frac => uptake_surf_frac_shared,
        nitro.uptake_surf_frac => uptake_surf_frac_shared,
        (crop_type == :corn ? [] : [nitro.ph => ph_shared])...,
        biom.sand => sand_shared,
        biom.clay => clay_shared,
        biom.om => om_shared,
    )

    return System(
        connections,
        t,
        [],
        [
            p_temp_shared,
            p_rad_shared,
            p_rain_shared,
            p_vpd_shared,
            p_wind_shared,
            p_rad_diff_shared,
            p_temp_max_shared,
            p_temp_min_shared,
            p_ss_shared,
            p_cc_shared,
            p_daylength_shared,
            d0_shared,
            Lat_shared,
            gdd_shared,
            sand_shared,
            clay_shared,
            om_shared,
            ph_shared,
            uptake_surf_frac_shared,
        ];
        systems=[pheno, assim, resp, biom, soil, water, nitro],
        name=name,
        bindings=p_bindings,
    )
end

"""
    soymodel

Composed soybean ODESystem before simplification. Composed via
`PlantSystem(crop_type=:soybean)` with `BiomassSystem` and `NitrogenSystem`.
"""
@named soymodel = PlantSystem()
"""
    cornmodel

Composed corn ODESystem before simplification. Composed via
`PlantSystem(crop_type=:corn)` with `BiomassSystemCorn` and `NitrogenSystemCorn`.
"""
@named cornmodel = PlantSystem(crop_type=:corn)

"""
    soysys

Structurally simplified soybean ODE system. Ready for `solve(ODEProblem(...))`.
Usage: `soysys, CropSystems.U0[:soybean], CropSystems.PMAP[:soybean]`
"""
soysys = mtkcompile(complete(soymodel))
"""
    cornsys

Structurally simplified corn ODE system. Ready for `solve(ODEProblem(...))`.
Usage: `cornsys, CropSystems.U0[:corn], CropSystems.PMAP[:corn]`
"""
cornsys = mtkcompile(complete(cornmodel))

"""
    U0

Default initial conditions keyed by crop symbol.

- `U0[:soybean]` — pairs for `soysys` (W_lv, W_st, W_so, DVS, N_grain, N_amount)
- `U0[:corn]` — pairs for `cornsys` (same variables, lower initial N_amount)
"""
U0 = Dict(
    :soybean => [
        soysys.biom.W_lv => 0.001,
        soysys.biom.W_st => 0.0001,
        soysys.biom.W_so => 1e-6,
        soysys.pheno.DVS => 0.0,
        soysys.nitro.N_grain => 0.0,
        soysys.nitro.N_amount => 2e-3,
        soysys.biom.Seed_Number => 0.0,
    ],
    :corn => [
        cornsys.biom.W_lv => 0.001,
        cornsys.biom.W_st => 0.0001,
        cornsys.biom.W_so => 1e-6,
        cornsys.pheno.DVS => 0.0,
        cornsys.nitro.N_grain => 0.0,
        cornsys.nitro.N_amount => 1.5e-3,
        cornsys.biom.Kernel_Number => 0.0,
    ],
)

"""
    PMAP

Default structural parameter overrides keyed by crop symbol.

Note: `CropSystems.jl` ships literature-plausible `@parameters` declaration
defaults and structural crop trait overrides (`PMAP`), not a regional
calibration.

- `PMAP[:soybean]` — spherical canopy extinction (`k_bl_base = 0.65`, `K_ext = 0.65`, `h_max = 1.0`)
- `PMAP[:corn]` — erectophile canopy (`k_bl_base = 0.35`, `K_ext = 0.45`, `h_max = 3.0`), C4 thermal thresholds (`T_base = 8.0`, `T_opt_gdd = 34.0`, `hs_t = 1.2`), surface N uptake fraction, and WSTF-scaled soil extraction.
"""
PMAP = Dict(
    :soybean => [
        soysys.soil.K_ext => 0.65,
        soysys.soil.h_max => 1.0,
        soysys.assim.k_bl_base => 0.65,
    ],
    :corn => [
        cornsys.assim.k_bl_base => 0.35,
        cornsys.pheno.T_base => 8.0,
        cornsys.pheno.T_opt_gdd => 34.0,
        cornsys.assim.hs_t => 1.2,
        cornsys.soil.K_ext => 0.45,
        cornsys.soil.h_max => 3.0,
        cornsys.uptake_surf_frac_shared => 0.30,
        cornsys.soil.N_root => 0.004,
        cornsys.soil.N_surface => 0.002,
        cornsys.soil.N_org_pool => 0.4,
        cornsys.soil.wstress_extract => 1.0,
    ],
)

"""
    CROP_SYSTEMS

Mapping of crop symbol to its compiled ODESystem.
"""
CROP_SYSTEMS = Dict(:soybean => soysys, :corn => cornsys)

"""
    CROP_T_BASE

GDD base temperature (°C) for the seasonal GDD budget.
Must match PhenologySystem `@parameter T_base` defaults + PMAP overrides.
"""
CROP_T_BASE = Dict(:soybean => 10.0, :corn => 8.0)

"""
    CROP_T_CAP

GDD cap temperature (°C) for the seasonal GDD budget.
Must match PhenologySystem `@parameter T_opt_gdd` defaults + PMAP overrides.
"""
CROP_T_CAP = Dict(:soybean => 30.0, :corn => 34.0)

"""
    YIELD_FACTORS

Yield conversion factors: bushels-per-acre per kg/Ha stored carbon in grain.
- Soybean: [grain bu/ac]
- Corn: [grain bu/ac, silage factor]

The corn silage factor converts shoot carbon at DVS 1.7 (kg C/m²) to tons of fresh silage per acre.
"""
YIELD_FACTORS = Dict(:soybean => [148.7], :corn => [159.3, 11.615])

