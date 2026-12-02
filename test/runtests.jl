using CropSystems
using ModelingToolkit
using Test

@testset "CropSystems.jl" begin
    @testset "Compiled ODE systems and symbol descriptions" begin
        for (crop, sys) in (:soybean => soysys, :corn => cornsys)
            uks = unknowns(sys)
            ps = parameters(sys)
            @test length(uks) == 21
            @test !isempty(ps)

            for u in uks
                desc = ModelingToolkit.getdescription(u)
                @test !isempty(strip(String(desc)))
            end
            for p in ps
                desc = ModelingToolkit.getdescription(p)
                @test !isempty(strip(String(desc)))
            end
        end
    end

    @testset "Sites, weather loader, and GDD budget" begin
        sa = load_site("site_A")
        sb = load_site("site_B")
        @test sa.sand > sb.sand
        @test sb.clay > sa.clay
        @test sb.fc > sa.fc > sa.wp > 0.0
        @test_throws ArgumentError load_site("nonexistent_site")

        # VPD and solar geometry sanity checks
        vpd_sat = CropSystems.calc_vpd(25.0, 100.0)
        vpd_50 = CropSystems.calc_vpd(25.0, 50.0)
        @test isapprox(vpd_sat, 0.0; atol=1e-12)
        @test isapprox(vpd_50, 0.5 * 0.6108 * exp((17.27 * 25.0) / (25.0 + 237.3)); rtol=1e-10)

        sg_equinox = CropSystems.solar_geometry(80, 42.0)
        @test isapprox(sg_equinox.daylength_sec / 3600.0, 12.0; atol=0.35)

        w_base = load_weather(
            CropSystems.default_weather_path("site_A", 2024); latitude=sa.latitude
        )
        @test length(w_base.interpolants) == 11
        @test length(w_base.rain_10d_mm) == 365
        @test all(isfinite, w_base.temp)

        w_warm = load_weather(
            CropSystems.default_weather_path("site_A", 2024);
            latitude=sa.latitude,
            weather_scale=(T=3.0, rain=1.0, rad=1.0),
        )
        gdd_base = seasonal_gdd(w_base, 125, 285, CROP_T_BASE[:soybean], CROP_T_CAP[:soybean])
        gdd_warm = seasonal_gdd(w_warm, 125, 285, CROP_T_BASE[:soybean], CROP_T_CAP[:soybean])
        gdd_late = seasonal_gdd(w_base, 155, 285, CROP_T_BASE[:soybean], CROP_T_CAP[:soybean])
        @test gdd_warm > gdd_base > gdd_late > 400.0
    end

    @testset "End-to-end simulations and template isolation" begin
        for crop in (:soybean, :corn), site in ("site_A", "site_B")
            res = simulate(crop, site)
            @test res.crop === crop
            @test res.site == site
            @test res.yield_bu_ac > 0.0
            @test isfinite(res.yield_bu_ac)
            @test isfinite(res.protein_pct)
            @test all(isfinite, res.lai)
            @test all(x -> x >= -1e-6, res.lai)
            @test all(isfinite, res.w_so)
            @test res.dvs[end] > res.dvs[1]
            # Initial soil moisture starts inside [WP, FC]
            @test res.wp <= res.w_root[1] <= res.fc
            @test res.wp <= res.w_surface[1] <= res.fc
            @test all(x -> 0.0 <= x <= 1.0 + 1e-6, res.wstf)
            @test all(x -> 0.0 <= x <= 1.0 + 1e-6, res.nstf)
        end

        # Directional checks and parameter-override isolation
        base_soy_b = baseline(:soybean, "site_B")
        high_amax_b = simulate(:soybean, "site_B"; overrides=Dict(:Amax => 1.9))
        base_soy_b_again = baseline(:soybean, "site_B")

        @test high_amax_b.yield_bu_ac > base_soy_b.yield_bu_ac
        @test maximum(high_amax_b.lai) > maximum(base_soy_b.lai)
        @test base_soy_b_again.yield_bu_ac == base_soy_b.yield_bu_ac
        @test base_soy_b_again.lai == base_soy_b.lai

        base_soy_a = baseline(:soybean, "site_A")
        high_co2_a = simulate(:soybean, "site_A"; co2=550.0)
        @test high_co2_a.yield_bu_ac > base_soy_a.yield_bu_ac

        dry_soy = simulate(
            :soybean, "site_A"; weather_scale=(T=0.0, rain=0.35, rad=1.0)
        )
        wet_soy = simulate(
            :soybean, "site_A"; weather_scale=(T=0.0, rain=1.5, rad=1.0)
        )
        @test sum(dry_soy.wstf) / length(dry_soy.wstf) <
              sum(wet_soy.wstf) / length(wet_soy.wstf)
    end

    @testset "Source isolation check" begin
        # This package must be self-contained: no references to other
        # repositories, no absolute local paths, and no provenance notes.
        root_dir = normpath(joinpath(@__DIR__, ".."))
        src_dir = joinpath(root_dir, "src")
        banned = ("Cultivar", "PROVENANCE", "/media/", "/home/", "git@github")
        for fname in readdir(src_dir)
            endswith(fname, ".jl") || continue
            content = read(joinpath(src_dir, fname), String)
            for token in banned
                @test !occursin(token, content)
            end
        end
        @test !isfile(joinpath(root_dir, "PROVENANCE.md"))
    end
end
