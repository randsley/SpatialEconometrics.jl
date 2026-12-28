@testset "2. Static Spatial Panels" begin
    _progress("2. Static Spatial Panels")
    rng = MersenneTwister(202); L = 12; N = L * L; T_per = 6; NT = N * T_per; W = make_rook_weights(L)
    X = randn(rng, NT, 2); β_true = [1.5, -0.8]; ρ_true = 0.45; σ_true = 0.5
    μ_i = randn(rng, N); ξ_t = randn(rng, T_per)
    S_lu = lu(sparse(1.0I, N, N) - ρ_true * W)
    y = zeros(NT)
    for t in 1:T_per
        idx = ((t - 1) * N + 1):(t * N)
        y[idx] = S_lu \ (μ_i .+ ξ_t[t] .+ X[idx, :] * β_true .+ σ_true .* randn(rng, N))
    end

    m_panel = fit_spatial_panel(SAR(), TwoWayFE(), W, X, y, N, T_per; approach=LeeYuTransformation())
    @test isapprox(m_panel.rho, ρ_true; atol=0.12)
    @test length(coef(m_panel)) == 3  # x1, x2, ρ
    @test nobs(m_panel) == NT
    @test length(residuals(m_panel)) == NT

    m_dqml = fit_spatial_panel(SAR(), IndivFE(), W, X, y, N, T_per; approach=DirectQML(bias_correct=true))
    @test length(coef(m_dqml)) == 3

    # Portuguese municipalities, 2015-2019, against values recorded by
    # benchmark/crosslang on 2026-12-28. Unit effects: spatialreg 1.4-3's
    # `lagsarlm` on the data after Lee & Yu's transformation. Both effects:
    # that likelihood written out in R with the dense transformed weights.
    data = joinpath(@__DIR__, "..", "..", "notebooks", "data")
    Wm, ids = read_gal(joinpath(data, "portugal_municipalities_panel_2024_queen.gal"))
    lines = split.(readlines(joinpath(data, "portugal_municipalities_panel_2024.csv")), ',')
    c = Dict(n => j for (j, n) in enumerate(lines[1]))
    row = Dict((r[c["dico"]], r[c["period"]]) => r for r in lines[2:end])
    v(name) = [parse(Float64, row[(id, string(t))][c[name]]) for t in 2015:2019 for id in ids]
    ym = 100 .* v("ub") ./ (v("pop15_24") .+ v("pop25_64"))
    Xm = 100 .* hcat(v("rsi_n") ./ v("pop"), v("pop15_24") ./ v("pop"))
    m1 = fit_spatial_panel(SAR(), IndivFE(), Wm, Xm, ym, length(ids), 5)
    @test coef(m1) ≈ [-0.03793721253766099, 0.024096654310083062, 0.88223809008376619] atol = 1e-6
    @test stderror(m1) ≈ [0.050397880782101119, 0.068064842989786642, 0.013761603947864106] rtol = 1e-6
    m2 = fit_spatial_panel(SAR(), TwoWayFE(), Wm, Xm, ym, length(ids), 5)
    @test coef(m2) ≈ [-0.035282027792879651, -0.43492220769748874, 0.34184853339407467] atol = 1e-6
    @test stderror(m2) ≈ [0.050037186109520744, 0.07159397787965617, 0.039502765466025651] rtol = 1e-6
    m3 = fit_spatial_error(TwoWayFE(), Wm, Xm, ym, length(ids), 5)
    @test coef(m3) ≈ [-0.065503318215578241, -0.3861692622840589, 0.33571920614761497] atol = 1e-6
    @test stderror(m3) ≈ [0.051101709373587482, 0.076074783225322753, 0.040273766830379636] rtol = 1e-6
end
