@testset "3. Dynamic Spatial Panels" begin
    _progress("3. Dynamic Spatial Panels")
    rng = MersenneTwister(303); L = 10; N = L * L; T_tot = 8; NT = N * T_tot; W = make_rook_weights(L)
    X = randn(rng, NT, 1); β_true = [0.8]; γ_true = 0.3; η_true = 0.15; ρ_true = 0.35; σ_true = 0.4
    μ_i = randn(rng, N)
    S_lu = lu(sparse(1.0I, N, N) - ρ_true * W)
    y = zeros(NT)
    y[1:N] = S_lu \ (μ_i .+ X[1:N, :] * β_true .+ σ_true .* randn(rng, N))
    for t in 2:T_tot
        idx = ((t - 1) * N + 1):(t * N)
        idx_prev = ((t - 2) * N + 1):((t - 1) * N)
        y[idx] = S_lu \ (μ_i .+ γ_true .* y[idx_prev] .+ η_true .* (W * y[idx_prev]) .+ X[idx, :] * β_true .+ σ_true .* randn(rng, N))
    end

    m_dyn = fit_dynamic_spatial_panel(SAR(), IndivFE(), W, X, y, N, T_tot)
    @test length(coef(m_dyn)) == 4  # y_lag, Wy_lag, x1, ρ
    @test m_dyn.T_post == T_tot - 1
    @test isapprox(m_dyn.rho, ρ_true; atol=0.15)

    # AUDIT findings 46 and 47. The data are arithmetic, so no random stream is
    # involved. Values recorded from R 4.6.2 on 2026-12-28 with
    # benchmark/crosslang/run_r_iv_dynamic.R: plm 2.6-7 for difference GMM, its
    # variances and tests on our moments for system GMM, and Yu, de Jong & Lee's
    # estimator written out in dense matrices.
    side, T7 = 6, 7; n = side^2; Wr = row_standardize(make_rook_weights(side))
    noise(k) = (s = 43758.5453 * sin(12.9898 * k); 3.4 * (s - floor(s)) - 1.7)
    S7 = Matrix(1.0I, n, n) .- 0.4 .* Matrix(Wr); a7 = noise.(1:n)
    yt = zeros(n); y7 = Float64[]; X7 = zeros(0, 2)
    for t in -3:T7
        k = 1000 * (t + 4); x = hcat(noise.(k .+ (1:n)), noise.(k .+ 100 .+ (1:n)))
        yt = S7 \ (0.3 .* yt .+ 0.1 .* (Wr * yt) .+ x * [1.0, -0.5] .+ a7 .+
                   0.2 * noise(k) .+ noise.(k .+ 200 .+ (1:n)))
        t >= 1 && (append!(y7, yt); X7 = vcat(X7, x))
    end

    Y7 = reshape(y7, n, T7); X37 = reshape(X7, n, T7, 2)
    for (v, c, se, j, ar) in (
            (DifferenceGMM(), false, [0.11183187267523607, 0.11317647623724228, 0.10850602123777399],
             6.5110602048209598, [-3.7164994388953607, -0.20642767968005118]),
            (DifferenceGMM(), true, [0.12153736856301567, 0.12786433665737812, 0.11420514390932063],
             1.2246617896339007, [-4.0102741986533328, -0.13623457803182062]),
            (SystemGMM(), false, [0.10471329292798714, 0.10738940049913884, 0.081292097509183051],
             16.288288882053067, [-3.6663907681035375, -0.19521708029482215]),
            (SystemGMM(), true, [0.094569654353632973, 0.10948465517910246, 0.087041901001105579],
             1.3290471448197143, [-4.2025165035808874, -0.18004371341547898]))
        m = fit_dynamic_gmm(v, Y7, X37; max_lag = 3, collapsed = c)
        @test sqrt.(diag(m.vcov_windmeijer)) ≈ se rtol = 1e-7
        @test m.hansen_j ≈ j rtol = 1e-7
        @test [m.ar1_z, m.ar2_z] ≈ ar rtol = 1e-7
    end

    for (fe, b, se) in (
            (IndivFE(), [0.42698931338593415, -0.038234268414778179, 0.9734855192612244,
                         -0.62152137963078913, 0.34716995050840554],
             [0.055681058056597878, 0.095483413571222864, 0.078775394693277032,
              0.074212774031348169, 0.070815392646351075]),
            (TwoWayFE(), [0.4279029772360704, -0.043392827746966997, 0.98489698719884855,
                          -0.60349618202481203, 0.29727327637593631],
             [0.055093318422713991, 0.097377416139134865, 0.078778071932376223,
              0.073996581317351165, 0.079294502492535918]))
        m = fit_dynamic_spatial_panel(SAR(), fe, Wr, X7, y7, n, T7)
        @test coef(m) ≈ b rtol = 1e-5
        @test stderror(m) ≈ se rtol = 1e-5
        # Above max_exact_n the same traces come from probes.
        p = fit_dynamic_spatial_panel(SAR(), fe, Wr, X7, y7, n, T7; max_exact_n = 1,
                                      n_bias_probes = 20_000, rng = MersenneTwister(1))
        @test maximum(abs.(coef(p) .- b) ./ se) < 0.02
    end

    # Without unit effects there is no Nickell bias to correct.
    m0 = fit_dynamic_spatial_panel(SAR(), NoFE(), Wr, X7, y7, n, T7)
    @test coef(m0) ≈ m0.coef_uncorrected rtol = 1e-10
end
