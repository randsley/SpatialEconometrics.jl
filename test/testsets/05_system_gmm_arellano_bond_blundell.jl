@testset "5. System GMM (Arellano-Bond / Blundell-Bond)" begin
    _progress("5. System GMM (Arellano-Bond / Blundell-Bond)")
    rng = MersenneTwister(505); N = 80; T_tot = 7; K = 1
    γ_true = 0.4; β_true = [1.0]
    μ_i = randn(rng, N); Y = zeros(N, T_tot); X_ten = randn(rng, N, T_tot, K)
    # A 50-period burn-in from μ/(1 − γ), so the levels moments hold
    # (AUDIT 41: the old start y = μ + x + e violated them).
    for i in 1:N
        yv = μ_i[i] / (1 - γ_true)
        for _ in 1:50
            yv = μ_i[i] + γ_true * yv + randn(rng) * β_true[1] + 0.5 * randn(rng)
        end
        for t in 1:T_tot
            yv = μ_i[i] + γ_true * yv + X_ten[i, t, 1] * β_true[1] + 0.5 * randn(rng)
            Y[i, t] = yv
        end
    end

    m_sys = fit_dynamic_gmm(SystemGMM(), Y, X_ten; max_lag=3)
    @test length(coef(m_sys)) == 2  # y_lag, x1
    @test m_sys.hansen_df >= 0
    @test coefnames(m_sys) == ["y_lag", "x1"]

    m_diff = fit_dynamic_gmm(DifferenceGMM(), Y, X_ten; max_lag=3)
    @test length(coef(m_diff)) == 2
end
