@testset "19c. Normal distribution tails" begin
    _progress("19c. Normal distribution tails")
    SU = SpatialEconometrics.SpatialUtils
    DC = SpatialEconometrics.SpatialDiscreteChoice
    N01 = Normal()

    # ── Helpers against Distributions, in relative terms ──
    for z in -37.0:0.25:37.0
        @test SU._normcdf(z) ≈ cdf(N01, z) rtol = 1e-12
        @test SU._norm_pvalue(z) ≈ 2 * ccdf(N01, abs(z)) rtol = 1e-12
        @test SU._normlogcdf(z) ≈ logcdf(N01, z) rtol = 1e-12
        @test SU._normpdf_over_cdf(z) ≈ exp(logpdf(N01, z) - logcdf(N01, z)) rtol = 1e-10
    end
    for p in (1e-300, 1e-20, 1e-10, 0.01, 0.3, 0.5, 0.9, 0.975, 1 - 1e-10)
        @test SU._norminv(p) ≈ quantile(N01, p) rtol = 1e-12 atol = 1e-15
    end
    @test SU._norminv(0.0) == -Inf && SU._norminv(1.0) == Inf
    @test SU._norm_pvalue(0.0) == 1.0
    @test isnan(SU._norm_pvalue(NaN))
    # Where 1 - Φ(z) is exactly zero, the p-value is not.
    @test 0 < SU._norm_pvalue(9.0) < 1e-18
    @test SU._normlogcdf(-1e4) ≈ -5e7 rtol = 1e-6

    # ── Truncated normal draws far from the mean ──
    # By inverse CDF a draw on (a, ∞) has mean φ(a)/(1 - Φ(a)). Clamping to the
    # end point, as the old sampler did past |a| ≈ 7, gives a and no variance.
    R = 20_000
    for a in (3.0, 7.5, 12.0, 30.0, 45.0)
        want = SU._normpdf_over_cdf(-a)
        sd = sqrt(1 + a * want - want^2)
        a >= 30 && (sd = 1 / a)                   # the formula above cancels
        up = MersenneTwister(4200); dn = MersenneTwister(4200)
        x = [DC._rand_truncnorm(up, -a, 1.0, 0.0, Inf) for _ in 1:R]
        w = [DC._rand_truncnorm(dn, a, 1.0, -Inf, 0.0) for _ in 1:R]
        for v in (x, -w)
            @test all(>=(0), v)
            @test abs(mean(v) - (want - a)) < 5sd / sqrt(R)
            @test std(v) ≈ sd rtol = 0.05
        end
    end
    # A narrow interval far out, and narrow ones near the mean.
    for (lo, hi) in ((10.0, 10.05), (-10.05, -10.0), (1.0, 1.0 + 1e-10),
                     (-1e-11, 1e-11), (45.0, 45.01))
        rg = MersenneTwister(4201)
        v = [DC._rand_truncnorm(rg, 0.0, 1.0, lo, hi) for _ in 1:2000]
        @test all(x -> lo <= x <= hi, v)
        @test std(v) > 0.2 * (hi - lo)
    end

    # The ends of rand's range, 0 and 1 - eps()/2, must not give an infinite draw.
    for u in (0.0, 1 - eps() / 2), (lo, hi) in ((-Inf, 0.0), (0.0, Inf)),
        mu in (-40.0, -5.0, -0.5, 0.0, 0.5, 5.0, 40.0)
        v = DC._rand_truncnorm(FixedUniform(u), mu, 1.0, lo, hi)
        @test isfinite(v) && lo <= v <= hi
    end

    # ── Probit log-likelihood and score ──
    η = [-12.0, -7.0, -1.0, 0.5, 8.0, 20.0]; y = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0]
    want = sum(yi == 1 ? logcdf(N01, e) : logccdf(N01, e) for (e, yi) in zip(η, y))
    @test DC._probit_loglik(η, y) ≈ want rtol = 1e-12

    rg = MersenneTwister(4202)
    X = hcat(ones(400), 4 .* randn(rg, 400))
    yb = Float64.(X * [0.3, 2.0] .+ randn(rg, 400) .> 0)
    β = DC._fit_probit(X, yb)
    @test maximum(abs(X[i, :]' * β) for i in 1:400) > 8         # reaches the tail
    g = ForwardDiff.gradient(β) do b
        h = X * b
        sum(yb[i] == 1 ? logcdf(N01, h[i]) : logccdf(N01, h[i]) for i in 1:400)
    end
    @test norm(g) < 1e-6

    # Badly misclassified points must not stop the fit reaching the maximum.
    # Flooring Φ at 1e-10 did, and so did unfloored scoring with full steps: it
    # diverged until the information matrix held NaN, and threw, on every seed
    # tried with one point at x = 30.
    for (x_out, n_out) in ((5.0, 1), (12.0, 1), (12.0, 3), (30.0, 1), (30.0, 3), (100.0, 1)),
        seed in 1:10
        ro = MersenneTwister(seed)
        Xo = hcat(ones(300), randn(ro, 300), randn(ro, 300))
        yo = Float64.(Xo * [0.2, 1.5, -0.5] .+ randn(ro, 300) .> 0)
        Xo[1:n_out, 2] .= x_out; yo[1:n_out] .= 0.0
        go = ForwardDiff.gradient(DC._fit_probit(Xo, yo)) do b
            h = Xo * b
            sum(yo[i] == 1 ? logcdf(N01, h[i]) : logccdf(N01, h[i]) for i in 1:300)
        end
        @test norm(go) < 1e-4
    end

    # The public fits start from `_fit_probit`. The linearized GMM step breaks down
    # here and warns (testset 19d); the Gibbs sampler must return.
    let n = 300, ro = MersenneTwister(1)
        W = knn_weights(rand(MersenneTwister(3), n, 2), 6)
        Xs = randn(ro, n, 1)
        ys = Float64.(0.2 .+ 1.5 .* Xs[:, 1] .+ randn(ro, n) .> 0)
        Xs[1, 1] = 30.0; ys[1] = 0.0
        @test_logs (:warn, r"observation 1 ") match_mode = :any fit_spatial_probit(W, Xs, ys; method = :linearized)
        m = fit_bayesian_spatial_probit(W, Xs, ys; n_samples=20, burnin=20,
                                        rng=MersenneTwister(2))
        @test all(isfinite, coef(m))
    end

    # Perfect separation has no maximum: the fit must still return, and finite.
    @test all(isfinite, DC._fit_probit(X, Float64.(X[:, 2] .> 0)))
end
