@testset "19d. Probit GMM refuses outliers and separation" begin
    _progress("19d. Probit GMM refuses outliers and separation")
    message(f) = try; f(); "" catch e; e isa ArgumentError ? e.msg : rethrow(); end
    function sample(seed, n; ρ = 0.4, b = 1.5)
        r = MersenneTwister(seed)
        W = knn_weights(rand(r, n, 2), 6); X = randn(r, n, 2)
        y = Float64.(Matrix(I - ρ * W) \ (0.2 .+ X * [b, -0.5] .+ randn(r, n)) .> 0)
        return W, X, y
    end

    # Clean data fit, and one outlier in the same data is refused by number,
    # wherever it sits.
    for seed in 1:5, at in (1, 137)
        W, X, y = sample(seed, 300)
        m = fit_spatial_probit(W, X, y)
        @test m.converged && coef(m)[2] > 0
        @test m.rho == coef(m)[end]
        X[at, 1] = 5.0; y[at] = 0.0
        msg = message(() -> fit_spatial_probit(W, X, y; varnames = ["income", "age"]))
        @test occursin("observation $at (y = 0, income = 5.0", msg)
        @test occursin("fit_bayesian_spatial_probit", msg)
    end

    # The second rule: in a small sample the outlier pulls the starting probit to
    # itself, and only its effect on the slope gives it away.
    n_second = count(1:20) do seed
        W, X, y = sample(seed, 100); X[1, 1] = 12.0; y[1] = 0.0
        msg = message(() -> fit_spatial_probit(W, X, y))
        @test occursin("observation 1 ", msg)
        occursin("it alone moves the coefficient of", msg)
    end
    @test n_second > 0

    # Covariates with no effect leave ρ unidentified, which is not an outlier.
    for seed in 1:10
        W, X, _ = sample(seed, 100)
        y = Float64.(rand(MersenneTwister(900 + seed), 100) .< 0.5)
        msg = message(() -> Base.CoreLogging.with_logger(() -> fit_spatial_probit(W, X, y),
                                                         Base.CoreLogging.NullLogger()))
        @test msg == ""
    end

    # Separation is named as such: a dummy with y = 1 wherever it is 1.
    W, X, y = sample(3, 300)
    D = hcat(X[:, 1], Float64.(1:300 .<= 20)); y[1:20] .= 1.0
    msg = message(() -> fit_spatial_probit(W, D, y; varnames = ["income", "coastal"]))
    @test occursin("separation", msg) && occursin("coefficient of coastal has", msg)

    # ρ̂ outside (-1, 1): warned about, flagged, and the raw value kept in coef.
    W, X, y = sample(1, 300; ρ = 0.8)
    m = @test_logs (:warn, r"outside \(-1, 1\)") fit_spatial_probit(W, X, y)
    @test !m.converged && coef(m)[end] > 1 && m.rho == 0.99
    @test occursin("this fit is not usable", sprint(show, m))
end
