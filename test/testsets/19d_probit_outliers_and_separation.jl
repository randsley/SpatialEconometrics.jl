@testset "19d. Probit GMM warns of outliers and refuses separation" begin
    _progress("19d. Probit GMM warns of outliers and refuses separation")
    message(f) = try; f(); "" catch e; e isa ArgumentError ? e.msg : rethrow(); end
    # The warnings of a fit, joined, and the fit.
    function warned(f)
        logger = Test.TestLogger()
        local fitted_model = Base.CoreLogging.with_logger(f, logger)
        return join([l.message for l in logger.logs], "\n"), fitted_model
    end
    function sample(seed, n; ρ = 0.4, b = 1.5)
        r = MersenneTwister(seed)
        W = knn_weights(rand(r, n, 2), 6); X = randn(r, n, 2)
        y = Float64.(Matrix(I - ρ * W) \ (0.2 .+ X * [b, -0.5] .+ randn(r, n)) .> 0)
        return W, X, y
    end

    # Clean data fit, and one outlier in the same data is named by number,
    # wherever it sits, with either method. Its slope is too small but of the right sign.
    for seed in 1:5, at in (1, 137)
        W, X, y = sample(seed, 300)
        msg, m = warned(() -> fit_spatial_probit(W, X, y))
        @test msg == "" && m.method === :gmm && m.converged && coef(m)[2] > 0
        @test m.rho == coef(m)[end]
        X[at, 1] = 5.0; y[at] = 0.0
        for method in (:gmm, :linearized)
            msg, mo = warned(() -> fit_spatial_probit(W, X, y; method, varnames = ["income", "age"]))
            @test occursin("observation $at (y = 0, income = 5.0", msg)
            @test 0 < coef(mo)[2] < coef(m)[2]
        end
    end

    # The second rule: in a small sample the outlier pulls the starting probit to
    # itself, and only its effect on the slope gives it away.
    n_second = count(1:20) do seed
        W, X, y = sample(seed, 100); X[1, 1] = 12.0; y[1] = 0.0
        msg, _ = warned(() -> fit_spatial_probit(W, X, y; method = :linearized))
        @test occursin("observation 1 ", msg)
        occursin("it alone moves the coefficient of", msg)
    end
    @test n_second > 0

    # Covariates with no effect leave ρ unidentified, which is not an outlier.
    for seed in 1:10
        W, X, _ = sample(seed, 100)
        y = Float64.(rand(MersenneTwister(900 + seed), 100) .< 0.5)
        msg, _ = warned(() -> fit_spatial_probit(W, X, y; method = :linearized))
        @test !occursin("observation", msg)
    end

    # Separation is named as such: a dummy with y = 1 wherever it is 1.
    W, X, y = sample(3, 300)
    D = hcat(X[:, 1], Float64.(1:300 .<= 20)); y[1:20] .= 1.0
    msg = message(() -> fit_spatial_probit(W, D, y; varnames = ["income", "coastal"]))
    @test occursin("separation", msg) && occursin("coefficient of coastal has", msg)

    # Near-collinear covariates are not separation, however large their standard
    # errors. Each row here occurs once with y = 0 and once with y = 1, so the
    # starting probit is exactly 0 and it is ρ that is not identified (from the
    # author's review, 2027-01-02).
    r = MersenneTwister(867); W = knn_weights(rand(r, 200, 2), 6)
    x = repeat(randn(r, 100), inner = 2); u = repeat(randn(r, 100), inner = 2)
    X = hcat(x, x + 1e-5 * u); y = repeat([0.0, 1.0], 100)
    for method in (:linearized, :gmm)
        msg = message(() -> fit_spatial_probit(W, X, y; method))
        @test occursin("do not identify ρ", msg) && !occursin("separation", msg)
    end
    @test occursin("every `y` is 1", message(() -> fit_spatial_probit(W, X, ones(200))))

    # The separation check against rules that are exact in one dimension.
    direction = SpatialEconometrics.SpatialDiscreteChoice._separating_direction
    n_sep = 0
    for seed in 1:300
        r = MersenneTwister(seed); n = rand(r, 8:60)
        D = Float64.(rand(r, n) .< 0.25); y = Float64.(rand(r, n) .< 0.5); z = randn(r, n)
        (allequal(D) || allequal(y)) && continue
        sep = allequal(y[D .== 1]) || allequal(y[D .== 0]); n_sep += sep
        @test (direction(hcat(ones(n), D), y) !== nothing) == sep
        (l0, h0), (l1, h1) = extrema(z[y .== 0]), extrema(z[y .== 1])
        @test (direction(hcat(ones(n), z), y) !== nothing) == (h0 <= l1 || h1 <= l0)
    end
    @test n_sep > 10

    # ρ̂ outside (-1, 1): warned about, flagged, and the raw value kept in coef.
    W, X, y = sample(1, 300; ρ = 0.8)
    m = @test_logs (:warn, r"outside \(-1, 1\)") fit_spatial_probit(W, X, y; method = :linearized)
    @test !m.converged && coef(m)[end] > 1 && m.rho == 0.99
    @test occursin("this fit is not usable", sprint(show, m))
end
