@testset "19f. Probit: downweight = true" begin
    _progress("19f. Probit: downweight = true")
    DC = SpatialEconometrics.SpatialDiscreteChoice
    function sample(seed, n, m, x_out; k = 6)
        r = MersenneTwister(seed)
        W = knn_weights(rand(r, n, 2), k); X = randn(r, n, 2); X[1:m, 1] .= x_out
        y = Float64.(Matrix(I - 0.4 * W) \ (0.2 .+ X * [1.5, -0.5] .+ randn(r, n)) .> 0); y[1:m] .= 0
        return W, X, y
    end
    message(f) = try; f(); "" catch e; e isa ArgumentError ? e.msg : rethrow(); end

    @testset "recovers from ten outliers" begin
        W, X, y = sample(1, 300, 10, 5.0)
        plain = fit_spatial_probit(W, X, y); m = fit_spatial_probit(W, X, y; downweight = true)
        @test coef(plain)[2] < 0.6                       # the truth is 1.5
        @test abs(coef(m)[2] - 1.5) < 3 * stderror(m)[2] && coef(m)[2] > 1.0
        @test abs(m.rho - 0.4) < 3 * stderror(m)[end]
        @test 1:10 ⊆ m.outlying
        @test all(iszero, m.weights[m.outlying])
        # A unit with an outlying neighbour has weight 0 too, and no other unit is dropped.
        beside = [any(j -> W[i, j] != 0, m.outlying) for i in 1:300]
        @test findall(iszero, m.weights) == sort(union(m.outlying, findall(beside)))
        @test all(0 .<= m.weights .<= 1)
        @test occursin("Dropped for outlying covariates ($(length(m.outlying)))", sprint(show, m))
        @test !occursin("Dropped", sprint(show, plain)) && all(isone, plain.weights) && isempty(plain.outlying)
        @test nobs(m) == 300 && all(isfinite, marginal_effects(m).total)
        # The dropped units' own outcomes have no say in the estimates; the weights never use y.
        y2 = copy(y); y2[m.outlying] .= 1 .- y2[m.outlying]
        @test coef(fit_spatial_probit(W, X, y2; downweight = true)) ≈ coef(m) rtol = 1e-8
        # Nor do the units of measurement or the order of the covariates.
        @test coef(fit_spatial_probit(W, X[:, [2, 1]] .* [1000.0 0.01], y; downweight = true))[[1, 3, 2, 4]] .* [1, 0.01, 1000, 1] ≈ coef(m) rtol = 1e-6
    end

    @testset "distance" begin
        r = MersenneTwister(2)
        # Clean data: squared distances are χ²(p), within the Wilson-Hilferty approximation, whose
        # largest error over the quantiles used is 4.4%, at p = 1.
        for p in (1, 2, 6)
            d2, q = DC._robust_distance(randn(r, 4000, p))
            @test q == p
            @test median(d2) ≈ quantile(Chisq(p), 0.5) rtol = 0.05
            @test 0.015 < mean(d2 .> quantile(Chisq(p), 0.975)) < 0.035
        end
        for p in (1, 2, 6), z in DC._DOWNWEIGHT_Z
            @test DC._chisq_quantile(p, z) ≈ quantile(Chisq(p), cdf(Normal(), z)) rtol = 0.05
        end
        # Odd only in combination: each covariate is within 2.3 standard deviations.
        x = randn(r, 300); X = hcat(x, 0.9 .* x .+ sqrt(0.19) .* randn(r, 300)); X[1:10, :] .= [2.3 -2.3]
        W = knn_weights(rand(r, 300, 2), 6)
        @test 1:10 ⊆ DC._covariate_weights(W, X)[2]
        # Ten outliers at 5 are dropped in every sample. Scatter from half the units only, without the
        # reweighting, leaves some of them a little weight, which was enough to spoil the intervals.
        @test all(1:20) do seed
            W5, X5, _ = sample(seed, 300, 10, 5.0)
            1:10 ⊆ DC._covariate_weights(W5, X5)[2]
        end
        # A dummy, a covariate constant over half the units and a repeated one are left out or harmless.
        dummy = Float64.(rand(r, 300) .< 0.02); spike = [i <= 200 ? 0.0 : Float64(i) for i in 1:300]
        @test DC._robust_distance(hcat(X, dummy, spike)) == DC._robust_distance(X)
        @test all(isfinite, DC._robust_distance(hcat(X, X[:, 1]))[1])
    end

    @testset "refusals" begin
        W, X, y = sample(3, 300, 0, 0.0)
        @test occursin("needs method = :gmm", message(() -> fit_spatial_probit(W, X, y; method = :linearized, downweight = true)))
        @test occursin("more than two values", message(() -> fit_spatial_probit(W, Float64.(X .> 0), y; downweight = true)))
        # Forty neighbours each and ten outliers leave too little.
        W, X, y = sample(3, 300, 10, 8.0; k = 40)
        @test occursin("total weight of", message(() -> fit_spatial_probit(W, X, y; downweight = true)))
        # Separated only once the outlier is dropped, and the message says among which units.
        W, X, y = sample(4, 300, 1, 8.0); z = Float64.(1:300 .∈ Ref(200:215)); y[200:215] .= 1; z[1] = 1
        @test occursin("units that downweight = true keeps", message(() -> fit_spatial_probit(W, hcat(X, z), y; downweight = true)))
    end
end
