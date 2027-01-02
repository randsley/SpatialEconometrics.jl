@testset "19e. Probit: iterated GMM, and both methods against McSpatial" begin
    _progress("19e. Probit: iterated GMM, and both methods against McSpatial")
    DC = SpatialEconometrics.SpatialDiscreteChoice
    function sample(seed, n; ρ = 0.4, b = 1.5)
        r = MersenneTwister(seed)
        W = knn_weights(rand(r, n, 2), 6); X = randn(r, n, 2)
        return W, X, Float64.(Matrix(I - ρ * W) \ (0.2 .+ X * [b, -0.5] .+ randn(r, n)) .> 0)
    end

    # Recorded from McMillen's R package McSpatial 2.0 (CRAN archive, sha256 c496344139dc…; R 4.5.2, 2027-01-02) on
    # the Columbus data, y = CRIME > 35, X = INC and HOVAL, with its default instruments X and WX. `spprobit` is the one
    # linearized step; its starting probit is R's glm, good to about 1e-6. `gmmprobit` iterates, but with a derivative in ρ
    # that divides by the latent standard deviations before the lag and not after. So its estimates differ in the third
    # digit as published, and agree with the exact derivative put in and a tolerance of 1e-9, which is the second record.
    @testset "McSpatial on Columbus" begin
        dir = joinpath(@__DIR__, "..", "..", "notebooks", "data")
        rows = split.(readlines(joinpath(dir, "columbus.csv")), ',')
        col(k) = [parse(Float64, r[findfirst(==(k), rows[1])]) for r in rows[2:end]]
        A = Float64.(read_gal(joinpath(dir, "columbus.gal"))[1]); W = spdiagm(1 ./ vec(sum(A, dims = 2))) * A
        y = Float64.(col("CRIME") .> 35); X = hcat(col("INC"), col("HOVAL"))
        spprobit  = [3.1712707641011342, -0.1666833637637812, -0.0226266142141366, 0.5317651072420141]
        gmmprobit = [3.1040210399233579, -0.1805394683473031, -0.0169702456117924, 0.4605969999410028]
        published = [3.1070176901741133, -0.1807027371393237, -0.0169944689311367, 0.4594742198410989]
        @test coef(fit_spatial_probit(W, X, y; instrument_lags = 1, method = :linearized)) ≈ spprobit rtol = 2e-6
        m = fit_spatial_probit(W, X, y; instrument_lags = 1, method = :gmm)
        @test coef(m) ≈ gmmprobit rtol = 1e-7
        @test coef(m) ≈ published rtol = 2e-3
    end

    @testset "derivatives and covariance" begin
        W, X, y = sample(1, 60); Wd = Matrix(W); Xa = hcat(ones(60), X); θ = [0.1, 1.2, -0.4, 0.5]
        index(t) = (S = inv(I - t[4] * Wd); (S * Xa * t[1:3]) ./ sqrt.(vec(sum(abs2, S, dims = 2))))
        η, D = DC._latent_index(W, Xa, θ[1:3], DC._latent_inverse(W, 0.5)...)
        @test η ≈ index(θ) && D ≈ ForwardDiff.jacobian(index, θ)
        u, g = DC._generalized_residual([-40.0, 0.3, 9.0], [1.0, 0.0, 0.0])
        @test all(isfinite, u); @test u[1] ≈ 40.0 rtol = 1e-3
        @test g[2] ≈ -ForwardDiff.derivative(h -> -exp(-h^2 / 2) / sqrt(2π) / (1 - cdf(Normal(), h)), 0.3)
        # P(both positive) − 1/4 = asin(r)/2π, and at r = 1 the excess is Φ(1 − Φ).
        @test DC._binormal_excess(0.0, 0.0, 0.7) ≈ asin(0.7) / 2π
        @test DC._binormal_excess(0.5, 0.5, 1 - 1e-9) ≈ cdf(Normal(), 0.5) * cdf(Normal(), -0.5) atol = 1e-4
        # Against simulation: 10⁷ draws gave 0.02973 with standard error 0.00016.
        @test DC._binormal_excess(0.7, -1.1, 0.6) ≈ 0.02973 atol = 0.0005
    end

    # Near the truth where the one step is not, also where the signal is strong and plain Gauss-Newton is slow.
    for (seed, ρ, b) in ((1, 0.8, 1.5), (2, 0.8, 1.5), (3, 0.8, 6.0), (4, 0.4, 6.0), (5, -0.4, 1.5))
        W, X, y = sample(seed, 300; ρ, b)
        m = fit_spatial_probit(W, X, y; method = :gmm)
        @test m.converged && m.method === :gmm && m.rho == coef(m)[end]
        @test abs(m.rho - ρ) < 4 * stderror(m)[end]
        @test isposdef(Symmetric(vcov(m)))
        @test occursin("iterated GMM", sprint(show, m))
        @test all(isfinite, marginal_effects(m).total)
        Xa = hcat(ones(300), X); Z = Matrix(qr(hcat(Xa, W * X, W * (W * X))).Q)
        other = DC._iterated_probit_gmm(W, Xa, y, Z, DC._fit_probit(Xa, y), 100; ρ0 = 0.7)
        @test other.θ ≈ coef(m) atol = 1e-5
    end

    message(f) = try; f(); "" catch e; e isa ArgumentError ? e.msg : rethrow(); end
    W, X, y = sample(1, 300)
    @test occursin("method must be", message(() -> fit_spatial_probit(W, X, y; method = :ml)))
    @test occursin("no minimum was reached in 2 iterations", message(() -> fit_spatial_probit(W, X, y; method = :gmm, maxiter = 2)))
end
