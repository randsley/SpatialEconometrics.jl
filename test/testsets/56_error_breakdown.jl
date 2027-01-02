# 56. error_breakdown (THEORY.md, Proposition 10 and Corollary 10′) and the polynomial inversion it rests on.
@testset "56. error_breakdown: how much error correlation would explain away a lag" begin
    _progress("56. error_breakdown: how much error correlation would explain away a lag")
    RR = SpatialEconometrics.RootRho
    z = 1.959963984540054
    dir = joinpath(@__DIR__, "..", "..", "notebooks", "data")
    rows = split.(readlines(joinpath(dir, "columbus.csv")), ',')
    col(k) = [parse(Float64, r[findfirst(==(k), rows[1])]) for r in rows[2:end]]
    rowstd(A) = spdiagm(1 ./ vec(sum(A, dims = 2))) * A
    W = rowstd(sparse(Float64.(read_gal(joinpath(dir, "columbus.gal"))[1])))
    W2 = W * W; W2 = rowstd(dropzeros!(W2 - spdiagm(diag(W2))))
    y = col("CRIME"); X = hcat(ones(49), col("INC"), col("HOVAL"))
    # g² − z²V̂ written out from the definitions, at one (ρ, λ); Wc is the matrix the moment is built from.
    function direct(ρ, λ, We, Wc)
        Q = Matrix(qr(hcat(X, (We * X)[:, 2:3])).Q)[:, 1:5]; M = I - Q * Q'; A = Matrix(Wc')
        C = (A - Diagonal(diag(A * M) ./ diag(M))) * M
        Cy = C + C'; H = Cy * Q * Q'; η = (I - λ * We) * ((I - ρ * W) * y); s = (M * η) .^ 2 ./ diag(M)
        V = sum(s[i] * s[j] * Cy[i, j]^2 / 2 for i in 1:49, j in 1:49) + sum(s .* ((H * η) .^ 2 .- (H .^ 2) * s))
        return dot(η, C * η)^2 - z^2 * V, z^2 * abs(V)
    end

    @testset "56a. Polynomials that touch zero" begin
        bnd = (-0.99, 0.99)
        # [1 + (t − t₀)²]² ≤ 1 holds at t₀ only. Eigenvalues of the companion matrix lost t₀ = 0.875.
        for t0 in (-0.9, -0.3, 0.0, 0.1, 0.25, 0.5, 0.75, 0.875, 0.95)
            s = RR._inversion_set(1.0, 2t0, 1 + t0^2, (1.0, 0.0, 0.0, 0.0, 0.0), 1.0, bnd)
            @test !isempty(s) && all(abs(e - t0) < 1e-7 for iv in s for e in iv)
        end
        # t⁴, t² and (t² − ¼)²: no sign change anywhere, and a midpoint of the range that is itself a zero.
        for (p, n0) in (([0.0, 0, 0, 0, 1], 1), ([0.0, 0, 1], 1), ([0.0625, 0, -0.5, 0, 1], 2))
            s = RR._nonpositive_set(float.(p), abs.(float.(p)), -0.99, 0.99)
            @test sum(hi - lo for (lo, hi) in s) < 1e-3 && all(abs(RR._polyval(float.(p), e)) < 1e-12 for iv in s for e in iv)
            @test n0 == 1 ? any(lo <= 0 <= hi for (lo, hi) in s) : all(any(lo - 1e-12 <= t <= hi + 1e-12 for (lo, hi) in s) for t in (-0.5, 0.5))
        end
        # Power: a quartic that misses 0 by more than rounding has no such point.
        @test isempty(RR._inversion_set(1.0, 1.75, 1.765625 + 1e-9, (1.0, 0.0, 0.0, 0.0, 0.0), 1.0, bnd))
        # A triple root, and a root at a bound.
        @test RR._real_roots([-0.125, 0.75, -1.5, 1.0], -0.99, 0.99) ≈ [0.5] atol = 1e-5      # (t − ½)³
        @test RR._nonpositive_set([0.99, -1.0], [0.99, 1.0], -0.99, 0.99) == [(0.99, 0.99)]
        # Two pieces: the distance from 0 is to the nearer one, on either side.
        p = [1.0]; for t in (-0.6, -0.4, 0.5, 0.7); p = vcat(0.0, p) .- t .* vcat(p, 0.0); end
        s = RR._nonpositive_set(p, abs.(p), -0.99, 0.99)
        @test length(s) == 2 && collect(s[1]) ≈ [-0.6, -0.4] && collect(s[2]) ≈ [0.5, 0.7]
        @test RR._distance_from_zero(s) ≈ 0.4
        @test RR._distance_from_zero(Tuple{Float64, Float64}[]) == Inf
    end

    @testset "56b. Columbus, recorded in the author's review" begin
        s = error_breakdown(y, X, W; max_error = 0.3)
        @test s.breakdown ≈ 0.273021 atol = 1e-6
        @test s.same_weights && s.K == 5                     # W1 = 1 repeats the intercept and is dropped
        @test collect(s.cs_independent[1]) ≈ [0.273021, 0.99] atol = 1e-6
        @test s.lambda_set == s.cs_independent || all(isapprox.(s.lambda_set[1], s.cs_independent[1]; atol = 1e-10))
        @test s.cs_allowed[1][1] < 0                         # 0.3 is above the breakdown value
        d = error_breakdown(y, X, W; error_weights = W2, max_error = 0.3)
        @test d.breakdown ≈ 0.524196 atol = 1e-6
        @test d.cs_independent[1][1] ≈ 0.275497 atol = 1e-6
        @test !d.same_weights && d.cs_allowed[1][1] > 0      # and here it is below it
        # The ends are where the statistic, written out, is at its critical value.
        for (ρ, λ, We) in ((0.0, s.breakdown, W), (s.cs_independent[1][1], 0.0, W), (0.0, d.breakdown, W2))
            q, sc = direct(ρ, λ, We, W)
            @test abs(q) < 1e-9 * sc
        end
        # Power: a moment built from the errors' weights is a different test, with breakdown 0.255690.
        q, sc = direct(0.0, 0.255690, W2, W2); @test abs(q) < 1e-4 * sc
        q, sc = direct(0.0, d.breakdown, W2, W2); @test abs(q) > 0.1 * sc
    end

    @testset "56c. The surface in (ρ, λ)" begin
        for We in (W, W2)
            F, sz = RR._eb_surface(RR._eb_design(X, W, We), y, W, We, z)
            for (ρ, λ) in ((0.3, -0.4), (-0.7, 0.2), (0.9, 0.6), (0.0, 0.5))
                v = sum(F[i+1, j+1] * ρ^i * λ^j for i in 0:4, j in 0:4); q, sc = direct(ρ, λ, We, W)
                @test abs(v - q) < 1e-10 * (sc + abs(q))
            end
            We === W && @test F ≈ F' rtol = 1e-10            # Proposition 10(c)
        end
        # Filtering in the wrong order would show here: the two matrices do not commute.
        @test norm(W * W2 - W2 * W) > 0.1
    end

    @testset "56d. The set over a range of λ" begin
        for L in (0.1, 0.6, 0.9)
            r = error_breakdown(y, X, W; error_weights = W2, max_error = L)
            F, _ = RR._eb_surface(RR._eb_design(X, W, W2), y, W, W2, z)
            inset(t) = any(lo <= t <= hi for (lo, hi) in r.cs_allowed)
            low(t) = minimum(sum(F[i+1, j+1] * t^i * l^j for i in 0:4, j in 0:4) for l in range(-L, L; length = 2001))
            @test all(inset(t) for t in -0.99:0.01:0.99 if low(t) <= 0)
            e = r.cs_allowed[1][1]
            @test low(e - 1e-4) > 0 && low(e + 1e-4) <= 0
            @test inset(0.0) == (r.breakdown <= L)
        end
        @test error_breakdown(y, X, W; max_error = 0).cs_allowed == error_breakdown(y, X, W).cs_independent
        # Narrow and isolated pieces: F = (ρ − 0.3)² + (λ − 0.1)² − c is accepted on 0.3 ± √c, at one point when c = 0.
        for c in (1e-10, 0.0)
            F = zeros(5, 5); F[1, 1] = 0.09 + 0.01 - c; F[2, 1] = -0.6; F[3, 1] = 1.0; F[1, 2] = -0.2; F[1, 3] = 1.0
            s = RR._projected_set(F, abs.(F), -0.99, 0.99, 0.5)
            @test !isempty(s) && s[1][1] <= 0.3 <= s[end][2] && s[end][2] - s[1][1] < 2 * sqrt(c) + 1e-6
            @test isempty(RR._projected_set(F, abs.(F), -0.99, 0.99, 0.05))      # λ = 0.1 is out of range
        end
        F = zeros(5, 5); F[1, 1] = 0.1 + 1e-6; F[2, 1] = -0.6; F[3, 1] = 1.0; F[1, 2] = -0.2; F[1, 3] = 1.0
        @test isempty(RR._projected_set(F, abs.(F), -0.99, 0.99, 0.5))           # it misses 0 by 1e-6
        # Two pieces, (ρ² − 0.25)² ≤ 0.0001 at every λ.
        F = zeros(5, 5); F[1, 1] = 0.0625 - 1e-4; F[3, 1] = -0.5; F[5, 1] = 1.0
        s = RR._projected_set(F, abs.(F), -0.99, 0.99, 0.5)
        @test length(s) == 2 && all(isapprox.(s[1], .-reverse(s[2]); atol = 1e-8))
        @test collect(s[2]) ≈ sqrt.([0.24, 0.26]) atol = 1e-8
    end

    @testset "56e. No λ in range, printing, and refusals" begin
        r = error_breakdown(y, X, W; lambda_bounds = (-0.1, 0.1))
        @test r.breakdown == Inf && isempty(r.lambda_set) && r.cs_allowed === nothing && isnan(r.max_error)
        @test occursin("No spatial error coefficient in [-0.10, 0.10]", sprint(show, r))
        s = sprint(show, error_breakdown(y, X, W; max_error = 0.3))
        @test occursin("0.2730 is enough", s) && occursin("cannot tell", s) && occursin("|λ| ≤ 0.3", s)
        @test occursin("even with independent errors", sprint(show, error_breakdown(reverse(y), X, W)))
        @test_throws "penalised smoother is not supported" error_breakdown(y, X, W; penalty = ones(1, 1), lambda = 1.0)
        @test_throws "max_error" error_breakdown(y, X, W; max_error = 1.5)
        @test_throws "max_error" error_breakdown(y, X, W; max_error = -0.1)
        @test_throws "must contain 0" error_breakdown(y, X, W; rho_bounds = (0.1, 0.9))
        @test_throws "error_weights must have a zero diagonal" error_breakdown(y, X, W; error_weights = W * W)
        @test_throws DimensionMismatch error_breakdown(y, X, W; error_weights = W2[1:48, 1:48])
        @test_throws "max_dense_n" error_breakdown(y, X, W; max_dense_n = 40)
        @test_throws "merge" error_breakdown(y, X, W; basis = Matrix(1.0I, 49, 49)[:, 1:3])
    end
end
