@testset "54. root_rho: the smoother pilot with a reference basis (Lemma 14)" begin
    _progress("54. root_rho: the smoother pilot with a reference basis (Lemma 14)")
    # Testset 53's triangle, where [x, B] is rank-deficient and only the smoother pilot runs,
    # now with the class stated on a finer reference basis on the same box. Lemma 14: the
    # pilot splits Wf = W·S_pf + W·M_pf, so its shrinkage enters the quadratic term (no ω_p),
    # and Lemma 13's constant uses r̃_p = ‖M_pZ̃Ñ′‖ (THEORY.md, Proposition 7‴).
    rng = MersenneTwister(54_001); g = 24
    P = hcat(repeat(0:g-1, inner = g), repeat(0:g-1, outer = g)) .+ rand(rng, g^2, 2); P ./= g
    P = P[P[:, 1] .+ P[:, 2] .<= 1, :]
    P = vcat(P, [0.0 1.0; 1.0 0.0])
    n = size(P, 1); W = knn_weights(P, 6); Wd = Matrix(W); x = randn(rng, n)
    X = reshape(x, :, 1)
    ps = tensor_pspline(P[:, 1], P[:, 2]; k = 10)
    pr = tensor_pspline(P[:, 1], P[:, 2]; k = 14)
    reference = (; basis = pr.basis, penalty = pr.penalty)
    Z = hcat(x, ps.basis); K = size(Z, 2)
    Zt = hcat(x, pr.basis); Kt = size(Zt, 2)
    Ω = zeros(K, K); Ω[2:end, 2:end] = ps.penalty
    Πt = zeros(Kt, Kt); Πt[2:end, 2:end] = pr.penalty
    f = 0.5 .* x .+ sin.(2π .* P[:, 1]) .* cos.(π .* P[:, 2])
    y = lu(sparse(I - 0.4 * W)) \ (f .+ randn(rng, n))
    Wy = Wd * y
    ℛ = basis_roughness(f, pr.basis, pr.penalty; X)
    E = eigen(Symmetric(Πt)); keep = E.values .> 1e-10 * maximum(E.values)
    Nt = Diagonal(1 ./ sqrt.(E.values[keep])) * E.vectors[:, keep]'    # Ñ′Ñ = Π̃⁺
    N0t = E.vectors[:, .!keep]

    smoother(λ) = (S = Z * ((Z' * Z + λ * Ω) \ Z'); S = (S + S') / 2; (S, I - S))
    function moment(M)
        dd = (M .* M) \ (-diag(M * Wd))
        (M * Wd + M * Diagonal(dd) * M, dd)
    end
    function sign_root(A)
        a = dot(Wy, A * Wy); b = dot(y, A * Wy) + dot(Wy, A * y); c = dot(y, A * y)
        only(filter(r -> -0.99 < r < 0.99 && -b + 2a * r < 0,
                    [(b - s * sqrt(b^2 - 4a * c)) / (2a) for s in (1, -1)]))
    end
    # Lemma 14 and Proposition 7‴, written out densely from THEORY.md.
    function ref54(λ, λp, ℛv)
        Sp, Mp = smoother(λp)
        ρp = sign_root(moment(Mp)[1])
        y0 = y .- ρp .* Wy
        m = vec(sum(abs2, Mp; dims = 1)); good = m .>= 0.01
        e = Mp * y0; s = [good[i] ? e[i]^2 / m[i] : 0.0 for i in 1:n]
        _, M = smoother(λ); A, dd = moment(M)
        MZt = M * Zt; MpZt = Mp * Zt
        T = MZt' * Wd
        Υp = Nt * T * Sp
        c = vec(sum(abs2, Υp; dims = 1))
        rp = opnorm(MpZt * Nt')
        c̄ = maximum(c[good] ./ m[good])
        q̂ = sum(abs2, Υp * y0) - dot(c, s) + c̄ * ℛv^2 * rp^2
        Q = MZt' * Wd * MpZt + MZt' * Diagonal(dd) * MZt
        χ = maximum(abs, eigvals(Symmetric(Nt * ((Q + Q') / 2) * Nt')))
        (; bbar = ℛv * sqrt(max(q̂, 0.0)) + ℛv^2 * χ, χ, rp, A, T, Q, Sp)
    end

    @testset "54a. the package against an independent reference" begin
        @test rank(Z) < K - 10
        for (λ, λp) in ((1.0, 1.0), (1.0, 0.1), (10.0, 0.1))
            r = root_rho(y, X, W; ps..., lambda = λ, roughness = ℛ, reference, pilot_lambda = λp)
            @test r.root_found
            @test r.pilot === :penalised && r.pilot_lambda == λp
            @test r.reference_K == Kt
            @test r.bias_bound ≈ ref54(λ, λp, ℛ).bbar rtol = 1e-8
        end
        # :auto chooses the smoother here, with the smallest λ of a vector as λ_p, and the
        # projection is not a candidate.
        rv = root_rho(y, X, W; ps..., lambda = [0.1, 1.0, 10.0], roughness = ℛ, reference)
        @test rv.pilot === :penalised && rv.pilot_lambda == 0.1
        @test length(rv.lambda_grid) == 3 && 0.0 ∉ rv.lambda_grid
        @test rv.bias_bound ≈ ref54(rv.lambda, 0.1, ℛ).bbar rtol = 1e-8
        # The projection pilot is still refused on this region.
        @test_throws ArgumentError root_rho(y, X, W; ps..., lambda = 1.0, roughness = ℛ,
                                            reference, pilot = :projection)
    end

    @testset "54b. Lemma 14(b)–(c): the split is exact and the bound holds" begin
        rf = ref54(1.0, 0.1, 1.0)
        rng2 = MersenneTwister(54_002)
        for scale in (1.0, 50.0), _ in 1:10
            ψ = scale .* randn(rng2, Kt)                     # f₀ as large as it likes
            fz = Zt * ψ; ψ1 = ψ .- N0t * (N0t' * ψ)
            β = dot(fz, rf.A * fz)
            vp = rf.T * (rf.Sp * fz)
            @test β ≈ dot(ψ1, vp) + dot(ψ1, rf.Q * ψ1) rtol = 1e-8 atol = 1e-8
            @test norm(N0t' * vp) <= 1e-8 * norm(vp)          # ṽ_p ∈ range(Π̃)
            ℛz = sqrt(max(dot(ψ, Πt * ψ), 0.0))
            @test abs(β) <= ℛz * norm(Nt * vp) + ℛz^2 * rf.χ + 1e-8 * (1 + abs(β))
        end
        @test norm(rf.Q * N0t) <= 1e-8 * norm(rf.Q)           # Q̃ψ̃₀ = 0
    end

    @testset "54c. as λ_p falls, the bound converges (Lemma 14(e))" begin
        # A full-rank design, where both pilots run: the square with 15 knots a side is too
        # sparse here, so use 6.
        rng3 = MersenneTwister(54_003)
        Pq = rand(rng3, 400, 2); Wq = knn_weights(Pq, 6); xq = randn(rng3, 400)
        psq = tensor_pspline(Pq[:, 1], Pq[:, 2]; k = 6)
        prq = tensor_pspline(Pq[:, 1], Pq[:, 2]; k = 10)
        fq = 0.5 .* xq .+ sin.(2π .* Pq[:, 1]) .* cos.(π .* Pq[:, 2])
        yq = lu(sparse(I - 0.4 * Wq)) \ (fq .+ randn(rng3, 400))
        Xq = reshape(xq, :, 1)
        refq = (; basis = prq.basis, penalty = prq.penalty)
        ℛq = basis_roughness(fq, prq.basis, prq.penalty; X = Xq)
        kw = (; psq..., lambda = 1.0, roughness = ℛq, reference = refq)
        rp = root_rho(yq, Xq, Wq; kw..., pilot = :projection)
        @test rp.pilot === :projection
        # Lemma 14(e) makes ṽ_p and Q̃_p tend to Lemma 5's. The bound itself tends to a limit
        # near the projection pilot's but not equal to it: the smoother keeps c̄_pℛ̃²r̃_p², which
        # Proposition 7′ handles only asymptotically, and the two pilots' first-step roots
        # differ. Measured on this draw (2026-12-03): the limit is 0.06% from the projection's
        # bound on 1.13.4 and 0.45% on 1.10.13. So assert that the bound converges, not where.
        b = map((1e-6, 1e-8)) do λp
            root_rho(yq, Xq, Wq; kw..., pilot = :penalised, pilot_lambda = λp).bias_bound
        end
        @test abs(b[1] - b[2]) <= 1e-4 * b[2]        # measured 7e-7 relative on both versions
        @test isfinite(rp.bias_bound) && rp.bias_bound > 0
    end
end
