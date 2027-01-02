# Checks of the exact variance expansion V̂ − V = 𝔅ₙ + o_p(n) (THEORY.md, Proposition 2′; reader_note.tex, Theorem 2), with
# 𝔅ₙ = Σᵢ bᵢ²(Σⱼ Mᵢⱼ²σⱼ²/Mᵢᵢ − σᵢ²). No pass rule except where a line says "must".
#   1. A design that meets every assumption but A10 (A6 in the reader's note): m three-unit blocks and m² reciprocal pairs. V̂/V → 15/16 and the
#      95% test at the truth accepts 0.9423. With equal variances 𝔅ₙ = 0 and it accepts 0.95.
#   2. ‖C_s − sym(W)‖_F ≤ c_W(1 + 1/√(1 − h̄))√K when diag W = 0 (must hold), on random kNN designs.
#   3. Reciprocal pairs, no lag, λ₀ = 0.3: a grid that leaves λ₀ out, against the whole interval, as n grows. The interval is
#      settled by the quartic F_ρ(λ) itself (Corollary 2 of the note), with the package's `_inversion_set`. Until 2027-01-02 a
#      grid of step 0.005, which contains λ₀, stood in for it. The shares did not change.
#   4. Corollary 2′: the largest |𝔅ₙ| over all variances in [1, 4] is (3/2)‖a‖₁, and it is attained (must hold). Two designs in
#      which Σbᵢ²hᵢᵢ/n does not vanish: part 1's, and blocks of four units in which a = 0. Deterministic but for random trials.
#
# Run: julia --project=. research/trace_cfe/tc_variance.jl > research/trace_cfe/tc_variance_output.txt
using SpatialEconometrics, LinearAlgebra, SparseArrays, Statistics, Random, Printf
const RR = SpatialEconometrics.RootRho
const z95 = 1.959963984540054
println("Julia ", VERSION)
pairs!(W, from) = for i in from:2:size(W, 1)-1; W[i, i+1] = W[i+1, i] = 1; end
println("\n1. Without A10\n  m     n    K/n  max h | max b²/n  Σb²h/n | 𝔅ₙ/n     1 + 𝔅ₙ/V | mean V̂/V  sd    accepts | equal variances: mean V̂/V  accepts")
rng = MersenneTwister(20270108)
for (m, R) in ((10, 40000), (20, 40000), (30, 20000))
    n = 3m + 2m^2; W = zeros(n, n); Z = zeros(n, m); v = ones(n); f = zeros(n)
    for t in 1:m
        a = 3t - 2; W[a, a+1] = W[a+1, a] = W[a+2, a] = 1; Z[a:a+2, t] .= 1; v[a] = v[a+2] = 4; f[a:a+2] .= sqrt(n / m)
    end
    pairs!(W, 3m + 1); d = RR._eb_design(Z, sparse(W), sparse(W)); size(d.Q, 2) == m || error("WZ adds columns")
    M = I - d.Q * d.Q'; b = d.C' * f; h = 1 .- d.Mii
    function run(v)
        V = sum(b .^ 2 .* v) + 2 * v' * d.Ω * v; B = sum(b .^ 2 .* ((M .^ 2) * v ./ d.Mii .- v)); vr = Float64[]; acc = 0
        for _ in 1:R÷2000
            E = sqrt.(v) .* randn(rng, n, 2000); η = f .+ E; u = η .- d.Q * (d.Q' * η); s = u .^ 2 ./ d.Mii; bh = d.Csum * (d.Q * (d.Q' * η))
            Vh = vec(sum(s .* (2 .* (d.Ω * s) .+ bh .^ 2 .- d.H2 * s), dims = 1)); g = vec(sum(η .* (d.C * η), dims = 1))
            append!(vr, Vh ./ V); acc += count(g .^ 2 .<= z95^2 .* Vh)
        end
        B / n, 1 + B / V, mean(vr), std(vr), acc / R
    end
    a = run(v); e = run(ones(n))
    @printf("%3d %5d  %.3f  %.3f | %.4f    %.4f | %.4f   %.4f   | %.4f    %.3f  %.4f  | %.4f  %.4f\n", m, n, m / n, maximum(h), maximum(b .^ 2) / n, sum(b .^ 2 .* h) / n, a..., e[3], e[5])
end
println("limit                         |                  | -0.2500   0.9375   |                0.9423  |         0.9500")

println("\n2. ‖C_s − sym(W)‖_F against its bound, and ‖C_s‖²_F/n against ‖sym(W)‖²_F/n")
for (n, k, p) in ((400, 6, 3), (400, 6, 40), (1600, 6, 40), (1600, 15, 160))
    P = rand(rng, n, 2); W = Matrix(knn_weights(P, k)); Q = Matrix(qr(randn(rng, n, p)).Q)[:, 1:p]; Mii = 1 .- vec(sum(abs2, Q, dims = 2))
    C = RR._moment_matrix(Matrix(W'), Q, Mii); Cs = (C + C') / 2; Ws = (W + W') / 2; bd = opnorm(W) * (1 + 1 / sqrt(minimum(Mii))) * sqrt(p)
    @printf("  n = %4d, kNN-%-2d K = %3d: %.2f <= %.2f %s | %.4f  %.4f, at least 1/(2k) = %.4f\n", n, k, p, norm(Cs - Ws), bd, norm(Cs - Ws) <= bd ? "ok" : "FAIL",
            sum(abs2, Cs) / n, sum(abs2, Ws) / n, 1 / 2k)
end

println("\n3. Reciprocal pairs, ρ₀ = 0, λ₀ = 0.3, Z = 1, R = 1000: share accepting ρ = 0\n     n   grid {0, 0.2, 0.4, 0.6}   whole [0, 0.6]   quartic against F, largest relative difference")
for n in (100, 400, 1600, 6400)
    # W² = I and W1 = 1, so everything is a mean over pairs: C = (W + I/(n − 1))M.
    c = zeros(2); worst = 0.0; t5 = [0.0, 0.15, 0.3, 0.45, 0.6]; V5 = [t^k for t in t5, k in 0:4]
    for _ in 1:1000
        x = randn(rng, n ÷ 2); y = randn(rng, n ÷ 2); D = 1 - 0.3^2; yy = (vcat(x, y) .+ 0.3 .* vcat(y, x)) ./ D
        sw(a) = vcat(a[n÷2+1:end], a[1:n÷2])
        function parts(l)
            η = yy .- l .* sw(yy); u = η .- mean(η); s = u .^ 2 .* n / (n - 1); g = dot(η, sw(u)) + dot(η, u) / (n - 1)
            # Written out, C = W + I/(n − 1) − 11′/(n − 1): 1 − 1/(n − 1) on a pair, −1/(n − 1) on other off-diagonal entries.
            e = -1 / (n - 1); S = sum(s)
            Ωs = (1 + e)^2 .* sw(s) .+ e^2 .* (S .- s .- sw(s))
            g, 2 * dot(s, Ωs)                              # b = 0 and H = C′P = 0 here
        end
        F(l) = ((g, v) = parts(l); g^2 - z95^2 * v)
        # g is quadratic and V̂ quartic in λ, so their values at five points give them exactly.
        gv = parts.(t5); gp = V5 \ first.(gv); vp = V5 \ last.(gv)
        for l in (0.07, 0.41, 0.56)
            g, v = parts(l); worst = max(worst, abs(evalpoly(l, gp[1:3]) - g) / sqrt(v), abs(evalpoly(l, vp) / v - 1))
        end
        c[1] += any(F(l) <= 0 for l in 0:0.2:0.6); c[2] += !isempty(RR._inversion_set(gp[3], -gp[2], gp[1], Tuple(vp), z95, (0.0, 0.6)))
    end
    @printf("  %5d   %.3f                     %.3f            %.0e\n", n, (c ./ 1000)..., worst)
end

println("\n4. The largest |𝔅ₙ|/n over variances in [1, 4]\n  block  m      n   Σb²h/n  (A10's bound)   formula  attained(+)  attained(-)  largest of 2000 random  Laplacian form")
for (nb, nbr, m) in ((3, (2, 1, 1), 10), (3, (2, 1, 1), 20), (4, (2, 1, 1, 2), 10), (4, (2, 1, 1, 2), 20))
    n = nb * m + 2m^2; W = zeros(n, n); Z = zeros(n, m); f = zeros(n)
    for t in 1:m
        a = nb * (t - 1); for i in 1:nb; W[a+i, a+nbr[i]] = 1; end; Z[a+1:a+nb, t] .= 1; f[a+1:a+nb] .= sqrt(n / m)
    end
    pairs!(W, nb * m + 1); d = RR._eb_design(Z, sparse(W), sparse(W)); size(d.Q, 2) == m || error("WZ adds columns")
    M = I - d.Q * d.Q'; q = (d.C' * f) .^ 2; h = 1 .- d.Mii; R = (M .^ 2) ./ d.Mii
    a = R' * q - q; c = q ./ d.Mii; lap = [sum(M[i, j]^2 * (c[i] - c[j]) for i in 1:n) for j in 1:n]
    B(v) = sum(q .* (R * v .- v)); sup = 1.5 * sum(abs, a)
    up = B(ifelse.(a .> 0, 4.0, 1.0)); dn = B(ifelse.(a .> 0, 1.0, 4.0))
    tr = maximum(abs(B(isodd(k) ? 1 .+ 3 .* rand(rng, n) : rand(rng, (1.0, 4.0), n))) for k in 1:2000)
    ok = isapprox(up, sup; atol = 1e-9n) && isapprox(dn, -sup; atol = 1e-9n) && tr <= sup + 1e-9n && norm(a - lap) <= 1e-9n && sup <= 3 * sum(q .* h) + 1e-9n
    @printf("  %d     %2d  %5d   %.4f  (%.4f)        %.4f   %.4f      %.4f       %.4f                  %s\n", nb, m, n, sum(q .* h) / n, 3 * sum(q .* h) / n, sup / n, up / n, dn / n, tr / n, ok ? "ok" : "FAIL")
end
