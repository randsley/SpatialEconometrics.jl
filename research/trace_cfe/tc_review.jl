# Checks that follow the author's review of THEORY.md (2027-01-02). No pass rule except where a line says "must".
#   1. Proposition 11 without condition (iv): a design that met the old conditions, where the variance estimate of the
#      linear moment tends to 5/6 of the truth. m directed triangles and 2m² paired units; the instrument sits on the
#      triangles, whose leverage tends to 1/3.
#   2. L_𝒵 = Σhᵢᵢ‖zᵢ‖²/Σ‖zᵢ‖², which (iv) sends to 0, in the designs used so far: tc_joint.jl's, and the two real maps.
#      The outcome is not read.
#   3. Proposition 10(d)'s identity f̃ = f + (ρ₀ − λ₀)Gf (must hold to rounding), and A6: a design with max hᵢᵢ → 0
#      where b sits on one unit.
#   4. Corollary 10′: the set over the whole interval of λ from a quartic, against a grid of step 0.001 (the grid must
#      never accept where the quartic does not), and the coverage of coarser grids when λ₀ is between their points.
#
# Run: julia --project=. research/trace_cfe/tc_review.jl > research/trace_cfe/tc_review_output.txt
include(joinpath(@__DIR__, "tc_surface.jl"))
using Random
const RR = SpatialEconometrics.RootRho
println("Julia ", VERSION)

println("\n1. The counterexample to Proposition 11 as first stated (ρ₀ = λ₀ = 0)")
println("  m     n    K/n  max h  max|d⁰| | 𝒵'𝒵/n  max z²/n  L_𝒵 | E V̂/V (linear) | accepts at 95%: linear  quadratic  joint")
function triangles(m, R, rng)
    n = 3m + 2m^2; W = zeros(n, n); x = zeros(n); S = zeros(n, m); v = ones(n); c = sqrt(n / m)
    for t in 1:m
        a = 3t - 2; W[a, a+1] = W[a+1, a+2] = W[a+2, a] = 1; x[a] = c; x[a+1] = -c; S[a:a+2, t] .= 1; v[a+2] = 4
    end
    for i in 3m+1:2:n; W[i, i+1] = W[i+1, i] = 1; end
    Q = basisQ(hcat(x, S)); M = I - Q * Q'; h = lev(Q); z = M * (W * x)
    T = M * W * M; d = (M .* M) \ (-diag(T)); As = T + M * Diagonal(d) * M; As = (As + As') / 2; Om = As .^ 2
    ratio = sum(z .^ 2 .* ((M .* M) * v) ./ (1 .- h)) / sum(z .^ 2 .* v)
    E = sqrt.(v) .* randn(rng, n, R); s = (M * E) .^ 2 ./ (1 .- h)
    w = vec(z' * E) .^ 2 ./ vec((z .^ 2)' * s); t2 = vec(sum(E .* (As * E), dims = 1)) .^ 2 ./ (2 .* vec(sum(s .* (Om * s), dims = 1)))
    @printf("%3d %5d  %.3f  %.3f  %.2f    | %.3f  %.3f     %.3f | %.5f        | %.4f  %.4f  %.4f\n", m, n, size(Q, 2) / n, maximum(h), maximum(abs, d),
            z'z / n, maximum(z .^ 2) / n, sum(h .* z .^ 2) / (z'z), ratio, mean(w .<= 3.841459), mean(t2 .<= 3.841459), mean(w .+ t2 .<= 5.991465))
end
rng = MersenneTwister(20270106)
foreach(a -> triangles(a..., rng), ((8, 20000), (16, 20000), (24, 10000)))
g = randn(rng, 2, 4 * 10^6) .^ 2
@printf("limit                                                  1/3  | %.5f        | %.4f  0.9500  %.4f\n", 5 / 6, mean(1.2 .* g[1, :] .<= 3.841459),
        mean(1.2 .* g[1, :] .+ g[2, :] .<= 5.991465))

println("\n2. L_𝒵 for 𝒵 = one covariate's lag, smallest and largest over λ = −0.4:0.1:0.9")
function Lz(x, X, S, W, name)
    r = Float64[]
    for l in -0.4:0.1:0.9
        Q = basisQ(hcat(X .- l .* (W * X), S, W * S)); z = W * x; z -= Q * (Q' * z); push!(r, sum(lev(Q) .* z .^ 2) / (z'z))
    end
    @printf("  %-34s %.3f to %.3f\n", name, extrema(r)...)
end
hat(x, k) = (t = range(0, 1, length = k); hcat([max.(0, 1 .- abs.(x .- t[j]) .* (k - 1)) for j in 1:k]...))
hatbasis(u, v, k) = (Hu = hat(u, k); Hv = hat(v, k); hcat([Hu[:, i] .* Hv[:, j] for i in 1:k for j in 1:k]...))
let r = MersenneTwister(20270103), n = 600                     # tc_joint.jl's seed and order of draws
    P = rand(r, n, 2); W = knn_weights(P, 6); xr = randn(r, n); xs = 1.5 .* sin.(3 .* P[:, 1] .+ 4 .* P[:, 2]) .+ 0.3 .* randn(r, n)
    S = hatbasis(P[:, 1], P[:, 2], 5); Lz(xr, xr, S, W, "tc_joint, noise covariate"); Lz(xs, xs, S, W, "tc_joint, smooth covariate")
end
for (m, k, τ) in (("nl", 16, 40), ("pt", 12, 20))
    D = load_map(m); S = merged_basis(D.u, D.v; k, τ)
    for j in axes(D.X, 2); Lz(D.X[:, j], D.X, S, D.W, "$m, $(D.vn[j])"); end
end

println("\n3. Identities")
P = rand(rng, 400, 2); W = Matrix(knn_weights(P, 6)); f = randn(rng, 400); G = W / (I - 0.5 * W)
@printf("  largest |f̃ − f − (ρ₀ − λ₀)Gf| at (0.5, 0.2): %.1e\n", maximum(abs, (I - 0.2 * W) * ((I - 0.5 * W) \ f) - f - 0.3 * G * f))
for m in (100, 400, 1600)                                        # units 1:m load on unit m + 1 with weight 1/√m; f = 1 on 1:m
    n = 2m; W1 = zeros(n, n); W1[1:m, m+1] .= 1 / sqrt(m); for i in m+2:2:n-1; W1[i, i+1] = W1[i+1, i] = 1; end
    fm = zeros(n); fm[1:m] .= 1; Q = reshape(fm ./ sqrt(m), :, 1); M = I - Q * Q'
    Δ = Diagonal(diag(W1' * M) ./ diag(M))
    C = (W1' - Δ) * M; b = C' * fm + C * fm
    @printf("  A6: n = %4d, max h %.4f, max bᵢ²/‖b‖² %.3f, ‖C_s‖²_F/n %.3f\n", n, 1 / m, maximum(abs2, b) / sum(abs2, b), sum(abs2, (C + C') ./ 2) / n)
end

println("\n4. Corollary 10′: n = 600, kNN-6, basis [B, WB], ρ₀ = 0.4, λ₀ = 0.25, λ over [0, 0.5], R = 500")
let n = 600, R = 500
    P = rand(rng, n, 2); Ws = sparse(knn_weights(P, 6)); x = randn(rng, n); B = hcat(hatbasis(P[:, 1], P[:, 2], 6), x)
    f = B * (B \ (sin.(2π .* P[:, 1]) .* cos.(π .* P[:, 2]))) .+ x; Q = basisQ(hcat(B, Ws * B)); m = 1 .- lev(Q)
    C = RR._moment_matrix(Matrix(Ws'), Q, m); F1 = lu(I - 0.4 * Ws); F2 = lu(I - 0.25 * Ws); z = 1.959964
    full = 0; cnt = zeros(Int, 4); viol = 0; miss = 0; worst = 0.0; steps = (0.5, 0.25, 0.1, 0.001)
    for r in 1:R
        y = F1 \ (f .+ F2 \ randn(rng, n)); η = y .- 0.4 .* (Ws * y); Wη = Ws * η       # λ now plays the part of ρ in root_rho's code
        a, b, c = RR._quadratic(C, η, Wη); vp = RR._vhat_poly(C, Q, m, η, Wη)
        q(l) = (c - b * l + a * l^2)^2 - z^2 * evalpoly(l, vp)
        set = RR._inversion_set(a, b, c, vp, z, (0.0, 0.5)); full += !isempty(set)
        hit = [any(l -> q(l) <= 0, 0:st:0.5) for st in steps]; cnt .+= hit
        viol += hit[4] && isempty(set); miss += !hit[4] && !isempty(set)
        if r <= 20
            e = η .- 0.3 .* Wη; u = (e - Q * (Q' * e)); s = u .^ 2 ./ m; Cs2 = (C .+ C') .^ 2 ./ 2; H = (C + C') * Q * Q'
            V = dot(s, Cs2 * s) + dot(s, (H * e) .^ 2) - dot(s, (H .^ 2) * s)           # V̂ written out, as in tc_sensitivity.jl
            worst = max(worst, abs(q(0.3) - (dot(e, C * e)^2 - z^2 * V)) / (z^2 * V))
        end
    end
    @printf("  the quartic in λ against the statistic computed directly: %.1e relative\n", worst)
    @printf("  covers ρ₀: whole interval %.3f | grid step 0.5: %.3f, 0.25 (holds λ₀): %.3f, 0.1: %.3f, 0.001: %.3f\n", full / R, (cnt ./ R)...)
    @printf("  draws where the fine grid accepts and the quartic does not: %d (must be 0); the reverse: %d\n", viol, miss)
end
