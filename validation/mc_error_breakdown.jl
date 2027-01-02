# error_breakdown: coverage of its sets, and what breaks them (THEORY.md, Proposition 10 and Corollary 10′).
#
# y = ρ₀Wy + f + u, u = λ₀W_e u + ε, f = x + a surface in the span of a hat basis, variance ratio up to e³.
#
# Parts A–D (R = 1000, MC se 0.007 at 0.95), K being the columns of [Z, W_eZ]:
#   A  kNN-6, n = 600, K/n ≈ 0.12;  B  queen on a 24 × 24 grid, K/n ≈ 0.13;  C  kNN-6, n = 600, K/n ≈ 0.27;
#   D  lag on kNN-6, errors on kNN-15: the two matrices do not commute.
# Rules, fixed before the run, for every cell of A–D:
#   (1) ρ₀ is accepted at the true λ₀ in at least 0.93 of draws;
#   (2) with ρ₀ = 0, breakdown ≤ |λ₀| in at least 0.93;
#   (3) the set allowing |λ| ≤ max(|λ₀|, 0.1) holds ρ₀ in at least 0.93;
#   (4) on the first 20 draws of a cell, that set, found by halving intervals, agrees with the minimum over λ at ρ = ρ₀ and at 0.
# 0.93 is a validation threshold, not the theory's level: the limit is 0.95 when K/n → 0, and lower when it does not.
# Reported without a rule: the quantiles of breakdown, how often it is Inf, and how often lambda_set has several pieces.
#
# Part E (no rule): (i) λ₀ between grid points as n grows; (ii) a surface outside the span, no lag; (iii) a direct
# effect of the neighbours' covariate, left out of X and put in it, no lag.
#
# Run each part, for PART in A B C D E; the outputs are joined in mc_error_breakdown_output.txt:
#   julia --project=. validation/mc_error_breakdown.jl PART
using SpatialEconometrics, LinearAlgebra, SparseArrays, Statistics, Random, Printf
const RR = SpatialEconometrics.RootRho
const z95 = 1.959963984540054
hat(x, k) = (t = range(0, 1, length = k); hcat([max.(0, 1 .- abs.(x .- t[j]) .* (k - 1)) for j in 1:k]...))
hatbasis(u, v, k) = (Hu = hat(u, k); Hv = hat(v, k); hcat([Hu[:, i] .* Hv[:, j] for i in 1:k for j in 1:k]...))
surf(P) = sin.(2π .* P[:, 1]) .* cos.(π .* P[:, 2])
variances(P) = (v = exp.(1.5 .* (P[:, 1] .+ P[:, 2] .- 1)); v ./ mean(v))
errors(rng, σ2, law) = sqrt.(σ2) .* (law === :normal ? randn(rng, length(σ2)) : (vec(sum(abs2, randn(rng, length(σ2), 3), dims = 2)) .- 3) ./ sqrt(6))
function queen(m)
    id(i, j) = (i - 1) * m + j; I1 = Int[]; J1 = Int[]
    for i in 1:m, j in 1:m, a in -1:1, b in -1:1
        (a == b == 0 || !(1 <= i + a <= m && 1 <= j + b <= m)) && continue
        push!(I1, id(i, j)); push!(J1, id(i + a, j + b))
    end
    A = sparse(I1, J1, 1.0); spdiagm(1 ./ vec(sum(A, dims = 2))) * A
end
at(F, r, l) = sum(F[i+1, j+1] * r^i * l^j for i in 0:4, j in 0:4)
function minλ(F, r, lo, hi)
    q = [RR._polyval(view(F, :, j), r) for j in 1:5]
    minimum(RR._polyval(q, t) for t in vcat(lo, RR._real_roots([k * q[k+1] for k in 1:4], lo, hi), hi))
end
function breakdown(F, sz)
    s = RR._nonpositive_set(F[1, :], sz[1, :], -0.99, 0.99)
    minimum((lo <= 0 <= hi ? 0.0 : min(abs(lo), abs(hi)) for (lo, hi) in s); init = Inf), length(s)
end
holds(s, t) = any(lo <= t <= hi for (lo, hi) in s)

function rules(part)
    rng = MersenneTwister(20270107 + Int(part[1])); R = 1000
    if part == "B"
        m = 24; P = hcat(repeat(0:m-1, inner = m), repeat(0:m-1, outer = m)) ./ (m - 1); W = queen(m)
    else
        P = rand(rng, 600, 2); W = sparse(knn_weights(P, 6))
    end
    We = part == "D" ? sparse(knn_weights(P, 15)) : W
    n = size(P, 1); x = randn(rng, n); B = hatbasis(P[:, 1], P[:, 2], part == "C" ? 9 : 6); Z = hcat(x, B)
    f = x .+ B * (B \ surf(P)); σ2 = variances(P); d = RR._eb_design(Z, W, We)
    @printf("Part %s: n = %d, K = %d (K/n = %.3f), largest leverage %.3f, ‖WWₑ − WₑW‖ %.2g\n", part, n, size(d.Q, 2), size(d.Q, 2) / n, 1 - minimum(d.Mii), norm(W * We - We * W))
    println("  ρ₀    λ₀    errors | (1) at truth | (2) breakdown ≤ |λ₀| | (3) allowed set | independent-error set covers | breakdown 10%, 50%, 90% | Inf | several pieces")
    ok = trues(4)
    for (ρ0, λ0, law) in ((0.0, 0.0, :normal), (0.0, -0.3, :normal), (0.0, 0.35, :normal), (0.0, 0.6, :normal), (0.0, 0.35, :chisq),
                          (0.4, 0.0, :normal), (0.4, -0.3, :normal), (0.4, 0.35, :normal), (0.4, 0.35, :chisq))
        F1 = lu(sparse(I - ρ0 * W)); F2 = lu(sparse(I - λ0 * We)); L = max(abs(λ0), 0.1)
        c = zeros(3); ind = 0; bd = zeros(R); pieces = 0
        for r in 1:R
            F, sz = RR._eb_surface(d, F1 \ (f .+ F2 \ errors(rng, σ2, law)), W, We, z95)
            bd[r], np = breakdown(F, sz); pieces += np > 1; ind += at(F, ρ0, 0.0) <= 0
            c .+= (at(F, ρ0, λ0) <= 0, bd[r] <= abs(λ0), minλ(F, ρ0, -L, L) <= 0)
            if r <= 20
                s = RR._projected_set(F, sz, -0.99, 0.99, L); ok[4] &= all(holds(s, t) == (minλ(F, t, -L, L) <= 0) for t in (ρ0, 0.0))
            end
        end
        c ./= R; ok[1] &= c[1] >= 0.93; ρ0 == 0 && (ok[2] &= c[2] >= 0.93); ok[3] &= c[3] >= 0.93
        @printf("%5.1f %6.2f   %-7s| %.3f        | %-20s | %.3f           | %.3f                        | %.2f, %.2f, %.2f        | %.3f | %.3f\n", ρ0, λ0, law, c[1],
                ρ0 == 0 ? @sprintf("%.3f", c[2]) : "", c[3], ind / R, quantile(sort(bd), (0.1, 0.5, 0.9); sorted = true)..., mean(isinf, bd), pieces / R)
    end
    println("Part $part rules: ", join(("($i) $(ok[i] ? "pass" : "FAIL")" for i in 1:4), "  "), "\n")
end

function partE()
    rng = MersenneTwister(20270107); R = 300
    println("Part E (R = $R, MC se 0.013 at 0.95)\n(i) kNN-6, ρ₀ = 0.4, λ₀ = 0.25, λ in [0, 0.5]: share of draws in which ρ₀ is accepted\n      n     K  whole interval  grid step 0.1  step 0.5")
    for n in (300, 600, 1200, 2400)
        P = rand(rng, n, 2); W = sparse(knn_weights(P, 6)); x = randn(rng, n); B = hatbasis(P[:, 1], P[:, 2], 5); d = RR._eb_design(hcat(x, B), W, W)
        f = x .+ B * (B \ surf(P)); F1 = lu(sparse(I - 0.4 * W)); F2 = lu(sparse(I - 0.25 * W)); c = zeros(3); σ2 = variances(P)
        for _ in 1:R
            F, _ = RR._eb_surface(d, F1 \ (f .+ F2 \ errors(rng, σ2, :normal)), W, W, z95)
            c .+= (minλ(F, 0.4, 0.0, 0.5) <= 0, any(at(F, 0.4, l) <= 0 for l in 0:0.1:0.5), any(at(F, 0.4, l) <= 0 for l in (0.0, 0.5)))
        end
        @printf("  %5d  %4d  %.3f           %.3f          %.3f\n", n, size(d.Q, 2), (c ./ R)...)
    end
    n = 600; P = rand(rng, n, 2); W = sparse(knn_weights(P, 6)); x = randn(rng, n); σ2 = variances(P)
    function nolag(Z, f, λ0, sd)
        d = RR._eb_design(Z, W, W); F2 = lu(sparse(I - λ0 * W)); bd = [breakdown(RR._eb_surface(d, f .+ sd .* (F2 \ errors(rng, σ2, :normal)), W, W, z95)...)[1] for _ in 1:R]
        mean(bd .<= abs(λ0)), median(bd)
    end
    println("(ii) no lag, surface 2·sin(2πu)cos(πv) not projected on the basis: share with breakdown ≤ |λ₀|, and its median\n  knots  rms of what the basis misses / error sd   λ₀ = 0          λ₀ = 0.3")
    for k in (8, 6, 5, 4, 3)
        B = hatbasis(P[:, 1], P[:, 2], k); s = 2 .* surf(P); miss = norm(s - hcat(B, W * B) * (hcat(B, W * B) \ s)) / sqrt(n)
        @printf("  %d      %.3f                                     %.3f, %.2f     %.3f, %.2f\n", k, miss, nolag(hcat(x, B), x .+ s, 0.0, 1.0)..., nolag(hcat(x, B), x .+ s, 0.3, 1.0)...)
    end
    println("(iii) no lag, λ₀ = 0.3, f = x + γWx + a surface in the span: share with breakdown ≤ |λ₀|, and its median\n  γ     Wx not in X    Wx in X")
    B = hatbasis(P[:, 1], P[:, 2], 6); s = B * (B \ surf(P)); Wx = W * x
    for γ in (0.0, 1.0, 3.0)
        @printf("  %.1f   %.3f, %.2f    %.3f, %.2f\n", γ, nolag(hcat(x, B), x .+ γ .* Wx .+ s, 0.3, 1.0)..., nolag(hcat(x, Wx, B), x .+ γ .* Wx .+ s, 0.3, 1.0)...)
    end
end
length(ARGS) == 1 && ARGS[1] in ("A", "B", "C", "D", "E") || error("give the part: A, B, C, D or E")
ARGS[1] == "A" && println("Julia ", VERSION)
ARGS[1] == "E" ? partE() : rules(ARGS[1])
