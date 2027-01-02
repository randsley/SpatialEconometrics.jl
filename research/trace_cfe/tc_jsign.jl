# The sign of J for the two-step moment (THEORY.md, Proposition 9): a check of the decomposition
#
#     J* = ‖MGf‖² − (MGf)′(MΔf) + 𝒯 + ℰ,   𝒯 = Σ_{i≠j} σᵢ² Gⱼᵢ(Gⱼᵢ + Gᵢⱼ),
#
# for C(ρ₀) = (G′ − Δ)M, with f ∈ span(B). J* is computed from its definition, 2[f′G′Cs f + tr(G′CsΣ)].
#
# Rules, fixed before the run:
#   (1) |ℰ| is at most the bound of Proposition 9 in every design;
#   (2) with W ≥ 0 and ρ₀ ≥ 0, 𝒯 ≥ σ̲²‖W‖_F² in every design;
#   (3) |ℰ|/n falls as K/n falls (n = 400, 900, 1600 at a fixed basis);
#   (4) in the hub designs of tc_sign.jl (part 1's search, same seed), J* ≥ 𝒯 + ℰ − ‖MΔf‖²/4 always.
# Reported without a rule: how often J* < 0 in the hub designs, against the first-step J.
#
# Run: julia --project=. research/trace_cfe/tc_jsign.jl > research/trace_cfe/tc_jsign_output.txt
include(joinpath(@__DIR__, "tc_lib.jl"))
using Printf
hat(x, k) = (t = range(0, 1, length = k); hcat([max.(0, 1 .- abs.(x .- t[j]) .* (k - 1)) for j in 1:k]...))
hatbasis(u, v, k) = (Hu = hat(u, k); Hv = hat(v, k); hcat([Hu[:, i] .* Hv[:, j] for i in 1:k for j in 1:k]...))

function parts(W, B, f, ρ0, σ2; first_step = false)
    n = size(W, 1); F = qr(B, ColumnNorm()); K = rank(B); Q = Matrix(F.Q)[:, 1:K]
    P = Q * Q'; M = I - P; h = diag(P); G = W / (I - ρ0 * W)
    Y = first_step ? W : G                                   # C = (Y′ − Δ)M
    Δ = vec(sum(Y .* M, dims = 1)) ./ (1 .- h)               # Diag(Y′M)Diag(M)⁻¹
    C = (Y' - Diagonal(Δ)) * M; Cs = (C + C') / 2
    J = 2 * (dot(G * f, Cs * f) + sum(vec(sum(G .* Cs, dims = 1)) .* σ2))
    G0 = G - Diagonal(diag(G)); 𝒯 = sum(vec(sum(G0 .* (G0 .+ G0'), dims = 1)) .* σ2)
    MGf = M * (G * f); MΔf = M * (Δ .* f)
    ℰ = J - (dot(MGf, MGf) - dot(MGf, MΔf) + 𝒯)
    cG = opnorm(G); hb = maximum(h); smax = maximum(σ2)
    bound = smax * cG^2 * (4 * sum(sqrt.(h)) / (1 - hb) + 2K * (1 + 1 / sqrt(1 - hb)))
    (; n, K, J, 𝒯, ℰ, bound, hb, s1 = dot(MGf, MGf), s2 = dot(MΔf, MΔf), floor = minimum(σ2) * sum(abs2, W))
end

println("Julia ", VERSION, "\n\nPart 1. kNN-6, hat basis 5 × 5 plus x, a = 1, variance ratio up to e⁶")
println("   n   ρ₀    K/n | J*/n   ‖MGf‖²/n  𝒯/n    σ̲²‖W‖²/n | ℰ/n     bound/n | ‖MΔf‖²/4n")
ok1 = ok2 = ok3 = true
for ρ0 in (0.0, 0.4, 0.8, -0.5)
    last = Inf
    for n in (400, 900, 1600)
        rng = MersenneTwister(1); P = rand(rng, n, 2); W = Matrix(knnW(P, 6)); x = randn(rng, n)
        B = hcat(hatbasis(P[:, 1], P[:, 2], 5), x)
        f = B * (B \ (sin.(2π .* P[:, 1]) .* cos.(π .* P[:, 2]))) .+ x
        σ2 = exp.(3 .* (P[:, 1] .+ P[:, 2] .- 1)); σ2 ./= mean(σ2)
        r = parts(W, B, f, ρ0, σ2)
        @printf("%5d %5.1f  %.3f | %.4f %.4f   %.4f   %.5f  | %+.4f %7.1f | %.5f\n", n, ρ0, r.K / n, r.J / n,
                r.s1 / n, r.𝒯 / n, r.floor / n, r.ℰ / n, r.bound / n, r.s2 / 4n)
        global ok1 &= abs(r.ℰ) <= r.bound
        ρ0 >= 0 && (global ok2 &= r.𝒯 >= r.floor)
        global ok3 &= abs(r.ℰ) / n < last; last = abs(r.ℰ) / n
    end
end

println("\nPart 2. The 3,000 hub designs of tc_sign.jl (n = 100, K = 3, unit variance)")
rng = MersenneTwister(11); n = 100; neg1 = 0; negR = 0; N = 0; ok4 = true; worst = (Inf, nothing); cond = 0; condneg = 0
for trial in 1:3000
    nh = rand(rng, 3:7); tg = [rand(rng, setdiff(1:n, h)) for h in 1:nh]
    mult = rand(rng, 1:7); ω = round(rand(rng) * 3 + 0.2, digits = 2)
    coef = round.(randn(rng, 3) .* 3, digits = 1); ρ0 = rand(rng, (0.6, 0.9, -0.6, -0.9))
    W = zeros(n, n); for h in 1:nh; W[h, tg[h]] = 1; end; for i in nh+1:n; W[i, mod1(mult * i, nh)] = 1; end
    x = sin.(ω .* (1:n)); Z = hcat(ones(n), x, x .^ 2); rank(Z) == 3 || continue
    f = Z * coef; global N += 1
    a = parts(W, Z, f, ρ0, ones(n); first_step = true); b = parts(W, Z, f, ρ0, ones(n))
    global neg1 += a.J < 0; global negR += b.J < 0
    global ok1 &= abs(b.ℰ) <= b.bound; ρ0 >= 0 && (global ok2 &= b.𝒯 >= b.floor)
    global ok4 &= b.J >= b.𝒯 + b.ℰ - b.s2 / 4 - 1e-8 * abs(b.J)
    if b.𝒯 + b.ℰ > b.s2 / 4; global cond += 1; global condneg += b.J < 0; end
    b.J / n < worst[1] && (global worst = (b.J / n, (; nh, ρ0, s1 = b.s1 / n, s2 = b.s2 / 4n, T = b.𝒯 / n, E = b.ℰ / n)))
end
println("designs: $N;  J < 0: first step $neg1, two-step $negR")
println("designs with 𝒯 + ℰ > ‖MΔf‖²/4: $cond, of which J* < 0: $condneg")
println("smallest two-step J*/n: ", round(worst[1], digits = 3), "  ", worst[2])
println("\nRules: (1) $(ok1 ? "pass" : "FAIL")  (2) $(ok2 ? "pass" : "FAIL")  (3) $(ok3 ? "pass" : "FAIL")  (4) $(ok4 ? "pass" : "FAIL")")
