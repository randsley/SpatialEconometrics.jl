# The smoother pilot over a grid of λ_p: the bound at the shortest pilot (THEORY.md, Corollary 7‴).
#
# Proposition 7″ (and 7‴ with a reference basis) proves, for each fixed λ_p, that the scaled bound
# t̂_p = b̂_p/√V tends to a deterministic t̄⁺_p ≥ t̄ − o(1), t̄ = |β|/√V the true scaled bias. Over a
# fixed finite grid 𝒫, min_p t̂_p then tends to min_p t̄⁺_p ≥ t̄ − o(1): choosing λ_p by the bound
# needs no Bonferroni, as λ_p changes only the estimate of the bias bound, not the estimator. In a
# finite sample the minimum of noisy upward estimates is pulled down. This script measures by how
# much, at the true ρ₀ and the true V, so that only the bias bound's estimation is at work.
#
# Design: n = 900 uniform on the triangle u + v ≤ 1 (as tc_pilot_reference.jl), kNN-6 W, X = [x],
# B = tensor_pspline(u, v; k = 15) over the box ([X, B] rank-deficient), ρ₀ = 0.4, normal errors
# with variances exp(3(u + v − 1)) scaled to mean 1. Pilot grid 𝒫 = {1e-3, 1e-2, 1e-1, 1}; a pilot
# with some Sᵢᵢ > 0.99 is dropped from 𝒫, as root_rho drops it (a design-only rule, and dropping a
# member can only raise the minimum). Candidates λ ∈ {0.1, 1, 10}.
# Surfaces f = Zψ (Lemma 13) or Z̃ψ̃ (Lemma 14, reference tensor_pspline(k = 20)), ψ a lightly
# penalised fit (weight 1e-2) of 0.5x + a·sin(2πu)cos(πv), so f is in the class exactly, with ℛ its
# own √(ψ′Πψ); a ∈ {1, 4}; the bound is formed at ℛ and at 4ℛ.
# R = 2000 draws per surface; each pilot's root ρ̂_p is estimated in each draw (a draw with no
# admissible root for a pilot drops that pilot for that draw).
#
# For each draw and pilot: t̂_p = b̂_p/√V, V = Var(y₀′A_λy₀) exactly (normal errors). The implied
# coverage of the bias-aware interval at the true V is E[Φ(c − t̄) − Φ(−c − t̄)], c = cv(t̂) at
# α = 0.05: it isolates the bound's estimation.
#
# Checks, with pass rules fixed before the first run (2026-12-03):
# C1. (exact) For each pilot, cell and λ: |β| ≤ ℛ(q⁺_p + |Δ_p|)^{1/2} + ℛ²(χ + ω), q⁺_p = E q̂_p at ρ₀
#     (Lemmas 13(a),(d) and 14(c),(d)). Must hold everywhere: it is the theorem.
# C2. The implied coverage with t̂_min = min_p t̂_p is at least 0.94 in every cell (24 cells:
#     2 classes × 2 a × 2 ℛ multiples × 3 λ).
# Reported, not criteria: each single pilot's implied coverage; the pull, E t̂_min against
# min_p E t̂_p in units of sd(t̂_min); the mean cv(t̂_min)/cv(t̂ at λ_p = 0.01), a length ratio; how
# often each λ_p is the minimiser.
#
# Run:    julia -t 14 --project=. research/trace_cfe/tc_pilot_grid.jl
# Output: research/trace_cfe/tc_pilot_grid_output.txt
using SpatialEconometrics, LinearAlgebra, SparseArrays, Random, Statistics, Printf
const SE = SpatialEconometrics.RootRho
BLAS.set_num_threads(1)

blk(kx, P) = (K = kx + size(P, 1); Πf = zeros(K, K); Πf[(kx + 1):K, (kx + 1):K] .= P; Πf)
function parts(Π)
    E = eigen(Symmetric(Π)); tol = 1e-10 * maximum(abs, E.values)
    keep = E.values .> tol
    return Diagonal(1 ./ sqrt.(E.values[keep])) * E.vectors[:, keep]', E.vectors[:, .!keep]
end
smoother(Z, Ω, λ) = (G = Symmetric(Z' * Z .+ λ .* Ω); H = cholesky(G) \ Matrix(Z'); S = Z * H; ((S .+ S') ./ 2, H))
quadabc(A, y, Wy) = (dot(Wy, A * Wy), dot(y, A * Wy) + dot(Wy, A * y), dot(y, A * y))
function root(A, y, Wy)
    a, b, c = quadabc(A, y, Wy)
    SE._sign_rule_root(a, b, c, (-0.99, 0.99))
end
Φ(x) = SE._normcdf(x)

out = IOBuffer()
say(a...) = (s = string(a...); println(s); println(out, s); flush(stdout))
const PGRID = [1e-3, 1e-2, 1e-1, 1.0]
const ΛS = [0.1, 1.0, 10.0]
const α = 0.05

rng = MersenneTwister(2026_12_03)
P = zeros(0, 2)
while size(P, 1) < 900
    q = rand(rng, 2); sum(q) <= 1 && (global P = vcat(P, q'))
end
n = size(P, 1); u, v = P[:, 1], P[:, 2]
W = Matrix(knn_weights(P, 6)); x = randn(rng, n)
Fac = lu(sparse(I - 0.4 * W))
σ2 = exp.(3 .* (u .+ v .- 1)); σ2 ./= mean(σ2)
ps = tensor_pspline(u, v; k = 15); pr = tensor_pspline(u, v; k = 20)
Z = hcat(x, ps.basis); Zt = hcat(x, pr.basis)
Ω = blk(1, ps.penalty); Πt = blk(1, pr.penalty)
N, _ = parts(Ω); Nt, _ = parts(Πt)
say("Julia $VERSION; n = $n, Z $(size(Z)) rank $(rank(Z)), reference Z̃ $(size(Zt)); $(Threads.nthreads()) threads")

# The pilots: those with every Sᵢᵢ ≤ 0.99.
pilots = []
for λp in PGRID
    Sp, Hp = smoother(Z, Ω, λp)
    maxS = maximum(diag(Sp))
    if maxS > 0.99
        say(@sprintf("  pilot λ_p = %g dropped: max Sᵢᵢ = %.4f", λp, maxS)); continue
    end
    Mp = Matrix(I - Sp)
    m = vec(sum(abs2, Mp; dims = 1)); good = m .>= 0.01
    Ap, _ = SE._exact_diag_moment_d(Mp, W)
    MpZN = Mp * Z * N'                        # Lemma 13: r_p = ‖M_pZN′‖
    MpZt = Zt .- Z * (Hp * Zt)                # Lemma 14
    push!(pilots, (; λp, Sp, Mp, m, good, Ap, MpZN, MpZt, rp = opnorm(MpZN), rtp = opnorm(MpZt * Nt')))
    say(@sprintf("  pilot λ_p = %g: max Sᵢᵢ %.4f, %d unit(s) outside 𝒪, r_p %.3g, r̃_p %.3g",
                 λp, maxS, count(!, good), opnorm(MpZN), opnorm(MpZt * Nt')))
end
np = length(pilots); i01 = findfirst(p -> p.λp == 1e-2, pilots)

# Per candidate λ: A_λ, and per (class, pilot): Υ, c, c̄, the ℛ-free quadratic constant.
cands = map(ΛS) do λ
    S, _ = smoother(Z, Ω, λ); M = Matrix(I - S)
    A, d = SE._exact_diag_moment_d(M, W)
    As = (A .+ A') ./ 2
    MZ = M * Z; MZt = M * Zt
    T13 = MZ' * W; T14 = MZt' * W
    χ13 = maximum(abs, eigvals(Symmetric(N * (MZ' * (d .* MZ)) * N')))
    per = map(pilots) do p
        Υ13 = N * T13 * p.Sp; Υ14 = Nt * T14 * p.Sp
        c13 = vec(sum(abs2, Υ13; dims = 1)); c14 = vec(sum(abs2, Υ14; dims = 1))
        ω = opnorm(N * (T13 * p.MpZN))
        Q14 = MZt' * W * p.MpZt .+ MZt' * (d .* MZt)
        χ14 = maximum(abs, eigvals(Symmetric(Nt * ((Q14 .+ Q14') ./ 2) * Nt')))
        cb13 = maximum(c13[p.good] ./ p.m[p.good]); cb14 = maximum(c14[p.good] ./ p.m[p.good])
        (; L13 = (; Υ = Υ13, c = c13, cbar = cb13, quad = χ13 + ω, r = p.rp),
           L14 = (; Υ = Υ14, c = c14, cbar = cb14, quad = χ14, r = p.rtp))
    end
    (; λ, A, As, per)
end

# q⁺ = E q̂_p at ρ₀ (Lemma 13(b)–(c)) and Δ (Lemma 13(d)).
function eq_delta(L, p, f, ℛ)
    Mf = p.Mp * f
    Ecorr = sum(L.c[i] * (Mf[i]^2 + sum(abs2, p.Mp[:, i] .* sqrt.(σ2))) / p.m[i] for i in 1:n if p.good[i])
    Eq = sum(abs2, L.Υ * f) + dot(σ2, L.c) - Ecorr + L.cbar * ℛ^2 * L.r^2
    Δ = sum(L.c[i] * sum(p.Sp[i, j]^2 * (σ2[i] - σ2[j]) for j in 1:n if j != i) / p.m[i] for i in 1:n if p.good[i])
    return Eq, Δ
end

ok1 = true; ok2 = true
R = length(ARGS) > 0 ? parse(Int, ARGS[1]) : 2000
for cls in (:L13, :L14), amp in (1.0, 4.0)
    Zc, Πc = cls === :L13 ? (Z, Ω) : (Zt, Πt)
    g = 0.5 .* x .+ amp .* sin.(2π .* u) .* cos.(π .* v)
    ψ = (Zc' * Zc .+ 1e-2 .* Πc + 1e-10 * I) \ (Zc' * g)
    f = Zc * ψ; ℛ0 = sqrt(dot(ψ, Πc * ψ))
    say(@sprintf("\n%s (%s), a = %g: ℛ = %.3f, ‖f − g‖/‖g‖ = %.3f", cls,
                 cls === :L13 ? "class on Z" : "class on the reference Z̃", amp, ℛ0, norm(f - g) / norm(g)))
    # Draws: each pilot's ρ̂_p, y₀(ρ̂_p) and the HC2 plug-in.
    draws = Vector{Any}(undef, R)
    Threads.@threads for r in 1:R
        ε = sqrt.(σ2) .* randn(MersenneTwister(1000r + round(Int, amp) + (cls === :L13 ? 0 : 500_000)), n)
        y = Fac \ (f .+ ε); Wy = W * y
        draws[r] = map(pilots) do p
            ρp = root(p.Ap, y, Wy)
            ρp === nothing && return nothing
            y0 = y .- ρp .* Wy; e = p.Mp * y0
            (; y0, s = [p.good[i] ? e[i]^2 / p.m[i] : 0.0 for i in 1:n])
        end
    end
    nmiss = [count(d -> d[j] === nothing, draws) for j in 1:np]
    any(>(0), nmiss) && say("  draws with no pilot root, per λ_p: ", nmiss)
    for c in cands, mult in (1.0, 4.0)
        ℛ = mult * ℛ0
        β = dot(f, c.A * f)
        V = 2 * sum(abs2, sqrt.(σ2) .* c.As .* sqrt.(σ2)') + 4 * dot(c.As * f, σ2 .* (c.As * f))
        tbar = abs(β) / sqrt(V)
        # C1
        for (j, p) in enumerate(pilots)
            L = getfield(c.per[j], cls)
            Eq, Δ = eq_delta(L, p, f, ℛ)
            bnd = ℛ * sqrt(max(Eq + abs(Δ), 0.0)) + ℛ^2 * L.quad
            global ok1 &= abs(β) <= bnd * (1 + 1e-10)
        end
        t = fill(Inf, R, np)
        for r in 1:R, (j, p) in enumerate(pilots)
            d = draws[r][j]; d === nothing && continue
            L = getfield(c.per[j], cls)
            q̂ = sum(abs2, L.Υ * d.y0) - dot(L.c, d.s) + L.cbar * ℛ^2 * L.r^2
            t[r, j] = (ℛ * sqrt(max(q̂, 0.0)) + ℛ^2 * L.quad) / sqrt(V)
        end
        tmin = vec(minimum(t; dims = 2))
        icov(tv) = mean(isfinite(ti) ? (cv = SE._cv_bias(ti, α); Φ(cv - tbar) - Φ(-cv - tbar)) : NaN for ti in tv)
        cmin = icov(tmin); csingle = [icov(t[:, j]) for j in 1:np]
        global ok2 &= cmin >= 0.94
        pull = (minimum(mean(t[isfinite.(t[:, j]), j]) for j in 1:np) - mean(tmin)) / std(tmin)
        lr = i01 === nothing ? NaN :
             mean(SE._cv_bias(tmin[r], α) / SE._cv_bias(t[r, i01], α) for r in 1:R if isfinite(t[r, i01]))
        picks = [count(r -> argmin(t[r, :]) == j, 1:R) for j in 1:np]
        say(@sprintf("  λ = %4.1f, %gℛ: t̄ %.3f | implied coverage: min %.4f, single %s | pull %.2f sd | cv ratio to λ_p 0.01: %.3f | picks %s",
                     c.λ, mult, tbar, cmin, join([@sprintf("%.4f", s) for s in csingle], "/"), pull, lr, string(picks)))
    end
end
say("\nλ_p order in 'single' and 'picks': ", join([string(p.λp) for p in pilots], ", "))
say("C1 (the bound at each pilot's limit covers |β|, all cells): ", ok1 ? "PASS" : "FAIL")
say("C2 (implied coverage of the shortest pilot ≥ 0.94, all 24 cells): ", ok2 ? "PASS" : "FAIL")
write(joinpath(@__DIR__, "tc_pilot_grid_output.txt"), take!(out))
