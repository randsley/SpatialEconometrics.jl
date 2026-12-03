# The smoother as the pilot, with the class on a reference basis (THEORY.md, Lemma 14).
#
# Lemma 5 splits Wf = W·P_Z f + W·M f, with the projection P_Z. Any pilot S_p that reproduces
# the unpenalised functions does the same job: Wf = W·S_p f + W·M_p f, and M_p f = M_p·Z̃ψ̃₁
# by condition (R). Then, for the candidate smoother A_λ = M_λW + M_λD_λM_λ,
#
#     β(λ) = f′A_λf = ψ̃₁′ṽ_p + ψ̃₁′Q̃_pψ̃₁,
#     ṽ_p = (M_λZ̃)′W S_p f,   Q̃_p = (M_λZ̃)′W(M_pZ̃) + (M_λZ̃)′D_λ(M_λZ̃),
#
# so the pilot's shrinkage moves into the quadratic term, and the linear term is estimated by
# Υ̃_p y₀ = Ñ(M_λZ̃)′W S_p y₀ with no shrinkage gap. The plug-in q̂_p is Lemma 13's, with
# c̄_p·ℛ̃²·r̃_p², r̃_p = ‖M_pZ̃Ñ′‖_op.
#
# Design: n = 900 uniform on the triangle u + v ≤ 1 (as validation/mc_root_rho_pilot.jl),
# kNN-6 W, X = [x], B = tensor_pspline(u, v; k = 15) over the bounding box (rank-deficient
# [X, B], so the projection pilot does not run), the pilot at λ_p = 0.01, the reference
# tensor_pspline(u, v; k = 20) on the same box. Candidates λ ∈ {0.1, 1, 10}.
#
# Checks, with pass rules fixed before the first run (2026-12-03):
# C1. Decomposition: for 20 random ψ̃ (any size, so f₀ is large too) and each λ,
#     |β − (ψ̃₁′ṽ_p + ψ̃₁′Q̃_pψ̃₁)| ≤ 1e-8·(1 + |β|).
# C2. Range: ‖N0t′ṽ_p‖ ≤ 1e-8‖ṽ_p‖ and ‖Q̃_p N0t‖ ≤ 1e-8‖Q̃_p‖ (ṽ_p ∈ range(Π̃), Q̃_pψ̃₀ = 0).
# C3. Bound: |β| ≤ ℛ̃‖Ñṽ_p‖ + ℛ̃²χ̃_p, ℛ̃ = √(ψ̃′Π̃ψ̃), for every draw in C1.
# C4. The plug-in's mean: E q̂_p computed exactly (Lemma 13(b)–(c)) equals the Monte Carlo
#     mean over R = 4000 draws within 3 Monte Carlo standard errors, for 2 surfaces × 3 λ,
#     heteroskedastic errors; and E q̂_p ≥ ‖Ñṽ_p‖² − |Δ| with Lemma 13(d)'s Δ (exact).
# C5. Continuity to Lemma 5: on a full-rank design (the 15 × 15 hat basis on the square), as
#     λ_p ∈ {1e-2, 1e-4, 1e-6} falls, ṽ_p and Q̃_p approach Lemma 5's ṽ_λ and Q̃_λ (the
#     projection pilot): the relative difference falls with λ_p and is ≤ 1e-3 at λ_p = 1e-6.
# C4's surfaces are put in the reference class by a lightly penalised fit on Z̃, and ℛ̃ is that
# fit's √(ψ̃′Π̃ψ̃), so the lemma's assumption f ∈ F̃(ℛ̃) holds exactly.
#
# Run:    julia --project=. research/trace_cfe/tc_pilot_reference.jl
# Output: research/trace_cfe/tc_pilot_reference_output.txt
using SpatialEconometrics, LinearAlgebra, SparseArrays, Random, Statistics, Printf
const SE = SpatialEconometrics.RootRho

hat(x, k) = (t = range(0, 1, length = k); hcat([max.(0, 1 .- abs.(x .- t[j]) .* (k - 1)) for j in 1:k]...))
hatbasis(u, v, k) = (Hu = hat(u, k); Hv = hat(v, k); hcat([Hu[:, i] .* Hv[:, j] for i in 1:k for j in 1:k]...))
blk(kx, P) = (K = kx + size(P, 1); Πf = zeros(K, K); Πf[(kx + 1):K, (kx + 1):K] .= P; Πf)

function parts(Π)
    E = eigen(Symmetric(Π)); tol = 1e-10 * maximum(abs, E.values)
    keep = E.values .> tol
    return Diagonal(1 ./ sqrt.(E.values[keep])) * E.vectors[:, keep]', E.vectors[:, .!keep]
end
smoother(Z, Ω, λ) = (G = Symmetric(Z' * Z .+ λ .* Ω); H = cholesky(G) \ Matrix(Z'); S = Z * H; ((S .+ S') ./ 2, H))

out = IOBuffer()
say(a...) = (s = string(a...); println(s); println(out, s))
pass = Dict{String, Bool}()

# ── design A: the triangle ────────────────────────────────────────────────────────────────
rng = MersenneTwister(2026_12_03)
P = zeros(0, 2)
while size(P, 1) < 900
    q = rand(rng, 2); sum(q) <= 1 && (global P = vcat(P, q'))
end
n = size(P, 1); u, v = P[:, 1], P[:, 2]
W = Matrix(knn_weights(P, 6)); x = randn(rng, n)
ps = tensor_pspline(u, v; k = 15); pr = tensor_pspline(u, v; k = 20)
Z = hcat(x, ps.basis); Zt = hcat(x, pr.basis)
Ω = blk(1, ps.penalty); Πt = blk(1, pr.penalty)
Nt, N0t = parts(Πt)
say("design A: n = $n, Z $(size(Z)) rank $(rank(Z)), reference Z̃ $(size(Zt))")
Sp, Hp = smoother(Z, Ω, 0.01); Mp = I - Sp
MpZt = Zt .- Z * (Hp * Zt)
say(@sprintf("  ‖M_pZ̃ψ̃₀‖ check: max over null(Π̃) %.2e (R holds if ≈ 0)", maximum(abs, MpZt * N0t)))

λs = [0.1, 1.0, 10.0]
cands = map(λs) do λ
    S, _ = smoother(Z, Ω, λ); M = Matrix(I - S)
    A, d = SE._exact_diag_moment_d(M, W)
    MZt = M * Zt
    T = MZt' * W                                   # ṽ_p = T·S_p f
    Q = MZt' * W * MpZt .+ MZt' * (d .* MZt)
    Qs = (Q .+ Q') ./ 2
    χ = maximum(abs, eigvals(Symmetric(Nt * Qs * Nt')))
    (; λ, A, T, Q, χ, Υ = Nt * T * Sp)
end

# C1–C3
worst1 = 0.0; worst2 = 0.0; ok3 = true
for r in 1:20, c in cands
    ψ = randn(rng, size(Zt, 2)) .* (r <= 10 ? 1.0 : 50.0)
    f = Zt * ψ; ψ1 = ψ .- N0t * (N0t' * ψ)
    β = dot(f, c.A * f)
    vp = c.T * (Sp * f)
    rhs = dot(ψ1, vp) + dot(ψ1, c.Q * ψ1)
    global worst1 = max(worst1, abs(β - rhs) / (1 + abs(β)))
    global worst2 = max(worst2, norm(N0t' * vp) / max(norm(vp), eps()), norm(c.Q * N0t) / norm(c.Q))
    ℛ = sqrt(max(dot(ψ, Πt * ψ), 0.0))
    global ok3 &= abs(β) <= ℛ * norm(Nt * vp) + ℛ^2 * c.χ + 1e-8 * (1 + abs(β))
end
say(@sprintf("C1 decomposition: max relative error %.2e", worst1)); pass["C1"] = worst1 <= 1e-8
say(@sprintf("C2 range: max relative %.2e", worst2)); pass["C2"] = worst2 <= 1e-8
say("C3 bound holds in all 60 draws: $ok3"); pass["C3"] = ok3

# C4: the plug-in's mean, exact against Monte Carlo
m = vec(sum(abs2, Mp; dims = 1)); good = m .>= 0.01
σ2 = exp.(3 .* (u .+ v .- 1)); σ2 ./= mean(σ2)
rtp = opnorm(MpZt * Nt')
say(@sprintf("C4: r̃_p = %.3g, %d unit(s) outside 𝒪", rtp, count(!, good)))
ok4 = true
for (name, g) in [("smooth", (a, b) -> 1.0 .+ a .+ sin.(2π .* a) .* cos.(π .* b)),
                  ("rough", (a, b) -> 1.0 .+ 2 .* sin.(6π .* a) .* cos.(5π .* b))]
    ψf = (Zt' * Zt .+ 1e-6 .* Πt + 1e-10 * I) \ (Zt' * (g(u, v) .+ 0.5 .* x))
    f = Zt * ψf                                     # in the class, exactly
    ℛ = sqrt(dot(ψf, Πt * ψf))
    for c in cands
        cvec = vec(sum(abs2, c.Υ; dims = 1))
        cbar = maximum(cvec[good] ./ m[good])
        target = sum(abs2, Nt * (c.T * (Sp * f)))
        Mf = Mp * f
        Ecorr = sum(cvec[i] * (Mf[i]^2 + sum(abs2, Mp[i, :] .* sqrt.(σ2))) / m[i] for i in 1:n if good[i])
        Eq = sum(abs2, c.Υ * f) + dot(σ2, cvec) - Ecorr + cbar * ℛ^2 * rtp^2
        Δ = sum(cvec[i] * sum(Sp[i, j]^2 * (σ2[i] - σ2[j]) for j in 1:n if j != i) / m[i] for i in 1:n if good[i])
        R = 4000; qs = zeros(R)
        Threads.@threads for r in 1:R
            ε = sqrt.(σ2) .* randn(MersenneTwister(r), n)
            y0 = f .+ ε; e = Mp * y0
            s = [good[i] ? e[i]^2 / m[i] : 0.0 for i in 1:n]
            qs[r] = sum(abs2, c.Υ * y0) - dot(cvec, s) + cbar * ℛ^2 * rtp^2
        end
        z = (mean(qs) - Eq) / (std(qs) / sqrt(R))
        lower = Eq >= target - abs(Δ) - 1e-9 * abs(target)
        global ok4 &= abs(z) <= 3 && lower
        say(@sprintf("  %-6s λ = %5.1f  target %.4g  E q̂ %.4g  MC %.4g (z %+.2f)  |Δ| %.3g  E q̂ ≥ target − |Δ|: %s",
                     name, c.λ, target, Eq, mean(qs), z, abs(Δ), lower))
    end
end
pass["C4"] = ok4

# C5: S_p = P_Z on the square gives Lemma 5's terms
rng = MersenneTwister(5)
P2 = rand(rng, 900, 2); u2, v2 = P2[:, 1], P2[:, 2]; W2 = Matrix(knn_weights(P2, 6)); x2 = randn(rng, 900)
D2 = diff(diff(Matrix(1.0I, 15, 15), dims = 1), dims = 1)
Ωh = kron(D2' * D2, Matrix(1.0I, 15, 15)) + kron(Matrix(1.0I, 15, 15), D2' * D2)
Z2 = hcat(x2, hatbasis(u2, v2, 15)); Ω2 = blk(1, Ωh)
pr2 = tensor_pspline(u2, v2; k = 20); Zt2 = hcat(x2, pr2.basis)
Qz = Matrix(qr(Z2).Q)[:, 1:size(Z2, 2)]
PZ = Qz * Qz'
f2 = Zt2 * randn(rng, size(Zt2, 2))
S1, _ = smoother(Z2, Ω2, 1.0); M1 = Matrix(I - S1)
_, d1 = SE._exact_diag_moment_d(M1, W2)
MZt1 = M1 * Zt2
v5 = MZt1' * W2 * (PZ * f2)                                   # Lemma 5: (M_λZ̃)′W f_B
Q5 = MZt1' * W2 * ((I - PZ) * Zt2) .+ MZt1' * (d1 .* MZt1)
diffs = map([1e-2, 1e-4, 1e-6]) do λp
    Sq, Hq = smoother(Z2, Ω2, λp)
    vp = MZt1' * W2 * (Sq * f2)
    Qp = MZt1' * W2 * (Zt2 .- Z2 * (Hq * Zt2)) .+ MZt1' * (d1 .* MZt1)
    max(norm(v5 - vp) / norm(v5), norm(Q5 - Qp) / norm(Q5))
end
say("C5 continuity to Lemma 5 (λ = 1): relative difference at λ_p = 1e-2, 1e-4, 1e-6: ",
    join([@sprintf("%.2e", d) for d in diffs], ", "))
pass["C5"] = issorted(diffs; rev = true) && diffs[end] <= 1e-3

say("\nPASS: ", join(["$k $(pass[k] ? "yes" : "NO")" for k in sort(collect(keys(pass)))], ", "))
write(joinpath(@__DIR__, "tc_pilot_reference_output.txt"), take!(out))
