# The joint test when a neighbour's covariate may have a direct effect of stated size (THEORY.md, Proposition 12),
# on the real Dutch map with simulated outcomes.
#
# y = ρ₀Wy + β(x + c₀Wx) + [B_o, WB_o]ψ_o + s + u, u = (I − λ₀W)⁻¹ε. x = share under 15; B_o = the other four covariates,
# whose lags have free coefficients. At a trial (ρ, λ, c): B_{λ,c} = [(I − λW)(x + cWx), (I − λW)B_o, (I − λW)WB_o, B_s, WB_s],
# 𝒵 = Wx, and 𝒥 as in Proposition 11, against χ²(2). JS(c̄) is the union over λ = −0.4:0.1:0.9 and c = 0:0.1:c̄.
# The breakdown value c* is the smallest c̄ on the grid at which ρ = 0 enters the set.
#
# B_s is tc_surface.jl's choice for this map. The outcomes are calibrated, as in the earlier placebos: at each (ρ₀, c₀)
# the coefficients come from regressing (I − ρ₀W)y on the model's own columns, y = log mean income 2021, and
# εᵢ = σᵢ × noise with σᵢ = |eᵢ|/√(1 − hᵢᵢ), eᵢ its residual (floored at the 5th percentile). This reads y for
# nuisance parameters; no statistic about ρ is computed from the real y. R = 400, MC se 0.011 at 0.95.
#
# Rules, fixed before the run:
#   (1) at the true (ρ₀, λ₀, c₀) the test accepts in at least 0.917 of draws (0.95 less 3 MC se) in every cell but "rough";
#   (2) JS(c̄) covers ρ₀ in at least 0.917 when c₀ ≤ c̄, in the same cells;
#   (3) GO for the real data only if JS(0.1) leaves out 0 in at least 0.80 of draws at ρ₀ = 0.34 (root_rho's estimate
#       on these data), λ₀ = 0, c₀ = 0. Otherwise no plan is written and the real outcome is not tested.
# Reported without a rule: c₀ above c̄, other ρ₀, and "rough": the surface from a k = 24 basis, outside span(B_s).
#
# Data credit: Bron: Centraal Bureau voor de Statistiek (CBS), Kerncijfers wijken en buurten 2021 (StatLine
# 85039NED) and Wijk- en Buurtkaart 2021 versie 3, CC BY 4.0.
#
# Run: julia --project=. research/trace_cfe/tc_exclusion.jl > research/trace_cfe/tc_exclusion_output.txt
include(joinpath(@__DIR__, "tc_surface.jl"))
using Random
const D = load_map("nl"); const W = D.W; const n = length(D.u); const R = 400; const CRIT = 5.991465
const LAM = -0.4:0.1:0.9; const CC = 0.0:0.1:0.6
const sf = choose_surface(D); const Bs = sf.S; const WBs = W * Bs
const x = D.X[:, 5]; const Wx = W * x; const W2x = W * Wx
const Bo = hcat(D.X[:, 1:4], W * D.X[:, 1:4]); const WBo = W * Bo; const Wsym = (W + W') / 2
y = log.(parse.(Float64, D.d["income"]))
println("Julia ", VERSION, "; n = $n; surface k = $(sf.k), τ = $(sf.τ), $(size(Bs, 2)) columns; R = $R")

function cg(A, b; tol = 1e-12)                               # (M∘M)d = b, diagonally dominant when h < 1/2
    z = zero(b); r = copy(b); p = copy(r); rr = dot(r, r); r0 = rr
    for _ in 1:200
        rr <= tol^2 * r0 && return z
        Ap = A * p; a = rr / dot(p, Ap); z .+= a .* p; r .-= a .* Ap; q = dot(r, r); p .= r .+ (q / rr) .* p; rr = q
    end
    error("the diagonal correction did not converge")
end
function setup(l, c)
    Q = basisQ(hcat((x .+ c .* Wx) .- l .* (Wx .+ c .* W2x), Bo .- l .* WBo, Bs, WBs)); m = 1 .- lev(Q)
    M2 = -Q * Q'; M2[diagind(M2)] .+= 1; M2 .= M2 .^ 2
    U = Wsym * Q; V = U .- 0.5 .* Q * (Q' * U)               # M W_s M = W_s − QV′ − VQ′
    d = cg(Symmetric(M2), 2 .* vec(sum(Q .* V, dims = 2)))
    T = Wsym + spdiagm(d); U = T * Q; V = U .- 0.5 .* Q * (Q' * U)
    A = Q * V'; A .= .-(A .+ A'); A .+= T
    maximum(abs, diag(A)) < 1e-9 || error("the diagonal is not zero")
    M2 .= A .^ 2
    (; Q, m, T, Om = M2, Z = Wx .- Q * (Q' * Wx), hmax = 1 - minimum(m), dmax = maximum(abs, d))
end
function accept(o, η)                                        # the quadratic's variance is formed only where it can matter
    û = η .- o.Q * (o.Q' * η); s = û .^ 2 ./ o.m
    w = vec(o.Z' * η) .^ 2 ./ (s' * (o.Z .^ 2)); a = falses(length(w)); i = findall(<=(CRIT), w); isempty(i) && return a
    q = vec(sum(û[:, i] .* (o.T * û[:, i]), dims = 1)); Vq = 2 .* vec(sum(s[:, i] .* (o.Om * s[:, i]), dims = 1))
    a[i] .= w[i] .+ q .^ 2 ./ Vq .<= CRIT
    a
end
filt(l, Y) = Y .- l .* (W * Y)

rng = MersenneTwister(20270104)
const S24 = merged_basis(D.u, D.v; k = 24, τ = 5)
function calibrated(ρ0, λ0, c0, law, rough)
    xc = x .+ c0 .* Wx; B = hcat(xc, Bo, rough ? S24 : hcat(Bs, WBs)); z = y .- ρ0 .* (W * y); Q = basisQ(B)
    f = Q * (Q' * z); e = abs.(z .- f) ./ sqrt.(max.(1 .- lev(Q), 0.05)); σ = max.(e, quantile(e, 0.05))
    Qr = basisQ(B[:, 2:end]); r1 = sum(abs2, z .- f); r0 = sum(abs2, z .- Qr * (Qr' * z))
    E = σ .* (law === :normal ? randn(rng, n, R) : (sum(abs2, randn(rng, n, R, 3), dims = 3)[:, :, 1] .- 3) ./ sqrt(6))
    ((I - ρ0 * W) \ (f .+ (I - λ0 * W) \ E), 1 - r1 / r0)
end
cells = [(0.0, 0.0, 0.0, :normal, false), (0.0, 0.5, 0.0, :normal, false), (0.0, 0.5, 0.2, :normal, false), (0.0, 0.5, 0.0, :chisq, false),
         (0.34, 0.0, 0.0, :normal, false), (0.34, 0.3, 0.0, :normal, false), (0.34, 0.0, 0.2, :normal, false), (0.34, 0.0, 0.0, :chisq, false),
         (0.6, 0.0, 0.0, :normal, false), (0.0, 0.5, 0.0, :normal, true), (0.34, 0.0, 0.0, :normal, true)]
data = [calibrated(c...) for c in cells]
const NEVER = 99.0
firstc = Dict((i, t) => fill(NEVER, R) for i in eachindex(cells), t in (:true, :zero))
hmax = 0.0; dmax = 0.0
for c in CC
    for l in LAM
        o = setup(l, c); global hmax = max(hmax, o.hmax); global dmax = max(dmax, o.dmax)
        for (i, cell) in enumerate(cells), (t, ρ) in ((:true, cell[1]), (:zero, 0.0))
            t === :zero && cell[1] == 0 && continue
            fc = firstc[(i, t)]; todo = findall(==(NEVER), fc); isempty(todo) && continue
            a = accept(o, filt(l, filt(ρ, data[i][1][:, todo]))); fc[todo[a]] .= c
        end
    end
end
for i in eachindex(cells); cells[i][1] == 0 && (firstc[(i, :zero)] = firstc[(i, :true)]); end
@printf("largest leverage %.3f and largest |d⁰ᵢ| %.3f over all (λ, c)\n\n", hmax, dmax)
ok1 = ok2 = true; CB = (0.0, 0.1, 0.2, 0.3, 0.4, 0.6)
println("ρ₀, λ₀, c₀, law            | partial R² of x | at the truth | JS(c̄) covers ρ₀, c̄ = ", join(CB, " "), " | JS(c̄) leaves out 0, same c̄")
for (i, (ρ0, λ0, c0, law, rough)) in enumerate(cells)
    at = mean(accept(setup(λ0, c0), filt(λ0, filt(ρ0, data[i][1])))); sh(t, c) = mean(firstc[(i, t)] .<= c + 1e-9)
    cov = [sh(:true, c) for c in CB]; out = [1 - sh(:zero, c) for c in CB]
    if !rough
        global ok1 &= at >= 0.917; global ok2 &= all(cov[j] >= 0.917 for j in eachindex(CB) if CB[j] >= c0 - 1e-9)
    end
    @printf("%-27s| %.3f | %.3f | %s | %s\n", "$ρ0, $λ0, $c0, $law" * (rough ? ", rough" : ""), data[i][2], at,
            join((@sprintf("%.3f", v) for v in cov), " "), join((@sprintf("%.3f", v) for v in out), " "))
end
go = 1 - mean(firstc[(5, :zero)] .<= 0.1 + 1e-9)
println("\nRules: (1) $(ok1 ? "pass" : "FAIL")  (2) $(ok2 ? "pass" : "FAIL")  (3) $(@sprintf("%.3f", go)) against 0.80: $(go >= 0.8 ? "GO" : "NO GO")")
