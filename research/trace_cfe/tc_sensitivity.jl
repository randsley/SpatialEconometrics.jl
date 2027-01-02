# A lag or correlated errors: the test-inversion set when the errors may follow a spatial autoregression
# of stated strength (THEORY.md, Proposition 10).
#
# u = (I − λ₀W_e)⁻¹ε. For a trial λ, η(ρ, λ) = (I − λW_e)(I − ρW)y, and the zero-diagonal moment and its
# HC2 V̂ are taken at η, with a basis that holds (I − λW_e)f. CS(λ) is the set of ρ not rejected at λ, and
# CS(Λ) its union over a grid of λ in Λ = [0, L] (step 0.1). Two bases:
#   fixed:    [B, W_eB], about 2K columns, the same moment matrix at every λ;
#   filtered: (I − λW_e)B, K columns, one moment matrix for each λ.
# The moment is the one-step exact-diagonal A = MW + MDM, as in tc_ar.jl. It does not depend on ρ or λ.
#
# Design: n = 600, kNN-6, hat basis 6 × 6 plus x, f in span(B), variances with ratio up to e³, R = 500 (MC se 0.010).
#
# Rules, fixed before the run:
#   (1) at the true λ, CS(λ₀) covers ρ₀ in at least 0.92 of draws in every correctly specified cell, for both bases;
#   (2) CS(Λ) covers in at least 0.92 when λ₀ ∈ Λ, including λ₀ = 0.35, which is between grid points;
#   (3) with W_e = W and the fixed basis, the statistic is symmetric in (ρ, λ) to rounding (Proposition 10(c)).
# Reported without a rule: the misspecified cells (moving-average errors; errors on kNN-15 filtered with
# kNN-6), and the breakdown value λ*, the smallest λ on the grid at which ρ = 0 is not rejected.
#
# Run: julia --project=. research/trace_cfe/tc_sensitivity.jl > research/trace_cfe/tc_sensitivity_output.txt
include(joinpath(@__DIR__, "tc_lib.jl"))
using Printf
hat(x, k) = (t = range(0, 1, length = k); hcat([max.(0, 1 .- abs.(x .- t[j]) .* (k - 1)) for j in 1:k]...))
hatbasis(u, v, k) = (Hu = hat(u, k); Hv = hat(v, k); hcat([Hu[:, i] .* Hv[:, j] for i in 1:k for j in 1:k]...))

function moment(B, W)
    F = qr(B, ColumnNorm()); K = count(>(1e-9 * abs(F.R[1, 1])), abs.(diag(F.R))); Q = Matrix(F.Q)[:, 1:K]
    M = I - Q * Q'; MW = M * W; d = (M .* M) \ (-diag(MW)); A = MW + M * Diagonal(d) * M; As = (A + A') / 2
    H = (A + A') * Q * Q'
    (; K, M, As, As2 = As .^ 2, H, H2 = H .^ 2, m = diag(M), lev = 1 - minimum(diag(M)))
end
"The standardised moment g/√V̂ for each column of η; NaN (never accepted) where V̂ ≤ 0."
function tstat(o, η)
    s = (o.M * η) .^ 2 ./ o.m; b = o.H * η
    V = vec(sum(s .* (2 .* (o.As2 * s) .+ b .^ 2 .- o.H2 * s), dims = 1))
    vec(sum(η .* (o.As * η), dims = 1)) ./ sqrt.(ifelse.(V .> 0, V, NaN))
end

const n = 600; const R = 500; const LAM = 0.0:0.1:0.7
rng = MersenneTwister(20270102); P = rand(rng, n, 2); W = Matrix(knnW(P, 6)); W15 = Matrix(knnW(P, 15)); x = randn(rng, n)
B = hcat(hatbasis(P[:, 1], P[:, 2], 6), x)
f = B * (B \ (sin.(2π .* P[:, 1]) .* cos.(π .* P[:, 2]))) .+ x
σ2 = exp.(1.5 .* (P[:, 1] .+ P[:, 2] .- 1)); σ2 ./= mean(σ2)

plain = moment(B, W)
fixed = Dict(:W6 => moment(hcat(B, W * B), W), :W15 => moment(hcat(B, W15 * B), W))
We = Dict(:W6 => W, :W15 => W15)
filt = Dict((e, l) => moment(B .- l .* (We[e] * B), W) for e in (:W6, :W15) for l in LAM)
println("Julia ", VERSION)
@printf("n = %d, K = %d (fixed basis %d), largest leverage %.2f (fixed %.2f)\n", n, plain.K, fixed[:W6].K, plain.lev, fixed[:W6].lev)

draw(law) = sqrt.(σ2) .* (law === :normal ? randn(rng, n, R) : (sum(abs2, randn(rng, n, R, 3), dims = 3)[:, :, 1] .- 3) ./ sqrt(6))
acc(t) = abs.(t) .<= 1.96
filter_(e, l, Y) = Y .- l .* (We[e] * Y)
ok1 = ok2 = true
println("\ncell: ρ₀, error process, law; filter | λ = 0 covers | at λ₀: fixed, filtered | CS([0, L]) covers, fixed then filtered (L = .3 .5 .7) | CS([0, L]) holds ρ = 0, same order | median λ*")
function cell(name, ρ0, U, law, e, λ0; spec = true)
    Y = (I - ρ0 * W) \ (f .+ U)
    η0 = Y .- ρ0 .* (W * Y)                                  # (I − ρ₀W)y
    naive = mean(acc(tstat(plain, η0)))
    t0 = λ0 === nothing ? (NaN, NaN) :
         (mean(acc(tstat(fixed[e], filter_(e, λ0, η0)))), mean(acc(tstat(moment(B .- λ0 .* (We[e] * B), W), filter_(e, λ0, η0)))))
    res = map((:fixed, :filt)) do b
        o(l) = b === :fixed ? fixed[e] : filt[(e, l)]
        a = reduce(hcat, [acc(tstat(o(l), filter_(e, l, η0))) for l in LAM])
        z = reduce(hcat, [acc(tstat(o(l), filter_(e, l, Y))) for l in LAM])
        u(m, L) = mean(any(m[:, LAM .<= L + 1e-9], dims = 2))
        bd = [(i = findfirst(z[r, :]); i === nothing ? Inf : LAM[i]) for r in 1:R]
        ([u(a, L) for L in (0.3, 0.5, 0.7)], [u(z, L) for L in (0.3, 0.5, 0.7)], median(bd))
    end
    if spec
        global ok1 &= minimum(t0) >= 0.92
        for r in res, (j, L) in enumerate((0.3, 0.5, 0.7)); λ0 <= L && (global ok2 &= r[1][j] >= 0.92); end
    end
    c(v) = join((@sprintf("%.3f", z) for z in v), " ")
    @printf("%-34s| %.3f | %.3f %.3f | %s ; %s | %s ; %s | %.1f %.1f\n", name, naive, t0..., c(res[1][1]), c(res[2][1]), c(res[1][2]), c(res[2][2]), res[1][3], res[2][3])
end
sar(M, λ, E) = (I - λ * M) \ E
for law in (:normal, :chisq), (ρ0, λ0) in ((0.0, 0.0), (0.0, 0.2), (0.0, 0.35), (0.0, 0.5), (0.4, 0.0), (0.4, 0.3))
    cell("$ρ0, SAR $λ0, $law; W", ρ0, sar(W, λ0, draw(law)), law, :W6, λ0)
end
cell("0.0, SAR 0.5 on kNN-15; kNN-15", 0.0, sar(W15, 0.5, draw(:normal)), :normal, :W15, 0.5)
cell("0.4, SAR 0.5 on kNN-15; kNN-15", 0.4, sar(W15, 0.5, draw(:normal)), :normal, :W15, 0.5)
println("Misspecified:")
cell("0.0, SAR 0.5 on kNN-15; W", 0.0, sar(W15, 0.5, draw(:normal)), :normal, :W6, nothing; spec = false)
E1 = draw(:normal); cell("0.0, MA 0.5; W", 0.0, E1 .+ 0.5 .* (W * E1), :normal, :W6, nothing; spec = false)
E1 = draw(:normal); cell("0.4, MA 0.5; W", 0.4, E1 .+ 0.5 .* (W * E1), :normal, :W6, nothing; spec = false)

Y = (I - 0.4 * W) \ (f .+ draw(:normal)); dmax = 0.0
for (r, l) in ((0.0, 0.3), (0.4, 0.1), (-0.5, 0.6), (0.7, 0.2))
    s(r, l) = (E = Y .- r .* (W * Y); tstat(fixed[:W6], E .- l .* (W * E)))
    global dmax = max(dmax, maximum(abs.(s(r, l) .- s(l, r))))
end
println("\nlargest |t(ρ, λ) − t(λ, ρ)|, fixed basis: ", @sprintf("%.1e", dmax))
println("Rules: (1) $(ok1 ? "pass" : "FAIL")  (2) $(ok2 ? "pass" : "FAIL")  (3) $(dmax < 1e-8 ? "pass" : "FAIL")")
