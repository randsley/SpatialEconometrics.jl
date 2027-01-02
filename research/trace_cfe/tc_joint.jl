# A lag or correlated errors, without stating the size of the error correlation: the joint test of the
# two-sided quadratic moment and the linear moments in the covariates' lags (THEORY.md, Proposition 11).
#
# y = ρ₀Wy + xβ + s + u, u = (I − λ₀W)⁻¹ε, β = 1. At a trial (ρ, λ), η = (I − λW)(I − ρW)y.
# Basis B_λ = [(I − λW)x, S, WS]; M_λ its residual maker.
#   quadratic: η′A⁰η, A⁰ = M_λ(W + D)M_λ with D diagonal so that diag A⁰ = 0;
#   linear:    (M_λ𝒵)′η, 𝒵 = Wx (ℓ = 1) or [Wx, W²x] (ℓ = 2).
# The joint statistic is the sum of the squared t of the first and the Wald form of the second, both with
# sᵢ = ûᵢ²/Mᵢᵢ. Its critical value is χ²(1 + ℓ). The set for ρ is the projection over λ = −0.5:0.1:0.9.
#
# Compared with: the linear moments alone (χ²(ℓ)), and Proposition 10's union over the same λ, with the
# filtered basis (I − λW)[x, S].
#
# Design: n = 600, kNN-6, S a 5 × 5 hat basis, s in span(S), variance ratio up to e³, R = 500 (MC se 0.010).
# x is independent noise ("rough"), or a smooth function of location plus 0.3 × noise ("smooth").
#
# Rules, fixed before the run, over the correctly specified cells:
#   (1) the joint test at the true (ρ₀, λ₀) accepts in at least 0.92 of draws, for both ℓ;
#   (2) the projected set covers ρ₀ in at least 0.92, including λ₀ = 0.35, which is between grid points;
#   (3) the quadratic and the first linear moment have a sample correlation below 4/√R = 0.18 at the truth,
#       with skewed errors too;
#   (4) with ρ₀ = 0.4 and rough x, the projected set (ℓ = 1) holds ρ = 0 less often than Proposition 10's union.
# Reported without a rule: smooth x, the set's length, and two misspecified cells (x's lag has its own effect;
# a surface outside span(S)).
#
# Run: julia --project=. research/trace_cfe/tc_joint.jl > research/trace_cfe/tc_joint_output.txt
include(joinpath(@__DIR__, "tc_lib.jl"))
using Printf
hat(x, k) = (t = range(0, 1, length = k); hcat([max.(0, 1 .- abs.(x .- t[j]) .* (k - 1)) for j in 1:k]...))
hatbasis(u, v, k) = (Hu = hat(u, k); Hv = hat(v, k); hcat([Hu[:, i] .* Hv[:, j] for i in 1:k for j in 1:k]...))
const CHI = (3.841459, 5.991465, 7.814728)                 # 0.95 quantiles of χ²(1), χ²(2), χ²(3)

function proj(B)
    F = qr(B, ColumnNorm()); K = count(>(1e-9 * abs(F.R[1, 1])), abs.(diag(F.R))); Q = Matrix(F.Q)[:, 1:K]
    (; Q, K, M = I - Q * Q')
end
"The joint test's objects at one λ."
function joint(B, Zr, W)
    p = proj(B); M = p.M; T = M * W * M; d = (M .* M) \ (-diag(T)); A = T + M * Diagonal(d) * M; As = (A + A') / 2
    (; p.K, M, As, As2 = As .^ 2, m = diag(M), Z = M * Zr, dmax = maximum(abs.(d)), lev = 1 - minimum(diag(M)))
end
"Proposition 10's one-step moment at one λ."
function onestep(B, W)
    p = proj(B); M = p.M; MW = M * W; d = (M .* M) \ (-diag(MW)); A = MW + M * Diagonal(d) * M; As = (A + A') / 2
    H = (A + A') * p.Q * p.Q'
    (; M, As, As2 = As .^ 2, H, H2 = H .^ 2, m = diag(M))
end
function tg(o, η)
    s = (o.M * η) .^ 2 ./ o.m; b = o.H * η
    V = vec(sum(s .* (2 .* (o.As2 * s) .+ b .^ 2 .- o.H2 * s), dims = 1))
    vec(sum(η .* (o.As * η), dims = 1)) .^ 2 ./ ifelse.(V .> 0, V, NaN)
end
"Quadratic t², linear Wald for ℓ = 1 and ℓ = 2, and the two raw moments."
function tj(o, η)
    s = (o.M * η) .^ 2 ./ o.m
    q = vec(sum(η .* (o.As * η), dims = 1)); Vq = vec(2 .* sum(s .* (o.As2 * s), dims = 1))
    m = o.Z' * η; z1 = o.Z[:, 1]; z2 = o.Z[:, 2]
    v11 = s' * (z1 .^ 2); v12 = s' * (z1 .* z2); v22 = s' * (z2 .^ 2)
    w1 = m[1, :] .^ 2 ./ v11
    w2 = (v22 .* m[1, :] .^ 2 .- 2 .* v12 .* m[1, :] .* m[2, :] .+ v11 .* m[2, :] .^ 2) ./ (v11 .* v22 .- v12 .^ 2)
    (; t2 = q .^ 2 ./ Vq, w1, w2, q, m1 = m[1, :])
end

const n = 600; const R = 500; const LAM = -0.5:0.1:0.9; const RHO = -0.9:0.1:0.9
rng = MersenneTwister(20270103); P = rand(rng, n, 2); W = Matrix(knnW(P, 6)); S = hatbasis(P[:, 1], P[:, 2], 5)
xs = Dict(:rough => randn(rng, n), :smooth => 1.5 .* sin.(3 .* P[:, 1] .+ 4 .* P[:, 2]) .+ 0.3 .* randn(rng, n))
s0 = S * (S \ (sin.(2π .* P[:, 1]) .* cos.(π .* P[:, 2])))
σ2 = exp.(1.5 .* (P[:, 1] .+ P[:, 2] .- 1)); σ2 ./= mean(σ2)
WS = W * S
mk(x, l) = (Wx = W * x; (joint(hcat(x .- l .* Wx, S, WS), hcat(Wx, W * Wx), W), onestep(hcat(x, S) .- l .* hcat(Wx, WS), W)))
objs = Dict((k, l) => mk(xs[k], l) for k in keys(xs) for l in LAM)
println("Julia ", VERSION)
o = objs[(:rough, 0.0)][1]
@printf("n = %d, K = %d, largest leverage %.2f, largest |dᵢ| %.2f (over all λ and both x: leverage %.2f, |dᵢ| %.2f)\n", n, o.K, o.lev, o.dmax,
        maximum(v[1].lev for v in values(objs)), maximum(v[1].dmax for v in values(objs)))
draw(law) = sqrt.(σ2) .* (law === :normal ? randn(rng, n, R) : (sum(abs2, randn(rng, n, R, 3), dims = 3)[:, :, 1] .- 3) ./ sqrt(6))
filt(l, Y) = Y .- l .* (W * Y)
ok = [true, true, true, true]; worst = 0.0
println("\ncell: x, ρ₀, λ₀, law | at the truth: ℓ=1 ℓ=2, corr(quad, lin) | projected set covers: ℓ=1 ℓ=2, linear only, Prop 10 | holds ρ = 0: same order | mean share of the ρ grid kept: same order | joint set empty ℓ=1 ℓ=2")
function cell(name, k, ρ0, λ0, law; spec = true, extra = zeros(n))
    x = xs[k]; f = x .+ s0 .+ extra
    Y = (I - ρ0 * W) \ (f .+ (I - λ0 * W) \ draw(law))
    o0 = mk(x, λ0)[1]; η0 = filt(λ0, filt(ρ0, Y)); j = tj(o0, η0)
    at = (mean(j.t2 .+ j.w1 .<= CHI[2]), mean(j.t2 .+ j.w2 .<= CHI[3])); r = cor(j.q, j.m1)
    fl = filt(λ0, x .+ s0); global worst = max(worst, norm(o0.As * fl) / norm(fl), norm(o0.Z' * fl) / norm(fl) / sqrt(n))
    keep(ρ) = begin
        E = filt(ρ, Y); a = falses(R, 4)
        for l in LAM
            η = filt(l, E); (oj, og) = objs[(k, l)]; t = tj(oj, η)
            a[:, 1] .|= t.t2 .+ t.w1 .<= CHI[2]; a[:, 2] .|= t.t2 .+ t.w2 .<= CHI[3]; a[:, 3] .|= t.w1 .<= CHI[1]
            a[:, 4] .|= tg(og, η) .<= CHI[1]
        end
        a
    end
    G = [keep(ρ) for ρ in RHO]; near(ρ) = G[argmin(abs.(RHO .- ρ))]
    cov = mean(near(ρ0), dims = 1); zer = mean(near(0.0), dims = 1); len = mean(mean(G), dims = 1)
    emp = [mean(.!reduce(.|, [g[:, c] for g in G])) for c in 1:2]
    if spec
        ok[1] &= minimum(at) >= 0.92; ok[2] &= minimum(cov[1:2]) >= 0.92; ok[3] &= abs(r) < 4 / sqrt(R)
        k === :rough && ρ0 == 0.4 && (ok[4] &= zer[1] < zer[4])
    end
    c(v) = join((@sprintf("%.3f", z) for z in v), " ")
    @printf("%-32s| %s, %+.3f | %s | %s | %s | %s\n", name, c(at), r, c(cov), c(zer), c(len), c(emp))
end
for (k, law) in ((:rough, :normal), (:rough, :chisq), (:smooth, :normal)), (ρ0, λ0) in ((0.0, 0.0), (0.0, 0.5), (0.4, 0.0), (0.4, 0.35))
    cell("$k, $ρ0, $λ0, $law", k, ρ0, λ0, law)
end
println("Misspecified:")
cell("rough, 0, 0.5; x's lag has 0.5", :rough, 0.0, 0.5, :normal; spec = false, extra = 0.5 .* (W * xs[:rough]))
cell("rough, 0, 0.5; s ∉ span(S)", :rough, 0.0, 0.5, :normal; spec = false, extra = sin.(14 .* P[:, 1]) .* sin.(14 .* P[:, 2]))
@printf("\nlargest relative size of A⁰(I − λ₀W)f and 𝒵′M(I − λ₀W)f: %.1e\n", worst)
println("Rules: ", join(("($i) $(ok[i] ? "pass" : "FAIL")" for i in 1:4), "  "))
