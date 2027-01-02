# How much can the covariates' lags say about ρ on the Dutch and Portuguese maps? The relevance condition of
# THEORY.md's Proposition 11, measured WITHOUT the outcome: this script never reads y.
#
# For covariate x_j with the others in the model, B_λ = [(I − λW)B_x, B_s, WB_s], B_s = tensor_pspline(u, v; k)
# with empty columns dropped. Two instruments, one at a time:
#   first:  𝒵 = Wx_j   (valid if neighbours' covariates have no effect of their own);
#   second: 𝒵 = W²x_j, with (I − λW)WB_x added to the basis (allows such effects).
#
# Reported, per map and k:
#   K, the largest leverage at λ = 0, units with leverage > 0.95, and maxᵢ|d⁰ᵢ| (condition (i));
#   left:  ‖M₀𝒵‖² / ‖𝒵 − mean‖², the share of the instrument that the basis does not explain;
#   need:  the partial R² that x_j must have in the outcome equation (given the rest of B₀) for the linear
#          moment to reject ρ = 0 with probability 0.80 at χ²(2)'s 5% critical value (non-centrality 9.63), when
#          ρ₀ = 0.4, λ₀ = 0 and the errors are homoskedastic. "known": at λ = 0. "worst": at the λ in
#          −0.4:0.2:0.8 with the smallest non-centrality, as the projected set requires.
# The non-centrality is β²[(ρ₀ − ρ)𝒵_λ′(I − λW)Gx]² / 𝒵_λ′Diag(E s)𝒵_λ, with E s from the errors alone. The quadratic
# moment's own power is left out, so "need" errs on the high side.
#
# Reading, fixed before the run, on "worst" with the first instrument at a k that meets the conditions (largest
# leverage ≤ 0.95, maxᵢ|d⁰ᵢ| ≤ 1): some covariate needs ≤ 0.05 ⇒ worth a plan; all need > 0.25 ⇒ not worth one;
# otherwise in between. The second instrument is read the same way.
#
# Added after the first run (which completed for the Dutch map only), with the reading unchanged: k = 6 and 10, since
# k ≥ 12 put units at leverage 1; and "swap", the need at λ = 0.4. There (ρ, λ) = (0, 0.4) is the truth with the two
# parameters swapped, so the quadratic moment has almost no power and the covariates must do the work. At other λ
# the quadratic moment helps, so "worst" is pessimistic.
#
# "bench" runs tc_joint.jl's simulated design, where x's true partial R² is known, as a check on the formula.
#
# Data credit: Bron: Centraal Bureau voor de Statistiek (CBS), Kerncijfers wijken en buurten 2021 (StatLine
# 85039NED) and Wijk- en Buurtkaart 2021 versie 3, CC BY 4.0. Source: Statistics Portugal (INE), indicators 0011866,
# 0012273, 0012295, 0012328, 0012748, reference period 2021, extracted 2026-11-25. Informação geográfica cedida pela
# Direção-Geral do Território (CAOP, CC-BY-4.0).
#
# Run, for MAP in bench, nl, pt: julia --project=. research/trace_cfe/tc_relevance.jl MAP; the three outputs are
# joined in tc_relevance_output.txt.
using SpatialEconometrics, LinearAlgebra, SparseArrays, Statistics, Printf, Random, NearestNeighbors
const DATA = joinpath(@__DIR__, "..", "..", "notebooks", "data")
splitq(l) = [strip(s, '"') for s in split(l, r",(?=(?:[^\"]*\"[^\"]*\")*[^\"]*$)")]
function readcsv(f)
    ls = filter(!isempty, strip.(readlines(joinpath(DATA, f)))); h = splitq(ls[1]); rs = splitq.(ls[2:end])
    Dict(h[j] => [r[j] for r in rs] for j in eachindex(h))
end
function surf(u, v, k); B = tensor_pspline(u, v; k).basis; B[:, vec(maximum(B; dims = 1)) .> 0]; end
std1(X) = (X .- mean(X, dims = 1)) ./ std(X, dims = 1)

function load(map)
    if map == "nl"
        d = readcsv("netherlands_districts_2021.csv"); c = readcsv("netherlands_districts_2021_centroids.csv")
        W, id = read_gal(joinpath(DATA, "netherlands_districts_2021_queen.gal"))
        c["wijkcode"] == d["wijkcode"] == id || error("the files are not in the same order")
        num = k -> parse.(Float64, d[k]); vn = ["density", "owner_occupied", "non_western", "aged_65_plus", "under_15"]
        X = hcat(log.(num("density")), (num(k) for k in vn[2:end])...)
    else
        d = readcsv("portugal_parishes.csv"); c = readcsv("portugal_parishes_centroids.csv")
        W, id = read_gal(joinpath(DATA, "portugal_parishes_queen.gal"))
        c["dicofre"] == d["dicofre"] == id || error("the files are not in the same order")
        num = k -> parse.(Float64, d[k]); vn = ["density", "unemployment", "illiteracy"]
        X = hcat(log.(num("population") ./ num("area_km2")), num("unemployment"), num("illiteracy"))
    end
    u = parse.(Float64, c["x_m"]) ./ 1000; v = parse.(Float64, c["y_m"]) ./ 1000
    sparse(W), std1(X), vn, [(k, surf(u, v, k)) for k in (6, 8, 10, 12, 16, 24)]
end
basisQ(B) = (F = qr(B, ColumnNorm()); K = count(>(1e-9 * abs(F.R[1, 1])), abs.(diag(F.R))); Matrix(F.Q)[:, 1:K])
res(Q, Y) = Y .- Q * (Q' * Y)
function run(W, X, vn, k, Bs; partial = nothing)
    n, p = size(X); ρ0 = 0.4; LAM = -0.4:0.2:0.8; WX = W * X; WBs = W * Bs; W2X = W * WX
    Ri = inv(Matrix(I - ρ0 * W)); GX = W * (Ri * X)
    Xf(l, second) = second ? hcat(X .- l .* WX, WX .- l .* W2X) : X .- l .* WX
    Q0 = basisQ(hcat(X, Bs, WBs)); h = vec(sum(abs2, Q0, dims = 2)); K = size(Q0, 2)
    M = -Q0 * Q0'; M[diagind(M)] .+= 1; MWM = M * (W * M)
    dmax = maximum(h) > 1 - 1e-8 ? Inf : maximum(abs.((M .* M) \ (-diag(MWM)))); M = nothing; MWM = nothing
    ok = maximum(h) <= 0.95 && dmax <= 1
    @printf("k = %-3s K = %4d (K/n %.2f)  largest leverage %.3f, above 0.95: %d units, max|d⁰| %.2f  %s\n", k, K, K / n,
            maximum(h), count(>(0.95), h), dmax, ok ? "conditions met" : "CONDITIONS NOT MET"); flush(stdout)
    maximum(h) > 1 - 1e-8 && return
    for second in (false, true)
        Zr = second ? W2X : WX; nc = zeros(p, length(LAM)); left = zeros(p)
        for (a, l) in enumerate(LAM)
            Q = basisQ(hcat(Xf(l, second), Bs, WBs)); Z = res(Q, Zr); m = 1 .- vec(sum(abs2, Q, dims = 2))
            a0 = abs(l) < 1e-9; a0 && (left .= vec(sum(abs2, Z, dims = 1) ./ sum(abs2, Zr .- mean(Zr, dims = 1), dims = 1)))
            minimum(m) < 1e-8 && (nc[:, a] .= NaN; continue)
            Es = vec(sum(abs2, res(Q, Ri .- l .* (W * Ri)), dims = 2)) ./ m
            μ = ρ0 .* vec(sum(Z .* (GX .- l .* (W * GX)), dims = 1))
            nc[:, a] = μ .^ 2 ./ vec(sum(Z .^ 2 .* Es, dims = 1))
        end
        i0 = argmin(abs.(LAM)); i4 = argmin(abs.(LAM .- 0.4)); B0 = Xf(0.0, second)
        println(second ? "   second lag (neighbours' covariates in the model):" : "   first lag:")
        for j in 1:p
            r = X[:, j] .- (Q = basisQ(hcat(B0[:, setdiff(1:size(B0, 2), j)], Bs, WBs)); Q * (Q' * X[:, j]))
            need(c) = (f = 9.63 / c * dot(r, r) / n; f / (1 + f)); w = argmin(nc[j, :])
            @printf("      %-15s left %.3f   need: known %.4f, swap %.4f, worst %.4f (at λ = %.1f)", vn[j], left[j], need(nc[j, i0]), need(nc[j, i4]), need(nc[j, w]), LAM[w])
            partial === nothing ? println() : (f = dot(r, r) / n; @printf("   true partial R² %.3f\n", f / (1 + f)))
        end
    end
    flush(stdout)
end
const MAP = ARGS[1]
if MAP == "bench"
    rng = MersenneTwister(20270103); P = rand(rng, 600, 2); idx, _ = knn(KDTree(permutedims(P)), permutedims(P), 7, true)
    W = sparse(repeat(1:600, inner = 6), reduce(vcat, [i[2:end] for i in idx]), 1 / 6, 600, 600)
    hat(x, k) = (t = range(0, 1, length = k); hcat([max.(0, 1 .- abs.(x .- t[j]) .* (k - 1)) for j in 1:k]...))
    Hu = hat(P[:, 1], 5); Hv = hat(P[:, 2], 5); S = hcat([Hu[:, i] .* Hv[:, j] for i in 1:5 for j in 1:5]...)
    rough = randn(rng, 600); smooth = 1.5 .* sin.(3 .* P[:, 1] .+ 4 .* P[:, 2]) .+ 0.3 .* randn(rng, 600)
    println("=== bench: tc_joint.jl's design, n = 600, Julia ", VERSION)
    for (nm, x) in (("rough", rough), ("smooth", smooth)); run(W, reshape(x, :, 1), [nm], "5h", S; partial = true); end
else
    W, X, vn, Bs = load(MAP); println("\n=== $MAP: n = $(size(X, 1)), queen contiguity"); flush(stdout)
    for (k, B) in Bs; run(W, X, vn, k, B); end
end
