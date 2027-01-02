# A surface basis for an irregular map: tensor B-splines with the near-empty columns merged into a neighbour, so
# that no unit has leverage near 1 (THEORY.md, Proposition 11, condition (i)). The outcome is never read here.
#
# merged_basis(u, v; k, τ): take tensor_pspline(u, v; k).basis. While some column's total weight Σᵢ B_ij is below τ
# units, take the lightest column and add it to the nearest remaining column on the knot grid (ties: the
# lightest). Sums of columns keep the partition of unity, so constants stay in the span.
#
# Rule, fixed before the run: for each k in (8, 12, 16, 24) take the smallest τ in (5, 10, 20, 40, 80) at which the largest
# leverage of B₀ = [x, WB_o, B_o, Wx, B_s, WB_s] (every covariate with its lag) is below 1/2; then take the k with the most
# surface columns. Proposition 11 then needs no separate bound on d⁰. If no pair qualifies, say so.
#
# Run: julia --project=. research/trace_cfe/tc_surface.jl > research/trace_cfe/tc_surface_output.txt
using SpatialEconometrics, LinearAlgebra, SparseArrays, Statistics, Printf
const DATA = joinpath(@__DIR__, "..", "..", "notebooks", "data")
splitq(l) = [strip(s, '"') for s in split(l, r",(?=(?:[^\"]*\"[^\"]*\")*[^\"]*$)")]
function readcsv(f)
    ls = filter(!isempty, strip.(readlines(joinpath(DATA, f)))); h = splitq(ls[1]); rs = splitq.(ls[2:end])
    Dict(h[j] => [r[j] for r in rs] for j in eachindex(h))
end
std1(X) = (X .- mean(X, dims = 1)) ./ std(X, dims = 1)
"Covariates, weights and coordinates (km). The outcome's column is not parsed."
function load_map(map)
    nl = map == "nl"; stem = nl ? "netherlands_districts_2021" : "portugal_parishes"; key = nl ? "wijkcode" : "dicofre"
    d = readcsv(stem * ".csv"); c = readcsv(stem * "_centroids.csv"); W, id = read_gal(joinpath(DATA, stem * "_queen.gal"))
    c[key] == d[key] == id || error("$stem: the files are not in the same order")
    num = k -> parse.(Float64, d[k])
    vn = nl ? ["density", "owner_occupied", "non_western", "aged_65_plus", "under_15"] : ["density", "unemployment", "illiteracy"]
    dens = nl ? log.(num("density")) : log.(num("population") ./ num("area_km2"))
    (; W = sparse(W), X = std1(hcat(dens, (num(k) for k in vn[2:end])...)), vn, u = parse.(Float64, c["x_m"]) ./ 1000,
       v = parse.(Float64, c["y_m"]) ./ 1000, d)
end
function merged_basis(u, v; k, τ)
    B = Matrix(tensor_pspline(u, v; k).basis); m = round(Int, sqrt(size(B, 2))); m^2 == size(B, 2) || error("not a square grid")
    pos = [((j - 1) % m, (j - 1) ÷ m) for j in 1:m^2]; w = vec(sum(B, dims = 1)); live = findall(>(0), w)
    while true
        j = live[argmin(w[live])]; w[j] >= τ && break
        length(live) == 1 && error("τ is larger than the sample")
        o = setdiff(live, j); dist = [(hypot((pos[i] .- pos[j])...), w[i]) for i in o]; i = o[argmin(dist)]
        B[:, i] .+= B[:, j]; w[i] += w[j]; live = o
    end
    B[:, live]
end
function basisQ(B)
    F = qr(B, ColumnNorm()); K = count(>(1e-9 * abs(F.R[1, 1])), abs.(diag(F.R))); Matrix(F.Q)[:, 1:K]
end
lev(Q) = vec(sum(abs2, Q, dims = 2))
const KS = (8, 12, 16, 24); const TAUS = (5, 10, 20, 40, 80)
"The rule above. Returns (k, τ, B_s), or nothing."
function choose_surface(D; verbose = false)
    best = nothing
    for k in KS
    for τ in TAUS
        S = merged_basis(D.u, D.v; k, τ); WX = D.W * D.X
        Q = basisQ(hcat(D.X, WX, S, D.W * S)); h = lev(Q)
        verbose && @printf("  k = %2d, τ = %2d: %3d surface columns, K = %3d, largest leverage %.3f, above 1/2: %d units\n", k, τ,
                           size(S, 2), size(Q, 2), maximum(h), count(>(0.5), h))
        if maximum(h) < 0.5
            (best === nothing || size(S, 2) > size(best.S, 2)) && (best = (; k, τ, S))
            break
        end
    end
    end
    best
end
if abspath(PROGRAM_FILE) == @__FILE__
    println("Julia ", VERSION)
    for m in ("nl", "pt")
        D = load_map(m); println("\n$m: n = $(length(D.u))")
        Qc = basisQ(hcat(ones(length(D.u)), D.X, D.W * D.X))
        @printf("  covariates and their lags alone: largest leverage %.3f\n", maximum(lev(Qc)))
        b = choose_surface(D; verbose = true)
        println(b === nothing ? "  chosen: none qualifies" : "  chosen: k = $(b.k), τ = $(b.τ), $(size(b.S, 2)) surface columns"); flush(stdout)
    end
end
