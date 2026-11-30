# tc_eu_shiftshare.jl: do neighbours' local demand shocks move a region's employment?
#
# DRAFT HEADER (2026-11-30). Nothing below the header is written yet, and nothing has been run.
# The rules are fixed when this header is committed; the code comes after that commit.
#
# WHY. One cross-section cannot separate a spatial lag from spatially correlated errors
# (THEORY.md, "The second placebo" onwards), and panels in levels leave about 1 % of the
# outcome's variance within units (THEORY.md, "Panel data for the lag-or-errors question").
# This design uses changes and an observed shock instead. The two models differ in how a
# shock to X reaches the neighbours:
#   lag:                Δy = (I − ρW)⁻¹(Bβ + ε)  ⇒ the neighbours' shock WB moves Δy (≈ ρβ).
#   correlated errors:  Δy = Bβ + u, u = (I − λW)⁻¹ε, B independent of u ⇒ WB has no effect.
# So a coefficient on WB that is not zero rules out "correlated errors only". It does NOT by
# itself tell a lag from a local spillover of X (SLX); test T2 below tries that, under its own
# conditions. The scale is NUTS 3 and the outcome employment, so a result here says nothing
# directly about the Portuguese parishes or about root_rho's ρ̂.
#
# DATA (Eurostat, "Source: Eurostat"; GISCO boundaries, © EuroGeographics):
#   nama_10r_3empers  employment, wstatus EMP, thousand persons, NUTS 3, 2000-2024; nace_r2 TOTAL
#                     and the 10 non-overlapping sectors A, B-E, F, G-I, J, K, L, M_N, O-Q, R-U
#                     (listed 2026-11-30 from the table's dimensions; values not yet read).
#   nama_10r_3gdp     GDP per inhabitant, EUR_HAB, secondary outcome (descriptive only).
#   GISCO NUTS_RG_20M_2024_4326_LEVL_3 geometry (the tables' version, eu_nuts3_panel_check.py).
#   Regions: the EU27 NUTS 3 regions of NUTS 2024.
#
# DESIGN.
#   Years: changes t = 2011, ..., 2019 (pre-COVID); shares fixed in 2010.
#   Shock (shift-share, Bartik): B_it = Σ_k s_ik,2010 · g_k,t^(−c(i)), where s_ik,2010 is sector k's
#     share of region i's employment in 2010 and g_k,t^(−c(i)) is the log change of sector k's
#     EU27 employment from t−1 to t, leaving out region i's own country.
#   Outcome: Δy_it = log change of region i's total employment from t−1 to t.
#   W: queen contiguity on the GISCO 2024 polygons, row-standardised; a region with no contiguous
#     neighbour is linked to its nearest region by centroid distance.
#   Model: Δy_it = β B_it + θ1 (WB)_it + [θ2 (W²B)_it] + country×year effects + e_it.
#     Country×year effects absorb national cycles, prices and exchange rates.
#   Standard errors: Conley, Bartlett kernel in distance, cutoff 3 × the median centroid distance
#     between contiguous neighbours (a geometry fact, measured before any outcome is read).
#     Two observations get weight K(d) if they are in the same year and within the cutoff, and
#     weight 1 if they are the same region in any two years (serial correlation); otherwise 0.
#   T1: H0 θ1 = 0 in the model without θ2, two-sided 5 %.
#   T2: H0 θ2 = 0 in the model with θ2 (under a lag, W²B carries ρ²β; under SLX with W only, 0).
#
# STEP 0, DATA (a check, no estimation): the 10 sectors and TOTAL have values for every year
#   2010-2019 in at least 95 % of the NUTS 2024 EU27 regions, and the 10 sectors sum to TOTAL
#   within 1 % in at least 95 % of region-years. Otherwise stop and report; do not change sectors.
#
# STEP 1, SIMULATION (on the real B, W and region set; R = 500 per cell; fresh seeds):
#   β = 1. Noise ε i.i.d. normal, its variance set so that B alone explains a within R² of
#   0.05 or 0.20 (both are run: a grid, so that no outcome needs to be read to calibrate it).
#     E1 correlated errors, no lag:  λ ∈ {0.3, 0.6}
#     E2 lag:                        ρ ∈ {0.2, 0.4}
#     E3 SLX only (WB, no lag):      θ1 = 0.4, θ2 = 0
#   Rules: (i) T1's rejection rate in E1 is at most 0.08 at both λ;
#          (ii) T1's power in E2 at ρ = 0.4 is at least 0.80;
#          (iii) T2 is reported on real data only if its rejection rate in E3 is at most 0.08 and
#                its power in E2 at ρ = 0.4 is at least 0.80.
#   Rules (i) and (ii) are applied at the grid R² nearest the real within R² of Δy on B alone,
#   which is the first real-data number read (step 2). If (i) or (ii) fails there, the real-data
#   reading below is not made.
#
# STEP 2, REAL DATA (only if step 1 passes):
#   Placebo first: the model with the lead (WB)_i,t+1 added (t = 2011-2018). If its coefficient
#   is significant at 5 %, the shift-share shocks are not exogenous enough here, and no reading
#   of θ1 is made.
#   Otherwise report θ1 with its 95 % interval, and the statement allowed:
#     T1 rejects, θ1 > 0: neighbours' shocks move employment; correlated errors alone do not
#       explain the spatial dependence (given the shocks are exogenous).
#     T1 does not reject: no evidence that shocks spread; the interval says how large a spread
#       the data can rule out.
#   T2 only under rule (iii). GDP per inhabitant: the same model, reported as descriptive.
#
# Failures stay failures; a rerun is a confirmatory run planned in its own file first.

# ---------------------------------------------------------------------------------------------------
# IMPLEMENTATION, under tc_eu_shiftshare_PLAN4.md (02d9109): four sectors A, B-E, F and the remainder
# S; everything else as in the header above. Data: tc_eu_shiftshare_data.py --four.
#
# Run: julia --project=. research/trace_cfe/tc_eu_shiftshare.jl > research/trace_cfe/tc_eu_shiftshare_output.txt
using SpatialEconometrics, LinearAlgebra, SparseArrays, Statistics, Printf, Random

const DIR = joinpath(@__DIR__, "data_eu_shiftshare")
const SECT = ["emp_A", "emp_B_E", "emp_F", "emp_S"]
const YRS = 2010:2019
const TT = length(YRS) - 1                       # changes 2011-2019
p(x...) = (println(x...); flush(stdout))

function readcsv(f)
    ls = readlines(joinpath(DIR, f))
    h = split(ls[1], ',')
    rs = split.(ls[2:end], ',')
    Dict(h[j] => [String(r[j]) for r in rs] for j in eachindex(h))
end

# --- data ---------------------------------------------------------------------------------------------
d = readcsv("eu_nuts3_shiftshare.csv")
regions = unique(d["nuts_id"]); n = length(regions)
pos = Dict(g => i for (i, g) in enumerate(regions))
yi = parse.(Int, d["year"]) .- first(YRS) .+ 1
ri = [pos[g] for g in d["nuts_id"]]
grid(col) = (M = fill(NaN, n, length(YRS));
             for (k, v) in enumerate(d[col]); isempty(v) || (M[ri[k], yi[k]] = parse(Float64, v)); end; M)
Etot = grid("emp_total"); Es = [grid(s) for s in SECT]; GDP = grid("gdp_hab")
all(isfinite, Etot) && all(all(isfinite, E) for E in Es) || error("missing employment values")
country = [g[1:2] for g in regions]; cs = unique(country); ci = [findfirst(==(c), cs) for c in country]

W, wid = read_gal(joinpath(DIR, "eu_nuts3_shiftshare_queen.gal"); ids = regions)
c = readcsv("eu_nuts3_shiftshare_centroids.csv"); c["nuts_id"] == regions || error("centroid order")
lon = parse.(Float64, c["lon"]); lat = parse.(Float64, c["lat"])
function km(i, j)
    p1, p2 = deg2rad(lat[i]), deg2rad(lat[j])
    h = sin((p2 - p1) / 2)^2 + cos(p1) * cos(p2) * sin(deg2rad(lon[j] - lon[i]) / 2)^2
    2 * 6371.0088 * asin(sqrt(h))
end
nl = readcsv("eu_nuts3_shiftshare_nearest_links.csv")
nearest = Set(Set([pos[a], pos[b]]) for (a, b) in zip(nl["nuts_id"], nl["nearest"]))
contig = [km(i, j) for (i, j, _) in zip(findnz(W)...) if i < j && Set([i, j]) ∉ nearest]
cut = 3 * median(contig)
p(@sprintf("n = %d regions, %d countries, %d years of changes; W links %d (of which nearest-region %d); ",
           n, length(cs), TT, nnz(W) ÷ 2, length(nearest)),
  @sprintf("median contiguous centroid distance %.1f km, Conley cutoff %.1f km", median(contig), cut))
K = let I_ = Int[], J_ = Int[], V_ = Float64[]
    for j in 1:n, i in 1:n
        dij = i == j ? 0.0 : km(i, j)
        dij < cut && (push!(I_, i); push!(J_, j); push!(V_, 1 - dij / cut))
    end
    sparse(I_, J_, V_, n, n)
end
p(@sprintf("kernel: %.1f non-zeros per region", nnz(K) / n))

# --- the shock -----------------------------------------------------------------------------------------
S10 = hcat([E[:, 1] for E in Es]...); share = S10 ./ sum(S10, dims = 2)
g = zeros(length(cs), length(SECT), TT)          # g[c, k, t]: EU27 growth of sector k, leaving out country c
for (a, cc) in enumerate(cs), k in eachindex(SECT), t in 1:TT
    keep = country .!= cc
    g[a, k, t] = log(sum(Es[k][keep, t + 1]) / sum(Es[k][keep, t]))
end
B = [sum(share[i, k] * g[ci[i], k, t] for k in eachindex(SECT)) for i in 1:n, t in 1:TT]
WB = W * B; W2B = W * WB
p(@sprintf("shock B: sd %.4f; corr(B, WB) %.3f; corr(WB, W²B) %.3f", std(vec(B)), cor(vec(B), vec(WB)),
           cor(vec(WB), vec(W2B))))

# --- estimator: country×year effects by demeaning, OLS, Conley variance ---------------------------------
# Columns are n×T matrices; `mask` marks the observations used.
const GIDX = [findall(==(a), ci) for a in eachindex(cs)]
function demean(M, mask)
    R = zeros(size(M))
    for t in axes(M, 2), a in eachindex(cs)
        idx = all(@view mask[:, t]) ? GIDX[a] : filter(i -> mask[i, t], GIDX[a])
        isempty(idx) && continue
        m = mean(M[idx, t]); R[idx, t] .= M[idx, t] .- m
    end
    R
end
function fit(Y, Xs, mask)
    yt = demean(Y, mask); Xt = [demean(X, mask) for X in Xs]
    T = size(Y, 2); q = length(Xs)
    X = hcat([vec(x[mask]) for x in Xt]...); yv = vec(yt[mask])
    A = X'X; b = A \ (X'yv)
    E = zeros(n, T); E[mask] .= yv .- X * b
    # same year within the cutoff: Σ_t S_t′KS_t (K's diagonal is 1); the same region in two different
    # years: Σ_i (Σ_t s_it)(Σ_t s_it)′ − Σ_i Σ_t s_it s_it′.
    meat = zeros(q, q); tot = zeros(n, q)
    for t in 1:T
        St = hcat([Xt[j][:, t] .* E[:, t] for j in 1:q]...)   # zero where not in mask
        meat .+= St' * (K * St) .- St' * St
        tot .+= St
    end
    meat .+= tot' * tot
    V = A \ meat / A
    return b, sqrt.(max.(diag(V), 0.0)), (yv, X, b)
end
within_r2(Y, X, mask) = (yt = vec(demean(Y, mask)[mask]); xt = vec(demean(X, mask)[mask]);
                         r = yt .- xt * (xt \ yt); 1 - sum(abs2, r) / sum(abs2, yt))
const ALL = trues(n, TT)

# --- STEP 1: simulation (no real outcome is read before it finishes) -----------------------------------
Bt = demean(B, ALL)
varB = mean(abs2, Bt[ALL])
const R = 500
cells = [(r2, cell...) for r2 in (0.05, 0.20)
         for cell in ((:E1, 0.3), (:E1, 0.6), (:E2, 0.2), (:E2, 0.4), (:E3, 0.4))]
res = Dict{Tuple{Float64, Symbol, Float64}, NTuple{4, Float64}}()
Inn = sparse(1.0I, n, n)
for (cell, (r2, e, par)) in enumerate(cells)
    rng = Xoshiro(20261130 + cell)
    σ = sqrt(varB * (1 - r2) / r2)
    F = e === :E3 ? nothing : lu(Inn - par * W)
    rej1 = rej2 = 0; th = Float64[]
    for _ in 1:R
        Y = similar(B)
        for t in 1:TT
            ε = σ .* randn(rng, n)
            Y[:, t] = e === :E1 ? B[:, t] .+ F \ ε :
                      e === :E2 ? F \ (B[:, t] .+ ε) :
                                  B[:, t] .+ par .* WB[:, t] .+ ε
        end
        b1, s1, _ = fit(Y, [B, WB], ALL)
        b2, s2, _ = fit(Y, [B, WB, W2B], ALL)
        rej1 += abs(b1[2] / s1[2]) > 1.959964
        rej2 += abs(b2[3] / s2[3]) > 1.959964
        push!(th, b1[2])
    end
    res[(r2, e, par)] = (rej1 / R, rej2 / R, mean(th), std(th))
    p(@sprintf("step 1 cell %2d: R² %.2f %s %s = %.1f: T1 rejects %.3f, T2 rejects %.3f, mean θ1 %.3f (sd %.3f)",
               cell, r2, e, e === :E1 ? "λ" : e === :E2 ? "ρ" : "θ1", par, rej1 / R, rej2 / R, mean(th), std(th)))
end

# --- STEP 2: real data ------------------------------------------------------------------------------------
DY = log.(Etot[:, 2:end]) .- log.(Etot[:, 1:end-1])
r2real = within_r2(DY, B, ALL)
g2 = abs(r2real - 0.05) <= abs(r2real - 0.20) ? 0.05 : 0.20
p(@sprintf("\nreal within R² of Δy on B alone: %.4f; nearest grid point %.2f", r2real, g2))
ok_i = res[(g2, :E1, 0.3)][1] <= 0.08 && res[(g2, :E1, 0.6)][1] <= 0.08
ok_ii = res[(g2, :E2, 0.4)][1] >= 0.80
ok_iii = res[(g2, :E3, 0.4)][2] <= 0.08 && res[(g2, :E2, 0.4)][2] >= 0.80
p(@sprintf("rule (i) T1 size in E1 ≤ 0.08: %.3f, %.3f: %s", res[(g2, :E1, 0.3)][1], res[(g2, :E1, 0.6)][1],
           ok_i ? "PASS" : "FAIL"))
p(@sprintf("rule (ii) T1 power in E2 ρ = 0.4 ≥ 0.80: %.3f: %s", res[(g2, :E2, 0.4)][1], ok_ii ? "PASS" : "FAIL"))
p(@sprintf("rule (iii) T2 size in E3 ≤ 0.08 (%.3f) and power in E2 ρ = 0.4 ≥ 0.80 (%.3f): %s",
           res[(g2, :E3, 0.4)][2], res[(g2, :E2, 0.4)][2], ok_iii ? "PASS" : "FAIL"))
if !(ok_i && ok_ii)
    p("Step 1 fails at the real R²: the real-data reading is not made (header, step 1).")
    exit(0)
end

# placebo: the lead of the neighbours' shock, t = 2011-2018
lead = zeros(n, TT); lead[:, 1:end-1] = WB[:, 2:end]
mp = trues(n, TT); mp[:, end] .= false
bp, sp, _ = fit(DY, [B, WB, lead], mp)
p(@sprintf("placebo: coefficient on (WB)_t+1 %.4f (se %.4f, z %.2f)", bp[3], sp[3], bp[3] / sp[3]))
if abs(bp[3] / sp[3]) > 1.959964
    p("Placebo significant at 5 %: the shocks are not exogenous enough here; no reading of θ1 (header, step 2).")
    exit(0)
end

b1, s1, _ = fit(DY, [B, WB], ALL)
p(@sprintf("T1: β %.4f (se %.4f); θ1 %.4f (se %.4f), 95 %% interval [%.4f, %.4f], z %.2f",
           b1[1], s1[1], b1[2], s1[2], b1[2] - 1.959964 * s1[2], b1[2] + 1.959964 * s1[2], b1[2] / s1[2]))
if abs(b1[2] / s1[2]) > 1.959964
    p(b1[2] > 0 ? "T1 rejects, θ1 > 0: neighbours' shocks move employment; correlated errors alone do not explain " *
                  "the spatial dependence (given the shocks are exogenous)." :
                  "T1 rejects with θ1 < 0: the header has no statement for this sign; reported only.")
else
    p("T1 does not reject: no evidence that shocks spread; the interval says how large a spread the data can rule out.")
end
if ok_iii
    b2, s2, _ = fit(DY, [B, WB, W2B], ALL)
    p(@sprintf("T2 (rule iii passed): θ2 %.4f (se %.4f), z %.2f", b2[3], s2[3], b2[3] / s2[3]))
else
    p("T2 not reported (rule iii failed).")
end
DG = log.(GDP[:, 2:end]) .- log.(GDP[:, 1:end-1]); mg = isfinite.(DG); DG[.!mg] .= 0
bg, sg, _ = fit(DG, [B, WB], mg)
p(@sprintf("GDP per inhabitant (descriptive, %d of %d region-years): β %.4f (se %.4f); θ1 %.4f (se %.4f)",
           count(mg), n * TT, bg[1], sg[1], bg[2], sg[2]))
