# tc_eu_shiftshare_plan5.jl: the shift-share check under tc_eu_shiftshare_PLAN5.md (ccfc538, committed
# before this code). Design, data and rules: tc_eu_shiftshare.jl's header (a53ef12), PLAN4 (02d9109) for
# the four sectors and step 0, PLAN5 for the variance (V1 Conley at 6 × the median contiguous centroid
# distance; V2 a wild cluster restricted bootstrap on 300 km LAEA blocks, used only if V1 fails), step 1
# at the real noise level (within R² 0.0173), T2 dropped. One interval detail PLAN5 leaves open, fixed
# here before the run: V2's interval grid spans θ̂1 ± 8 cluster-robust standard errors.
#
# Run: julia --project=. research/trace_cfe/tc_eu_shiftshare_plan5.jl > research/trace_cfe/tc_eu_shiftshare_plan5_output.txt
using SpatialEconometrics, LinearAlgebra, SparseArrays, Statistics, Printf, Random

const DIR = joinpath(@__DIR__, "data_eu_shiftshare")
const SECT = ["emp_A", "emp_B_E", "emp_F", "emp_S"]
const YRS = 2010:2019
const TT = length(YRS) - 1
const R2 = 0.0173
const R = 500
const BOOT_SIM, BOOT_REAL = 199, 999
const ZC = 1.959964
p(x...) = (println(x...); flush(stdout))

function readcsv(f)
    ls = readlines(joinpath(DIR, f))
    h = split(ls[1], ',')
    rs = split.(ls[2:end], ',')
    Dict(h[j] => [String(r[j]) for r in rs] for j in eachindex(h))
end

# --- data (as in tc_eu_shiftshare.jl) ---------------------------------------------------------------------
d = readcsv("eu_nuts3_shiftshare.csv")
regions = unique(d["nuts_id"]); n = length(regions)
pos = Dict(g => i for (i, g) in enumerate(regions))
yi = parse.(Int, d["year"]) .- first(YRS) .+ 1
ri = [pos[g] for g in d["nuts_id"]]
grid(col) = (M = fill(NaN, n, length(YRS));
             for (k, v) in enumerate(d[col]); isempty(v) || (M[ri[k], yi[k]] = parse(Float64, v)); end; M)
Etot = grid("emp_total"); Es = [grid(s) for s in SECT]; GDP = grid("gdp_hab")
country = [g[1:2] for g in regions]; cs = unique(country); ci = [findfirst(==(c), cs) for c in country]
W, _ = read_gal(joinpath(DIR, "eu_nuts3_shiftshare_queen.gal"); ids = regions)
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
cut = 6 * median(contig)
K = let I_ = Int[], J_ = Int[], V_ = Float64[]
    for j in 1:n, i in 1:n
        dij = i == j ? 0.0 : km(i, j)
        dij < cut && (push!(I_, i); push!(J_, j); push!(V_, 1 - dij / cut))
    end
    sparse(I_, J_, V_, n, n)
end

# blocks: 300 km squares on a spherical LAEA centred at 52° N, 10° E, origin at the centre
function laea(lo, la)
    φ1, λ0, φ, λ = deg2rad(52.0), deg2rad(10.0), deg2rad(la), deg2rad(lo)
    k = sqrt(2 / (1 + sin(φ1) * sin(φ) + cos(φ1) * cos(φ) * cos(λ - λ0)))
    6371.0 * k * cos(φ) * sin(λ - λ0), 6371.0 * k * (cos(φ1) * sin(φ) - sin(φ1) * cos(φ) * cos(λ - λ0))
end
bkey = [(floor(Int, x / 300), floor(Int, y / 300)) for (x, y) in laea.(lon, lat)]
bks = unique(bkey); blk = [findfirst(==(b), bks) for b in bkey]
p(@sprintf("n = %d regions; median contiguous centroid distance %.1f km; V1 Conley cutoff %.1f km (%.1f kernel non-zeros per region); V2: %d blocks of 300 km (regions per block: median %d, max %d)",
           n, median(contig), cut, nnz(K) / n, length(bks),
           median([count(==(b), blk) for b in eachindex(bks)]), maximum([count(==(b), blk) for b in eachindex(bks)])))

# --- the shock (as in tc_eu_shiftshare.jl) -------------------------------------------------------------------
S10 = hcat([E[:, 1] for E in Es]...); share = S10 ./ sum(S10, dims = 2)
g = zeros(length(cs), length(SECT), TT)
for (a, cc) in enumerate(cs), k in eachindex(SECT), t in 1:TT
    keep = country .!= cc
    g[a, k, t] = log(sum(Es[k][keep, t + 1]) / sum(Es[k][keep, t]))
end
B = [sum(share[i, k] * g[ci[i], k, t] for k in eachindex(SECT)) for i in 1:n, t in 1:TT]
WB = W * B

# --- stacked observations ---------------------------------------------------------------------------------
# An observation set: the (i, t) in `mask`, column-major. Fields: region, year, country-year group, block.
struct Obs
    reg::Vector{Int}; yr::Vector{Int}; grp::Vector{Int}; blk::Vector{Int}; ng::Int
end
function Obs(mask)
    reg = Int[]; yr = Int[]
    for t in 1:TT, i in 1:n
        mask[i, t] && (push!(reg, i); push!(yr, t))
    end
    gk = [(ci[i], t) for (i, t) in zip(reg, yr)]; ug = unique(gk)
    Obs(reg, yr, [findfirst(==(x), ug) for x in gk], blk[reg], length(ug))
end
stack(M, o) = [M[i, t] for (i, t) in zip(o.reg, o.yr)]
function demean(v, o)
    s = zeros(o.ng); m = zeros(o.ng)
    @inbounds for k in eachindex(v); s[o.grp[k]] += v[k]; m[o.grp[k]] += 1; end
    [v[k] - s[o.grp[k]] / m[o.grp[k]] for k in eachindex(v)]
end

# V1: Conley meat on stacked scores (same year within the cutoff; same region in any two years)
function conley_se(X, e, o)
    q = size(X, 2); A = X'X
    Sc = X .* e
    meat = zeros(q, q); tot = zeros(n, q)
    for t in 1:TT
        idx = findall(==(t), o.yr); isempty(idx) && continue
        St = zeros(n, q); St[o.reg[idx], :] = Sc[idx, :]
        meat .+= St' * (K * St) .- St' * St
        tot .+= St
    end
    meat .+= tot' * tot
    V = A \ meat / A
    sqrt.(max.(diag(V), 0.0))
end
# CR0 on blocks
function cr_se(X, e, o, Ainv)
    S = zeros(length(bks), size(X, 2))
    @inbounds for k in eachindex(e), j in axes(X, 2); S[o.blk[k], j] += X[k, j] * e[k]; end
    V = Ainv * (S'S) * Ainv
    sqrt.(max.(diag(V), 0.0))
end
# V2: WCR p-value for H0 b[j] = θ0, regressors X (demeaned, N×q), outcome y (demeaned)
function wcr_p(y, X, j, θ0, o, nb, rng; V = nothing)
    A = X'X; Ainv = inv(A)
    b = Ainv * (X'y); e = y .- X * b
    t = (b[j] - θ0) / cr_se(X, e, o, Ainv)[j]
    keep = setdiff(axes(X, 2), j)
    Xr = X[:, keep]; yr = y .- θ0 .* X[:, j]
    br = Xr \ yr; er = yr .- Xr * br
    fitr = Xr * br .+ θ0 .* X[:, j]
    signs = V === nothing ? rand(rng, (-1.0, 1.0), length(bks), nb) : V
    exceed = 0
    for r in 1:nb
        u = demean(er .* signs[o.blk, r], o)
        ys = fitr .+ u
        bs = Ainv * (X'ys); es = ys .- X * bs
        ts = (bs[j] - θ0) / cr_se(X, es, o, Ainv)[j]
        exceed += abs(ts) >= abs(t)
    end
    exceed / nb, b, t
end

const OALL = Obs(trues(n, TT))
Bv = demean(stack(B, OALL), OALL); WBv = demean(stack(WB, OALL), OALL)
X2 = hcat(Bv, WBv)
varB = mean(abs2, Bv); σ = sqrt(varB * (1 - R2) / R2)
p(@sprintf("step 1 at within R² %.4f: σ = %.5f; R = %d", R2, σ, R))

# --- STEP 1 ---------------------------------------------------------------------------------------------
cells = ((:E1, 0.3), (:E1, 0.6), (:E2, 0.2), (:E2, 0.4), (:E3, 0.4))
Inn = sparse(1.0I, n, n)
function simulate(m)
    rates = Float64[]
    for (cell, (e, par)) in enumerate(cells)
        rng = Xoshiro(20261201 + 10m + cell)
        F = e === :E3 ? nothing : lu(Inn - par * W)
        rej = 0; th = Float64[]
        for _ in 1:R
            Y = similar(B)
            for t in 1:TT
                ε = σ .* randn(rng, n)
                Y[:, t] = e === :E1 ? B[:, t] .+ F \ ε :
                          e === :E2 ? F \ (B[:, t] .+ ε) : B[:, t] .+ par .* WB[:, t] .+ ε
            end
            y = demean(stack(Y, OALL), OALL)
            if m == 1
                b = X2 \ y; se = conley_se(X2, y .- X2 * b, OALL)
                rej += abs(b[2] / se[2]) > ZC
            else
                pv, b, _ = wcr_p(y, X2, 2, 0.0, OALL, BOOT_SIM, rng)
                rej += pv < 0.05
            end
            push!(th, b[2])
        end
        push!(rates, rej / R)
        p(@sprintf("step 1 V%d cell %d: %s %s = %.1f: T1 rejects %.3f, mean θ1 %.3f (sd %.3f)", m, cell, e,
                   e === :E1 ? "λ" : e === :E2 ? "ρ" : "θ1", par, rej / R, mean(th), std(th)))
    end
    ok_i = rates[1] <= 0.08 && rates[2] <= 0.08
    ok_ii = rates[4] >= 0.80
    p(@sprintf("V%d: rule (i) %.3f, %.3f ≤ 0.08: %s; rule (ii) %.3f ≥ 0.80: %s", m, rates[1], rates[2],
               ok_i ? "PASS" : "FAIL", rates[4], ok_ii ? "PASS" : "FAIL"))
    ok_i && ok_ii
end
chosen = simulate(1) ? 1 : simulate(2) ? 2 : 0
if chosen == 0
    p("Neither V1 nor V2 passes step 1: no real-data reading (PLAN5). The line is parked.")
    exit(0)
end
p("variance used on the real data: V$chosen")

# --- STEP 2 ---------------------------------------------------------------------------------------------
DY = log.(Etot[:, 2:end]) .- log.(Etot[:, 1:end-1])
rng = Xoshiro(20261201)
function test(Ymat, cols, mask, j)
    o = Obs(mask)
    y = demean(stack(Ymat, o), o)
    X = hcat([demean(stack(C, o), o) for C in cols]...)
    if chosen == 1
        b = X \ y; se = conley_se(X, y .- X * b, o)
        return b, se, 2 * (1 - cdf_norm(abs(b[j] / se[j]))), o, y, X
    else
        pv, b, _ = wcr_p(y, X, j, 0.0, o, BOOT_REAL, rng)
        Ainv = inv(X'X)
        return b, cr_se(X, y .- X * b, o, Ainv), pv, o, y, X
    end
end
cdf_norm(z) = 0.5 * erfc(-z / sqrt(2))
erfc(x) = SpecialFunctions_erfc(x)
# erfc without a dependency (Numerical Recipes erfcc, |error| < 1.2e-7)
function SpecialFunctions_erfc(x)
    z = abs(x); t = 1 / (1 + 0.5z)
    r = t * exp(-z^2 - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
        t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))
    x >= 0 ? r : 2 - r
end

lead = zeros(n, TT); lead[:, 1:end-1] = WB[:, 2:end]
mp = trues(n, TT); mp[:, end] .= false
bp, sp, pp, _ = test(DY, [B, WB, lead], mp, 3)
p(@sprintf("placebo: coefficient on (WB)_t+1 %.4f (se %.4f), p = %.3f", bp[3], sp[3], pp))
if pp < 0.05
    p("Placebo significant at 5 %: no reading of θ1 (header, step 2).")
    exit(0)
end

b1, s1, p1, o1, y1, X1 = test(DY, [B, WB], trues(n, TT), 2)
if chosen == 1
    lo, hi = b1[2] - ZC * s1[2], b1[2] + ZC * s1[2]
else
    V = rand(Xoshiro(20261201), (-1.0, 1.0), length(bks), BOOT_REAL)   # common draws across the grid
    gridθ = (round(b1[2] - 8s1[2], digits = 3)):0.005:(b1[2] + 8s1[2])
    acc = [θ for θ in gridθ if wcr_p(y1, X1, 2, θ, o1, BOOT_REAL, rng; V = V)[1] >= 0.05]
    lo, hi = isempty(acc) ? (NaN, NaN) : (minimum(acc), maximum(acc))
    (isempty(acc) || lo <= first(gridθ) || hi >= last(gridθ)) && p("note: the interval reaches the grid's edge")
end
p(@sprintf("T1 (V%d): β %.4f (se %.4f); θ1 %.4f (se %.4f), p = %.3f, 95 %% interval [%.4f, %.4f]",
           chosen, b1[1], s1[1], b1[2], s1[2], p1, lo, hi))
if p1 < 0.05
    p(b1[2] > 0 ? "T1 rejects, θ1 > 0: neighbours' shocks move employment; correlated errors alone do not explain " *
                  "the spatial dependence (given the shocks are exogenous)." :
                  "T1 rejects with θ1 < 0: the header has no statement for this sign; reported only.")
else
    p("T1 does not reject: no evidence that shocks spread; the interval says how large a spread the data can rule out.")
end
DG = log.(GDP[:, 2:end]) .- log.(GDP[:, 1:end-1]); mg = isfinite.(DG)
bg, sg, pg, og = test(DG, [B, WB], mg, 2)
p(@sprintf("GDP per inhabitant (descriptive, %d of %d region-years): β %.4f (se %.4f); θ1 %.4f (se %.4f), p = %.3f",
           length(og.reg), n * TT, bg[1], sg[1], bg[2], sg[2], pg))
