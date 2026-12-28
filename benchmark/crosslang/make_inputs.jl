# Write the inputs every language reads: input/<case>.csv (y, x1.., cx, cy)
# and input/<case>_W.csv (i, j, w; row-standardised). The files carry 17
# significant digits, so all three languages work from the same numbers.
#
#   julia --project=benchmark benchmark/crosslang/make_inputs.jl
using SpatialEconometrics, LinearAlgebra, SparseArrays, DelimitedFiles, Random, Printf

const DATA = joinpath(@__DIR__, "..", "..", "notebooks", "data")
const OUT = mkpath(joinpath(@__DIR__, "input"))

function table(file)
    raw = readdlm(joinpath(DATA, file), ',', String; quotes = true)
    return Dict(raw[1, j] => raw[2:end, j] for j in axes(raw, 2))
end
num(v) = parse.(Float64, v)

function write_case(name, y, X, coords, W)
    N = length(y)
    size(W) == (N, N) && size(X, 1) == N && size(coords) == (N, 2) || error("$name: sizes differ")
    all(isfinite, y) && all(isfinite, X) || error("$name: missing or infinite values")
    all(≈(1), sum(W; dims = 2)) || error("$name: W has a unit without neighbours")
    f(x) = @sprintf("%.17g", x)
    open(joinpath(OUT, name * ".csv"), "w") do io
        println(io, join(["y"; ["x$k" for k in axes(X, 2)]; "cx"; "cy"], ","))
        for i in 1:N
            println(io, join(f.([y[i]; X[i, :]; coords[i, :]]), ","))
        end
    end
    open(joinpath(OUT, name * "_W.csv"), "w") do io
        println(io, "i,j,w")
        for (i, j, w) in sort(collect(zip(findnz(W)...)))
            println(io, i, ",", j, ",", f(w))
        end
    end
    println(rpad(name, 16), "N = ", N, ", links = ", nnz(W))
end

# Real data. `ids` orders W by the table, so the join cannot slip.
c = table("columbus.csv")
W, _ = read_gal(joinpath(DATA, "columbus.gal"); ids = c["POLYID"])
write_case("columbus", num(c["CRIME"]), hcat(num(c["INC"]), num(c["HOVAL"])),
           hcat(num(c["X"]), num(c["Y"])), W)

m = table("portugal_municipalities.csv")
g = table("portugal_municipalities_centroids.csv")
rows = Dict(d => i for (i, d) in enumerate(m["dico"]))
keep = [rows[d] for d in g["dico"]]
W, _ = read_gal(joinpath(DATA, "portugal_municipalities_queen.gal"); ids = g["dico"])
write_case("municipalities", num(m["purchasing_power"][keep]),
           hcat(log.(num(m["density"][keep])), num(m["ageing_ratio"][keep])),
           hcat(num(g["lon"]), num(g["lat"])), W)

p = table("portugal_parishes.csv")
g = table("portugal_parishes_centroids.csv")
p["dicofre"] == g["dicofre"] || error("parishes: the centroid file is in another order")
W, _ = read_gal(joinpath(DATA, "portugal_parishes_queen.gal"); ids = p["dicofre"])
write_case("parishes", log.(num(p["income_2021"])),
           hcat(log.(num(p["population"]) ./ num(p["area_km2"])),
                num(p["unemployment"]), num(p["illiteracy"])),
           hcat(num(g["x_m"]), num(g["y_m"])) ./ 1000, W)

# Synthetic rook lattices, for timing only.
for side in (30, 80)
    N = side^2
    local W = row_standardize(make_rook_weights(side))
    rng = MersenneTwister(1234)
    X = randn(rng, N, 2)
    y, _ = simulate_spatial(SAR_DGP(0.5, [1.0, -0.5], 0.5), W, X; rng = rng)
    xy = hcat(repeat(1.0:side, side), repeat(1.0:side; inner = side))
    write_case("lattice$N", y, X, xy, W)
end

# A panel: the municipalities, 2015-2019, stacked by period with the units in
# the order of W. y: people on unemployment benefit, per cent of those aged
# 15-64; x: people on the minimum income and people aged 15-24, per cent of
# population. (Income is the natural y, but it is not published for some small
# municipalities in the early years.)
q = table("portugal_municipalities_panel_2024.csv")
g = table("portugal_municipalities_panel_2024_centroids.csv")
W, _ = read_gal(joinpath(DATA, "portugal_municipalities_panel_2024_queen.gal"); ids = g["dico"])
N = length(g["dico"]); years = string.(2015:2019)
at = Dict((d, t) => i for (i, (d, t)) in enumerate(zip(q["dico"], q["period"])))
keep = [at[(d, t)] for t in years for d in g["dico"]]
v(name) = num(q[name][keep])
y = 100 .* v("ub") ./ (v("pop15_24") .+ v("pop25_64"))
X = 100 .* hcat(v("rsi_n") ./ v("pop"), v("pop15_24") ./ v("pop"))
all(isfinite, y) && all(isfinite, X) && all(≈(1), sum(W; dims = 2)) || error("panel: bad input")
f(x) = @sprintf("%.17g", x)
open(joinpath(OUT, "panel.csv"), "w") do io
    println(io, "unit,period,y,x1,x2")
    for i in eachindex(y)
        println(io, mod1(i, N), ",", years[cld(i, N)], ",", join(f.([y[i], X[i, 1], X[i, 2]]), ","))
    end
end
open(joinpath(OUT, "panel_W.csv"), "w") do io
    println(io, "i,j,w")
    for (i, j, w) in sort(collect(zip(findnz(W)...)))
        println(io, i, ",", j, ",", f(w))
    end
end
println(rpad("panel", 16), "N = ", N, ", T = ", length(years))

# Simulated flows, 40 origins by 35 destinations with a tenth of the pairs
# missing: NB2 with alpha = 0.5, drawn as a Poisson whose mean carries a
# Gamma(2, 1/2) factor, the average of two exponentials.
rng = MersenneTwister(2026)
poisson(m) = (k = 0; s = randexp(rng); while s < m; k += 1; s += randexp(rng); end; k)
O, D = 40, 35
po, pd = 10 .* rand(rng, O, 2), 10 .* rand(rng, D, 2)
a, b = 0.6 .* randn(rng, O), 0.6 .* randn(rng, D)
open(joinpath(OUT, "gravity.csv"), "w") do io
    println(io, "o,d,y,x1,x2")
    for o in 1:O, d in 1:D
        rand(rng) < 0.1 && continue
        x1 = log(hypot(po[o, 1] - pd[d, 1], po[o, 2] - pd[d, 2]) + 0.1); x2 = Float64(rand(rng) < 0.3)
        mu = exp(3.5 - 0.9 * x1 + 0.4 * x2 + a[o] + b[d]) * (randexp(rng) + randexp(rng)) / 2
        println(io, o, ",", d, ",", poisson(mu), ",", f(x1), ",", f(x2))
    end
end

write_W(name, W) = open(joinpath(OUT, name * "_W.csv"), "w") do io
    println(io, "i,j,w")
    for (i, j, w) in sort(collect(zip(findnz(W)...)))
        println(io, i, ",", j, ",", f(w))
    end
end
write_table(name, head, M) = open(joinpath(OUT, name * ".csv"), "w") do io
    println(io, head)
    foreach(r -> println(io, join(f.(r), ",")), eachrow(M))
end

# GS2SLS: a simulated cross-section on a 20 x 20 lattice, rho = 0.3,
# lambda = 0.4, one endogenous regressor with two excluded instruments.
rng = MersenneTwister(77); side = 20; N = side^2
W = row_standardize(make_rook_weights(side))
x1, z1, z2, e, u = (randn(rng, N) for _ in 1:5)
w1 = 0.7 .* z1 .- 0.5 .* z2 .+ 0.6 .* e .+ 0.6 .* u
B = Matrix(1.0I, N, N) .- 0.4 .* Matrix(W)
y = (Matrix(1.0I, N, N) .- 0.3 .* Matrix(W)) \ (1 .+ x1 .- 0.8 .* w1 .+ B \ e)
write_table("iv400", "y,x1,w1,z1,z2", hcat(y, x1, w1, z1, z2)); write_W("iv400", W)

# A dynamic spatial panel: 15 x 15 lattice, 9 periods after a burn-in of 50,
# gamma = 0.3, eta = 0.1, rho = 0.4, with unit and period effects.
rng = MersenneTwister(78); side = 15; N = side^2; T = 9
W = row_standardize(make_rook_weights(side))
let S = Matrix(1.0I, N, N) .- 0.4 .* Matrix(W), y = zeros(N), a = randn(rng, N), rows = []
    for t in -49:T
        x = randn(rng, N, 2) .+ 0.3 .* a
        y = S \ (0.3 .* y .+ 0.1 .* (W * y) .+ x * [1.0, -0.5] .+ a .+ 0.3 * randn(rng) .+ randn(rng, N))
        t >= 1 && push!(rows, hcat(1:N, fill(t, N), y, x))
    end
    write_table("dynpanel", "unit,period,y,x1,x2", reduce(vcat, rows)); write_W("dynpanel", W)
end
