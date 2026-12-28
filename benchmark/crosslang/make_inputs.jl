# Write the inputs every language reads: input/<case>.csv (y, x1.., cx, cy)
# and input/<case>_W.csv (i, j, w; row-standardised). The files carry 17
# significant digits, so all three languages work from the same numbers.
#
#   julia --project=benchmark benchmark/crosslang/make_inputs.jl
using SpatialEconometrics, SparseArrays, DelimitedFiles, Random, Printf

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
