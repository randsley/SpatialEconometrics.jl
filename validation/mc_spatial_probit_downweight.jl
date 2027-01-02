# Does fit_spatial_probit(...; downweight = true) recover from outlying covariates, and what does it cost on clean data?
#
# y* = (I − ρW)⁻¹(0.2 + 1.5x₁ − 0.5x₂ + ε), kNN-6 on random locations. The first m units are made outlying:
#   outcome   x₁ = x_out and y = 0, the unlikely outcome; the neighbours' y follows from the true x₁;
#   recorded  y is drawn from the true covariates, and then x₁ is recorded as x_out;
#   joint     covariates with correlation 0.9, and the units at (2.3, −2.3), ordinary one at a time, with y = 0.
# A first run, on seeds from 83,000,000, failed D4 and D5: the scatter came from half the sample only, and one outlier in
# five at x₁ = 5 kept some weight (coverage of b₁ down to 0.787). The scatter is now reweighted and the weight reaches 0 at
# 3.5 standard deviations, not 4, both chosen on seeds from 91,000,000. This run uses new seeds. The rules are unchanged:
#   D1  clean normal data: the root mean squared errors of b̂₁ and ρ̂ are at most 1.25 times those without weights;
#   D2  clean normal data: 95% intervals for b₁ and ρ cover in 0.92 to 0.98;
#   D3  the cells marked *: median b̂₁ within 10% of 1.5 and median ρ̂ within 0.05 of ρ;
#   D4  the cells marked *: 95% intervals for b₁ and ρ cover in 0.90 to 0.99;
#   D5  the cells marked *: at least 95% of the outlying units are named in `outlying`;
#   D6  the clean normal cells and those marked *: at most 2% of draws end in an error.
# The other cells have no rule: they show the limits.
# Run (about 3 minutes): julia -t 7 --project=. validation/mc_spatial_probit_downweight.jl
using SpatialEconometrics, LinearAlgebra, SparseArrays, Statistics, Random, Printf, Logging
using StatsAPI: coef, stderror

function draw(seed, n, ρ, kind, x_out, m)
    r = MersenneTwister(seed); W = knn_weights(rand(r, n, 2), 6); X = randn(r, n, 2); i = 1:m
    kind === :lognormal && (X[:, 1] .= exp.(X[:, 1]) .- 1.6); kind === :binary && (X[:, 1] .= X[:, 1] .> 0.5)
    kind === :joint && (X[:, 2] .= 0.9 .* X[:, 1] .+ sqrt(0.19) .* X[:, 2]; X[i, 1] .= 2.3; X[i, 2] .= -2.3)
    kind === :outcome && (X[i, 1] .= x_out)
    y = Float64.((I - ρ * W) \ (0.2 .+ X * [1.5, -0.5] .+ randn(r, n)) .> 0)
    kind in (:outcome, :joint) && (y[i] .= 0.0); kind === :recorded && (X[i, 1] .= x_out)
    return W, X, y
end
function attempt(W, X, y, downweight)
    try
        fitted_model = with_logger(() -> fit_spatial_probit(W, X, y; downweight), NullLogger())
        (; ok = true, θ = coef(fitted_model), se = stderror(fitted_model), share = mean(fitted_model.weights), named = fitted_model.outlying)
    catch e
        e isa ArgumentError || rethrow()
        (; ok = false, θ = fill(NaN, 4), se = fill(NaN, 4), share = NaN, named = Int[])
    end
end
one_draw(c, s) = (data = draw(c.base + s, c.n, c.ρ, c.kind, c.x_out, c.m); (attempt(data..., false), attempt(data..., true)))
cell(c) = (out = Vector{Any}(undef, c.R); Threads.@threads(for s in 1:c.R; out[s] = one_draw(c, s); end); out)
function summary_(v, ρ)
    g = [q for q in v if q.ok]; isempty(g) && return (; fail = 1.0, b = NaN, ρ = NaN, rb = NaN, rρ = NaN, cb = NaN, cρ = NaN)
    col(j) = [q.θ[j] for q in g]; cv(j, t) = mean(abs(q.θ[j] - t) <= 1.959964 * q.se[j] for q in g); rm(j, t) = sqrt(mean(abs2, col(j) .- t))
    (; fail = 1 - length(g) / length(v), b = median(col(2)), ρ = median(col(4)), rb = rm(2, 1.5), rρ = rm(4, ρ), cb = cv(2, 1.5), cρ = cv(4, ρ))
end
function main()
    BLAS.set_num_threads(1); D = trues(6)
    println("Julia ", VERSION, "\n\n                                          |            no weights                    |            downweight = true")
    println("    n    ρ  kind       x_out   m    R     | errors  b̂₁ (rmse)   ρ̂ (rmse)  cover b₁ ρ | errors  b̂₁ (rmse)   ρ̂ (rmse)  cover b₁ ρ | weight left  named")
    for (k, (n, ρ, kind, x_out, m, R, rule)) in enumerate(((300, 0.4, :normal, 0.0, 0, 300, 'c'), (300, 0.8, :normal, 0.0, 0, 300, 'c'), (800, 0.4, :normal, 0.0, 0, 100, 'c'), (300, 0.4, :lognormal, 0.0, 0, 200, ' '), (300, 0.4, :binary, 0.0, 0, 200, ' '),
            (300, 0.4, :outcome, 5.0, 1, 300, '*'), (300, 0.4, :outcome, 5.0, 10, 300, '*'), (300, 0.4, :outcome, 12.0, 10, 300, '*'), (300, 0.8, :outcome, 5.0, 10, 300, '*'), (300, 0.4, :joint, 0.0, 10, 300, '*'), (300, 0.4, :recorded, 5.0, 10, 300, '*'), (300, 0.4, :recorded, 50.0, 1, 300, '*'),
            (300, 0.4, :outcome, 3.0, 10, 200, ' '), (300, 0.4, :outcome, 5.0, 30, 200, ' '), (300, 0.4, :recorded, 50.0, 10, 200, ' ')))
        v = cell((; base = 87_000_000 + 10_000k, n, ρ, kind, x_out, m, R)); a = summary_(first.(v), ρ); d = summary_(last.(v), ρ); g = [q for q in last.(v) if q.ok]
        named = m == 0 || isempty(g) ? NaN : mean(count(<=(m), q.named) / m for q in g); share = isempty(g) ? NaN : mean(q.share for q in g)
        if rule == 'c'
            D[1] &= d.rb <= 1.25a.rb && d.rρ <= 1.25a.rρ; D[2] &= 0.92 <= d.cb <= 0.98 && 0.92 <= d.cρ <= 0.98
        elseif rule == '*'
            D[3] &= abs(d.b / 1.5 - 1) <= 0.1 && abs(d.ρ - ρ) <= 0.05; D[4] &= 0.90 <= d.cb <= 0.99 && 0.90 <= d.cρ <= 0.99; D[5] &= named >= 0.95
        end
        rule == ' ' || (D[6] &= d.fail <= 0.02)
        @printf("%5d  %.1f  %-10s %5.1f  %2d  %3d  %s  | %.3f  %5.2f (%.2f)  %5.2f (%.2f)  %.3f %.3f | %.3f  %5.2f (%.2f)  %5.2f (%.2f)  %.3f %.3f |    %.2f      %.2f\n", n, ρ, kind, x_out, m, R, rule,
                a.fail, a.b, a.rb, a.ρ, a.rρ, a.cb, a.cρ, d.fail, d.b, d.rb, d.ρ, d.rρ, d.cb, d.cρ, share, named); flush(stdout)
    end
    println("\n", join(["D$i $(p ? "pass" : "FAIL")" for (i, p) in enumerate(D)], "   "))
end
main()
