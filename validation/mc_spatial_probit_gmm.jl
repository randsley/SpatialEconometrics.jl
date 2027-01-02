# Is fit_spatial_probit(...; method = :gmm), the iterated GMM, nearly unbiased at every ρ, and are its intervals right?
#
# y* = (I − ρW)⁻¹(0.2 + b·x₁ − 0.5·x₂ + ε), kNN-6 on random locations; the draws are those of mc_spatial_probit_outlier.jl with
# other seeds. The one-step estimator is fitted to the same data. "Independent" standard errors put Z′diag(u²)Z in place of
# the model's covariance of the moments, as McMillen's gmmprobit does.
# Rules, fixed before the run:
#   G1  clean data, b = 1.5, n ≥ 300: at most 1% of draws end in an error;
#   G2  the same cells: median ρ̂ within 0.03 of ρ, and median b̂₁ within 10% of b;
#   G3  the same cells: 95% Wald intervals for ρ and for b₁ cover in 0.92 to 0.98 of the fits;
#   G4  the same cells with |ρ| ≥ 0.4: the root mean squared error of ρ̂ is below the one-step estimator's;
#   G5  the minimum: started from ρ = 0.7 or −0.5 instead of 0, 99% of fits end within 1e-4 of the same estimate;
#   G6  one outlier (x₁ = 5 or 12, y = 0): at most 2% of draws return b̂₁ ≤ 0 (the true slope is positive).
# The cells with b = 0, b = 6, n = 100 and ten outliers are reported, with no rule.
# Result: G1, G2, G5 and G6 pass.
#   These runs are with the version that warns of an outlier. An earlier one, which refused such data, gave the same verdicts.
#   G4 fails at ρ = −0.4 only: 0.159 against 0.134. The one-step ρ̂ is pulled towards 0 there, which lowers its spread.
#   G3 failed in one cell, n = 800 and ρ = 0.4, where ρ was covered in 0.880 of 100 draws. That is few draws, so the two cells
#   with n = 800 were measured again with more draws and new seeds, the limits unchanged ("recheck"). See the end of the output.
# Run (8 minutes on 4 threads; the recheck 2 to 3 minutes): julia -t 5 --project=. validation/mc_spatial_probit_gmm.jl [recheck]
using SpatialEconometrics, LinearAlgebra, SparseArrays, Statistics, Random, Printf, Logging
using StatsAPI: coef, stderror
const DC = SpatialEconometrics.SpatialDiscreteChoice

function draw(seed, n, b, ρ; x_out = 0.0, m = 0)
    r = MersenneTwister(seed); W = knn_weights(rand(r, n, 2), 6); X = randn(r, n, 2); m > 0 && (X[1:m, 1] .= x_out)
    y = Float64.((I - ρ * W) \ (0.2 .+ X * [b, -0.5] .+ randn(r, n)) .> 0); m > 0 && (y[1:m] .= 0.0)
    W, X, y
end
function attempt(W, X, y, method)
    try
        f = with_logger(() -> fit_spatial_probit(W, X, y; method), NullLogger())
        (; ok = true, θ = coef(f), se = stderror(f), why = "")
    catch e
        e isa ArgumentError || rethrow()
        why = occursin("separation", e.msg) ? "separated" : occursin("did not converge", e.msg) ? "no minimum" : occursin("identify", e.msg) ? "ρ unidentified" : "outlier"
        (; ok = false, θ = fill(NaN, 4), se = fill(NaN, 4), why)
    end
end
# The estimate from other starts, and the standard errors that treat the units as independent.
function extras(W, X, y)
    n = length(y); Xa = hcat(ones(n), X); WX = W * X; Z = Matrix(qr(hcat(Xa, WX, W * WX)).Q); b0 = DC._fit_probit(Xa, y)
    fs = [DC._iterated_probit_gmm(W, Xa, y, Z, b0, 100; ρ0) for ρ0 in (0.0, 0.7, -0.5)]
    G = fs[1].now.G; A = (G'G) \ G'; u = fs[1].now.u
    maximum(norm(f.θ - fs[1].θ, Inf) for f in fs), sqrt.(diag(A * (Z' * (u .^ 2 .* Z)) * A'))
end
cell(f, R) = (out = Vector{Any}(undef, R); Threads.@threads(for s in 1:R; out[s] = f(s); end); [o for o in out])

function main()
    BLAS.set_num_threads(1); base = 61_000_000; g = trues(6)
    println("Julia ", VERSION, "\n\n    n    b     ρ   x_out   m     R  errors | iterated: b̂₁    ρ̂   rmse ρ̂ | one step: b̂₁    ρ̂   rmse ρ̂ | 95% covers: ρ    b₁  | independent: ρ    b₁  | other starts agree | why no fit")
    for (k, (n, b, ρ, xo, m, R)) in enumerate(((300, 1.5, -0.4, 0.0, 0, 500), (300, 1.5, 0.0, 0.0, 0, 500), (300, 1.5, 0.2, 0.0, 0, 500), (300, 1.5, 0.4, 0.0, 0, 500), (300, 1.5, 0.6, 0.0, 0, 500), (300, 1.5, 0.8, 0.0, 0, 500),
                                               (800, 1.5, 0.4, 0.0, 0, 100), (800, 1.5, 0.8, 0.0, 0, 100), (100, 1.5, 0.4, 0.0, 0, 500), (300, 6.0, 0.4, 0.0, 0, 100), (300, 6.0, 0.8, 0.0, 0, 100), (300, 0.0, 0.0, 0.0, 0, 200),
                                               (300, 1.5, 0.4, 3.0, 1, 200), (300, 1.5, 0.4, 5.0, 1, 200), (300, 1.5, 0.4, 12.0, 1, 200), (100, 1.5, 0.4, 12.0, 1, 200), (300, 1.5, 0.4, 5.0, 10, 200)))
        v = cell(R) do s
            d = draw(base + 10_000k + s, n, b, ρ; x_out = xo, m); i = attempt(d..., :gmm)
            (i, attempt(d..., :linearized), i.ok && m == 0 && s <= 100 ? extras(d...) : (NaN, fill(NaN, 4)))
        end
        it = [q[1] for q in v if q[1].ok]; one_ = [q[2] for q in v if q[2].ok]; ex = [(q[1], q[3]) for q in v if !isnan(q[3][1])]
        md(V, j) = isempty(V) ? NaN : median(q.θ[j] for q in V); rm(V) = isempty(V) ? NaN : sqrt(mean((q.θ[4] - ρ)^2 for q in V))
        cv(j, t) = isempty(it) ? NaN : mean(abs(q.θ[j] - t) <= 1.959964 * q.se[j] for q in it)
        ci(j, t) = isempty(ex) ? NaN : mean(abs(q.θ[j] - t) <= 1.959964 * e[2][j] for (q, e) in ex)
        fail = 1 - length(it) / R; agree = isempty(ex) ? NaN : mean(e[1] <= 1e-4 for (_, e) in ex); why = [q[1].why for q in v if !q[1].ok]
        if m == 0 && b == 1.5 && n >= 300
            g[1] &= fail <= 0.01; g[2] &= abs(md(it, 4) - ρ) <= 0.03 && abs(md(it, 2) / b - 1) <= 0.1
            g[3] &= 0.92 <= cv(4, ρ) <= 0.98 && 0.92 <= cv(2, b) <= 0.98; abs(ρ) >= 0.4 && (g[4] &= rm(it) < rm(one_)); g[5] &= agree >= 0.99
        end
        m == 1 && xo >= 5 && (g[6] &= count(q -> q.θ[2] <= 0, it) / R <= 0.02)
        @printf("%5d  %.1f  %4.1f  %5.1f  %2d  %4d  %.3f  |         %6.2f  %5.2f   %.3f  |         %6.2f  %5.2f   %.3f  |          %.3f  %.3f |           %.2f  %.2f  |       %.2f         | %s\n", n, b, ρ, xo, m, R, fail,
                md(it, 2), md(it, 4), rm(it), md(one_, 2), md(one_, 4), rm(one_), cv(4, ρ), cv(2, b), ci(4, ρ), ci(2, b), agree, join(["$w $(count(==(w), why))" for w in unique(why)], ", ")); flush(stdout)
    end
    println("\n", join(["G$i $(p ? "pass" : "FAIL")" for (i, p) in enumerate(g)], "   "))
end
function recheck()
    BLAS.set_num_threads(1); println("\nRecheck of G3 at n = 800, new seeds\n  ρ       R   covers ρ   covers b₁   mean se/sd: ρ   b₁   median ρ̂")
    for (k, (ρ, R)) in enumerate(((0.4, 1000), (0.8, 500)))
        v = [q for q in cell(s -> attempt(draw(67_000_000 + 10_000k + s, 800, 1.5, ρ)..., :gmm), R) if q.ok]
        cv(j, t) = mean(abs(q.θ[j] - t) <= 1.959964 * q.se[j] for q in v); rt(j) = mean(q.se[j] for q in v) / std(q.θ[j] for q in v)
        ok = length(v) >= 0.99R && 0.92 <= cv(4, ρ) <= 0.98 && 0.92 <= cv(2, 1.5) <= 0.98
        @printf("  %.1f  %4d   %.3f      %.3f       %.2f            %.2f   %.2f   %s\n", ρ, R, cv(4, ρ), cv(2, 1.5), rt(4), rt(2), median(q.θ[4] for q in v), ok ? "pass" : "FAIL"); flush(stdout)
    end
end
"recheck" in ARGS ? recheck() : main()
