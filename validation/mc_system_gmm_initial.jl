# mc_system_gmm_initial.jl: System GMM when the series does not start at its stationary mean
# (AUDIT 41). Example 06 and testset 5 started y at μ + x + e; mean-stationarity needs μ/(1 − γ),
# which Blundell & Bond's levels moments require. 200 replications per row; N = 100, T = 8,
# max_lag = 3, x independent of μ. Columns: mean and sd of the two-step γ̂ for system and
# difference GMM, and how often Hansen's J rejects system GMM at 5%.
#
# Run: julia --project=. validation/mc_system_gmm_initial.jl > validation/mc_system_gmm_initial_output.txt
using SpatialEconometrics, Distributions, Random, Statistics, Printf
import StatsAPI: coef
function gen(rng, N, T, γ; stationary)
    μ = randn(rng, N); Y = zeros(N, T); X = randn(rng, N, T, 1)
    for i in 1:N
        Y[i, 1] = (stationary ? μ[i] / (1 - γ) : μ[i]) + X[i, 1, 1] + (stationary ? sqrt(0.25/(1-γ^2) + 1/(1-γ^2)) : 1.0) * randn(rng)
    end
    for t in 2:T, i in 1:N
        Y[i, t] = μ[i] + γ * Y[i, t-1] + X[i, t, 1] + 0.5 * randn(rng)
    end
    Y, X
end
for γ in (0.4, 0.8), st in (false, true)
    s = Float64[]; d = Float64[]; j = 0
    for r in 1:200
        Y, X = gen(MersenneTwister(7000 + r), 100, 8, γ; stationary = st)
        ms = fit_dynamic_gmm(SystemGMM(), Y, X; max_lag = 3); md = fit_dynamic_gmm(DifferenceGMM(), Y, X; max_lag = 3)
        push!(s, ms.coef_twostep[1]); push!(d, md.coef_twostep[1]); j += ms.hansen_df > 0 && ccdf(Chisq(ms.hansen_df), ms.hansen_j) < 0.05
    end
    @printf("γ %.1f  start %-14s system %.3f (sd %.3f)   difference %.3f (sd %.3f)   J rejects %.3f\n",
            γ, st ? "stationary" : "example 06", mean(s), std(s), mean(d), std(d), j / 200)
end
