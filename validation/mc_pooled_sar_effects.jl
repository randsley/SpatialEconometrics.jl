# mc_pooled_sar_effects.jl: is a pooled (NoFE) SAR panel fit consistent when the unit effects are
# unrelated to X? (AUDIT 41.) 200 replications per row; rook lattices N = 49, 196, 400; T = 5;
# ρ = 0.4, β = (1, −0.5), unit-variance errors, μ ~ N(0, s²) with s = 0 or 2, independent of X.
# Columns: mean pooled β̂ and ρ̂, sd of ρ̂, how often the pooled 95% interval for ρ covers 0.4,
# and the IndivFE means for comparison.
#
# Run: julia --project=. validation/mc_pooled_sar_effects.jl > validation/mc_pooled_sar_effects_output.txt
using SpatialEconometrics, LinearAlgebra, SparseArrays, Random, Statistics, Printf
import StatsAPI: coef, stderror
for (L, T) in ((7, 5), (14, 5), (20, 5))
    N = L^2; W = make_rook_weights(L); S = lu(sparse(1.0I, N, N) - 0.4 * W)
    for sm in (0.0, 2.0)
        P = zeros(200, 3); F = zeros(200, 3); cov = 0
        for r in 1:200
            rng = MersenneTwister(5000 + r); X = randn(rng, N * T, 2); mu = sm .* randn(rng, N)
            y = vcat([S \ (mu .+ X[((t-1)*N+1):(t*N), :] * [1.0, -0.5] .+ randn(rng, N)) for t in 1:T]...)
            mp = fit_spatial_panel(SAR(), NoFE(), W, X, y, N, T)
            mf = fit_spatial_panel(SAR(), IndivFE(), W, X, y, N, T)
            P[r, :] = [coef(mp)[2], coef(mp)[3], mp.rho]; F[r, :] = [coef(mf)[1], coef(mf)[2], mf.rho]
            cov += abs(mp.rho - 0.4) <= 1.96 * stderror(mp)[end]
        end
        @printf("N %3d T %d sd(mu) %.0f | pooled b1 %.3f b2 %.3f rho %.3f (sd %.3f, 95%% covers %.2f) | IndivFE b1 %.3f b2 %.3f rho %.3f\n",
                N, T, sm, mean(P[:,1]), mean(P[:,2]), mean(P[:,3]), std(P[:,3]), cov/200, mean(F[:,1]), mean(F[:,2]), mean(F[:,3]))
    end
end
