# mc_hausman_order.jl: spatial_hausman_test between an IndivFE and a NoFE SAR panel fit, in both
# argument orders, as the unit effects grow (AUDIT 40, the Hausman row; the table in the
# spatial_hausman_test docstring). 250 replications per row; N = 49 (7×7 rook), T = 5, ρ = 0.4,
# β = (1, −0.5), unit-variance errors, unit effects μ ~ N(0, s²) unrelated to X.
#
# Run: julia --project=. validation/mc_hausman_order.jl > validation/mc_hausman_order_output.txt
using SpatialEconometrics, LinearAlgebra, SparseArrays, Random, Printf
L = 7; N = L^2; T = 5; NT = N * T
W = make_rook_weights(L); S = lu(sparse(1.0I, N, N) - 0.4 * W)
for sm in (0.0, 0.25, 0.5, 1.0, 2.0)
    nanA = 0; rejA = 0; nanB = 0; rejB = 0; R = 250
    for r in 1:R
        rng = MersenneTwister(9000 + r)
        X = randn(rng, NT, 2); mu = sm .* randn(rng, N)
        y = vcat([S \ (mu .+ X[((t-1)*N+1):(t*N), :] * [1.0, -0.5] .+ randn(rng, N)) for t in 1:T]...)
        mf = fit_spatial_panel(SAR(), IndivFE(), W, X, y, N, T; varnames = ["a", "b"])
        mp = fit_spatial_panel(SAR(), NoFE(), W, X, y, N, T; varnames = ["a", "b"])
        a = spatial_hausman_test(mf, mp); b = spatial_hausman_test(mp, mf)
        isnan(a.stat) ? (nanA += 1) : (rejA += a.p_value < 0.05)
        isnan(b.stat) ? (nanB += 1) : (rejB += b.p_value < 0.05)
    end
    @printf("sd(mu) %.2f | (IndivFE, NoFE): NaN %3d, reject %3d of computable | (NoFE, IndivFE): NaN %3d, reject %3d of computable\n",
            sm, nanA, rejA, nanB, rejB)
end
