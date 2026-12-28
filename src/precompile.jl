# Compile the common fits when the package is installed, so that the first one
# in a session does not wait for the compiler. The data are a 5 x 5 lattice:
# only the types matter. Each size-dependent route is taken once, by way of
# `max_exact_n`. The fits are called as a user calls them, without `rng`: the
# type of the generator is part of what gets compiled. They draw from the
# precompiling process, never from a session.
using PrecompileTools: @setup_workload, @compile_workload

@setup_workload begin
    L = 5; N = L^2; T_per = 3
    rng = MersenneTwister(1)
    xy = hcat(repeat(1.0:L, L), repeat(1.0:L; inner = L))
    X = randn(rng, N, 2)
    e = randn(rng, N)
    Xp = randn(rng, N * T_per, 2)
    yp = Xp * [1.0, -0.5] .+ randn(rng, N * T_per)
    @compile_workload begin
        W = row_standardize(make_rook_weights(L))
        y = (sparse(1.0I, N, N) - 0.4 .* W) \ (X * [1.0, -0.5] .+ e)
        for v in (SAR(), SDM()), n in (1000, 0)
            m = n == 1000 ? fit_spatial(v, W, X, y) : fit_spatial(v, W, X, y; max_exact_n = n)
            sprint(show, m)
            sprint(show, spatial_effects(m))
        end
        for n in (1000, 0)
            sprint(show, n == 1000 ? fit_spatial_error(W, X, y) : fit_spatial_error(W, X, y; max_exact_n = n))
        end
        sprint(show, fit_spatial_panel(SAR(), TwoWayFE(), W, Xp, yp, N, T_per))
        sprint(show, fit_gwr(X, y, xy; bandwidth = AdaptiveBandwidth(15)))
        sprint(show, moran_global(y, W))
        sprint(show, lm_tests(y, hcat(ones(N), X), W))
    end
end
