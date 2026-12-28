# Our side: estimates (accuracy) or seconds (timing) for one case.
#   julia --project=benchmark -t 1 run_julia.jl accuracy columbus
#   julia --project=benchmark -t 1 run_julia.jl timing lattice900
using SpatialEconometrics, SparseArrays, LinearAlgebra, DelimitedFiles, Random, Printf
const SA = SpatialEconometrics.SpatialEconometricsPrototype.StatsAPI   # not re-exported by the package
mode, case = ARGS
BLAS.set_num_threads(1)

d, h = readdlm(joinpath(@__DIR__, "input", case * ".csv"), ','; header = true)
d = Matrix{Float64}(d)
# const, so that a first call compiles for these types and not for Any.
const y = d[:, 1]; const X = d[:, 2:end-2]; const xy = d[:, end-1:end]
const N, K = size(X)
e, _ = readdlm(joinpath(@__DIR__, "input", case * "_W.csv"), ','; header = true)
const W = sparse(Int.(e[:, 1]), Int.(e[:, 2]), Float64.(e[:, 3]), N, N)

mkpath(joinpath(@__DIR__, "results"))
io = open(joinpath(@__DIR__, "results", "$(mode)_$(case)_julia.csv"), "w")
println(io, "model,class,quantity,value")
put(model, class, q, v) = println(io, join((model, class, q, @sprintf("%.17g", v)), ","))
rng() = MersenneTwister(1)

function put_fit(model, m, names; est = "est", se = "se")
    for (n, b, s) in zip(names, SA.coef(m), SA.stderror(m))
        put(model, est, n, b); put(model, se, n, s)
    end
    est == "est" && (put(model, "loglik", "loglik", m.loglik); put(model, "s2", "s2", m.sigma2))
end
x = ["x$k" for k in 1:K]; wx = "W_" .* x; c = "const"

if mode == "accuracy"
    put_fit("SAR", fit_spatial(SAR(), W, X, y; rng = rng()), [c; x; "rho"])
    put_fit("SDM", fit_spatial(SDM(), W, X, y; rng = rng()), [c; x; wx; "rho"])
    put_fit("SEM", fit_spatial_error(W, X, y; rng = rng()), [c; x; "lambda"])
    put_fit("SDEM", fit_sdem(W, X, y; rng = rng()), [c; x; wx; "lambda"])
    put_fit("SAC", fit_sac(W, W, X, y; rng = rng()), [c; x; "rho"; "lambda"])
    s = fit_slx(W, X, y)
    for (n, b, v) in zip([c; x; wx], SA.coef(s), SA.stderror(s))
        put("SLX", "stat", n, b); put("SLX", "stat", "se_" * n, v)
    end
    for (v, name) in ((SAR(), "SAR"), (SDM(), "SDM"))
        f = spatial_effects(fit_spatial(v, W, X, y; rng = rng()))
        for k in 1:K
            put(name, "effects", "direct_x$k", f.direct[k])
            put(name, "effects", "indirect_x$k", f.indirect[k])
            put(name, "effects", "total_x$k", f.total[k])
        end
    end
    I = moran_global(y, W)
    for (q, v) in (("I", I.I_stat), ("E", I.E_I), ("Var", I.Var_I), ("z", I.z_stat))
        put("Moran", "stat", q, v)
    end
    t = lm_tests(y, hcat(ones(N), X), W)
    for q in (:lag, :error, :robust_lag, :robust_error)
        put("LM", "stat", string(q), getproperty(t, q).stat)
    end
    put_fit("SEM-GMM", fit_spatial_error(W, X, y; estimator = :gmm), [c; x; "lambda"];
            est = "gmm_est", se = "gmm_se")
    if case == "columbus"
        for (name, bw, ker) in (("GWR-gaussian-fixed", FixedBandwidth(10.0), GaussianKernel()),
                                ("GWR-bisquare-adaptive", AdaptiveBandwidth(30), BisquareKernel()))
            m = fit_gwr(X, y, xy; bandwidth = bw, kernel = ker)
            for k in 1:K+1, i in 1:N
                put(name, "gwr_b", "k$(k)_i$i", m.coef_local[i, k])
                put(name, "gwr_se", "k$(k)_i$i", m.se_local[i, k])
            end
            put(name, "gwr_fit", "trS", m.hat_trace)
            put(name, "gwr_fit", "sigma2", m.sigma2)
            put(name, "gwr_fit", "AICc", m.AICc + N * log(2pi))
        end
    end
else
    fits = ["SAR" => () -> fit_spatial(SAR(), W, X, y; rng = rng()),
            "SDM" => () -> fit_spatial(SDM(), W, X, y; rng = rng()),
            "SEM" => () -> fit_spatial_error(W, X, y; rng = rng()),
            "GWR" => () -> fit_gwr(X, y, xy; bandwidth = AdaptiveBandwidth(100))]
    for (name, f) in fits
        first_call = @elapsed f()          # compile latency included
        GC.gc()
        put(name, "seconds", "first", first_call)
        put(name, "seconds", "min", minimum(@elapsed(f()) for _ in 1:5))
    end
end
close(io)
