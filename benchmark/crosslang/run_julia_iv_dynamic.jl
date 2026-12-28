# Our side of the GS2SLS and dynamic-panel cases:
#   julia --project=benchmark -t 1 run_julia_iv_dynamic.jl
using SpatialEconometrics, SparseArrays, LinearAlgebra, DelimitedFiles, Random, Printf
const SA = SpatialEconometrics.SpatialEconometricsPrototype.StatsAPI
BLAS.set_num_threads(1)
table(f) = Matrix{Float64}(readdlm(joinpath(@__DIR__, "input", f), ','; header = true)[1])
function results(body, case)
    open(joinpath(mkpath(joinpath(@__DIR__, "results")), "accuracy_$(case)_julia.csv"), "w") do io
        println(io, "model,class,quantity,value")
        body((model, class, qs, vs) -> foreach(zip(qs, vs)) do (q, v)
            println(io, join((model, class, q, @sprintf("%.17g", v)), ","))
        end)
    end
end
weights(name, N) = (e = table(name * "_W.csv"); sparse(Int.(e[:, 1]), Int.(e[:, 2]), e[:, 3], N, N))

results("iv400") do put
    d = table("iv400.csv"); N = size(d, 1); W = weights("iv400", N)
    two(A) = vcat(zero(A), A)              # the first of two periods is dropped
    names = ["rho", "const", "x1", "w1", "lambda"]
    for (err, tag) in ((:homoskedastic, "hom"), (:heteroskedastic, "het"))
        m = fit_gs2sls_panel(NoFE(), W, two(hcat(ones(N), d[:, 2])), two(d[:, 3:3]), two(d[:, 4:5]),
                             two(d[:, 1]), N, 2; errors = err)
        for (kind, est, se) in (("pkg", "pkg_est", "pkg_se"), ("parts", "iv_est", "iv_se"))
            put("SARAR-$tag-$kind", est, names, SA.coef(m)); put("SARAR-$tag-$kind", se, names, SA.stderror(m))
        end
        put("SARAR-$tag-parts", "iv_stat", ["overid", "sigma2"], [m.sargan_stat, m.sigma2])
    end
end

results("dynpanel") do put
    d = table("dynpanel.csv"); N = Int(maximum(d[:, 1])); T = size(d, 1) ÷ N; W = weights("dynpanel", N)
    Y = reshape(d[:, 3], N, T); X3 = cat(reshape(d[:, 4], N, T), reshape(d[:, 5], N, T); dims = 3)
    g = ["y_lag", "x1", "x2"]
    for (v, tag) in ((DifferenceGMM(), "diff"), (SystemGMM(), "sys")), c in (false, true)
        m = fit_dynamic_gmm(v, Y, X3; max_lag = 3, collapsed = c); name = "GMM-$tag" * (c ? "-collapsed" : "")
        put(name, "dyn_est", g, m.coef_twostep); put(name, "dyn_se", g, sqrt.(diag(m.vcov_windmeijer)))
        put(name, "dyn_stat", "one_" .* g, m.coef_onestep)
        put(name, "dyn_stat", "one_se_" .* g, sqrt.(diag(m.vcov_onestep)))
        put(name, "dyn_stat", "naive_se_" .* g, sqrt.(diag(m.vcov_naive)))
        put(name, "dyn_stat", ["J", "df", "ar1", "ar2"], [m.hansen_j, m.hansen_df, m.ar1_z, m.ar2_z])
    end
    s = ["y_lag", "Wy_lag", "x1", "x2", "rho"]
    for (fe, tag) in ((IndivFE(), "unit"), (TwoWayFE(), "twoway"))
        m = fit_dynamic_spatial_panel(SAR(), fe, W, d[:, 4:5], d[:, 3], N, T; n_bias_probes = 20_000, rng = MersenneTwister(1))
        for q in ("pkg", "parts")
            put("DSAR-$tag-$q", q == "pkg" ? "pkg_est" : "qml_est", s, SA.coef(m))
            put("DSAR-$tag-$q", q == "pkg" ? "pkg_se" : "qml_se", s, SA.stderror(m))
        end
        put("DSAR-$tag-pkg", "qml_raw", s, m.coef_uncorrected)
    end
end
