# Our side of the panel and gravity cases:
#   julia --project=benchmark -t 1 run_julia_panel_gravity.jl
using SpatialEconometrics, SparseArrays, LinearAlgebra, DelimitedFiles, Printf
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

results("panel") do put
    d, e = table("panel.csv"), table("panel_W.csv")
    N = Int(maximum(d[:, 1])); T = size(d, 1) ÷ N
    y, X = d[:, 3], d[:, 4:5]
    W = sparse(Int.(e[:, 1]), Int.(e[:, 2]), e[:, 3], N, N)
    x, wx = ["x1", "x2"], ["W_x1", "W_x2"]
    function out(model, m, names; shrink = 1.0, ll = true)
        put(model, "est", names, SA.coef(m)); put(model, "se", names, SA.stderror(m) .* sqrt(shrink))
        put(model, "s2", ["s2"], [m.sigma2 * shrink]); ll && put(model, "loglik", ["loglik"], [m.loglik])
    end
    raw = DirectQML(bias_correct = false)
    out("PSAR-direct", fit_spatial_panel(SAR(), IndivFE(), W, X, y, N, T; approach = raw), [x; "rho"])
    out("PSDM-direct", fit_spatial_panel(SDM(), IndivFE(), W, X, y, N, T; approach = raw), [x; wx; "rho"])
    out("PSEM-direct", fit_spatial_error(IndivFE(), W, X, y, N, T), [x; "lambda"]; shrink = (T - 1) / T, ll = false)
    for (fe, tag) in ((IndivFE(), "unit"), (TwoWayFE(), "twoway"))
        out("PSAR-LY-$tag", fit_spatial_panel(SAR(), fe, W, X, y, N, T), [x; "rho"])
        out("PSDM-LY-$tag", fit_spatial_panel(SDM(), fe, W, X, y, N, T), [x; wx; "rho"])
        out("PSEM-LY-$tag", fit_spatial_error(fe, W, X, y, N, T), [x; "lambda"])
    end
end

results("gravity") do put
    d = table("gravity.csv"); o, t = Int.(d[:, 1]), Int.(d[:, 2])
    for (v, fam) in ((PoissonGravity(), "PPML"), (NegBinGravity(), "NB")),
        (fe, tag) in ((BilateralFE(), "both"), (OriginFE(), "origin"), (DestinationFE(), "dest"))
        m = fit_gravity(v, d[:, 3], d[:, 4:5], o, t; fe = fe)
        m.converged || error("$fam $tag did not converge")
        put("$fam-$tag", "glm_est", ["x1", "x2"], SA.coef(m)); put("$fam-$tag", "glm_se", ["x1", "x2"], SA.stderror(m))
        put("$fam-$tag", "glm_fit", ["loglik", "deviance"], [m.loglik, m.deviance])
        fam == "NB" && put("$fam-$tag", "glm_fit", ["alpha"], [m.alpha])
    end
end
