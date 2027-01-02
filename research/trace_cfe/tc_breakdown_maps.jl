# error_breakdown on the Dutch districts and the Portuguese parishes: an illustration, with no rule and no test of a claim.
#
# Fixed before the run: y = log income (2021 for the Dutch map, income_2024 for the Portuguese one); covariates, weights and k from
# tc_surface.jl (k = 16 and 12); merge_basis at min_units 2, 5, 10, 20, 40, all reported, with the refusals; the same weights
# for the errors; max_error = 0.3; X with and without WX at the smallest min_units that is accepted.
#
# Run: julia --project=. research/trace_cfe/tc_breakdown_maps.jl nl   (and pt); joined in tc_breakdown_maps_output.txt
include(joinpath(@__DIR__, "tc_surface.jl"))
const MAP = ARGS[1]
D = load_map(MAP); y = log.(parse.(Float64, D.d[MAP == "nl" ? "income" : "income_2024"])); k = MAP == "nl" ? 16 : 12
println("$MAP: n = $(length(y)), k = $k, log income on ", join(D.vn, ", "))
B = tensor_pspline(D.u, D.v; k).basis
st(s) = isempty(s) ? "empty" : join((@sprintf("[%.3f, %.3f]", a, b) for (a, b) in s), " ∪ ")
function fit(X, τ, name)
    m = merge_basis(B; min_units = τ).basis
    r = try error_breakdown(y, X, D.W; basis = m, max_error = 0.3) catch e
        e isa ArgumentError || rethrow(); println("  min_units $τ, $name: refused (", occursin("leverage", e.msg) ? "leverage above 0.99" : "rank", ")"); return false
    end
    @printf("  min_units %2d, %s: %3d surface columns, K = %d, max leverage %.3f | ρ, independent errors %s | smallest |λ| at ρ = 0: %.3f | ρ, |λ| ≤ 0.3: %s\n",
            τ, name, size(m, 2), r.K, r.max_leverage, st(r.cs_independent), r.breakdown, st(r.cs_allowed)); flush(stdout)
    true
end
ok = [fit(D.X, τ, "X") for τ in (2, 5, 10, 20, 40)]
any(ok) && fit(hcat(D.X, D.W * D.X), (2, 5, 10, 20, 40)[findfirst(ok)], "[X, WX]")
