# Hold results/*.csv against rules.jl. Exits 1 if a rule fails
# without an established cause.
#   julia benchmark/crosslang/compare.jl
using DelimitedFiles, Printf
include("rules.jl")
const RES = joinpath(@__DIR__, "results")
function load(mode, case, lang)
    path = joinpath(RES, "$(mode)_$(case)_$(lang).csv")
    isfile(path) || return nothing
    a = readdlm(path, ',', String)
    return Dict((a[i, 1], a[i, 2], a[i, 3]) => parse(Float64, a[i, 4]) for i in 2:size(a, 1))
end
const NS = Dict("columbus" => 49, "municipalities" => 278, "lattice900" => 900,
                "parishes" => 2882, "lattice6400" => 6400, "panel" => 278, "gravity" => 0,
                "iv400" => 400, "dynpanel" => 225)

# Failures whose cause is established (README.md, "What fails, and why"). They
# are still printed as failures of the rule; only the exit code ignores them.
const EXPLAINED = [
    (m = "GWR-gaussian-fixed", c = r"gwr_se", l = "R",    why = "GWmodel: another sigma2"),
    (m = "GWR-bisquare-adaptive", c = r"gwr_se", l = "R", why = "GWmodel: another sigma2"),
    (m = "SEM-GMM", c = r"gmm_", l = "R",                why = "sphet: another second step"),
    (m = "SEM-GMM", c = r"gmm_se", l = "PySAL",          why = "HC3 against the plain sandwich (beta)"),
    (m = "DSAR-unit-pkg", c = r"qml_raw|pkg_est", l = "R",   why = "SDPDmod: rho off its optimum, infinite sum"),
    (m = "DSAR-twoway-pkg", c = r"qml_raw|pkg_est", l = "R", why = "SDPDmod: rho off its optimum, infinite sum"),
    (m = "PSAR-direct", c = r"^loglik$", l = "PySAL",    why = "spreg omits a constant"),
    (m = "PSDM-direct", c = r"^loglik$", l = "PySAL",    why = "spreg omits a constant"),
    (m = "PSAR-direct", c = r"^se$", l = "PySAL",        why = "T against T - 1 periods in the trace terms"),
    (m = "PSDM-direct", c = r"^se$", l = "PySAL",        why = "T against T - 1 periods in the trace terms"),
]
explain(model, class, label) = [x.why for x in EXPLAINED
    if x.m == model && occursin(x.c, class) && x.l in ("", label)]

function accuracy()
    failures = 0; checks = 0; unexplained = 0
    println("| case | model | class | against | compared | worst at | discrepancy | rule | |\n|---|---|---|---|---|---|---|---|---|")
    for case in ("columbus", "municipalities", "parishes", "panel", "gravity", "iv400", "dynpanel"), (lang, label) in (("r", "R"), ("python", "PySAL"))
        case in ("gravity", "dynpanel") && lang == "python" && continue      # R only
        ours, theirs = load("accuracy", case, "julia"), load("accuracy", case, lang)
        (isnothing(ours) || isnothing(theirs)) && error("missing accuracy results for $case ($lang)")
        lost = setdiff(keys(theirs), keys(ours))
        isempty(lost) || error("$case, $lang: quantities we did not compute: $lost")
        for (model, class) in sort(unique((k[1], k[2]) for k in keys(theirs)))
            qs = [k[3] for k in keys(theirs) if k[1] == model && k[2] == class]
            function disc(q)
                a, b = ours[(model, class, q)], theirs[(model, class, q)]
                class == "est" && return abs(a - b) / theirs[(model, "se", q)]
                class == "gmm_est" && return abs(a - b) / theirs[(model, "gmm_se", q)]
                class == "glm_est" && return abs(a - b) / theirs[(model, "glm_se", q)]
                class == "pkg_est" && return abs(a - b) / ours[(model, "pkg_se", q)]
                class == "iv_est" && return abs(a - b) / theirs[(model, "iv_se", q)]
                class == "dyn_est" && return abs(a - b) / theirs[(model, "dyn_se", q)]
                class == "qml_raw" && return abs(a - b) / theirs[(model, "pkg_se", q)]
                class == "qml_est" && return abs(a - b) / theirs[(model, "qml_se", q)]
                class == "loglik" && return abs(a - b)
                if class == "gwr_b"
                    col = first(split(q, "_"))
                    return abs(a - b) / maximum(abs(theirs[(model, class, r)]) for r in qs if startswith(r, col * "_"))
                end
                return abs(a - b) / abs(b)
            end
            v, i = findmax(disc, qs)
            tol = tolerance(class, model, NS[case]); ok = v <= tol
            why = explain(model, class, label)
            checks += 1; failures += !ok; unexplained += !ok && isempty(why)
            @printf("| %s | %s | %s | %s | %d | %s | %.1e | %.0e | %s |\n", case, model, class, label,
                    length(qs), qs[i], v, tol, ok ? "ok" : "**FAIL** " * (isempty(why) ? "(unexplained)" : only(why)))
        end
    end
    println("\n", checks - failures, " of ", checks, " rules hold; ", unexplained, " of the failures unexplained.")
    return unexplained
end

function timing()
    println("\n| case | N | model | Julia (s) | Julia, first call (s) | R (s) | PySAL (s) |\n|---|---|---|---|---|---|---|")
    for case in ("lattice900", "parishes", "lattice6400")
        j, r, p = (load("timing", case, l) for l in ("julia", "r", "python"))
        any(isnothing, (j, r, p)) && (println("| $case | | not run | | | | |"); continue)
        for m in ("SAR", "SDM", "SEM", "GWR")
            @printf("| %s | %d | %s | %.3f | %.2f | %.3f | %.3f |\n", case, NS[case], m,
                    j[(m, "seconds", "min")], j[(m, "seconds", "first")], r[(m, "seconds", "min")], p[(m, "seconds", "min")])
        end
    end
end
f = accuracy(); timing()
exit(f == 0 ? 0 : 1)
