# Does root_rho cover with a merged basis (merge_basis) on an irregular region?
#
# Region: the triangle u + v ≤ 1 of a jittered 40 × 40 grid, with the box's corners (n about 800), kNN-6,
# tensor_pspline k = 12 merged at min_units = 5, 10, 20. ρ₀ = 0.4, variance ratio up to e³, normal and χ²₃ errors,
# R = 1000 per cell (MC se 0.007).
#   "in span": f is the merged basis's own fit of a smooth surface plus 0.5x;
#   "outside": f is the smooth surface itself, sin(2πu)cos(πv) + 0.5x.
#
# Rules, fixed before the run:
#   (1) in span: the test-inversion set covers ρ₀ in 0.93 to 0.98 of draws in every cell;
#   (2) every cell runs: no fit refused, largest leverage below 0.9.
# "Outside" is reported without a rule. So is the unmerged basis, which root_rho is expected to refuse.
#
# Part 2 was added after part 1 had passed, because a unit test failed: part 1's errors are large, which hides the
# cost of merging too much. n about 300, k = 10, f = sin(2πu) + 0.5x, homoskedastic normal errors with sd 0.5 and 1,
# min_units = 2, 4, 8, 16, R = 300 (MC se 0.013 at 0.95). No rule: its first run had been seen when it was written.
#
# Run, for PART in 1 (8 minutes on 5 threads), 2 (half a minute):
#   julia -t 5 --project=. validation/mc_merge_basis.jl PART; the two outputs are joined in mc_merge_basis_output.txt.
using SpatialEconometrics, LinearAlgebra, SparseArrays, Statistics, Random, Printf
covers(rs, ρ) = mean(any(lo <= ρ <= hi for (lo, hi) in r.cs) for r in rs)

function part1()
    rng = MersenneTwister(20270105); g = 40; R = 1000; ρ0 = 0.4
    P = (hcat(repeat(0:g-1, inner = g), repeat(0:g-1, outer = g)) .+ rand(rng, g^2, 2)) ./ g
    P = vcat(P[P[:, 1] .+ P[:, 2] .<= 1, :], [0.0 1.0; 1.0 0.0]); n = size(P, 1)
    W = knn_weights(P, 6); x = randn(rng, n); X = reshape(x, :, 1); F = lu(sparse(I - ρ0 * W))
    B = tensor_pspline(P[:, 1], P[:, 2]; k = 12).basis
    s = sin.(2π .* P[:, 1]) .* cos.(π .* P[:, 2]); σ = sqrt.(exp.(1.5 .* (2 .* (P[:, 1] .+ P[:, 2]) .- 1)))
    println("Julia ", VERSION, "; n = $n, ", count(iszero, vec(sum(B, dims = 1))), " of 144 columns with no unit")
    println("unmerged: ", try root_rho(F \ (s .+ σ .* randn(rng, n)), X, W; basis = B); "ACCEPTED" catch e; "refused ($(typeof(e)))" end)
    println("\nmin_units  columns  max leverage | f        errors | CS covers  Wald covers  mean ρ̂   mean SE  sd ρ̂   no root")
    ok1 = ok2 = true
    for τ in (5, 10, 20)
        m = merge_basis(B; min_units = τ).basis
        for (fn, f) in (("in span", m * (m \ s) .+ 0.5 .* x), ("outside", s .+ 0.5 .* x)), law in (:normal, :chisq)
            E = σ .* (law === :normal ? randn(rng, n, R) : (sum(abs2, randn(rng, n, R, 3), dims = 3)[:, :, 1] .- 3) ./ sqrt(6))
            Y = F \ (f .+ E); rs = Vector{RootRhoResult{Float64}}(undef, R)
            Threads.@threads for i in 1:R; rs[i] = root_rho(Y[:, i], X, W; basis = m); end
            cs = mean(any(lo <= ρ0 <= hi for (lo, hi) in r.cs) for r in rs); fd = filter(r -> r.root_found, rs)
            wald = mean(r.ci_wald[1] <= ρ0 <= r.ci_wald[2] for r in fd); lev = rs[1].max_leverage
            fn == "in span" && (ok1 &= 0.93 <= cs <= 0.98); ok2 &= lev < 0.9
            @printf("%6d     %4d     %.3f        | %-8s %-6s | %.3f      %.3f        %.3f     %.3f    %.3f   %d\n", τ, size(m, 2), lev, fn, law, cs,
                    wald, mean(r.rho for r in fd), mean(r.se for r in fd), std([r.rho for r in fd]), R - length(fd))
            flush(stdout)
        end
    end
    println("\nRules: (1) $(ok1 ? "pass" : "FAIL")  (2) $(ok2 ? "pass" : "FAIL")")
end

function part2()
    rng = MersenneTwister(55_001); g = 24; R = 300; ρ0 = 0.4
    P = (hcat(repeat(0:g-1, inner = g), repeat(0:g-1, outer = g)) .+ rand(rng, g^2, 2)) ./ g
    P = vcat(P[P[:, 1] .+ P[:, 2] .<= 1, :], [0.0 1.0; 1.0 0.0]); n = size(P, 1)
    W = knn_weights(P, 6); x = randn(rng, n); X = reshape(x, :, 1); F = lu(sparse(I - ρ0 * W))
    B = tensor_pspline(P[:, 1], P[:, 2]; k = 10).basis; s = sin.(2π .* P[:, 1])
    println("\nPart 2: n = $n, k = 10, R = $R\nmin_units  columns  max leverage | error sd  f        rms(f − fit)/sd | CS covers  mean ρ̂  sd ρ̂")
    for τ in (2, 4, 8, 16), σ in (0.5, 1.0)
        m = merge_basis(B; min_units = τ).basis; fit = m * (m \ s)
        for (fn, f) in (("in span", fit), ("outside", s))
            rs = [root_rho(F \ (0.5 .* x .+ f .+ σ .* randn(rng, n)), X, W; basis = m) for _ in 1:R]
            fd = [r.rho for r in rs if r.root_found]
            @printf("%6d     %4d     %.3f        | %.1f       %-8s %.3f           | %.3f      %.3f    %.3f\n", τ, size(m, 2), rs[1].max_leverage,
                    σ, fn, norm(s - fit) / sqrt(n) / σ, covers(rs, ρ0), mean(fd), std(fd))
        end
    end
end
ARGS == ["1"] ? part1() : ARGS == ["2"] ? part2() : error("give the part: 1 or 2")
