# Monte Carlo for root_rho's bias-aware interval with the smoother as the pilot and the class on a
# reference basis (THEORY.md, Lemma 14 and Proposition 7‴), through the released function, with λ
# chosen by the interval's length.
#
# Why: on an irregular region [X, basis] is rank-deficient, so only the smoother pilot runs
# (validation/mc_root_rho_pilot.jl); and a real f is not in span(basis), so the class belongs on a
# finer reference basis (validation/mc_root_rho_reference.jl). Until 2026-12-03 the two could not
# be combined. Lemma 14 combines them: the pilot's shrinkage moves into the quadratic term (no ω_p)
# and Lemma 13's constant is taken over the reference class (r̃_p = ‖M_pZ̃Ñ′‖).
#
# Design A, the irregular region (mc_root_rho_pilot.jl's): n = 900 uniform on the triangle
# u + v ≤ 1, kNN-6 W, x unpenalised as X, f = x + a·sin(2πu)cos(πv), normal errors with
# variances exp(3(u + v − 1)) scaled to mean 1, ρ₀ = 0.4. Estimation basis
# tensor_pspline(u, v; k), reference tensor_pspline(u, v; k = 30), both over the bounding box;
# ℛ̃* = basis_roughness(g, u, v; k = 30) for the true surface g. λ on 10^(-2:0.5:2), the pilot
# forced to pilot = :penalised at λ_p = 0.01 (the default, the smallest λ). R = 300 per cell.
#   1. k = 15, a = 4, ℛ̃*      2. k = 15, a = 1, ℛ̃*      3. k = 15, a = 4, 4ℛ̃*
#   4. k = 6,  a = 4, ℛ̃*      (a coarse basis: the remainder f − span(Z) is large)
#   5. (power) k = 6, a = 4, no reference, the same ℛ = ℛ̃* as cell 4: the class on the
#      estimation basis, which a rough f leaves, so only the reference differs from cell 4.
#      (Changed after a smoke run at R = 2, before any real run: the first plan stated ℛ by
#      basis_roughness(f, basis, penalty; X), which on this rank-deficient basis gave ℛ = 1438,
#      a least-squares fit blown up by near-empty basis functions, so the cell would not have
#      tested the reference. The criteria are unchanged.)
# Design B, the square (mc_root_rho_reference.jl's draw of locations, n = 900 on [0, 1]²), where
# [X, basis] has full rank and both pilots run: k = 15, a = 4, ℛ̃*, reference k = 30,
#   6p. pilot = :projection and 6s. pilot = :penalised, on the same draws.
#
# Pass criteria (set before the run, 2026-12-03):
# (1) cells 1–4 and 6s cover within 0.93–1.00 (the reference class is conservative: Lemma 5's
#     cells covered 0.977–1.000);
# (2) cell 5 covers below 0.90 (the reference is doing work).
# Reported, not criteria: half-lengths; cell 6s's half-length against 6p's; the λ picks; the
# units left out of 𝒪.
#
# Run:    julia -t 14 --project=. validation/mc_root_rho_pilot_reference.jl [R]   (R = 300)
# Output: validation/mc_root_rho_pilot_reference_output.txt
using SpatialEconometrics, LinearAlgebra, SparseArrays, Random, Statistics, Printf
BLAS.set_num_threads(1)

const λS = 10.0 .^ (-2:0.5:2)

function triangle(; n = 900, seed = 13)
    rng = MersenneTwister(seed)
    P = zeros(0, 2)
    while size(P, 1) < n
        q = rand(rng, 2)
        sum(q) <= 1 && (P = vcat(P, q'))
    end
    u, v = P[:, 1], P[:, 2]
    W = knn_weights(P, 6); x = randn(rng, n)
    σ2 = exp.(3 .* (u .+ v .- 1)); σ2 ./= mean(σ2)
    (; name = "A, triangle", n, W, u, v, X = reshape(x, :, 1), σ2, Fac = lu(sparse(I - 0.4 * W)),
       ref = tensor_pspline(u, v; k = 30))
end

function square(; n = 900, seed = 5)
    rng = MersenneTwister(seed)
    P = rand(rng, n, 2); W = knn_weights(P, 6); u, v = P[:, 1], P[:, 2]
    x = randn(rng, n)
    σ2 = exp.(3 .* (u .+ v .- 1)); σ2 ./= mean(σ2)
    (; name = "B, square", n, W, u, v, X = reshape(x, :, 1), σ2, Fac = lu(sparse(I - 0.4 * W)),
       ref = tensor_pspline(u, v; k = 30))
end

# R draws; each draw has its own seed, so the threads do not change the numbers.
function cell(d, k, amp, mult, R; reference = true, pilot = :penalised, seed = 11)
    g(s, t) = amp .* sin.(2π .* s) .* cos.(π .* t)
    f = d.X[:, 1] .+ g(d.u, d.v)
    ps = tensor_pspline(d.u, d.v; k)
    ℛ = mult * basis_roughness(g, d.u, d.v; k = 30)      # ℛ̃*, with or without the reference
    kw = reference ? (; reference = (; basis = d.ref.basis, penalty = d.ref.penalty)) : (;)
    out = Vector{Any}(undef, R)
    t = @elapsed Threads.@threads for r in 1:R
        rng = MersenneTwister(seed + 1000 * round(Int, amp) + r)
        y = d.Fac \ (f .+ sqrt.(d.σ2) .* randn(rng, d.n))
        o = root_rho(y, d.X, d.W; ps..., lambda = λS, roughness = ℛ, pilot, kw...)
        out[r] = o.root_found ? (o.ci_bias_aware, o.rho, o.lambda, o.pilot, o.pilot_left_out) : nothing
    end
    ok = filter(!isnothing, out)
    lo = [o[1][1] for o in ok]; hi = [o[1][2] for o in ok]
    (; ℛ, cov = mean(lo .<= 0.4 .<= hi), hl = mean((hi .- lo) ./ 2), bias = mean(o[2] for o in ok) - 0.4,
       sd = std([o[2] for o in ok]), m = length(ok), mins = t / 60,
       picks = [count(o -> o[3] == λ, ok) for λ in vcat(0.0, λS)],
       pilots = unique(o[4] for o in ok), left = maximum(o[5] for o in ok))
end

function row(io, label, c)
    s = @sprintf("%s, ℛ = %.3f: coverage %.3f (%d fits), half-length %.4f, bias %+.4f, sd %.4f, pilot %s (left out ≤ %d) | %.1f min",
                 label, c.ℛ, c.cov, c.m, c.hl, c.bias, c.sd, join(c.pilots, "/"), c.left, c.mins)
    p = "    picks (0, 10^(-2:0.5:2)): " * string(c.picks)
    for l in (s, p)
        println(l); println(io, l)
    end
    flush(stdout)
end

function main(R)
    io = IOBuffer()
    say(s) = (println(s); println(io, s); flush(stdout))
    say("root_rho's bias-aware interval, smoother pilot with a reference basis (Lemma 14, Proposition 7‴); Julia $VERSION")
    say("$(Threads.nthreads()) threads, R = $R per cell, λ grid 10^(-2:0.5:2), reference tensor_pspline(k = 30)")
    A = triangle()
    for k in (15, 6)
        ps = tensor_pspline(A.u, A.v; k); Z = hcat(A.X, ps.basis)
        say(@sprintf("Design A, k = %d: K = %d, rank [x, B] = %d, %d basis functions with no unit",
                     k, size(Z, 2), rank(Z), count(iszero, vec(maximum(ps.basis; dims = 1)))))
    end
    ok1 = true
    for (lab, k, amp, mult) in (("1. k = 15, a = 4, 1ℛ̃*", 15, 4.0, 1.0), ("2. k = 15, a = 1, 1ℛ̃*", 15, 1.0, 1.0),
                                ("3. k = 15, a = 4, 4ℛ̃*", 15, 4.0, 4.0), ("4. k =  6, a = 4, 1ℛ̃*", 6, 4.0, 1.0))
        c = cell(A, k, amp, mult, R)
        row(io, lab, c)
        ok1 &= 0.93 <= c.cov <= 1.00
    end
    c5 = cell(A, 6, 4.0, 1.0, R; reference = false)
    row(io, "5. k =  6, a = 4, no reference (power)", c5)
    ok2 = c5.cov < 0.90
    B = square()
    psB = tensor_pspline(B.u, B.v; k = 15)
    say(@sprintf("Design B, k = 15: rank [x, B] = %d of %d", rank(hcat(B.X, psB.basis)), size(psB.basis, 2) + 1))
    c6p = cell(B, 15, 4.0, 1.0, R; pilot = :projection)
    row(io, "6p. square, k = 15, a = 4, 1ℛ̃*, pilot = :projection", c6p)
    c6s = cell(B, 15, 4.0, 1.0, R; pilot = :penalised)
    row(io, "6s. square, k = 15, a = 4, 1ℛ̃*, pilot = :penalised", c6s)
    ok1 &= 0.93 <= c6s.cov <= 1.00
    say(@sprintf("    half-length, smoother pilot / projection pilot: %.3f", c6s.hl / c6p.hl))
    say("")
    say("Pass criterion (1), cells 1–4 and 6s within 0.93–1.00: " * (ok1 ? "met" : "NOT MET"))
    say("Pass criterion (2), cell 5 below 0.90: " * (ok2 ? "met" : "NOT MET"))
    write(joinpath(@__DIR__, "mc_root_rho_pilot_reference_output.txt"), take!(io))
end

main(length(ARGS) > 0 ? parse(Int, ARGS[1]) : 300)
