# Can the exact-diagonal moment matrix A = MW + MDM, (M∘M)d = −diag(MW), be
# unbounded although ‖W‖_op and the largest leverage (< 1) are bounded?
# (THEORY.md, Proposition 4, condition (bd).) Deterministic: no random numbers.
#
# Three units on a path, W row-standardised, and M = I − vv′ with
# v = (√h, √(1 − h − δ), √δ). At h = 1/2 the rows 1 and 2 of M become
# antiparallel as δ → 0. Repeating the block gives any n with the same norms.
#
# Rules, fixed before the run:
#   E1  A has a zero diagonal (to 1e-8 relative to max|d|) in every case;
#   E2  at h = 1/2, ‖As‖_op grows by a factor of at least 5 when δ falls by 100
#       (1/√δ would give 10), while max hᵢᵢ = 1/2 and ‖W‖_op stays fixed;
#   E3  when max hᵢᵢ = s < 1/2, max|d| ≤ c √s / ((1 − s)(1 − 2s)), with
#       c = maxᵢ‖Weᵢ‖ (v = (√s, √s, √(1−2s)), for s in (1/3, 1/2)).
using LinearAlgebra, Printf

const W = [0 1 0; 0.5 0 0.5; 0 1.0 0]

function moment(v)
    M = Matrix(1.0I, 3, 3) - v * v'
    d = -((M .* M) \ diag(M * W))
    A = M * W + M * Diagonal(d) * M
    return (; d = maximum(abs, d), op = opnorm((A + A') / 2), dg = maximum(abs, diag(A)),
            h = maximum(abs2, v))
end

@printf("‖W‖_op = %.3f\n\nh₁ = 1/2\n", opnorm(W))
ops = Float64[]; e1 = true
for δ in (1e-2, 1e-4, 1e-6)
    r = moment([sqrt(0.5), sqrt(0.5 - δ), sqrt(δ)])
    global e1 &= r.dg ≤ 1e-8 * max(1, r.d)
    push!(ops, r.op)
    @printf("  δ %.0e  max h %.3f  max|d| %12.2f  ‖As‖op %9.2f\n", δ, r.h, r.d, r.op)
end
e2 = all(ops[2:end] ./ ops[1:end-1] .≥ 5)
println("\nmax h = s < 1/2")
c = maximum(norm, eachcol(W)); e3 = true
for s in (0.34, 0.40, 0.45, 0.49, 0.499)
    r = moment([sqrt(s), sqrt(s), sqrt(1 - 2s)])
    bd = c * sqrt(s) / ((1 - s) * (1 - 2s))
    global e1 &= r.dg ≤ 1e-8 * max(1, r.d)
    global e3 &= r.d ≤ bd
    @printf("  s %.3f  max h %.3f  max|d| %8.3f  bound %9.3f  ‖As‖op %6.3f\n", s, r.h, r.d, bd, r.op)
end
println("\nE1 ", e1 ? "pass" : "FAIL", "   E2 ", e2 ? "pass" : "FAIL", "   E3 ", e3 ? "pass" : "FAIL")
