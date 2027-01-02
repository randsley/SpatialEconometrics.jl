module SpatialDiscreteChoice

using LinearAlgebra
using SparseArrays
using Statistics
using Random
using Printf
using StatsAPI
import StatsAPI: coef, vcov, stderror, nobs, residuals, coefnames,
       loglikelihood, dof_residual, predict

import ..SpatialUtils
import ..SpatialUtils: check_design_rank, _normcdf, _norminv, _normlogcdf,
       _normpdf_over_cdf, _print_coef_table

export SpatialProbitModel, fit_spatial_probit,
       BayesianSpatialProbitModel, fit_bayesian_spatial_probit,
       SpatialOrderedProbitModel, fit_spatial_ordered_probit,
       SpatialProbitEffects, marginal_effects

# When fit_spatial_probit warns about a single observation. Either
# is enough. Chosen on, and measured in, validation/mc_spatial_probit_outlier.jl.
# - N·p below this, where p is the starting probit's probability of the outcome
#   observed. Under that probit P(p ≤ c) ≤ c, so this is a Bonferroni test.
# - One observation moves a slope by this many of the starting probit's standard
#   errors. (ρ̂ is no guide: with no covariate effect it is not identified, and one
#   unit of clean data can move it by 10.)
const _OUTLIER_LEVEL = 0.05
const _OUTLIER_SHIFT = 5.0
# ρ is on (-1, 1), so a linearized step whose standard error for it would pass
# this says nothing about ρ.
const _UNIDENTIFIED_SE = 1e3
# With `downweight`, a unit's weight falls from 1 to 0 as the chance of a distance as
# large as its own, for normal covariates, falls from that of 2.5 to that of 3.5 standard
# deviations in one variable. Given as normal quantiles of those two-sided chances. At
# least this share of the total weight has to remain, and this many units a coefficient.
const _DOWNWEIGHT_Z = (2.243, 3.311)
const _DOWNWEIGHT_MIN_SHARE = 0.25
const _DOWNWEIGHT_MIN_UNITS = 10

# ═══════════════════════════════════════════════════════════════════════
# Normal distribution helpers (no Distributions.jl dependency)
# ═══════════════════════════════════════════════════════════════════════

_normpdf(z::Real) = 0.3989422804014327 * exp(-0.5 * Float64(z)^2)

# One draw from N(mu, sigma²) truncated to (lo, hi], by inverse CDF.
#
# An interval above the mean is drawn through the upper tail, P(Z > a), not
# through 1 - P(Z > a), which cannot resolve it. So the draw is exact wherever
# the tail has a representable mass, out to about 37 standard deviations.
function _rand_truncnorm(rng::AbstractRNG, mu::Float64, sigma::Float64,
                         lo::Float64, hi::Float64)
    a = (lo - mu) / sigma
    b = (hi - mu) / sigma
    r = rand(rng)
    # rand is on [0, 1), in steps of eps()/2. Keep r off 0, and by enough that
    # 1 - r is below 1, or an unbounded interval gives an infinite draw.
    iszero(r) && (r = eps() / 2)
    x = if a > 0
        _truncnorm_upper(a, b, 1 - r)
    elseif b < 0
        -_truncnorm_upper(-b, -a, r)
    else
        Fa = _normcdf(a)
        _norminv(min(Fa + r * (_normcdf(b) - Fa), prevfloat(1.0)))  # the sum can round to 1
    end
    return clamp(mu + sigma * x, lo, hi)
end

# The point of (a, b), 0 < a < b, at which a share `s` of the interval's mass
# lies above it.
function _truncnorm_upper(a::Float64, b::Float64, s::Float64)
    Sa = _normcdf(-a)
    Sb = _normcdf(-b)
    if Sa > floatmin(Float64) && Sa - Sb > 1e-8 * Sa
        return -_norminv(Sb + s * (Sa - Sb))
    end
    # No representable mass, or an interval so narrow that Sa - Sb cancels.
    # There the density on (a, b) is exp(-a(x - a)) to within a factor
    # exp(-(x - a)²/2), where x - a is of order 1/a or b - a, whichever is less.
    return a - log1p((1 - s) * expm1(-a * (b - a))) / a
end

# ═══════════════════════════════════════════════════════════════════════
# Standard (non-spatial) probit by Newton's method — the ρ = 0 starting point
# ═══════════════════════════════════════════════════════════════════════

# The log-likelihood is concave, so a Newton step points uphill and some
# fraction of it raises the log-likelihood. Halving until it does is needed: with
# a badly misclassified point, full steps can overshoot further each time until η
# overflows. The observed information is used rather than the expected, whose
# weight for such a point is nearly zero though its score is large, which makes
# the steps too long.
function _fit_probit(X::AbstractMatrix{T}, y::AbstractVector{T};
                     maxiter::Int=100, tol::T=T(1e-9)) where {T<:AbstractFloat}
    K = size(X, 2)
    β = zeros(T, K)
    q = 2 .* y .- 1                       # ±1, so each point contributes log Φ(qη)
    ll = _probit_loglik(X * β, y)
    for _ in 1:maxiter
        h = q .* (X * β)
        r = _normpdf_over_cdf.(h)
        score = X' * (q .* r)
        w = max.(r .* (r .+ h), 0)        # -d²log Φ(h)/dh², positive but for rounding
        info = Symmetric(X' * (w .* X))
        Δ = try
            info \ score
        catch
            (Matrix(info) + T(1e-8) * I) \ score
        end
        # A fall within rounding error is not a fall.
        floor_ll = ll - 1e-12 * abs(ll)
        step = one(T)
        β_new = T.(β .+ Δ)
        ll_new = _probit_loglik(X * β_new, y)
        while !(ll_new >= floor_ll)       # so that NaN is halved too
            step /= 2
            step < T(1e-10) && return β
            β_new = T.(β .+ step .* Δ)
            ll_new = _probit_loglik(X * β_new, y)
        end
        β, ll = β_new, ll_new
        norm(step .* Δ) < tol && break
    end
    return β
end

# A direction δ with (2yᵢ - 1)xᵢ'δ ≥ 0 for every i and > 0 for some, or `nothing`.
# Such a δ exists exactly when the probit likelihood has no maximum: moving along
# it never lowers the likelihood and always raises it.
#
# With A the rows (2yᵢ - 1)xᵢ', exactly one of two things holds (Stiemke's lemma):
# there is a δ as above, or A'v = 0 for some v with every vᵢ > 0. So minimize
# ‖A'v‖ over v ≥ 1, here by Lawson and Hanson's active-set method in w = v - 1. If
# the minimum is 0 the data overlap. If not, the residual A'v is itself a δ, by the
# optimality conditions. Large standard errors do not enter, so near-collinear
# covariates are not mistaken for separation.
function _separating_direction(X::AbstractMatrix, y::AbstractVector)
    N, P = size(X)
    F = qr(Matrix{Float64}(X))
    A = (2 .* y .- 1) .* (Matrix(F.Q) .* sqrt(N))      # orthogonal columns, unit mean square
    c = vec(sum(A, dims=1))
    rows = sqrt.(vec(sum(abs2, A, dims=2)))
    w = zeros(N)
    active = Int[]                                     # the i with wᵢ > 0
    resid = c
    for _ in 1:(100P + 100)
        norm(resid) <= 1e-9 * N && return nothing
        g = (A * resid) ./ rows
        i = argmin(g)
        if g[i] >= -1e-9 * norm(resid) || i in active
            return F.R \ resid
        end
        push!(active, i)
        while true
            B = A[active, :]'
            z = B \ -c
            if all(>(0), z)
                w[active] = z
                resid = c + B * z
                break
            end
            a = minimum(w[j] / (w[j] - zj) for (j, zj) in zip(active, z) if zj <= 0)
            w[active] .+= a .* (z .- w[active])
            keep = [!(zj <= 0 && w[j] <= 1e-12 * (1 + maximum(w))) for (j, zj) in zip(active, z)]
            w[active[.!keep]] .= 0
            active = active[keep]
            isempty(active) && (resid = c; break)
        end
    end
    return nothing                                     # undecided: do not accuse the data
end

# The Wilson-Hilferty approximation to the chi-squared quantile at normal quantile z.
_chisq_quantile(p::Int, z::Real) = p * (1 - 2 / 9p + z * sqrt(2 / 9p))^3

# Squared distance of each unit from the bulk of the covariates, scaled so that its
# median is a chi-squared's, and the number of covariates used. Centre and scatter
# come from the half of the units nearest to them, found by the concentration steps
# of the fast MCD (Rousseeuw & Van Driessen 1999) from a start at the medians. Half
# the units give a noisy scatter, so it is taken again, twice, from every unit inside
# its 97.5% ellipsoid; without this one outlier in five at x = 5 kept some weight. A
# covariate with two values is bounded, and one that is constant over half the units
# has no scale, so both are left out.
function _robust_distance(X::AbstractMatrix)
    N = size(X, 1)
    cols = Int[]
    Y = Vector{Float64}[]
    for k in axes(X, 2)
        x = Vector{Float64}(X[:, k])
        e = x .- median(x)
        mad = median(abs.(e))
        (length(unique(x)) <= 2 || mad <= 1e-10 * maximum(abs, x)) && continue
        push!(cols, k)
        push!(Y, e ./ (1.4826 * mad))
    end
    p = length(cols)
    p == 0 && return zeros(N), 0
    E = reduce(hcat, Y)
    function distances(units)
        D = E .- mean(view(E, units, :), dims=1)
        F = eigen(Symmetric(view(D, units, :)' * view(D, units, :) ./ length(units)))
        # A direction in which these units do not vary has no scale either.
        ok = F.values .> 1e-12 * F.values[end]
        d2 = vec(sum(abs2, D * (F.vectors[:, ok] ./ sqrt.(F.values[ok])'), dims=2))
        return d2 .* (_chisq_quantile(p, 0.0) / median(d2))
    end
    d2 = vec(maximum(abs2, E, dims=2))
    half = Int[]
    for _ in 1:50
        next = sort!(partialsortperm(d2, 1:((N + p + 1) ÷ 2)))
        next == half && break
        half = next
        d2 = distances(half)
    end
    for _ in 1:2
        d2 = distances(findall(<=(_chisq_quantile(p, 1.96)), d2))
    end
    return d2, p
end

# Weights that depend on the covariates and W only, so that E[wᵢzᵢuᵢ | X] = 0 still
# holds at the truth: a unit's own weight, times the least own weight among its
# neighbours, whose covariates enter its index through the lag.
function _covariate_weights(W, X::AbstractMatrix)
    d2, p = _robust_distance(X)
    p == 0 && throw(ArgumentError(
        "fit_spatial_probit: downweight = true needs a covariate that varies and has more than two " *
        "values. Yes/no covariates are bounded, so they cannot be outlying."))
    a, b = sqrt.(_chisq_quantile.(p, _DOWNWEIGHT_Z))
    own = clamp.((b .- sqrt.(d2)) ./ (b - a), 0.0, 1.0)
    near = ones(length(own))
    for (i, j, v) in zip(findnz(sparse(W))...)
        iszero(v) || (near[i] = min(near[i], own[j]))
    end
    return own .* near, findall(iszero, own)
end

function _warn_probit_outlier(bad::Vector{Int}, X, y, vnames, reason::String)
    shown = first(bad, 5)
    which = join(["$i (y = $(Int(y[i])), " *
                  join(["$(vnames[k]) = $(round(X[i, k]; sigdigits=4))" for k in axes(X, 2)], ", ") *
                  ")" for i in shown], "; ")
    more = length(bad) > 5 ? " and $(length(bad) - 5) more" : ""
    @warn "fit_spatial_probit: observation$(length(bad) > 1 ? "s" : "") $which$more: $reason. " *
          "Such an observation pulls the slopes towards zero and distorts ρ. Check the data for a " *
          "coding error, and compare the fit without it. fit_bayesian_spatial_probit is affected too."
end

function _probit_loglik(η::AbstractVector{T}, y::AbstractVector{T}) where {T}
    return sum(_normlogcdf(yi == one(T) ? ηi : -ηi) for (ηi, yi) in zip(η, y))
end

# ═══════════════════════════════════════════════════════════════════════
# The iterated GMM: minimize ‖Z'u(β, ρ)‖², Z orthonormal
# ═══════════════════════════════════════════════════════════════════════

# The generalized residual u = (y - Φ)φ/(Φ(1 - Φ)) at index η, and -du/dη. In
# terms of the inverse Mills ratio, so neither overflows nor loses its tail. |u|
# grows only as fast as |η|. Dividing by √(Φ(1 - Φ)) instead, as versions up to
# 0.9.5 did, grows like exp(η²/4).
function _generalized_residual(η::AbstractVector, y::AbstractVector)
    q = 2 .* y .- 1
    h = q .* η
    r = _normpdf_over_cdf.(h)
    return q .* r, max.(r .* (r .+ h), 0)
end

# (I - ρW)⁻¹ and the standard deviations of the latent y*, or `nothing` where ρ
# is outside (-1, 1) or past a singular point of I - ρW, which a `W` that is not
# row-standardized can have inside that interval.
function _latent_inverse(W, ρ::Float64)
    abs(ρ) < 1 || return nothing
    F = lu(Matrix{Float64}(I - ρ * W); check=false)
    issuccess(F) && last(logabsdet(F)) > 0 || return nothing
    S = inv(F)
    return S, sqrt.(vec(sum(abs2, S, dims=2)))
end

# The index (Sx'β)/sd and its exact derivative in (β, ρ). Both S and sd depend on ρ.
function _latent_index(W, X, β, S, sd)
    SX = S * X
    raw = SX * β
    dS = S * (W * S)
    half_dvar = vec(sum(S .* dS, dims=2))
    D = hcat(SX ./ sd, (dS * (X * β)) ./ sd .- raw .* half_dvar ./ sd .^ 3)
    return raw ./ sd, D
end

function _iterated_probit_gmm(W, X::Matrix{Float64}, y::Vector{Float64},
                              Z::Matrix{Float64}, β0::Vector{Float64}, maxiter::Int;
                              ρ0::Float64=0.0)
    P = length(β0)
    θ = vcat(β0, ρ0)
    # Gradient of ½‖Z'u‖², with the pieces the Gauss-Newton step needs.
    function slope(θ, lat)
        η, D = _latent_index(W, X, θ[1:P], lat...)
        u, g = _generalized_residual(η, y)
        m = Z' * u
        G = Z' * (g .* D)
        return (; η, u, m, G, grad = -(G' * m))
    end
    function newton_step(θ, lat, now)
        H = zeros(P + 1, P + 1)
        for j in 1:P+1
            h = 1e-5 * max(1.0, abs(θ[j]))
            j == P + 1 && (h = min(1e-5, (1 - abs(θ[j])) / 2))
            up = copy(θ); up[j] += h
            dn = copy(θ); dn[j] -= h
            lu_, ld_ = j <= P ? (lat, lat) : (_latent_inverse(W, up[j]), _latent_inverse(W, dn[j]))
            (lu_ === nothing || ld_ === nothing) && return nothing
            H[:, j] = (slope(up, lu_).grad .- slope(dn, ld_).grad) ./ 2h
        end
        C = cholesky(Symmetric((H .+ H') ./ 2); check=false)
        return issuccess(C) ? -(C \ now.grad) : nothing
    end

    lat = _latent_inverse(W, ρ0)
    now = slope(θ, lat)
    for it in 1:maxiter
        # Gauss-Newton gets close in a few steps. With a strong signal it then
        # converges slowly, since it leaves out the curvature of u.
        step = it > 8 ? newton_step(θ, lat, now) : nothing
        if step === nothing
            F = qr(now.G, ColumnNorm())
            abs(F.R[end, end]) > 1e-10 * abs(F.R[1, 1]) || return (; θ, lat, now, reason = :unidentified)
            step = F \ now.m
        end
        # In the units of the moments, whose variance is of order 1, so this is a
        # small share of a standard error whatever the covariates' scale.
        norm(now.G * step) < 1e-7 && return (; θ, lat, now, reason = :converged)
        q = sum(abs2, now.m)
        a = 1.0
        while true
            a < 1e-10 && return (; θ, lat, now, reason = abs(θ[end]) > 0.99 ? :edge : :stuck)
            θn = θ .+ a .* step
            ln = _latent_inverse(W, θn[end])
            if ln !== nothing
                η = (ln[1] * (X * θn[1:P])) ./ ln[2]
                if sum(abs2, Z' * first(_generalized_residual(η, y))) <= q * (1 + 1e-12)
                    θ, lat = θn, ln
                    break
                end
            end
            a /= 2
        end
        now = slope(θ, lat)
    end
    return (; θ, lat, now, reason = abs(θ[end]) > 0.99 ? :edge : :maxiter)
end

# Gauss-Legendre on (-1, 1), 20 points, from the eigenvalues of the Jacobi matrix.
const _GL20 = let E = eigen(SymTridiagonal(zeros(20), [k / sqrt(4k^2 - 1) for k in 1:19]))
    (E.values, 2 .* E.vectors[1, :] .^ 2)
end

# P(Z₁ ≤ h, Z₂ ≤ k) - Φ(h)Φ(k) for standard normals with correlation r, which is
# the integral of the bivariate density over the correlation from 0 to r, here in
# the angle asin(r) (Drezner & Wesolowsky 1990).
function _binormal_excess(h::Float64, k::Float64, r::Float64)
    a = asin(clamp(r, -1.0, 1.0)) / 2
    x, w = _GL20
    acc = 0.0
    for j in eachindex(x)
        s, c = sincos(a * (x[j] + 1))
        acc += w[j] * exp(-(h * h + k * k - 2h * k * s) / (2c * c))
    end
    return a * acc / 2π
end

# Z'E[uu']Z under the fitted model. Spatial lag makes the outcomes of different
# units dependent, and the usual Z'diag(u²)Z leaves those covariances out.
function _model_moment_covariance(Z, S, sd, η)
    N = length(η)
    R = (S * S') ./ (sd .* sd')
    w = _normpdf_over_cdf.(η) .+ _normpdf_over_cdf.(-η)      # φ/(Φ(1 - Φ))
    C = Matrix{Float64}(undef, N, N)
    for j in 1:N
        for i in 1:j-1
            C[i, j] = w[i] * w[j] * _binormal_excess(η[i], η[j], R[i, j])
        end
        C[j, j] = _normpdf_over_cdf(η[j]) * _normpdf_over_cdf(-η[j])
    end
    return Z' * (Symmetric(C, :U) * Z)
end

# ═══════════════════════════════════════════════════════════════════════
# SpatialProbitModel — GMM, one linearized step or iterated
# ═══════════════════════════════════════════════════════════════════════

"""
    SpatialProbitModel

A spatial probit fitted by GMM, returned by [`fit_spatial_probit`](@ref). The
field `method` is `:linearized` (one step) or `:gmm` (iterated). With
`downweight = true`, `weights` holds the weight of each unit and `outlying` the
numbers of the units whose own covariates gave them weight 0; otherwise the
weights are 1 and `outlying` is empty.

GMM avoids the `N`-dimensional integral the exact likelihood needs. The Gibbs
sampler is [`fit_bayesian_spatial_probit`](@ref).

Use [`marginal_effects`](@ref) to interpret the fit: as in any probit the
coefficients are not marginal effects, and the spatial lag adds feedback on
top of that.
"""
struct SpatialProbitModel{T<:AbstractFloat, M<:AbstractSparseMatrix{T}} <: StatsAPI.RegressionModel
    coef::Vector{T}
    vcov::Matrix{T}
    rho::T
    sigma2::T
    loglik::T
    W::M
    X_aug::Matrix{T}
    y::Vector{T}
    index::Vector{T}
    fitted_prob::Vector{T}
    residuals::Vector{T}
    coefnames::Vector{String}
    converged::Bool
    method::Symbol
    weights::Vector{T}
    outlying::Vector{Int}
end

"""
    fit_spatial_probit(W, X, y; method=:gmm, varnames=nothing,
                       instrument_lags=2, downweight=false, maxiter=100)

Fit the spatial autoregressive probit model

    y* = ρWy* + Xβ + ε,    y = 1(y* > 0)

by GMM. `y` must be coded 0/1. Returns a `SpatialProbitModel`.

Both methods make the generalized residuals `(y - Φ)φ/(Φ(1 - Φ))` orthogonal to the
instruments `[X, WX, W²X]`, after Pinkse & Slade (1998).

- `method = :gmm` (the default) iterates to the minimum, with the exact derivative of
  the index in ρ. Its standard errors use the covariance that the fitted model implies
  between units. It needs a dense inverse for each iteration: about 3 s for 2,000 units.
- `method = :linearized` takes one 2SLS step from a standard probit
  at ρ = 0, as Klier & McMillen (2008) do for the logit and McMillen's R function
  `spprobit` does for the probit. It needs one dense inverse. It was the only method, and
  so the default, up to version 0.9.5.

**The one step is good only when ρ is small.** Median estimates with 300 units and a true slope
of 1.5 (`validation/mc_spatial_probit_gmm.jl`):

| true ρ | one step: slope, ρ̂ | iterated: slope, ρ̂ |
|---|---|---|
| 0 | 1.49, 0.00 | 1.50, 0.00 |
| 0.4 | 1.40, 0.48 | 1.51, 0.40 |
| 0.6 | 1.22, 0.83 | 1.52, 0.60 |
| 0.8 | 0.86, 1.45 | 1.58, 0.80 |

The iterated fit's 95% intervals for ρ covered 0.93 to 0.96 there. At ρ = −0.4 the one
step is the more precise of the two, though biased towards 0. `:gmm` throws an
`ArgumentError` if it reaches no minimum inside (−1, 1), which happened in 3 of 200
samples whose covariates had no effect.

Fitted probabilities use the heteroskedastic latent form
`Φ(((I-ρW)⁻¹Xβ)ᵢ / √[(I-ρW)⁻¹(I-ρW)⁻ᵀ]ᵢᵢ)`, which needs a dense inverse of
`I - ρW`; cost is O(N³), so this is intended for moderate N.

`loglikelihood` reports the probit log-likelihood evaluated at the fitted index.
It is a pseudo-likelihood — the estimator is GMM, not ML — so it is comparable
across specifications fit the same way, but is not an ML criterion.

!!! warning "Outliers pull the slopes towards zero"
    With 300 units and a slope of 1.5, one observation at `x = 5` with the unlikely
    outcome gives a slope near 1, with either method and with
    [`fit_bayesian_spatial_probit`](@ref). So the function warns,
    naming the observation, when a standard probit gives its
    outcome a probability below `0.05/N`, or when it alone moves a slope by 5 of
    that probit's standard errors in the linearized step. Milder outliers pass, and
    many similar ones can hide each other: ten at `x = 5` among 300 units give no
    warning, and the slope is then about 0.3. `downweight = true` removes that pull.

# Downweighting

`downweight = true` (with `:gmm`) gives each unit a weight that falls to 0 as its
covariates become outlying, judged jointly, and drops the neighbours of such a unit too, whose
index contains its covariates. The weights use `X` and `W` and never `y`, so the moments stay
valid. `m.weights` and `m.outlying` say what was done, and the printed result sums it up.
The fitted values, the log-likelihood and the marginal effects still use every unit.

With 300 units, ten outliers at `x = 5` and a true slope of 1.5, the median slope is 1.54 and
not 0.32, and the 95% intervals cover 0.97 and not 0. On clean normal data almost nothing
is lost (`validation/mc_spatial_probit_downweight.jl`). Its limits:

- It does not see an unlikely outcome at ordinary covariates, and keeps most outliers only 3
  standard deviations out.
- Covariates with two values, or constant over half the units, are left out of the distance.
- A long-tailed covariate, or many neighbours per unit, can cost much of the sample. The
  function throws an `ArgumentError` if less than a quarter of the weight, or less than 10
  units per coefficient, remains. With a lognormal covariate less than half the weight was left.
- Check the units named before relying on it: a recording error should be corrected.

Separated data, where a covariate predicts some outcomes perfectly, throw an
`ArgumentError`, naming the covariate: its coefficient has no finite estimate. The
check is exact up to rounding, and near-collinear covariates do not trigger it. Data
that carry no information about ρ are refused with a message of their own.

If the one-step `ρ̂` falls outside (−1, 1), the fit
is returned with a warning and `m.converged == false`. `coef(m)` keeps the value
estimated, while `m.rho`, the fitted probabilities and the marginal effects use ±0.99.

!!! note "Identification"
    The design has to have full column rank. `X` goes in without an
    intercept, since one is added, and no covariate may be a linear
    combination of the others. A design that fails this throws an
    `ArgumentError` naming the offending column, rather than failing
    inside the linear algebra or returning an arbitrary split of one
    coefficient across two.

"""
function fit_spatial_probit(
    W::M,
    X::AbstractMatrix{T},
    y::AbstractVector{T};
    varnames::Union{Nothing, Vector{String}}=nothing,
    instrument_lags::Int=2,
    method::Symbol=:gmm,
    downweight::Bool=false,
    maxiter::Int=100
) where {T<:AbstractFloat, M<:AbstractSparseMatrix{T}}

    method in (:linearized, :gmm) || throw(ArgumentError(
        "fit_spatial_probit: method must be :linearized or :gmm, not :$method"))
    downweight && method !== :gmm && throw(ArgumentError(
        "fit_spatial_probit: downweight = true needs method = :gmm"))
    N, K = size(X)
    @assert length(y) == N "y and X must have the same number of rows"
    @assert all(v -> v == zero(T) || v == one(T), y) "y must be coded 0/1"
    @assert 1 <= instrument_lags <= 3 "instrument_lags must be 1, 2, or 3"
    vnames = isnothing(varnames) ? ["x$i" for i in 1:K] : varnames

    X_aug = hcat(ones(T, N), X)
    P = size(X_aug, 2)
    cnames = vcat(["(Intercept)"], vnames, ["ρ"])
    check_design_rank(X_aug, cnames, "fit_spatial_probit";
                      context = "`X` must not contain its own intercept, since one is added.")

    allequal(y) && throw(ArgumentError(
        "fit_spatial_probit: every `y` is $(Int(y[1])), so there is nothing to estimate."))
    w, outlying = downweight ? _covariate_weights(W, X) : (ones(N), Int[])
    need = max(_DOWNWEIGHT_MIN_SHARE * N, _DOWNWEIGHT_MIN_UNITS * (P + 1))
    downweight && sum(w) < need && throw(ArgumentError(
        "fit_spatial_probit: downweight = true leaves a total weight of $(round(sum(w); digits=1)) of $N " *
        "units, and at least $(ceil(Int, need)) is needed. $(length(outlying)) units have outlying " *
        "covariates, and every unit with one of them as a neighbour loses its weight too, so many " *
        "neighbours per unit or a long-tailed covariate can do this."))
    kept = findall(>(0), w)
    among = length(kept) < N ? " among the $(length(kept)) units that downweight = true keeps" : ""
    allequal(view(y, kept)) && throw(ArgumentError(
        "fit_spatial_probit: every `y` is $(Int(y[kept[1]]))$among, so there is nothing to estimate."))

    δ = _separating_direction(X_aug[kept, :], y[kept])
    if δ !== nothing
        size_ = [abs(δ[k+1]) * std(view(X, :, k)) for k in 1:K]
        sep = [vnames[k] for k in 1:K if size_[k] > 1e-6 * maximum(size_; init=0.0)]
        throw(ArgumentError(
            "fit_spatial_probit: the covariates predict some outcomes perfectly (separation)$among, so the " *
            "probit coefficient of $(join(sep, ", ")) has no finite estimate. Typically a dummy " *
            "variable has the same `y` in every unit where it is 1. Drop it or merge its category."))
    end

    β0 = _fit_probit(X_aug[kept, :], Vector{T}(y[kept]))

    η0 = X_aug * β0

    # The starting probit's standard errors, from the observed information.
    u0, g0 = _generalized_residual(η0, y)
    info0 = Symmetric(X_aug' * ((g0 .* (w .> 0)) .* X_aug))
    se0 = try
        sqrt.(max.(diag(inv(info0)), 0))
    catch
        fill(T(Inf), P)
    end

    p_obs = [_normcdf(y[i] == one(T) ? η0[i] : -η0[i]) for i in 1:N]
    bad = filter(i -> w[i] > 0 && N * p_obs[i] < _OUTLIER_LEVEL, sortperm(p_obs))
    isempty(bad) || _warn_probit_outlier(bad, X, y, vnames,
        "a standard probit gives the outcome observed a probability of " *
        "$(round(p_obs[bad[1]]; sigdigits=2))" * (length(bad) > 1 ? " or a little more" : ""))

    # Instruments: spatial lags of the covariates only. W*intercept equals the
    # intercept under row-standardization, so including it would be collinear.
    blocks = Matrix{T}[X_aug]
    WX = W * X
    instrument_lags >= 1 && push!(blocks, WX)
    if instrument_lags >= 2
        WX = W * WX
        push!(blocks, WX)
    end
    if instrument_lags >= 3
        WX = W * WX
        push!(blocks, WX)
    end
    Z = reduce(hcat, blocks)
    downweight && (Z = w .* Z)

    # The generalized residual and its gradient blocks at ρ = 0.
    G_β = g0 .* X_aug
    G_ρ = g0 .* (W * η0)
    dep = u0 .+ G_β * β0
    R = hcat(G_β, G_ρ)

    ZtZ = Symmetric(Z' * Z)
    Rhat = Z * (ZtZ \ (Z' * R))

    # What of ρ's regressor the slopes' regressors leave: one over ρ's standard error.
    own = norm(Rhat[:, end] .- Rhat[:, 1:P] * (qr(Rhat[:, 1:P], ColumnNorm()) \ Rhat[:, end]))
    own * _UNIDENTIFIED_SE > 1 || throw(ArgumentError(
        "fit_spatial_probit: the data do not identify ρ. It is identified only through the spatial " *
        "lag of the covariates' part of the index, and here that lag is constant or a combination of " *
        "the covariates. This happens when the covariates have no effect on `y` at all."))

    RhRh = Symmetric(Rhat' * Rhat)
    converged = true
    θ = try
        RhRh \ (Rhat' * dep)
    catch
        converged = false
        (Matrix(RhRh) + T(1e-8) * I) \ (Rhat' * dep)
    end

    β_hat = θ[1:P]
    ρ_hat = θ[P+1]

    # Heteroskedasticity-robust 2SLS sandwich.
    e_lin = dep .- R * θ
    bread = try
        inv(RhRh)
    catch
        inv(Matrix(RhRh) + T(1e-8) * I)
    end

    # The change in each slope when unit i leaves the 2SLS step, with the
    # instruments' projection held fixed, in the starting probit's standard errors.
    RB = Rhat * bread
    lev = vec(sum(RB .* Rhat, dims=2))
    shift = abs.(RB[:, 2:P] .* e_lin ./ max.(one(T) .- lev, eps(T))) ./ se0[2:P]'
    big, at = findmax(shift)
    isempty(bad) && big >= _OUTLIER_SHIFT && _warn_probit_outlier([at[1]], X, y, vnames,
        "it alone moves the coefficient of $(vnames[at[2]]) by about $(round(big; sigdigits=2)) standard errors")

    method === :gmm && return _fit_probit_gmm(W, X_aug, Vector{T}(y), Z, β0, cnames, maxiter, w, outlying)

    if abs(ρ_hat) >= one(T)
        converged = false
        @warn "fit_spatial_probit: ρ̂ = $(round(ρ_hat; sigdigits=4)) is outside (-1, 1), so this fit is not usable. " *
              "`coef` keeps that value; `m.rho`, the fitted probabilities and the marginal effects use ±0.99."
        ρ_hat = clamp(ρ_hat, T(-0.99), T(0.99))
    end

    meat = Rhat' * ((e_lin .^ 2) .* Rhat)
    V = bread * meat * bread
    V = T(0.5) .* (V .+ V')

    A = sparse(one(T) * I, N, N) - ρ_hat * W
    S = inv(Matrix(A))
    index_raw = S * (X_aug * β_hat)
    sd_lat = sqrt.(max.(T(1e-12), vec(sum(abs2, S, dims=2))))
    index = index_raw ./ sd_lat
    probs = _normcdf.(index)
    res = y .- probs
    σ2 = dot(res, res) / N
    ll = _probit_loglik(index, Vector{T}(y))

    return SpatialProbitModel{T, M}(θ, V, ρ_hat, σ2, ll, W, X_aug,
        Vector{T}(y), index, probs, res, cnames, converged, :linearized, w, outlying)
end

function _fit_probit_gmm(W::M, X_aug::Matrix{T}, y::Vector{T}, Z, β0, cnames,
                         maxiter::Int, w, outlying) where {T<:AbstractFloat, M<:AbstractSparseMatrix{T}}
    N = length(y)
    X64, y64 = Matrix{Float64}(X_aug), Vector{Float64}(y)
    # Lags of a covariate can be collinear (W²x = x on a bipartite graph); keep a basis.
    F = qr(Matrix{Float64}(Z), ColumnNorm())
    rk = count(d -> abs(d) > 1e-10 * abs(F.R[1, 1]), diag(F.R))
    rk >= size(X_aug, 2) + 1 || throw(ArgumentError(
        "fit_spatial_probit: the instruments have rank $rk, fewer than the $(size(X_aug, 2) + 1) " *
        "coefficients, so ρ is not identified. The spatial lags of the covariates add nothing to the covariates."))
    Q = Matrix(F.Q)[:, 1:rk]

    f = _iterated_probit_gmm(W, X64, y64, Q, Vector{Float64}(β0), maxiter)
    if f.reason !== :converged
        why = f.reason === :edge ? "ρ ran to the edge of (-1, 1) (ρ = $(round(f.θ[end]; sigdigits=4)))" :
              f.reason === :unidentified ? "the moments do not identify all the coefficients" :
              f.reason === :maxiter ? "no minimum was reached in $maxiter iterations" :
              "no step lowers the criterion, at a point that is not a minimum"
        throw(ArgumentError(
            "fit_spatial_probit: the iterated GMM did not converge: $why. ρ is identified only through the " *
            "covariates, so this happens when they have little effect, in small samples, and when they " *
            "almost separate the outcomes. method = :linearized and fit_bayesian_spatial_probit do not need a minimum."))
    end

    S, sd = f.lat
    η, G = f.now.η, f.now.G
    A = (G' * G) \ G'
    V = A * _model_moment_covariance(Q, S, sd, η) * A'
    V = (V .+ V') ./ 2
    probs = _normcdf.(η)
    res = y .- probs
    return SpatialProbitModel{T, M}(f.θ, V, f.θ[end], dot(res, res) / N,
        _probit_loglik(η, y64), W, X_aug, y, η, probs, res, cnames, true, :gmm, w, outlying)
end

StatsAPI.coef(m::SpatialProbitModel) = m.coef
StatsAPI.vcov(m::SpatialProbitModel) = m.vcov
StatsAPI.stderror(m::SpatialProbitModel) = sqrt.(max.(0.0, diag(m.vcov)))
StatsAPI.nobs(m::SpatialProbitModel) = length(m.y)
StatsAPI.residuals(m::SpatialProbitModel) = m.residuals
StatsAPI.coefnames(m::SpatialProbitModel) = m.coefnames
StatsAPI.loglikelihood(m::SpatialProbitModel) = m.loglik
StatsAPI.dof_residual(m::SpatialProbitModel) = length(m.y) - length(m.coef)
StatsAPI.predict(m::SpatialProbitModel) = m.fitted_prob

function Base.show(io::IO, m::SpatialProbitModel{T}) where {T}
    title = "Spatial Probit Model ($(m.method === :gmm ? "iterated" : "linearized") GMM)"
    println(io, title)
    println(io, "═"^length(title))
    @printf(io, "  N = %d,  ρ = %.4f\n", nobs(m), m.rho)
    @printf(io, "  Pseudo Log-Lik = %.2f,  Hit rate = %.3f\n",
        m.loglik, mean((m.fitted_prob .>= T(0.5)) .== (m.y .== one(T))))
    if any(<(1), m.weights)
        shown = join(first(m.outlying, 8), ", ") * (length(m.outlying) > 8 ? ", …" : "")
        @printf(io, "  Downweighted: total weight %.1f of %d units\n", sum(m.weights), nobs(m))
        isempty(m.outlying) || println(io, "  Dropped for outlying covariates ($(length(m.outlying))): $shown")
        beside = count(iszero, m.weights) - length(m.outlying)
        beside > 0 && println(io, "  Dropped as neighbours of those: $beside")
    end
    if !m.converged
        println(io, abs(m.coef[end]) >= one(T) ?
            "  WARNING: ρ̂ is outside (-1, 1), so this fit is not usable. ρ above is set to ±0.99." :
            "  WARNING: 2SLS step was ill-conditioned; estimates may be unstable.")
    end
    println(io, "")
    _print_coef_table(io, m.coefnames, m.coef, stderror(m))
end

# ═══════════════════════════════════════════════════════════════════════
# Marginal effects — direct / indirect / total
# ═══════════════════════════════════════════════════════════════════════

"""
    SpatialProbitEffects

Direct, indirect and total marginal effects on the probability scale for a
spatial discrete-choice model, returned by [`marginal_effects`](@ref).

Two things compound here: the probit link makes the effect depend on where
each unit sits on the curve, and the spatial lag propagates a change
through `(I - rho*W)^{-1}`. The reported effects average over both.
"""
struct SpatialProbitEffects{T<:AbstractFloat}
    direct::Vector{T}
    indirect::Vector{T}
    total::Vector{T}
    varnames::Vector{String}
end

"""
    marginal_effects(m::SpatialProbitModel)

Decompose the marginal effect of each covariate into direct, indirect, and total
components. For covariate `k` the effect matrix is `diag(φ(index)) (I-ρW)⁻¹ βₖ`;
the direct effect averages its diagonal, the total averages its row sums, and
the indirect effect is the difference (LeSage & Pace, 2009).

Requires a dense inverse of `I - ρW` — O(N³), so intended for moderate N.
"""
function marginal_effects(m::SpatialProbitModel{T}) where {T}
    N = length(m.y)
    K = size(m.X_aug, 2) - 1
    A = sparse(one(T) * I, N, N) - m.rho * m.W
    S = inv(Matrix(A))
    φ_vec = _normpdf.(m.index)

    direct = zeros(T, K)
    indirect = zeros(T, K)
    total = zeros(T, K)
    base = φ_vec .* S

    for k in 1:K
        βk = m.coef[k+1]
        d = zero(T)
        for i in 1:N
            d += base[i, i] * βk
        end
        direct[k] = d / N
        total[k] = sum(base) * βk / N
        indirect[k] = total[k] - direct[k]
    end

    return SpatialProbitEffects{T}(direct, indirect, total, m.coefnames[2:K+1])
end

function Base.show(io::IO, e::SpatialProbitEffects)
    println(io, "Spatial Probit Marginal Effects")
    println(io, "───────────────────────────────")
    @printf(io, "  %-16s %10s %10s %10s\n", "Variable", "Direct", "Indirect", "Total")
    for i in eachindex(e.varnames)
        @printf(io, "  %-16s %10.4f %10.4f %10.4f\n",
            e.varnames[i], e.direct[i], e.indirect[i], e.total[i])
    end
end

# ═══════════════════════════════════════════════════════════════════════
# Latent-variable Gibbs step shared by the Bayesian samplers
# ═══════════════════════════════════════════════════════════════════════

# One single-site sweep of the latent vector. Given precision H = A'A and mean
# mu, z_i | z_{-i} ~ N(mu_i - H_ii^{-1} Σ_{j≠i} H_ij (z_j - mu_j), H_ii^{-1}),
# truncated to each observation's interval.
function _sweep_latent!(z::Vector{Float64}, H::SparseMatrixCSC{Float64, Int},
                        mu::Vector{Float64}, lo::Vector{Float64},
                        hi::Vector{Float64}, rng::AbstractRNG)
    rows = rowvals(H)
    vals = nonzeros(H)
    N = length(z)
    for i in 1:N
        h_ii = 0.0
        acc = 0.0
        for idx in nzrange(H, i)
            j = rows[idx]
            if j == i
                h_ii = vals[idx]
            else
                acc += vals[idx] * (z[j] - mu[j])
            end
        end
        h_ii <= 0.0 && continue
        cond_mu = mu[i] - acc / h_ii
        cond_sd = sqrt(1.0 / h_ii)
        z[i] = _rand_truncnorm(rng, cond_mu, cond_sd, lo[i], hi[i])
    end
    return z
end

function _rho_logpost(rho::Float64, W::SparseMatrixCSC{Float64, Int},
                      z::Vector{Float64}, Xb::Vector{Float64}, N::Int)
    A = sparse(1.0I, N, N) - rho * W
    ld = try
        first(logabsdet(lu(A)))
    catch
        return -Inf
    end
    r = A * z .- Xb
    return ld - 0.5 * dot(r, r)
end

# ═══════════════════════════════════════════════════════════════════════
# BayesianSpatialProbitModel — Albert & Chib data augmentation
# ═══════════════════════════════════════════════════════════════════════

"""
    BayesianSpatialProbitModel

A spatial probit estimated by Albert-Chib Gibbs sampling, returned by
[`fit_bayesian_spatial_probit`](@ref).

Data augmentation draws the latent utilities, which makes the conditional
posteriors tractable and avoids the intractable likelihood. Slower than
[`fit_spatial_probit`](@ref) but markedly more precise on `rho` in small
samples, and it carries an intercept.

This is built in, not part of the Turing extension.
"""
struct BayesianSpatialProbitModel{T<:AbstractFloat, M<:AbstractSparseMatrix{T}} <: StatsAPI.RegressionModel
    coef::Vector{T}
    vcov::Matrix{T}
    rho::T
    beta_draws::Matrix{T}
    rho_draws::Vector{T}
    W::M
    X_aug::Matrix{T}
    y::Vector{T}
    fitted_prob::Vector{T}
    residuals::Vector{T}
    coefnames::Vector{String}
    n_samples::Int
    burnin::Int
    accept_rate::T
end

"""
    fit_bayesian_spatial_probit(W, X, y; n_samples=2000, burnin=500, rng=...)

Fit the spatial autoregressive probit by Gibbs sampling with Albert & Chib
(1993) data augmentation, following LeSage & Pace (2009, Ch. 10).

Each sweep: draw the latent `y*` one site at a time from its truncated
conditional, draw `β` from its conjugate normal conditional, then update `ρ` by
random-walk Metropolis on `log|I-ρW| - ½(Ay*-Xβ)'(Ay*-Xβ)` with a Uniform(-1,1)
prior. The error variance is fixed at 1 for identification.

`beta_prior_var` sets an isotropic N(0, v·I) prior on β. Reported `coef` and
`vcov` are the posterior mean and covariance; `accept_rate` is the ρ acceptance
rate, which should land roughly in 0.2–0.5. The default `rho_proposal_sd` of 0.2
targets that band; 0.05 overshoots to about 0.77 acceptance and mixes slowly.

Because the observed signs pin the latent vector only up to scale, ‖β‖ and ρ
trade off along a weakly identified ridge, and at small `N` the posterior is
not centred on the truth. Over 40 replications on rook lattices at ρ = 0.4,
with the chain at its default length:

| N | ρ bias | β₁ bias | ρ coverage | β₁ coverage |
|---|---|---|---|---|
| 36 | −0.161 | +37.9% | 87.5% | 97.5% |
| 64 | −0.160 | +23.6% | 80.0% | 92.5% |
| 144 | −0.059 | +5.5% | 90.0% | 92.5% |
| 256 | −0.025 | +3.1% | 92.5% | 97.5% |

β₁ bias is a percentage of its true value. The Monte Carlo standard error on
the ρ biases is 0.045 at `N = 36` falling to 0.018 at `N = 256`, so the first
two are well clear of zero and the last is marginal. ρ is pulled toward zero
and ‖β‖ pushed out together — that pairing *is* the ridge — and both decay
with `N`.

This is a property of the posterior at small `N`, not a mixing failure, so a
longer chain does not remove it. At `N = 64`, over 30 replications on
identical data, going from 1500 draws to 20000 raised the effective sample
size for ρ from 75 to 929 while the ρ bias held at −0.107 and −0.101 and the
β₁ bias at +0.197 and +0.194. Lengthen the chain to cut the Monte Carlo error
in one chain's summaries — at the defaults the effective sample size for ρ is
only about 100, so `vcov` and the posterior mean carry a few percent of noise
— but read a small-`N` ρ as biased toward zero whatever the chain length.
Check `accept_rate` sits in 0.2–0.5. When `N` is small and ρ is the quantity of
interest, [`fit_spatial_probit`](@ref) is the better choice: at
a true ρ of 0.4 its median ρ̂ was 0.39 with 100 units and 0.40 with 300
(`validation/mc_spatial_probit_gmm.jl`).

!!! note "Identification"
    The design has to have full column rank. `X` goes in without an
    intercept, since one is added, and no covariate may be a linear
    combination of the others. A design that fails this throws an
    `ArgumentError` naming the offending column, rather than failing
    inside the linear algebra or returning an arbitrary split of one
    coefficient across two.

    The sampler is the case where this matters most: nothing factorises and
    fails, so a dependent column simply produces a posterior that splits one
    coefficient across two columns.

"""
function fit_bayesian_spatial_probit(
    W::M,
    X::AbstractMatrix{T},
    y::AbstractVector{T};
    n_samples::Int=2000,
    burnin::Int=500,
    beta_prior_var::Real=100.0,
    rho_proposal_sd::Real=0.2,
    varnames::Union{Nothing, Vector{String}}=nothing,
    rng::AbstractRNG=Random.default_rng()
) where {T<:AbstractFloat, M<:AbstractSparseMatrix{T}}

    N, K = size(X)
    @assert length(y) == N "y and X must have the same number of rows"
    @assert all(v -> v == zero(T) || v == one(T), y) "y must be coded 0/1"
    @assert n_samples > 0 && burnin >= 0
    vnames = isnothing(varnames) ? ["x$i" for i in 1:K] : varnames

    Xa = Matrix{Float64}(hcat(ones(T, N), X))
    P = size(Xa, 2)
    cnames = vcat(["(Intercept)"], vnames, ["ρ"])
    # The Gibbs sampler never factorises anything that fails outright: with
    # a dependent column the prior keeps the posterior proper and the chain
    # returns an arbitrary split of one coefficient across two.
    check_design_rank(Xa, cnames, "fit_bayesian_spatial_probit";
                      context = "`X` must not contain its own intercept, since one is added.")
    yf = Vector{Float64}(y)
    Wf = SparseMatrixCSC{Float64, Int}(W)

    lo = [yf[i] == 1.0 ? 0.0 : -Inf for i in 1:N]
    hi = [yf[i] == 1.0 ? Inf : 0.0 for i in 1:N]

    prior_prec = 1.0 / Float64(beta_prior_var)
    XtX = Xa' * Xa
    B1 = inv(Symmetric(XtX + prior_prec * I))
    B1 = 0.5 .* (B1 .+ B1')
    cholB1 = cholesky(Symmetric(B1)).L

    β = _fit_probit(Xa, yf)
    ρ = 0.0
    z = [yf[i] == 1.0 ? 0.5 : -0.5 for i in 1:N]

    beta_store = zeros(Float64, n_samples, P)
    rho_store = zeros(Float64, n_samples)
    n_accept = 0
    prop_sd = Float64(rho_proposal_sd)

    A = sparse(1.0I, N, N) - ρ * Wf
    ll_cur = _rho_logpost(ρ, Wf, z, Xa * β, N)

    for iter in 1:(burnin + n_samples)
        A = sparse(1.0I, N, N) - ρ * Wf
        H = SparseMatrixCSC{Float64, Int}(A' * A)
        mu = A \ (Xa * β)
        _sweep_latent!(z, H, mu, lo, hi, rng)

        Az = A * z
        b1 = B1 * (Xa' * Az)
        β = b1 .+ cholB1 * randn(rng, P)

        Xb = Xa * β
        ll_cur = _rho_logpost(ρ, Wf, z, Xb, N)
        ρ_prop = ρ + prop_sd * randn(rng)
        if -1.0 < ρ_prop < 1.0
            ll_prop = _rho_logpost(ρ_prop, Wf, z, Xb, N)
            if log(rand(rng)) < ll_prop - ll_cur
                ρ = ρ_prop
                ll_cur = ll_prop
                iter > burnin && (n_accept += 1)
            end
        end

        if iter > burnin
            k = iter - burnin
            beta_store[k, :] .= β
            rho_store[k] = ρ
        end
    end

    β_mean = vec(mean(beta_store, dims=1))
    ρ_mean = mean(rho_store)
    draws = hcat(beta_store, rho_store)
    V = cov(draws)
    V = 0.5 .* (V .+ V')

    A = sparse(1.0I, N, N) - ρ_mean * Wf
    S = inv(Matrix(A))
    idx_raw = S * (Xa * β_mean)
    sd_lat = sqrt.(max.(1e-12, vec(sum(abs2, S, dims=2))))
    probs = _normcdf.(idx_raw ./ sd_lat)
    res = yf .- probs

    return BayesianSpatialProbitModel{T, M}(
        T.(vcat(β_mean, ρ_mean)), T.(V), T(ρ_mean),
        T.(beta_store), T.(rho_store), W, Matrix{T}(Xa), Vector{T}(y),
        T.(probs), T.(res), cnames, n_samples, burnin,
        T(n_accept / n_samples))
end

StatsAPI.coef(m::BayesianSpatialProbitModel) = m.coef
StatsAPI.vcov(m::BayesianSpatialProbitModel) = m.vcov
StatsAPI.stderror(m::BayesianSpatialProbitModel) = sqrt.(max.(0.0, diag(m.vcov)))
StatsAPI.nobs(m::BayesianSpatialProbitModel) = length(m.y)
StatsAPI.residuals(m::BayesianSpatialProbitModel) = m.residuals
StatsAPI.coefnames(m::BayesianSpatialProbitModel) = m.coefnames
StatsAPI.dof_residual(m::BayesianSpatialProbitModel) = length(m.y) - length(m.coef)
StatsAPI.predict(m::BayesianSpatialProbitModel) = m.fitted_prob

function Base.show(io::IO, m::BayesianSpatialProbitModel{T}) where {T}
    println(io, "Bayesian Spatial Probit (Albert-Chib Gibbs)")
    println(io, "═══════════════════════════════════════════")
    @printf(io, "  N = %d,  draws = %d (burn-in %d)\n", nobs(m), m.n_samples, m.burnin)
    @printf(io, "  Posterior mean ρ = %.4f,  ρ acceptance = %.3f\n", m.rho, m.accept_rate)
    println(io, "")
    _print_coef_table(io, m.coefnames, m.coef, stderror(m))
    println(io, "  (Estimate = posterior mean, Std. Err = posterior SD)")
end

# ═══════════════════════════════════════════════════════════════════════
# SpatialOrderedProbitModel — ordered outcomes via data augmentation
# ═══════════════════════════════════════════════════════════════════════

"""
    SpatialOrderedProbitModel

A spatial ordered probit, returned by
[`fit_spatial_ordered_probit`](@ref), for an outcome with `J` ordered
categories.

Alongside the coefficients it carries the cut points separating the
categories, drawn from their uniform conditionals between adjacent order
statistics of the latent vector.

With `J = 2` this reduces to binary probit, which
[`fit_bayesian_spatial_probit`](@ref) handles better since it carries an
intercept.
"""
struct SpatialOrderedProbitModel{T<:AbstractFloat, M<:AbstractSparseMatrix{T}} <: StatsAPI.RegressionModel
    coef::Vector{T}
    vcov::Matrix{T}
    rho::T
    cutpoints::Vector{T}
    beta_draws::Matrix{T}
    rho_draws::Vector{T}
    cut_draws::Matrix{T}
    W::M
    X::Matrix{T}
    y::Vector{Int}
    n_categories::Int
    coefnames::Vector{String}
    n_samples::Int
    burnin::Int
    accept_rate::T
end

"""
    fit_spatial_ordered_probit(W, X, y; n_categories=maximum(y), n_samples=2000, ...)

Fit the spatial ordered probit

    y* = ρWy* + Xβ + ε,    y = j  iff  τ_{j-1} < y* ≤ τ_j

by Gibbs sampling with data augmentation (Wang, Kockelman & Wang, 2013).
`y` holds integer categories `1:J`.

For identification there is no intercept and `τ_1 = 0`; the free cutpoints
`τ_2 … τ_{J-1}` are drawn from their uniform conditionals between the adjacent
order statistics of the latent vector. `τ_0 = -∞` and `τ_J = +∞`.

A binary `y` (J = 2) reduces to the probit above and is better served by
[`fit_bayesian_spatial_probit`](@ref), which carries an intercept.

The weak identification described for the binary sampler applies here too,
and the free cutpoints move with it. Over 80 replications at `N = 64`, `J = 3`,
ρ = 0.35: ρ bias −0.031, β biases +0.096 and −0.068, coverage 93.8%, 95.0% and
91.2%. `τ_2` came out +0.103 high, the same proportional inflation as ‖β‖,
because cutpoints and coefficients share the latent scale. `τ_1` is exactly 0
in every draw by construction.

!!! note "Identification"
    The design has to have full column rank. `X` carries no intercept
    here — the cutpoints hold the level — so a constant column in `X` is
    itself the rank-deficient case, as is any covariate that is a linear
    combination of the others. Either throws an `ArgumentError` naming the
    column.

"""
function fit_spatial_ordered_probit(
    W::M,
    X::AbstractMatrix{T},
    y::AbstractVector{<:Integer};
    n_categories::Int=Int(maximum(y)),
    n_samples::Int=2000,
    burnin::Int=500,
    beta_prior_var::Real=100.0,
    rho_proposal_sd::Real=0.2,
    varnames::Union{Nothing, Vector{String}}=nothing,
    rng::AbstractRNG=Random.default_rng()
) where {T<:AbstractFloat, M<:AbstractSparseMatrix{T}}

    N, K = size(X)
    J = n_categories
    @assert length(y) == N "y and X must have the same number of rows"
    @assert J >= 2 "need at least 2 categories"
    @assert all(c -> 1 <= c <= J, y) "categories must lie in 1:n_categories"
    @assert n_samples > 0 && burnin >= 0
    vnames = isnothing(varnames) ? ["x$i" for i in 1:K] : varnames
    cnames = vcat(vnames, ["ρ"])

    Xf = Matrix{Float64}(X)
    # No intercept here: the cutpoints play that role, so a constant column
    # in `X` is itself the rank-deficient case.
    check_design_rank(Xf, cnames, "fit_spatial_ordered_probit";
                      context = "`X` must not contain a constant column: " *
                                "the cutpoints absorb the level.")
    Wf = SparseMatrixCSC{Float64, Int}(W)
    yi = Vector{Int}(y)
    n_free = max(0, J - 2)

    # τ_1 = 0 fixed; free cutpoints start evenly spaced above it.
    τ = zeros(Float64, J - 1)
    for j in 2:(J - 1)
        τ[j] = Float64(j - 1)
    end

    prior_prec = 1.0 / Float64(beta_prior_var)
    B1 = inv(Symmetric(Xf' * Xf + prior_prec * I))
    B1 = 0.5 .* (B1 .+ B1')
    cholB1 = cholesky(Symmetric(B1)).L

    β = zeros(Float64, K)
    ρ = 0.0
    z = [Float64(yi[i]) - 1.5 for i in 1:N]
    lo = zeros(Float64, N)
    hi = zeros(Float64, N)

    beta_store = zeros(Float64, n_samples, K)
    rho_store = zeros(Float64, n_samples)
    cut_store = zeros(Float64, n_samples, J - 1)
    n_accept = 0
    prop_sd = Float64(rho_proposal_sd)

    for iter in 1:(burnin + n_samples)
        for i in 1:N
            c = yi[i]
            lo[i] = c == 1 ? -Inf : τ[c-1]
            hi[i] = c == J ? Inf : τ[c]
        end

        A = sparse(1.0I, N, N) - ρ * Wf
        H = SparseMatrixCSC{Float64, Int}(A' * A)
        mu = A \ (Xf * β)
        _sweep_latent!(z, H, mu, lo, hi, rng)

        Az = A * z
        b1 = B1 * (Xf' * Az)
        β = b1 .+ cholB1 * randn(rng, K)

        Xb = Xf * β
        ll_cur = _rho_logpost(ρ, Wf, z, Xb, N)
        ρ_prop = ρ + prop_sd * randn(rng)
        if -1.0 < ρ_prop < 1.0
            ll_prop = _rho_logpost(ρ_prop, Wf, z, Xb, N)
            if log(rand(rng)) < ll_prop - ll_cur
                ρ = ρ_prop
                iter > burnin && (n_accept += 1)
            end
        end

        # τ_j | z, y ~ Uniform(max{z : y = j}, min{z : y = j+1}), for j >= 2.
        for j in 2:(J - 1)
            lower = τ[j-1]
            upper = j + 1 <= J - 1 ? τ[j+1] : Inf
            for i in 1:N
                if yi[i] == j && z[i] > lower
                    lower = z[i]
                elseif yi[i] == j + 1 && z[i] < upper
                    upper = z[i]
                end
            end
            if isfinite(upper) && upper > lower
                τ[j] = lower + rand(rng) * (upper - lower)
            elseif !isfinite(upper)
                τ[j] = lower + rand(rng)
            end
        end

        if iter > burnin
            k = iter - burnin
            beta_store[k, :] .= β
            rho_store[k] = ρ
            cut_store[k, :] .= τ
        end
    end

    β_mean = vec(mean(beta_store, dims=1))
    ρ_mean = mean(rho_store)
    τ_mean = vec(mean(cut_store, dims=1))
    draws = hcat(beta_store, rho_store)
    V = cov(draws)
    V = 0.5 .* (V .+ V')

    return SpatialOrderedProbitModel{T, M}(
        T.(vcat(β_mean, ρ_mean)), T.(V), T(ρ_mean), T.(τ_mean),
        T.(beta_store), T.(rho_store), T.(cut_store),
        W, Matrix{T}(Xf), yi, J, cnames, n_samples, burnin,
        T(n_accept / n_samples))
end

StatsAPI.coef(m::SpatialOrderedProbitModel) = m.coef
StatsAPI.vcov(m::SpatialOrderedProbitModel) = m.vcov
StatsAPI.stderror(m::SpatialOrderedProbitModel) = sqrt.(max.(0.0, diag(m.vcov)))
StatsAPI.nobs(m::SpatialOrderedProbitModel) = length(m.y)
StatsAPI.coefnames(m::SpatialOrderedProbitModel) = m.coefnames
StatsAPI.dof_residual(m::SpatialOrderedProbitModel) = length(m.y) - length(m.coef)

function Base.show(io::IO, m::SpatialOrderedProbitModel{T}) where {T}
    println(io, "Spatial Ordered Probit (Gibbs, $(m.n_categories) categories)")
    println(io, "═"^52)
    @printf(io, "  N = %d,  draws = %d (burn-in %d)\n", nobs(m), m.n_samples, m.burnin)
    @printf(io, "  Posterior mean ρ = %.4f,  ρ acceptance = %.3f\n", m.rho, m.accept_rate)
    print(io, "  Cutpoints: ")
    for (j, c) in enumerate(m.cutpoints)
        @printf(io, "τ%d = %.3f  ", j, c)
    end
    println(io, "\n")
    _print_coef_table(io, m.coefnames, m.coef, stderror(m))
    println(io, "  (Estimate = posterior mean, Std. Err = posterior SD)")
end

end # module
