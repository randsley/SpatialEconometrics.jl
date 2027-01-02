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

# Floor on Φ and 1 - Φ in the linearized GMM only, where it bounds the weight
# 1/√(Φ(1 - Φ)) that one badly misclassified observation can carry.
const _EPS_P = 1e-10

# When the linearized GMM refuses to fit because of single observations. Either
# is enough. Chosen on, and measured in, validation/mc_spatial_probit_outlier.jl.
# - N·p below this, where p is the starting probit's probability of the outcome
#   observed. Under that probit P(p ≤ c) ≤ c, so this is a Bonferroni test.
# - One observation moves a slope by this many of the starting probit's standard
#   errors. (ρ̂ is no guide: with no covariate effect it is not identified, and one
#   unit of clean data can move it by 10.)
const _OUTLIER_LEVEL = 0.05
const _OUTLIER_SHIFT = 5.0
# A starting probit whose standard error for a slope, times that covariate's
# standard deviation, passes this has no finite maximum: the data are separated.
const _SEPARATED_SE = 1e3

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

function _refuse_probit_outlier(bad::Vector{Int}, X, y, vnames, reason::String)
    shown = first(bad, 5)
    which = join(["$i (y = $(Int(y[i])), " *
                  join(["$(vnames[k]) = $(round(X[i, k]; sigdigits=4))" for k in axes(X, 2)], ", ") *
                  ")" for i in shown], "; ")
    more = length(bad) > 5 ? " and $(length(bad) - 5) more" : ""
    throw(ArgumentError(
        "fit_spatial_probit: observation$(length(bad) > 1 ? "s" : "") $which$more: $reason. " *
        "The linearized GMM step gives such an observation so much weight that the " *
        "estimates are not usable. Check the data for a coding error. If they are " *
        "right, use fit_bayesian_spatial_probit, which does not use this weight."))
end

function _probit_loglik(η::AbstractVector{T}, y::AbstractVector{T}) where {T}
    return sum(_normlogcdf(yi == one(T) ? ηi : -ηi) for (ηi, yi) in zip(η, y))
end

# ═══════════════════════════════════════════════════════════════════════
# SpatialProbitModel — linearized GMM (Klier & McMillen 2008)
# ═══════════════════════════════════════════════════════════════════════

"""
    SpatialProbitModel

A spatial probit fitted by linearized GMM, returned by
[`fit_spatial_probit`](@ref).

Fast, because it avoids the `N`-dimensional integral the exact likelihood
needs, but less precise in small samples than the Gibbs sampler — see
[`fit_bayesian_spatial_probit`](@ref) when precision on `rho` matters.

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
end

"""
    fit_spatial_probit(W, X, y; varnames=nothing, instrument_lags=2)

Fit the spatial autoregressive probit model

    y* = ρWy* + Xβ + ε,    y = 1(y* > 0)

by the linearized GMM estimator of Klier & McMillen (2008). A standard probit
supplies the ρ = 0 starting value; the moment conditions are then linearized
around it and estimated by 2SLS with instruments `[X, WX, W²X]`.

`y` must be coded 0/1. Returns a `SpatialProbitModel`.

Fitted probabilities use the heteroskedastic latent form
`Φ(((I-ρW)⁻¹Xβ)ᵢ / √[(I-ρW)⁻¹(I-ρW)⁻ᵀ]ᵢᵢ)`, which needs a dense inverse of
`I - ρW`; cost is O(N³), so this is intended for moderate N.

`loglikelihood` reports the probit log-likelihood evaluated at the fitted index.
It is a pseudo-likelihood — the estimator is GMM, not ML — so it is comparable
across specifications fit the same way, but is not an ML criterion.

Linearizing around ρ = 0 buys speed at a real cost in efficiency. Over 8
replications at ρ = 0.4 this estimator had a standard deviation of about 0.25 at
N = 196 and 0.18 at N = 400 — roughly 2.5× that of
[`fit_bayesian_spatial_probit`](@ref) on the same data. It also overstates a
positive ρ, and the more so the larger it is: with 800
units, a true ρ of 0, 0.2, 0.4, 0.6 and 0.8 gave a median ρ̂ of −0.01, 0.22, 0.48,
0.86 and 1.50, and at 0.8 no fit had a ρ̂ inside (−1, 1)
(`validation/mc_spatial_probit_outlier.jl`).
Treat ρ̂ as a coarse reading, and prefer the Gibbs sampler when ρ matters.

!!! warning "One strong outlier breaks this estimator"
    An observation whose outcome its covariates make very unlikely gets a very
    large weight in the GMM step. With 300 units and a slope of 1.5, one such point at
    `x = 5` gave a median slope near −60. So the function throws an
    `ArgumentError` naming the observation when a standard probit gives its
    outcome a probability below `0.05/N`, or when it alone moves a slope by 5 of
    that probit's standard errors. Milder outliers pass, and many similar ones
    can hide each other: ten at `x = 5` among 300 units were never refused. Both
    can still ruin the fit. If the data are right, use
    [`fit_bayesian_spatial_probit`](@ref).

Separated data, where a covariate predicts some outcomes perfectly, also throw an
`ArgumentError`, naming the covariate: its coefficient has no finite estimate.

If `ρ̂` falls outside (−1, 1) without such an observation, the fit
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
    instrument_lags::Int=2
) where {T<:AbstractFloat, M<:AbstractSparseMatrix{T}}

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

    β0 = _fit_probit(X_aug, Vector{T}(y))

    η0 = X_aug * β0

    # The starting probit's standard errors, from the observed information.
    h0 = (2 .* y .- 1) .* η0
    r0 = _normpdf_over_cdf.(h0)
    info0 = Symmetric(X_aug' * (max.(r0 .* (r0 .+ h0), 0) .* X_aug))
    se0 = try
        sqrt.(max.(diag(inv(info0)), 0))
    catch
        fill(T(Inf), P)
    end
    sep = [vnames[k] for k in 1:K if !(se0[k+1] * std(view(X, :, k)) < _SEPARATED_SE)]
    isempty(sep) || throw(ArgumentError(
        "fit_spatial_probit: the covariates predict some outcomes perfectly (separation), so the " *
        "probit coefficient of $(join(sep, ", ")) has no finite estimate. Typically a dummy " *
        "variable has the same `y` in every unit where it is 1. Drop it or merge its category."))

    p_obs = [_normcdf(y[i] == one(T) ? η0[i] : -η0[i]) for i in 1:N]
    bad = filter(i -> N * p_obs[i] < _OUTLIER_LEVEL, sortperm(p_obs))
    isempty(bad) || _refuse_probit_outlier(bad, X, y, vnames,
        "a standard probit gives the outcome observed a probability of " *
        "$(round(p_obs[bad[1]]; sigdigits=2))" * (length(bad) > 1 ? " or a little more" : ""))

    Φ0 = clamp.(_normcdf.(η0), _EPS_P, 1 - _EPS_P)
    φ0 = _normpdf.(η0)
    s0 = sqrt.(Φ0 .* (one(T) .- Φ0))

    # Scaled generalized residual and gradient blocks at ρ = 0.
    u0 = (y .- Φ0) ./ s0
    G_β = (φ0 ./ s0) .* X_aug
    G_ρ = (φ0 ./ s0) .* (W * η0)

    dep = u0 .+ G_β * β0
    R = hcat(G_β, G_ρ)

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

    ZtZ = Symmetric(Z' * Z)
    Rhat = Z * (ZtZ \ (Z' * R))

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
    big >= _OUTLIER_SHIFT && _refuse_probit_outlier([at[1]], X, y, vnames,
        "it alone moves the coefficient of $(vnames[at[2]]) by about $(round(big; sigdigits=2)) standard errors")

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
        Vector{T}(y), index, probs, res, cnames, converged)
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
    println(io, "Spatial Probit Model (linearized GMM)")
    println(io, "═════════════════════════════════════")
    @printf(io, "  N = %d,  ρ = %.4f\n", nobs(m), m.rho)
    @printf(io, "  Pseudo Log-Lik = %.2f,  Hit rate = %.3f\n",
        m.loglik, mean((m.fitted_prob .>= T(0.5)) .== (m.y .== one(T))))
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
interest, [`fit_spatial_probit`](@ref) is the better choice: its ρ bias runs
the other way and is smaller from `N = 64` up (+0.044 at 64, +0.008 at 144,
against −0.112 and −0.058 here on the same data).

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
