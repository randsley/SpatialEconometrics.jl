# Spatial Discrete Choice

Binary and ordered outcomes with spatial dependence — land use change, technology
adoption, voting, firm entry/exit. Standard probit ignores the spatial correlation,
giving inefficient estimates and invalid inference.

All three estimators target the spatial autoregressive latent model

```math
y^* = \rho W y^* + X\beta + \varepsilon, \qquad \varepsilon \sim N(0, I)
```

with `σ² = 1` fixed for identification.

## GMM

Both methods make the generalized residuals `(y − Φ)φ/(Φ(1 − Φ))` orthogonal to
the instruments `[X, WX, W²X]` (Pinkse & Slade, 1998).

```julia
m = fit_spatial_probit(W, X, y; varnames=["gdp", "pop"])   # iterated to the minimum
m = fit_spatial_probit(W, X, y; method=:linearized)        # one step
```

`y` must be coded 0/1. The one step starts from a standard probit at `ρ = 0`, as
Klier & McMillen (2008) do for the logit and McMillen's R function `spprobit` does
for the probit; its standard errors are a heteroskedasticity-robust 2SLS sandwich. The iterated
method's standard errors use the covariance between units that the fitted model implies.

!!! tip "The one step is good only when ρ is small"
    Linearizing around `ρ = 0` overstates a positive `ρ` and shrinks the slopes, the
    more so the larger `ρ` is. Median estimates with 300 units and a true slope of 1.5
    (`validation/mc_spatial_probit_gmm.jl`):

    | true `ρ` | one step: slope, `ρ̂` | iterated: slope, `ρ̂` |
    |---|---|---|
    | 0 | 1.49, 0.00 | 1.50, 0.00 |
    | 0.4 | 1.40, 0.48 | 1.51, 0.40 |
    | 0.6 | 1.22, 0.83 | 1.52, 0.60 |
    | 0.8 | 0.86, 1.45 | 1.58, 0.80 |

    The iterated fit takes longer, about 3 s for 2,000 units, and throws an
    `ArgumentError` if it reaches no minimum inside (−1, 1). At `ρ = −0.4` the one step is
    the more precise, though biased towards 0. A one-step `ρ̂` outside (−1, 1) comes with a warning
    and `converged == false`.

!!! warning "Outliers"
    An observation whose outcome its covariates make very unlikely pulls the slopes
    towards zero: with 300 units and a slope of 1.5, a single one at `x = 5` gives a
    slope near 1 with either method and with the Gibbs sampler. `fit_spatial_probit` warns,
    naming the observation. In `validation/mc_spatial_probit_outlier.jl` it did so in at
    most 0.4% of clean samples in any design. It does not find
    everything: ten identical outliers among 300 units give no warning, and neither do milder ones.
    See [Downweighting outlying covariates](@ref) for a fit that resists them.

    Separated data, such as a dummy variable with the same `y` wherever it is 1, are
    refused with an `ArgumentError` naming the covariate: its coefficient has no finite estimate.

### Downweighting outlying covariates

```julia
m = fit_spatial_probit(W, X, y; downweight=true)
m.outlying    # units dropped for their own covariates
m.weights     # weight of every unit, 0 to 1
```

Each unit gets a weight that depends on its covariates and never on `y`, so the moment
conditions still hold. The distance is the covariates' joint (Mahalanobis) distance from the
bulk of the data, with centre and scatter from a reweighted minimum covariance determinant
(Rousseeuw & Van Driessen, 1999). The weight is 1 up to the equivalent of 2.5 standard
deviations and 0 from 3.5. A unit next to an outlying one is dropped too, because the
outlying covariates enter its own equation through `W`.

Median estimates with 300 units, a true slope of 1.5 and `ρ = 0.4`
(`validation/mc_spatial_probit_downweight.jl`):

| data | default: slope, `ρ̂` | `downweight=true`: slope, `ρ̂` |
|---|---|---|
| clean | 1.49, 0.41 | 1.50, 0.41 |
| one outlier at `x = 5` | 1.02, 0.46 | 1.52, 0.40 |
| ten at `x = 5` | 0.32, 0.68 | 1.54, 0.40 |
| ten odd only in combination | 0.34, 0.33 | 1.53, 0.40 |
| ten covariates misrecorded as 5 | 0.58, 0.41 | 1.53, 0.40 |
| ten misrecorded as 50 | 0.01, 0.44 | 1.41, 0.27 |
| ten at `x = 3` | 0.57, 0.53 | 0.63, 0.51 |

!!! warning "What it does not do"
    - The last two rows: outliers only 3 standard deviations out are kept, and values
      misrecorded as 50 still pull `ρ̂` down, because they reach further than the neighbours.
    - An unlikely outcome at ordinary covariates is not seen.
    - Covariates with two values, or constant over half the units, are left out of the distance.
    - It costs units: ten outliers with six neighbours each leave 77% of the weight, and a clean
      lognormal covariate 44%. Transform a long-tailed covariate first. With less than a quarter
      of the weight, or 10 units per coefficient, left the function throws an `ArgumentError`.
    - Fitted values, the log-likelihood and the marginal effects still use every unit.

## Bayesian (Albert–Chib)

Gibbs sampling with data augmentation, following LeSage & Pace (2009, Ch. 10).
Each sweep draws the latent `y*` one site at a time from its truncated
conditional, draws `β` from its conjugate normal conditional, then updates `ρ` by
random-walk Metropolis.

```julia
m = fit_bayesian_spatial_probit(W, X, y; n_samples=2000, burnin=500)
```

Reported `coef` and `vcov` are the posterior mean and covariance. Raw draws are
available as `m.beta_draws` and `m.rho_draws`.

!!! note "Check the acceptance rate"
    `m.accept_rate` should land in roughly 0.2–0.5. The default
    `rho_proposal_sd = 0.2` targets that band; 0.05 overshoots to about 0.77 and
    mixes slowly. Tune it if your acceptance rate falls outside the band.

!!! warning "Weak identification at small N"
    The observed signs pin the latent vector only up to scale, so `‖β‖` and `ρ`
    trade off along a weakly identified ridge. The posterior is centred correctly
    — the posterior mean averaged 0.374 across 8 replications at `ρ = 0.4`,
    `N = 196` — but its spread is wide (SD ≈ 0.10). A single chain at small `N`
    can sit well away from the truth. Lengthen the chain and inspect
    `m.rho_draws` before reading much into one estimate.

## Ordered probit

For `y` in categories `1:J`, with `τ_{j-1} < y* ≤ τ_j`. Same Gibbs machinery,
plus uniform conditional draws for the cutpoints (Wang, Kockelman & Wang, 2013).

```julia
m = fit_spatial_ordered_probit(W, X, y_ordered; n_categories=3)
```

For identification there is no intercept and `τ_1 = 0`; the free cutpoints
`τ_2 … τ_{J-1}` are estimated. A binary `y` is better served by
`fit_bayesian_spatial_probit`, which carries an intercept.

## Marginal effects

Coefficients are not marginal effects in a spatial probit — a change in `xᵢ`
propagates through `(I - ρW)⁻¹`. For covariate `k` the effect matrix is
`diag(φ(index)) (I-ρW)⁻¹ βₖ`:

```julia
eff = marginal_effects(m)
```

The direct effect averages the diagonal, the total averages the row sums, and the
indirect (spillover) effect is the difference (LeSage & Pace, 2009).

!!! note "Cost"
    Fitted probabilities and marginal effects both need a dense inverse of
    `I - ρW` — O(N³). These estimators are intended for moderate `N`.

## API

See the full [API Reference](@ref) for `fit_spatial_probit`,
`fit_bayesian_spatial_probit`, `fit_spatial_ordered_probit`, and
`marginal_effects`.
