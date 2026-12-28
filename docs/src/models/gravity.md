# Gravity / Flow Models

## Specification

```math
E[F_{ij}] = \exp(\alpha_i + \gamma_j + X_{ij} \beta)
```

## PPML (Poisson Pseudo-Maximum Likelihood)

The recommended estimator for gravity models (Santos Silva & Tenreyro, 2006):

```julia
m = fit_gravity(PoissonGravity(), flows, X, origin_id, dest_id;
    varnames=["log_dist", "log_gdp"])
```

## Negative Binomial

For overdispersed count data:

```julia
m = fit_gravity(NegBinGravity(), flows, X, origin_id, dest_id;
    varnames=["log_dist", "log_gdp"])
# m.alpha — overdispersion parameter
```

## Standard errors

Both estimators report the HC0 sandwich of the model with its fixed effects,
the number that `glm` with a dummy per unit and a sandwich gives in R. Versions
up to 0.9.2 left `1/(1 + αμ)` out of the negative binomial's score. Its
standard errors were then too large by roughly the size of `1 + αμ`, a few
hundred times on flows in the hundreds; its coefficients were right.

The sandwich takes no account of the fixed effects estimated, so it is too
small when there are few units. With 30 origins, 25 destinations and NB2 flows
at `α = 0.5` (1,000 replications), the nominal 95% interval covered at
0.83–0.87 for PPML and 0.92–0.94 for the negative binomial.

## Fixed Effects

Both estimators absorb high-dimensional fixed effects via the Frisch-Waugh-Lovell approach:

- `OriginFE` — origin fixed effects only
- `DestinationFE` — destination fixed effects only
- `BilateralFE` — origin and destination fixed effects together, the default

## Multilateral Resistance

```julia
mr = multilateral_resistance(m)
# Computes Anderson & van Wincoop (2003) multilateral resistance terms
```
