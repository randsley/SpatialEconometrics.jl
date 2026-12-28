# Dynamic Spatial Panel Models

## Specification

```math
y_{it} = \rho W y_{it} + \gamma y_{i,t-1} + \eta W y_{i,t-1} + X_{it} \beta + \mu_i + \varepsilon_{it}
```

## Usage

```julia
m = fit_dynamic_spatial_panel(SAR(), IndivFE(),
    W, X, y, N, T)
```

With unit effects the estimates are corrected for the Nickell bias (Yu, de
Jong & Lee 2008). The correction is first order in `1/T`. With seven periods
after the lag, 144 units and `γ` = 0.3, it removed three quarters of the bias in `γ`
(from −0.098 to −0.023), and nominal 95% intervals for `γ` covered 82% of the
time. Those for `ρ` covered 93%. For a panel this short consider
[`fit_cre_dynamic_spatial_panel`](@ref).

## Dynamic Effects

```julia
effects = dynamic_spatial_effects(m)
# Short-run and long-run direct/indirect/total effects
```

## GS2SLS with Endogenous Regressors

For models with endogenous variables, use the GS2SLS estimator:

```julia
m = fit_gs2sls_panel(IndivFE(), W, X_exog, X_endog, Z, y, N, T)
```

## System GMM

For dynamic panels without spatial structure:

```julia
m = fit_dynamic_gmm(SystemGMM(), Y_mat, X_tensor; max_lag=3)
m = fit_dynamic_gmm(DifferenceGMM(), Y_mat, X_tensor; max_lag=3)
```
