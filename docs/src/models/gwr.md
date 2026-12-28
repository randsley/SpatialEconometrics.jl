# Geographically Weighted Regression

## GWR

Estimates locally varying coefficients using a kernel-weighted regression at each observation:

```julia
m = fit_gwr(X, y, coords; bandwidth=AdaptiveBandwidth(40))

# Local coefficients: m.coef_local (N × K+1 matrix)
# Global R²: m.R2
```

### Bandwidth Types

- `AdaptiveBandwidth(k)` — k nearest neighbors (recommended)
- `FixedBandwidth(d)` — fixed distance threshold

### Kernel Functions

- `BisquareKernel()` (default): zero beyond the bandwidth
- `GaussianKernel()`
- `ExponentialKernel()`

The Gaussian and exponential kernels never reach zero, so every observation
enters every local fit and the cost grows with `N²`. Versions up to 0.9.1 cut
both at the bandwidth; results from them with either kernel change.

### Local standard errors

`m.se_local` is `σ̂² diag(CCᵀ)` under the square root, where
`C = (XᵀWᵢX)⁻¹XᵀWᵢ` is the local estimator's matrix. Versions up to 0.9.1
reported `σ̂²(XᵀWᵢX)⁻¹`, which was 8–82% too large on the Columbus data. They
are not adjusted for running `N` overlapping regressions.

## MGWR (Multiscale GWR)

Each covariate gets its own optimized bandwidth:

```julia
m = fit_mgwr(X, y, coords)
# m.bandwidths — per-variable bandwidths
# m.coef_local — N × (K+1) local coefficients
```

MGWR is preferred when covariates operate at different spatial scales (e.g., temperature varies regionally but policy varies locally).
