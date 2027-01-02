# Design: what would correlated errors do to `root_rho`'s lag?

Reviewed 2027-01-02, with the three recommendations under "Decisions" accepted.
**Built 2027-01-02**, after the author's second review, which recommended going
ahead. It is not for release until someone else has checked Proposition 10 and
what it rests on (Theorem 1, Propositions 2 and 6).
**Checked 2027-01-02** by a colleague of the author, from `reader_note.pdf`: no
error found.

Where the function differs from this design, the function's docstring is right:
- it also returns `lambda_set`, `rho_bounds` and `lambda_bounds`, and `cs_allowed`
  is `nothing`, not empty, when `max_error` is not given;
- `λ` is called a spatial error coefficient. It is not the errors' correlation,
  and the printed result no longer says "once the correlation reaches";
- the quantiles of the throwaway prototype below are replaced by
  `validation/mc_error_breakdown_output.txt`.

## The problem

`root_rho` assumes independent errors. If they follow `u = (I − λW)⁻¹ε`, it
reads the correlation as a lag. The docstring says so, but the printed
result does not, and a user has no way to see how much it matters for their
data.

## What is proposed

1. **One line in `root_rho`'s printed result**, whenever its test-inversion
   set excludes 0:

   > These intervals assume independent errors. Correlated errors can produce
   > the same result with no lag.

   It will also name `error_breakdown` once that function exists.

   No number in `RootRhoResult` changes, and no field is added.

2. **A new function**, `error_breakdown`, in the `RootRho` module:

   ```julia
   s = error_breakdown(y, X, W; basis = B)                      # breakdown value
   s = error_breakdown(y, X, W; basis = B, max_error = 0.3)     # and a set for ρ
   ```

It is a separate function because it answers a different question, uses a
larger basis, and would add to an already long list of `root_rho` options.

## What it returns

| Field | Meaning |
|---|---|
| `breakdown` | the smallest error correlation `\|λ\|` at which the data accept `ρ = 0` |
| `cs_independent` | the set for `ρ` if the errors are independent, on this function's basis |
| `cs_allowed` | the set for `ρ` allowing every `λ` in `[−max_error, max_error]`; empty vector if `max_error` is not given |
| `max_error`, `level`, `n`, `K`, `max_leverage`, `same_weights` | the settings and the design |

Illustrative output (numbers invented):

```
Error breakdown for ρ       n = 600, K = 73, max leverage 0.71
If the errors are independent, ρ is in        [0.26, 0.58]   (95%)
ρ = 0 is accepted once the errors' correlation reaches  0.26
Allowing error correlation up to 0.30, ρ is in  [−0.02, 0.60]
A high breakdown value is not evidence of a lag: correlated errors raise it too.
```

## The method

Proposition 10 of `THEORY.md`, with the fixed basis `[Z, WZ]`, `Z = [X, basis]`.

- **The breakdown value needs no search.** By Proposition 10(c), with the
  same `W` for the lag and the errors, the statistic is symmetric in `ρ` and
  `λ`. So `ρ = 0` is accepted at `λ` exactly when `λ` is in
  `cs_independent`. The breakdown value is that set's distance from 0, and
  its ends come from the roots of a quartic, as in `root_rho`.
- **The guarantee.** If there is no lag, the breakdown value exceeds the
  true `|λ₀|` with probability at most 5% in large samples.
- **The set at a stated limit** needs no grid of `λ` (Corollary 10′, added
  2027-01-02 after the author's review). For each `ρ`, the statistic is a quartic in `λ`,
  and `ρ` is in the set if that quartic is at or below 0 somewhere in the
  stated range. The first draft used a grid of step 0.01, which has no
  guarantee between its points.
- **Other error weights** (`error_weights = W_e`). The symmetry is lost, but at
  `ρ = 0` the statistic is still a ratio of polynomials in `λ`. `W_ey` takes the
  place of `Wy`, and the basis is `[Z, W_eZ]`. The moment matrix is still built
  from the lag's `W`; building it from `W_e` would be a different test.
- **The moment** is Jin & Lee's first step, `C = (W′ − Δ)M`. It does not
  depend on the data, as Proposition 10 requires. `root_rho`'s second step
  does, so it cannot be used.

Existing internals do nearly all of it: `_moment_matrix`, `_quadratic`,
`_vhat_poly`, `_inversion_set`.

### Why `[Z, WZ]` and not the filtered basis `(I − λW)Z`

The filtered basis separates a lag from correlated errors better. It does so
by assuming that neighbours' covariates have no direct effect and that the
surface lies exactly in the basis. Propositions 11 and 12 showed how much
rests on the first assumption. `[Z, WZ]` leaves the coefficients of the filtered
terms free. It does not allow for direct effects `WXγ`: filtering them gives `W²X`,
which is outside, so they must be given in `X`. The price is a wider set, and about twice as many columns.

## What a throwaway prototype showed

n = 600, kNN-6, K = 73, 300 draws per case, normal errors with unequal
variances. The code was not kept, so these numbers must be reproduced by the
validation script.

| truth | breakdown value: 10%, median, 90% | `breakdown ≤ λ₀` |
|---|---|---|
| no lag, `λ₀` = 0 | 0, 0, 0 | 0.943 |
| no lag, `λ₀` = 0.3 | 0.03, 0.14, 0.26 | 0.963 |
| no lag, `λ₀` = 0.5 | 0.27, 0.36, 0.46 | 0.970 |
| lag 0.2, independent errors | 0, 0.04, 0.15 | |
| lag 0.4, independent errors | 0.14, 0.26, 0.35 | |
| lag 0.6, independent errors | 0.40, 0.48, 0.57 | |
| lag 0.4, `λ₀` = 0.3 | 0.42, 0.52, 0.60 | |

- **The guarantee holds** (MC se about 0.013).
- **The value cannot say which is present.** Correlated errors of 0.5 with no
  lag give a higher value (0.36) than a lag of 0.4 (0.26). By the symmetry,
  that is not a defect of this method: no method can do better without an
  assumption about `X` or the surface.
- **It is close to the near end of `root_rho`'s own set** (medians 0.28 and
  0.26 at a lag of 0.4). So the added value is in the interpretation, in
  `max_error`, and in other error weights, more than in a new number.
- The exact-diagonal one-step moment gave the same quantiles to within 0.01,
  so the cheaper first-step moment is chosen.

## Limits, and what is refused

- **No penalised smoother.** Proposition 10 does not cover a smoother's bias.
  Passing `penalty` or `lambda` is an error that says so.
- **Irregular maps.** `[Z, WZ]` reaches leverage near 1 sooner than `Z`. As in
  `root_rho`, leverage above 0.99 is an error, and `K/n` above 0.30 a warning.
  `merge_basis` solves this, at the risk of a surface that is too coarse.
- **A surface outside the basis** is not allowed for, and the output says so.
- **Only SAR errors**, on weights the user names. Moving-average errors are
  left out of this version.
- **`max_error` has no default**: the function does not guess it.
- `WZ` can repeat columns of `Z` (a constant, when `W` is row-standardised).
  Dependent columns of `WZ` are dropped; a rank-deficient `Z` is an error.

## Checks before it ships

1. **Tests.** Exact symmetry in `(ρ, λ)`; the quartic against the statistic
   computed directly; `cs_allowed` at `max_error = 0` equals `cs_independent`;
   the breakdown value is 0 when that set holds 0; each refusal.
2. **Real data, pinned.** One of the datasets in `notebooks/data`, with the
   result recorded by the research code and compared.
3. **Validation script** in `validation/`, rules fixed first:
   - coverage at the true `λ₀` of at least 0.93 at R = 1000, over `K/n` up to
     0.30, normal and skewed errors, and two kinds of `W`;
   - with no lag, `breakdown ≤ |λ₀|` in at least 0.93;
   - reported, no rule: power, and a surface outside the basis.
4. **Documentation.** `models/root_rho.md`, the API page, the notation page
   (here `λ` is the error correlation; in `root_rho` it is the smoothing
   penalty), the changelog and `docs/AUDIT.md`.
5. **The proofs.** Proposition 10 had not been checked by anyone else when
   this was written (it was on 2027-01-02, see the top). The
   docstring would carry the note `root_rho` already has.

## Decisions (accepted 2027-01-02)

1. **Scope.** The printed line alone, or the line and `error_breakdown`?
   Recommended: both, but the line can go in first and is useful by itself.
2. **The merged basis.** Export it in the same change? Recommended: yes, as
   `merge_basis(basis, k; min_units)`, since without it the function will
   refuse maps like the Dutch and Portuguese ones.
3. **The outside check.** Release with the "not checked" note, or wait?
   Recommended: put the printed line in the next release, since it only
   states what is already documented, and hold `error_breakdown` until someone has
   checked Proposition 10.
4. **The name.** `error_breakdown` is used here because the function does not
   decide between a lag and correlated errors. `lag_or_error` is catchier, but
   promises a verdict it cannot give.
