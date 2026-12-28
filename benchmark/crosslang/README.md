# Against R and PySAL

The same files, fitted here, in R and in Python, and compared number by
number. Every script reads the inputs that `make_inputs.jl` writes, with
17 significant digits and one list of weights, so nothing differs before the
fit. The tolerances are in `rules.jl`, written before the first run.

| Tool | Versions (2026-12-28) |
|---|---|
| Julia 1.13.5 | this package, after AUDIT findings 42–47 |
| R 4.6.2 | `spatialreg` 1.4-3, `spdep` 1.4-3, `sphet` 2.1-1, `GWmodel` 2.4-1, `plm` 2.6-7, `SDPDmod` 0.0.9 |
| Python 3.13 | `spreg` 1.9.2, `libpysal` 4.15.1, `mgwr` 2.2.1 (`requirements.txt`) |

Data: Columbus (`N = 49`), Portuguese municipalities (278) and parishes
(2,882) and a municipal panel (278 by 5 years, 2015–2019) from
`notebooks/data`, whose provenance files carry the credits; simulated flows
(40 origins, 35 destinations) for gravity; a simulated cross-section (400) with
an endogenous regressor for GS2SLS and a simulated panel (225 by 9) for the
dynamic models; and two simulated rook lattices for
timing only.

## Accuracy

214 of 232 rules hold (`compare_output.md` has every row). Largest
discrepancy over the datasets, estimates in units of the other tool's
standard error:

| Quantity | Discrepancy |
|---|---|
| SAR, SDM, SEM, SDEM, SAC estimates | 2.4e-5 |
| their log-likelihoods | 9.6e-9 |
| their standard errors, `N ≤ 1000` | 2.8e-6 |
| their standard errors, `N = 2882`, where our traces are probed | 2.0e-3 |
| SAR and SDM impacts | 7.2e-8 |
| SLX, Moran's I, the LM tests | 7.5e-9 |
| GWR coefficients, Gaussian fixed bandwidth | 3.5e-14 |
| GWR local standard errors against mgwr | 6.6e-15 fixed, 3.2e-7 adaptive |
| Panel SAR, SDM, SEM, unit and two-way effects, estimates | 1.1e-6 |
| their standard errors against R | 8.2e-8 |
| Gravity, PPML and NB2, three sets of fixed effects, estimates | 2.5e-7 |
| their standard errors | 6.0e-8 |
| GS2SLS with SAR errors, our definition from `spreg`'s parts: estimates, standard errors, J | 1.7e-6 |
| Difference and system GMM: estimates, all standard errors, J, AR(1), AR(2) | 1.8e-14 |
| Dynamic spatial QML, our definition written out: estimates and standard errors | 6.3e-7 |

For panels with unit effects R is `spatialreg` on the data after Lee & Yu's
transformation. With time effects too, the transformed weights are dense and
`spatialreg` refuses them, so that likelihood is written out in the R script:
a second implementation, but not another package's. For gravity R is `glm`
with a dummy per unit and `MASS` for the negative binomial.

The last three rows need the same care. For GS2SLS, `spreg` and `sphet`
instrument the filtered model with the unfiltered instruments, ours with the
filtered ones, so their own estimates are only near ours (within 0.29 standard
errors). The tight comparison puts our definition together from `spreg`'s 2SLS,
moments and covariance. For difference GMM, `plm::pgmm` is the
same estimator. For system GMM it uses other instruments, so its variance and
test functions run on our moments. For the dynamic spatial panel the tight
comparison is a second implementation, in dense matrices in the R script;
`SDPDmod` is the package, and differs as described below.

### What fails, and why

The 18 failures have established causes, none a fault here:

- **`sphet`, 6 rows.** `sphet::spreg(model = "error", het = TRUE)` instruments
  the filtered `X` with the unfiltered `X` in its second step, so it is
  another estimator, up to 1.6 standard errors from ours. `spreg`'s
  `GM_Error_Het` runs our algorithm and gives our estimates.
- **Definitions, 4 rows.** GWmodel's local standard errors are ours times a
  constant (1.016 and 1.035), from another denominator in `σ²`. And for `β`
  in the GMM error model we report the HC3 form, `spreg` the plain sandwich:
  25% apart at `N = 49`, 3% at 278, within 1% at 2,882.
- **`spreg`'s fixed-effects lag panel, 4 rows.** Its log-likelihood leaves out
  the constant `(NT/2) log(NT)`. Its standard errors count `T` periods in the
  trace terms, ours the `T − 1` that the unit effects leave; with `T` ours
  gives its number.

- **`SDPDmod`, 4 rows.** It searches `ρ` on a grid of 0.001 and here stops
  about 0.006 from the maximum of the likelihood (0.532 against 0.52639 with
  unit effects; a finer grid gives 0.5254). Its bias correction sums the series to infinity where ours stops at `T`, as
  the finite sample does. Its raw estimates with that infinite sum give its
  corrected ones to six decimals.

### What the comparison found

Adding the dynamic models found two faults, both predicted from reading the
sources and written in `rules.jl` before the run. The bias correction of the dynamic
spatial panel had a wrong term for `ρ`, and with period effects a second
one (finding 47). The Arellano–Bond tests used the wrong variance in one term,
1–7% of the statistic (finding 46). GS2SLS agreed. On the first run two
GS2SLS rows failed because the Python script left out a division
that is in our moments; the script was corrected, not the rule.

Adding gravity found the negative binomial's standard errors 220 to 390 times
too large, now fixed (finding 45). Before that, the first run
failed on three things that were wrong here, all since fixed: Gaussian and exponential GWR kernels cut at the bandwidth, a wrong variance
for GWR's local standard errors, and `fit_sac` stopping at an approximate
optimum (`docs/AUDIT.md`, findings 42–44). That run also showed that `spreg`'s
`method = "ord"` gives standard errors for `ρ` and `λ` 2–3% off its own
`"full"` and `"LU"` ones, so the script uses those.

## Speed

Seconds, best of five (one run if it took over 15 s), one thread everywhere,
AMD Ryzen 9 5900HX, Windows 11:

| Case | N | Model | Julia | first call | R | PySAL |
|---|---|---|---|---|---|---|
| lattice | 900 | SAR | 0.082 | 0.94 | 2.110 | 0.296 |
| | | SDM | 0.084 | 0.25 | 2.080 | 0.277 |
| | | SEM | 0.039 | 0.81 | 1.390 | 0.225 |
| | | GWR | 0.026 | 0.06 | 0.090 | 0.162 |
| parishes | 2,882 | SAR | 0.273 | 1.18 | 6.700 | 3.043 |
| | | SDM | 0.242 | 0.45 | 6.720 | 3.569 |
| | | SEM | 0.221 | 1.06 | 7.060 | 3.418 |
| | | GWR | 0.107 | 0.13 | 1.730 | 0.329 |
| lattice | 6,400 | SAR | 0.477 | 1.44 | 2.970 | 22.246 |
| | | SDM | 0.429 | 0.68 | 2.950 | 22.392 |
| | | SEM | 0.422 | 1.25 | 3.170 | 21.654 |
| | | GWR | 0.199 | 0.23 | 7.030 | 0.879 |

Read them with these in mind:

- **The first call still compiles a little.** Up to v0.9.2 the first SAR fit
  took 9.4–9.6 s. The common fits are now compiled when the package is
  installed (`src/precompile.jl`), which makes that step about 20 s longer.
  Fits outside that list still pay on first use. The models ran in the order
  shown, so SDM's first call already profits from SAR's.
- **The tools do not do the same work.** Above `N = 1000` our standard errors
  use probed traces (within 0.2% above). `spreg` inverts an `N × N` matrix,
  which is its cost at 6,400. R runs sparse Cholesky with `trW` traces, the
  traces included in the time.
- R used its stock BLAS. An optimised one would help it.
- GWR is bisquare with 100 neighbours. A Gaussian kernel uses every
  observation and costs more in every tool.

Not compared: discrete choice, MGWR and Stata.

## Running it

From the repository root, once `benchmark` is instantiated (see
`benchmark/README.md`). The R and Python packages go in `.rlib` and `.venv`
here, about 160 MB, both gitignored.

```bash
cd benchmark/crosslang && mkdir -p .rlib
Rscript -e 'install.packages(c("spatialreg","spdep","sphet","GWmodel","plm","SDPDmod"), lib=".rlib", repos="https://cloud.r-project.org")'
uv venv --python 3.13 .venv && uv pip install --python .venv/Scripts/python.exe -r requirements.txt

julia --project=.. make_inputs.jl
export OPENBLAS_NUM_THREADS=1
for c in columbus municipalities parishes; do      # may run in parallel
  julia --project=.. -t 1 run_julia.jl accuracy $c
  Rscript run_r.R accuracy $c
  .venv/Scripts/python.exe run_python.py accuracy $c
done
julia --project=.. -t 1 run_julia_panel_gravity.jl
Rscript run_r_panel_gravity.R
.venv/Scripts/python.exe run_python_panel.py
julia --project=.. -t 1 run_julia_iv_dynamic.jl
Rscript run_r_iv_dynamic.R
.venv/Scripts/python.exe run_python_iv.py
for c in lattice900 parishes lattice6400; do       # one at a time
  julia --project=.. -t 1 run_julia.jl timing $c
  Rscript run_r.R timing $c
  .venv/Scripts/python.exe run_python.py timing $c
done
julia compare.jl
```

`compare.jl` exits 1 if a rule fails without an established cause. The
parish accuracy case takes R about four minutes. `.venv/Scripts/python.exe`
is the Windows path; elsewhere it is `.venv/bin/python`.
