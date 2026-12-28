# Against R and PySAL

The same files, fitted here, in R and in Python, and compared number by
number. Every script reads the inputs that `make_inputs.jl` writes, with
17 significant digits and one list of weights, so nothing differs before the
fit. The tolerances are in `rules.jl`, written before the first run.

| Tool | Versions (2026-12-28) |
|---|---|
| Julia 1.13.5 | this package, after AUDIT findings 42–44 |
| R 4.6.2 | `spatialreg` 1.4-3, `spdep` 1.4-3, `sphet` 2.1-1, `GWmodel` 2.4-1 |
| Python 3.13 | `spreg` 1.9.2, `libpysal` 4.15.1, `mgwr` 2.2.1 (`requirements.txt`) |

Data: Columbus (`N = 49`), Portuguese municipalities (278) and parishes
(2,882) from `notebooks/data`, whose provenance files carry the credits, and
two simulated rook lattices for timing only.

## Accuracy

133 of 143 rules hold (`compare_output.md` has every row). Largest
discrepancy over the three datasets, estimates in units of the other tool's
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

### What fails, and why

The ten failures have two kinds of cause, neither a fault here:

- **`sphet`, 6 rows.** `sphet::spreg(model = "error", het = TRUE)` instruments
  the filtered `X` with the unfiltered `X` in its second step, so it is
  another estimator, up to 1.6 standard errors from ours. `spreg`'s
  `GM_Error_Het` runs our algorithm and gives our estimates.
- **Definitions, 4 rows.** GWmodel's local standard errors are ours times a
  constant (1.016 and 1.035), from another denominator in `σ²`. And for `β`
  in the GMM error model we report the HC3 form, `spreg` the plain sandwich:
  25% apart at `N = 49`, 3% at 278, within 1% at 2,882.

### What the comparison found

The first run failed on three things that were wrong here, all since fixed:
Gaussian and exponential GWR kernels cut at the bandwidth, a wrong variance
for GWR's local standard errors, and `fit_sac` stopping at an approximate
optimum (`docs/AUDIT.md`, findings 42–44). It also showed that `spreg`'s
`method = "ord"` gives standard errors for `ρ` and `λ` 2–3% off its own
`"full"` and `"LU"` ones, so the script uses those.

## Speed

Seconds, best of five (one run if it took over 15 s), one thread everywhere,
AMD Ryzen 9 5900HX, Windows 11:

| Case | N | Model | Julia | first call | R | PySAL |
|---|---|---|---|---|---|---|
| lattice | 900 | SAR | 0.284 | 9.62 | 2.110 | 0.296 |
| | | SDM | 0.287 | 0.61 | 2.080 | 0.277 |
| | | SEM | 0.036 | 6.14 | 1.390 | 0.225 |
| | | GWR | 0.028 | 2.70 | 0.090 | 0.162 |
| parishes | 2,882 | SAR | 0.243 | 9.43 | 6.700 | 3.043 |
| | | SDM | 0.235 | 0.57 | 6.720 | 3.569 |
| | | SEM | 0.216 | 6.44 | 7.060 | 3.418 |
| | | GWR | 0.097 | 2.73 | 1.730 | 0.329 |
| lattice | 6,400 | SAR | 0.424 | 9.63 | 2.970 | 22.246 |
| | | SDM | 0.429 | 0.74 | 2.950 | 22.392 |
| | | SEM | 0.422 | 6.29 | 3.170 | 21.654 |
| | | GWR | 0.198 | 2.70 | 7.030 | 0.879 |

Read them with these in mind:

- **The first call compiles.** A single fit in a fresh session is slower here
  than in R or Python at most of these sizes. The models ran in the order
  shown, so SDM's first call already profits from SAR's.
- **The tools do not do the same work.** Above `N = 1000` our standard errors
  use probed traces (within 0.2% above). `spreg` inverts an `N × N` matrix,
  which is its cost at 6,400. R runs sparse Cholesky with `trW` traces, the
  traces included in the time.
- R used its stock BLAS. An optimised one would help it.
- GWR is bisquare with 100 neighbours. A Gaussian kernel uses every
  observation and costs more in every tool.

Not compared: panels, GS2SLS, gravity, discrete choice, MGWR and Stata.

## Running it

From the repository root, once `benchmark` is instantiated (see
`benchmark/README.md`). The R and Python packages go in `.rlib` and `.venv`
here, about 160 MB, both gitignored.

```bash
cd benchmark/crosslang && mkdir -p .rlib
Rscript -e 'install.packages(c("spatialreg","spdep","sphet","GWmodel"), lib=".rlib", repos="https://cloud.r-project.org")'
uv venv --python 3.13 .venv && uv pip install --python .venv/Scripts/python.exe -r requirements.txt

julia --project=.. make_inputs.jl
export OPENBLAS_NUM_THREADS=1
for c in columbus municipalities parishes; do      # may run in parallel
  julia --project=.. -t 1 run_julia.jl accuracy $c
  Rscript run_r.R accuracy $c
  .venv/Scripts/python.exe run_python.py accuracy $c
done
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
