# Notebooks

Two kinds of notebook live here. The numbered `.ipynb` files are linear
walkthroughs meant to be read top to bottom. The `interactive_*.jl` and
`teaching_*.jl` files are [Pluto](https://plutojl.org) notebooks with sliders,
where the point is to change something and watch the consequences.

## Running them

**Jupyter** (`.ipynb`) needs IJulia:

```julia
using Pkg; Pkg.add("IJulia")
using IJulia; notebook(dir = "notebooks")
```

**Pluto** (`.jl`):

```julia
using Pkg; Pkg.add("Pluto")
using Pluto; Pluto.run()
```

Each notebook activates the package environment itself, so no setup is needed
beyond the two commands above. `interactive_extensions_explorer.jl` is the
exception: it builds a temporary environment and installs Makie and Turing,
which takes a few minutes the first time.

**Google Colab** runs the numbered notebooks with no installation: follow a
notebook's badge in the table below. Colab's Julia runtime was Julia 1.12 in
November 2026; the package supports 1.10 and later. If Colab opens the
notebook with a Python runtime, choose *Runtime → Change runtime type →
Julia*. The first cell then installs the package, which takes several
minutes on a fresh Colab machine.

The first cell finds out where it is running. Inside a clone of the
repository it activates the clone. Anywhere else, such as Colab or an empty
folder, it installs the release named by `REV` from GitHub: under Jupyter into
the kernel's own environment, so that packages the kernel has already loaded
keep their versions, and otherwise into a temporary environment. It turns off
Pkg's automatic precompilation for the install: Colab's environment holds
hundreds of packages that were never precompiled, and compiling them all takes
over 20 minutes. `Pkg.precompile` then compiles only this package and its
dependencies, in parallel. The real-data notebooks (`04`, `05`, `11`–`13`, `15`, `16`, `18`, `19`, `21`–`25`) then read
`data/` from the clone, or download the same files from that release. So a
notebook outside a clone runs against the release, not against `master`.

**Checking them.** `python -I notebooks/check_notebooks.py [--jobs N]` runs each
numbered notebook's code cells in order, as one script in its own process,
against the clone, and exits non-zero if any notebook fails. CI runs it on
Julia 1.10 and 1 at every push. Locally all 24 take about 11 minutes, one at a time. The Pluto
notebooks are not included: they need Pluto and PlutoUI.

## Worked analyses

| Notebook | What it covers | Colab |
|---|---|---|
| `01_getting_started.ipynb` | Weights, a first SAR and SDM, effects | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/randsley/SpatialEconometrics.jl/blob/master/notebooks/01_getting_started.ipynb) |
| `02_spatial_panels.ipynb` | Static and dynamic panels, fixed effects, SEM | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/randsley/SpatialEconometrics.jl/blob/master/notebooks/02_spatial_panels.ipynb) |
| `03_gwr_gravity.ipynb` | Geographically weighted regression, gravity models | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/randsley/SpatialEconometrics.jl/blob/master/notebooks/03_gwr_gravity.ipynb) |
| `04_columbus_crime.ipynb` | **Real data.** The Anselin (1988) Columbus analysis end to end | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/randsley/SpatialEconometrics.jl/blob/master/notebooks/04_columbus_crime.ipynb) |
| `05_spatial_heterogeneity.ipynb` | **Real data.** Regimes, Chow tests, SKATER regionalisation | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/randsley/SpatialEconometrics.jl/blob/master/notebooks/05_spatial_heterogeneity.ipynb) |
| `06_spatial_causal.ipynb` | Spatial DiD with exposure, synthetic control with neighbour exclusion, shift-share, peer effects and the reflection problem | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/randsley/SpatialEconometrics.jl/blob/master/notebooks/06_spatial_causal.ipynb) |
| `07_space_time.ipynb` | STAR, spatio-temporal impulse responses, SpVAR with a causal ordering | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/randsley/SpatialEconometrics.jl/blob/master/notebooks/07_space_time.ipynb) |
| `08_networks_and_factors.ipynb` | Common factors: the CD test, the alpha exponent, CCE, spatio-temporal principal components | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/randsley/SpatialEconometrics.jl/blob/master/notebooks/08_networks_and_factors.ipynb) |
| `09_model_selection.ipynb` | Information criteria, Bayesian specification probabilities, convex combinations of weights | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/randsley/SpatialEconometrics.jl/blob/master/notebooks/09_model_selection.ipynb) |
| `10_diagnostics_and_robust_inference.ipynb` | The full LM battery, and Driscoll-Kraay and Conley standard errors checked against a sampling distribution | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/randsley/SpatialEconometrics.jl/blob/master/notebooks/10_diagnostics_and_robust_inference.ipynb) |
| `11_portugal_municipalities.ipynb` | **Real data.** 278 Portuguese municipalities: the battery, SAR/SEM/SDM, a coastal/interior regime split that rejects, a Conley bandwidth sweep, and `root_rho` with a smooth surface on the municipalities and on 2,882 parishes | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/randsley/SpatialEconometrics.jl/blob/master/notebooks/11_portugal_municipalities.ipynb) |
| `12_europe_regions.ipynb` | **Real data.** 223 EU NUTS-2 regions, growth 2012-2022: β-convergence that a spatial lag removes, country dummies that flip it to divergence, an old/new member-state regime split | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/randsley/SpatialEconometrics.jl/blob/master/notebooks/12_europe_regions.ipynb) |
| `13_europe_countries.ipynb` | **Real data.** 30 European economies, 1996-2025, from AMECO: spillovers against common shocks, with ρ̂ from −0.04 to 0.70 depending on the treatment, and a coefficient that does not move | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/randsley/SpatialEconometrics.jl/blob/master/notebooks/13_europe_countries.ipynb) |
| `14_dynamic_and_short_panels.ipynb` | Panel LM tests and a Hausman test with no degrees of freedom, Arellano-Bond against Blundell-Bond, GS2SLS for an endogenous regressor, the short-T M-estimator, common shocks with `L` = 0 and 1, and interactive effects against a factor the CD test misses | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/randsley/SpatialEconometrics.jl/blob/master/notebooks/14_dynamic_and_short_panels.ipynb) |
| `15_eu_shift_share.ipynb` | **Real data.** 1,164 EU NUTS 3 regions: a four-sector shift-share design, its Rotemberg weights and shock-level form, and a placebo in which both AKM and HC1 standard errors reject a true null most of the time | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/randsley/SpatialEconometrics.jl/blob/master/notebooks/15_eu_shift_share.ipynb) |
| `16_choosing_w.ipynb` | **Real data.** The 278 Portuguese municipalities under five weight matrices, two normalisations that flip the sign of ρ̂, higher orders with `order_weights` rather than `W²`, and a similarity channel that measures the regressors | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/randsley/SpatialEconometrics.jl/blob/master/notebooks/16_choosing_w.ipynb) |
| `17_beyond_linear_sar.ipynb` | The partially linear SAR and a smoother that takes part of ρ, coefficients that drift in time, and the spatial log-GARCH with a proxy `W` | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/randsley/SpatialEconometrics.jl/blob/master/notebooks/17_beyond_linear_sar.ipynb) |
| `18_reproducing_club_convergence.ipynb` | **Real data.** A published study rerun: Furková (2020), club convergence of EU NUTS-2 regions, with success criteria fixed before the run; reading a convergence speed from a SAR's total effect, not its β | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/randsley/SpatialEconometrics.jl/blob/master/notebooks/18_reproducing_club_convergence.ipynb) |
| `19_reproducing_mixed_w_covid.ipynb` | **Real data.** A published study rerun on the authors' own files: Szysz & Torój (2023), COVID-19 cases and excess deaths in 189 EU regions with two weight matrices, one for borders and one for countries; a mixed-W likelihood written out and checked against `fit_sac`, and why spdep's Moran's I differs from `moran_global` | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/randsley/SpatialEconometrics.jl/blob/master/notebooks/19_reproducing_mixed_w_covid.ipynb) |
| `21_zelinsky_poverty_sdm_retest.ipynb` | **Real data.** A published study re-tested on newer open data: Zelinsky (2014), the at-risk-of-poverty rate in about 180 EU regions in 2022 and 2023, a spatial Durbin model with six nearest neighbours; direct, indirect and total impacts against the paper's, a significant `W·X` coefficient beside an insignificant spillover, and why the paper's likelihood-ratio test cannot be right | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/randsley/SpatialEconometrics.jl/blob/master/notebooks/21_zelinsky_poverty_sdm_retest.ipynb) |
| `22_zelinsky_poverty_panel_fe.ipynb` | **Real data.** Notebook 21's model as a panel, 2021–2023, with region and year fixed effects (`fit_spatial_panel(SDM(), TwoWayFE(), …)`): the spatial lag and the impacts vanish within regions; a reading rule separates uninformative estimates from contradictions, and long-term unemployment's cross-section effect turns out to be a between-region one | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/randsley/SpatialEconometrics.jl/blob/master/notebooks/22_zelinsky_poverty_panel_fe.ipynb) |
| `23_portugal_poverty_panel_fe.ipynb` | **Real data.** Notebook 22's panel on Portugal's 270 mainland municipalities, 2015–2021: minimum-income recipients as the poverty measure, municipality and year fixed effects, six nearest neighbours and queen contiguity. Spatial dependence survives the fixed effects but a lag and an error fit equally well; income works within municipalities and unemployment does not | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/randsley/SpatialEconometrics.jl/blob/master/notebooks/23_portugal_poverty_panel_fe.ipynb) |
| `24_portugal_poverty_panel_2024.ipynb` | **Real data.** Notebook 23 over 2015–2024, each INE series joined to its NUTS 2024 successor after checks. Ten years separate a spatial lag from correlated errors, through an income spillover that is positive within municipalities and negative between them | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/randsley/SpatialEconometrics.jl/blob/master/notebooks/24_portugal_poverty_panel_2024.ipynb) |
| `25_portugal_poverty_dynamic_panel.ipynb` | **Real data.** The dynamic spatial Durbin panel (Yu, de Jong & Lee bias correction) on the same panel: strong persistence, a spatial lag that survives it, notebook 24's income spillover gone, and an unemployment effect that builds up over the years | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/randsley/SpatialEconometrics.jl/blob/master/notebooks/25_portugal_poverty_dynamic_panel.ipynb) |

`06` to `10`, `14` and `17` use simulated data throughout and print the
data-generating process before each fit, so every number has a known answer to
be read against. That is deliberate: they cover the parts of the package where
a plausible wrong answer is hardest to spot, and several turn on a result that
contradicts the obvious reading. Where one sample cannot show a bias, they run
a small Monte Carlo inside the notebook. The numbers quoted in their text come
from Julia 1.13; Julia 1.10 draws different random numbers, so its output
differs in detail but not in conclusion.

`11` is the counterpart on real data at a sample size that supports it, and it
is worth reading against `04` and `05`, which run the same tests on 49
Columbus neighbourhoods. The LM battery settles nothing on Columbus and
predicts the right model here; the Chow test fails to reject on Columbus's
north/south split and rejects on Portugal's coastal/interior one. Same tests,
same package, opposite conclusions — which is the most useful thing a pair of
notebooks can show.

`12` and `13` take the same tools across borders, and both turn on the same
point: in Europe, much of what a spatial lag finds is national or common to
everyone. In `12`, country dummies explain 60% of regional growth and turn ρ̂
from +0.58 to −0.23. In `13`, year effects and common correlated effects take
ρ̂ from 0.70 to 0.48 and then to −0.04, and the last estimator fails its own
Sargan test. `13` is the real-data counterpart of the simulation in `08`.

`15` and `16` are about the inputs rather than the estimators. `15` runs a
shift-share design on 1,164 EU regions and finds that with four sectors no
standard error survives a placebo test. `16` fits the same model on the
Portuguese municipalities under different weight matrices and shows how much
of ρ̂ belongs to the choice of `W`.

`18`, `19`, `21` and `22` rerun published studies. `18` (Furková 2020) and
`19` (Szysz & Torój 2023, on the authors' own files) fix their criteria for
success before the first fit, so a failure is reported as one. `21` and `22`
re-test Zelinsky (2014) on 2021–2023 Eurostat data, because the paper's own
data cannot be rebuilt: the cross-section keeps the paper's core and its point
of method (a significant `W·X` coefficient beside an insignificant spillover),
two of its conclusions fail, and its likelihood-ratio statistics are
impossible for the comparison it reports. As a fixed-effects panel, the
spatial lag and the impacts vanish within regions.

`23` to `25` take the same question to Portugal's municipalities, where more
years are available, and, like `22`, read each estimate through a stated
reading rule that separates an uninformative estimate from a contradiction. Seven years (`23`) keep the spatial dependence but cannot tell a lag
from correlated errors; ten years (`24`, on series joined across INE's 2023
code change) can, through an income spillover that runs opposite ways within
and between municipalities; and a dynamic panel (`25`) shows that spillover
was a dynamic effect, while unemployment's effect builds up over the years.

## Interactive

| Notebook | What you can vary |
|---|---|
| `teaching_lm_battery.jl` | ρ, λ, lattice size, noise — watch the specification test recover (or fail to recover) the true process |
| `interactive_spatial_explorer.jl` | The basic SAR fit |
| `interactive_higher_order_explorer.jl` | SAR vs SDM, higher-order structures |
| `interactive_gwr_explorer.jl` | GWR bandwidth and kernel |
| `interactive_probit_explorer.jl` | Spatial probit |
| `interactive_filtering_explorer.jl` | Eigenvector spatial filtering |
| `interactive_extensions_explorer.jl` | The Makie and Turing extensions |

## Using these in teaching

`04`, `05` and `teaching_lm_battery.jl` were written with a course in mind and
each ends with exercises. A sequence that works:

1. **`teaching_lm_battery.jl`** first, before any real data. Students generate
   data from a process they choose, so they can see what the test is supposed to
   recover before being asked to trust it on data where the answer is unknown.
   The exercise that matters most is setting ρ = λ = 0 and counting rejections
   across seeds.
2. **`04_columbus_crime.ipynb`** next, on the dataset the field has used since
   1988. The robust lag statistic there lands just short of the 5% critical
   value, which makes it a better discussion than a clean verdict would have
   been.
3. **`05_spatial_heterogeneity.ipynb`** last. Its regime table looks like a
   finding and the Chow test says it is not, which is the point.

The exercises are deliberately open at the end — several have no single right
answer, and a few (the power question in `05`, the weight-matrix question in
`04`) are worth a seminar rather than a solution.

## Data

The real datasets are all in `data/`, each with a provenance file that names
its sources, codes, period, extraction date and credits.

### Portuguese municipalities, 2023

`portugal_municipalities.csv` carries **308 municipalities**
(278 mainland, 30 in Madeira and the Azores) with per capita purchasing power,
its share of the national total, the purchasing-power dynamism factor,
population density and the ageing ratio, all for 2023.

It is a better teaching set than Columbus in every dimension that matters.
Columbus has 49 units; this has 278 contiguous ones, which is enough for the
asymptotics the estimators assume to mean something. Its coastal/interior split
is a regime boundary that corresponds to something, where Columbus offers a
north/south dummy on which the Chow test declines to reject. And purchasing
power across Portuguese
municipalities is spatially dependent for reasons nobody has to invent:
Lisboa at 181.4 and Porto at 162.2 against a municipal mean of 82.5.

Two warnings before modelling. The 30 island municipalities have no land
border with the mainland, so the weights files here cover the 278 mainland
units only. Among themselves the islands share 32 queen links, and five
municipalities have no neighbour at all, each alone on its island: Porto
Santo, Vila do Porto, Santa Cruz da Graciosa, Horta and Corvo (CAOP2024, as
PortugalINE.jl's web-map build checks). A contiguity `W` over all 308
therefore has five zero rows, and row-standardising divides by zero. Filter
on the `mainland` column, or use a weighting that gives every unit neighbours.
And
`purchasing_power`, `pp_share_national` and `pp_dynamism` all come from the
same INE study, so they are not independent of one another.

The weights are here too. `portugal_municipalities_queen.gal` and
`..._rook.gal` are GeoDa GAL contiguity files over the 278 mainland
municipalities, and `..._centroids.csv` has their area-weighted centroids for
distance- or neighbour-based weightings. `read_gal` reads them directly and
row-standardises on the way in; the files themselves hold binary contiguity.
The DICO ordering matches the attribute CSV once both are sorted, so no lookup
table is needed.

Queen has 739 links and rook 737: they differ by exactly two pairs, Mêda with
Sernancelhe and Lisboa with Vila Franca de Xira, which meet at a single point
rather than along a border. Mean degree is 5.32, the minimum is 1 (Nazaré) and
no municipality is isolated.

The spatial dependence is real and strong, not a teaching fiction: Moran's I on
purchasing power is **0.445** with z = 12.1, and still **0.336** on the OLS
residuals, so it is not merely inherited from density and age. The LM battery
rejects both ways (lag 40.0, error 77.6) and the robust pair points at the
error model five times more firmly than the lag (robust lag 8.8, p 0.003;
robust error 46.4, p 1e-11). The likelihood then agrees: SEM beats SAR by 34
AIC points. A SAR fit gives ρ = 0.379, log density +3.57 and the ageing ratio
−0.0244 per point of the ratio, or about −2.4 index points per hundred:
denser municipalities richer, older ones poorer.

`11_portugal_municipalities.ipynb` works all of that through.

All five files come from one run of `scripts/build_notebook_dataset.jl` in
[PortugalINE.jl](https://github.com/randsley/PortugalINE.jl): indicators from
INE's API, boundaries from DGT's CAOP, joined on DICO. Full provenance,
including every indicator's title and the reasons behind each choice, is in
`portugal_municipalities_PROVENANCE.md`.

Two licences apply and each requires its credit, so keep both with any
published result:

> Source: Statistics Portugal (INE), indicators 0014580, 0014581, 0014582,
> 0013189 and 0012909, reference period 2023, extracted 2026-11-07.
>
> Informação geográfica cedida pela Direção-Geral do Território

INE data is open for reuse under EU Directive 2019/1024 with copyright
retained, and CAOP2025 is CC-BY-4.0.

### Portuguese municipalities, 2015–2021 (panel)

`portugal_municipalities_panel.csv` holds the 278 mainland municipalities for
each year 2015–2021 (long: one row per municipality and year): minimum-income
(RSI) recipients per 1,000 residents aged 15–64, unemployment-benefit
recipients, the median gross income per taxpayer, the Gini and P80/P20 of
declared income, resident population (total, 15–24, 25–64) and area. Income
and the two inequality measures are suppressed for 8 small municipalities in
some years (45 cells). `..._queen.gal` (739 links, the same as
`portugal_municipalities_queen.gal`) and `..._centroids.csv` (EPSG:3763
metres) go with it. INE publishes no municipal poverty rate, so RSI take-up
stands in for one; `portugal_municipalities_panel_PROVENANCE.md` says what
that implies. Built by `scripts/build_municipal_poverty_panel.jl` in
[PortugalINE.jl](https://github.com/randsley/PortugalINE.jl).

> Source: Statistics Portugal (INE), indicators 0008272, 0008339, 0009934,
> 0009942, 0009947, 0010278, 0011866, reference periods 2015 to 2021,
> extracted 2026-12-02.
>
> Informação geográfica cedida pela Direção-Geral do Território (CAOP, CC-BY-4.0)

### Portuguese municipalities, 2015–2024 (panel, spliced)

`portugal_municipalities_panel_2024.csv` extends the panel above to 2015–2024
for the same 278 mainland municipalities. INE moved its municipal series to
the NUTS 2024 map in 2023 under new codes, so each column joins an old
indicator to its successor with `splice_indicators` in PortugalINE.jl:

- **Overlapping series must agree.** Income, inequality and population
  overlap, and the old and new series are equal there (two 2019 incomes
  differ by €1).
- **Series without an overlap need a stated reason.** The RSI and
  unemployment-benefit counts have no overlapping year. They join on the
  same definition and source, and on municipal sums that keep the same share
  of the national totals across the break. The provenance file records the
  reason.

INE's RSI rate could not be joined: the old and new rates use different
population denominators. The file therefore carries the count (`rsi_n`), and
notebooks 24–25 divide it by `pop`. From 2021 INE's population estimates are
built from administrative records, which can move any per-capita figure at
2020/2021. `..._queen.gal` and `..._centroids.csv` go with the file, and
`portugal_municipalities_panel_2024_PROVENANCE.md` lists every indicator and
check. Built by `scripts/build_municipal_poverty_panel_2024.jl` in
[PortugalINE.jl](https://github.com/randsley/PortugalINE.jl).

> Source: Statistics Portugal (INE), indicators 0008251, 0008272, 0009934,
> 0009942, 0009947, 0010278, 0011866, 0012716, 0012744, 0012749, 0012917,
> 0013383, 0013417, reference periods 2015 to 2024, extracted 2026-12-02.
>
> Informação geográfica cedida pela Direção-Geral do Território (CAOP, CC-BY-4.0)

### EU NUTS 3 regions, 2010-2019

`eu_nuts3_shiftshare.csv` holds **1,164 EU27 NUTS 3 regions** (NUTS 2024)
over 2010-2019: total employment, employment in agriculture (A), industry
(B–E) and construction (F), the remainder, and GDP per inhabitant.
`eu_nuts3_shiftshare_queen.gal` is queen contiguity from the GISCO boundaries,
with the 34 regions that share no vertex linked to their nearest region.
Germany, Austria and Spain publish only these three sectors at NUTS 3, which
is why there are four and not ten. `15_eu_shift_share.ipynb` uses them; they
were built for the research in `research/trace_cfe/` and are copied unchanged.
Provenance is in `eu_nuts3_shiftshare_PROVENANCE.md`.

> Source: Eurostat (`nama_10r_3empers`, `nama_10r_3gdp`), extracted
> 2026-11-30, CC BY 4.0.
>
> Administrative boundaries: © EuroGeographics (GISCO terms).

### COVID-19 regions, 2020 (weights only)

`covid_nuts2021_queen.gal` is queen contiguity for the **189 regions** of
Szysz & Torój (2023): NUTS 2 (2021), NUTS 1 in Germany, 19 EU countries,
built from the GISCO polygons their script reads. `covid_nuts2021_regions.csv`
holds each region's label point, for inverse-distance weights. The variables
are **not** here: the authors' replication files have no licence, so
`19_reproducing_mixed_w_covid.ipynb` downloads them from a pinned commit and
checks their SHA-256. Provenance is in `covid_nuts2021_PROVENANCE.md`.

> Administrative boundaries: © EuroGeographics (GISCO terms).

### COVID-19 regions, 2020, open rebuild (in progress)

`covid_open_regions.csv`, `covid_open_countries.csv`, `covid_open_queen.gal`
and `covid_open_cases_sources.csv` rebuild the variables of Szysz & Torój
(2023) from primary sources (Eurostat, each country's case data, the European
Parliament's surveys, OxCGRT, Schillaci 2020) on **190 NUTS 2024 regions**, for
a notebook that refits the paper on open data. Built by
`build/build_covid_open.py`, whose header states the rules; sources, licences
and credits are in `covid_open_PROVENANCE.md`. Pollution (EEA PM2.5) is not yet
built. The Greek case counts come from iMEdD Lab under CC BY-NC.

### EU regional poverty, 2014–2023

`poverty_regions.csv` holds, for the 242 NUTS 2021 level 2 regions of the
EU27 and each year 2014–2023, the five variables of Zelinsky (2014): the
at-risk-of-poverty rate, household disposable income per head (PPS),
long-term unemployment, the share of adults with at most lower secondary
education, and population density, each with its Eurostat flag; blanks where
Eurostat publishes no value. `poverty_points.csv` holds each region's label
point, for nearest-neighbour weights. Built by `build/build_poverty.py`;
provenance in `poverty_PROVENANCE.md`.

> Source: Eurostat (CC BY 4.0). Administrative boundaries: © EuroGeographics (GISCO terms).

### European regions and countries

Two panels, built together by `data/build/build_europe.jl` and documented in
`europe_PROVENANCE.md`.

`europe_nuts2.csv` is a **regional panel of 247 NUTS-2 regions** (2024
classification) in the EU27, Norway and Switzerland, 1999-2025: GDP in euros
and in PPS per head, a real GDP volume index, population, employment,
unemployment and investment, from Eurostat's regional tables. The outermost
regions, Ceuta, Melilla and Svalbard are left out. The panel is unbalanced,
because NUTS 2024 redrew regions in several countries and some tables have no
back series for the new units; real growth over 2010-2022 is complete for 234
regions. Eleven regions are islands with no land neighbour, so the queen and
rook files have eleven zero rows: drop them, or build k-nearest-neighbour weights from
the EPSG:3035 centroids in `europe_nuts2_regions.csv`.

`europe_ameco.csv` is a **country panel of 30 countries** (the EU27, Norway,
Switzerland and Iceland) from the Commission's AMECO database: GDP, real
GDP, population, employment, unemployment, investment, compensation, capital
stock and trade, with the Commission's forecast years removed. Thirty units
suit a static spatial panel, not methods whose asymptotics need many units.

`12_europe_regions.ipynb` and `18_reproducing_club_convergence.ipynb` use the
regional panel and `13_europe_countries.ipynb` the country panel.

The same build feeds the [SpatialAtlas.jl](https://github.com/randsley/SpatialAtlas.jl)
globe map: `build/build_europe_layer.jl` writes a web-map layer of all 258
regions, the 11 outermost ones included, with OpenStreetMap boundaries
clipped to land. It writes into the atlas, not into `data/`.

Three credits apply:

> Source: Eurostat, regional statistics, extracted 2026-11-09.
>
> Source: European Commission, DG ECFIN, AMECO database, 2026 release,
> extracted 2026-11-09.
>
> Boundaries: © OpenStreetMap contributors, available under the Open
> Database License (ODbL)

Eurostat and AMECO values may be reused, commercially or not, with the
source acknowledged. The five files derived from OpenStreetMap boundaries
(the two centroid files and the three `.gal` files) are offered under the
ODbL, which also permits commercial use: credit OpenStreetMap, and offer any
adapted version you publish under the ODbL too. The package's MIT licence
does not extend to them.

### Columbus, Ohio, 1980

`columbus.csv` and `columbus.gal` are the Columbus, Ohio 1980 neighbourhood
crime data: 49 contiguous planning neighbourhoods, with crime rate, household
income and housing value, plus the first-order contiguity structure in GeoDa
GAL format. Smaller and older than the Portuguese set, and kept because it is
the dataset the field has used since 1988 and the one with a published result
to check against.

Taken from the [libpysal](https://github.com/pysal/libpysal) example
collection, which carries the values published in:

> Anselin, L. (1988). *Spatial Econometrics: Methods and Models*. Dordrecht:
> Kluwer Academic.

OLS on these data reproduces the published result,
`CRIME = 68.619 − 1.597·INC − 0.274·HOVAL` with R² = 0.5524, which is a useful
first check that your environment is working.
