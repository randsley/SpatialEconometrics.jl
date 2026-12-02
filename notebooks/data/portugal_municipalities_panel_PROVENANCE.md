# portugal_municipalities_panel: provenance and attribution

> Source: Statistics Portugal (INE), indicators 0008272, 0008339, 0009934, 0009942, 0009947, 0010278, 0011866, reference periods 2015 to 2021, extracted 2026-12-02. Informação geográfica cedida pela Direção-Geral do Território (CAOP, CC-BY-4.0, https://creativecommons.org/licenses/by/4.0/)

INE data is open for reuse, commercial and otherwise, under EU Directive
2019/1024. INE retains copyright, and the one condition is that the source
be cited. CAOP is CC-BY-4.0 and the credit above is a condition of that
licence. Keep both with any published result.

Written 2026-12-02 by `write_panel` in PortugalINE.jl.

## Units and periods

**278 municipalities x 7 periods** (2015, 2016, 2017, 2018, 2019, 2020, 2021), keyed by DICO. The CSV is long: one row per unit and period, ordered by period and then by DICO. The same units are present in every period, so one weights matrix serves them all.

| dropped | count |
|---|---|
| boundaries missing from some indicator or period | 0 |
| island units with no boundary | 30 |
| units of another map (no value, no boundary) | 0 |
| other units with values and no boundary | 0 |

## Columns

| column | INE indicator | filter | language | extracted | missing (of 1946) |
|---|---|---|---|---|---|
| `rsi` | 0008339 | none | EN | 2026-12-02 | 0 |
| `ub` | 0010278 | Dim3=T | EN | 2026-12-02 | 0 |
| `income` | 0009934 | none | EN | 2026-12-02 | 45 |
| `gini` | 0009942 | none | EN | 2026-12-02 | 45 |
| `p80p20` | 0009947 | none | EN | 2026-12-02 | 45 |
| `pop` | 0008272 | Dim3=T, Dim4=T | EN | 2026-12-02 | 0 |
| `pop15_24` | 0008272 | Dim3=T, Dim4=2 | EN | 2026-12-02 | 0 |
| `pop25_64` | 0008272 | Dim3=T, Dim4=3 | EN | 2026-12-02 | 0 |
| `area_km2` | 0011866 | none | EN | 2026-12-02 | 0 |

## Boundaries

| | |
|---|---|
| CAOP edition | CAOP2024 |
| file | `caop2024_municipios.json` |
| SHA-256 | `b1c4afcdeea92fa31b95e6fc577be105b5ec3eb443cc7fbde7e848a93b32b197` |

## Weights

Queen contiguity: a shared vertex is enough.
**739 links**, mean degree 5.317, minimum 1, maximum 10. The GAL file is binary and not
row-standardised: standardise after any further subsetting, never before.

## What the join noticed

- 30 island municipalities have data but no boundary, which is expected: CAOP serves Madeira and the Azores separately and they have no land neighbours

## The columns

| column | INE indicator | filter | unit | missing cells (of 1946) |
|---|---|---|---|---|
| `rsi` | 0008339 | none | minimum-income (RSI) beneficiaries per 1000 residents aged 15-64 (per mille) | 0 |
| `ub` | 0010278 | Dim3=T | unemployment-benefit beneficiaries, both sexes (count) | 0 |
| `income` | 0009934 | none | median gross declared income per taxpayer (EUR) | 45 |
| `gini` | 0009942 | none | Gini of gross declared income net of IRS, per tax household (%) | 45 |
| `p80p20` | 0009947 | none | P80/P20 of gross declared income, tax households (ratio) | 45 |
| `pop` | 0008272 | Dim3=T, Dim4=T | resident population, both sexes, all ages (count) | 0 |
| `pop15_24` | 0008272 | Dim3=T, Dim4=2 | resident population aged 15-24 (count) | 0 |
| `pop25_64` | 0008272 | Dim3=T, Dim4=3 | resident population aged 25-64 (count) | 0 |
| `area_km2` | 0011866 | none | km2 | 0 |

Titles, as INE states them in Portuguese:

- **0008272** - População residente (N.º)
- **0008339** - Beneficiárias/os do rendimento social de inserção, da segurança social por 1000 habitantes em idade ativa (‰)
- **0009934** - Valor mediano do rendimento bruto declarado por sujeito passivo (€)
- **0009942** - Coeficiente de Gini do rendimento bruto declarado deduzido do IRS liquidado por agregado fiscal (%)
- **0009947** - Desigualdade na distribuição do rendimento bruto declarado dos agregados fiscais (P80/P20) ( N.º)
- **0010278** - Beneficiárias/os de subsídios de desemprego, da segurança social (N.º)
- **0011866** - Superfície (km²) das unidades territoriais

## Things to know before modelling

**There is no municipal poverty rate.** INE publishes the at-risk-of-poverty
rate only down to NUTS II. `rsi` counts beneficiaries of the means-tested
minimum income, so it measures poverty through take-up of a benefit, and
national changes to the benefit's rules move every municipality at once.
`ub` counts unemployment-benefit beneficiaries, not the unemployed: it
covers insured unemployment only. Divide by `pop15_24 + pop25_64` for a rate.

**Income is suppressed for some municipalities.** INE does not publish the
IRS statistics where the number of taxpayers is small. Municipalities with
a missing income in some year: 0203, 0204, 0510, 0708, 0802, 1007, 1211, 1812.

**Why 2015-2021.** It is the longest span each variable covers with a
single INE indicator. The successor series (0013420 for `rsi`, 0013383
for `ub`, 0012712-0012762 for income) continue to 2024 or 2025; the income
successors equal these series on 2018-2021, value for value.

Produced by `scripts/build_municipal_poverty_panel.jl` in
[PortugalINE.jl](https://github.com/randsley/PortugalINE.jl). It fails
rather than writes if an indicator is not at municipal level, lacks a year,
or leaves the panel short of 278 municipalities, or if a municipality
has no neighbours.
