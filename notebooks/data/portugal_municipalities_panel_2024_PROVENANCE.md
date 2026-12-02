# portugal_municipalities_panel_2024: provenance and attribution

> Source: Statistics Portugal (INE), indicators 0008251, 0008272, 0009934, 0009942, 0009947, 0010278, 0011866, 0012716, 0012744, 0012749, 0012917, 0013383, 0013417, reference periods 2015 to 2024, extracted 2026-12-02. Informação geográfica cedida pela Direção-Geral do Território (CAOP, CC-BY-4.0, https://creativecommons.org/licenses/by/4.0/)

INE data is open for reuse, commercial and otherwise, under EU Directive
2019/1024. INE retains copyright, and the one condition is that the source
be cited. CAOP is CC-BY-4.0 and the credit above is a condition of that
licence. Keep both with any published result.

Written 2026-12-02 by `write_panel` in PortugalINE.jl.

## Units and periods

**278 municipalities x 10 periods** (2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024), keyed by DICO. The CSV is long: one row per unit and period, ordered by period and then by DICO. The same units are present in every period, so one weights matrix serves them all.

| dropped | count |
|---|---|
| boundaries missing from some indicator or period | 0 |
| island units with no boundary | 30 |
| units of another map (no value, no boundary) | 0 |
| other units with values and no boundary | 0 |

## Columns

| column | INE indicator | filter | language | extracted | missing (of 2780) |
|---|---|---|---|---|---|
| `rsi_n` | 0008251 (2015-2022) + 0013417 (2023-2024) | none | PT | 2026-12-02 | 0 |
| `ub` | 0010278 (2015-2022) + 0013383 (2023-2024) | Dim3=T | PT | 2026-12-02 | 0 |
| `income` | 0009934 (2015-2017) + 0012749 (2018-2024) | none | PT | 2026-12-02 | 62 |
| `gini` | 0009942 (2015-2017) + 0012744 (2018-2024) | none | PT | 2026-12-02 | 62 |
| `p80p20` | 0009947 (2015-2017) + 0012716 (2018-2024) | none | PT | 2026-12-02 | 62 |
| `pop` | 0008272 (2015-2020) + 0012917 (2021-2024) | Dim3=T, Dim4=T | PT | 2026-12-02 | 0 |
| `pop15_24` | 0008272 (2015-2020) + 0012917 (2021-2024) | Dim3=T, Dim4=2 | PT | 2026-12-02 | 0 |
| `pop25_64` | 0008272 (2015-2020) + 0012917 (2021-2024) | Dim3=T, Dim4=3 | PT | 2026-12-02 | 0 |
| `area_km2` | 0011866 | none | PT | 2026-12-02 | 0 |

## Spliced columns

These columns join successive INE indicators (`splice_indicators`).

- `rsi_n`: 0008251 for 2015-2022, 0013417 for 2023-2024. Why the splice is sound: the old and new indicators carry the same definition note, word for word, and the same source (Instituto de Informática, social security); municipalities are the same on the NUTS 2013 and NUTS 2024 maps; the sum over the 308 municipalities stays at the same share of INE's national total (0005982) in every year 2015-2025, on both sides of the break; and the spread of municipal changes from 2022 to 2023 is within the range of the other years
- `ub`: 0010278 for 2015-2022, 0013383 for 2023-2024. Why the splice is sound: the old and new indicators carry the same definition note, word for word, and the same source (Instituto de Informática, social security); municipalities are the same on the NUTS 2013 and NUTS 2024 maps; the sum over the 308 municipalities stays at the same share of INE's national total (0004348) in every year 2015-2025, on both sides of the break; and the spread of municipal changes from 2022 to 2023 is within the range of the other years
- `income`: 0009934 for 2015-2017, 0012749 for 2018-2024. Where the series overlap (2018, 2019, 2020, 2021), 1190 unit values were compared and agree within 1 (largest difference 1).
- `gini`: 0009942 for 2015-2017, 0012744 for 2018-2024. Where the series overlap (2018, 2019, 2020, 2021), 1190 unit values were compared and all are equal.
- `p80p20`: 0009947 for 2015-2017, 0012716 for 2018-2024. Where the series overlap (2018, 2019, 2020, 2021), 1190 unit values were compared and all are equal.
- `pop`: 0008272 for 2015-2020, 0012917 for 2021-2024. Where the series overlap (2021, 2022, 2023), 924 unit values were compared and all are equal.
- `pop15_24`: 0008272 for 2015-2020, 0012917 for 2021-2024. Where the series overlap (2021, 2022, 2023), 924 unit values were compared and all are equal.
- `pop25_64`: 0008272 for 2015-2020, 0012917 for 2021-2024. Where the series overlap (2021, 2022, 2023), 924 unit values were compared and all are equal.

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

| column | unit | missing cells (of 2780) |
|---|---|---|
| `rsi_n` | minimum-income (RSI) beneficiaries, all ages (count) | 0 |
| `ub` | unemployment-benefit beneficiaries, both sexes (count) | 0 |
| `income` | median gross declared income per taxpayer (EUR) | 62 |
| `gini` | Gini of gross declared income net of IRS, per tax household (%) | 62 |
| `p80p20` | P80/P20 of gross declared income, tax households (ratio) | 62 |
| `pop` | resident population, both sexes, all ages (count) | 0 |
| `pop15_24` | resident population aged 15-24 (count) | 0 |
| `pop25_64` | resident population aged 25-64 (count) | 0 |
| `area_km2` | km2 | 0 |

Titles, as INE states them in Portuguese:

- **0008251** - Beneficiárias/os do rendimento social de inserção, da segurança social (N.º)
- **0008272** - População residente (N.º)
- **0009934** - Valor mediano do rendimento bruto declarado por sujeito passivo (€)
- **0009942** - Coeficiente de Gini do rendimento bruto declarado deduzido do IRS liquidado por agregado fiscal (%)
- **0009947** - Desigualdade na distribuição do rendimento bruto declarado dos agregados fiscais (P80/P20) ( N.º)
- **0010278** - Beneficiárias/os de subsídios de desemprego, da segurança social (N.º)
- **0011866** - Superfície (km²) das unidades territoriais
- **0012716** - Desigualdade na distribuição do rendimento bruto declarado dos agregados fiscais (P80/P20 - N.º)
- **0012744** - Coeficiente de Gini do rendimento bruto declarado deduzido do IRS liquidado por agregado fiscal (%)
- **0012749** - Valor mediano do rendimento bruto declarado por sujeito passivo (€)
- **0012917** - População residente (N.º)
- **0013383** - Beneficiárias/os de subsídios de desemprego, da segurança social (N.º)
- **0013417** - Beneficiárias/os do rendimento social de inserção, da segurança social (N.º)

## Things to know before modelling

**There is no municipal poverty rate, and here no RSI rate either.** INE
publishes the at-risk-of-poverty rate only down to NUTS II. Its RSI rate
per 1000 residents aged 15-64 changed denominator between the old
indicator (0008339, to 2022) and the new (0013420, from 2023, revised to
the population estimates of June 2026), and it cannot be rebuilt from the
published counts. So this panel carries `rsi_n`, the count of all
beneficiaries (children included); divide it by `pop` for a rate. That rate
is not the one in `portugal_municipalities_panel.csv`.

**Population estimates change method in 2021.** From 2021 INE builds them
from administrative records (the note on 0008272 and 0012917), so every
per-capita figure can move at 2020/2021 for that reason alone.

**Income is suppressed for some municipalities.** Municipalities with a
missing income in some year: 0203, 0204, 0510, 0708, 0802, 1007, 1211, 1812.

Produced by `scripts/build_municipal_poverty_panel_2024.jl` in
[PortugalINE.jl](https://github.com/randsley/PortugalINE.jl). It refuses to
write if an indicator is not at municipal level or lacks a year, if a filter
code means different categories in two parts of a column, if spliced series
disagree where they overlap, or if the panel falls short of 278 municipalities.
