# EU regional poverty, 2014–2023 (for notebooks 21 and 22): provenance

Two files built by `notebooks/data/build/build_poverty.py` on 2026-12-02. The
script's header states the rules (U1, U1a, U2, V1–V6, P1), fixed before any
model was run. Every download is listed with its URL, size, SHA-256 and date
in `notebooks/data/build/cache/poverty/MANIFEST.tsv` (gitignored), and a
changed download stops the build.

The variables are those of Zelinsky, T. (2014), "Regional poverty levels in
the European Union: a spatial econometric approach", *Economy of Region*
2014(2), 62–69, doi:10.17059/2014-2-6, rebuilt from Eurostat's open tables
for recent years. The paper's own 2007–2009 regional poverty rates are not in
those tables for AT BE DE FR NL PL UK.

| file | rows | contents |
|---|---|---|
| `poverty_regions.csv` | 2,420 | one row per NUTS 2021 level 2 region of the EU27 (242) and year (2014–2023): `nuts_id`, `country`, `year`, then `arop`, `income`, `ltu`, `edu`, `density`, each followed by its Eurostat flag (`_flag`). A blank value means Eurostat publishes none for that code and year |
| `poverty_points.csv` | 242 | `nuts_id`, `country`, `lon`, `lat`: centroid of the region's largest polygon part in longitude-latitude, from GISCO `NUTS_RG_01M_2021_4326`, level 2 |

## Variables

| variable | Eurostat table and key | unit |
|---|---|---|
| `arop` | `ilc_li41`, `A.PC.<geo>` | at-risk-of-poverty rate after social transfers, % (EU-SILC survey year; income year t − 1 in most countries) |
| `income` | `nama_10r_2hhinc`, `A.PPS_EU27_2020_HAB.BAL.B6N.<geo>` | disposable income of private households, PPS (EU27_2020) per inhabitant. The paper used PPCS (PPS based on final consumption), which is no longer published |
| `ltu` | `lfst_r_lfu2ltu`, `A.TOTAL.T.Y15-74.PC_ACT.<geo>` | long-term unemployment (12 months or more), % of the active population aged 15–74 |
| `edu` | `edat_lfse_04`, `A.T.ED0-2.Y25-64.PC.<geo>` | % of people aged 25–64 with at most lower secondary education (ISCED 2011 0–2) |
| `density` | `demo_r_d3dens`, `A.PER_KM2.<geo>` | persons per km² |

Flags as Eurostat publishes them: `b` break in series, `u` low reliability,
`e` estimated, `p` provisional, `d` definition differs; combinations are
written together (`bu`).

## Units and NUTS versions

Eurostat publishes some variables for the Netherlands and Portugal only on
NUTS 2024 codes (income in every year; `ltu` and `edu` from 2019) and the
poverty rate only on NUTS 2021 codes. Rule U1a: regions whose borders changed
are not converted. The NUTS 2021 regions NL31, NL33, PT16, PT17 and PT18 are
written with blanks where only a NUTS 2024 value exists, so they drop out of
complete-case samples. NL32, NL34, PT11 and PT15 are the same territory in
both versions and are complete. HR04, a NUTS 2016 code Eurostat uses for two
years, is left out.

Regions with all five variables: 2014 99, 2015 99, 2016 113, 2017 114, 2018
134, 2019 136, 2020 124, 2021 166, 2022 185, 2023 182. Most gaps are
`ltu`, which Eurostat suppresses for small regions.

## Licence credits

- Eurostat data: © European Union, 1995–2026, reused under the Commission's
  reuse policy (CC BY 4.0). "Source: Eurostat."
- Administrative boundaries (for the points only): © EuroGeographics (GISCO
  terms).

Extracted 2026-12-02.
