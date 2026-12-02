# COVID-19 regions, open rebuild (for notebook 20): provenance

Four files built by `notebooks/data/build/build_covid_open.py` on 2026-12-02.
The script's header states the rules (U1–U2, C1–C9, V1–V5, and the
amendments V1a, V2a, V2b, all fixed before any model was run); every download is
listed with its URL, size, SHA-256 and date in
`notebooks/data/build/cache/covid/MANIFEST.tsv`, and a changed download stops
the build.

**Status: pollution is not yet built.** The paper's PM2.5 variable comes from
the EEA, whose catalogue and data hub returned HTTP 503/504 on 2026-12-02. The
deaths model needs it; the cases model does not.

| file | rows | contents |
|---|---|---|
| `covid_open_regions.csv` | 190 | NUTS code, country, label point (lon, lat), deaths_increase, cases, day, day_censored, density, GDP, doctors, doctors_year, population_aged_60, NACE_B_E |
| `covid_open_countries.csv` | 19 | health_expenditure, diabetes, chronic_lower_respiratory_disease, high_blood_pressure, economic_damage_3_2, economic_damage_3_3, trust_in_health_authorities, trust_in_government, r1b, mean_stringency, national_day |
| `covid_open_queen.gal` | 190 | queen contiguity (shared boundary vertex), 400 links; no land neighbour: `EL41 EL42 EL43 ES63 FRM0 ITG1 ITG2` |
| `covid_open_cases_sources.csv` | 190 | per region: case source, first date of its series, date of the year-end value, year-end count |

## Units

NUTS 2024: NUTS 2 regions of AT BE CZ DE DK EE EL ES FI FR HU IT LV NL PL PT
RO SE SK, Germany at NUTS 1, and Mazowieckie as the NUTS 1 region PL9 (its 2020
cases exist only for the whole voivodeship). Left out, as in the paper: ES53
ES64 ES70 FI20 FRY1–5 PT20 PT30. Geometry: Eurostat GISCO
`NUTS_RG_01M_2024_3035`, levels 1–3 (© EuroGeographics for the administrative
boundaries), used for contiguity and label points only.

## Variables

| variable | source, code | period | notes |
|---|---|---|---|
| deaths_increase | Eurostat `demo_r_mwk2_ts` (W, T, NR); `demo_r_mweek3` for NL and PT | 2016-W01 to 2020-W53 | 100 × (2020 W01–W53 ÷ mean 2016–2019 W01–W52 − 1). Rule V1a: weekly deaths for NL35, NL36 and PT19, PT1A–PT1D from NUTS 2021 NUTS 3 regions; PT1A and PT1B share PT170's ratio |
| cases, day, day_censored | see "Cases" below | 2020 | cases per 10,000 on 2020-12-31; day of 2020 (1 Jan = 1) when cumulative cases first exceed 1 per 10,000; censored = the series starts above it (HU11 PT11 PT1A RO21 RO22 RO32 RO42 SE11) |
| population (denominator) | Eurostat `demo_r_pjangroup` (A, NR, T, TOTAL) | 2020-01-01 | |
| population_aged_60 | Eurostat `demo_r_pjangroup`, ages 60–64 … 85+ | 2020-01-01 | % of TOTAL |
| density | Eurostat `demo_r_d3dens` (PER_KM2) | 2019 | V2a for NL35 NL36 PT19 PT1A–PT1D: mean 2019–2020 population (`demo_r_pjanaggr3`) over LAU 2024 total area; on the other Dutch and Portuguese regions this reproduces the published density within 4.1% |
| GDP | Eurostat `nama_10r_2gdp` (PPS_HAB_EU27_2020) | 2019 | PPS per inhabitant, EU27_2020 = 100 |
| NACE_B_E | Eurostat `lfst_r_lfe2en2` (B-E and TOTAL, Y15-74, T, THS_PER) | 2020 | % of employed |
| doctors, doctors_year | Eurostat `hlth_rs_prsrg` (P_HTHAB, OC221) | latest of 2014–2019 | per 100,000. V2a: NL and PT NUTS 2024 units from population-weighted NUTS 2021 regions; V2b: PL9 from PL12 (NUTS 2013, same territory, 2016) |
| health_expenditure | Eurostat `hlth_sha11_hp` (PPS_HAB, TOTAL) | 2019 | |
| diabetes, chronic_lower_respiratory_disease, high_blood_pressure | Eurostat `hlth_ehis_cd1e` (PC; DIAB, CHR_LW_RES, HBLPR; isced11 TOTAL; T; Y_GE65) | EHIS 2019 | the paper's Table 1 says 2014; its values are the 2019 wave |
| economic_damage_3_2, economic_damage_3_3 | European Parliament, *Public opinion in the EU in time of coronavirus crisis 3* (Kantar), `covid19-survey3-excel.zip`, Volume A, table T3, rows "Net : 1-2" and "Net : 1-3" | 2020 | % |
| trust_in_health_authorities, trust_in_government | same, survey 2, `covid19-survey2-excel.zip`, `COVID19_W2_VolumeA.xlsx`, table T16 | 2020 | % |
| r1b | Schillaci, S. (2020), *Possible Correlation between COVID-19 Contagion and Y-DNA Haplogroup R1b*, OSF preprint, doi:10.31219/osf.io/yv8kc; supplement OSF project s75ca, `Alpha HG.txt` (SHA-256 `90fa869e…`, as OSF publishes it) | | the values are Eupedia's compilation; equal to the authors' r1b in all 19 countries |
| mean_stringency, national_day | Oxford COVID-19 Government Response Tracker, `OxCGRT_compact_national_v1.csv`, StringencyIndex_Average, NAT_TOTAL; national day from the JRC national series (Czechia: MZCR) | 2020 | mean from national day − 28 days to 2020-12-31 |

## Cases

Cumulative confirmed cases by region, 2020, from each country's public data.
Cases the source does not place in a region are left out (rule C4); the build
prints the share per country.

| country | source | level | licence |
|---|---|---|---|
| AT, DE, ES, IT, SE | European Commission, Joint Research Centre, `ec-jrc/COVID-19`, `jrc-covid-19-all-days-by-regions.csv` | NUTS 2 (DE NUTS 1; SE NUTS 3) | CC BY 4.0 |
| EE, LV; national series | JRC, `jrc-covid-19-all-days-by-country.csv` | country | CC BY 4.0 |
| BE | Sciensano, `COVID19BE_CASES_AGESEX.csv` | province | no licence stated; the dashboard allows use with the source cited and no changes. Derived regional totals stored, credited "Source: Sciensano" |
| CZ | Ministry of Health of the Czech Republic (MZCR), `kraj-okres-nakazeni-vyleceni-umrti.csv`, `nakazeni-vyleceni-umrti-testy.csv` | NUTS 3 | no licence stated ("Zdroj dat: Národní zdravotnický informační systém, Krajské hygienické stanice, MZ ČR"); credited |
| DK | Statens Serum Institut, `Municipality_cases_time_series.csv`, snapshot of 2021-01-05 kept in github.com/ktbaek/COVID-19-Danmark | municipality | SSI states no licence; the mirror's MIT licence covers its code; credited to SSI |
| EL | iMEdD Lab, `greece_cases_v2.csv` (from EODY reports) | region (Περιφέρεια) | **CC BY-NC** (iMEdD's terms of use). Kept by decision of 2026-12-02: the repository stores only derived regional figures, credited "iMEdD Lab, from EODY"; not for commercial reuse |
| FI | Finnish Institute for Health and Welfare (THL), sampo.thl.fi `covid19case` | hospital district | CC BY 4.0 |
| FR | Santé publique France on data.gouv.fr: city-lab tests (to 2020-05-12), SI-DEP `sp-dep-jour` (from 2020-05-13) | department | Licence Ouverte 2.0 |
| HU | github.com/mollac/CoVid-19, `korona_megyei.csv` (from koronavirus.gov.hu) | county | repository GPL-3.0 (code), source not named; figures are koronavirus.gov.hu's daily county counts; credited |
| NL | RIVM, `COVID-19_aantallen_gemeente_per_dag_tm_03102021.csv` | province | no licence found on data.rivm.nl; credited "Source: RIVM" |
| PL | github.com/covid19-eu-zh/covid19-eu-data (gov.pl, to 2020-11-23); github.com/piotrek124-1/zakazenia-Covid19 (gov.pl, after) | voivodeship | gov.pl text content is CC BY-SA 4.0 (site terms; whether the case table counts as text is not stated); covid19-eu-zh has no licence, piotrek124-1's MIT covers its code; credited to the Ministry of Health via gov.pl |
| PT | Direção-Geral da Saúde via github.com/dssg-pt/covid19pt-data | municipality, ARS | no DGS licence stated; dssg-pt's GPL-3.0 covers the repository; credited to DGS |
| RO | datelazi.ro (Government of Romania), `latestData.json` | county | no data licence stated (code MPL-2.0; data from the Ministry of Health); credited |
| SK | Institute for Health Policy (IZA), github.com/Institut-Zdravotnych-Analyz/covid19-data | kraj | no licence stated ("provided by the MoH of Slovakia"); credited to IZA / MoH SR |

**Licence standard (decided 2026-12-02):** official counts are used when they
are credited to the publishing authority, even when no licence is stated; the
repository stores only derived figures (cases per 10,000, day), never the
source files. Greece's iMEdD series is CC BY-NC and is kept by the same
decision, so `covid_open_regions.csv` is not free of a non-commercial term for
the Greek rows. Licences were checked on 2026-12-02.

## Licence credits

- Eurostat data: © European Union, 1995–2026, reused under the Commission's
  reuse policy (CC BY 4.0). "Source: Eurostat."
- Administrative boundaries: © EuroGeographics (GISCO terms).
- European Parliament surveys: © European Union, reuse authorised (data.europa.eu
  licence COM_REUSE).
- OxCGRT: Hale, T. et al. (2021), *Nature Human Behaviour* 5, 529–538; CC BY 4.0.
- Schillaci (2020): CC BY 4.0 (the preprint's licence on OSF).
- JRC COVID-19 data: CC BY 4.0. THL: CC BY 4.0. Santé publique France:
  Licence Ouverte 2.0.
