# EU NUTS 3 shift-share panel: provenance

Built by `research/trace_cfe/tc_eu_shiftshare_data.py` for `tc_eu_shiftshare.jl`.
Copied unchanged from `research/trace_cfe/data_eu_shiftshare/` for notebook
`15_eu_shift_share.ipynb`; the file names here carry the `eu_nuts3_shiftshare` prefix.

- **Employment:** Eurostat `nama_10r_3empers`, wstatus EMP, thousand persons, nace_r2 TOTAL and
  A, B-E, F, S; extracted 2026-11-30.
- **GDP per inhabitant:** Eurostat `nama_10r_3gdp`, unit EUR_HAB (current prices); extracted 2026-11-30.
  Blank where Eurostat has no value.
- **Geometry:** GISCO NUTS 2024, `NUTS_RG_20M_2024_4326_LEVL_3.geojson`, extracted 2026-11-30; used for
  contiguity and centroids only, not redistributed.
- **Period:** 2010-2019. **Regions:** the 1164 EU27 NUTS 3 regions of NUTS 2024 with TOTAL and
  the sectors (A, B-E, F and the remainder S = TOTAL - A - (B-E) - F) in every year (of 1165).
- **Changes:** none to the published values; emp_S is derived as TOTAL - A - (B-E) - F. Queen contiguity = a shared vertex in the published coordinates;
  the 34 regions with none are linked to their nearest region by centroid distance, in
  both directions.
- **Licence credits:** "Source: Eurostat" (Eurostat reuse policy, CC BY 4.0).
  Administrative boundaries: © EuroGeographics (GISCO terms).
