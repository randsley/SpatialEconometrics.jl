# COVID-19 regions (Szysz & Torój 2023): provenance

Two files for `19_reproducing_mixed_w_covid.ipynb`, built by
`notebooks/data/build/build_covid_nuts2021.py` on 2026-12-02.

| file | units | contents |
|---|---|---|
| `covid_nuts2021_queen.gal` | 189 | queen contiguity (a shared boundary vertex), 397 links; 8 regions without a land neighbour (`EL41 EL42 EL43 EL62 ES63 FRM0 ITG1 ITG2`) have none |
| `covid_nuts2021_regions.csv` | 189 | NUTS code, country, label point (longitude, latitude: the centroid of the largest polygon part, as R's `sp` computes it) |

- **Regions:** the 189 regions of Szysz & Torój (2023): NUTS 2 (2021
  classification), NUTS 1 for Germany, 19 EU countries. The list is taken from
  their `region_specific_variables.csv`, commit `984bf5b` of
  <https://github.com/matszsz/COVID_spatial>.
- **Geometry:** Eurostat GISCO, `NUTS_RG_01M_2021_3035` (NUTS 2021, 1:1 million,
  EPSG:3035), the copy in the authors' repository at the same commit, which their
  script reads. Used for contiguity and label points only; no geometry is
  redistributed.
- **Method:** as the authors' `models_estimation.R`: NUTS 2 outside Germany and
  NUTS 1 in Germany, `FRY*` dropped, regions sorted by code. Queen contiguity is
  a shared vertex in the published coordinates; spdep's `poly2nb` snap adds no
  link (checked at a 1 m tolerance). Notebook 19's `W_borders` reproduces the
  paper's Moran's I statistics to the printed digit.
- **Changes:** none to the source; the files are derived from it.
- **Licence credits:** Administrative boundaries: © EuroGeographics (GISCO
  terms). "Source: Eurostat."

**Not in this repository:** the authors' variables. Their replication files
have no licence, so notebook 19 downloads `region_specific_variables.csv` and
`country_specific_variables.csv` from commit `984bf5b` at run time and checks
their SHA-256 (`903db38c…`, `30f60dd3…`). Their case counts and `day` come from
Naqvi (2021), COVID-19 European regional tracker, *Scientific Data* 8, 181,
licensed CC BY-NC 4.0.
