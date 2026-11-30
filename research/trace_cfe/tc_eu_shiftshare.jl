# tc_eu_shiftshare.jl: do neighbours' local demand shocks move a region's employment?
#
# DRAFT HEADER (2026-11-30). Nothing below the header is written yet, and nothing has been run.
# The rules are fixed when this header is committed; the code comes after that commit.
#
# WHY. One cross-section cannot separate a spatial lag from spatially correlated errors
# (THEORY.md, "The second placebo" onwards), and panels in levels leave about 1 % of the
# outcome's variance within units (THEORY.md, "Panel data for the lag-or-errors question").
# This design uses changes and an observed shock instead. The two models differ in how a
# shock to X reaches the neighbours:
#   lag:                Δy = (I − ρW)⁻¹(Bβ + ε)  ⇒ the neighbours' shock WB moves Δy (≈ ρβ).
#   correlated errors:  Δy = Bβ + u, u = (I − λW)⁻¹ε, B independent of u ⇒ WB has no effect.
# So a coefficient on WB that is not zero rules out "correlated errors only". It does NOT by
# itself tell a lag from a local spillover of X (SLX); test T2 below tries that, under its own
# conditions. The scale is NUTS 3 and the outcome employment, so a result here says nothing
# directly about the Portuguese parishes or about root_rho's ρ̂.
#
# DATA (Eurostat, "Source: Eurostat"; GISCO boundaries, © EuroGeographics):
#   nama_10r_3empers  employment, wstatus EMP, thousand persons, NUTS 3, 2000-2024; nace_r2 TOTAL
#                     and the 10 non-overlapping sectors A, B-E, F, G-I, J, K, L, M_N, O-Q, R-U
#                     (listed 2026-11-30 from the table's dimensions; values not yet read).
#   nama_10r_3gdp     GDP per inhabitant, EUR_HAB, secondary outcome (descriptive only).
#   GISCO NUTS_RG_20M_2024_4326_LEVL_3 geometry (the tables' version, eu_nuts3_panel_check.py).
#   Regions: the EU27 NUTS 3 regions of NUTS 2024.
#
# DESIGN.
#   Years: changes t = 2011, ..., 2019 (pre-COVID); shares fixed in 2010.
#   Shock (shift-share, Bartik): B_it = Σ_k s_ik,2010 · g_k,t^(−c(i)), where s_ik,2010 is sector k's
#     share of region i's employment in 2010 and g_k,t^(−c(i)) is the log change of sector k's
#     EU27 employment from t−1 to t, leaving out region i's own country.
#   Outcome: Δy_it = log change of region i's total employment from t−1 to t.
#   W: queen contiguity on the GISCO 2024 polygons, row-standardised; a region with no contiguous
#     neighbour is linked to its nearest region by centroid distance.
#   Model: Δy_it = β B_it + θ1 (WB)_it + [θ2 (W²B)_it] + country×year effects + e_it.
#     Country×year effects absorb national cycles, prices and exchange rates.
#   Standard errors: Conley, Bartlett kernel in distance, cutoff 3 × the median centroid distance
#     between contiguous neighbours (a geometry fact, measured before any outcome is read).
#     Two observations get weight K(d) if they are in the same year and within the cutoff, and
#     weight 1 if they are the same region in any two years (serial correlation); otherwise 0.
#   T1: H0 θ1 = 0 in the model without θ2, two-sided 5 %.
#   T2: H0 θ2 = 0 in the model with θ2 (under a lag, W²B carries ρ²β; under SLX with W only, 0).
#
# STEP 0, DATA (a check, no estimation): the 10 sectors and TOTAL have values for every year
#   2010-2019 in at least 95 % of the NUTS 2024 EU27 regions, and the 10 sectors sum to TOTAL
#   within 1 % in at least 95 % of region-years. Otherwise stop and report; do not change sectors.
#
# STEP 1, SIMULATION (on the real B, W and region set; R = 500 per cell; fresh seeds):
#   β = 1. Noise ε i.i.d. normal, its variance set so that B alone explains a within R² of
#   0.05 or 0.20 (both are run: a grid, so that no outcome needs to be read to calibrate it).
#     E1 correlated errors, no lag:  λ ∈ {0.3, 0.6}
#     E2 lag:                        ρ ∈ {0.2, 0.4}
#     E3 SLX only (WB, no lag):      θ1 = 0.4, θ2 = 0
#   Rules: (i) T1's rejection rate in E1 is at most 0.08 at both λ;
#          (ii) T1's power in E2 at ρ = 0.4 is at least 0.80;
#          (iii) T2 is reported on real data only if its rejection rate in E3 is at most 0.08 and
#                its power in E2 at ρ = 0.4 is at least 0.80.
#   Rules (i) and (ii) are applied at the grid R² nearest the real within R² of Δy on B alone,
#   which is the first real-data number read (step 2). If (i) or (ii) fails there, the real-data
#   reading below is not made.
#
# STEP 2, REAL DATA (only if step 1 passes):
#   Placebo first: the model with the lead (WB)_i,t+1 added (t = 2011-2018). If its coefficient
#   is significant at 5 %, the shift-share shocks are not exogenous enough here, and no reading
#   of θ1 is made.
#   Otherwise report θ1 with its 95 % interval, and the statement allowed:
#     T1 rejects, θ1 > 0: neighbours' shocks move employment; correlated errors alone do not
#       explain the spatial dependence (given the shocks are exogenous).
#     T1 does not reject: no evidence that shocks spread; the interval says how large a spread
#       the data can rule out.
#   T2 only under rule (iii). GDP per inhabitant: the same model, reported as descriptive.
#
# Failures stay failures; a rerun is a confirmatory run planned in its own file first.

error("tc_eu_shiftshare.jl: header only; the code is written after the header is committed")
