# Shift-share check with four sectors: plan (2026-11-30)

The first plan is the header of `tc_eu_shiftshare.jl` (a53ef12). Its step 0
failed (00a91f4): Germany, Austria and Spain publish only A, B–E, F and the
total at NUTS 3, so 10 sectors cover 669 of 1,165 regions. This plan changes
**the sectors and step 0 only**. It is committed before the code for it is
written and before any run.

## What changes

- **Sectors:** four, everywhere. A (agriculture, forestry, fishing), B–E
  (industry except construction), F (construction), and S = TOTAL − A − (B–E)
  − F (services and the rest), from `nama_10r_3empers`, wstatus EMP.
- **Step 0 (data check, no estimation):**
  - (a) A, B–E, F and TOTAL have values in every year 2010–2019 for at least
    95 % of the NUTS 2024 EU27 regions;
  - (b) S > 0 in every year for at least 99 % of those regions.
  - If either fails, stop and report. Do not change the sectors again.

## What does not change

Everything else in `tc_eu_shiftshare.jl`'s header, word for word:

- the years (changes 2011–2019, shares fixed in 2010);
- the shock B_it = Σ_k s_ik,2010 · g_k,t^(−c(i)), with EU27 sector growth
  leaving out the region's own country;
- the outcome (log change of total employment);
- W (queen contiguity on GISCO 2024, row-standardised, isolated regions
  linked to the nearest);
- the model with country×year effects;
- the Conley errors (Bartlett, cutoff 3 × the median centroid distance
  between contiguous neighbours; same year within the cutoff, or the same
  region in any two years);
- tests T1 and T2;
- step 1 (β = 1; within R² grid 0.05 and 0.20; E1 λ ∈ {0.3, 0.6}, E2
  ρ ∈ {0.2, 0.4}, E3 θ1 = 0.4; R = 500; fresh seeds; rules (i) to (iii),
  applied at the grid R² nearest the real one);
- step 2 (the lead placebo first, then T1 with the allowed statements; T2
  only under rule (iii); GDP per inhabitant descriptive).

## Expected weakness, stated in advance

Four sectors give a coarser shock than ten: most of B's variation comes from
the shares of industry and agriculture. Step 1's power rule (ii) decides
whether that is still enough. If it fails, the real-data reading is not
made, and that result stands.

## Implementation notes, fixed now

- **Seeds:** step 1 uses `Random.Xoshiro(20261130 + cell)`, one stream per
  cell, where `cell` numbers the 10 cells in the order the header lists them
  (R² 0.05 first).
- **Order:** step 1 runs to completion before any real outcome is read. The
  script then prints the real within R² of Δy on B, then the placebo, then
  T1/T2, in that order.
- **Data:** written by `tc_eu_shiftshare_data.py --four` to
  `research/trace_cfe/data_eu_shiftshare/`, with `PROVENANCE.md`.
