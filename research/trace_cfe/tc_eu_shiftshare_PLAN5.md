# Shift-share check, plan 5: the variance (2026-11-30)

Plan 4 (`tc_eu_shiftshare_PLAN4.md`, run in 1cd3461) failed step 1's
rule (i). T1 with Conley errors at a 150.7 km cutoff rejected 0.098 under
correlated errors with λ = 0.6, against 0.08. Its power was ample: 1.000 at
ρ = 0.4. This plan changes **the variance, the noise level of step 1, and
drops T2**. It is committed before its code is written and before any run.
It is the last plan on this line. If it fails, the line is parked.

## What changes

1. **The variance, chosen by a sequence fixed now.** Step 1 runs V1 first.
   V2 runs only if V1 fails rule (i) or (ii). The first that passes both is
   used on the real data. If neither passes, stop: no real-data reading.
   - **V1: Conley with a wider cutoff,** 6 × the median centroid distance
     between contiguous neighbours: 6 × 50.2 = 301.2 km. Otherwise as in the
     header (Bartlett kernel; same year within the cutoff; the same region in
     any two years). Reject if |z| > 1.96.
   - **V2: wild cluster restricted bootstrap** (WCR; Cameron, Gelbach &
     Miller, 2008) on spatial blocks.
     - **Blocks:** the squares of a 300 km grid on a spherical Lambert
       azimuthal equal-area projection centred at 52° N, 10° E (the centre of
       ETRS89-LAEA), R = 6,371 km, grid origin at the projection centre. A
       block holds all years of its regions.
     - **Restricted fit:** Δy on B with country×year effects (θ1 = 0
       imposed), giving the fit ŷ and residuals ẽ.
     - **Draws:** one Rademacher sign v per block per draw; Δy* = ŷ + v·ẽ;
       the unrestricted model (B, WB, country×year effects) refitted.
     - **Statistic:** t* = θ1* / se*, with se* the cluster-robust (CR0)
       standard error on the same blocks.
     - **Test:** p = share of |t*| ≥ |t|; reject if p < 0.05.
     - **Draws per test:** 199 in step 1, 999 on the real data.
2. **Step 1's noise level:** one level, the real within R² of Δy on B alone,
   0.0173. It was measured in plan 4's run, and none of the outcome's
   coefficients were read. It replaces the grid 0.05 / 0.20. β = 1 and
   σ² = var(B̃)(1 − R²)/R², as before.
3. **T2 is dropped.** WB and W²B are correlated at 0.993 on this map, so T2
   cannot tell a lag from SLX at the real noise level. This design answers
   only one question: correlated errors only, or not?

## What does not change

- Plan 4's data, sectors and step 0, already passed
  (`data_eu_shiftshare/`, unchanged).
- The header's years, shock, outcome, W, model and country×year effects.
- The cells: E1 λ ∈ {0.3, 0.6}, E2 ρ ∈ {0.2, 0.4}, E3 θ1 = 0.4; R = 500.
- The rules at the one noise level:
  - (i) T1 rejects at most 0.08 in E1 at both λ;
  - (ii) T1 rejects at least 0.80 in E2 at ρ = 0.4.
  - E2 at ρ = 0.2 and E3 are reported, with no pass mark.
- Step 2, with the chosen variance:
  - **Placebo first:** the lead (WB)_t+1, t = 2011–2018. If it is
    significant at 5 %, no reading of θ1 is made.
  - **Then T1,** with θ1, its 95 % interval (V1: ±1.96 se; V2: the
    bootstrap test inverted over θ1 on a grid of step 0.005), and only the
    statements the header allows.
  - **GDP per inhabitant:** descriptive.

## Fixed now

- **Seeds:** `Random.Xoshiro(20261201 + 10m + cell)`, where m = 1 for V1 and
  2 for V2, and cell = 1–5 in the order E1 0.3, E1 0.6, E2 0.2, E2 0.4, E3.
  The real-data bootstrap uses `Xoshiro(20261201)`.
- **Order:** step 1 runs to completion (V1, then V2 if needed) before the
  script reads the real outcome again.
- **Output:** `tc_eu_shiftshare_plan5_output.txt`.

## Stated in advance

- **Scale:** the answer holds at NUTS 3, for employment. It says nothing
  directly about the parishes or `root_rho`'s ρ̂.
- **Lag or spillover:** a rejection rules out "correlated errors only"
  (given exogenous shocks). It does not tell a lag from a spillover of X.
- **Power:** at the lower noise level the power at ρ = 0.2 will fall below
  plan 4's 0.852. That is reported, not a rule.
