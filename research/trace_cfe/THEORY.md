# A CLT for the zero-diagonal closed-form moment when the basis grows

**Status: written 2026-11-19. A colleague of the author checked its proofs in
January 2027** ("The outside check" gives the details and the two repairs,
which the colleague has checked too). Each step
below says whether it is proved here, sketched, or assumed. "Proved" means
proved from the stated results of the cited works. Revised the same day after
reading de Jong (1987): Theorem 1 is now proved, not sketched, and step 2 has
a first analysis. Revised again after reading Bhansali, Giraitis & Kokoszka
(2007), Kelejian & Prucha (2001) and Hall & Heyde (1980): Theorem 1 no longer
needs a log factor, and it cites the martingale CLT as Hall & Heyde state it.
Revised a third time the same day: Theorem 1 needs only `2 + δ` moments,
and the Corollary (the estimator's limit and the choice of root) and
Proposition 1 (the two-step REsd, formerly Remark 2) are proved. Later the
same day: Proposition 2 (the robust `V̂` is consistent when K/n → 0) is
proved, and the leave-out alternatives are measured. Then Proposition 3
(approximation error) replaces the sketched Remark 1, which had missed a
first-order term, and Proposition 4 (a penalised smoother) replaces
Remark 3, and Proposition 5 gives a primitive condition for A5.
Revised on 2026-11-20 after a review: a gap in
Proposition 2, step 3, is closed (the `ζ` part of `b̂`), the steps it
asked to be explicit are written out, the meaning of `H` is fixed, and the
sign of `J` is measured (`tc_sign.jl`), with a check in `root_rho`. Later
the same day: Lemma 4 bounds the smoother's bias over a roughness class, and
Proposition 7 proves the coverage of a bias-aware interval and of a λ chosen
by its length (`tc_rbc.jl`, `tc_honest.jl`); "Choosing ℛ" says how to set
its bound and why the data cannot (`tc_rchoice.jl`). Then Lemma 5 and
Proposition 7′ extend both to `f ∉ span(B)`, with the class on a finer
reference basis (`tc_refbasis.jl`). On 2026-11-24, Proposition 1′ proves
REsd without A4, under `‖Mf‖ = o(√n)`, and so brings REsd into
Proposition 7′ (`tc_resd_approx.jl`). Corollary 7′ lets the data choose
the basis as well as λ, once the class is on the reference. Lemma 6 and
Proposition 8 give the joint (trust-region) bound of the two terms, and
show that most of Lemma 5's looseness is in the class (`tc_trust.jl`).
Lemma 7 gives the exact bias of the HC2 `V̂` at `ρ₀` for any error law, the
first step towards `CS` when K/n → θ > 0 (`tc_hc2_bias.jl`). Lemmas 8–10
give its worst case over symmetric homoskedastic laws, the rate `O(K/n)` and
its concentration, and Proposition 6″ gives `CS`'s coverage when K/n → θ > 0
(`tc_hc2_worst.jl`, `tc_hc2_rate.jl`). Lemma 11 extends the rate to
heteroskedastic errors with a bounded variance ratio (`tc_hc2_hetero.jl`,
`tc_hc2_hetero_rate.jl`), and Lemma 12 gives the exact worst case with
skewed errors (`tc_hc2_skew.jl`). On 2026-11-26, Lemma 13 and
Proposition 7″ make the smoother the bias-aware interval's pilot, so the
interval runs on irregular regions (`validation/mc_root_rho_pilot.jl`). The
bias-aware interval is compared with Armstrong & Kolesár's, and their
optimal combination of moments is measured (`tc_combine.jl`).
On 2027-01-02, Proposition 9 derives the sign of the two-step `J`
(`tc_jsign.jl`), and Proposition 10 gives a set that is valid under
correlated errors of a stated form and size (`tc_sensitivity.jl`).
Proposition 11 removes the need to state the size, by adding the covariates'
lags as moments (`tc_joint.jl`), and Proposition 12 allows a neighbour's
covariate a direct effect of stated size (`tc_exclusion.jl`).
Later that day the author's own review of this note found a gap in Proposition 11's proof. Condition (iv) closes it, and
Proposition 12 inherits it. The same review led to Corollaries 10′ and 10″, the
exact condition in Proposition 10(d), and smaller corrections to A6 and
Proposition 6″ ("Corrections after the author's review", `tc_review.jl`).
The numerical checks are in `tc_clt.jl`, `tc_schatten.jl`, `tc_clt_moments.jl`
and their output. ROADMAP #13,
research item, theory step 1.

## Setting

- `y = ρWy + f + ε`, with `n` units, `W` known, and `ε` independent.
- `B` is an `n × K` basis, `P_B` the projection on its span, `M = I − P_B`,
  and `hᵢᵢ = (P_B)ᵢᵢ` the leverages. `K` may grow with `n`.
- The moment is Jin & Lee's (2012): `g(ρ) = y₀(ρ)′ C y₀(ρ)`, with
  `y₀(ρ) = y − ρWy`, `C = PM` and `diag(C) = 0`. For the first step,
  `P = W′ − Δ` with `Δ = Diag(W′M)Diag(M)⁻¹`. The two-step REsd replaces `W′`
  by `G(ρ̃)′`; see Proposition 1.
- The root `ρ̂` solves `g(ρ̂) = 0`, a quadratic in `ρ`.
- Write `Cs = (C + C′)/2`, `Σ = Diag(σ₁², …, σₙ²)`, and `L` for the strictly
  lower-triangular part of `Cs`.

The design (`W`, `B`, `f`) is fixed. Every statement is conditional on it.

## Notation

Each symbol below has one meaning throughout. A symbol used only inside one
proof is defined there and is not used elsewhere.

**Quotes use the notation of their source.** A theorem or formula quoted
from a paper keeps that paper's words and symbols exactly, as read from its
page images, even where a symbol means something else in this note. A line
after the quote maps its symbols to this note's. The paragraphs that compare
this note with other papers (Kelejian & Prucha, Lee, Bhansali et al., de
Jong, Hall & Heyde) also keep those papers' symbols, inside that paragraph
only.

`i, j, k, l` are indices, and `c` is a generic constant that may change from
line to line; named constants carry a subscript (`c_W`, `c_G`, `c_L`, `c_𝔭`, `Θ_q`).

| Symbol | Meaning |
|---|---|
| `ε`, `σᵢ²`, `Σ`, `σ²` | the errors; their variances; `Diag(σᵢ²)`; the vector `(σᵢ²)ᵢ` |
| `δ`, `p = 1 + δ/2`, `q = 2 + δ` | the moment exponent of A1, and the two exponents derived from it |
| `μ̄`, `μ₄`, `μ₃ᵢ`, `κᵢ` | moment bounds; third moments; fourth cumulants |
| `hᵢᵢ`, `h̄`, `M`, `P_B` | leverages and their bound; `I − P_B`; the projection on `B` |
| `S`, `s̄`, `λ` | a smoother (Proposition 4), its largest `Sᵢᵢ`, its penalty |
| `C`, `Cs`, `γᵢⱼ`, `Ω`, `L` | the moment matrix; its symmetric part and that part's entries; `Cs∘Cs`; the strictly lower part of `Cs` |
| `P = W′ − Δ`, `Δ` | Jin & Lee's first-step matrix and its diagonal correction |
| `d`, `D = Diag(d)`, `d̄`, `A = MW + MDM` | the exact-diagonal correction, its largest entry, and the exact-diagonal moment matrix (there `C = A`) |
| `G`, `G(ϱ)`, `C(ϱ)` | `W(I − ρ₀W)⁻¹`; the same, and the moment matrix, at a plug-in value `ϱ` (Proposition 1) |
| `t = ρ − ρ₀`, `g₀`, `g₁`, `g₂`, `Γ` | the deviation from `ρ₀`; the coefficients of `g(ρ₀ + t)`; the discriminant `g₁² − 4g₂g₀` |
| `η` | `f + ε = y₀(ρ₀)` |
| `b`, `b̂`, `ζ`, `H` | the linear part's coefficient; its estimate; that estimate's noise `ζ = Hε`, with `H = (C + C′)P_B` for a projection and `H = (A + A′)S` for a smoother (Proposition 4). For the exact-diagonal `A = MW + MDM` with a projection, `MP_B = 0` makes `H = MWP_B` |
| `V`, `V̂`, `J` | the moment's variance; its estimate; `−E g′(ρ₀)` |
| `𝔅ₙ`, `D_b` | Proposition 2′: the first-order bias of `V̂`; `Diag(bᵢ²/Mᵢᵢ)` |
| `sᵢ`, `Σ̂`, `νᵢ`, `ϑᵢ` | the plug-in variance; `Diag(s)`; its remainder `sᵢ − εᵢ²`; the leverage noise in `ûᵢ` |
| `û`, `û₀`, `û₁` | `My₀(ρ̂)`; `My`; `MWy` |
| `r = Mf`, `r_W`, `β`, `c_β` | the approximation (or shrinkage) remainder; its lagged part; the bias `f′Cf`; its size `β/√V` |
| `Π`, `ψ`, `ℛ`, `F(ℛ)` | Lemma 4 and Proposition 7: a smoother's penalty; the coefficients of `f = Bψ`; a roughness bound; the class `{Bψ : ψ′Πψ ≤ ℛ²}` |
| `v`, `T_λ`, `χ̄_λ`, `b̄`, `t̄`, `cv(t)`, `Υ_λ`, `𝒢` | `B′M_λWf`; `B′M_λW`; the quadratic part's bound; the bias bound; `b̄/√V`; the `1 − α` quantile of `\|N(t, 1)\|`; `Π^{+1/2}T_λP_B`; the grid of λ |
| `B̃`, `Π̃`, `ψ̃`, `ℛ̃`, `F̃(ℛ̃)`, `f_B` | Lemma 5: a finer reference basis and its penalty; the coefficients of `f = B̃ψ̃`; its roughness bound; the class; `P_Bf` |
| `ṽ`, `Q̃`, `χ̃`, `b̃`, `T̃`, `Υ̃`, `E` | Lemma 5: the linear coefficient; the quadratic matrix; its bound; the bias bound; `ṽ = T̃f_B`; `Π̃^{+1/2}T̃P_B`; `G(ϱ)′ − Δ(ϱ)` |
| `B_k`, `𝒦`, `𝒢_𝒦` | Corollary 7′: a set of bases, its index set, and the grid of (basis, λ) pairs |
| `z̃`, `ã`, `H̃`, `TR`, `b_TR`, `b̂_min` | Lemma 6 and Proposition 8: `Π̃^{1/2}ψ̃₁`; `Π̃^{+1/2}ṽ`; `Π̃^{+1/2}sym(Q̃)Π̃^{+1/2}`; the trust-region maximum; the joint bound; the smaller of the two plug-in bounds |
| `β(ϱ)`, `β*`, `c_β*`, `r̄` | Proposition 1′: `f′C(ϱ)f`; `β(ρ₀)`; `β*/√V*`; Proposition 7′: `ℛ̃‖MB̃Π̃^{+1/2}‖_op`, the largest `‖Mf‖` over `F̃(ℛ̃)` |
| `S_p`, `λ_p`, `M_p`, `mᵢ`, `Υ_p`, `𝒪`, `ω_p`, `r_p`, `c̄_p`, `q̂_p` | Lemma 13: the pilot smoother and its λ; `I − S_p`; `(M_p²)ᵢᵢ`; `NTS_p`; the units with `mᵢ ≥ m̲`; `‖NTM_pZN′‖_op`; `‖M_pZN′‖_op`; `max_{𝒪} cᵢ/mᵢ`; the pilot's plug-in |
| `θ` | the limit of `K/n` |
| `κ_W`, `n_W`, `X`, `ωⱼ`, `φⱼ`, `πⱼ` | Proposition 5: `‖W‖_F² ≥ κ_W n`; neighbours per row; `Ws + D`; its eigenvalues and eigenvectors; their overlaps with `B` |
| `G₀`, `𝒯`, `ℰ` | Proposition 9: `G` with a zero diagonal; the noise part of `J*`; the remainder |
| `W_e`, `𝒲(λ)`, `B_λ`, `C_λ`, `CS(λ)`, `𝓛` | Proposition 10: the errors' weights; their filter; the basis, moment matrix and set at a trial `λ`; the stated range of `λ` (here `λ` is the error correlation, not a penalty) |
| `F_ρ`, `𝒟ₙ` | Corollaries 10′ and 10″: `g² − z²V̂` as a polynomial in `λ`; the swapped signal's squared distance from `span(B)`, per unit |
| `L_𝒵` | Proposition 11: the instruments' share of squared size on leverage, `Σhᵢᵢ‖zᵢ‖²/Σ‖zᵢ‖²` |
| `B_x`, `B_s`, `𝒵`, `n_𝒵`, `𝒵_λ`, `M_λ` | Propositions 10 and 11: covariates; surface basis; excluded lags and their number; `M_λ𝒵`; `I − P_{B_λ}` (in Propositions 7 to 8, `M_λ` is the smoother's residual maker instead) |
| `𝓆`, `A⁰_λ`, `D⁰_λ`, `d⁰_λ`, `Ω⁰`, `𝓂`, `𝒥`, `JS` | Proposition 11: the two-sided quadratic moment, its matrix, that matrix's diagonal correction and squared entries; the linear moments; the joint statistic; its set for `ρ` |
| `x`, `B_o`, `β_x`, `ψ_o`, `ϖ`, `ϖ₀`, `ϖ̄`, `ϖ*`, `B_{λ,ϖ}` | Proposition 12: the covariate used; the others; their coefficients; the neighbours' direct effect over the own effect at a trial value, at the truth, its stated bound and its breakdown value; the basis |
| `Y` | a generic matrix (Lemmas 2 and 3, and the bound after Lemma 3) |
| `Z` | a standard normal variable |

In the numerical checks, `a` is the amplitude of `f`, `k` the knots per side
of a hat basis, `(u, v)` the locations, `R` the replications, and `z` either
the standardised moment that the check defines or a Monte Carlo z-score; each
check says which.

## Assumptions

- **A1.** The `εᵢ` are independent, with mean 0, variances
  `σᵢ² ∈ [σ̲², σ̄²]` where `σ̲ > 0`, and `μ̄ = supᵢ E|εᵢ|^{2+δ} < ∞` for
  some `δ > 0`. They may form a triangular array. Taking `δ ≤ 2` loses
  nothing, so write `p = 1 + δ/2 ∈ (1, 2]` and `q = 2 + δ ∈ (2, 4]`. (Until
  2026-11-19 this asked for `supᵢ E εᵢ⁴ < ∞`.)
- **A2.** `diag(W) = 0`, and `W` has row and column sums bounded in absolute
  value. So `‖W‖_op ≤ c_W`, and each column has `‖Weᵢ‖ ≤ c_W`.
  **This is the only bounded-row-sum condition. It is on `W`, not on `C` or
  `M`.**
- **A3.** The largest leverage stays below 1: `maxᵢ hᵢᵢ ≤ h̄ < 1`.
- **A4.** At first, `f ∈ span(B)`. Proposition 3 drops this.
- **A5 (non-degeneracy).** `liminf ‖Cs‖_F²/n > 0`. Proposition 5 derives
  it from `W` when K/n is small; beyond that it is assumed. Measured values
  are 0.05–0.12 in `tc_clt.jl` and 0.04–0.15 in `tc_a5.jl`.
- **A6 (Lindeberg for the linear part).** `maxᵢ bᵢ² / ‖b‖² → 0`, where
  `b = MP′f`. Small leverage is neither necessary (the measurements) nor
  sufficient. If `m` units each load on one further unit with weight
  `1/√m`, and `B = f` is their indicator, then `‖W‖_op = 1` and
  `maxᵢ hᵢᵢ = 1/m`, but that unit holds all of `b` up to rounding
  (`tc_review.jl`, part 3).
  Theorem 1's (c′) is the weaker form that the proof uses.

For the estimator (the Corollary) only:
- **A7 (stability).** `ρ₀` is such that `supₙ ‖(I − ρ₀W)⁻¹‖_op < ∞`, so
  `G = W(I − ρ₀W)⁻¹` has `‖G‖_op ≤ c_G`. This is the usual SAR condition.
- **A8.** `‖f‖²/n` is bounded.
- **A9 (identification).** `liminf J/n > 0`, where
  `J = −E g′(ρ₀) = 2[f′G′Cs f + tr(G′CsΣ)]`. The sign is part of the
  assumption: if instead `limsup J/n < 0`, everything below holds with the
  sign rule reversed. Assumed, not derived. In `tc_roots.jl`, `J/n` is
  0.20–0.28.

For the variance estimate (Proposition 2) only:
- **A10.** `Σᵢ bᵢ²hᵢᵢ = o(n)`: the
  signal in the linear part does not sit on high-leverage units. It holds
  if `maxᵢ hᵢᵢ → 0` (then it is `o(‖b‖²)`), or if `maxᵢ |bᵢ|` is bounded and
  `K/n → 0` (then it is `O(K)`).

## Lemma 1: the moment at the true ρ (proved)

At `ρ₀`, `y₀ = f + ε`. Since `Mf = 0`, `Cf = PMf = 0`, so
`g(ρ₀) = b′ε + ε′Cε`, with `b = C′f = MP′f`. Then:
- `E g(ρ₀) = tr(CΣ) = Σᵢ Cᵢᵢσᵢ² = 0`, under any heteroskedasticity, because
  `diag(C) = 0`;
- `V := Var g(ρ₀) = 2σ²′(Cs∘Cs)σ² + Σᵢ bᵢ²σᵢ²`, where `σ²` is the vector of
  variances. The zero diagonal removes every third- and fourth-moment term,
  including the covariance between the linear and quadratic parts, because
  `E εᵢεⱼεₖ ≠ 0` only when `i = j = k`.

`tc_jinlee.jl` checks this exact variance against simulation.

## Lemma 2: the moment matrix is bounded although M is dense (proved)

(a) `‖M‖_op = 1`, so `‖C‖_op ≤ ‖P‖_op ≤ c_W + maxᵢ|Δᵢᵢ|`, and
`‖Cs‖_op ≤ ‖C‖_op`.

(b) For any `n × n` matrix `Y`, `|(Y′M)ᵢᵢ| = |(Yeᵢ)′(Meᵢ)| ≤ ‖Y‖_op ‖Meᵢ‖`,
and `‖Meᵢ‖² = Mᵢᵢ = 1 − hᵢᵢ`. So `Δ = Diag(Y′M)Diag(M)⁻¹` satisfies

    |Δᵢᵢ| ≤ ‖Y‖_op / √(1 − hᵢᵢ),

which is bounded under A3. This covers REsd's `Y = G(ϱ)`, whose diagonal is
not zero. When `diag(Y) = 0`, as for `Y = W`, there is a finer bound:
`(Y′M)ᵢᵢ = −(Y′P_B)ᵢᵢ`, and Cauchy–Schwarz gives

    |Δᵢᵢ| ≤ ‖Yeᵢ‖ √hᵢᵢ / (1 − hᵢᵢ),

which tends to 0 when `maxᵢ hᵢᵢ → 0`.

(c) With A2 and A3, `‖C‖_op = O(1)`, and with A5,
`‖Cs‖_op / ‖Cs‖_F = O(n^{−1/2})`.

The point of the lemma: Kelejian & Prucha's (2001) CLT asks for bounded row
and column sums of the moment matrix. A dense `M` has row sums of order up to
`√(n hᵢᵢ)`, which breaks that. But the CLT argument below only needs norm
ratios, and the operator norm survives the projection. In `tc_clt.jl`,
`‖Cs‖_op` stays at 0.83–1.08 and the bound in (b) holds in every design.

## Lemma 3: the triangular part (proved)

Let `L` be the strictly lower-triangular part of a symmetric `Y`. Then
`‖L‖_op ≤ ⌈log₂ n⌉ ‖Y‖_op`.

*Proof.* Pad the index set to `2^𝔪` with `𝔪 = ⌈log₂ n⌉`. At level
`k = 1, …, 𝔪`, cut the indices into consecutive blocks of size `2^{𝔪−k+1}`,
and each block into two halves. Let `L_k` hold the entries of `Y` whose row is
in the second half and whose column is in the first half of the same block.
Each pair `i > j` belongs to exactly one level: the finest one at which `i`
and `j` share a block but not a half. So `L = Σ_k L_k`. Within one level the
blocks have disjoint rows and disjoint columns, so `‖L_k‖_op` is the largest
operator norm of its sub-blocks, and no sub-block of `Y` has a norm above
`‖Y‖_op`. ∎

The log factor is known to be the right order for triangular truncation
(Kwapień & Pełczyński 1970; not read), and `tc_schatten.jl` shows it: for an
interleaved Hilbert matrix with `‖Y‖_op < π`, `‖L‖_op/‖Y‖_op` grows from 1.90
to 2.77 as n goes from 250 to 4000. In the moment's designs the ratio is only
0.67–0.69.

**Theorem 1 no longer uses this lemma.** In the Schatten-4 norm
`‖Y‖₄ = (Σₖ ςₖ⁴)^{1/4}` (`ςₖ` the singular values), triangular truncation is
bounded with a constant free of n: `‖L‖₄ ≤ c_L‖Y‖₄` (Matsaev 1961b,
Theorem 1, read; used by Bhansali, Giraitis & Kokoszka 2007 in their Lemma
2.1, who cite Matsaev 1961a instead). With
`‖Y‖₄⁴ = ‖Y²‖_F² ≤ ‖Y‖_op²‖Y‖_F²` this gives

    ‖L′L‖_F = ‖L‖₄² ≤ c_L²‖Y‖_op‖Y‖_F,     ‖L‖_op² ≤ ‖L‖₄² ≤ c_L²‖Y‖_op‖Y‖_F.

In `tc_schatten.jl`, `‖L‖₄/‖Y‖₄` stays at 0.82–0.84 for the Hilbert matrix
while its operator-norm ratio grows, and at 0.70–0.71 for the moment's
matrices, n = 400 to 2500. The lemma is kept because its bound is elementary
and gives the operator norm at the full rate, which the Schatten bound does
not.

**What Matsaev proves, and how it gives the bound** (read 2026-11-20 from the
page images of both notes, which are in Russian). Matsaev (1961b), p. 811,
verbatim, with his symbols:

> Т е о р е м а 1. *Пусть A = G + iH (G = ½(A + A\*)) — вольтерров
> оператор. Если H ∈ 𝔖_p (1 < p < ∞), то G ∈ 𝔖_p и*
>
>     |G|_p ≤ C_p |H|_p,     (2)
>
> *где C_p — некоторая константа, зависящая лишь от p. При этом, если под
> C_p понимать наименьшую в (2) константу, то*
>
>     C_p = C_q   (p⁻¹ + q⁻¹ = 1).

(Translation: "Theorem 1. Let A = G + iH (G = ½(A + A\*)) be a Volterra
operator. If H ∈ 𝔖_p (1 < p < ∞), then G ∈ 𝔖_p and |G|_p ≤ C_p|H|_p (2),
where C_p is a constant that depends only on p. Moreover, if C_p is taken
to be the smallest constant in (2), then C_p = C_q (p⁻¹ + q⁻¹ = 1)." The
printed `C_p` in the last display carries a stray mark above the `p`, a
printing defect.) A Volterra operator is a compact operator whose spectrum
is `{0}`.

His `A`, `G`, `H`, `p`, `q`, `C_p` clash with this note's symbols, so the
derivation below writes them as `T`, `T_R`, `T_I`, `𝔭`, `𝔭′`, `c_𝔭`. In finite
dimension a strictly lower triangular matrix is nilpotent, so it is a
Volterra operator, and the theorem applies with no condition on the chain.
Take `Y` real symmetric with a zero diagonal and `L` its strictly lower
part, and set `T = 2iL`. Then `T_I = L + L′ = Y` and `T_R = i(L − L′)`, so
`‖L − L′‖_𝔭 ≤ c_𝔭‖Y‖_𝔭`, and `L = (Y + (L − L′))/2` gives
`‖L‖_𝔭 ≤ (1 + c_𝔭)/2 · ‖Y‖_𝔭`. A nonzero diagonal `Diag(Y)` costs a factor of 2
at most: taking the diagonal (a pinching) does not increase a Schatten norm,
so `‖Y − Diag(Y)‖_𝔭 ≤ 2‖Y‖_𝔭`. So the `c_L` above is at most `1 + c_𝔭` at
`𝔭 = 4`, free of n.

Two limits. (1) The note is a Doklady announcement, and it outlines its
proofs. For `1 < p < 2` the outline uses entire functions; for `p = 2` the
result is Sakhnovich's; for `p > 2`, the case used here, the note says
(p. 811): "При p > 2 теорему 1 и равенство C_p = C_q (p⁻¹ + q⁻¹ = 1)
можно вывести из случая 1 < p < 2 с помощью общей теоремы 2 из (¹)"
("For p > 2, Theorem 1 and the equality C_p = C_q can be derived from the
case 1 < p < 2 by means of the general Theorem 2 of (¹)"), where (¹) is
Gohberg & Krein (1961). That theorem was read on 2026-11-20 (p. 1036,
verbatim, with their symbols):

> Т е о р е м а 2. *Пусть 𝔖_I — одно из пространств 𝔖_p (1 < p < ∞),
> 𝔖_Π^(0), 𝔖_π, а 𝔖_II — одно из пространств 𝔖_p (1 < p ≤ ∞), 𝔖_Π^(0).
> Если пространство 𝔖_I ⊂ 𝔇 и отображается оператором 𝒥 непрерывно в
> пространство 𝔖_II, то 𝔖\*_II ⊂ 𝔇 и отображается непрерывно оператором
> 𝒥 в пространство 𝔖\*_I. Обратно, если пространство 𝔖\*_II ⊂ 𝔇
> отображается оператором 𝒥 непрерывно в пространство 𝔖\*_I и выполняется
> дополнительное условие 𝒥(𝔎) ⊂ 𝔖_II, то 𝔖_I ⊂ 𝔇 и отображается
> непрерывно оператором 𝒥 в пространство 𝔖_II.*
>
> *В обоих случаях из двух операторов 𝒥(𝔖_I → 𝔖_II) и 𝒥(𝔖\*_II → 𝔖\*_I),
> порожденных оператором 𝒥 при этих отображениях, второй является
> сопряженным к первому.*
>
> *В случае 𝔖_I = 𝔖_1 теорема остается справедливой, если в ее
> формулировке пространство 𝔖\*_I заменить на 𝔖_∞.*
>
> Точно такая же теорема имеет место для оператора 𝒮.

(Translation: "Theorem 2. Let 𝔖_I be one of the spaces 𝔖_p (1 < p < ∞),
𝔖_Π^(0), 𝔖_π, and 𝔖_II one of the spaces 𝔖_p (1 < p ≤ ∞), 𝔖_Π^(0). If the
space 𝔖_I ⊂ 𝔇 and is mapped by the operator 𝒥 continuously into the space
𝔖_II, then 𝔖\*_II ⊂ 𝔇 and is mapped continuously by 𝒥 into the space 𝔖\*_I.
Conversely, if the space 𝔖\*_II ⊂ 𝔇 is mapped by 𝒥 continuously into the
space 𝔖\*_I and the additional condition 𝒥(𝔎) ⊂ 𝔖_II holds, then 𝔖_I ⊂ 𝔇
and is mapped continuously by 𝒥 into the space 𝔖_II. In both cases, of the
two operators 𝒥(𝔖_I → 𝔖_II) and 𝒥(𝔖\*_II → 𝔖\*_I) generated by 𝒥 under
these maps, the second is the adjoint of the first. In the case 𝔖_I = 𝔖_1
the theorem remains valid if 𝔖\*_I is replaced by 𝔖_∞ in its statement.
Exactly the same theorem holds for the operator 𝒮.") Here
`𝒥(X) = ∫_𝔓 PX dP` and `𝒮(X) = i∫_𝔓 (PX dP − dP XP)`, over a continuous chain
`𝔓` of orthogonal projections `P`, and `𝔇` is their common domain (p. 1036).
With `𝔖_I = 𝔖_II = 𝔖_𝔭′` and `(𝔖_𝔭′)* = 𝔖_𝔭`, the bound for `𝔭′ = 4/3` gives
the bound for `𝔭 = 4` with the same constant.
Gohberg & Krein state it without proof, but in finite dimension it is
elementary: the strictly lower truncation is an orthogonal projection on the
entries, so it is self-adjoint in the trace pairing `⟨Y₁, Y₂⟩ = tr(Y₁′Y₂)`,
and Schatten duality gives it the same norm on `𝔖_𝔭` as on `𝔖_𝔭′`. So the
step from `𝔭 < 2` to `𝔭 = 4` needs nothing unread. (2) Matsaev (1961a), the
note Bhansali et al. cite, is about a different space. Its Theorem 1 bounds
the triangular truncation from the Matsaev ideal `𝔖_ω`
(`Σₖ ςₖ/(2k − 1) < ∞`) into the compact operators, with the sharp constant
`2/π`. It mentions `𝔖_𝔭` only in a remark, crediting the convergence of the
truncation integral, when the imaginary part is in a Schatten class of
index above 1, to Gohberg & Krein. So the
result this note uses is in 1961b, not in 1961a.

## Theorem 1: CLT for the moment (proved, given Hall & Heyde's Corollary 3.1, Matsaev's theorem and two moment inequalities)

Assume A1, so the errors need only `2 + δ` moments. Write `σ̲, σ̄` for the
variance bounds. If

- (a) `‖Cs‖_op / ‖Cs‖_F → 0`, and
- (c′) `maxᵢ bᵢ² / V → 0`,

then `g(ρ₀)/√V → N(0, 1)`. Under A2–A5, (a) holds at rate `n^{−1/2}` by
Lemma 2. (The first version of this theorem needed
`(log n)²‖Cs‖_op²/‖Cs‖_F² → 0`, from Lemma 3, and fourth moments.)
(c′) is implied by A6, and it is weaker than A6 when the quadratic
part dominates `V`.

*Proof.* Write `γᵢⱼ` for the entries of `Cs`, which is symmetric with zero diagonal, and
`wᵢ = Σ_{j<i} γᵢⱼεⱼ`, so that `w = Lε`. Then `ε′Cε = 2Σᵢ εᵢwᵢ`, and
`g = Σᵢ ξᵢ` with `ξᵢ = εᵢ(bᵢ + 2wᵢ)`. Since `wᵢ` depends only on
`ε₁, …, εᵢ₋₁`, the `ξᵢ` are martingale differences for
`Fᵢ = σ(ε₁, …, εᵢ)`. Also

    V = Σᵢ σᵢ²bᵢ² + 2Σ_{i≠j} σᵢ²σⱼ²γᵢⱼ²  ≥  max(σ̲²‖b‖², 2σ̲⁴‖Cs‖_F²).

Hall & Heyde's (1980) Corollary 3.1 (p. 58, read from the page image) needs
the two conditions below, with limit 1 (their `η² = 1`). Its nesting condition
(3.21) is not needed. Their Remarks on p. 59 say: "It is possible to replace
(3.21) by a measurability condition on η²", provided "the stability is
dropped", and "if η² is constant, then it is trivially measurable". Stability
is not needed here, so the errors may form a triangular array.

1. **Conditional variance.** `𝒱 = Σᵢ E(ξᵢ²|Fᵢ₋₁) = Σᵢ σᵢ²(bᵢ + 2wᵢ)²`, with
   `E 𝒱 = V`, and `𝒱 − V = 4𝒜 + 4(ℬ − E ℬ)`, where:
   - `𝒜 = Σᵢσᵢ²bᵢwᵢ = (L′Σb)′ε`. So
     `Var 𝒜 ≤ σ̄²‖L′Σb‖² ≤ σ̄⁶‖L‖_op²‖b‖²`. By the Schatten-4 bound after
     Lemma 3, `‖L‖_op² ≤ c_L²‖Cs‖_op‖Cs‖_F`. Since
     `V² ≥ 8σ̲⁶‖b‖²‖Cs‖_F²` (from `(x + y)² ≥ 4xy`),
     `Var 𝒜/V² ≤ c‖Cs‖_op/‖Cs‖_F`.
   - `ℬ = w′Σw = ε′Φε` with `Φ = L′ΣL`, which is symmetric and positive
     semidefinite. Split it as `ℬ − E ℬ = ℬ₁ + ℬ₂`, with
     `ℬ₁ = Σ_{j≠k} Φⱼₖεⱼεₖ` and `ℬ₂ = Σⱼ Φⱼⱼ(εⱼ² − σⱼ²)`.
     - **`ℬ₁` needs only second moments.** Its terms are uncorrelated except
       in the pairs `{j, k} = {l, m}`, so `E ℬ₁² = 2Σ_{j≠k} Φⱼₖ²σⱼ²σₖ² ≤
       2σ̄⁴‖Φ‖_F²`. Since `0 ≼ L′ΣL ≼ σ̄²L′L`,
       `‖Φ‖_F ≤ σ̄²‖L′L‖_F ≤ σ̄²c_L²‖Cs‖_op‖Cs‖_F`. With `V ≥ 2σ̲⁴‖Cs‖_F²`,
       `E ℬ₁²/V² ≤ c‖Cs‖_op²/‖Cs‖_F²`.
     - **`ℬ₂` is a sum of independent, mean-zero terms with `p` moments.**
       By von Bahr & Esseen's (1965) inequality, for `1 ≤ p ≤ 2`,
       `E|Σⱼ Ξⱼ|^p ≤ 2Σⱼ E|Ξⱼ|^p`. Here
       `E|εⱼ² − σⱼ²|^p ≤ 2^{p−1}(E|εⱼ|^{2p} + σⱼ^{2p}) ≤ 2^p μ̄`, by
       Jensen's inequality for the second term. So
       `E|ℬ₂|^p ≤ 2^{p+1}μ̄ Σⱼ Φⱼⱼ^p`. Each `Φⱼⱼ = Σᵢσᵢ²Lᵢⱼ² ≤
       σ̄²‖Cs eⱼ‖² ≤ σ̄²‖Cs‖_op²`, and `Σⱼ Φⱼⱼ = tr Φ ≤ σ̄²‖L‖_F² =
       σ̄²‖Cs‖_F²/2`. So `Σⱼ Φⱼⱼ^p ≤ (maxⱼ Φⱼⱼ)^{p−1} Σⱼ Φⱼⱼ ≤
       σ̄^{2p}‖Cs‖_op^{2(p−1)}‖Cs‖_F²/2`, and with `V^p ≥
       (2σ̲⁴)^p‖Cs‖_F^{2p}`,
       `E|ℬ₂|^p/V^p ≤ c (‖Cs‖_op²/‖Cs‖_F²)^{p−1} = c (‖Cs‖_op/‖Cs‖_F)^δ`.

   The constants depend only on `σ̲`, `σ̄`, `μ̄`, `δ` and `c_L`. Every bound
   tends to 0 by (a), so `𝒜/V`, `ℬ₁/V` and `ℬ₂/V` tend to 0 in probability
   (Chebyshev's and Markov's inequalities), and `𝒱/V → 1` in probability.
   The earlier proof used fourth moments here, because `Var(ε′Φε)` contains
   `Σⱼ Φⱼⱼ² Var(εⱼ²)`, and in the Lyapunov step below, which was of order 4.
2. **Lyapunov of order `q = 2 + δ`, which implies the conditional
   Lindeberg condition.** For `υᵢ = ξᵢ/√V` and any `τ > 0`,
   `E Σᵢ E[υᵢ² 1{|υᵢ| > τ} | Fᵢ₋₁] = Σᵢ E[υᵢ² 1{|υᵢ| > τ}] ≤
   τ^{−δ} Σᵢ E|ξᵢ|^q / V^{q/2}`, so if the right side tends to 0 the
   conditional sum tends to 0 in `L¹`, hence in probability.

   `wᵢ = Σ_{j<i} γᵢⱼεⱼ` is `Fᵢ₋₁`-measurable, and under A1 `εᵢ` is
   independent of `Fᵢ₋₁`. So `E[|ξᵢ|^q | Fᵢ₋₁] = |bᵢ + 2wᵢ|^q E|εᵢ|^q` a.s.,
   and taking expectations,
   `E|ξᵢ|^q = E|εᵢ|^q · E|bᵢ + 2wᵢ|^q ≤ μ̄ 2^{q−1}(|bᵢ|^q + 2^q E|wᵢ|^q)`.
   By Rosenthal's (1970) inequality for the independent, mean-zero terms of
   `wᵢ = Σ_{j<i} γᵢⱼεⱼ`, with `ℓᵢ² = Σ_{j<i} γᵢⱼ²`,

       E|wᵢ|^q ≤ Θ_q [Σⱼ |γᵢⱼ|^q E|εⱼ|^q + (Σⱼ γᵢⱼ²σⱼ²)^{q/2}] ≤ Θ_q (μ̄ + σ̄^q) ℓᵢ^q,

   because `Σⱼ|γᵢⱼ|^q = Σⱼ(γᵢⱼ²)^{q/2} ≤ (Σⱼγᵢⱼ²)^{q/2}` (the ℓ_{q/2} norm of
   the non-negative `γᵢⱼ²` is at most their ℓ₁ norm, as `q/2 > 1`), and
   `σⱼ^q = (σⱼ²)^{q/2} ≤ σ̄^q`. Rosenthal's inequality is used here for
   independent, mean-zero, not identically distributed summands. The
   colleague who checked this note confirmed that form, with a constant
   that depends only on `q` (they cite Rosenthal's Theorem 3). The author has
   not read the paper.
   Then:
   - `Σᵢ|bᵢ|^q ≤ (maxᵢbᵢ²)^{δ/2}‖b‖² ≤ (maxᵢbᵢ²)^{δ/2} V/σ̲²`, so this part
     of the ratio is at most `c (maxᵢbᵢ²/V)^{δ/2}`;
   - `Σᵢ ℓᵢ^q ≤ (maxᵢ ℓᵢ²)^{δ/2} Σᵢ ℓᵢ² ≤ ‖Cs‖_op^δ ‖Cs‖_F²/2`, because a
     row norm is at most the operator norm, and with
     `V^{q/2} ≥ (2σ̲⁴)^{q/2}‖Cs‖_F^q` this part is at most
     `c (‖Cs‖_op/‖Cs‖_F)^δ`.

   So `Σᵢ E|ξᵢ|^q/V^{q/2} ≤ c₂[(maxᵢbᵢ²/V)^{δ/2} + (‖Cs‖_op/‖Cs‖_F)^δ]`,
   which tends to 0 by (c′) and (a). ∎

**The cost of fewer moments is the rate, not the conditions.** Every bound
above is a power of the same two ratios as before, `‖Cs‖_op/‖Cs‖_F` and
`maxᵢbᵢ²/V`. The bounds that used fourth moments (`ℬ₂` and Lyapunov) now
have exponents `δ` and `δ/2` where they had 2 and 1. So with
`δ` small the normal approximation should improve slowly in n, and
`tc_clt_moments.jl` shows that (see the numerical check below).

**Against Kelejian & Prucha (2001)** (Theorem 1, Assumptions 1–3 and the
proof in their appendix, read 2026-11-19 from the page images; the quotes
below re-checked against them on 2026-11-20). Their CLT covers the same
linear-quadratic form, `Q_n = ε′_nA_nε_n + b′_nε_n` (their (3.1)), with
independent, heteroskedastic errors, and they too use a martingale CLT
(their Theorem A.1, from Gänssler & Stute 1977, a special case of Hall &
Heyde's Corollary 3.1). Their `A_n` (symmetric), `b_n`, `ε_{i,n}` and
`σ²_{Q_n}` are this note's `Cs`, `b`, `εᵢ` and `V`. Their conditions differ
from ours in three places:
- Assumption 2 needs bounded absolute column sums,
  "sup_{1≤j≤n,n≥1} Σ_{i=1}^n |a_{ij,n}| < ∞", which a dense `M` breaks;
  Theorem 1 replaces this with (a);
- Theorem 1 assumes "n⁻¹σ²_{Q_n} ≥ c for some c > 0", the rate `n`; our
  Theorem 1 needs no rate;
- Assumption 3 needs only "sup_{1≤i≤n,n≥1} E|ε_{i,n}|^{2+η₂} < ∞ for some
  η₂ > 0 and a_{ii,n} = 0" (part (a)), and `4 + η₂` moments otherwise (part
  (b)); Theorem 1 now matches them, with `2 + δ` (the zero diagonal is what
  allows it: a nonzero `Cᵢᵢ` would bring `Σᵢ Cᵢᵢ(εᵢ² − σᵢ²)` into `g`, whose
  variance needs fourth moments). No truncation is needed, because the zero
  diagonal leaves the `εᵢ²` only inside the conditional variance, where a
  law of large numbers with `p` moments is enough.

**Against Lee (2004)** (as restated, with its proof, in Appendix 1A of
chapter 1 of Lee 2023, held in `ExtRef/`; quotes checked against the page
image of p. 36 on 2026-11-20). Lemma 1A.1 extends Kelejian & Prucha to
large groups. It assumes that "{A_n} is a sequence of symmetric matrices
with row and column sums uniformly bounded", that "the elements of A_n are
of uniform order O(1/h_n)", that "the variance σ²_{Q_n} is O(n/h_n)", that
"the moment E(|v|^{4+2δ}) for some δ > 0 of v exists", for i.i.d. `v`, and
concludes: "If lim_{n→∞} h_n^{1+2/δ}/n = 0, then Q_n/σ_{Q_n} →D N(0, 1)".
(Lee's `δ` is his own moment exponent, not this note's.) The bounded row and
column sums still exclude a dense `M`.

**What Bhansali, Giraitis & Kokoszka (2007) add** (read 2026-11-19, from the
page images; the quotes below re-checked against them on 2026-11-20). Their
Theorem 2.1 is for a quadratic form alone, `T_n = Σ_{t,k=1}^n a_{n;tk}Z_tZ_k`
in i.i.d. `Z_t` with `EZ_k = 0`, `EZ_k² = 1`, and a nonzero diagonal is
allowed. In their notation `‖A_n‖` is the Euclidean (Frobenius) norm,
`‖A_n‖_sp` the spectral norm and `Ã_n` the strictly lower-triangular part of
`A_n`. Under "EZ_t⁴ < ∞" it needs

    Δ_n = (‖Ã′_nÃ_n‖ + max_{t=1,…,n} Σ_{s=1}^n a²_{ts}) / ‖A_n‖² → 0     (their (2.1)–(2.2)),

and their Lemma 2.1 shows "Δ_n ≤ C‖A_n‖_sp/‖A_n‖" (2.9), so `Δ_n → 0`
follows from our `‖Cs‖_op/‖Cs‖_F → 0`. Part (iii) needs only
"EZ_t^{2+δ} < ∞ (for some δ > 0) and Σ_{t=1}^n a²_{n;tt} = o(‖A_n‖²)" (2.6).
It does not cover a linear part or heteroskedastic errors, so it does not
contain Theorem 1. Its Lemma 2.1, in the form (2.8),
"‖Ã′_nÃ_n‖ ≤ C‖A_n‖_sp‖A_n‖", is what removes the log factor here.

**What Kline, Saggio & Sølvsten (2020) already prove** (Lemma C.6 and the proof of
Theorem C.2, read 2027-01-02 in arXiv 1806.01494). With bounded fourth moments,
their Lemma C.6 gives joint normality of a weighted sum and a zero-diagonal
quadratic form in independent, non-identically distributed variables, if the
largest squared normalised weight and `λ_max` of the squared normalised matrix
tend to 0. They say that it extends Sølvsten (2019). With `V_Q` the variance of
the quadratic part, the second condition is `‖Cs‖_op²/V_Q → 0`, which is (a). The
first follows from (c′) when the linear part's share of `V` stays away from 0, and
when the share vanishes the linear part drops out; they argue along subsequences
in the same way. **So under four moments Theorem 1 follows from their result, and
is not claimed as new.** Their lemma does not cover `2 + δ` moments.

**What de Jong (1987) adds** (read 2026-11-19, from the page images; the
quotes below re-checked against them on 2026-11-20). His Theorem 5.2 (p. 275)
treats the quadratic part alone, "W(n) = Σ_{1≤i≠j≤n} a_ij X_i X_j", "a
quadratic form in independent random variables X_i (EX_i = 0, EX_i² = 1),
with μ_1, …, μ_n the eigenvalues of the symmetric matrix (a_ij), with
vanishing diagonal elements: a_ii = 0 for all i". It concludes
"σ(n)⁻¹ W(n) →d N(0, 1)" under three conditions, for "a sequence of real
numbers K(n)":
- 1) "K(n)⁴ σ(n)⁻² max_{1≤i≤n} Σ_{1≤j≤n} a_ij² → 0";
- 2) "max_{1≤i≤n} EX_i² 1{|X_i| > K(n)} → 0";
- 3) "σ(n)⁻² max_{1≤i≤n} μ_i² → 0".

With `Xᵢ = εᵢ/σᵢ` and `aᵢⱼ = σᵢσⱼγᵢⱼ`, condition 3) is our condition (a),
and 1)–2) hold with uniformly bounded `2 + δ`
moments. So **the quadratic part alone needs no fourth
moments.** The martingale proof above is needed for the linear and quadratic
parts jointly, which de Jong's theorem does not cover.

## Corollary: the estimator (proved, given Theorem 1)

Assume A1–A9, and choose `ρ̂` by the **sign rule**: of the two roots of
`g`, take the one at which `g′(ρ̂) < 0`. Then, with probability tending to
1, `g` has two distinct real roots and the sign rule picks exactly one, and

    J (ρ̂ − ρ₀) / √V → N(0, 1),

so `ρ̂ − ρ₀ = O_p(n^{−1/2})`. Moreover `|g′(ρ̂)|/J → 1` in probability, so
the feasible standard error `√V̂ / |g′(ρ̂)|` is valid whenever `V̂/V → 1`.
Proposition 2 proves that for the coded `V̂` when K/n → 0 (under A10 and
four moments); for K/n → θ > 0 it is open.

*Proof.* Write `η = f + ε = y₀(ρ₀)` and `t = ρ − ρ₀`. Since `y = (I − ρ₀W)⁻¹η`,
`Wy = Gη`, and `y₀(ρ) = η − tGη`. So `g` is exactly a quadratic in `t`:

    g(ρ₀ + t) = g₀ + g₁t + g₂t²,   g₀ = g(ρ₀),   g₁ = g′(ρ₀) = −2η′G′Csη,   g₂ = η′G′CsGη.

(The code writes `g(ρ) = c − bρ + aρ²` in `ρ`, so `g′(ρ) = −(b − 2ρa)`; those are the code's scalars, not `g₂`, the vector `b` or a constant.)

1. **Orders.** Under A2, A3 and A7, `‖Cs‖_op` and `‖G‖_op` are bounded
   (Lemma 2), and `‖Cs‖_F² ≤ n‖Cs‖_op²`.
   - `g₀ = O_p(√n)`: Theorem 1 gives `g₀ = O_p(√V)`, and
     `V ≤ 2σ̄⁴‖Cs‖_F² + σ̄²‖C′f‖² = O(n)` by A8.
   - `g₂ = O_p(n)`: `|g₂| ≤ ‖Cs‖_op‖G‖_op²‖η‖²`, and `E‖η‖² = ‖f‖² + Σσᵢ² = O(n)`,
     so Markov's inequality applies. Only second moments are used.
   - `g₁ = −J + o_p(n)`. Since `E ε = 0`, `E g₁ = −2[f′G′Csf + tr(G′CsΣ)] = −J`.
     With `Ψ = (G′Cs + CsG)/2`, which has `‖Ψ‖_op ≤ c_G‖Cs‖_op` and
     `‖Ψ‖_F ≤ c_G‖Cs‖_F = O(√n)`,
     `g₁ + J = −2[2f′Ψε + Σ_{i≠j}Ψᵢⱼεᵢεⱼ + Σᵢ Ψᵢᵢ(εᵢ² − σᵢ²)]`. The linear
     term has variance at most `4σ̄²‖Ψ‖_op²‖f‖² = O(n)`, and the off-diagonal
     term has second moment at most `2σ̄⁴‖Ψ‖_F² = O(n)`: both are `O_p(√n)`.
     The diagonal term is a sum of independent, mean-zero terms with `p`
     moments, so by von Bahr & Esseen
     `E|Σᵢ Ψᵢᵢ(εᵢ² − σᵢ²)|^p ≤ 2^{p+1}μ̄ Σᵢ|Ψᵢᵢ|^p ≤ 2^{p+1}μ̄ n‖Ψ‖_op^p`. It is
     therefore `O_p(n^{1/p})`, which is `o_p(n)` because `p > 1`. (With fourth
     moments it would be `O_p(√n)`; `o_p(n)` is all that is needed.)
2. **The discriminant and the two roots.** `Γ = g₁² − 4g₂g₀ = J²(1 + o_p(1)) −
   O_p(n)·O_p(√n) = J²(1 + o_p(1))`, because `J² ≥ cn²` by A9. So `Γ > 0`
   with probability → 1. At the two roots of a quadratic, `g′` equals `+√Γ`
   and `−√Γ`, so the sign rule picks exactly one root, `t̂`, at which
   `g′(ρ₀ + t̂) = g₁ + 2g₂t̂ = −√Γ = −J(1 + o_p(1))`.
3. **The chosen root is the consistent one.** From `g(ρ₀ + t̂) = 0`,
   `t̂ (g₁ + g₂t̂) = −g₀`. Write `g₁ + g₂t̂ = [(g₁ + 2g₂t̂) + g₁]/2`; both terms
   are `−J(1 + o_p(1))`, so `g₁ + g₂t̂ = −J(1 + o_p(1))` and

       t̂ = g₀ / J · (1 + o_p(1)) = O_p(√n/n) = O_p(n^{−1/2}).

   This needs no prior consistency argument: the identity holds at the
   chosen root whatever its size, because the derivative condition fixes
   `g₁ + g₂t̂` directly.
4. **The limit.** `J t̂/√V = (g₀/√V)(1 + o_p(1)) → N(0, 1)` by Theorem 1 and
   Slutsky's lemma. And `|g′(ρ̂)| = √Γ = J(1 + o_p(1))`. ∎

**The other root** is `t̃ = g₀/(g₂t̂)` (the product of the roots is `g₀/g₂`), so
`|t̃| = (J/|g₂|)(1 + o_p(1))`, of the order of a constant: it does not
approach `ρ₀`. If `g₂` is near 0 it is far away; it is never a competitor in
the limit.

**The code's rule is not the sign rule.** `cfe_root` keeps the root in
`(−1, 1)` nearest the OLS ratio `û₁′û₀/û₁′û₁` (`û₀ = My`, `û₁ = MWy`), which is not a consistent
estimator of `ρ₀`, so the proof does not cover it. `tc_roots.jl` measures
the difference in the coverage design (`ρ₀ = 0.4`, normal and `t₃` errors,
n = 400 to 2500, R = 1000 each): the discriminant was positive in all 8000
replications, the two rules disagreed once (`t₃`, n = 400), and the other
root was at least 1.37 from `ρ₀` (median about 2). (`tc_roots.jl` is a
research script; the package's `root_rho` uses the sign rule.)

**The sign of `J`.** A9 assumes `J > 0`, and under that assumption the sign
rule is feasible: of the two roots, take the one where `g′ < 0`. The data
do not show the sign of `J` at the roots, since `g′ = ±√Γ` there by
construction. To check it, `g′` must be evaluated at a consistent
preliminary estimate `ρ̌`, for example 2SLS. As `g′` is linear,
`g′(ρ̌) > 0` is the same as `ρ̌` lying nearer the other root. `root_rho`
does this check, with 2SLS on the instruments `[Z, WZ]`, and warns if it
fails.

`J < 0` can happen. `tc_sign.jl` builds 3,000 hub-and-spoke designs
(`n = 100`) from formulas; 22 (0.7%) have `J < 0` for the first-step
moment, all with hubs. In the strongest (`J/n = −24.3`), with the one-step
exact-diagonal moment (the smoother's, here with penalty 0), the sign-rule
root is biased by +0.066 (sd 0.030), and the Wald interval covers 56 of 257
draws. The other root has bias −0.003 (sd 0.016). The check warns in 256 of
300 draws, and `CS` covers 286 of 300. REsd's second step, with
`C(ρ̃) ≈ G(ρ̃)′M`, has `J > 0` there (bias +0.002, Wald 237 of 246, 2
warnings in 300), as its signal part is close to `‖MGf‖² ≥ 0`. On kNN
designs with `J > 0` (`n` 400–900, both moments, 1,000 fits) the check never
warned. Testset 47g fixes the hub design and checks the warning.

**The rate for K.** Nothing in Theorem 1 needs `K/n → 0`. A3 and A5 allow
`K/n → θ ∈ [0, 1)`. This is weaker than the published rate conditions for
spline GMM, such as `k_n²/n → 0` (Lu, Tian & Yang 2024). It is possible
because the zero diagonal removes the trace bias exactly, at any `K`. Rate
conditions are otherwise needed to make that bias small. A large `K` still
costs efficiency, because `‖Cs‖_F²/n` falls as `K/n` rises (from 0.11 at
K/n = 0.04 to 0.05 at K/n = 0.15 in `tc_clt.jl`), but it does not cost
validity.

**Proposition 3 (approximation error; proved, given Theorem 1 and the
Corollary; replaces Remark 1).** Drop A4, so `f = P_Bf + r` with
`r = Mf ≠ 0`, and read A6 for `b̃ = (C + C′)f`. Write `β = f′Cf`, which is
`E g(ρ₀)` exactly, since `tr(CΣ) = 0`. Then
`(g(ρ₀) − β)/√V → N(0, 1)`, with `V` computed from `b̃`; and if
`β/√V → c_β`, then `J(ρ̂ − ρ₀)/√V → N(c_β, 1)`, so the nominal 95% interval
covers with probability `P(|Z + c_β| ≤ 1.96)`. The interval is valid if and
only if `β = o(√n)`.

For the coded moment, `C = A = M(W + DM)`, and `β` splits into

    β = r′(W + D)r + r′r_W,     r_W = MWP_Bf,

where `r_W` is the part of the lagged fitted surface that `B` cannot
represent. (For Jin & Lee's `C = PM`, the same with `P` in place of
`W + D` and `r_W = MP′P_Bf`.)

*Proof.* `g(ρ₀) = η′Cη` with `η = f + ε` is `β + b̃′ε + ε′Cε`. Theorem 1
covers `b̃′ε + ε′Cε` for any `b̃` satisfying A6, and its proof does not use
`Mf = 0`. In the Corollary, `Mf = 0` is not used either: `J` is defined as
`−E g′(ρ₀)` for the actual `f`, and `g₀ = O_p(√n)` needs only `β = O(√n)`.
So `t̂ = (g₀/J)(1 + o_p(1))` as before, and the limit follows. For the split,
`f′Af = (Mf)′(W + DM)f = r′W(P_Bf + r) + r′Dr`, and `r′WP_Bf = r′r_W`
because `r = Mr`. ∎

**The sketched remark kept only the first term.** That term is at most
`‖W + D‖_op‖r‖² ≤ c n‖r‖∞²`, so it is `o(√n)` when `√n‖r‖∞² → 0`; with
`‖r‖∞ = O(K^{−s_f/d_f})` for smoothness `s_f` in `d_f` dimensions, that is
`K ≫ n^{d_f/(4s_f)}`. The second term is at most `‖r‖‖r_W‖`, and `r_W` need not
be small: a covariate `x` in `B` that is rough in space has a lag `Wx` that
the basis cannot represent. In the worst case this needs
`‖r‖∞ = o(n^{−1/2})`, that is `K ≫ n^{d_f/(2s_f)}`, twice the exponent. When
`r` is smooth and `r_W` is rough, the two are nearly orthogonal and
`r′r_W` is of order `‖r‖∞ √n` instead, which needs only `‖r‖∞ → 0`. So the
binding condition is `β = o(√n)` itself, and it is a **lower** bound on K.
The robust `V̂` should stay consistent (sketched; Proposition 2's steps
are not redone here): `û` gains `r`, so `sᵢ` gains
`(rᵢ² + 2rᵢ(Mε)ᵢ)/Mᵢᵢ`, which adds `O(‖r‖² + ‖r‖√n)` to `V̂`, and that is
`o(n)` when `‖r‖∞ → 0`.

**Numerical check (`tc_approx.jl`).** n = 900, kNN `W`, a tensor hat basis
plus a covariate `x`, `f = a·sin(2πu)cos(πv) + x` with `a` = 1 and 4,
smooth variances, `ρ₀ = 0.4`, R = 1000. `β`, its two terms, `V`, `c_β` and
`J` are exact; the bias and coverage of `ρ̂` (HC2 `V̂`) are simulated.

| a | K | ‖r‖∞ | ‖r_W‖∞ | r′(W+D)r | r′r_W | c_β = β/√V | bias: predicted β/J | simulated | coverage: predicted | simulated |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 10 | 1.13 | 1.21 | 87.4 | −1.09 | 2.46 | 0.107 | 0.116 | 0.309 | 0.211 |
| 1 | 17 | 0.29 | 1.20 | 6.40 | −0.14 | 0.22 | 0.0122 | 0.0122 | 0.944 | 0.933 |
| 1 | 26 | 0.19 | 1.24 | 2.08 | −1.41 | 0.03 | 0.0014 | 0.0019 | 0.950 | 0.947 |
| 1 | 50 | 0.075 | 1.34 | 0.27 | −0.01 | 0.01 | 0.0007 | 0.0022 | 0.950 | 0.946 |
| 4 | 17 | 1.15 | 1.30 | 102.5 | 1.17 | 2.87 | 0.125 | 0.139 | 0.181 | 0.091 |
| 4 | 26 | 0.78 | 1.26 | 33.2 | −2.27 | 1.10 | 0.0527 | 0.0555 | 0.804 | 0.780 |
| 4 | 50 | 0.30 | 1.22 | 4.30 | 1.29 | 0.24 | 0.0137 | 0.0151 | 0.943 | 0.941 |
| 4 | 101 | 0.17 | 1.11 | 0.31 | 0.72 | 0.06 | 0.0040 | 0.0042 | 0.950 | 0.960 |
| 4 | 170 | 0.089 | 1.09 | 0.02 | 0.22 | 0.02 | 0.0015 | 0.0003 | 0.950 | 0.947 |

(All rows are in `tc_approx_output.txt`, including a = 1 at K = 101 and 170
and a = 4 at K = 10, where `c_β = 15.7`.)

- **`r_W` is not small**: `‖r_W‖∞` is 1.0–1.3 at every K, because of the
  covariate. The cross term `r′r_W` is the larger part of `β` at a = 4 and
  K ≥ 101, so the sketched remark's `r′(W+D)r` alone would understate the
  bias there by a factor of 3 to 12. It is still far below `‖r‖‖r_W‖`,
  because a smooth `r` and a rough `r_W` are nearly orthogonal.
- **The prediction holds while `c_β` is moderate.** For `c_β` ≤ 1.1 the
  simulated bias matches `β/J` (`|z|` ≤ 1.9) and the coverage matches
  `P(|Z + c_β| ≤ 1.96)` within 2.4 points. For `c_β` of 2.5 and more, the
  first-order expansion understates the bias (0.116 against 0.107) and
  overstates the coverage (0.211 against 0.309). That is outside the
  local result.
- **What the check cannot show.** Where the two forms of `β` differ
  (a = 4, K ≥ 50), the bias of `ρ̂` is 0.0003–0.015 and the two predictions
  differ by at most 0.005, against a Monte Carlo SE of 0.002–0.003, so the
  simulation cannot separate them (`z` at most 2.6). The
  split itself is exact and needs no simulation.
- **Under-smoothing is the price.** Coverage is within 2 points of 0.95
  once `c_β` ≤ 0.25,
  which here means K ≥ 17 at a = 1 and K ≥ 50 at a = 4: a stronger
  surface needs a larger K. Because the zero diagonal removes the trace
  bias at any K, raising K costs efficiency only (the sd rises from 0.054
  to 0.100 at a = 1 as K goes from 17 to 170), not validity.

**Proposition 1 (REsd, the two-step; proved, given the Corollary).** Write
`C(ϱ) = (G(ϱ)′ − Δ(ϱ))M`, with `G(ϱ) = W(I − ϱW)⁻¹` and
`Δ(ϱ) = Diag(G(ϱ)′M)Diag(M)⁻¹`, so `diag C(ϱ) = 0` for every `ϱ`. Jin &
Lee's REsd takes the first-step root `ρ̃` (with `C₁ = (W′ − Δ)M`) and then
the root `ρ̂` of `y₀(ρ)′C(ρ̃)y₀(ρ)`, by the sign rule. Let `ρ̂*` be the
infeasible root with `C(ρ₀)`. Assume A1–A9, with A5, A6 and A9 holding for both `C₁`
and `C(ρ₀)`, and Theorem 1's conditions (a) and (c′) for `C(ρ₀)`. Then
`ρ̂ − ρ̂* = o_p(n^{−1/2})`, and so `J*(ρ̂ − ρ₀)/√V* → N(0, 1)` with `J*` and
`V*` those of `C(ρ₀)`: the plug-in costs nothing in the limit.

*Proof.* Write `C_ϱ` and `C_ϱϱ` for the derivatives in `ϱ`, and `G = G(ρ₀)`.
1. **Uniform bounds near `ρ₀`.** With `c_G` from A7, for `|ϱ − ρ₀| ≤
   1/(2c_G)` the Neumann series `(I − ϱW)⁻¹ = (I − ρ₀W)⁻¹ Σₖ ((ϱ − ρ₀)G)ᵏ`
   gives `‖(I − ϱW)⁻¹‖_op ≤ 2‖(I − ρ₀W)⁻¹‖_op`, so `‖G(ϱ)‖_op` is bounded
   on that interval. Since `∂G/∂ϱ = G(ϱ)²` and `∂²G/∂ϱ² = 2G(ϱ)³`, and `Δ` is
   linear in `G′` (`Δ[Y] = Diag(YM)Diag(M)⁻¹` for `Y = G′`, `(G²)′`,
   `(G³)′`), Lemma 2(b) gives `|Δ[Y]ᵢᵢ| ≤ ‖Y‖_op/√(1 − h̄)`. So
   `‖C(ϱ)‖_op`, `‖C_ϱ(ϱ)‖_op` and `‖C_ϱϱ(ϱ)‖_op` are bounded uniformly on the
   interval, which contains `ρ̃` with probability → 1 (the Corollary for
   `C₁`: `ρ̃ − ρ₀ = O_p(n^{−1/2})`).
2. **Orthogonality.** `Mf = 0` gives `C(ϱ)f = 0`, and `diag C(ϱ) = 0`, for
   every `ϱ`. Differentiating, `C_ϱ f = 0` and `diag C_ϱ = 0`. So, with
   `η = f + ε`,

       η′C_ϱ(ρ₀)η = (C_ϱ′f)′ε + ε′C_ϱ ε,   E η′C_ϱ(ρ₀)η = f′C_ϱ f + tr(C_ϱΣ) = 0,

   and both terms are `O_p(√n)` with second moments: the linear one has
   variance at most `σ̄²‖C_ϱ‖_op²‖f‖² = O(n)`, and the quadratic one, whose
   matrix has a zero diagonal, has variance at most `2σ̄⁴‖C_ϱ‖_F² = O(n)`.
   This is the Neyman orthogonality of the remark that this proposition
   replaces, now with its proof.
3. **The three coefficients.** In the Corollary's notation, with `C(ρ̃)` in
   place of a fixed `C`, the quadratic in `t = ρ − ρ₀` has coefficients
   `g₀(ρ̃) = η′C(ρ̃)η`, `g₁(ρ̃) = −2η′G′Cs(ρ̃)η` and `g₂(ρ̃) = η′G′Cs(ρ̃)Gη`.
   By Taylor's theorem in `ϱ`, with `ρ̄` between `ρ̃` and `ρ₀`:
   - `g₀(ρ̃) − g₀(ρ₀) = (ρ̃ − ρ₀)η′C_ϱ(ρ₀)η + ½(ρ̃ − ρ₀)²η′C_ϱϱ(ρ̄)η
     = O_p(n^{−1/2})O_p(√n) + O_p(n^{−1})O_p(n) = O_p(1)`, using step 2 for
     the first term and `|η′C_ϱϱ(ρ̄)η| ≤ sup‖C_ϱϱ‖_op‖η‖² = O_p(n)` for the
     second. Since `V* ≥ 2σ̲⁴‖Cs(ρ₀)‖_F² ≥ cn` by A5, this is `o_p(√V*)`.
   - `g₁(ρ̃) − g₁(ρ₀) = O_p(n^{−1/2})·O_p(n) = o_p(n)`, by the uniform bound
     on `‖C_ϱ‖_op`; so `g₁(ρ̃) = −J* + o_p(n)`.
   - `g₂(ρ̃) = O_p(n)`, by the uniform bound on `‖C‖_op`.
4. **Conclusion.** These are exactly the orders the Corollary's steps 2–4
   use, with `g₀(ρ̃)/√V* = g₀(ρ₀)/√V* + o_p(1) → N(0, 1)` by Theorem 1. So
   the sign rule picks `t̂ = (g₀(ρ̃)/J*)(1 + o_p(1))`, and the infeasible
   root is `t̂* = (g₀(ρ₀)/J*)(1 + o_p(1))`. Their difference is
   `[g₀(ρ̃) − g₀(ρ₀)]/J* + o_p(√n/n) = O_p(1/n) + o_p(n^{−1/2})`. ∎

Only the mean-zero property in step 2 needs the zero diagonal and `Mf = 0`.
Without it, `(ρ̃ − ρ₀)E η′C_ϱη` would be of order `n^{−1/2}·n = √n`, the
same order as `g₀`, and the plug-in would change the limit.

**Numerical check (`tc_resd.jl`).** `tc_coverage_tails.jl`'s design with
normal errors, `ρ₀ = 0.4`, R = 500 per cell (Monte Carlo SE of a coverage
near 0.95: 0.010). `max|C(ρ₀)f|` and `max|diag C(ρ₀)|` are below `4e−15`,
which checks step 2's identities.

| n | K | sd(ρ̂ − ρ̂*)/sd(ρ̂*) | the same × √n | wrong plug-in `C(ρ₀ + 0.3)` | coverage, REsd | coverage, infeasible |
|---|---|---|---|---|---|---|
| 400 | 36 | 0.116 | 2.32 | 0.242 | 0.946 | 0.948 |
| 900 | 64 | 0.059 | 1.76 | 0.212 | 0.948 | 0.950 |
| 1600 | 81 | 0.036 | 1.44 | 0.203 | 0.950 | 0.952 |
| 2500 | 100 | 0.027 | 1.33 | 0.208 | 0.952 | 0.952 |

- **The plug-in effect vanishes, as the proposition says.** Relative to
  `sd(ρ̂*)`, the gap between REsd and the infeasible estimator falls by a
  factor of 4 over this range, at least as fast as `n^{−1/2}` (the scaled
  column still falls). The proof predicts `ρ̂ − ρ̂* = O_p(1/n)` plus terms of
  smaller order than `n^{−1/2}`.
- **Power check:** the fixed wrong plug-in `C(ρ₀ + 0.3)` stays at 0.20–0.24
  of `sd(ρ̂*)` at every n, so the check can tell a plug-in that matters
  from one that does not. That estimator is still nearly unbiased (bias
  −0.010 to −0.002), as any fixed `ϱ` gives a valid moment.
- REsd's sd is 3–10% below the first step's (0.1301 against 0.1444 at
  n = 400; 0.0497 against 0.0513 at n = 2500), and its coverage with the
  robust variance and the code's root rule is 0.946–0.952. That rule is
  `cfe_root`'s (the root nearest the OLS ratio), not the sign rule the
  Corollary covers; `tc_roots.jl` found the two rules disagree in 1 of 8000
  replications of this kind of design. The package's `root_rho` uses the
  sign rule, and validation/mc_root_rho.jl measures its coverage
  (0.931–0.975 for the Wald interval).

**Proposition 1′ (REsd when `f ∉ span(B)`; proved, given Propositions 1,
3 and 4(c)).** Drop A4, so `r = Mf ≠ 0`. Write `β(ϱ) = f′C(ϱ)f`, so that
`β* = β(ρ₀)` is the bias of the infeasible moment, and `c_β* = β*/√V*`.
Assume Proposition 1's conditions other than A4, with A6 read for
`(C + C′)f` as in Proposition 3, for both `C₁` and `C(ρ₀)`; `f′C₁f` and
`β*` both `O(√n)`; and

- (w) `‖r‖ = o(√n)`.

Then:
- (a) `ρ̂ − ρ̂* = o_p(n^{−1/2})`. So if `c_β* → c`,
  `J*(ρ̂ − ρ₀)/√V* → N(c, 1)`, and the bias that matters is `β*`, the one
  at `ρ₀`.
- (b) `β(ρ̃) − β* = O_p(‖r‖)`, which is `o_p(√V*)`: the bias at the plug-in,
  which is what `root_rho` bounds, differs from `β*` by a negligible
  amount.
- (c) Assume also Proposition 4(c)'s conditions with `S = P_B` (so `tr S = K`
  and `K/n → 0`), with `maxᵢ|rᵢ| ≤ c` and `Σᵢ bᵢ²(hᵢᵢ + rᵢ²) = o(n)` for
  `b = (C(ρ₀) + C(ρ₀)′)f`. Then the HC2 `V̂` formed with `C(ρ̃)` at `ρ̂`
  has `V̂/V* → 1`.

*Proof.* Proposition 1's step 1 does not use A4. Write `E(ϱ) = G(ϱ)′ − Δ(ϱ)`,
so `C(ϱ) = E(ϱ)M`. Since `M` does not depend on `ϱ`, `C_ϱ = E_ϱM` and
`C_ϱf = E_ϱr`, with `‖E_ϱ‖_op` bounded on step 1's interval.
1. **Step 2 without `Mf = 0`.** `diag C_ϱ = 0` still, so
   `η′C_ϱ(ρ₀)η = f′C_ϱf + f′(C_ϱ + C_ϱ′)ε + ε′C_ϱε`. The last two terms are
   `O_p(√n)` by the same variance bounds as before (the linear one needs
   only `‖f‖² = O(n)`). The mean is no longer 0, but
   `|f′C_ϱf| = |f′E_ϱr| ≤ ‖E_ϱ‖_op‖f‖‖r‖ = O(√n‖r‖)`, which is `o(n)` by (w).
2. **Step 3.** `g₀(ρ̃) − g₀(ρ₀) = (ρ̃ − ρ₀)η′C_ϱ(ρ₀)η + O_p(1)`, and the first
   term is `O_p(n^{−1/2})·(O(√n‖r‖) + O_p(√n)) = O_p(‖r‖ + 1)`, which is
   `o_p(√n)` by (w) and so `o_p(√V*)` by A5. `ρ̃ − ρ₀ = O_p(n^{−1/2})` holds
   by Proposition 3 for `C₁`, because `f′C₁f = O(√n)`. The bounds on `g₁`
   and `g₂` did not use A4.
3. **Step 4.** `g₀(ρ₀) = β* + O_p(√V*) = O_p(√n)`, so the Corollary's steps
   2–4 apply to both roots, as in Proposition 1, and
   `t̂ − t̂* = [g₀(ρ̃) − g₀(ρ₀)]/J* + o_p(n^{−1/2}) = o_p(n^{−1/2})`. The limit
   of `t̂*` is Proposition 3's for `C(ρ₀)`. This proves (a).
4. **(b).** By Taylor's theorem, with `ρ̄` between `ρ̃` and `ρ₀`,
   `β(ρ̃) − β* = (ρ̃ − ρ₀)f′E_ϱ(ρ̄)r`, which is at most
   `O_p(n^{−1/2})·c‖f‖‖r‖ = O_p(‖r‖)`.
5. **(c).** At `C(ρ₀)`, Proposition 4(c)'s proof applies with `S = P_B`,
   `M = I − P_B` (so `mᵢ = Mᵢᵢ`) and `C(ρ₀)` in place of `A`. That proof
   uses only `diag C = 0`, the bounds of Lemma 2 and `‖H‖_op ≤ c`, which
   hold for `C(ρ₀)`; it gives `V̂(C(ρ₀))/V* → 1` at `ρ̂`, since
   `ρ̂ − ρ₀ = O_p(n^{−1/2})` by (a). It remains to replace `C(ρ₀)` by
   `C(ρ̃)`, with `‖C(ρ̃) − C(ρ₀)‖_op = O_p(n^{−1/2})` by step 1. Write `Δ_C`
   for that difference, and note `Σᵢ sᵢ² = O_p(n)` under four moments.
   - `Ω = Cs∘Cs`: each row sum of `|Ω(ρ̃) − Ω(ρ₀)|` is at most
     `‖Δ_C eᵢ‖(‖Cs(ρ̃)eᵢ‖ + ‖Cs(ρ₀)eᵢ‖) ≤ c‖Δ_C‖_op`, and the matrix is
     symmetric, so its operator norm is `O_p(n^{−1/2})` and the quadratic
     part moves by `O_p(n^{−1/2})·Σᵢ sᵢ² = O_p(√n)`.
   - `b̂ = (C + C′)P_By₀` moves by at most `2‖Δ_C‖_op‖P_By₀‖ = O_p(1)`, so the
     linear part moves by `O_p(√n)·(maxᵢ sᵢ)^{1/2} + O_p(maxᵢ sᵢ) = O_p(n^{3/4})`,
     as in Proposition 2's step 3.
   - The noise term `s′(H∘H)s` with `H = (C + C′)P_B`: the row and column
     sums of `|H(ρ̃)∘H(ρ̃) − H(ρ₀)∘H(ρ₀)|` are `O_p(n^{−1/2})` by the same
     argument, so it moves by `O_p(√n)`.

   All are `o_p(n)`, and `V* ≥ cn` by A5. ∎

(w) is much weaker than Proposition 3's `β* = o(√n)` (the condition for
the Wald interval) and does not imply it, or the reverse: `β*` is an
indefinite form in `r` (Proposition 3). Proposition 4(c) already needs
`‖r‖² = o(n)`, which is (w). **The remark after Proposition 1 is the
reason for (w):** with `‖r‖ ≍ √n`, `f′C_ϱf` can be of order `n`, and the
plug-in then moves `ρ̂` by the same order as its standard deviation, so
`ρ̂ − ρ̂*` does not vanish relative to `sd(ρ̂*)`.

**Numerical check (`tc_resd_approx.jl`).** Part 1 is `tc_resd.jl`'s design
(n = 400 to 2500, kNN-6, a hat basis, smooth variances, normal errors,
`ρ₀ = 0.4`, R = 500), with `f = 2·sin(2πu)cos(πv)` itself and not its
projection. Arm A grows the basis (`K ≈ 2√n`), so `‖r‖/√n` falls from 0.063
to 0.019. Arm B, the power check, keeps `k = 4` (K = 16), so `‖r‖/√n` stays
at 0.18–0.19. `β*`, `J*`, `V*` and `f′C_ϱf` are exact; "first order" is
`sd(ρ̃)·|d(β/J)/dϱ|/sd(ρ̂*)`, the leading plug-in term, with `β(ϱ)` and
`J(ϱ)` those of `C(ϱ)`.

| arm | n | K | ‖r‖/√n | f′C_ϱf/n | c_β* | sd(ρ̂ − ρ̂*)/sd(ρ̂*) | × √n | first order | (β(ρ̃) − β*)/√V*: mean, sd | coverage | predicted |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 400 | 36 | 0.063 | 0.0063 | 0.12 | 0.107 | 2.15 | 0.012 | +0.009, 0.033 | 0.948 | 0.948 |
| A | 900 | 64 | 0.032 | 0.0014 | 0.03 | 0.058 | 1.73 | 0.003 | +0.001, 0.006 | 0.946 | 0.950 |
| A | 1600 | 81 | 0.024 | 0.0006 | 0.01 | 0.036 | 1.44 | 0.001 | +0.000, 0.002 | 0.952 | 0.950 |
| A | 2500 | 100 | 0.019 | 0.0006 | 0.02 | 0.026 | 1.32 | 0.001 | +0.000, 0.002 | 0.946 | 0.950 |
| B | 400 | 16 | 0.182 | 0.050 | 0.72 | 0.075 | 1.50 | 0.024 | +0.099, 0.140 | 0.860 | 0.890 |
| B | 900 | 16 | 0.189 | 0.070 | 1.17 | 0.061 | 1.82 | 0.026 | +0.144, 0.146 | 0.744 | 0.785 |
| B | 1600 | 16 | 0.181 | 0.067 | 1.44 | 0.043 | 1.72 | 0.025 | +0.165, 0.137 | 0.656 | 0.698 |
| B | 2500 | 16 | 0.186 | 0.081 | 2.02 | 0.047 | 2.37 | 0.029 | +0.260, 0.149 | 0.386 | 0.478 |

- **Arm A behaves as (a) and (b) say.** The gap falls by a factor of 4, and
  its `×√n` column falls too, as in `tc_resd.jl` with `f ∈ span(B)`
  (0.116 to 0.027 there). The bias at the plug-in falls to
  0.0002 of `√V*`. Coverage is within 0.4 points of `P(|Z + c_β*| ≤ 1.96)`.
  The simulated bias of `ρ̂` differs from `β*/J*` by −0.012 to +0.002, with
  `z` −2.0, −3.0, −1.8 and −0.8. That is a second-order bias of about 0.1
  sd at n = 900, which the first-order result does not describe, and it
  shrinks with n.
- **Arm B, where (w) fails, does not.** The first-order plug-in term stays
  at 0.024–0.029 of `sd(ρ̂*)` at every n, and the gap's `×√n` column rises.
  The bias at the plug-in grows with n (mean 0.10 to 0.26 of `√V*`), as
  `O_p(‖r‖)` with `‖r‖ ≍ √n` says it should. Coverage is below the
  prediction by 3–9 points, as in `tc_approx.jl` once `c_β ≥ 1`.

Part 2 runs the package's REsd alone with a reference basis (`root_rho(...;
basis, roughness = ℛ̃*, reference)`, Lemma 5(c) at `C(ρ̃)`) on
`validation/mc_root_rho_reference.jl`'s design (n = 900, `k̃ = 30`,
R = 300). Criterion, set before the run: coverage ≥ 0.93 in every cell;
power: the Wald interval of the same fits below 0.90 at `k = 5`, `a = 4`.

| k | a | bias-aware: coverage | half-length | mean `b̃/√V̂` | Wald: coverage | half-length |
|---|---|---|---|---|---|---|
| 5 | 4 | 1.000 | 0.512 | 10.7 | 0.817 | 0.082 |
| 5 | 1 | 0.997 | 0.131 | 1.18 | 0.970 | 0.091 |
| 15 | 4 | 0.987 | 0.210 | 0.68 | 0.953 | 0.177 |
| 15 | 1 | 0.970 | 0.182 | 0.13 | 0.963 | 0.181 |

Both met. At `k = 15` the bound costs 1% and 19% of length. At `k = 5` it costs
1.4 and 6.2 times, where the Wald interval fails at `a = 4`.

**Proposition 4 (a penalised smoother; proved; replaces Remark 3).** Let `M = I − S` with
`S` symmetric, its eigenvalues in `[0, 1]` (a ridge- or difference-penalised
spline), `maxᵢ Sᵢᵢ ≤ s̄ < 1` in place of A3, `M∘M` invertible, and
**(bd)** `‖A‖_op ≤ c`, for the `A` below. `S` has
eigenvalue 1 on the directions the penalty leaves alone (`X` and the
penalty's null space), so `M` is singular; nothing below needs `M`
invertible, only `M∘M`, for `d`. Use the
moment `g(ρ) = y₀′Ay₀` with `A = MW + MDM` and `(M∘M)d = −diag(MW)`, so
`diag A = 0` exactly; the identity `diag(MDM) = (M∘M)d` needs only `M`
symmetric. Then:
- **Lemma 2 holds with `Sᵢᵢ` in place of `hᵢᵢ`.** `‖M‖_op ≤ 1`. The
  eigenvalues of `M` lie in `[0, 1]`, so `M² ≼ M` and
  `‖Meᵢ‖² = (M²)ᵢᵢ ≤ Mᵢᵢ`; hence `|(Y′M)ᵢᵢ|/Mᵢᵢ ≤ ‖Y‖_op/√Mᵢᵢ`, the bound of
  (b). The finer bound uses `‖Seᵢ‖² = (S²)ᵢᵢ ≤ Sᵢᵢ` the same way. This
  bounds Jin & Lee's `Δ`, not `d`, so it does not bound `A`. That is what (bd)
  is for: it gives `‖Cs‖_op ≤ c` and `‖H‖_op ≤ c`.
- **Theorem 1 holds as stated**, since its proof uses only `‖Cs‖_op`,
  `‖Cs‖_F` and A5–A6, never idempotency.
- **The Corollary and Proposition 3 hold with `r = Mf`.** `Mf ≠ 0` even for
  a smooth `f` because the penalty shrinks: `r` is now shrinkage bias plus
  approximation error, and validity needs `β = f′Af = o(√n)`. Over-smoothing
  breaks it exactly as too small a K does.
- **The variance estimate needs two changes.** Under homoskedasticity
  `E ûᵢ² = σ²(M²)ᵢᵢ`, not `σ²Mᵢᵢ`, so the plug-in is `sᵢ = ûᵢ²/(M²)ᵢᵢ`.
  With `f̂ = Sy₀`, `b̂ = (A + A′)Sy₀` and the noise term is `diag(HΣ̂H′)`
  with `H = (A + A′)S`. This is the notation table's `H` with the
  smoother's `A` and `S` in place of the projection's `C` and `P_B`.
  This `V̂` is consistent (part (c) below).

**When (bd) holds** (added 2027-01-02; the colleague who checked this note
found that it was used and not stated). `‖A‖_op ≤ c_W + d̄`, so a bounded
`d̄ = maxᵢ|dᵢ|` is enough. `s̄ < 1/2` gives that:

    d̄ ≤ c_W √s̄ / ((1 − s̄)(1 − 2s̄)).

Row `i` of `M∘M` has diagonal `(1 − Sᵢᵢ)²` and off-diagonal sum
`(M²)ᵢᵢ − Mᵢᵢ² ≤ Sᵢᵢ(1 − Sᵢᵢ)`, so it is diagonally dominant by at least
`(1 − s̄)(1 − 2s̄)`, and `|(MW)ᵢᵢ| = |(SW)ᵢᵢ| ≤ c_W√s̄`.
- **`s̄ < 1` is not enough.** In `tc_exact_diagonal.jl`, three units on a
  path with a row-standardised `W`, and the projection (penalty 0) with
  largest leverage 1/2, `‖As‖_op` is 1.09, 12.3 and 125 as two rows of `M`
  become antiparallel, with `‖W‖_op` fixed. The divergence has an exact rate
  (the author's review of 2027-01-02): with `v = (√½, √(½ − δ), √δ)` and
  `M = I − vv′`,

      det(M∘M) = δ(1 − 2δ)/2   and   ‖As‖_op = 1/(8√δ) + O(1).

  *Proof.* The determinant is a direct expansion. `M∘M` has first row
  `(1/4, 1/4 − δ/2, δ/2)` and second row `(1/4 − δ/2, (1/2 + δ)², δ/2 − δ²)`, and
  `−diag(MW) = (1/4, 1/2, 0)′ + O(√δ)`. The first row gives `d₁ + d₂ = O(1)` and the second
  minus the first `2δd₂(1 + O(δ)) = 1/4 + O(√δ)`, so `d₂ = 1/(8δ) + O(δ^{−1/2})` and
  `d₁ = −d₂ + O(1)`; the third row gives `d₃ = O(√δ)`. Let `mᵢ = Meᵢ`. Then
  `MDM = d₂(m₂m₂′ − m₁m₁′) + O(1)`, and `m₂m₂′ − m₁m₁′ = ½(pq′ + qp′)` with
  `p = m₁ + m₂ = −√(2δ)e₃ + O(δ)` and `q = m₂ − m₁ = (−1, 1, 0)′ + O(√δ)`. `p` and `q` are
  orthogonal up to `O(δ)`, so the norm is `½‖p‖‖q‖ + O(δ) = √δ + O(δ)`. Multiplying by `d₂` gives
  `1/(8√δ) + O(1)`, and `MW` adds `O(1)`. ∎ So a leverage of one half is where
  the bound on `d̄` above must fail. Measured, the difference from `1/(8√δ)` is
  −0.155 to −0.177 for `δ` from 1e-2 to 1e-8.
- **A bounded `d̄` is not necessary.** At λ = 0.001 below, `d̄` is 44 and
  `‖As‖_op` is 0.71. So (bd) is stated for `A`, which can be computed for
  the design at hand.
- **Where else it is needed.** Every result that uses the exact-diagonal
  moment inherits (bd), with `S = P_B` for the projection: Propositions
  4(c), 7, 7′, 7″, 7‴ and 8 and their corollaries, for each candidate and each
  pilot. Proposition 11 states its own bound, on `d⁰`. REsd uses `Δ`, which Lemma 2 bounds, and does not need it.

**The idempotent shortcut is wrong here.** The code forms the moment from
residual vectors as `(My₀)′(MWy₀ + D My₀)`, which is `y₀′(M²W + MDM)y₀`.
That equals `y₀′Ay₀` only when `M² = M`. For a smoother its diagonal is not
zero, and `E g(ρ₀)` picks up `tr((M²W + MDM)Σ) ≠ 0`. A TC-CFE with a
smoother must form `A` itself. (The package's smoothed `closed_form_rho` is
Smirnov's plain CFE, already marked unproven, so no shipped code is
affected.)

**Numerical check (`tc_smoother.jl`).** A tensor P-spline: a 15 × 15 hat
basis with a second-difference penalty, plus an unpenalised covariate; n =
900, kNN `W`, `f = a·sin(2πu)cos(πv) + x`, smooth variances, normal errors,
`ρ₀ = 0.4`, R = 1000. Coverage is of the 95% interval at the feasible root.

| a | λ | tr S | max Sᵢᵢ | KS of z₀ | c_β = β/√V | bias: predicted | simulated | coverage: predicted | oracle | general `V̂` | shortcut moment |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.001 | 222 | 0.93 | 0.021 | 0.003 | 0.0004 | 0.0027 | 0.950 | 0.955 | 0.951 | 0.953 |
| 1 | 0.1 | 131 | 0.75 | 0.027 | 0.014 | 0.0011 | 0.0031 | 0.950 | 0.954 | 0.948 | 0.879 |
| 1 | 1 | 62 | 0.43 | 0.030 | 0.096 | 0.0056 | 0.0073 | 0.949 | 0.947 | 0.949 | 0.903 |
| 1 | 10 | 27 | 0.19 | 0.034 | 0.659 | 0.0324 | 0.0338 | 0.899 | 0.919 | 0.900 | 0.946 |
| 1 | 100 | 12 | 0.08 | 0.033 | 1.949 | 0.0850 | 0.0904 | 0.505 | 0.553 | 0.454 | 0.725 |
| 4 | 0.1 | 131 | 0.75 | 0.021 | 0.232 | 0.0155 | 0.0175 | 0.944 | 0.950 | 0.954 | 0.863 |
| 4 | 1 | 62 | 0.43 | 0.029 | 1.594 | 0.0698 | 0.0753 | 0.643 | 0.679 | 0.663 | 0.908 |
| 4 | 10 | 27 | 0.19 | 0.029 | 8.88 | 0.202 | 0.250 | 0.000 | 0.000 | 0.000 | 0.592 |

(All 12 cells are in `tc_smoother_output.txt`.)

- **Theorem 1 holds for the smoother.** In all 12 cells, `z₀ =
  (g(ρ₀) − β)/√V` has mean within ±0.06, sd 0.98–1.01, and a KS distance
  0.016–0.034 from N(0, 1), below the 5% critical value 0.043. That includes
  λ = 0.001, where `max Sᵢᵢ` = 0.93 and `max|dᵢ|` reaches 44: `‖Cs‖_op` stays
  at 0.71, because a large `dᵢ` sits where `Mᵢᵢ` is small.
- **Shrinkage bias behaves as Proposition 3 says.** For `c_β` ≤ 0.66 the
  simulated bias matches `β/J` (`|z|` ≤ 1.0) and the general `V̂`'s coverage
  is within 1.0 point of `P(|Z + c_β| ≤ 1.96)`. For `c_β` ≥ 1.6 the first-order
  bias is too small (`z` from 3.8 up), as in `tc_approx.jl`.
- **Power checks.** The shortcut moment has `E g(ρ₀)` from −14 to +710
  instead of 0. Where the shrinkage bias is small (λ = 0.1 and 1 at a = 1,
  λ = 0.1 at a = 4) it covers 0.863–0.903, against 0.948–0.954 for the
  correct moment. Where the shrinkage bias is large, its coverage is the
  higher one (0.946, 0.908, 0.592) only because its trace bias happens to
  offset the shrinkage bias.
  The projection plug-in `ûᵢ²/Mᵢᵢ` differs from `ûᵢ²/(M²)ᵢᵢ` by at most
  1.5 points of coverage (0.939 against 0.954 at a = 4, λ = 0.1), so that
  correction matters less than the moment does.
- **Over-smoothing is what fails.** Coverage is nominal for λ ≤ 1 at
  a = 1 and λ ≤ 0.1 at a = 4. As with K, the choice that keeps the
  interval valid is the one that smooths less; a criterion such as GCV,
  which targets the fit of `f`, may choose a λ that is too large.

**Proposition 4(c) (the smoother's `V̂` is consistent; proved).** Take the
`V̂` above, with `sᵢ = ûᵢ²/mᵢ`, `mᵢ = (M²)ᵢᵢ`, evaluated at the root `ρ̂`.
Assume A1 with four moments, A2, A4–A9, Proposition 4's conditions on `S`,
`tr S/n → 0`, and for the shrinkage `r = Mf`: `‖r‖² = o(n)` and
`maxᵢ|rᵢ| ≤ c`. In place of A10 assume `Σᵢ bᵢ²(Sᵢᵢ + rᵢ²) = o(n)`. Then
`V̂/V → 1` in probability.

*Proof.* Proposition 2's three steps, with these changes.
- **`mᵢ` is bounded below**: `mᵢ = Σₖ Mᵢₖ² ≥ Mᵢᵢ² = (1 − Sᵢᵢ)² ≥ (1 − s̄)²`.
- **The remainder in `sᵢ`.** At `ρ₀`, `ûᵢ = (Mε)ᵢ + rᵢ`, and
  `(Mε)ᵢ = Mᵢᵢεᵢ − ϑᵢ` with `ϑᵢ = Σ_{j≠i} Sᵢⱼεⱼ`. Since `(S²)ᵢᵢ ≤ Sᵢᵢ`,
  `Σ_{j≠i} Sᵢⱼ² ≤ Sᵢᵢ(1 − Sᵢᵢ)`, so `E ϑᵢ² ≤ σ̄²Sᵢᵢ` and
  `E ϑᵢ⁴ ≤ cSᵢᵢ²`. Then `sᵢ = εᵢ² + νᵢ` with
  `νᵢ = εᵢ²(Mᵢᵢ²/mᵢ − 1) + (−2Mᵢᵢεᵢϑᵢ + ϑᵢ² + 2rᵢ(Mε)ᵢ + rᵢ²)/mᵢ`, and
  `|Mᵢᵢ²/mᵢ − 1| ≤ Sᵢᵢ/(1 − s̄)²`. So `E νᵢ² ≤ c(Sᵢᵢ + rᵢ²)`, using
  `|rᵢ| ≤ c`. Hence `E‖ν‖² ≤ c(tr S + ‖r‖²) = o(n)` and
  `Σᵢ (E νᵢ²)^{1/2} ≤ c(√(n tr S) + √n‖r‖) = o(n)`. These are the two facts
  steps 1 and 2 used, with `tr S + ‖r‖²` in place of `K`. `Ω = Cs∘Cs` keeps a
  zero diagonal and bounded row sums, by Proposition 4's Lemma 2.
- **Step 1 (quadratic part)** goes through unchanged with this `ν`.
- **Step 2 (linear part).** Now `b̂ = b_S + ζ` with `b_S = (A + A′)Sf =
  b − b_r`, `b_r = (A + A′)r` and `ζ = Hε`. The extra mean `b_r` has
  `‖b_r‖² ≤ c‖r‖² = o(n)`, so `Σᵢ (b_r)ᵢ²sᵢ = O_p(‖r‖²)` (`E sᵢ ≤ c`) and the cross
  term with `b` is `O_p(√n · ‖r‖) = o_p(n)`. `Σ Var ζᵢ = tr(HΣH′) ≤
  c‖S‖_F² ≤ c tr S`, and the noise term's mean is at most `c‖H‖_F²`, so both
  are `O_p(tr S)`. In `Σ bᵢ²νᵢ`, the zero-diagonal quadratic form
  `−2Σ bᵢ²Mᵢᵢεᵢϑᵢ/mᵢ` has variance at most `cΣᵢ bᵢ⁴Sᵢᵢ = o(n²)`. The
  linear form `2Σ bᵢ²rᵢ(Mε)ᵢ/mᵢ` has variance at most `cΣ bᵢ⁴rᵢ² = o(n²)`
  (A6). The rest has absolute mean at most `cΣ bᵢ²(Sᵢᵢ + rᵢ²) = o(n)`.
- **Step 3 (`ρ̂` for `ρ₀`)** is unchanged: `û(ρ̂) = û − tMWy` and
  `b̂(ρ̂) = b̂ − tHWy` with `‖M‖_op, ‖H‖_op ≤ c`, and `Σ ûᵢ⁴ = O_p(n)` because
  `|rᵢ| ≤ c`. ∎

The proof hides two opposite `O(‖r‖²)` effects. The shrinkage in `ûᵢ` adds
`(2rᵢ(Mε)ᵢ + rᵢ²)/mᵢ` to `sᵢ`, which raises `V̂`. `b̂` estimates the shrunk
signal `b_S`, not `b`, which lowers the linear part by
`ϖ_b = Σᵢ ((b_S)ᵢ² − bᵢ²)σᵢ²`. Over-smoothing therefore biases `V̂` too, not only
`ρ̂`. The condition `‖r‖² = o(n)` is separate from the Corollary's
`β = o(√n)`: `β` is an indefinite quadratic form in `r` (Proposition 3),
so neither condition implies the other.

**Numerical check (`tc_smoother_vhat.jl`).** Same design as
`tc_smoother.jl`, at `ρ₀`, R = 500. Under normal errors the mean gap between
`V̂` with the feasible `s` and with `r` removed from `s` is exact, and so is
`ϖ_b`:

| a | λ | ‖r‖²/n | `V̂/V` feasible | `r` removed | 1 + ϖ_b/V | gap: simulated | exact | first order with `b` |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.001 | 0.0000 | 1.008 | 1.008 | 1.000 | 0.0000 | 0.0000 | 0.0000 |
| 1 | 10 | 0.0042 | 0.993 | 0.988 | 0.984 | 0.0053 | 0.0046 | 0.0043 |
| 1 | 100 | 0.052 | 0.818 | 0.778 | 0.778 | 0.0406 | 0.0396 | 0.0605 |
| 4 | 1 | 0.0016 | 1.000 | 0.998 | 0.994 | 0.0022 | 0.0018 | 0.0016 |
| 4 | 10 | 0.068 | 0.927 | 0.849 | 0.849 | 0.0779 | 0.0752 | 0.0883 |
| 4 | 100 | 0.83 | 0.550 | 0.228 | 0.229 | 0.322 | 0.321 | 1.471 |

(All 10 cells are in `tc_smoother_vhat_output.txt`.)

- **The exact gap matches the simulation** in all 10 cells, with `|z|` ≤ 2.2.
  Two cells have `z` = 2.1 and 2.2, both where the gap is largest relative
  to its SE.
- **`ϖ_b` accounts for the r-removed mean** to within 0.004 where `r`
  matters; the 0.000–0.008 left at small λ is HC2's own bias. So the two
  effects explain `V̂`'s bias, and the shrunk signal is the larger one.
- **Power check.** The first-order shift with `b` in place of `b_S` misses
  by 50% at a = 1, λ = 100 (0.0605 against 0.0396) and by a factor of 4.6
  at a = 4, λ = 100 (1.47 against 0.32).
- **Where `‖r‖²/n` ≤ 0.002,** `V̂/V` is 1.000–1.008, within the projection's
  HC2 range; that is λ ≤ 1 for both amplitudes. In this design `β` binds
  first: at a = 4, λ = 1, `V̂` is unbiased but coverage is 0.663
  (`tc_smoother.jl`), because `c_β` = 1.6.

**Choosing λ (measured; no theory).** Propositions 3 and 4 say when an
interval is valid, not how to pick λ. Two ways were tried in
`tc_lambda.jl`: GCV, and a plug-in estimate of `c_β` (same design as
`tc_smoother.jl`, λ on a half-decade grid from 10⁻³ to 10², R = 500).
- GCV is `n‖M_λy₀p‖²/(n − tr S_λ)²`, where `y₀p` comes from a pilot fit at
  λ = 10⁻³.
- The plug-in is `ĉ_β(λ) = (f̃′A_λf̃ − ŝ′diag(S_pA_λS_p))/√V̂_λ`, with
  `f̃ = S_py₀p` from the same pilot.

| a | λ | tr S | c_β | ĉ_β: mean | ĉ_β: sd | sd ρ̂ | RMSE ρ̂ | coverage | GCV picks (of 500) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.001 | 222 | 0.003 | 0.001 | 0.03 | 0.119 | 0.119 | 0.960 | 0 |
| 1 | 0.1 | 131 | 0.014 | 0.068 | 0.84 | 0.075 | 0.075 | 0.944 | 4 |
| 1 | 1 | 62 | 0.096 | 0.246 | 1.53 | 0.059 | 0.059 | 0.944 | 46 |
| 1 | 3.16 | 41 | 0.261 | 0.446 | 1.77 | 0.054 | **0.057** | 0.944 | 82 |
| 1 | 10 | 27 | 0.659 | 0.864 | 2.02 | 0.049 | 0.062 | 0.900 | 275 |
| 1 | 31.6 | 18 | 1.331 | 1.597 | 2.35 | 0.044 | 0.080 | 0.720 | 68 |
| 4 | 0.001 | 222 | 0.031 | 0.003 | 0.03 | 0.109 | 0.110 | 0.970 | 0 |
| 4 | 0.1 | 131 | 0.232 | 0.243 | 0.87 | 0.068 | 0.071 | 0.946 | 4 |
| 4 | 0.316 | 93 | 0.598 | 0.645 | 1.34 | 0.056 | **0.068** | 0.908 | 27 |
| 4 | 1 | 62 | 1.594 | 1.677 | 1.93 | 0.045 | 0.090 | 0.648 | 167 |
| 4 | 3.16 | 41 | 4.139 | 4.261 | 2.91 | 0.034 | 0.156 | 0.028 | 302 |

With GCV's own choice, coverage is **0.888** (a = 1) and **0.320**
(a = 4). (All 22 rows are in `tc_lambda_output.txt`.)

- **GCV over-smooths for inference.** It picks λ = 3–10 at a = 1 and
  λ = 1–3 at a = 4. Those values give a good fit of `f`, but `c_β` is 0.3–4
  there. Under-coverage is mild for a weak surface and severe for a strong
  one. GCV must not be the default λ of a smoothed TC-CFE.
- **The RMSE-best λ is already too large for an interval.** RMSE is
  smallest where `c_β` ≈ 0.26 (a = 1) and 0.6 (a = 4), and coverage there is
  0.944 and 0.908. This is the usual undersmoothing result: a valid interval
  needs `c_β` → 0, so λ must be below the RMSE-optimal one. The price is
  precision. `sd(ρ̂)` doubles from λ = 1 to λ = 0.001.
- **`c_β` cannot be estimated well enough to pick λ.** While `c_β` ≤ 4, `ĉ_β`'s
  bias is at most 0.2, small beside its sd (0.645 against 0.598, 4.26
  against 4.14). Its sd,
  however, is 0.8–2.9 in the range that matters, because `f̃′A_λf̃` carries
  noise of the same order as `√V`. So it can flag a large bias (`c_β` ≳ 4) but
  cannot tell `c_β` = 0.3 from 0. Beyond `c_β` ≈ 4 it overshoots (30.7 against
  14.8). The cause is not checked; a likely one is the pilot's own error
  in `f̃` once `A_λ` is far from `A_p`.
- **What this leaves.** The largest λ with coverage ≥ 0.94 is about 1/3
  of GCV's modal choice at a = 1 (3.16 against 10) and 1/30 at a = 4 (0.1
  against 3.16). So the factor depends on the signal, and two designs do
  not justify a rule. An honest
  default is to undersmooth: take λ at the small end of the range where
  `V̂` is still stable, and report `sd(ρ̂)` across λ as a sensitivity
  check. The same holds for K with a projection (`tc_approx.jl`).
- **Removing the bias from the moment removes the gain too** (`tc_rbc.jl`).
  With the projection as pilot, `C_λ = A_λ − P_BA_λP_B + M₀D₀M₀`, with `D₀`
  chosen so that `diag C_λ = 0`, has `f′C_λf = 0` for every `f` in span(B)
  and every λ, and `C_0` is the projection moment. So λ can be chosen by
  `V̂/g′²` alone, and coverage holds: 0.952 and 0.956 at the chosen λ, and
  0.94–0.97 in every cell, with an exact `|c|` ≤ 0.044 although `f` is not
  in span(B). But the sd is 0.110–0.138 at every λ, against 0.127 and
  0.114 for the projection. The best member gains 3–4% over the projection
  (0.122 against 0.127 at a = 1, 0.110 against 0.114 at a = 4). The
  smoother's own sd falls to 0.058 and 0.044 at λ = 1. Power check: the
  same rule on the plain smoother picks λ = 100 in all 500 draws and
  covers 0.418 and 0.000. So among moments that are unbiased for every `f`
  in span(B), smoothing gains almost nothing here. The smoother's
  efficiency is bought with its bias. A λ with a coverage guarantee and a
  real gain therefore needs a restriction on `f` beyond `f ∈ span(B)`, such
  as a bound on `θ′Ωθ`. This is the usual finding that an adaptive interval
  cannot be honest without a smoothness bound.
- **A bias-aware interval under a roughness bound** (`tc_honest.jl`;
  Proposition 7 below proves its coverage). Over the class
  `F(ℛ) = {f = Bψ : ψ′Πψ ≤ ℛ²}`, with `Π` the penalty, the smoother's bias
  `β(λ) = f′A_λf` is at most `b̄ = ℛ√(v′Π⁺v) + ℛ²χ̄` (Lemma 4 below). Here
  `v = B′M_λWf`, and `χ̄` bounds the quadratic part. `v` is plugged in as
  `T P_B y₀(ρ̂₀)`, with `T = B′M_λW` and `ρ̂₀` the projection's root, and
  debiased by `tr(Π⁺TP_BΣ̂P_BT′)`. The interval is
  `ρ̂ ± cv(b̄/√V̂)·√V̂/|g′(ρ̂)|`, with `cv(t)` the 0.95 quantile of `|N(t, 1)|`,
  and λ̂ minimises its length. On tc_lambda's design (R = 500; `ℛ*` is the
  roughness `√(ψ*′Πψ*)` of the least-squares fit `Bψ*` of `f`; the script
  writes `Ω`, `θ` and `M` for `Π`, `ψ` and `ℛ`):
  - **The bound holds** at every λ > 0.001. At λ ≤ 0.001 it is 0, and the
    small `c` (0.003–0.031) comes from the part of `f` outside span(B).
    The linear term is 94–99% of `b̄`.
  - **The plug-in** averages 0.96–0.99 of the oracle `√(v′Π⁺v)` when
    debiased (raw: 1.06–1.26). Evaluated at each λ's own `ρ̂` instead of
    `ρ̂₀`, it fell to 0.39 at a = 4, λ = 100, and coverage to 0.006.
  - **With `ℛ = ℛ*`, coverage is 0.950–0.996 at every λ.** At λ̂ it is
    0.954 (a = 1) and 0.964 (a = 4), with a half-length of 0.117 and 0.152
    against the projection's 0.250 and 0.227: 53% and 33% shorter.
  - **Over-stating `ℛ` costs length, not coverage:** at `2ℛ*`, 0.974 and
    0.982 with half-lengths 0.134 and 0.185; at `4ℛ*`, 0.982 and 0.970 with
    0.162 and 0.210, still shorter than the projection.
  - **Power checks:** with `ℛ = 0`, the rule picks λ = 100 every time and
    covers 0.418 and 0.000; with `ℛ = ℛ*/2`, it covers 0.908 and 0.902.
  So the guarantee holds over `F(ℛ)` for the `ℛ` given, and the gain is
  real. `ℛ` is the user's assumption: it cannot be estimated without losing
  the guarantee, which is the price of honesty.

**Lemma 4 (the smoother's bias over a roughness class; proved).** Let
`S_λ = B(B′B + λΠ)⁻¹B′`, with `Π` symmetric positive semi-definite and
`B′B + λΠ` invertible; `M_λ = I − S_λ`; and `A_λ = M_λW + M_λD_λM_λ` as in
Proposition 4. Let `f = Bψ`, and split `ψ = ψ₀ + ψ₁`, with `ψ₀` the
orthogonal projection of `ψ` on `null(Π)` and `ψ₁ ∈ range(Π)`; write
`fₖ = Bψₖ`. Then:

(a) `M_λf₀ = 0`, so `β(λ) = f′A_λf = f₁′M_λWf + f₁′M_λD_λM_λf₁`.

(b) With `v = B′M_λWf`, `v ∈ range(Π)` and
`|f₁′M_λWf| = |ψ₁′v| ≤ √(ψ′Πψ) · √(v′Π⁺v)`. For a fixed `v`, equality holds
at `ψ₁ ∝ Π⁺v`.

(c) With `Q_λ = (M_λB)′D_λ(M_λB)` and `χ̄_λ` the largest `|eigenvalue|` of
`Π^{+1/2}Q_λΠ^{+1/2}`, `|f₁′M_λD_λM_λf₁| ≤ χ̄_λ ψ′Πψ`.

So for `f ∈ F(ℛ) = {Bψ : ψ′Πψ ≤ ℛ²}`,
`|β(λ)| ≤ b̄(λ) = ℛ√(v′Π⁺v) + ℛ²χ̄_λ`.

*Proof.* (a) `Πψ₀ = 0`, so `(B′B + λΠ)ψ₀ = B′Bψ₀`, and
`S_λf₀ = B(B′B + λΠ)⁻¹B′Bψ₀ = Bψ₀ = f₀`. `M_λ` is symmetric, so
`f′M_λ = f₁′M_λ`, and `M_λD_λM_λf = M_λD_λM_λf₁`.
(b) For any `ψ̃₀ ∈ null(Π)`, `ψ̃₀′v = (M_λBψ̃₀)′Wf = 0` by (a). So
`v ⊥ null(Π)`, that is `v ∈ range(Π) = range(Π^{1/2})`. As `ψ₁` is in the
same range, `ψ₁′v = (Π^{1/2}ψ₁)′(Π^{+1/2}v)`, and Cauchy–Schwarz gives the
bound, with `ψ₁′Πψ₁ = ψ′Πψ`. Equality holds when `Π^{1/2}ψ₁ ∝ Π^{+1/2}v`.
(c) `Q_λψ₀ = 0` by (a). With `z = Π^{1/2}ψ₁`, `ψ₁ = Π^{+1/2}z` and
`‖z‖² = ψ′Πψ`, so `ψ₁′Q_λψ₁ = z′Π^{+1/2}Q_λΠ^{+1/2}z` and `|ψ₁′Q_λψ₁| ≤ χ̄_λ‖z‖²`. ∎

**`b̄` is a bound for each `f`, not the worst case over `F(ℛ)`.** `v`
depends on `f`, including on `f₀`, whose size the class leaves free. The
linear term grows with `‖f₀‖`, so `sup over F(ℛ) of |β|` is infinite in
general. The bound depends on `f` only through `v`, which the data
estimate. At λ = 0, `M₀B = 0`, so `v = 0`, `Q₀ = 0` and `b̄ = 0`.

**Proposition 7 (a bias-aware interval for the smoother; proved, given
Propositions 3, 4 and 4(c), Proposition 2's proof and the Corollary).** Fix
a level `α`, a finite grid `𝒢` of values `λ ≥ 0` that contains 0 (the
projection), and a roughness bound `ℛ`. For `λ ∈ 𝒢`, let

    I_λ = ρ̂_λ ± cv(t̂_λ) √V̂_λ / |g′_λ(ρ̂_λ)|,    t̂_λ = (ℛ q̂_λ^{1/2} + ℛ²χ̄_λ) / √V̂_λ,

where `ρ̂_λ`, `V̂_λ` and `g′_λ` are those of `A_λ` (Proposition 4, the sign
rule), and `cv(t)` is the `1 − α` quantile of `|N(t, 1)|`. Here
`v̂ = T_λP_By₀(ρ̂₀)`, `T_λ = B′M_λW`, `ρ̂₀` is the projection's root, and
`Υ_λ = Π^{+1/2}T_λP_B`. `q̂_λ` is either the raw `v̂′Π⁺v̂`, or the debiased
`max(v̂′Π⁺v̂ − Σᵢ ŝ₀ᵢ‖Υ_λeᵢ‖², 0)`, with `ŝ₀` the projection's HC2 plug-in at
`ρ̂₀`. Assume, along a sequence `f = f_n ∈ F(ℛ)`:
- (i) the conditions of the Corollary and Proposition 2 for the projection
  (A4 holds, since `f ∈ span(B)`);
- (ii) for each `λ ∈ 𝒢`, the conditions of Proposition 4(c), and those of
  the Corollary for `A_λ` with `J_λ = −E g′_λ(ρ₀)` (Proposition 3);
- (iii) `t̄_λ = b̄(λ)/√V_λ = O(1)` for each `λ`;
- (iv) `ℛ‖Υ_λ‖_op/√V_λ → 0` and `ℛ‖Υ_λ‖_F/√V_λ = O(1)`; for the debiased
  `q̂_λ`, also `ℛ‖Υ_λ‖_op √K/√V_λ → 0`.

Then:
- (a) for each `λ ∈ 𝒢`, with either `q̂_λ`, `liminf P(ρ₀ ∈ I_λ) ≥ 1 − α`;
- (b) let `ℓ_λ = cv(t̄_λ)√V_λ/J_λ`, and `λ̂` minimise the half-length of
  `I_λ` over `𝒢`. If, for some `η > 0` and all large `n`, the minimiser
  `λ*_n` of `ℓ` is unique with `ℓ_λ ≥ (1 + η)ℓ_{λ*_n}` for every
  `λ ≠ λ*_n`, then with the debiased `q̂`, `P(λ̂ = λ*_n) → 1` and
  `liminf P(ρ₀ ∈ I_λ̂) ≥ 1 − α`;
- (c) without that separation, the intervals at level `α/|𝒢|` give
  `liminf P(ρ₀ ∈ I_λ̂) ≥ 1 − α` for any choice `λ̂`, data-driven or not;
- (d) if (i)–(iv) hold uniformly over `F(ℛ)` (no constant or rate in them
  depends on `f`), then (a) and (c) hold with the infimum over
  `f ∈ F(ℛ)` inside the `liminf`, and so does (b) if its separation is
  uniform too.

*Proof.* Write `Z` for a standard normal variable.
1. **The critical value.** `cv` is defined by
   `Φ(cv − t) − Φ(−cv − t) = 1 − α`. Implicit differentiation gives
   `cv′(t) = (φ(cv − t) − φ(cv + t))/(φ(cv − t) + φ(cv + t)) ∈ [0, 1)` for
   `t ≥ 0`, so `cv` is increasing and 1-Lipschitz. For a fixed `c₀ > 0`,
   `d/dc P(|Z + c| ≤ c₀) = φ(c₀ + c) − φ(c₀ − c) ≤ 0` for `c ≥ 0`, so
   `P(|Z + c| ≤ c₀)` falls as `|c|` grows.
2. **The plug-in (fixed λ; drop the subscript).** Since `f ∈ span(B)`,
   `P_Bf = f` and `Π^{+1/2}v = Υf`, so `q := v′Π⁺v = ‖Υf‖²`. Let
   `t₀ = ρ̂₀ − ρ₀ = O_p(n^{−1/2})` (Corollary, by (i)) and `η = f + ε`. Then
   `y₀(ρ̂₀) = η − t₀Gη`, and `Π^{+1/2}v̂ = Υf + Υε − t₀ΥGη`, with
   `‖t₀ΥGη‖ ≤ |t₀|‖Υ‖_op‖G‖_op‖η‖ = O_p(‖Υ‖_op)`, since `‖η‖ = O_p(√n)`.
   Expanding the square,

       v̂′Π⁺v̂ = q + 2f′Υ′Υε + ‖Υε‖² + R,   |R| ≤ O_p(‖Υ‖_op)(2√q + 2‖Υε‖ + O_p(‖Υ‖_op)).

   Write `a = ℛ√q/√V`, which is at most `t̄ = O(1)`; `u = ℛ‖Υ‖_op/√V → 0`;
   and `w = ℛ‖Υ‖_F/√V = O(1)`. All terms are scaled by `ℛ²/V`.
   - `2f′Υ′Υε` has mean 0 and variance at most `4σ̄²‖Υ‖_op²q`, so the scaled
     term has variance at most `4σ̄²u²a² → 0`.
   - `E‖Υε‖² = Σᵢ σᵢ²cᵢ ≤ σ̄²‖Υ‖_F²`, with `cᵢ = ‖Υeᵢ‖²`, so
     `ℛ‖Υε‖/√V = O_p(w)`, and the scaled `R` is `O_p(u)(2a + O_p(w) + O_p(u)) → 0`.

   So `ℛ²(v̂′Π⁺v̂ − q − ‖Υε‖²)/V → 0` in probability. As `‖Υε‖² ≥ 0`, the
   raw `q̂` satisfies `ℛ²(q − q̂)₊/V → 0`. For the debiased `q̂`, it
   remains to show `ℛ²(‖Υε‖² − Σᵢ ŝ₀ᵢcᵢ)/V → 0`. Split it into three parts.
   - `‖Υε‖² − Σᵢσᵢ²cᵢ = Σ_{i≠j}(Υ′Υ)ᵢⱼεᵢεⱼ + Σᵢcᵢ(εᵢ² − σᵢ²)` has second
     moment at most `2σ̄⁴‖Υ′Υ‖_F² + μ₄Σᵢcᵢ² ≤ c‖Υ‖_op²‖Υ‖_F²`, since
     `‖Υ′Υ‖_F ≤ ‖Υ‖_op‖Υ‖_F` and `Σcᵢ² ≤ maxᵢcᵢ · Σcᵢ ≤ ‖Υ‖_op²‖Υ‖_F²`. Scaled,
     it is `O_p(uw)`. The same bound holds for `Σᵢcᵢ(εᵢ² − σᵢ²)` alone.
   - At `ρ₀`, `ŝ₀ᵢ = εᵢ² + ν₀ᵢ` with `E ν₀ᵢ² ≤ c hᵢᵢ` (Proposition 2's proof,
     with four moments), so `E|Σᵢcᵢν₀ᵢ| ≤ (Σcᵢ²)^{1/2}(cK)^{1/2} ≤
     c‖Υ‖_op‖Υ‖_F√K`. Scaled, this is `O(uw√K) → 0` by (iv).
   - Moving from `ρ₀` to `ρ̂₀` changes `ûᵢ` by `−t₀(M₀Wy)ᵢ`. With
     `Mᵢᵢ ≥ 1 − h̄` (A3), the change in `Σᵢcᵢŝ₀ᵢ` is at most
     `c|t₀|(Σᵢcᵢ²ûᵢ²)^{1/2}‖M₀Wy‖ + ct₀² maxᵢcᵢ‖M₀Wy‖²`, by
     Cauchy–Schwarz. Here `ûᵢ = (M₀ε)ᵢ` at `ρ₀`, so `E ûᵢ² ≤ σ̄²` and
     `Σᵢcᵢ²ûᵢ² = O_p(Σcᵢ²)`, and `‖M₀Wy‖ = O_p(√n)` by A7 and A8. So the
     change is `O_p(‖Υ‖_op‖Υ‖_F + ‖Υ‖_op²)`. Scaled, this is
     `O_p(uw + u²) → 0`. (Until 2027-01-02 this step used
     `Σᵢ(M₀Wy)ᵢ⁴ = O_p(n)`, which A8 does not give for the fixed part
     `M₀Gf`. It is not needed.)

   The floor at 0 only moves `q̂` towards `q ≥ 0`. Since
   `|√x − √y| ≤ √|x − y|`, `ℛ(q^{1/2} − q̂^{1/2})₊/√V → 0` for the raw
   `q̂`, and `ℛ|q̂^{1/2} − q^{1/2}|/√V → 0` for the debiased one. With
   `V̂/V → 1` (Proposition 4(c)) and `t̄ = O(1)`, this gives
   `t̂ ≥ t̄ − o_p(1)` for the raw `q̂`, and `t̂ − t̄ → 0` for the debiased one.
3. **Coverage at a fixed λ.** Let `c_n = β/√V`. By Lemma 4, `|c_n| ≤ t̄_n`.
   Take any subsequence, and within it a further one along which
   `c_n → c` and `t̄_n → t̄`, so that `|c| ≤ t̄`. Along it, Proposition 3
   (with Proposition 4's `r = M_λf`) gives `J(ρ̂ − ρ₀)/√V → N(c, 1)`; its
   condition `β = O(√n)` holds because `|β| ≤ t̄_n√V` and `V = O(n)`. The
   Corollary gives `|g′(ρ̂)|/J → 1`. `ρ₀ ∈ I_λ` is the event

       |J(ρ̂ − ρ₀)/√V| ≤ cv(t̂) · √(V̂/V) · J/|g′(ρ̂)|,

   and by steps 1 and 2 the right side is at least `cv(t̄_n) − o_p(1)`. The
   limit law is continuous, so `liminf P(ρ₀ ∈ I_λ) ≥ P(|Z + c| ≤ cv(t̄))`,
   which is at least `P(|Z + t̄| ≤ cv(t̄)) = 1 − α` by step 1. Every
   subsequence has a further subsequence along which this holds, which
   proves (a).
4. **The choice of λ.** (b) With the debiased `q̂`, step 2 and
   Proposition 4(c) give `ĥ_λ/ℓ_λ → 1` for each `λ`, where `ĥ_λ` is the
   half-length of `I_λ`, since `cv(t̄_λ) ≥ z_{1−α/2} > 0`. The grid is finite
   and the separation is `η > 0`, so `P(λ̂ = λ*_n) → 1`. Then
   `P(ρ₀ ∈ I_λ̂) ≥ P(ρ₀ ∈ I_{λ*_n}) − P(λ̂ ≠ λ*_n)`. Along any subsequence
   on which `λ*_n` is constant, (a) applies, and the grid is finite.
   (c) `P(ρ₀ ∉ I_λ̂) ≤ Σ_{λ∈𝒢} P(ρ₀ ∉ I_λ^{(α/|𝒢|)})`, and each term has
   `limsup ≤ α/|𝒢|` by (a).
   (d) If the uniform statement failed, there would be `ε₀ > 0` and
   `f_n ∈ F(ℛ)` with `P_{f_n}(ρ₀ ∈ I) < 1 − α − ε₀` infinitely often. Along
   that sequence (i)–(iv) hold by assumption, so (a)–(c) contradict it. ∎

**What is new against Proposition 3.** Proposition 3's interval is valid
only if `c_β → 0`. Here `c_β` may stay away from zero. The price is
`cv(t̄) > z_{1−α/2}` and the assumption `ℛ`. At λ = 0, `b̄ = 0` and `I_0`
is the projection's Wald interval, so the rule never does worse than
choosing the projection, up to the noise in the choice. That holds only
under A4: when `f ∉ span(B)`, the projection is biased too (Lemma 5).

**The raw plug-in needs fewer conditions** than the debiased one: (a) and
(c) hold with it under (iv)'s first two conditions alone, because its
upward bias `‖Υε‖²` makes it conservative. Only (b) needs the debiased one.

**The conditions in `tc_honest.jl`** (`ℛ = ℛ*`, n = 900, K = 226, printed
for each λ):
- `ℛ‖Υ‖_op/√V` is at most 0.25 (a = 1) and 0.46 (a = 4);
- `ℛ‖Υ‖_F/√V` is at most 0.94 and 1.74;
- the debiased condition `ℛ‖Υ‖_op√K/√V` is at most 0.57 and 2.18 for
  λ ≤ 1, where λ̂ falls, and reaches 3.7 and 7.0 at λ = 100.

Yet the debiased plug-in averages 0.96–0.98 of the oracle at λ = 100. So
(iv)'s third condition is sufficient but loose: the Cauchy–Schwarz step for
`Σcᵢν₀ᵢ` gives away the sign structure of `ν₀`.

**What is not covered.**
- **`f ∉ span(B)`.** A remainder `f − P_Bf` adds to `β` a part that `b̄`
  does not bound, and it moves `v̂`. Lemma 5 and Proposition 7′ (below)
  cover it, by putting the class on a finer reference basis. In `tc_honest.jl`, `c` at λ ≤ 0.001 (where `b̄ ≈ 0`) is 0.003–0.031.
- **The separation in (b)** fails near ties. In `tc_honest.jl`, λ̂ spreads
  over 4–5 grid values, most of them on two or three (198, 258 and 39 of
  500 draws at λ = 1, 3.16 and 10, a = 1). So (b) does not literally apply at n = 900,
  but the selected interval still covered 0.954 and 0.964 without the
  Bonferroni step of (c). With 12 grid values, (c) would raise `z` from
  1.96 to 2.86: 46% longer where `b̄ = 0`, and less where `b̄` dominates.
- **Choosing `ℛ`** is the user's assumption. It cannot be estimated without
  losing the guarantee ("Choosing ℛ", next).

The construction is that of the bias-aware ("honest") intervals of the
nonparametric-regression literature. This note has not read those papers;
the argument above does not rely on them.

**Choosing ℛ (measured, with one remark proved).** Proposition 7 needs `ℛ`
to bound the roughness `ψ′Πψ` of `f` from above. The data cannot supply
such a bound, so `ℛ` has to be an assumption. What follows says why, and
how to state the assumption so that it costs little (`tc_rchoice.jl`, on
tc_honest's design, R = 500).

*Remark (the data cannot certify an upper bound; proved).* Let
`g = Bψ_g` with `g′Σ⁻¹g ≤ δ²`. Under normal errors, `y` has the law
`N((I − ρ₀W)⁻¹(f + g), (I − ρ₀W)⁻¹Σ(I − ρ₀W)⁻′)`, so the Kullback–Leibler
divergence between the laws under `f` and `f + g` is `g′Σ⁻¹g/2 ≤ δ²/2`, and by
Pinsker's inequality their total variation distance is at most `δ/2`. So any
statistic `ℛ̂` has `|P_f(ℛ̂ ≥ x) − P_{f+g}(ℛ̂ ≥ x)| ≤ δ/2` for every `x`. If
`ℛ̂` is a valid upper bound, with `P_h(ℛ̂ ≥ ℛ(h)) ≥ 1 − α` for every `h`, then
under `f` it must also exceed `ℛ(f + g)` with probability at least
`1 − α − δ/2`, for every such `g`. The largest `ψ_g′Πψ_g` under the
constraint is `δ²ν_Σ`, with `ν_Σ` the largest eigenvalue of `Π` against
`B′Σ⁻¹B`. In tc_rchoice's design, with `δ = 0.2` (total variation at most
0.1), that roughness is 5.39: 3.4ℛ* at a = 1 and 0.84ℛ* at a = 4. With the
sign of `g` chosen so that `ψ_f′Πψ_g ≥ 0`,
`ℛ(f + g) ≥ √(ℛ(f)² + ℛ(g)²)`. So when `f` has roughness `ℛ*`, a valid
data-based bound must exceed `√(ℛ*² + 5.39²)` with probability at least
0.85: that is 5.62 = 3.5ℛ* at a = 1, and 8.36 = 1.31ℛ* at a = 4. `ν_Σ` grows as the knots get finer, so
the gap grows with K. ∎

The remark is about certifying `ℛ`. It does not say that a perturbation
of that size destroys coverage: by the same total-variation bound, it
changes any coverage probability by at most `δ/2`.

**What the data can do, measured:**
- **The debiased estimate is useless.** `ℛ̂² = ψ̂′Πψ̂ − tr(noise)`, from
  the projection's coefficients at `ρ̂₀`, has an sd of 666ℛ*² (a = 1) and
  42ℛ*² (a = 4), and is ≤ 0 in 55% and 53% of draws. The noise term is
  the projection noise seen through `Π`, summed over 226 coefficients, and
  it dwarfs the signal.
- **Shrunk coefficients are biased, and still noisy.** From a pilot at
  λ = 1, `ℛ̂²` averages 1.39ℛ*² (sd 3.5) and 0.89ℛ*² (sd 0.46). At λ = 0.1,
  it averages 4.07ℛ*² (sd 39) and 1.09ℛ*² (sd 2.5).
- **The lower bound is uninformative.** `ℛ_L² = ℛ̂² − 1.645·se` is at most
  `ℛ*²` in 99% of draws, as it should be, but it is positive in only 1%.
- **Plug-in rules under-cover.** With λ̂ chosen as in Proposition 7, the
  coverage is:

  | ℛ from the data | coverage, a = 1 | coverage, a = 4 |
  |---|---|---|
  | `ℛ̂`, from the projection | 0.662 | 0.448 |
  | `2ℛ̂`, from the projection | 0.660 | 0.450 |
  | `ℛ̂`, pilot λ = 0.1 | 0.714 | 0.626 |
  | `ℛ̂`, pilot λ = 1 | 0.774 | 0.912 |
  | `2ℛ̂`, pilot λ = 1 | 0.772 | 0.952 |
  | `ℛ_L` | 0.424 | 0.006 |

  The projection's `ℛ̂` averages 9.4ℛ* at a = 1 and still under-covers. It
  is ≤ 0 (so `ℛ = 0`) in half the draws, and it is small exactly in the
  draws where a small bound hurts. Only `2ℛ̂` from the heavy pilot at
  a = 4 reaches 0.95, and the same rule gives 0.772 at a = 1.

**What a user can do:**
1. **State `ℛ` through a reference surface.** Choose a surface `f_ref`, in
   the same coordinates, that is at least as rough as `f` is believed to be.
   Set `ℛ = √(ψ_ref′Πψ_ref)` with `ψ_ref = B \ f_ref`. For a tensor hat
   basis with knot spacing `h` and a second-difference penalty,
   `ψ′Πψ ≈ h²∫(f_uu² + f_vv²)`: in tc_rchoice's design,
   `ℛ* = 1.10 · h√∫(f_uu² + f_vv²)` at both amplitudes. So a bound on the
   mean squared curvature over the study area is the same statement.
   (`f_ref` need not be in span(B); the least-squares fit is what enters.)
2. **Err on the large side.** The loss is asymmetric. λ = 0 is always in
   the grid with `b̄ = 0`, so a large `ℛ` sends λ̂ towards the projection
   and costs at most the gain. A small `ℛ` costs coverage. Measured at λ̂
   (projection half-lengths 0.250 at a = 1, 0.227 at a = 4):

   | ℛ/ℛ* | 0.25 | 0.5 | 0.75 | 1 | 2 | 4 | 8 | 16 |
   |---|---|---|---|---|---|---|---|---|
   | coverage, a = 1 | 0.734 | 0.908 | 0.936 | 0.954 | 0.974 | 0.982 | 0.978 | 0.970 |
   | half-length, a = 1 | 0.099 | 0.107 | 0.113 | 0.117 | 0.134 | 0.162 | 0.200 | 0.230 |
   | coverage, a = 4 | 0.648 | 0.902 | 0.950 | 0.964 | 0.982 | 0.970 | 0.972 | 0.968 |
   | half-length, a = 4 | 0.106 | 0.125 | 0.140 | 0.152 | 0.185 | 0.210 | 0.220 | 0.226 |

   With `ℛ` over-stated fourfold, the interval is still 35% shorter than
   the projection's at a = 1, and 7% shorter at a = 4. At 16-fold it is no
   longer than the projection's.
3. **Report the result across `ℛ`.** Give the interval on a grid of `ℛ`,
   and for each conclusion the largest `ℛ` at which it still holds (its
   breakdown value). In tc_rchoice's design, the projection's interval
   excludes ρ = 0.2 in 36% (a = 1) and 43% (a = 4) of draws. The bias-aware
   interval excludes it for every `ℛ` up to 64ℛ* in 29% and 39% of draws.
   Its breakdown value lies between ℛ* and 64ℛ* in another 64% and 45%,
   and below ℛ* in 7% and 16%. So a reader can see which conclusions need
   a small `ℛ`.
4. **Do not estimate `ℛ` from the data.** The remark shows that a valid
   data bound must be loose. The table above shows that plug-in rules,
   including doubled ones, under-cover.

**Lemma 5 (the bias over a class on a finer reference basis; proved).**
Lemma 4 needs `f ∈ span(B)`. Let `B̃` (n × K̃) be a second, finer basis
with a penalty `Π̃`, used only to state the class
`F̃(ℛ̃) = {B̃ψ̃ : ψ̃′Π̃ψ̃ ≤ ℛ̃²}`. The estimator still uses `B`. Assume

- (R) `B̃ · null(Π̃) ⊂ B · null(Π)`.

For tensor hat bases on the same box with second-difference penalties,
both sides are the bilinear surfaces (and `x`, if it is a column of both),
so (R) holds. Split `ψ̃ = ψ̃₀ + ψ̃₁` as in Lemma 4, and write `fₖ = B̃ψ̃ₖ`,
`f_B = P_Bf` and `M = I − P_B`. Let `C = EM` be Jin & Lee's matrix at any
`ϱ`, with `E = G(ϱ)′ − Δ(ϱ)` (Proposition 1). Then, for `f = B̃ψ̃`:

(a) `M_λf₀ = 0` for every `λ ≥ 0` (with `M₀ = M`), so `Mf = MB̃ψ̃₁`.

(b) The smoother: `β(λ) = f′A_λf = ψ̃₁′ṽ_λ + ψ̃₁′Q̃_λψ̃₁`, with
`ṽ_λ = (M_λB̃)′Wf_B` and `Q̃_λ = (M_λB̃)′W(MB̃) + (M_λB̃)′D_λ(M_λB̃)`.

(c) REsd: `β_R = f′Cf = ψ̃₁′ṽ_R + ψ̃₁′Q̃_Rψ̃₁`, with `ṽ_R = (MB̃)′E′f_B`
and `Q̃_R = (MB̃)′E(MB̃)`.

(d) In both cases `ṽ ∈ range(Π̃)`, and `Q̃ψ̃₀ = 0 = ψ̃₀′Q̃`. So
`|β| ≤ b̃ = ℛ̃√(ṽ′Π̃⁺ṽ) + ℛ̃²χ̃` for `f ∈ F̃(ℛ̃)`, with `χ̃` the largest
`|eigenvalue|` of `Π̃^{+1/2} sym(Q̃) Π̃^{+1/2}`, and `sym(Y) = (Y + Y′)/2`.

(e) With `B̃ = B` and `Π̃ = Π`, (b) is Lemma 4 and (c) gives `b̃ = 0`. At
`λ = 0`, (b) is Proposition 3's split.

*Proof.* (a) By (R), `f₀ = Bφ₀` with `Πφ₀ = 0`, so Lemma 4(a) gives
`M_λf₀ = 0`; at `λ = 0` this is `Mf₀ = 0`.
(b) Lemma 4(a)'s argument uses only `M_λf₀ = 0`, so
`β = f₁′M_λWf + f₁′M_λD_λM_λf₁`. Write `Wf = Wf_B + WMf`, and use (a)
for `Mf = MB̃ψ̃₁`.
(c) `Cf_B = 0`, since `Mf_B = 0`. So `f′Cf = (f_B + Mf)′EMf`, and (a)
gives `Mf = MB̃ψ̃₁`.
(d) For `ψ̃₀ ∈ null(Π̃)`: `ψ̃₀′ṽ_λ = (M_λf₀)′Wf_B = 0`, and
`ψ̃₀′ṽ_R = (Mf₀)′E′f_B = 0`. Each `Q̃` has `M_λB̃` or `MB̃` as its left
and its right factor, and these vanish on `ψ̃₀` by (a). The rest is
Lemma 4(b) and (c), with `ψ′Qψ = ψ′sym(Q)ψ`.
(e) `MB = 0`, so the `W` term of `Q̃_λ` vanishes, `f_B = f` and
`ṽ_λ = v`; `ṽ_R` and `Q̃_R` vanish. At `λ = 0`,
`β = r′Wf_B + r′(W + D)r` with `r = Mf`, and `r′Wf_B = r′MWP_Bf = r′r_W`. ∎

`b̃` depends on `f` only through `f_B`, which `P_By₀(ρ₀)` estimates
without bias, because `P_Br = 0`. The plug-in and its debiasing are those
of Proposition 7, with `T̃_λ = (M_λB̃)′W` or `T̃_R = (MB̃)′E′`, and
`Υ̃ = Π̃^{+1/2}T̃P_B`. **The class does not depend on the reference grid in
the limit.** With the penalty scaled by the knot spacing,
`ψ̃′Π̃ψ̃ ≈ h̃²∫(f_uu² + f_vv²)` (as in "Choosing ℛ"), so as `B̃` is refined,
`F̃` tends to a bound on the curvature integral. For the same reason `ℛ̃`
is stated by interpolating a reference surface at the knots of `B̃`, not
by least squares, which is not defined once `K̃ > n`.

**Proposition 7′ (the bias-aware interval when `f ∉ span(B)`; proved,
given Proposition 7's inputs and, for REsd, Proposition 1′).** Proposition 7(a)–(d)
hold for `f ∈ F̃(ℛ̃)` in place of `F(ℛ)`, with `b̃` in place of `b̄`, at every
`λ ∈ 𝒢`, including `λ = 0`, which now has `b̃ > 0`. The changes to its
assumptions are:
- (i) A4 is replaced by Proposition 3, for the projection with
  `c_β = O(1)`;
- (iv) is read with `Υ̃`;
- (v) is new: `ℛ̃‖Υ̃‖_op‖Mf‖/√V → 0`.

The grid may also hold REsd in place of the exact-diagonal projection, with
`b̃` from Lemma 5(c) at `ϱ = ρ̃`, as `root_rho` forms it. For that candidate,
assume Proposition 1′'s conditions and

- (vi) `r̄ = ℛ̃‖MB̃Π̃^{+1/2}‖_op = o(√V*)`.

`r̄` is the largest remainder `‖Mf‖` over `F̃(ℛ̃)`, because
`Mf = (MB̃Π̃^{+1/2})(Π̃^{1/2}ψ̃₁)` and `‖Π̃^{1/2}ψ̃₁‖ ≤ ℛ̃`. So (vi) gives
Proposition 1′'s (w) uniformly over the class. Unlike (v), `r̄` does not
depend on `f` and can be computed.

*Proof.* Proposition 7's proof uses `f ∈ span(B)` only in step 2, for
`Π^{+1/2}v = Υf`, and through A4 for `t₀ = O_p(n^{−1/2})`.
- Since `P_Bf = f_B`, `Π̃^{+1/2}ṽ = Υ̃f` for every `f`, and step 2's
  expansion is unchanged.
- Under Proposition 3 with `c_β = O(1)`,
  `J(ρ̂₀ − ρ₀)/√V → N(c_β, 1)`, so `t₀ = O_p(n^{−1/2})` still.
- The one new term is in the debiasing. At `ρ₀`, `û₀ = r + Mε`, so `ŝ₀ᵢ`
  gains `(rᵢ² + 2rᵢ(Mε)ᵢ)/Mᵢᵢ`. Its weighted sum is at most
  `c maxᵢcᵢ(‖r‖² + O_p(‖r‖))`, which is `O_p(‖Υ̃‖_op²‖r‖²)`. Scaled by
  `ℛ̃²/V`, this vanishes by (v). The term matters because it inflates
  `ŝ₀`, which deflates `q̂`. In the move from `ρ₀` to `ρ̂₀`, `r` adds at most
  `c|t₀| maxᵢcᵢ‖r‖‖MWy‖ = O_p(‖Υ̃‖_op²‖r‖)`. Scaled, this is
  `O_p((ℛ̃‖Υ̃‖_op/√V)(ℛ̃‖Υ̃‖_op‖r‖/√V))`, which vanishes by (iv) and (v).
- Step 3 uses Lemma 5 in place of Lemma 4, and Proposition 3 with
  `r = M_λf`. Steps 1 and 4 are unchanged.
- **REsd.** By Proposition 1′(a), `ρ̂` has the bias `β*/J*` of the
  infeasible root, and by 1′(c) `V̂/V* → 1`. Proposition 7's step 2 at the
  fixed `ϱ = ρ₀` gives an estimate of `b̃(ρ₀) ≥ |β*|`. The package forms
  it at `ρ̃`, and the change is `o_p(√V*)`. With
  `Y(ϱ) = (MB̃Π̃^{+1/2})′E(ϱ)′P_B`, which is `Υ̃` at `ϱ`, and
  `‖E(ρ̃) − E(ρ₀)‖_op = O_p(n^{−1/2})` (Proposition 1, step 1),
  `‖Y(ρ̃) − Y(ρ₀)‖_op ≤ (r̄/ℛ̃)·O_p(n^{−1/2})`. So, with `y_p` the
  pilot's `y₀`:
  - the raw linear part moves by at most
    `ℛ̃‖Y(ρ̃) − Y(ρ₀)‖_op‖P_By_p‖ = O_p(r̄)`;
  - the debiasing term `Σᵢ ŝᵢ‖Yeᵢ‖²` moves by at most
    `(Σᵢ ŝᵢ²)^{1/2} · 2 sup_ϱ‖Y(ϱ)‖_op · ‖Y(ρ̃) − Y(ρ₀)‖_F`, with the
    Frobenius norm at most `√K` times the operator norm. Scaled by `ℛ̃²/V*`,
    this is `O_p((ℛ̃‖Υ̃‖_op√K/√V*)·(r̄/√V*))` plus a smaller term, and it
    vanishes by (iv)'s third condition and (vi);
  - the quadratic part moves by at most
    `r̄²‖E(ρ̃) − E(ρ₀)‖_op = O_p(r̄²/√n) = o_p(√V*)`.

  Since `|√a − √b| ≤ √|a − b|`, `t̂` moves by `o_p(1)`, and steps 3 and 4
  apply. ∎

**Measured** (`tc_refbasis.jl`). The design is tc_honest's, with the
estimation basis coarsened to `k` = 4, 5, 7 or 15 knots a side. The
reference has `k̃ = 30` (`K̃ = 901 > n`). The candidates are REsd and 12
smoother λ, with R = 300. "Old" is the released rule: Lemma 4 on `B`, with
`ℛ` from the least-squares fit of `f` on `B`, and `b̄ = 0` for REsd. "New"
is Lemma 5, with `ℛ̃` from the interpolant (`ℛ̃*`, true for `f̃`, and
`‖f − f̃‖/‖f‖ ≤ 0.005`).
- **The split is exact.** (b) and (c) hold to a relative 1e-12 or better,
  at every λ, in all 8 cells. This also checks (a), which the split uses.
  `B̃·null(Π̃)` lies in `span(B)` to 1e-14.
- **The new bound holds** in all 104 cases: every candidate of every cell.
  The old bound is exceeded for REsd in all 8 cells, and at small λ when
  `k ≤ 7`.
- **It converges in `k̃`.** At `k = 5`, `a = 4`, `λ = 1`, `b̃/√V` is 15.26,
  15.55, 15.71 and 15.77 for `k̃` = 15, 20, 30 and 40, and 10.98–11.12 for
  REsd. `ℛ̃*(k̃ − 1)` is 85.0–83.0.
- **Coverage at λ̂, with mean half-lengths in brackets.** The old rule
  under-covers where the remainder matters, and the new one covers
  everywhere:

  | a | k | old, `ℛ*` | new, `ℛ̃*` | new, `4ℛ̃*` |
  |---|---|---|---|---|
  | 1 | 4 | 0.933 (0.102) | 1.000 (0.185) | 1.000 (1.181) |
  | 1 | 5 | 0.950 (0.105) | 0.990 (0.148) | 1.000 (0.630) |
  | 1 | 7 | 0.967 (0.113) | 0.983 (0.125) | 1.000 (0.305) |
  | 1 | 15 | 0.960 (0.118) | 0.960 (0.118) | 0.997 (0.174) |
  | 4 | 4 | 0.050 (0.079) | 1.000 (0.798) | 1.000 (7.206) |
  | 4 | 5 | 0.717 (0.091) | 1.000 (0.516) | 1.000 (4.545) |
  | 4 | 7 | 0.923 (0.107) | 1.000 (0.277) | 1.000 (1.960) |
  | 4 | 15 | 0.973 (0.151) | 0.980 (0.164) | 1.000 (0.432) |

- **The price is small only for a fine `B`.** At `k = 15` and `ℛ̃*`, the
  new rule is 0% and 8% longer than the old one. At `4ℛ̃*` it is 7% and
  115% longer. At `k ≤ 7` it is 1.1–10 times longer.
- **The bound is loose against this `f`.** For the smoother at small λ, `b̃`
  is 7–10 times `|β|` when `k ≤ 5`. For REsd at `k = 15` it is 0.137 and
  0.705 against `|c|` = 0.001 and 0.012. The worst case in `F̃` may spend
  the whole curvature budget on the part of `f` that `B` misses. Such
  functions are in the class: inside each cell the remainder has the
  curvature of `f` itself. So much of the gap is probably the class and
  not the bound. Lemma 6 and `tc_trust.jl` confirm this: the joint bound
  closes only 2–66% of the gap.
- **A rule for K.** The new half-length can be compared across bases, and
  its minimum over `k` is at the finest `k` tried (15) in all four
  settings. This is a measured version of "undersmooth". Corollary 7′
  makes it a rule, and `validation/mc_root_rho_basis_grid.jl` checks it
  through the package (coverage 0.945–1.000 over k = 5, 10, 15).

**Corollary 7′ (choosing the basis; proved, given Proposition 7′).** Let
`B_k`, `k ∈ 𝒦`, be a finite set of bases (`|𝒦|` fixed as `n` grows), each
with a penalty `Π_k` and a grid `𝒢_k` of λ, and each satisfying (R)
against the same reference `(B̃, Π̃)`. Write
`𝒢_𝒦 = {(k, λ) : k ∈ 𝒦, λ ∈ 𝒢_k}`, and let `I_{k,λ}` be Proposition 7′'s
interval computed on `B_k`, with that basis's own pilot, `M`, `V̂` and `b̃`.
If Proposition 7′'s conditions hold for every basis, then Proposition
7(a)–(d) hold with `𝒢_𝒦` in place of `𝒢`. In particular, the shortest
interval over `𝒢_𝒦` covers under the separation of (b), and any choice
covers at level `α/|𝒢_𝒦|`.

*Proof.* The class `F̃(ℛ̃)` is the same for every `k`. So for each
`f ∈ F̃(ℛ̃)`, Proposition 7′(a) applies to every pair, and each `I_{k,λ}`
covers. Proposition 7's step 4 uses only (a) for each candidate, the
finiteness of the grid and, for (b), `ĥ/ℓ → 1` for each candidate. None of
these uses a common basis. ∎

**Why the reference is needed.** Without it, basis `k` has its own class
`F_k(ℛ) = {B_kψ : ψ′Π_kψ ≤ ℛ²}`. A coarse basis has a small class, and so
a short interval, and the interval chosen by length then covers a class
that the data chose. That is the released rule at a coarse basis, which
covers 0.050–0.923 in `tc_refbasis.jl` and 0.833 in
`validation/mc_root_rho_reference.jl`. With the reference, a coarse basis
pays for its remainder in `b̃`, and the comparison is fair. The corollary
does not cover a set of bases that grows with `n`.

**Lemma 6 (the joint bound of the two terms; proved).** In Lemma 5(d),
write `z̃ = Π̃^{1/2}ψ̃₁`, `ã = Π̃^{+1/2}ṽ` and
`H̃ = Π̃^{+1/2} sym(Q̃) Π̃^{+1/2}`. For `t > 0` and a symmetric `S`, let

    TR(a, S; t) = max_{‖z‖ ≤ t} a′z + z′Sz,    b_TR = max(TR(ã, H̃; ℛ̃), TR(−ã, −H̃; ℛ̃)).

Then:

(a) `|β| ≤ b_TR ≤ b̃` for every `f ∈ F̃(ℛ̃)` with these `ã`, `H̃`. `b_TR`
is the smallest bound on `|β|` that holds for every `ψ̃₁` in the ball when
`ã` and `H̃` are held fixed.

(b) `z*` attains `TR(a, S; t)` if, for some `μ ≥ max(λ_max(S), 0)`,
`(μI − S)z* = a/2`, `‖z*‖ ≤ t` and `μ(t − ‖z*‖) = 0`. Such a `μ` and `z*`
always exist.

(c) `TR(·, S; t)` is convex and `t`-Lipschitz, and `z*(a)` is a
subgradient at `a`: `TR(â, S; t) ≥ TR(a, S; t) + z*(a)′(â − a)`.

*Proof.* (a) `ψ̃₁ ∈ range(Π̃)`, so `ψ̃₁ = Π̃^{+1/2}z̃` with `‖z̃‖ ≤ ℛ̃`, and
Lemma 5(d) gives `β = ã′z̃ + z̃′H̃z̃`. Taking `±β` gives the first
inequality. The second follows from `ã′z ≤ ℛ̃‖ã‖` and `z′H̃z ≤ ℛ̃²χ̃` on the
ball, with `‖ã‖ = √(ṽ′Π̃⁺ṽ)`. The maximum is attained at some `z` in the
ball. That `z` is `Π̃^{1/2}ψ̃₁` for a `ψ̃₁` in the ball, because `ã` and
`H̃` vanish on `null(Π̃)`, so a component there does not change the value.
(b) Sufficiency: for `‖z‖ ≤ t`,
`a′z + z′Sz ≤ [a′z − z′(μI − S)z] + μt²`. The bracket is concave, because
`μI − S ⪰ 0`, and its gradient vanishes at `z*`. So the bracket is at most
`a′z* − z*′(μI − S)z*`. Then the right side equals
`a′z* + z*′Sz* + μ(t² − ‖z*‖²)`, which is the value at `z*` by
complementary slackness. Existence: let `s = max(λ_max(S), 0)` and
`z(μ) = (μI − S)⁻¹a/2`. For `μ > s`, `‖z(μ)‖` is continuous and
decreasing, and it tends to 0. If it exceeds `t` as `μ ↓ s`, a root
`μ > s` of `‖z(μ)‖ = t` exists. Otherwise the limit `z(s)` exists with
`‖z(s)‖ ≤ t`. If `s = 0 > λ_max(S)`, take `μ = 0` and `z* = z(0)`. If
`s = λ_max(S)`, then `a` is orthogonal to the top eigenspace, because
otherwise the norm diverges. Then `z* = z(s) + τe` satisfies the
conditions, with `e` a top eigenvector and `τ = √(t² − ‖z(s)‖²)`. This is
the hard case.
(c) `TR` is a maximum of functions that are affine in `a`, so it is convex.
At `z*` the affine function is `a′z* + z*′Sz*`, which gives the
subgradient. Each affine function has a slope of norm `‖z‖ ≤ t`. ∎

`tc_trust.jl` (0) checks the solver of (b) against brute force on 200
random problems and on a built hard case.
- Brute force never exceeds `b_TR`, and it is at most 1.3% below it.
- In the hard case, `b_TR` equals the closed form, 3.003750.
- `b_TR ≤ b̃` held in all 200 problems, with `(b̃ − b_TR)/b̃` at least
  0.004.

**Proposition 8 (the joint bound with a plug-in; proved, given Proposition
7′).** Form `â = Π̃^{+1/2}T̃P_By₀(ρ̂₀)` raw, without debiasing, and let
`b̂_TR` be `b_TR` at `â`. Let `b̂_min = min(b̂, b̂_TR)`, with `b̂` the
debiased estimate of `b̃` of Proposition 7′. Then Proposition 7(a), (c)
and (d) hold for the interval with `t̂ = b̂_min/√V̂`. (b) is not claimed.

*Proof.* Proposition 7's step 2 shows `â − ã = Υ̃ε − t₀Υ̃Gη`, with
`t₀ = O_p(n^{−1/2})` and `‖t₀Υ̃Gη‖ = O_p(‖Υ̃‖_op)`. Let `z*` attain `b_TR`
at `ã`, with the sign that attains it. `z*` does not depend on `ε`, and
`‖z*‖ ≤ ℛ̃`. By Lemma 6(c),

    b̂_TR ≥ b_TR − |z*′Υ̃ε| − ℛ̃ O_p(‖Υ̃‖_op).

`z*′Υ̃ε` has mean 0 and variance at most `σ̄²ℛ̃²‖Υ̃‖_op²`. So both terms are
`O_p(ℛ̃‖Υ̃‖_op)`, which is `o_p(√V)` by (iv). Hence
`(b_TR − b̂_TR)₊/√V → 0`, and `b_TR ≥ |β|` by Lemma 6(a). Proposition 7′
gives the same for `b̂` against `b̃ ≥ |β|`. So the minimum of the two
estimates satisfies `(|β| − b̂_min)₊/√V → 0`. For (a), (c) and (d), steps
3 and 4 of Proposition 7 use only this, because `cv` is increasing and
1-Lipschitz (step 1). For REsd at `ϱ = ρ̃`: `TR` is `ℛ̃`-Lipschitz in `a`,
and a change in `H̃` moves its value by at most
`ℛ̃²‖H̃(ρ̃) − H̃(ρ₀)‖_op`. So Proposition 7′'s REsd bullet applies, without
the debiasing term. ∎

`b̂_TR` is biased up, because `‖â‖² ≈ ‖ã‖² + ‖Υ̃ε‖²`. `‖ã‖²` can be
debiased, but `ã` is a vector and cannot. For the same reason, `b̂_TR` does
not converge to `b_TR` when `ℛ̃‖Υ̃‖_F/√V` does not vanish. Proposition 7(b)
needs that convergence, so (b) is not claimed. Where the debiased `b̂` is
shorter, the minimum keeps it.

**Measured** (`tc_trust.jl`). The design is tc_refbasis's, with `k = 5` and
15, `a = 1` and 4, the reference `k̃ = 30`, and R = 300. Part (1) is the
oracle at `ℛ̃*` for `f̃` itself: `|β̃|`, `b_TR` and `b̃`, each divided by
`√V`. The share `(b̃ − b_TR)/(b̃ − |β̃|)` is the part of the looseness that
is in the bound. The rest is in the class.
- **Most of the looseness is in the class.** The share is:
  - 0.16–0.41 at `k = 5`, `a = 1`;
  - 0.20–0.66 at `k = 5`, `a = 4`;
  - 0.02–0.08 at `k = 15`, `a = 1`;
  - 0.10–0.22 at `k = 15`, `a = 4`.

  At small λ and for REsd, it is at most 0.21. For example, REsd at
  `k = 15`, `a = 4` has `|β̃|` = 0.012, `b_TR` = 0.633 and `b̃` = 0.705.
- **Coverage and half-length at λ̂** (REsd and 12 λ). The `b̃` column gives
  the half-length in brackets, and the other columns give the change in
  half-length against it:

  | k | a | ℛ̃ | `b̃` | `b̂_TR` raw | `b̂_min` |
  |---|---|---|---|---|---|
  | 5 | 1 | `ℛ̃*` | 0.990 (0.148) | 0.987 (−7%) | 0.987 (−7%) |
  | 5 | 1 | `4ℛ̃*` | 1.000 (0.630) | 1.000 (−17%) | 1.000 (−17%) |
  | 15 | 1 | `ℛ̃*` | 0.960 (0.118) | 0.970 (+4%) | 0.960 (0%) |
  | 15 | 1 | `4ℛ̃*` | 0.997 (0.174) | 0.997 (+6%) | 0.997 (0%) |
  | 5 | 4 | `ℛ̃*` | 1.000 (0.516) | 1.000 (−19%) | 1.000 (−19%) |
  | 5 | 4 | `4ℛ̃*` | 1.000 (4.545) | 1.000 (−23%) | 1.000 (−23%) |
  | 15 | 4 | `ℛ̃*` | 0.980 (0.164) | 0.983 (+3%) | 0.980 (0%) |
  | 15 | 4 | `4ℛ̃*` | 1.000 (0.432) | 1.000 (−11%) | 1.000 (−11%) |

  The `b̃` column repeats tc_refbasis's table, as it should.
- **The gain is mostly at a coarse basis.** `b̂_min` is 7–23% shorter at
  `k = 5`, and 0–11% shorter at `k = 15`. At `k = 15` the raw `b̂_TR` is
  longer than `b̃` in three of four cells, because of its upward bias. At
  `a = 4`, Corollary 7′ picks `k = 15` in 199 of 200 draws
  (`validation/mc_root_rho_basis_grid.jl`). So where the data choose the
  basis, the gain is 0% at `ℛ̃*` and 11% at `4ℛ̃*`.
- **Not built in `root_rho`.** There are three reasons. The gain at the
  basis that Corollary 7′ chooses is small at `ℛ̃*`. Proposition 7(b), on
  which the default choice of λ by length relies, is not proved for
  `b̂_min`. And the looseness that remains is in the class, which a tighter
  bound cannot remove.

**Proposition 5 (a primitive condition for A5; proved).** Let `W` be
non-negative with a zero diagonal, `‖W‖_op ≤ c_W` and `‖W‖_F² ≥ κ_W n`; a
row-standardised `W` with at most `n_W` neighbours per row has `κ_W = 1/n_W`.
For the exact-diagonal moment, with `d̄ = maxᵢ|dᵢ|`,

    ‖Cs‖_F²/n ≥ κ_W/2 − 2(K/n)(c_W + d̄)².

So A5 holds whenever `limsup K/n < κ_W/(4(c_W + d̄)²)`, and in particular
when `K/n → 0` with `d̄` bounded, with `liminf ‖Cs‖_F²/n ≥ κ_W/2`. A
sufficient condition for bounded `d̄` is `maxᵢ hᵢᵢ ≤ h̄ < 1/2`, which gives

    d̄ ≤ c_W √h̄ / ((1 − h̄)(1 − 2h̄)),

using `maxᵢ‖Weᵢ‖ ≤ c_W` (A2).

For Jin & Lee's `C = (W′ − Δ)M` the same holds with `max|Δᵢᵢ|` in place of
`d̄`, which Lemma 2(b) bounds under A3 alone.

**(b) The spectral form.** With `X = Ws + D = Σⱼ ωⱼφⱼφⱼ′` and
`πⱼ = ‖P_Bφⱼ‖²`, the overlap of the basis with eigenvector `φⱼ`,

    ‖Cs‖_F² ≥ Σⱼ ωⱼ²(1 − 2πⱼ) = ‖X‖_F² (1 − 2π̄_w),   π̄_w = Σⱼ ωⱼ²πⱼ / Σⱼ ωⱼ².

So A5 holds whenever the ω²-weighted mean overlap `π̄_w` stays below 1/2:
the basis must not absorb half of `X`'s energy. That condition does not
mention K/n at all; (a) is the special case that bounds every `πⱼ`-weighted
sum by `K‖X‖_op²`. It is the moment-matrix analogue of the spectral overlap
that the package reports for a smoother against `W`'s dominant modes.

*Proof of (a) and (b).* Write `Ws = (W + W′)/2` and `X = Ws + D`. Since `M` is an
orthogonal projection, `MCsM = M(Ws + D)M = MXM`, and `‖Cs‖_F ≥ ‖MCsM‖_F`.
The four pieces `MXM`, `P_BXM`, `MXP_B`, `P_BXP_B` are orthogonal in the
Frobenius inner product and sum to `X`, so
`‖MXM‖_F² ≥ ‖X‖_F² − ‖P_BX‖_F² − ‖XP_B‖_F²`. Each of the last two is at
most `‖P_B‖_F²‖X‖_op² = K‖X‖_op² ≤ K(c_W + d̄)²`. Since `diag Ws = 0`,
`‖X‖_F² = ‖Ws‖_F² + ‖D‖_F² ≥ ‖Ws‖_F²`, and
`‖Ws‖_F² = (‖W‖_F² + tr W²)/2 ≥ ‖W‖_F²/2` because `tr W² = Σᵢⱼ WᵢⱼWⱼᵢ ≥ 0`.
For a row-standardised row with at most `n_W` entries, `Σⱼ Wᵢⱼ² ≥ 1/n_W`. For
`d̄`: `(M∘M)d = −diag(MW) = diag(P_BW)`, and
`|eᵢ′P_BWeᵢ| ≤ ‖P_Beᵢ‖‖Weᵢ‖ = √hᵢᵢ‖Weᵢ‖`. Row `i` of `M∘M` has diagonal
`(1 − hᵢᵢ)²` and off-diagonal sum `Σ_{j≠i} hᵢⱼ² = hᵢᵢ(1 − hᵢᵢ)`, so its
dominance margin is `(1 − hᵢᵢ)(1 − 2hᵢᵢ)`, and
`‖(M∘M)⁻¹‖_∞ ≤ 1/((1 − h̄)(1 − 2h̄))`. For (b), the same orthogonal
split gives `‖MXM‖_F² ≥ ‖X‖_F² − 2‖P_BX‖_F²` (with `X` symmetric,
`‖XP_B‖_F = ‖P_BX‖_F`), and `‖P_BX‖_F² = tr(XP_BX) = Σⱼ ωⱼ²φⱼ′P_Bφⱼ`. ∎

**How sharp it is (`tc_a5.jl`).** Exact computation, no simulation, for the
n = 900 kNN `W` (k = 6, so `κ_W` = 1/6 and the bound on `‖Ws‖_F²/n` is 0.083;
the actual value is 0.153) with the Chebyshev and hat bases used above:

| basis | K/n | max hᵢᵢ | ‖Cs‖_F²/n | d̄ | (a), measured ‖Ws‖_F, d̄ | (a), 1/(2n_W) | (a), the d̄ bound | π̄_w | (b) spectral |
|---|---|---|---|---|---|---|---|---|---|
| hat | 0.006 | 0.02 | 0.148 | 0.022 | 0.137 | 0.068 | 0.066 | 0.031 | 0.143 |
| hat | 0.019 | 0.11 | 0.134 | 0.087 | 0.093 | 0.024 | 0.003 | 0.119 | 0.117 |
| hat | 0.029 | 0.17 | 0.125 | 0.113 | 0.058 | 0 | 0 | 0.183 | 0.098 |
| hat | 0.056 | 0.38 | 0.102 | 0.184 | 0 | 0 | 0 | 0.334 | 0.052 |
| hat | 0.112 | 0.78 | 0.069 | 0.75 | 0 | 0 | 0 | 0.559 | 0 |
| hat | 0.251 | 0.94 | 0.041 | 398 | 0 | 0 | 0 | 0.931 | 0 |
| Chebyshev | 0.008 | 0.03 | 0.145 | 0.030 | 0.130 | 0.061 | 0.058 | 0.046 | 0.139 |
| Chebyshev | 0.032 | 0.41 | 0.123 | 0.159 | 0.039 | 0 | 0 | 0.188 | 0.096 |
| Chebyshev | 0.051 | 0.75 | 0.110 | 0.34 | 0 | 0 | 0 | 0.278 | 0.069 |
| Chebyshev | 0.102 | 0.98 | 0.083 | 40 | 0 | 0 | 0 | 0.935 | 0 |

- **(a) is close at small K/n and vanishes by K/n ≈ 0.03–0.05.** With the
  measured ingredients it is 0.137 against 0.148. The worst case
  `‖P_BX‖_F² ≤ K‖X‖_op²` is what loses: it treats every basis direction as
  if it met `X`'s top eigenvectors.
- **(b) is sharper and reaches about twice as far.** It is 0.143 against
  0.148 at the smallest K/n, still 0.052–0.069 at K/n ≈ 0.05 where (a) is
  zero, and it vanishes where `π̄_w` passes 1/2 (K/n ≈ 0.10–0.11 in both
  bases). A likely cause, not measured: as `d̄` grows, more of `X`'s energy
  sits on `D`'s entries at high-leverage units, which the basis covers
  almost entirely. What (b) still drops is `‖P_BXP_B‖_F² ≥ 0`.
  So A5 is proved while `π̄_w < 1/2` and stays an assumption beyond; it is
  measured at 0.04–0.15 in every design used here.
- **Leverage 1 makes `d` explode.** In the Chebyshev designs `d̄` is 40 at
  K/n = 0.10, 1.3 × 10⁴ at 0.19 and 1.9 × 10⁹ at 0.39, where `M∘M` is
  nearly singular, and at K/n = 0.39 that drives `‖Cs‖_F²/n` to 2.5. The
  exact-diagonal moment is ill-posed there, which is one more reason for
  A3 and for a basis with bounded leverage.

## Numerical check (`tc_clt.jl`)

Design: 6-NN `W`, random locations, heteroskedastic standardised `χ²₃` errors,
`R = 2000` draws per design. `z = g(ρ₀)/√V` uses the exact `V` of Lemma 1.

| Design | n | K/n | max hᵢᵢ | ‖Cs‖_op/‖Cs‖_F | skew z | exc. kurt. z | KS | size of \|z\| > 1.96 |
|---|---|---|---|---|---|---|---|---|
| hat basis, K ≈ 2√n | 400 | 0.09 | 0.43 | 0.18 | 0.41 | 1.63 | 0.041 | 0.054 |
| | 2500 | 0.04 | 0.27 | 0.06 | 0.16 | 0.05 | 0.018 | 0.057 |
| hat basis, K ≈ 0.15n | 400 | 0.16 | 0.60 | 0.19 | 0.32 | 1.33 | 0.038 | 0.050 |
| | 2500 | 0.14 | 0.76 | 0.08 | 0.14 | 0.16 | 0.030 | 0.048 |
| Chebyshev, K ≈ 2√n | 400 | 0.09 | 0.72 | 0.17 | 0.51 | 1.86 | 0.038 | 0.050 |
| | 2500 | 0.04 | 0.75 | 0.06 | 0.14 | 0.05 | 0.016 | 0.046 |
| **power check:** two complete groups | 400 | 0.09 | 0.43 | 1.00 | 3.02 | 15.3 | 0.193 | 0.041 |
| | 1600 | 0.05 | 0.37 | 1.00 | 2.75 | 11.1 | 0.185 | 0.048 |

The Monte Carlo SEs at R = 2000 are 0.055 for the skewness, 0.11 for the
excess kurtosis and 0.005 for the size. The KS 95% critical value is 0.030.
The full output, with n = 900 and 1600 and every quantity, is in
`tc_clt_output.txt`.

- **Normality improves with n in all three kNN regimes.** That includes
  K/n fixed at about 0.15, and the Chebyshev basis, whose largest leverage
  stays at 0.7–0.8. So the CLT does not need `max hᵢᵢ → 0`.
- **The skewness falls like `‖Cs‖_op/‖Cs‖_F`.** Its ratio to that quantity
  is about 2.3–2.5 across n, which is the Berry–Esseen-type rate the sketch
  predicts.
- **The bound in Lemma 2(b) holds in every design.** For example, the
  largest `|Δᵢᵢ|` is 0.148 against a bound of 0.196.
- **Power check.** With `W` made of two complete groups, `‖Cs‖_op/‖Cs‖_F`
  stays at 1, and `z` stays far from normal at every n (skewness 2.4–3.0,
  KS 0.19). So the check can detect a failing CLT. This is the
  Kelejian–Prucha case of a number of neighbours that grows with n.
- **Caveat:** the size of `|z| > 1.96` is close to 0.05 even in the power
  check. A symmetric two-sided size is not a sensitive test of normality
  here; the skewness and the KS distance are.

## Numerical check with no fourth moment (`tc_clt_moments.jl`, 2026-11-19)

`tc_clt.jl`'s hat-basis design (same seed, `W`, basis, `f` and variances),
K ≈ 2√n, R = 2000, with two error laws whose fourth moment is infinite and
whose moments of order below 3 are finite, so A1 holds for any `δ < 1`:
standardised `t₃` (symmetric) and a centred Pareto with tail index 3
(skewed). The KS 95% critical value is 0.030.

| n | `‖Cs‖_op/‖Cs‖_F` | KS, `t₃` | KS, Pareto | KS, `χ²₃` (`tc_clt.jl`) |
|---|---|---|---|---|
| 400 | 0.178 | 0.062 | 0.131 | 0.041 |
| 900 | 0.114 | 0.044 | 0.111 | 0.032 |
| 1600 | 0.081 | 0.050 | 0.097 | 0.016 |
| 2500 | 0.064 | 0.039 | 0.078 | 0.018 |
| 4900 | 0.044 | 0.038 | 0.067 | — |

- **Normality improves with n under both laws, but slowly**, as the proof's
  exponents predict. At n = 4900 neither law is within the KS critical
  value: `t₃` has levelled off near 0.04, and the Pareto law is still
  falling. Its sample skewness of `z` stays at 1–3.6, which with an
  infinite fourth moment is itself very noisy.
- The size of `|z| > 1.96` is 0.034–0.052, and the sd of `z` is
  0.93–1.10 (Pareto) and 0.98–1.03 (`t₃`).
- **Power check:** with `t₃` errors and `W` of two complete groups, where
  (a) fails, the KS distance stays at 0.18–0.19 for every n.

So the simulation is consistent with Theorem 1 under `2 + δ` moments, and
shows its practical cost: with heavy tails, n in the thousands still leaves
a visible departure from normality in the tails of `z`. This is about the
moment at the true `ρ`; `ρ̂`'s coverage is measured next.

**Coverage of `ρ̂` (`tc_coverage_tails.jl`, 2026-11-19).** The same design
with `y = (I − ρ₀W)⁻¹(f + ε)`, `ρ₀ = 0.4`, Theorem 1's estimator (Jin & Lee's
first step, `C = (W′ − Δ)M`) and R = 1000 per cell (Monte Carlo SE of a
coverage near 0.95: 0.007). Three 95% intervals share the data's delta-method
denominator: the robust plug-in variance, the exact `V` (the oracle), and the
homoskedastic plug-in (the power check).

| Errors | Robust, n = 400 → 2500 | Oracle | Homoskedastic |
|---|---|---|---|
| normal | 0.948–0.952 | 0.951–0.955 | 0.797–0.853 |
| `χ²₃` | 0.932–0.951 | 0.948–0.953 | 0.805–0.845 |
| `t₃` | 0.953–0.969 | 0.952–0.969 | 0.800–0.890 |
| Pareto, tail index 3 | 0.961–0.977 | 0.950–0.969 | 0.866–0.920 |

- **Heavy tails make the intervals conservative, not anti-conservative.** In
  every `t₃` and Pareto cell the coverage is at or above 0.95, by up to
  0.027 (Pareto, n = 900), which is about 4 Monte Carlo SEs. The oracle
  intervals return to 0.950–0.952 at n = 2500; the robust ones stay at
  0.956 (`t₃`) and 0.961 (Pareto).
- This fits what the moment showed: under heavy tails `z = g/√V` is more
  peaked than normal, so `|z| > 1.96` is rarer (its size was 0.034–0.052 in
  `tc_clt_moments.jl`). With the plug-in variance, a large `εᵢ` inflates
  both `g` and `V̂`, which thins the tails of the ratio further; that is
  probably why the robust intervals over-cover more than the oracle. This
  explanation is not checked.
- The median robust se is within 5% of the sd of `ρ̂` in every cell, and the
  bias of `ρ̂` is at most 0.017 (`χ²₃`, n = 400), small against its sd.
- **Power check:** the homoskedastic intervals under-cover in every cell,
  0.80–0.92. The gap is smaller under the Pareto law.
- Not covered: one design (hat basis, smooth variances, `ρ₀ = 0.4`), and
  two-sided coverage only, which can hide a lopsided miss under the skewed
  Pareto law.

## Theory step 2: the robust variance (first analysis, 2026-11-19)

The estimator, as coded in `tc_lib.jl` and `tc_jinlee.jl`, is

    V̂ = 2s′(Cs∘Cs)s + Σᵢ (b̂ᵢ² − noiseᵢ) sᵢ,   sᵢ = ûᵢ²/Mᵢᵢ,  û = My₀(ρ̂).

**The linear part.** Since `CP_B = PMP_B = 0`, `b̂ = (C + C′)P_By₀ = b + ζ`, with
`ζ = C′P_Bε`. So `E b̂ᵢ² = bᵢ² + Var ζᵢ`, and
`Σᵢ Var ζᵢ = tr(C′P_BΣP_BC) ≤ σ̄²‖C‖_op² K`. So without the noise term, the
linear part is biased upwards by `O(K)`, against `V ≍ n`: a relative bias of
`O(K/n)`. That matches the 3–10% excess measured at K/n of 0.1–0.2 before the
term was added. The noise term, `diag(HΣ̂H′) = (H∘H)s` with `H = (C + C′)P_B` and
`Σ̂ = Diag(s)`, estimates `Var ζᵢ` and removes it.

**The plug-in variances are the weak point when K/n does not vanish.**
`E ûᵢ² = Σⱼ Mᵢⱼ²σⱼ²`, with `Mᵢⱼ = −hᵢⱼ` for `j ≠ i` and
`Σ_{j≠i} hᵢⱼ² = hᵢᵢ(1 − hᵢᵢ)`. So

    E sᵢ − σᵢ² = Σ_{j≠i} hᵢⱼ²(σⱼ² − σᵢ²) / (1 − hᵢᵢ),

which is at most `hᵢᵢ · maxⱼ|σⱼ² − σᵢ²|`. It is zero under
homoskedasticity, `O(K/n)` on average otherwise, and does not vanish if
`K/n → θ > 0`. The products `sᵢsⱼ` in the quadratic part add a
correlation bias of the same order: `Cov(ûᵢ², ûⱼ²)` involves
`(Σₖ MᵢₖMⱼₖσₖ²)²`, and summing `γᵢⱼ²hᵢⱼ²` over all pairs gives at most
`maxᵢⱼ γᵢⱼ² · K`, so the relative bias is `O(K/n)`. This is probably the 1–3%
conservative bias seen in `tc_null.jl`.

**The conjecture for step 2,** under A1–A6 with bounded eighth moments, which
the variance of the degree-4 terms of `V̂` needs:
- `V̂/V → 1` in probability when `K/n → 0`;
- the same when `K/n → θ > 0` under homoskedasticity;
- `V̂` is inconsistent under heteroskedasticity with `K/n → θ > 0`.

This is the many-covariates problem for heteroskedasticity-robust variances
(Cattaneo, Jansson & Newey 2018; Kline, Saggio & Sølvsten 2020). It suggests a
leave-out estimator of the `σᵢ²` and of the products `σᵢ²σⱼ²`, in the manner
of Kline et al., as the remedy. If it works, that would be the first part of
this project that is genuinely new.

**Numerical check (`tc_vhat.jl`, 2026-11-19).**
- Setup: n = 900, a kNN `W`, a Chebyshev surface basis plus one covariate, with
  K/n from 0.05 to 0.39, normal and `χ²₃` errors, and R = 1000. Everything is
  evaluated at the true ρ, and `E V̂/V` is reported with its `z`.
- Checks of the check: the oracle `V̂` (true `σ²`) gives 0.997–1.002 in every
  cell, and the simulated `Var g/V` agrees with 1. The homoskedastic `V̂` fails
  under heteroskedasticity (0.67–0.75 at small K/n, `z` down to −118), so the
  test has power.

Results for the current `V̂` (HC2 plug-in):

| Variances | K/n = 0.05 | 0.10 | 0.19 | 0.28 | 0.39 |
|---|---|---|---|---|---|
| homoskedastic, normal | 1.004 | 1.006 | 1.009 | 1.011 | 1.030 |
| smooth in space, normal | 1.004 | 1.006 | 0.998 | 0.962 | 0.998 |
| rough (iid log-normal), normal | 1.010 | 1.024 | 1.042 | 1.069 | 1.134 |
| rough, `χ²₃` | 1.028 | 1.058 | 1.130 | 1.167 | 1.154 |

So the conjecture holds in part:
- **Rough heteroskedasticity:** the bias grows with K/n, as predicted. It is
  upward (conservative), about 1/3 of K/n for normal errors, and `z` is 5–9
  from K/n = 0.1.
- **Smooth heteroskedasticity:** no bias is detectable. This is consistent
  with the formula, because `σⱼ² − σᵢ²` is small where `hᵢⱼ²` puts its mass.
- **Homoskedastic errors:** at most 3%.

**Cattaneo, Jansson & Newey's `(M∘M)⁻¹û²` cannot be used here.** Their
estimator needs `max hᵢᵢ < 1/2`. These designs have `max hᵢᵢ` from 0.75 to
1.0, because the Chebyshev basis has boundary leverage. At K/n ≥ 0.28 the
estimate reaches 1.1–2.7 × V. A Gaussian removal of `Cov(sᵢ, sⱼ)` makes it
worse, and even goes negative. A remedy must therefore cope with leverage near
1: Kline, Saggio & Sølvsten's leave-out with sample splitting, or a local
(hat-function) basis, whose leverage is bounded.

**Kline, Saggio & Sølvsten's leave-one-out variances (`tc_vhat_lo.jl`,
2026-11-19).** Replace the plug-in by `sᵢ = y₀ᵢûᵢ/Mᵢᵢ`, which is
`y₀ᵢ(y₀ᵢ − ŷ₋ᵢ)`, the product with the residual of a fit that leaves unit `i`
out. Since `û = Mε` and `y₀ = f + ε`, `E[y₀ᵢûᵢ] = Mᵢᵢσᵢ²`, so `E sᵢ = σᵢ²`
**exactly, for any variances and any `Mᵢᵢ > 0`**: no `(M∘M)⁻¹` is needed.
That holds unit by unit only. The products below divide by `MᵢᵢMⱼⱼ`, and
with a strong signal and leverage near 1 they ruin the quadratic part (the
strong-signal check below). The linear part's noise term is linear in `s`,
so it is unbiased too. What remains is the bias of products of dependent
estimates. For `i ≠ j`, with third moments `μ₃`,

    E[sᵢsⱼ] = σᵢ²σⱼ²(1 + Mᵢⱼ²/(MᵢᵢMⱼⱼ)) + [fᵢfⱼ(MΣM)ᵢⱼ + fᵢMᵢⱼMⱼⱼμ₃ⱼ + fⱼMᵢⱼMᵢᵢμ₃ᵢ]/(MᵢᵢMⱼⱼ),

and `b̂ᵢ²sᵢ` in the linear part has a bias of the same kind. Kline et al.
remove these by sample splitting, which needs their condition
`P_{iℓ,1}P_{iℓ,2} = 0`; a dense projection does not satisfy it.

The check uses `tc_vhat.jl`'s design and seeds exactly, so the HC2 column is
the committed one:

| Variances, errors | HC2, K/n = 0.05 → 0.39 | leave-one-out | largest \|z\|, leave-one-out |
|---|---|---|---|
| constant, normal | 1.004–1.030 | 0.989–1.009 | 2.9 |
| smooth, normal | 0.962–1.006 | 0.995–1.009 | 1.4 |
| rough, normal | 1.010–1.134 | 0.974–1.016 | 2.4 |
| constant, `χ²₃` | 1.000–1.048 | 0.990–1.022 | 2.0 |
| smooth, `χ²₃` | 0.985–1.027 | 0.968–1.009 | 3.3 |
| rough, `χ²₃` | 1.028–1.167 | 0.995–1.030 | 2.1 |

- **It removes the rough-heteroskedasticity bias.** Where HC2 reaches 1.13
  and 1.17 with `z` of 6–9, leave-one-out is within 3% of `V`, and only one
  of the 30 cells has `|z| > 3` (smooth, `χ²₃`, K/n = 0.19: 0.968). The
  oracle stays at 0.997–1.002, and HC2 itself serves as the power check: the
  same test finds its bias at `z` up to 9.4.
- **The parts are not separately unbiased.** The linear part falls with K/n,
  to 0.84–0.87 of its true value at K/n = 0.39 with smooth variances (and
  0.95–0.97 otherwise); the quadratic part runs up to 6% high
  (rough, `χ²₃`, K/n = 0.19). The total stays within 3% because the
  quadratic part dominates `V` here, and because `f` is weak. The
  strong-signal check below shows what happens when it is not.
- **It is noisier.** At K/n = 0.39 its sd is 0.44–0.78 of `V`, against HC2's
  0.31–0.66; at small K/n the two are within 10% of each other. The effect
  on coverage is not measured.

**With a strong signal, leave-one-out fails (`tc_vhat_lo_lin.jl`).** The
same design and seeds, with `f` scaled so that the linear part is 90% of
`V`. The quadratic part's true value is unchanged; only `f` grows.

| K/n | quadratic part, leave-one-out | total, leave-one-out | total, HC2 |
|---|---|---|---|
| 0.05 | 0.80–0.98 | 0.968–1.007 | 0.990–1.003 |
| 0.10 | 0.73–0.96 | 0.957–0.994 | 0.995–1.010 |
| 0.19 | 0.69–0.96 | 0.945–0.982 | 0.994–1.010 |
| 0.28 | −0.19 to 0.16 | 0.830–0.894 | 0.990–1.035 |
| 0.39 | −42 to −16 | −3.2 to −0.8 | 0.987–1.035 |

- **The quadratic part collapses as K/n grows**, and is negative from
  K/n = 0.28, when the leverage reaches 1. This is the
  `fᵢfⱼ(MΣM)ᵢⱼ/(MᵢᵢMⱼⱼ)` term in `E[sᵢsⱼ]` above: it grows with `‖f‖²` and is
  divided by `MᵢᵢMⱼⱼ`. Its sd is up to 28 × `V` at K/n = 0.39. The total is
  10–17% low at K/n = 0.28 (`z` of −7 to −10), and negative at 0.39.
- **The linear part is close to unbiased**: 0.93–1.04 in 27 of 30 cells; at
  K/n = 0.39 two `χ²₃` cells reach 0.88 and one normal cell 1.11. The
  prediction written before the run,
  that the linear part's `2bᵢfᵢ(HΣM)ᵢᵢ/Mᵢᵢ` bias would show here at
  10–16%, was wrong. The 16% shortfall in `tc_vhat_lo.jl` came with a weak
  `f` and is not this term.
- HC2 is good here (0.987–1.035), because its quadratic part, which carries
  its rough-heteroskedasticity bias, is only 10% of `V`. The oracle stays at
  0.998–1.000, which is the power check for the method.

So neither estimator is safe everywhere. HC2 is biased up when the quadratic
part dominates and the variances are rough. Leave-one-out is biased, and
then unusable, when the signal is strong and the leverage is near 1. A
hybrid, leave-one-out in the linear part and HC2 in the quadratic part,
keeps HC2's quadratic bias. What is needed is an estimate of `σᵢ²σⱼ²` that
is free of `f`, for example a leave-two-out product, or Kline et al.'s
split, which a dense projection does not allow.

**Leverage 1 rules out any estimate free of `f`.** An estimator that does
not change when `f` moves within `span B` is a function of the maximal
invariant `My₀ = û`. If `Mᵢᵢ = 0`, row `i` of `M` is zero, since
`Mᵢᵢ = ‖Mᵢ·‖²`, so the law of `û` does not depend on `εᵢ` at all. But
`ε′Aε = û′(Wε + Dû)`, in which `εᵢ` enters through `Wε`, so `V` depends on
`σᵢ²`. No invariant estimator is then unbiased for `V`, and one that uses
`y₀` picks up `f`, as leave-one-out does. For `Mᵢᵢ` small but positive, the
information about `σᵢ²` in `û` shrinks with `Mᵢᵢ`. So step 2 needs leverage
bounded away from 1 as an assumption, not only a better estimator.

**Leverage is not the whole story for leave-one-out (`tc_vhat_lo_hat.jl`).**
The same 30 cells with a tensor hat basis (`k × k` hats plus the covariate,
`k` = 7 to 19), whose leverage stays at 0.38–0.94 up to K/n = 0.25. At
K/n = 0.40 some unit has leverage 1, `M∘M` is singular and the cell is
skipped. The script adds CJN's `(M∘M)⁻¹û²`. It runs twice: with `f` scaled
so that the linear part is 90% of `V`, and (argument `weak`) with
`tc_vhat.jl`'s `f`, where the quadratic part is 57–79% of `V`. Totals,
E V̂/V over the six variance-and-error cells:

| K/n (max leverage) | HC2, strong | HC2, weak | leave-one-out, strong | leave-one-out, weak | CJN, strong | CJN, weak |
|---|---|---|---|---|---|---|
| 0.06 (0.38) | 0.995–1.008 | 1.005–1.042 | 0.966–1.007 | 0.989–1.015 | 0.991–1.006 | 0.991–1.007 |
| 0.11 (0.78) | 0.994–1.004 | 1.004–1.068 | 0.958–0.987 | 0.972–1.005 | 0.986–1.001 | 0.981–0.989 |
| 0.19 (0.88) | 0.993–1.021 | 1.004–1.161 | 0.940–0.988 | 0.971–1.015 | 0.980–0.996 | 0.960–0.974 |
| 0.25 (0.94) | 1.001–1.023 | 1.000–1.212 | 0.925–1.002 | 0.961–1.005 | 0.966–0.992 | 0.839–0.935 |

- **Leave-one-out's strong-signal bias stays with bounded leverage.** Its
  quadratic part is 0.68–0.99 at K/n ≤ 0.19, where the leverage is at most
  0.88. This fits the `fᵢfⱼ(MΣM)ᵢⱼ/(MᵢᵢMⱼⱼ)` term: with constant variances
  `(MΣM)ᵢⱼ = −σ²(P_B)ᵢⱼ`, which for a local basis is of order K/n between
  neighbours, and `fᵢfⱼ ≈ fᵢ²` for a smooth `f`. So the relative bias is
  of order the signal-to-noise ratio times K/n, and is negative.
- **HC2's bias is in its quadratic part** (up to 1.44 of its true value), so
  it shows when that part dominates and the variances are rough or `χ²₃`
  (up to 1.21 at K/n = 0.25).
- **CJN's bias does not depend on `f`.** Its quadratic part is identical in
  the two runs (same seeds; it uses only `û`): 0.99–1.01 at K/n = 0.06,
  0.985–0.988 at 0.11, 0.96–0.98 at 0.19 and 0.88–0.94 at 0.25. Its linear
  part falls too in the weak-signal run (0.72–0.95 at K/n = 0.25), so its
  total is worst there.
- The oracle stays at 0.997–1.003 throughout, which is the power check for
  the method; the same test finds the other biases at `z` up to 17.

**Where step 2 stands.** At K/n ≤ 0.11 with leverage ≤ 0.78, CJN is within
2% of `V` at both signal strengths (0.981–1.007); HC2 is within 7%, and
leave-one-out within 4.2%. No estimator tried is within 5% everywhere at
K/n ≥ 0.19. That fits a theorem for K/n → 0 with leverage bounded away
from 1, which is the case to prove. For larger K/n, CJN's bias does not
depend on `f`, so it may be removable from `û` alone; Cattaneo, Jansson &
Newey's own correction is the place to start. The Gaussian correction tried
in `tc_vhat.jl` made things worse there, but leverage reached 1 in that
design.

**Proposition 2 (the robust `V̂` is consistent when K/n → 0; proved).**
Take the coded `V̂` with the HC2 plug-in `sᵢ = ûᵢ²/Mᵢᵢ`, evaluated at the
root `ρ̂`. Assume A1 with `μ₄ = supᵢ E εᵢ⁴ < ∞`, A2–A9, A10 and `K/n → 0`.
Then `V̂/V → 1` in probability. Neither the noise term nor any leave-out
correction is needed for this; both act only on the `O(K/n)` bias.

*Proof.* Write `Ω = Cs∘Cs` and `H = (C + C′)P_B`, so that `V = 2σ²′Ωσ² +
Σᵢ bᵢ²σᵢ²` and `V̂ = 2s′Ωs + Σᵢ (b̂ᵢ² − ((H∘H)s)ᵢ)sᵢ`. Since A5 gives
`V ≥ 2σ̲⁴‖Cs‖_F² ≥ cn`, it is enough to show `V̂ − V = o_p(n)`. Two facts
carry the argument:
- **`Ω` is bounded although `Cs` is dense.** Its entries are non-negative,
  its diagonal is zero (`diag C = 0`), and its row sums are
  `Σⱼ Csᵢⱼ² = ‖Cs eᵢ‖² ≤ ‖Cs‖_op² ≤ c` (Lemma 2). So `‖Ω‖_op ≤ c` and
  `‖Ω‖_F² ≤ nc²`.
- **`sᵢ` is `εᵢ²` plus a remainder of order `hᵢᵢ`.** At `ρ₀`, with `f ∈ span
  B`, `ûᵢ = Mᵢᵢεᵢ − ϑᵢ` with `ϑᵢ = Σ_{j≠i} hᵢⱼεⱼ`. Then `sᵢ = εᵢ² + νᵢ`,
  `νᵢ = −hᵢᵢεᵢ² − 2εᵢϑᵢ + ϑᵢ²/Mᵢᵢ`. From `Σ_{j≠i} hᵢⱼ² = hᵢᵢ(1 − hᵢᵢ)`,
  `E ϑᵢ² ≤ σ̄²hᵢᵢ` and `E ϑᵢ⁴ ≤ (3σ̄⁴ + μ₄)hᵢᵢ²`; with A3 this gives
  `E νᵢ² ≤ c hᵢᵢ`. Hence `E‖ν‖² ≤ cK` and `Σᵢ (E νᵢ²)^{1/2} ≤ c Σᵢ √hᵢᵢ ≤
  c√(nK)`, by Cauchy–Schwarz and `Σᵢ hᵢᵢ = K`. Both are `o(n)` when
  `K/n → 0`.

1. **Quadratic part at `ρ₀`.** With `ε² = (εᵢ²)ᵢ`,

       s′Ωs − σ²′Ωσ² = (ε² − σ²)′Ω(ε² − σ²) + 2σ²′Ω(ε² − σ²) + 2ε²′Ων + ν′Ων.

   The first term has mean zero because `Ω` has a zero diagonal and the
   `εᵢ² − σᵢ²` are independent; its variance is at most
   `2μ₄²‖Ω‖_F² = O(n)`. The second has variance at most `4μ₄‖Ωσ²‖² = O(n)`.
   So both are `O_p(√n)`. For the third, `E|ε²′Ων| ≤ Σᵢⱼ Ωᵢⱼ (E εⱼ⁴)^{1/2}
   (E νᵢ²)^{1/2} ≤ c Σᵢ √hᵢᵢ = O(√(nK))`, using the row sums of `Ω`. The
   fourth is at most `‖Ω‖_op‖ν‖² = O_p(K)`.
2. **Linear part at `ρ₀`.** `b̂ = b + ζ`, with `ζ = C′P_Bε`. Split
   `Σᵢ b̂ᵢ²sᵢ − Σᵢ bᵢ²σᵢ²` into four pieces:
   - `Σ bᵢ²(εᵢ² − σᵢ²)` has variance at most `μ₄ Σ bᵢ⁴ ≤ μ₄ maxᵢ bᵢ² ‖b‖²`,
     which is `o(n²)` by A6 and `‖b‖² = O(n)` (A8, Lemma 2).
   - `Σ bᵢ²νᵢ`. Its part `−2Σ bᵢ²εᵢϑᵢ` is a quadratic form in `ε` with a
     zero diagonal and matrix entries `−2bᵢ²hᵢₖ`, so its variance is at most
     `8σ̄⁴ Σᵢ bᵢ⁴ hᵢᵢ = o(n²)`. Its other parts have absolute mean at most
     `c Σᵢ bᵢ² hᵢᵢ`, which is `o(n)` by A10.
   - `2Σ bᵢζᵢsᵢ ≤ 2(Σ bᵢ²sᵢ)^{1/2}(Σ ζᵢ²sᵢ)^{1/2}`, and
   - `Σ ζᵢ²sᵢ` and the noise term `s′(H∘H)s`. Their means are at most
     `c Σᵢ Var ζᵢ ≤ c‖C‖_op²K` and `c‖H‖_F² ≤ cK`, because
     `E ζᵢ⁴ ≤ c (Var ζᵢ)²`, `E sᵢ² ≤ c` and `E sᵢsₖ ≤ c` under four moments.
     So they are `O_p(K)`, and the cross term is `O_p(√(nK))`.
3. **Replacing `ρ₀` by `ρ̂`.** With `t = ρ̂ − ρ₀ = O_p(n^{−1/2})` (the
   Corollary) and `û₁ = MWy`, `û(ρ̂) = û − tû₁` and `b̂(ρ̂) = b̂ − tHWy`. Here
   `‖û₁‖² = O_p(n)` and `‖HWy‖² = O_p(n)` by A7 and A8, so the change
   `b̂_t = b̂(ρ̂) − b̂` has `‖b̂_t‖ = O_p(1)`. The change `s_t = s(ρ̂) − s` is
   `(s_t)ᵢ = (−2tûᵢ(û₁)ᵢ + t²(û₁)ᵢ²)/Mᵢᵢ`, with
   `‖s_t‖ ≤ c(|t| ‖û‖₄‖û₁‖ + t²‖û₁‖²) = O_p(n^{−1/2} n^{1/4} n^{1/2}) + O_p(1)
   = O_p(n^{1/4})`, because `Σ ûᵢ⁴ = O_p(n)` under four moments. So the
   quadratic part moves by at most `‖Ω‖_op(2‖s‖‖s_t‖ + ‖s_t‖²) =
   O_p(n^{3/4})`. The linear part moves by terms such as
   `|t| Σ b̂ᵢ²|ûᵢ(û₁)ᵢ|/Mᵢᵢ ≤ c|t|(Σ b̂ᵢ²ûᵢ²)^{1/2}(Σ b̂ᵢ²(û₁)ᵢ²)^{1/2}`, which is
   `O_p(n^{−1/2})·O_p(√n)·o_p(n)`, because `Σ b̂ᵢ²(û₁)ᵢ² = o_p(n²)`. To see
   this, write `b̂ = b + ζ`, so `b̂ᵢ² ≤ 2bᵢ² + 2ζᵢ²`:
   - A6 with `‖b‖² = O(n)` (A8, Lemma 2) gives
     `maxᵢ bᵢ² = (maxᵢ bᵢ²/‖b‖²)‖b‖² = o(n)`, so
     `Σ bᵢ²(û₁)ᵢ² ≤ maxᵢ bᵢ² ‖û₁‖² = o(n)·O_p(n) = o_p(n²)`;
   - `ζ = Hε` has `Var ζᵢ ≤ σ̄²‖H‖_op² ≤ c` (Lemma 2) and
     `E ζᵢ⁴ ≤ c(Var ζᵢ)²` (step 2), so `Σᵢ ζᵢ⁴ = O_p(n)` and
     `maxᵢ ζᵢ² ≤ (Σᵢ ζᵢ⁴)^{1/2} = O_p(√n)`. Hence
     `Σ ζᵢ²(û₁)ᵢ² ≤ maxᵢ ζᵢ² ‖û₁‖² = O_p(n^{3/2}) = o_p(n²)`.

   The other term is `Σ (2b̂ᵢ(b̂_t)ᵢ + (b̂_t)ᵢ²)sᵢ`, which is
   `O_p(√n)·O_p(maxᵢ sᵢ)^{1/2} + O_p(maxᵢ sᵢ) = O_p(n^{3/4})`, since
   `maxᵢ sᵢ = O_p(√n)` when `E sᵢ² ≤ c`. All of these are `o_p(n)`. ∎

**Proposition 2′ (the exact condition; proved).** At `ρ₀`, assume A1 with four
moments, A2–A6, A8 and `K/n → 0`, but **not A10**. Let

    𝔅ₙ = Σᵢ bᵢ²(E sᵢ − σᵢ²) = Σᵢ bᵢ² Σ_{j≠i} (Mᵢⱼ²/Mᵢᵢ)(σⱼ² − σᵢ²).

Then `V̂ − V = 𝔅ₙ + o_p(n)`, so `V̂/V → 1` in probability if and only if
`𝔅ₙ = o(n)`. This holds under A10, since `|𝔅ₙ| ≤ (σ̄² − σ̲²)Σᵢbᵢ²hᵢᵢ`, and without
it when the variances are equal, since then `𝔅ₙ = 0`.

*Proof.* `E sᵢ = ΣⱼMᵢⱼ²σⱼ²/Mᵢᵢ`, and `ΣⱼMᵢⱼ² = Mᵢᵢ`. Only the first two pieces of
step 2 change; together they are `Σbᵢ²sᵢ − Σbᵢ²σᵢ²`. `Σbᵢ²sᵢ = ε′MD_bMε` with
`D_b = Diag(bᵢ²/Mᵢᵢ)`, whose mean is `Σbᵢ²σᵢ² + 𝔅ₙ` and whose variance is at most
`c‖MD_bM‖_F² ≤ c‖D_b‖_F² ≤ c maxᵢbᵢ²‖b‖² = o(n²)`. `V` is of exact order `n` by A5, A8 and
Lemma 2. ∎

**A10 cannot simply be dropped.** Take `m` blocks of three units, whose single
neighbours are units 2, 1 and 1 of the block, and `m²` reciprocal pairs. `B`
holds the block indicators, `f = √(n/m)` on the blocks, and the variances are
`(4, 1, 4)` on a block and 1 elsewhere. Everything but A10 holds, `𝔅ₙ = −n/4` and
`V/n → 4`, so `V̂/V → 15/16` and the nominal 95% set covers 0.9423 in the limit. In
`tc_variance.jl` it covers 0.942 at n = 230, 860 and 1890, and 0.949 to 0.951 with
equal variances.

`tc_variance.jl` checks this proposition, its counterexample, the next corollary and the
bound that gives A5 from `W`, numerically.

**Corollary 2′ (every variance pattern at once; proved).** Proposed in the author's review of
2027-01-02; the forms (b) and (c) and the examples were added here. Let `q = b∘b`,
`R = Diag(M)⁻¹(M∘M)`, `a = (R′ − I)q` and `cᵢ = bᵢ²/Mᵢᵢ`, the diagonal of `D_b`. Then `𝔅ₙ = a′σ²`, and:
- (a) over all `σᵢ² ∈ [σ̲², σ̄²]`, `max|𝔅ₙ| = ½(σ̄² − σ̲²)‖a‖₁`, and it is attained;
- (b) `aⱼ = Σᵢ Mᵢⱼ²(cᵢ − cⱼ)`. So `−a` is the Laplacian of the graph with weights
  `Mᵢⱼ²`, applied to `c`, and `𝔅ₙ = ½Σᵢⱼ Mᵢⱼ²(cᵢ − cⱼ)(σⱼ² − σᵢ²)`;
- (c) `𝔅ₙ = 0` for every variance vector if and only if `bᵢ²/Mᵢᵢ` is constant on each
  connected component of that graph;
- (d) let `σ̲² < σ̄²` be fixed. Under Proposition 2′'s conditions, `V̂/V → 1` in probability uniformly over
  errors that satisfy A1 with four moments, the same `σ̲²`, `σ̄²` and a moment bound that normal errors meet, if and
  only if `‖a‖₁ = o(n)`.

*Proof.* `𝔅ₙ = q′(R − I)σ² = a′σ²`. (a) `ΣⱼMᵢⱼ² = Mᵢᵢ` gives `R1 = 1`, so `1′a = 0`. So subtracting
`½(σ̄² + σ̲²)` from every `σᵢ²` leaves `𝔅ₙ` unchanged, and what remains is at most
`½(σ̄² − σ̲²)` in size. That is the bound, and `σ̄²` where `aᵢ > 0` with `σ̲²` elsewhere
attains it. (b) `(R′q)ⱼ = ΣᵢMᵢⱼ²cᵢ` and `qⱼ = cⱼMⱼⱼ = cⱼΣᵢMᵢⱼ²`. The double sum follows by symmetry. (c) By (a) this says
`a = 0`. Then `0 = c′a = −½ΣMᵢⱼ²(cᵢ − cⱼ)²`, so `c` is constant on components; the converse is (b). (d) None of A2–A6, A8 and `K/n → 0` involves the
variances. Uniform convergence is convergence along every sequence of error laws in the
class. Along each, Proposition 2′ applies and gives `V̂/V → 1` if and only if `𝔅ₙ = o(n)`. If `‖a‖₁ = o(n)`, (a) makes that
true of every sequence. If not, the maximising variances with normal errors give a
sequence where it fails. ∎

- **It is sharper than A10.** `‖a‖₁ ≤ Σᵢqᵢ Σⱼ|Rᵢⱼ − 1{i = j}| = 2Σᵢbᵢ²hᵢᵢ`, so A10 implies
  (d)'s condition. The converse fails: take blocks of four units whose single neighbours are
  units 2, 1, 1 and 2, with the block indicators as `B`. Then `b ∝ (1, 1, −1, −1)` on a
  block and `c` is constant there, so `𝔅ₙ = 0` for every variance vector, while `Σbᵢ²hᵢᵢ = n/9`.
- **The counterexample above is the worst case for its range.** For it
  `‖a‖₁ = n/6`, so the maximum over `[1, 4]` is `n/4`, which its `(4, 1, 4)` attains. A10's bound gives `n/2`.
- **A reading.** `R` is a reversible Markov matrix, since `MᵢᵢRᵢⱼ = Mᵢⱼ² = MⱼⱼRⱼᵢ`, with stationary
  weights proportional to `Mᵢᵢ`. By (c) no variance pattern can mislead `V̂` when `b∘b`
  is stationary for it on each component.
- **What it does not give.** `a` depends on `b`, so on `f`; a bound that can be computed from the data
  needs an estimate of `b` or a class for `f`. Whether the maximum is known for the linear statistic has not been searched.

**What is already known** (search of 2027-01-02; targeted, not exhaustive). For a
linear statistic the expansion is Cattaneo, Jansson & Newey's (2018) Theorem 3(b):
with their HC2 weights the bias is `𝔅ₙ/n`, with their residualised regressor in
place of `b = M(W − Δ)f`. The equivalence is then immediate, and they note the
case of equal variances. Their Theorem 3(a) has the largest leverage tending to 0
and, for that, `K/n → 0` in an approximately balanced design. Halkiewicz (2026,
arXiv 2607.05215, Lemmas 3.1 and 3.2) bounds the weighted sum of squared residuals
in much the same way. Not found elsewhere: the result with a quadratic part and an
estimated `b`; A10, which lets some leverages stay away from 0; and an explicit
failure with `K/n → 0`. **Not read:** Taşpınar, Doğan & Bera (2019,
doi:10.1080/17421772.2019.1549366), on robust covariance estimates for spatial
autoregressive models, and Chesher & Jewitt (1987, doi:10.2307/1911269). Neither
gap may be passed over in a claim that the extension is new.

**A5 from `W`, for the first step.** When `diag(W) = 0`,
`‖Cs − sym(W)‖_F ≤ c_W(1 + 1/√(1 − h̄))√K`. So with `K/n → 0`, A5 holds if and only if
`liminf ‖sym(W)‖_F²/n > 0`. The proof is in the reader's note (Lemma 2 there).
Proposition 5 treats the other moment matrix.

**What the proof says about the measurements.** The remainders are of order
`√(K/n)` relative to `V` in the worst case, and the measured bias at
K/n ≈ 0.05 (0.990–1.042 in all the designs above) is smaller than that. The
proof does not cover `K/n → θ > 0`, where `Σ √hᵢᵢ ≍ n` and the bias
measured above stays. The conjecture asked for eighth moments; consistency
needs only four. The eighth would be needed for a rate, or for the variance
of `V̂`.

**The CJN version.** With `s = (M∘M)⁻¹û²` the same steps go through if
`‖(M∘M)⁻¹‖_∞` is bounded, which Cattaneo, Jansson & Newey obtain from
`maxᵢ hᵢᵢ < 1/2`; then `E s = σ²` exactly, the `νᵢ` have mean zero, and A10
is not needed. That condition is stronger than A3, and the designs above
(leverage up to 0.94) do not satisfy it, although CJN measured well there
at K/n ≤ 0.11.

**Coverage of `ρ̂` with each `V̂` (`tc_coverage_vhat.jl`).** The exact-diagonal
TC-CFE at its feasible root, with `ρ₀ = 0.4`, in `tc_vhat_lo_hat.jl`'s
hat-basis design: smooth and rough variances, normal and `χ²₃` errors, both
signal strengths, K/n from 0.06 to 0.25, R = 1000 per cell (Monte Carlo SE
0.007). A negative `V̂` counts as not covering.

| `V̂` | weak signal, K/n ≤ 0.19 | weak, K/n = 0.25 | strong signal, K/n ≤ 0.19 | strong, K/n = 0.25 |
|---|---|---|---|---|
| oracle | 0.945–0.963 | 0.950–0.961 | 0.945–0.963 | 0.953–0.964 |
| HC2 (coded) | 0.940–0.966 | 0.956–0.968 | 0.945–0.958 | 0.953–0.965 |
| leave-one-out | 0.934–0.955 | 0.937–0.950 | 0.929–0.950 | 0.906–0.936 |
| CJN | 0.932–0.953 | 0.911–0.940 | 0.943–0.957 | 0.950–0.958 |

- **HC2, the coded estimator, has the best coverage**, within 0.94–0.97
  everywhere. Its upward bias in `V̂` (up to 21% under rough variances)
  moves coverage by at most 1.6 points above the oracle's, because the
  standard error is the square root of `V̂` and the tail is thin there.
- **Leave-one-out under-covers with a strong signal** (0.906–0.936 at
  K/n = 0.25), with `V̂ < 0` in up to 15 of 1000 replications.
- **CJN under-covers at K/n = 0.25 with a weak signal** (0.911–0.940),
  with `V̂ < 0` in up to 13 replications; elsewhere it is 0.932–0.958.
- **The power check works only for smooth variances.** The homoskedastic
  `V̂` covers 0.869–0.921 there (weak signal), but 0.95–0.97 under rough
  variances: rough variances that are unrelated to location average out in
  `V`, so a pooled `σ̂²` is nearly right for this statistic. That is a fact
  about this `V`, not a failure of the check.

So for inference the conservative HC2 estimator is the safe choice in these
designs, and the estimators that remove its bias in `E V̂` pay for it in
variance and in under-coverage. A bias correction is worth building only
if it keeps HC2's coverage.

**The exact bias of CJN's quadratic part (proved; `tc_cjn_bias.jl`).** With
`s = Λû²`, `Λ = (M∘M)⁻¹` and `Ω = Cs∘Cs`, at `ρ₀`:

    E[2s′Ωs] − 2σ²′Ωσ² = 4 tr(ΩΛ[(MΣM)∘(MΣM)]Λ),   for any error law.

*Proof.* `E s = σ²`, so the left side is `2 tr(Ω Cov s)`, with
`Cov s = Λ Cov(û²) Λ`. For `û = Mε` with independent `εₖ`,
`Cov(ûᵢ², ûⱼ²) = 2(MΣM)ᵢⱼ² + Σₖ Mᵢₖ²Mⱼₖ²κₖ`, where `κₖ` is the fourth
cumulant. The second part is `(M∘M)Diag(κ)(M∘M)`, so it contributes
`Λ(M∘M)Diag(κ)(M∘M)Λ = Diag(κ)` to `Cov s`, and `tr(Ω Diag(κ)) = 0`
because `diag Ω = 0`. ∎

So the "Gaussian" correction in `tc_vhat.jl` is in fact distribution-free
for the quadratic part. It failed there because the leverage reached 1. In
the hat-basis design (R = 1000):

- **The formula is exact.** The predicted ratio `1 + bias/Vq` falls from
  0.993–0.995 at K/n = 0.06 to 0.888–0.940 at K/n = 0.25, and the simulated
  mean matches it in all 24 cells (`|z|` ≤ 1.8). The `χ²₃` cells, where
  `κ ≠ 0`, match as well as the normal ones, which checks that the cumulant
  term cancels. Power: the same test separates the uncorrected mean from 1,
  for example 0.964 at K/n = 0.19 with rough variances, a `z` of −5.4.
- **A plug-in correction works up to K/n = 0.19.** Subtracting
  `4 tr(ΩΛ[(MΣ̂M)∘(MΣ̂M)]Λ)` with `Σ̂ = Diag(s)` gives 0.986–1.015 at
  K/n ≤ 0.19 (`|z|` ≤ 2.0), at no cost in sd. At K/n = 0.25, where the
  leverage reaches 0.94, it fails: 0.52–0.92, `z` from −5 to −28. There the
  plug-in `(MΣ̂M)ᵢⱼ²` carries its own bias, which involves `σₖ⁴` and so
  cannot be removed from one observation per unit.
- This corrects only the quadratic part; the next paragraph does the linear
  part.

**The exact bias of CJN's linear part (proved; `tc_cjn_lin.jl`).** At `ρ₀`,
`b̂ = b + ζ` with `ζ = Hε`, `H = MWP_B` (the notation table's `H` for this
check's moment `A = MW + MDM`), and the noise term is
`noiseᵢ = Σₖ Hᵢₖ²sₖ`. Write `𝒳 = (MΣM)∘(MΣM)`. Then

    E Σᵢ(b̂ᵢ² − noiseᵢ)sᵢ − Σᵢ bᵢ²σᵢ²
        = 2Σᵢ bᵢHᵢᵢμ₃ᵢ + 2Σᵢₖ Λᵢₖ(HΣM)ᵢₖ² − 2Σᵢ[(H∘H)Λ𝒳Λ]ᵢᵢ,

the skewness, cross and noise terms.

*Proof.* For linear forms `Υ₁ = α′ε` and `Υ₂ = ψ′ε` in independent `ε`,
`E[Υ₁Υ₂²] = Σₗ αₗψₗ²μ₃ₗ` and
`E[Υ₁²Υ₂²] = E Υ₁² E Υ₂² + 2(E Υ₁Υ₂)² + Σₗ αₗ²ψₗ²κₗ`. With `Υ₁ = ζᵢ`, `Υ₂ = ûₖ`
and `Λ(M∘M) = I`:
- `E[ζᵢsᵢ] = Σₖ Λᵢₖ Σₗ HᵢₗMₖₗ²μ₃ₗ = Hᵢᵢμ₃ᵢ`;
- `E[ζᵢ²sᵢ] = σᵢ² Var ζᵢ + 2Σₖ Λᵢₖ(HΣM)ᵢₖ² + Hᵢᵢ²κᵢ`, since
  `Σₖ Λᵢₖ E ûₖ² = σᵢ²`;
- `E[noiseᵢsᵢ] = Σₖ Hᵢₖ²(σₖ²σᵢ² + Cov(sₖ, sᵢ))`, where
  `Cov s = 2Λ𝒳Λ + Diag(κ)` from the previous proof, which gives
  `σᵢ² Var ζᵢ + 2[(H∘H)Λ𝒳Λ]ᵢᵢ + Hᵢᵢ²κᵢ`.

The `Var ζᵢ` and `κᵢ` terms cancel between the last two. ∎

The cross term vanishes under homoskedasticity, since then
`HΣM = σ²MWP_BM = 0`. The noise term does not: `Λ𝒳Λ = σ⁴Λ` there. The skewness term needs a
per-unit `μ₃ᵢ`, which one observation cannot estimate, so the correction
below leaves it out.

Results (hat basis, smooth and rough variances, normal and `χ²₃` errors,
both signal strengths, R = 1000, at `ρ₀`):
- **The formula is exact.** The simulated linear part matches the prediction
  in all 32 cells (`|z|` ≤ 2.0). The noise term is the large one: up to
  −0.275 of the linear part at K/n = 0.25 with smooth variances and a weak
  signal. The skewness term is at most 0.072 and the cross term at most
  0.025.
- **The full plug-in correction** subtracts both parts' bias formulas with
  `Σ` replaced by `Diag(s)`. At K/n ≤ 0.19 it gives E V̂/V of 0.984–1.013
  (`|z|` ≤ 2.1), against plain CJN's 0.960–1.007 (`z` down to −5.6), at no
  visible cost in sd.
- **At K/n = 0.25 it makes things worse:** 0.789–0.982, against plain CJN's
  0.839–0.992. The plug-ins carry second-order bias there, where the
  leverage reaches 0.94.

**Coverage with the corrected CJN (`tc_coverage_cjnc.jl`).** The same design,
seeds and estimator as `tc_coverage_vhat.jl`; its oracle, HC2 and plain-CJN
columns repeat that script's in all 32 cells, digit for digit.

| `V̂` | K/n ≤ 0.19, both signals | weak signal, K/n = 0.25 | strong signal, K/n = 0.25 |
|---|---|---|---|
| oracle | 0.945–0.963 | 0.950–0.961 | 0.953–0.964 |
| HC2 (coded) | 0.940–0.966 | 0.956–0.968 | 0.953–0.965 |
| CJN | 0.932–0.957 | 0.911–0.940 | 0.950–0.958 |
| CJN, both parts corrected | 0.935–0.958 | 0.875–0.916 | 0.948–0.956 |

The correction moves coverage by at most 0.5 points where it removes the
bias in `E V̂`, and costs up to 3.6 points, with `V̂ < 0` in up to 36 of 1000
replications, at K/n = 0.25 with a weak signal.

**Step 2's conclusion.** In these designs, the coded HC2 `V̂` is the one to
use. It is consistent when K/n → 0 (Proposition 2), and it covers
0.94–0.97 in every cell measured up to K/n = 0.25, with leverage up to 0.94.
Its upward bias in `E V̂`, up to 21% when the quadratic part dominates and
the variances are rough, costs at most 1.6 points of over-coverage. The
alternatives that remove that bias (leave-one-out, CJN, CJN corrected) do
so at the cost of variance, and under-cover where HC2 does not. The exact
bias formulas for CJN are proved and checked, but they do not give a better
interval. What these designs do not cover: K/n above 0.25, which a basis
with bounded leverage cannot reach at n = 900; other `W`; and `n` other than
900. The next check covers those.

**Other `W`, other `n`, K/n up to 0.30 (`tc_coverage_robust.jl`).** The
same estimator and HC2 `V̂`, with the weak signal, normal errors, smooth and
rough variances, `ρ₀` = 0.4 and R = 1000, over:
- four `W`: kNN with k = 6 and k = 20, rook contiguity on a regular grid,
  and a distance band (inverse-distance weights within the radius that
  gives 10 neighbours on average, so the count varies);
- n = 400, 900 and 1600;
- K/n ≈ 0.05, 0.11, 0.19 and 0.30.

The locations are stratified: one per cell of a √n × √n grid, jittered
within it. With uniform locations the hat basis had units with leverage 1
at n = 1600, so these draws differ from the n = 900 design above. Six
designs with `max hᵢᵢ` > 0.99 (K/n = 0.29 at n = 900, for the three
`W` on random locations and both variances) were skipped as outside A3.
That leaves 90 cells.

| | cells | HC2 coverage | oracle coverage |
|---|---|---|---|
| `sd(ρ̂)` < 0.39 | 83 | 0.930–0.966 | 0.931–0.964 |
| `sd(ρ̂)` ≥ 0.39 | 7 | 0.852–0.942 | 0.869–0.928 |
| all | 90 | HC2 − oracle: −0.026 to +0.018 | |

- **HC2 tracks the oracle everywhere**, within −2.6 to +1.8 points. No
  `V̂` was negative. Where coverage fails, the oracle fails as well, so the
  failure lies in the first-order approximation, not in `V̂`.
- **The failures are weak identification.** All seven cells with an oracle
  coverage below 0.93 have `sd(ρ̂)` ≥ 0.39; the largest `sd(ρ̂)` among the
  other 83 is 0.35. Six are kNN-20 at n = 400 or the distance band at
  n = 400, K/n = 0.30, and one is kNN-20 at n = 1600, K/n = 0.30. There
  `‖Cs‖_F²` is 1.6–14, `ρ̂` is biased down by 0.08–0.26 (probably because
  the root is confined to (−1, 1); not checked), and the interval is
  ±0.8 to ±1.1 wide. The 0.39 split is read
  off these results, not derived. A dense `W` with small `n` is where
  this happens: kNN-20 at n = 400 has `‖Cs‖_F²/n` = 0.004–0.021, against
  0.045–0.23 for kNN-6 and rook. An interval as wide as that should be read
  as "ρ is not identified here", not as a 95% statement.
- **K/n = 0.30 is fine when the leverage stays bounded.** Rook, whose grid
  basis has `max hᵢᵢ` 0.89–0.93, covers 0.949–0.963 at K/n = 0.30 for all
  three `n`. kNN-6 at n = 1600 covers 0.936 and 0.951 there, though `d̄`
  is large (`‖Cs‖_F²/n` jumps to 0.19, `sd(ρ̂)` to 0.30 under rough
  variances).
- **n = 1600 is slightly low with kNN-6 and rough variances** (oracle
  0.931–0.939, HC2 0.936–0.944), and so is rook with smooth variances at
  K/n = 0.05 (oracle 0.932, HC2 0.930). The oracle is low by the same
  amount, so this is the first-order approximation too.
- **Power check.** The homoskedastic `V̂` covers 0.811–0.986 under smooth
  variances in the 83 identified cells, and 0.858–0.967 under rough ones.
  As above, it fails mainly where the variance has a spatial pattern.

So step 2's conclusion holds for these `W` and `n` and up to K/n = 0.30:
HC2 covers as well as the oracle does, within 2.6 points. What it cannot fix
is weak identification, which shows as a large `sd(ρ̂)` and a small
`‖Cs‖_F²`. Proposition 6 fixes that with a different interval.

**Proposition 6 (an interval that does not need identification; proved).**
Let `V̂(ρ)` be the HC2 `V̂` evaluated at a candidate `ρ` (its `sᵢ`, `b̂` and
noise term computed from `y₀(ρ)`). Define the test-inversion set

    CS = {ρ ∈ (−1, 1) : g(ρ)² ≤ 1.96² V̂(ρ)}.

Assume A1 with four moments, A2–A8, A10 and K/n → 0, but **not A9**. Then
`P(ρ₀ ∈ CS) → 0.95`.

*Proof.* `ρ₀ ∈ CS` if and only if `g(ρ₀)²/V̂(ρ₀) ≤ 1.96²`. Theorem 1 gives
`g(ρ₀)/√V → N(0, 1)` from A1–A6 alone; its proof never uses `J`. Steps 1
and 2 of Proposition 2 give `V̂(ρ₀)/V → 1` at `ρ₀` itself. They use A5
(`V ≥ cn`), A6, A8, A10 and Lemma 2, but neither A9 nor the root; step 3,
which moves from `ρ₀` to `ρ̂`, is not needed. Slutsky's lemma finishes. ∎

This is the Anderson–Rubin device (Anderson & Rubin, 1949), in the form
Stock & Wright (2000) give for GMM with weak identification: test each `ρ`
with the moment itself, and keep the `ρ` that are not rejected. (Both papers
are cited from their standard use; neither has been read for this note.) The Wald
interval `ρ̂ ± 1.96√V̂/|g′(ρ̂)|` needs `J/√V → ∞` (A9), through the
Corollary. `CS` does not, so its coverage holds however small `J` is.
`CS` is cheap to compute. `g` is quadratic in `ρ`. `V̂(ρ)` is
an exact quartic in `ρ`, because `sᵢ(ρ) = (û₀ − ρû₁)ᵢ²/Mᵢᵢ` is quadratic,
`b̂(ρ)` is linear and the noise term is linear in `s`. So `CS` is the set
where a quartic polynomial is non-negative. It can be an interval, a union
of intervals, or the whole range, and the last means the data say nothing
about `ρ`.

**Numerical check (`tc_ar.jl`).** The seven weakly identified cells of
`tc_coverage_robust.jl` and six well-identified controls, with normal and
`χ²₃` errors, R = 1000. Once per cell, the quartic is checked against `V̂`
computed directly, at `ρ̂` and `ρ₀`; it agrees to within 1.1 × 10⁻¹⁵ in
every cell.

| cells | Wald, HC2 | `CS`, HC2 | `CS`, true σ² | mean length of `CS` |
|---|---|---|---|---|
| weak, normal (7) | 0.852–0.942 | 0.956–0.978 | 0.941–0.975 | 1.05–1.46 |
| weak, `χ²₃` (7) | 0.841–0.963 | 0.938–0.981 | 0.928–0.962 | 1.04–1.45 |
| controls, normal (6) | 0.936–0.953 | 0.947–0.956 | 0.947–0.955 | 0.23–1.05 |
| controls, `χ²₃` (6) | 0.937–0.962 | 0.945–0.961 | 0.940–0.951 | 0.24–1.05 |

- **`CS` covers where the Wald interval fails.** In the weak cells the
  Wald interval covers as little as 0.841, and `CS` covers 0.938–0.981.
  The over-coverage up to 0.98 is HC2's upward bias at `ρ` far from `ρ₀`;
  with the true `σ²` it is 0.928–0.975.
- **`CS` costs nothing where identification is strong.** In the controls
  its mean length equals the Wald interval's: 0.335 against
  2 · 1.96 · sd(ρ̂) = 0.325 for kNN-6 at n = 900, and 0.230 against 0.220
  for rook. That is the power check: a set that always covered by being
  wide would fail it.
- **`CS` says when `ρ` is not identified.** In the weak cells it is 1.0–1.5
  long out of 1.98, and it reaches both ends of (−0.99, 0.99) in up to 9% of
  replications (kNN-20, n = 400, K/n = 0.30). `CS` was one interval in every
  replication of every cell, although the proposition allows a union.
- **Non-normal errors.** With `χ²₃` errors, `CS` covers 0.938–0.981 in the
  weak cells and 0.945–0.961 in the controls. The lowest, 0.938, is
  kNN-20 at n = 400, K/n = 0.30, where `‖Cs‖_F²` = 1.5.

So `CS` should be reported with, or in place of, the Wald interval. It needs
no more computation than `V̂` at three vectors, and it is valid without A9.
The weak-identification diagnostic asked for in item 3 of "Still to do" is
then not needed for validity: a wide `CS` is the diagnostic.

**`CS` over the whole grid, with normal and `χ²₃` errors
(`tc_coverage_robust.jl`, argument `chisq`).** The robustness grid was rerun
with `CS` added, under both laws. With normal errors the Wald columns
reproduce the earlier run exactly, since the seeds are the same.

| errors | cells | Wald, HC2 | Wald, oracle | `CS`, HC2 |
|---|---|---|---|---|
| normal | 83 with `sd(ρ̂)` < 0.39 | 0.930–0.966 | 0.931–0.964 | 0.932–0.992 |
| normal | 7 with `sd(ρ̂)` ≥ 0.39 | 0.852–0.942 | 0.869–0.928 | 0.956–0.978 |
| `χ²₃` | 84 with `sd(ρ̂)` < 0.39 | 0.934–0.973 | 0.933–0.963 | 0.942–0.991 |
| `χ²₃` | 6 with `sd(ρ̂)` ≥ 0.39 | 0.841–0.914 | 0.845–0.918 | 0.938–0.970 |

- **Non-normal errors change nothing.** With `χ²₃` errors the Wald interval
  fails in the same six weakly identified cells, and `CS` covers 0.938 or
  more in all 90. HC2 stays within −2.3 to +3.2 points of the oracle. One
  cell had a negative `V̂` (2 of 1000; kNN-20, n = 400, K/n = 0.04).
- **`CS` never under-covers by more than 1.8 points.** Its lowest values,
  0.932 and 0.934 with normal errors, are at n = 1600 (rook, smooth
  variances, K/n = 0.05; kNN-6, rough, K/n = 0.11), where the Wald interval
  and the oracle are low by the same amount.
- **`CS` over-covers where the leverage is near 0.95.** At n = 1600, K/n =
  0.30, rough variances, the three `W` on random locations (`max hᵢᵢ` =
  0.949) give `CS` 0.978–0.992 under both laws; rook at the same K/n
  (`max hᵢᵢ` = 0.93) gives 0.959. The likely cause, not measured here, is
  HC2's upward bias, applied at every candidate `ρ`. It is conservative,
  not invalid.
- **Length.** In the identified cells the mean length of `CS` is 0.63–1.16
  times `2 · 1.96 · sd(ρ̂)`. Below 1 means `CS` is shorter than a Wald
  interval with the true sd. A likely reason, not checked, is heavy tails
  in `ρ̂`, which inflate its sd but not `CS`.

So `CS` covers at least as well as the Wald interval in every one of the
180 cells, within Monte Carlo error (it is at most 0.5 points lower, against
an SE of 0.7), and much better where `ρ` is weakly identified.

## The test-inversion set when K/n → θ > 0 (started 2026-11-24)

Proposition 6 assumes `K/n → 0` only for `V̂(ρ₀)/V → 1` (Proposition 2's
steps 1 and 2). Its other input, Theorem 1, allows `K/n → θ ∈ [0, 1)`, and
the set uses no root. So `CS` covers asymptotically if `V̂(ρ₀)/V → 1`, and
at least at its level if `V̂(ρ₀) ≥ V(1 + o_p(1))`. The question is
therefore the HC2 `V̂` at `ρ₀` alone. Lemma 7 gives its exact mean for any
error law.

**Lemma 7 (the exact bias of the HC2 `V̂` at `ρ₀`; proved).** Let
`y₀ = f + ε` with `f ∈ span(B)` (A4), independent errors with variances
`σᵢ²`, third moments `μ₃ᵢ` and fourth cumulants `κᵢ`. Let `C` be any fixed
matrix with `diag C = 0` and `CP_B = 0`, `Cs = (C + C′)/2`, `Ω = Cs∘Cs`,
`b = C′f`, and `V = 2σ²′Ωσ² + Σᵢbᵢ²σᵢ²`. Let

    V̂ = 2s′Ωs + Σᵢ(b̂ᵢ² − noiseᵢ)sᵢ,   sᵢ = ûᵢ²/Mᵢᵢ,   û = My₀,   b̂ = Hy₀,
    H = (C + C′)P_B,   noiseᵢ = Σₖ Hᵢₖ²sₖ,

which is `root_rho`'s `V̂` at `ρ₀`. Write `D = Diag(M)`, `Σ = Diag(σ²)`,
`𝒳 = (MΣM)∘(MΣM)`, `𝒦 = (M∘M)Diag(κ)(M∘M)`, `σ̄² = D⁻¹(M∘M)σ²` and
`Γ = D⁻¹(2𝒳 + 𝒦)D⁻¹`. Then:

(a) `g(ρ₀) = y₀′Cy₀ = b′ε + ε′Cε`, and `Var g = V` for every error law.

(b) `E s = σ̄²` and `Cov s = Γ`.

(c) `E V̂ − V = Q₁ + Q₂ + Q₃ + L₁ + L₂ + L₃ + L₄ + L₅`, where

    Q₁ = 2σ̄²′Ωσ̄² − 2σ²′Ωσ²                  (the mean shift of s)
    Q₂ = 4 tr(Ω D⁻¹𝒳D⁻¹) ≥ 0                  (the covariance of s, Gaussian part)
    Q₃ = 2 tr(Ω D⁻¹𝒦D⁻¹)                      (the covariance of s, cumulant part)
    L₁ = Σᵢ bᵢ²(σ̄ᵢ² − σᵢ²)
    L₂ = 2Σᵢ bᵢ [(H∘M∘M)μ₃]ᵢ / Mᵢᵢ             (skewness)
    L₃ = Σᵢ [2(HΣM)ᵢᵢ² + ((H∘H∘M∘M)κ)ᵢ] / Mᵢᵢ  (cross)
    L₄ = Σᵢₖ Hᵢₖ² σ̄ᵢ²(σₖ² − σ̄ₖ²)               (the noise term's mean)
    L₅ = −Σᵢₖ Hᵢₖ² Γᵢₖ                          (the noise term's covariance)

(d) Under homoskedasticity, `σ̄² = σ²`, so `Q₁ = L₁ = L₄ = 0`, and
`HΣM = σ²HM = 0` because `P_BM = 0`, so `L₃` keeps only its `κ` part. With
normal errors, then, `E V̂ − V = Q₂ + L₅`. The measurements below show that
`Q₂` and `L₅` grow with `K/n`; that they have non-zero limits when
`K/n → θ > 0` is not proved.

*Proof.* (a) `Cf = CP_Bf = 0`, so
`g = (f + ε)′C(f + ε) = f′Cε + ε′Cε = b′ε + ε′Cε`, with `b = C′f`. Since `diag C = 0`, `Var(ε′Cε) = 2σ²′Ωσ²` for
any law, and `Cov(b′ε, ε′Cε) = Σᵢ bᵢCᵢᵢμ₃ᵢ = 0`.
(b) `û = Mε`, since `Mf = 0`. So `E ûᵢ² = Σₖ Mᵢₖ²σₖ²`, and, for independent
errors,
`Cov(ûᵢ², ûⱼ²) = 2(MΣM)ᵢⱼ² + Σₖ Mᵢₖ²Mⱼₖ²κₖ` (THEORY.md's CJN paragraphs).
Divide by `MᵢᵢMⱼⱼ`.
(c) The quadratic part: `E 2s′Ωs = 2(E s)′Ω(E s) + 2 tr(Ω Cov s)`, and
(b) gives `Q₁ + Q₂ + Q₃` beyond `2σ²′Ωσ²`. The linear part: `Hf = (C + C′)f
= b`, so `b̂ = b + ζ` with `ζ = Hε`. For linear forms `Υ₁ = α′ε` and
`Υ₂ = ψ′ε`, `E[Υ₁Υ₂²] = Σₗ αₗψₗ²μ₃ₗ` and
`E[Υ₁²Υ₂²] = EΥ₁² EΥ₂² + 2(EΥ₁Υ₂)² + Σₗ αₗ²ψₗ²κₗ`. With `Υ₁ = ζᵢ` and
`Υ₂ = ûᵢ`, `EΥ₁Υ₂ = (HΣM)ᵢᵢ`, so
- `E[b̂ᵢ²sᵢ] = bᵢ²σ̄ᵢ² + 2bᵢ[(H∘M∘M)μ₃]ᵢ/Mᵢᵢ + Var ζᵢ σ̄ᵢ² +
  [2(HΣM)ᵢᵢ² + ((H∘H∘M∘M)κ)ᵢ]/Mᵢᵢ`;
- `E[noiseᵢsᵢ] = Σₖ Hᵢₖ²(σ̄ₖ²σ̄ᵢ² + Γₖᵢ)`.

With `Var ζᵢ = Σₖ Hᵢₖ²σₖ²`, the difference of the two, summed over `i` and
less `Σᵢbᵢ²σᵢ²`, is `L₁ + … + L₅`.
(d) Under homoskedasticity, `(M∘M)σ² = σ²diag(M)` because `Σₖ Mᵢₖ² = Mᵢᵢ`,
so `σ̄² = σ²`. With normal errors `κ = 0` and `μ₃ = 0`, and
`HΣM = 0`, as above. ∎

Every term can be computed from the design, `f` and the error law, so the
lemma can be checked exactly.

**Numerical check (`tc_hc2_bias.jl`).** The design is a jittered 30 × 30
grid (`n` = 900, each point uniform in its own cell), so that the hat
basis's leverage stays below 1 for longer. It uses kNN-6 `W`, the basis
`[tensor hats k × k, x]` and Jin & Lee's `C(ρ₀)`, with `f = x + a·P_Bg`
(`a` = 1 and 4, so A4 holds). The variances are constant, smooth or rough
(iid log-normal). The errors are normal, standardised `χ²₃` (`κ > 0`) or
uniform (`κ < 0`). R = 1000 per cell, 72 cells.
- **The formula is exact.** The simulated `E V̂/V` matches `1 + bias/V` with
  `|z|` ≤ 2.2 in 71 cells. The 72nd (`k = 9`, smooth, `χ²₃`, `a = 1`) had
  `z = −4.0`. Rerun with R = 20000 and a new seed, it gives 1.0305 against
  the predicted 1.0301 (`z` = +0.1), with an sd of 0.402 against 0.341 at
  R = 1000. The degree-4 statistic has heavy tails, and R = 1000 had
  understated its standard error.
- **Power: the old conjecture is false.** "Step 2" conjectured that `V̂` is
  consistent under homoskedasticity when `K/n → θ > 0`. Omitting `Q₂` from
  the prediction is rejected, at `z` up to 18. Under homoskedastic normal
  errors, `Q₂/V` grows with `K/n`, and `L₅` offsets part of it:

  | K/n (max leverage) | `Q₂/V` | `L₅/V` | `E V̂/V`, all 18 cells | `CS` at `ρ₀` | oracle |
  |---|---|---|---|---|---|
  | 0.09 (0.50) | 0.005 | −0.001 | 0.994–1.060 | 0.931–0.963 | 0.932–0.961 |
  | 0.19 (0.78) | 0.010–0.011 | −0.004 | 0.992–1.107 | 0.934–0.964 | 0.931–0.966 |
  | 0.29 (0.95) | 0.017–0.020 | −0.009 to −0.010 | 0.990–1.164 | 0.945–0.963 | 0.941–0.961 |
  | 0.40 (0.999) | 0.026–0.033 | −0.015 to −0.020 | 0.991–1.203 | 0.938–0.971 | 0.933–0.961 |

  At `k = 21` (K/n = 0.49) some leverage is 1, so `sᵢ` is undefined, and the
  script skips the basis. This is the obstruction proved in "Leverage 1
  rules out any estimate free of `f`".
- **HC2 is not conservative everywhere.** `E V̂/V` is below 1 only with
  uniform errors and constant or smooth variances, and never below 0.990.
  There `Q₃` (the sign of `κ`) and `L₅` outweigh `Q₂`. It is largest, up to
  1.20, with rough variances and `χ²₃` errors, where `Q₃` adds up to 0.13.
- **`CS` at `ρ₀` covers 0.931–0.971.** The oracle, with the true `V`, covers
  0.931–0.966 in the same cells. The two lowest (constant variances,
  uniform errors, `a = 4`) are just as low with the true `V`. So at
  `n` = 900 the departures come from the normal approximation, not from
  `V̂`.

**What this means for a theorem.** `V̂(ρ₀)` is not consistent when
`K/n → θ > 0`. Its relative bias `β_V = (E V̂ − V)/V` has a limit that
Lemma 7 makes explicit and that is not 0. What can be proved is the
coverage that follows from that limit. If `V̂(ρ₀) − E V̂(ρ₀) = o_p(n)` (a
concentration lemma that is still to be proved for a dense `M`), then

    P(ρ₀ ∈ CS) − [2Φ(1.96√(1 + β_V)) − 1] → 0.

At `β_V = −0.01`, the worst value measured, this is 0.949.

**Lemma 8 (the worst case over error laws, homoskedastic; proved).** In
Lemma 7, let `σᵢ² = σ²` (by scale, `σ² = 1`) and `μ₃ = 0`. Write
`uₖ = (Mᵢₖ²/Mᵢᵢ)ᵢ` and

    Q₂ = 4Σᵢⱼ ΩᵢⱼMᵢⱼ²/(MᵢᵢMⱼⱼ),   L₅ᴳ = −2Σᵢⱼ Hᵢⱼ²Mᵢⱼ²/(MᵢᵢMⱼⱼ),
    cₖ = 2uₖ′Ωuₖ + Σᵢ Hᵢₖ²Mᵢₖ²/Mᵢᵢ − uₖ′(H∘H)uₖ.

These depend on `W`, the basis and `ρ₀` alone. Then:

(a) `E V̂ − V = Q₂ + L₅ᴳ + Σₖ cₖκₖ`, whatever `f`.

(b) For iid errors (one `κ`) with `Σₖcₖ ≥ 0`, and over all `f ∈ span(B)`,

    β_V ≥ β_min = min(0, Q₂ + L₅ᴳ − 2Σₖcₖ) / (2Σᵢⱼ Ωᵢⱼ),

with equality at `f = 0` and Rademacher (`±σ`) errors.

(c) For unit-specific `κₖ ∈ [−2, κ̄]`, the same holds with `−2Σₖcₖ`
replaced by `−2Σ_{cₖ>0} cₖ + κ̄Σ_{cₖ<0} cₖ`.

*Proof.* (a) Under homoskedasticity Lemma 7(d) gives
`Q₁ = L₁ = L₄ = 0` and `HΣM = 0`. `μ₃ = 0` gives `L₂ = 0`. What remains is
`Q₂`, `Q₃`, the `κ` part of `L₃`, and `L₅`, which splits into its Gaussian
part `L₅ᴳ` and a `κ` part. Here `𝒳 = M∘M`, because `MM = M`, so `Q₂` is as
stated. The three `κ` terms are `Σₖκₖ` times `2uₖ′Ωuₖ`,
`Σᵢ Hᵢₖ²Mᵢₖ²/Mᵢᵢ` and `−uₖ′(H∘H)uₖ`. None of them contains `b`.
(b) Every law has `E ε⁴ ≥ (E ε²)²`, so `κ ≥ −2σ⁴`, with equality only for
the two-point law `±σ`. (a) is linear in `κ` with slope `Σₖcₖ ≥ 0`, so it
is smallest at `κ = −2`. `V = 2Σᵢⱼ Ωᵢⱼ + ‖b‖²`, and the bias does not depend
on `b`, so a negative `β_V` is most negative at `b = 0`, which is `f = 0`.
(c) The same argument, unit by unit. ∎

So under homoskedastic symmetric errors, `β_min` and the coverage it
implies, `2Φ(1.96√(1 + β_min)) − 1`, can be computed before seeing `y`.
Heteroskedasticity and skewness are outside the lemma. They add `Q₁`,
`L₁`, `L₄` (of either sign) and `L₂` (linear in `b`).
`tc_hc2_bias.jl`'s smooth and rough variances gave no bias below −1%.

**Numerical check (`tc_hc2_worst.jl`).** There are ten designs:
- the jittered grid of `tc_hc2_bias.jl`, with `k` = 9, 13, 16, 19;
- uniform random locations, with `k` = 7, 10, 12;
- a 30 × 30 rook lattice, with `k` = 9, 13, 16.

All have `n` = 900, the basis `[hats, x]` and `f = 0`. Each design is
run with Rademacher, uniform and normal errors, at R = 4000.
- **(a) is exact.** Simulated against predicted `E V̂/V`: `|z|` ≤ 1.7 in
  all 30 cells.
- **The power check holds.** In every design the order is Rademacher <
  uniform < normal, so (b)'s minimiser is the one predicted.
- **(b)'s condition holds.** `Σₖcₖ > 0` in every design. Some `cₖ` are
  negative, but their sum is at most 5e-5 of `V`. So (c) with `κ̄ = 20`
  moves `β_min` by at most 0.001.
- **The worst case is small.** `β_min` is −0.004 to −0.023 and grows with
  the leverage:

  | design | K/n | max leverage | `β_min` | coverage bound |
  |---|---|---|---|---|
  | jittered, k = 9 | 0.09 | 0.50 | −0.007 | 0.949 |
  | jittered, k = 16 | 0.29 | 0.95 | −0.021 | 0.948 |
  | jittered, k = 19 | 0.40 | 0.999 | −0.023 | 0.947 |
  | random, k = 12 | 0.16 | 0.93 | −0.015 | 0.948 |
  | rook, k = 16 | 0.29 | 0.89 | −0.013 | 0.948 |

- **`CS` at `ρ₀`** covers 0.936–0.957 and differs from the oracle (the
  true `V`) by −0.004 to +0.008. The lowest cells (0.936 and 0.937, both
  Rademacher at `k = 16`) have oracles of 0.940. So the remaining shortfall
  at `n` = 900 is the normal approximation of `g`, not `V̂`.

So in these designs, the HC2 `V̂`'s bias costs at most 0.003 of coverage,
whatever the symmetric law. `root_rho` reports `β_min` at its final moment
matrix as `vhat_worst_bias`, with the coverage it implies.

**Lemma 9 (the rate of the worst case; proved).** Under Lemma 8's
hypotheses, write `h = diag(P_B)`, `h̄ = maxᵢ hᵢ`, `rᵢ = hᵢ/Mᵢᵢ` and
`V₀ = 2Σᵢⱼ Ωᵢⱼ`. Then

    |β_min| ≤ β̄ = [4‖C′P_B‖_F² + 4(1 + h̄) r′Ωr] / V₀,

and

    β̄ ≤ (K/n) · [4‖C‖² + 4(1 + h̄)h̄‖Ω‖_∞/(1 − h̄)²] / (V₀/n).

So if `‖C‖` and `‖Ω‖_∞` (the largest row sum) are bounded, `h̄ ≤ 1 − δ` and
`V₀ ≥ cn` (A5), then `β_min = O(K/n)`. The bias is of order θ when
`K/n → θ`, and vanishes when `K/n → 0`, as Proposition 2 requires.

*Proof.* At `κ = −2`, Lemma 8(a) gives
`β_min V₀ = Q₂ + L₅ᴳ − 4Σₖuₖ′Ωuₖ − 2Σᵢₖ Hᵢₖ²Mᵢₖ²/Mᵢᵢ + 2Σₖuₖ′(H∘H)uₖ`
when this is negative. The last term is ≥ 0, so drop it.
(i) `M` is positive semi-definite, so `Mᵢₖ² ≤ MᵢᵢMₖₖ`. Hence
`|L₅ᴳ| ≤ 2‖H‖_F²`, and `Σᵢₖ Hᵢₖ²Mᵢₖ²/Mᵢᵢ ≤ Σᵢₖ Hᵢₖ²Mₖₖ ≤ ‖H‖_F²`. Since
`CP_B = 0`, `H = (C + C′)P_B = C′P_B`.
(ii) `Ωᵢᵢ = 0`, so `4Σₖuₖ′Ωuₖ − Q₂ = 4Σ_{i≠j} Ωᵢⱼ(Σₖ Mᵢₖ²Mⱼₖ² − Mᵢⱼ²)/(MᵢᵢMⱼⱼ)`.
For `i ≠ j`, `Mᵢⱼ = −Pᵢⱼ`, and `Σₖ Mᵢₖ²Mⱼₖ² = (Mᵢᵢ² + Mⱼⱼ²)Pᵢⱼ² +
Σ_{k≠i,j} Pᵢₖ²Pⱼₖ²`. Since `Mᵢᵢ² + Mⱼⱼ² ≤ 2`, the bracket is at most
`Pᵢⱼ² + Σₖ Pᵢₖ²Pⱼₖ²`. Here `Pᵢⱼ² ≤ hᵢhⱼ`, and
`Σₖ Pᵢₖ²Pⱼₖ² ≤ (maxₖ Pⱼₖ²)Σₖ Pᵢₖ² ≤ h̄hⱼhᵢ`. With `Ω ≥ 0` entrywise, the
difference is at most `4(1 + h̄)r′Ωr`.
Adding (i) and (ii) gives `−β_min V₀ ≤ 4‖H‖_F² + 4(1 + h̄)r′Ωr`.
For the rate: `‖C′P_B‖_F² ≤ ‖C‖²‖P_B‖_F² = ‖C‖²K`. Also
`r′Ωr ≤ ‖Ω‖_∞‖r‖²`, because `Ω` is symmetric and non-negative, and
`‖r‖² ≤ h̄Σᵢhᵢ/(1 − h̄)² = h̄K/(1 − h̄)²`. ∎

**Measured (`tc_hc2_rate.jl`, part 1, the ten designs of Lemma 8).**
- **The bound holds.** `β̄ ≥ |β_min|` in every design.
- **It is loose.** `β̄/|β_min|` is 6 (rook, `k = 9`) to 221 (jittered,
  `k = 19`, leverage 0.999), and `β̄/(K/n)` is 0.5–12.7.

So the lemma gives the rate, not a usable number. Its looseness grows with
the leverage, through `1/(1 − h̄)²` and the cancellations that (i) and
(ii) ignore. This is why `root_rho` computes `β_min` exactly.

**Lemma 10 (`V̂` concentrates; proved).** Let `C` be fixed, and assume:
- (i) independent errors with `E εᵢ = 0` and `E εᵢ⁸ ≤ c`;
- (ii) `Mᵢᵢ ≥ δ > 0`;
- (iii) `‖C‖₁, ‖C‖_∞ ≤ c` (largest column and row sums of `|C|`), and
  `‖P_B‖_∞ ≤ c`, a **local basis**;
- (iv) `‖f‖_∞ ≤ c`.

Then `Var V̂ ≤ c′n`. With A5 (`V ≥ cn`),
`V̂/V − E V̂/V = O_p(n^{−1/2})`.

(iii) holds for `C = (G′ − Δ)M` when the row and column sums of `|G(ρ₀)|`
are bounded, as is usual for a SAR model, and `‖P_B‖_∞` is bounded. The
second condition is new. It says each unit's fitted value draws on a
bounded total weight of the others. It holds for a B-spline or hat basis
whose Gram matrix is banded and well conditioned, because the inverse of
such a matrix decays exponentially away from the band (Demko, Moss &
Smith, 1984; cited from its standard use, not read for this note). It
fails for a global basis such as polynomials of growing degree.

*Proof.* Write `V̂ = s′Ψs + Σᵢ b̂ᵢ²sᵢ`, with
`Ψ = 2Ω − (H∘H + (H∘H)′)/2`, since `Σᵢ noiseᵢsᵢ = s′(H∘H)s`.
- **Bounded weights.** For any matrix `A`, `Σⱼ Aᵢⱼ² ≤ ‖A‖_∞²`. So
  `‖Ω‖_∞ ≤ ‖Cs‖_∞²` and `‖H∘H‖_∞ ≤ ‖H‖_∞²`. With
  `‖H‖_∞ ≤ ‖C + C′‖_∞‖P_B‖_∞` and
  `‖H‖₁ ≤ ‖C + C′‖₁‖P_B‖_∞` (`P_B` is symmetric), (iii) gives
  `‖Ψ‖_∞ ≤ c`, `‖H‖₁, ‖H‖_∞ ≤ c` and `‖M‖₁ ≤ 1 + ‖P_B‖_∞ ≤ c`.
- **Bounded moments.** `ûᵢ = Σₖ Mᵢₖεₖ` with `Σₖ Mᵢₖ² = Mᵢᵢ ≤ 1`, so
  Rosenthal's inequality and (i) give `E ûᵢ⁸ ≤ c`. In the same way,
  `ζᵢ = (Hε)ᵢ` has `E ζᵢ⁸ ≤ c`. `b = Hf`, so `|bᵢ| ≤ ‖H‖_∞‖f‖_∞ ≤ c` by
  (iv), and `b̂ᵢ = bᵢ + ζᵢ` has a bounded eighth moment. By (ii),
  `E sᵢ⁴ ≤ c`, and by Minkowski, `E(Ψs)ᵢ⁴ ≤ c`.
- **Efron–Stein.** `Var V̂ ≤ ½Σₗ E(V̂ − V̂⁽ˡ⁾)²`, where `V̂⁽ˡ⁾` replaces
  `εₗ` by an independent copy `εₗ′`. Write `Δ = εₗ′ − εₗ`, `m = Meₗ` and
  `η = Heₗ`. Then `û` moves by `Δm`, `b̂` by `Δη`, and `sᵢ` by
  `δsᵢ = (2Δûᵢmᵢ + Δ²mᵢ²)/Mᵢᵢ`. So
  `V̂⁽ˡ⁾ − V̂ = 2δs′Ψs + δs′Ψδs + Σᵢ(2Δηᵢb̂ᵢ + Δ²ηᵢ²)(sᵢ + δsᵢ) + Σᵢ b̂ᵢ²δsᵢ`.
  Each term is a sum `Σᵢ aᵢYᵢ` or `Σᵢⱼ aᵢΨᵢⱼa′ⱼYᵢⱼ`, with weights `aᵢ` among
  `mᵢ`, `mᵢ²`, `ηᵢ`, `ηᵢ²` and their products. The weights satisfy
  `Σᵢ|aᵢ| ≤ c`, because `Σᵢ|mᵢ| ≤ ‖M‖₁`, `Σᵢ|ηᵢ| ≤ ‖H‖₁` and
  `|mᵢ|, |ηᵢ| ≤ c`. For the double sum,
  `Σᵢⱼ|aᵢ||Ψᵢⱼ||a′ⱼ| ≤ ‖a′‖_∞‖Ψ‖_∞Σᵢ|aᵢ|`.
- **Each term is bounded.** Each `Y` is a product of at most four factors
  among `Δ`, `ûᵢ`, `b̂ᵢ`, `sᵢ` and `(Ψs)ᵢ`, of degree at most 4 in the
  errors, so `E Y²` needs moments of order at most 8. By Hölder's inequality and the moment bounds above,
  `E Y² ≤ c`. For example, `E[Δ²ûᵢ²b̂ᵢ⁴] ≤ (EΔ⁸)^{1/4}(Eûᵢ⁸)^{1/4}(Eb̂ᵢ⁸)^{1/2}`.
  `E(Σᵢ aᵢYᵢ)² ≤ (Σᵢ|aᵢ|)² maxᵢ E Yᵢ²`, so `E(V̂ − V̂⁽ˡ⁾)² ≤ c` for every
  `ℓ`, and `Var V̂ ≤ cn`. ∎

Without (iii)'s local basis, `Σᵢ|mᵢ|` can be of order `√(nhₗ)`, and the
argument gives only `Var V̂ = O(n²)`.

**Measured (`tc_hc2_rate.jl`, part 2).** The design is the jittered grid
with `n` = 400, 900 and 1600, at `K/n` ≈ 0.09 and ≈ 0.19 (hat bases
`k` = 6, 9, 12 and 9, 13, 17), with `f = x + P_Bg`. The errors are
normal or `χ²₃`, and R = 2000.
- **(iii) holds in these designs.** `‖P_B‖_∞` is 4.3–4.7 and flat in `n`.
- **`V̂` concentrates at the rate.** With constant variances, and with
  bounded ones (iid uniform on [0.2, 1.8]), `√n·sd(V̂/V)` is flat in `n`.
  The slope of log sd on log `n` is −0.45 to −0.53, against the lemma's
  −1/2.
- **Power.** The same slope for `g²/V`, which does not concentrate, is
  −0.17 to +0.09.
- **The counter-example.** With iid log-normal variances, as in
  `tc_hc2_bias.jl`, `√n·sd(V̂/V)` grows from 8.9 to 10.6 (`χ²₃`,
  `K/n ≈ 0.09`), and the slopes are −0.34 to −0.48 and erratic. These
  variances have no bound, so the largest of them grows with `n`, and
  the errors' eighth moments are not bounded uniformly, as (i) requires. That design is outside
  the lemma.

**Proposition 6″ (the test-inversion set when `K/n → θ ∈ [0, 1)`;
proved).** Let `C` be as in Proposition 6, and assume:
- Theorem 1's conditions with `K/n → θ`, so `g(ρ₀)/√V ⇒ N(0, 1)`;
- A5 (`V ≥ cn`);
- Lemma 10's (i)–(iv).

Let `β_V = (E V̂(ρ₀) − V)/V` (Lemma 7). Then:

(a) `P(ρ₀ ∈ CS) − [2Φ(z√(1 + β_V)) − 1] → 0`, provided
`liminf β_V > −1`.

(b) Under Lemma 8's hypotheses (homoskedastic, symmetric, `Σₖcₖ ≥ 0`),
`liminf P(ρ₀ ∈ CS) ≥ liminf [2Φ(z√(1 + β_min)) − 1]`. By Lemma 9,
`β_min = O(K/n)`. That does not send `β_min` to 0 when `θ > 0`, so the loss
of coverage is stated exactly: in the limit it is at most
`2Φ(z) − 2Φ(z√(1 + β_min))`. For small `β_min` this is about
`zφ(z)|β_min|`, or `0.115|β_min|` at 95%. That linear form is a lower bound
on the exact one, because the `χ²₁` distribution function is concave.

*Proof.* (a) `ρ₀ ∈ CS` if and only if `(g/√V)² ≤ z²V̂/V`. By Lemma 10 and
A5, `V̂/V = 1 + β_V + O_p(n^{−1/2})`. `β_V` is bounded, because each of
Lemma 7's terms is `O(n)` under Lemma 10's conditions and `V ≥ cn`. Take
any subsequence along which `β_V → β*`, with `β* > −1`. Along it, Slutsky's
lemma gives `P(ρ₀ ∈ CS) → P(χ²₁ ≤ z²(1 + β*)) = 2Φ(z√(1 + β*)) − 1`. Every
subsequence has a further such subsequence, and `Φ` is continuous, so the
difference tends to 0.
(b) Lemma 8(b) gives `β_V ≥ β_min`, and `2Φ(z√(1 + β)) − 1` increases in
`β`. Its derivative at `β = 0` is `zφ(z)`. ∎

So the HC2 `V̂` is not consistent when `K/n → θ > 0`, but the set still
covers. Its coverage is off by the explicit amount in (a). With
homoskedastic symmetric errors, (b) bounds the shortfall from the design
alone, and `root_rho` reports that bound.

Outside (b), with heteroskedastic or skewed errors, (a) still holds, but
`β_V` has no design-only lower bound. The −1% to +20% of `tc_hc2_bias.jl`
is what was measured there. (a) uses `C` as Proposition 6 does: Theorem 1
and Lemma 10 are stated for a fixed `C`, while `root_rho`'s `C(ρ̃)` is
random. Corollary 6‴ ("The first step in `CS`") closes this when the first
step is identified.

**Measured through `root_rho` (`validation/mc_root_rho_hc2_worst.jl`).**
The design is a jittered 30 × 30 grid, with kNN-6 and
`basis = tensor_pspline(u, v; k)` for `k` = 9, 13, 16 (`K/n` = 0.09,
0.19, 0.29; leverage up to 0.986). The errors are Rademacher or normal, and
`f` is 0 or `0.5x + P_Bg`. R = 1000 per cell, 12 cells, with the prediction
computed at `C(ρ₀)`. The pass criterion, set before the run, was met in
every cell:
- **`CS` covers 0.944–0.966.** The prediction `2Φ(z√(1 + β_V)) − 1` is
  0.947–0.955, and every cell is within 0.012 of it (the allowance was
  0.021, 3 SE). Every cell is also above the bound from the reported
  `vhat_worst_bias`, less 3 SE.
- **Power.** With `V̂` scaled by 0.7, the coverage is 0.888–0.920, within
  0.015 of its prediction, 0.895–0.906, and below 0.929 in every cell.
- **The diagnostic.** The mean reported `vhat_worst_bias` (at `C(ρ̃)`) is
  within 0.0001 of `β_min` at `C(ρ₀)`.
- **The set.** Membership in `r.cs` agreed with `g(ρ₀)² ≤ z²V̂(ρ₀)` in all
  12,000 draws.

**Heteroskedastic errors: measured, not bounded (`tc_hc2_hetero.jl`).**
Lemma 8 does not cover variances that differ across units. With `f = 0`
and symmetric errors, every term of Lemma 7 is a quadratic form in
`x = σ²`. The cumulant terms are `Σₖ cₖκₖ` with Lemma 8's `cₖ`, because
`𝒦` does not involve `σ²`. So the worst cumulants are again `κₖ = −2σₖ⁴`
(errors `±σᵢ`), and `E V̂ − V = x′Nx` with

    N = 2(A′ΩA − Ω) + T + 2(H∘M)′D⁻¹(H∘M) + sym(A′(H∘H)(I − A)) − 2Diag(c),
    A = D⁻¹(M∘M),   Tₖₗ = Σᵢ MᵢₖMᵢₗ(M′Diag(W̃ᵢ.)M)ₖₗ,   W̃ = sym(4Ω − 2H∘H)/(MᵢᵢMⱼⱼ).

The terms are, in order: `Q₁`; `Q₂ + L₅ᴳ`; the Gaussian part of `L₃`,
which is not 0 once `HΣM ≠ 0`; `L₄`; and the cumulants. The worst
relative bias over variance patterns whose largest-to-smallest ratio is at
most `r` is

    β_het(r) = min { x′Nx / x′(2Ω)x : x ∈ [1, r]ⁿ }.

This is a non-convex problem. It was searched by projected gradient from
12 starts, so each value found is attained, not certified. A smooth class,
`x = 1 + (r − 1)·sigmoid(Bₛθ)` with `Bₛ` the 4 × 4 tensor hats, was
searched too.
- **Checks.** `x′Nx` matches Lemma 7's terms at random `x` to 4e-14
  relative. At `x = 1` it gives Lemma 8's `β_min` in all four designs.
- **Power.** At iid random `x` the gap to Lemma 8 is only 0.0002–0.002.
  The search is what finds the bad patterns.
- **Simulation.** At the worst `r = 4` pattern, with errors `±σᵢ` and
  R = 4000, the simulated `E V̂/V` matches the prediction (`|z|` ≤ 1.4).

| design | constant | worst, r = 2 | r = 4 | r = 10 | smooth, r = 4 | smooth, r = 10 | `CS` / oracle at the r = 4 worst |
|---|---|---|---|---|---|---|---|
| jittered, `k = 13` | −0.014 | −0.037 | −0.065 | −0.119 | −0.032 | −0.057 | 0.945 / 0.953 |
| jittered, `k = 16` | −0.021 | −0.064 | −0.115 | −0.207 | −0.048 | −0.081 | 0.937 / 0.952 |
| random, `k = 10` | −0.010 | −0.023 | −0.041 | −0.077 | −0.026 | −0.047 | 0.953 / 0.959 |
| rook, `k = 13` | −0.012 | −0.025 | −0.045 | −0.081 | −0.031 | −0.058 | 0.942 / 0.950 |

- **Heteroskedasticity matters.** With the variance ratio up to 4, the
  bias can be 3 to 6 times Lemma 8's worst case. Up to 10, it reaches
  −21% at `K/n` = 0.29.
- **Smoothness halves it but does not remove it.** The unrestricted worst
  patterns sit at the bounds (93–98% of units) in weakly clustered blocks
  (Moran's I +0.06 to +0.50). The smooth class (Moran's I +0.63 to +0.89)
  is still 2 to 4 times Lemma 8 at `r = 4`. At `n` = 900, then, smooth
  variances do not make the extra terms vanish.
- **The coverage cost is smaller than the bias suggests.** At each
  `r = 4` worst pattern, `CS` covers 0.937–0.953. The oracle, with the true
  `V`, over-covers there (0.950–0.959) and offsets part of the bias.

So `vhat_worst_bias` is the worst case only under homoskedasticity. A
design-only bound with heteroskedastic errors needs a stated class for
`σ²`, such as the ratio `r` or a smoothness class. `β_het(r)` can be
computed for a given design, at `O(n⁴)` cost (10 s at `n` = 900), but only
as an attained value, not a certified minimum.

**Lemma 11 (the rate under heteroskedastic symmetric errors; proved).**
In Lemma 7, let `xᵢ = σᵢ² ∈ [1, q]` (by scale), `μ₃ = 0`,
`κₖ ∈ [−2xₖ², κ̄xₖ²]` and `κ* = max(2, κ̄)`. Keep Lemma 9's `h`, `h̄`,
`rᵢ = hᵢ/Mᵢᵢ` and `V₀`, and write `ω = Ω1`. Then each term of Lemma 7 is
bounded separately:

    |Q₁| ≤ 4q(q − 1) h′ω,                  0 ≤ Q₂ ≤ 4(3q − 2)² r′Ωr,
    |L₅ᴳ| ≤ 2q²‖H‖_F²,                     0 ≤ L₃ᴳ ≤ 2(q − 1)² Σᵢ hᵢ‖Hᵢ.‖²,
    |L₄| ≤ q(q − 1) Σₖ hₖ‖H.ₖ‖²,           |L₁| ≤ (q − 1) Σᵢ bᵢ²hᵢ,
    |Σₖ cₖκₖ| ≤ κ*q² Σₖ|cₖ|,              Σₖ|cₖ| ≤ 2(2 + h̄) r′Ωr + 2‖H‖_F²,

where `L₅ᴳ` and `L₃ᴳ` are the Gaussian parts of `L₅` and `L₃`, and
`Σcₖκₖ` collects `Q₃` and the `κ` parts of `L₃` and `L₅` (Lemma 8's `cₖ`).
`L₂ = 0`. With `β̄_het(q)` the sum of the bounds divided by `V₀ + ‖b‖²`,
`|β_V| ≤ β̄_het(q)`. Under Lemma 9's conditions, and with `‖b‖_∞` bounded,

    |β_V| = O(q²K/n),

uniformly over the class. So the bias vanishes when `K/n → 0` for any
fixed `q`, and is of order `θ` when `K/n → θ`.

*Proof.* Two facts do the work. First, `σ̄ᵢ² = Σⱼ wᵢⱼxⱼ` with
`wᵢⱼ = Mᵢⱼ²/Mᵢᵢ ≥ 0`, `Σⱼ wᵢⱼ = 1` and `wᵢᵢ = Mᵢᵢ`, so
`σ̄ᵢ² ∈ [1, q]` and `dᵢ = σ̄ᵢ² − xᵢ = Σ_{j≠i} wᵢⱼ(xⱼ − xᵢ)` has
`|dᵢ| ≤ (q − 1)hᵢ`. Second, for `i ≠ j`, `Mᵢⱼ = −Pᵢⱼ` and `Pᵢⱼ² ≤ hᵢhⱼ`.
- `Q₁ = 2d′Ω(σ̄² + x)`, and `Ω ≥ 0` entrywise, so `|Q₁| ≤ 4q Σᵢ|dᵢ|ωᵢ`.
- `Q₂`: `Ωᵢᵢ = 0`. For `i ≠ j`, `MM = M` gives
  `(MΣM)ᵢⱼ = xᵢMᵢⱼ + Mᵢⱼ(xⱼ − xᵢ)Mⱼⱼ + Σ_{k≠i,j} Pᵢₖ(xₖ − xᵢ)Pₖⱼ`. By
  Cauchy–Schwarz this is at most `(q + (q − 1) + (q − 1))√(hᵢhⱼ)`, so
  `𝒳ᵢⱼ ≤ (3q − 2)²hᵢhⱼ`.
- `L₅ᴳ = −2Σᵢₖ Hᵢₖ²𝒳ᵢₖ/(MᵢᵢMₖₖ)`. `MΣM` is positive semi-definite with
  `(MΣM)ᵢᵢ = Σⱼ Mᵢⱼ²xⱼ ≤ qMᵢᵢ`, so `𝒳ᵢₖ ≤ q²MᵢᵢMₖₖ`.
- `L₃ᴳ = 2Σᵢ(HΣM)ᵢᵢ²/Mᵢᵢ`. `HM = C′P_BM = 0`, so
  `(HΣM)ᵢᵢ = Σ_{k≠i} Hᵢₖ(xₖ − xᵢ)Mₖᵢ`. Cauchy–Schwarz with
  `Σ_{k≠i} Pₖᵢ² = hᵢMᵢᵢ` gives `(HΣM)ᵢᵢ² ≤ (q − 1)²‖Hᵢ.‖²hᵢMᵢᵢ`.
- `L₄ = Σᵢₖ Hᵢₖ²σ̄ᵢ²(−dₖ)`, and `L₁ = Σᵢ bᵢ²dᵢ`.
- The cumulant terms are `Σₖ cₖκₖ`, because `𝒦` does not involve `x`, and
  `|κₖ| ≤ κ*q²`. In `cₖ`, `Σₖ uₖ′Ωuₖ ≤ (2 + h̄)r′Ωr` by Lemma 9(ii)'s
  bound `Σₖ Mᵢₖ²Mⱼₖ² ≤ (2 + h̄)hᵢhⱼ`. `Mᵢₖ² ≤ MᵢᵢMₖₖ` gives
  `Σᵢₖ Hᵢₖ²Mᵢₖ²/Mᵢᵢ ≤ ‖H‖_F²` and `Σₖ uₖ′(H∘H)uₖ ≤ ‖H‖_F²`.

`V = 2x′Ωx + Σbᵢ²xᵢ ≥ V₀ + ‖b‖²`. For the rate, `h′ω ≤ ‖Ω‖_∞K`,
`Σᵢ bᵢ²hᵢ ≤ ‖b‖_∞²K`, and Lemma 9 gives `‖H‖_F² ≤ ‖C‖²K` and
`r′Ωr ≤ ‖Ω‖_∞h̄K/(1 − h̄)²`. ∎

Unlike Lemma 9, the proof uses no cancellation between `Q₂` and the
cumulant terms. That costs a constant, but lets `κ` vary freely from unit
to unit.

**Measured (`tc_hc2_hetero_rate.jl`).** It uses the four designs of
`tc_hc2_hetero.jl` with `q` = 2, 4, 10 and `κ̄ = 4`. Each design is tested
at 51 variance patterns: the worst found, 40 random two-point patterns and
10 uniform ones. Each pattern is run with `κ = −2x²`, `κ̄x²` and the worst
mix, and at `f = 0`, `f = x_reg` and `f = P g`.
- **Every term bound holds.** The smallest ratio of bound to `|term|` is
  2.25 (`L₁`, rook). The terms add up to Lemma 7's bias to 2e-12.
- **The bound is useless as a number.** `β̄_het` is 155 to 3,052 times the
  worst `|β|` found, and exceeds 1 in every cell. The looseness grows with
  `q`, because `Q₁` and `L₄` are bounded at `O(q²)`, while the worst `|β|`
  grows about linearly in `q`.
- **The planned power check did not bite.** Lemma 9's `β̄` has no `q`, so a
  large enough `q` must exceed it. But it is loose enough (0.19 to 1.31)
  that no cell with `q ≤ 10` did.
- **The rate is the useful part.** At `q = 4` on the jittered grid, the
  worst `β` divided by `K/n` was −0.37, −0.33, −0.34 and −0.40 at `k` = 7,
  10, 13 and 16 (`K/n` = 0.06 to 0.29). At `K/n ≈ 0.19` it was −0.35,
  −0.34 and −0.35 at `n` = 400, 900 and 1,600. So the bias is of order
  `K/n`, as the lemma says, and it does not vanish as `n` grows at fixed
  `K/n`.

So `|β_het(4)| ≈ 0.35·K/n` in this design family, against Lemma 8's
equal-variance `≈ 0.07·K/n`. The lemma proves the order. The constant is
measured only, and it depends on the design.

**Lemma 12 (the worst case with skewed errors, homoskedastic; proved).**
In Lemma 7, let `σᵢ² = 1` and let `γₖ = μ₃ₖ` be free. Write
`T = D⁻¹(H∘M∘M)`, `A = Q₂ + L₅ᴳ` (Lemma 8), and let `𝓑` be the range of
`C′[X, B]`, so that `b = C′f ∈ 𝓑` for every `f ∈ span(B)`. Then:

(a) `E V̂ − V = A + Σₖ cₖκₖ + 2b′Tγ` and `V = V₀ + ‖b‖²`, for every law
and every `f`.

(b) For iid errors with `|γ| ≤ γ̄` and `Σₖcₖ ≥ 0`, and over all
`f ∈ span(B)`, let `τ = ‖Π_𝓑T1‖` and `a(γ) = A − 2Σₖcₖ + γ²Σₖcₖ`. Then

    β_V ≥ β_skew(γ̄) = min over 0 ≤ γ ≤ γ̄ of [a(γ) − √(a(γ)² + 4γ²τ²V₀)] / (2V₀),

with equality for the two-point law of skewness `γ` and
`b = −s*Π_𝓑T1/τ`, where `s* = [a + √(a² + 4γ²τ²V₀)]/(2γτ)`. At `γ = 0`
this is Lemma 8's `β_min`.

(c) `β_min − γ̄τ/√V₀ ≤ β_skew(γ̄) ≤ β_min`, and

    τ/√V₀ ≤ ‖C‖₁h̄ / ((1 − h̄)√(V₀/n)),

where `‖C‖₁` is the largest absolute column sum. So skewness adds
`O(γ̄h̄)` to the worst case. That is `O(K/n)` when the leverage is
balanced (`h̄ ≤ c·K/n`), as for a local basis on spread-out locations.

(d) For unit-specific `|γₖ| ≤ γ̄` and `κₖ ≤ κ̄` where `cₖ < 0`, the same
lower bound holds with Lemma 8(c)'s `β_min`, and with `τ` replaced by
`sup ‖Π_𝓑Tγ‖` over the box. That supremum is at most
`γ̄√n‖C‖₁h̄/(1 − h̄)`.

*Proof.* (a) With `σ² = 1`, Lemma 7(d) leaves `Q₂`, `Q₃`, `L₂`, the `κ`
part of `L₃`, and `L₅`. `L₂ = 2Σᵢbᵢ(Tγ)ᵢ`. The rest is Lemma 8(a). `V` has
no `μ₃` term, because `Cov(b′ε, ε′Cε) = Σᵢ bᵢCᵢᵢμ₃ᵢ = 0`.
(b) Every law has `κ ≥ γ² − 2` (Pearson), with equality only for a
two-point law. The bias is linear in `κ` with slope `Σₖcₖ ≥ 0`, so
`κ = γ² − 2`. Replacing `(γ, b)` by `(−γ, −b)` changes nothing, so take
`γ ≥ 0`. Write `b = s·v` with `v ∈ 𝓑` a unit vector. The numerator
`a + 2γs·v′T1` is smallest at `v = −Π_𝓑T1/τ`, which leaves
`(a − 2γτs)/(V₀ + s²)`. That is the Rayleigh quotient of
`[[a, −γτ√V₀], [−γτ√V₀, 0]]/V₀` at `(√V₀, s)`, and the minimum over `s`
is its smaller eigenvalue.
(c) `√(a² + 4g²V₀) ≤ |a| + 2g√V₀`, and `a(γ) ≥ a(0)`. For the rate:
`|Pᵢₖ| ≤ √(hᵢhₖ) ≤ h̄`, so `|Hᵢₖ| = |(C′P_B)ᵢₖ| ≤ h̄Σⱼ|Cⱼᵢ| ≤ ‖C‖₁h̄`.
Then `(T1)ᵢ = HᵢᵢMᵢᵢ + Σ_{k≠i} HᵢₖPᵢₖ²/Mᵢᵢ` has
`|(T1)ᵢ| ≤ ‖C‖₁h̄(1 + hᵢ/Mᵢᵢ) ≤ ‖C‖₁h̄/(1 − h̄)`, and `τ ≤ ‖T1‖`.
(d) `κₖ ≥ γₖ² − 2 ≥ −2` where `cₖ > 0`, so `a ≥ V₀β_min`, and the same
eigenvalue bound applies. The row bound of (c) holds for `|Tγ|`. ∎

**Measured (`tc_hc2_skew.jl`).** It uses the four designs of
`tc_hc2_hetero.jl` (`n` = 900) with `γ̄` = 1 and 2.
- **(b) is exact.** A brute-force search over 2,002 directions in `𝓑`, a
  grid of `γ` and the size of `b` never goes below the closed form. Its
  smallest value differs from the closed form by at most 4e-5, and the
  closed form's own `b` attains it.
- **The simulation agrees.** At the worst `(γ, f)`, with two-point errors
  and R = 4000, the simulated `E V̂/V` matches the prediction (`|z|` ≤ 1.8).
  At `f = 0` it does too.
- **Power.** At the worst `f`, in the three designs where the worst `γ` is
  not 0, the prediction without `L₂` is rejected at
  `z` = −16 to −39.

| design | symmetric (Lemma 8) | `γ̄ = 1` | `γ̄ = 2` | unit-specific, `γ̄ = 2` | `CS` / oracle at the `γ̄ = 2` worst |
|---|---|---|---|---|---|
| jittered, `k = 13` | −0.014 | −0.028 | −0.038 | −0.062 | 0.942 / 0.948 |
| jittered, `k = 16` | −0.021 | −0.040 | −0.055 | −0.090 | 0.945 / 0.953 |
| random, `k = 10` | −0.010 | −0.019 | −0.026 | −0.053 | 0.948 / 0.949 |
| rook, `k = 13` | −0.012 | −0.012 | −0.012 | −0.019 | 0.947 / 0.948 |

- **Skewness costs up to 2.7 times the symmetric worst case** with one
  common `γ`. With unit-specific `γₖ` the search finds 1.6 to 2 times more
  again, but only as an attained value.
- **On the rook lattice it costs nothing** with a common `γ`. There `τ` is
  small, and the higher kurtosis forced by Pearson's bound outweighs the
  skewness term.
- **The order is `K/n`, not `√(K/n)`.** On the jittered grid,
  `τ/√V₀ / (K/n)` was 0.13–0.17 at `k` = 7–16 (`n` = 900). At
  `K/n ≈ 0.19` it was 0.15, 0.14, 0.15 and 0.15 at `n` = 400, 900, 1,600
  and 2,500. The crude bound `τ² ≤ ‖H‖_F²` would allow `√(K/n)`.
- **(c)'s inequalities hold.** Its first one is within a factor of 2. Its
  rate bound `τ̄` holds but is 400–4,500 times loose here, because the
  largest leverage (0.33–0.95) is far above `K/n`.

So with a stated skewness bound and one common law, the worst case can be
computed from the design alone, exactly, for about the cost of
`vhat_worst_bias`: one `n × n × n` product for `T` and an SVD of
`C′[X, B]`.

**Leave-three-out: the estimator that step 2 asked for (literature, 2026-11-24).**
Step 2 ended with: "What is needed is an estimate of `σᵢ²σⱼ²` that is free of
`f`, for example a leave-two-out product, or Kline et al.'s split, which a
dense projection does not allow." Anatolyev & Sølvsten (2023, *Journal of
Econometrics*, doi:10.1016/j.jeconom.2023.03.011; read from arXiv 2003.07320v3)
construct one, for the variance of a quadratic form with many regressors.
In their words (Section 1): "While the product of leave-one-out estimators is
biased for the product of variances because of mutual dependence, dropping
three observations in successive fashion breaks the dependence between
estimators of individual error variances, and hence provides unbiasedness
of their products."

Their Section 2.6, with `β̂₋ᵢⱼₖ` the OLS estimate without observations `i`,
`j`, `k` and `σ̂²ᵢ,₋ⱼₖ = yᵢ(yᵢ − xᵢ′β̂₋ᵢⱼₖ)`, quoted from the arXiv text
(formulas to be checked against the page images before implementing):

    σ̂²ᵢ,₋ⱼ = yᵢ Σ_{k≠j} M̌ᵢₖ,₋ᵢⱼ yₖ,   M̌ᵢₖ,₋ᵢⱼ = (MⱼⱼMᵢₖ − MᵢⱼMⱼₖ)/Dᵢⱼ,      (10)
    σ̂²ᵢσ̂²ⱼ (their hat over the product) = yᵢ Σ_{k≠j} M̌ᵢₖ,₋ᵢⱼ yₖ · σ̂²ⱼ,₋ᵢₖ.   (11)

Here `Dᵢⱼ = MᵢᵢMⱼⱼ − Mᵢⱼ²`. They show that (11) is symmetric in `i` and `j`.
Unbiasedness follows because `σ̂²ⱼ,₋ᵢₖ` is independent of `(yᵢ, yₖ)` given the
regressors. They state that "the product `x′ⱼβ x′ₖβ σ²ᵢ`" in their variance
"can similarly be estimated without bias using leave-three-out estimators".
- **The match with our moment.** Lemma 7(a) gives `Var g(ρ₀) =
  2Σ_{i≠j} Ωᵢⱼσᵢ²σⱼ² + Σᵢ bᵢ²σᵢ²` with `b = C′f`, and `diag Ω = 0`. So (11)
  estimates the quadratic part without bias for any `f ∈ span(B)` and any
  variances. The linear part is `Σᵢ Σₖₗ CₖᵢCₗᵢ fₖfₗσᵢ²`, the analogue of
  their `x′ⱼβ x′ₖβ σ²ᵢ`. An unbiased `V̂` at `ρ₀` would then need no worst
  case at all: Proposition 6″ with `β_V = 0`.
- **The condition.** Exact size needs the design to keep full rank after
  leaving out any three observations (`Dᵢⱼₖ > 0`). This is "Leverage 1 rules
  out any estimate free of `f`" again, one level down. With `Dᵢⱼₖ` small the
  estimates are noisy. Where it fails they "use estimators for the products
  of individual error variances that are intentionally biased upward", which
  keeps validity and can make the test conservative.
- **The cost.** Their Section 2.7: the leave-out residuals follow
  recursively from `M` by Sherman–Morrison–Woodbury, the doubly indexed
  objects by matrix operations, and the rest "by a single loop across `i`
  with matrices containing `Dᵢⱼₖ` and leave-three-out residuals renewed at
  each iteration". That is `O(n³)`, the same order as `root_rho` now.
- **What the earlier measurements warn.** In step 2 the estimators that
  removed HC2's bias in `E V̂` were noisier, and under-covered where HC2 did
  not (`tc_coverage_vhat.jl`, `tc_coverage_cjnc.jl`). Being unbiased is not
  enough. The test is coverage against HC2's, at the leverages of a local
  basis (up to 0.95).
- **Not new to the literature, as far as found.** A Scite search for
  leave-three-out with spatial or quadratic-form terms found no spatial use
  (70 hits, none relevant). Mikusheva & Sun (2022, *Review of Economic
  Studies*, doi:10.1093/restud/rdab097) use leave-out quadratic forms for
  weak-instrument-robust tests, and are the nearest neighbour for our
  test-inversion set. They are not read yet.

**Measured 2026-11-25 (`tc_l3o.jl`): unbiased, but too noisy with a strong
signal. Not to be built.** Formulas (10)–(11) and the leave-out recursions
of their §2.7 were checked against the page images (pp. 13, 16, 18). For our
moment, the linear-part estimate `L̂ = Σᵢ Σⱼₖ CⱼᵢCₖᵢ yⱼyₖ σ̂²ᵢ,₋ⱼₖ` (with
`σ̂²ᵢ,₋ⱼ` where `j = k`) has mean `Σᵢbᵢ²σᵢ² + Σ_{i≠j} Cⱼᵢ²σᵢ²σⱼ²`, so the
quadratic weights become `wᵢⱼ = 2Ωᵢⱼ − (Cⱼᵢ² + Cᵢⱼ²)/2`. This is their
`U − V²` in (12). Then

    V̂_L3O = Σ_{i≠j} wᵢⱼ (σᵢ²σⱼ²)^ + L̂

is exactly unbiased at every `n` when every `Dᵢⱼₖ > 0`. Grouped by one pivot,
every term is an `n × n` object, so the cost is `O(n³)` per evaluation
(0.08 s at `n` = 400 on 16 threads).
- **The algebra is right.** At `n` = 36, the fast leave-two-out and
  leave-three-out residuals match explicit OLS with rows removed to 2e-14,
  and `V̂_L3O` matches its definition to 8e-15.
- **It is unbiased.** At `n` = 36 with R = 200000, `E V̂_L3O/V` is
  0.9992–1.0006 (`|z|` ≤ 0.5), including rough variances with `χ²₃`
  errors. In the same draws HC2 matches Lemma 7 (`|z|` ≤ 0.7) and is
  rejected against 1 at `z` = +24.8. At `n` = 400, `|z|` ≤ 2.8 over 36
  cells.
- **`Dᵢⱼₖ > 0` holds for the hat basis**, but gets small: min `Dᵢⱼₖ` is
  0.15, 3.6e-3 and 4.2e-6 at K/n = 0.09, 0.21 and 0.31.
- **With a strong signal it fails as an interval.** The design is
  `n` = 400 (jittered 20 × 20 grid, kNN-6, hats + `x`, R = 1000). At
  `a` = 16, where the linear part is 85–92% of `V`, the sd of `V̂_L3O/V`
  is 0.67–0.89, against HC2's 0.13–0.35. `V̂_L3O ≤ 0` in 4–14% of draws,
  and `CS` covers 0.776–0.885. HC2 covers 0.942–0.965 and the oracle
  0.943–0.963. The cause is the one found in step 2 for leave-one-out
  products: `L̂` multiplies `yⱼyₖ`, so its variance grows like `‖f‖⁴`.
  Their fallback for `V̂ ≤ 0` (squared outcomes, biased upward) would
  remove the negative values, not the noise.
- **With a weak signal it gains nothing.** At `a` = 1 and 4, `CS` with
  `V̂_L3O` covers 0.938–0.963, HC2 0.937–0.965 and the oracle 0.938–0.956.
  HC2's bias in these cells reaches +18% (rough variances, `χ²₃`,
  K/n = 0.31) and makes it slightly conservative, not wrong.
  Cell by cell, `V̂_L3O`'s coverage is at most 1.6 points closer to the
  oracle's than HC2's is, and it is farther in some cells. Both are within
  the Monte Carlo error of a difference, about 1 point.

So in these designs, removing HC2's bias costs more in variance than the
bias costs in coverage. A hybrid estimator, `V̂_L3O`'s quadratic part
with HC2's linear part, would keep HC2's linear terms `L₁`–`L₅` and remove
`Q₁`–`Q₃`. It is not measured. Its quadratic part also uses `y`, so it is
not free of `f` either.

**Mikusheva & Sun (2022): read 2026-11-25; their variance estimator does not
transfer, and their pre-test is a possible addition.** Read from arXiv
2004.12445v3 (§§1–7), with (4), (6) and Theorem 5 checked against the page
images (pp. 14, 19, 20). Their setting is linear IV with many instruments,
`P = Z(Z′Z)⁻¹Z′` and `M = I − P`. Their test inverts the jackknife AR
statistic `(1/√K) Σᵢ Σ_{j≠i} Pᵢⱼeᵢ(β₀)eⱼ(β₀)`, which is our `CS` with
`C = P − Diag(P)` and no linear part.
- **Their variance estimator is step 2's leave-one-out, corrected for pairs.**
  Their (4) is

      Φ̂ = (2/K) Σᵢ Σ_{j≠i} Pᵢⱼ²/(MᵢᵢMⱼⱼ + Mᵢⱼ²) · [eᵢ(β₀)Mᵢe(β₀)][eⱼ(β₀)Mⱼe(β₀)].

  With `y₀` in place of `e(β₀)`, `eᵢMᵢe/Mᵢᵢ` is the `sᵢ = y₀ᵢûᵢ/Mᵢᵢ` of
  "Kline, Saggio & Sølvsten's leave-one-out variances" above. Their
  denominator removes the `σᵢ²σⱼ²Mᵢⱼ²/(MᵢᵢMⱼⱼ)` part of `E[sᵢsⱼ]` exactly,
  and it is exact for any variances: for `i ≠ j`,
  `E[εᵢMᵢε εⱼMⱼε] = (MᵢᵢMⱼⱼ + Mᵢⱼ²)σᵢ²σⱼ²`. It does not remove the
  `fᵢfⱼ(MΣM)ᵢⱼ` and `μ₃` terms. Those terms made the quadratic part collapse
  with a strong signal (to −42 × its true value at K/n = 0.39). Mikusheva &
  Sun do not meet them, because under their null `e(β₀)` has mean zero.
  Under alternatives, the same term is what their Theorem 3 controls with
  `Δ²·Π′Π/K → 0`. In our moment, `f` is a nuisance that is present at `ρ₀`
  itself, so this estimator inherits step 2's failure. It is not measured
  separately.
- **Weak identification.** Their Theorem 1: with Gaussian errors and
  known covariance, no test is consistent when `π′Z′Zπ/(σᵥ²√K)` stays
  bounded. Their AR test is valid without identification for the same
  reason as Proposition 6: it uses the moment at the null value only.
  Nothing in it changes Proposition 6.
- **A pre-test for the Wald interval (possible addition, not done).**
  Their Theorem 5 gives the joint limit of the JIVE-Wald statistic and of
  `F̃ = (1/(√K√Υ̂)) Σᵢ Σ_{j≠i} PᵢⱼXᵢXⱼ` (their (6)) as
  `(ξ²/(1 − 2ϱξ/ν + ξ²/ν²), ν)`, where `ξ` and `ν` are normal with
  means 0 and `μ²/(√K√Υ)`, unit variances and correlation `ϱ`. Then
  `S = μ²/(√K√Υ) > 2.5` implies a worst-case size of the 5% Wald test
  below 10%, and `F̃ > 4.14` is a 5% test of `S ≤ 2.5`. Our Wald interval
  has the same structure to first order: `ρ̂ − ρ₀ ≈ −g(ρ₀)/g′(ρ₀)`, with
  `g(ρ₀)/√V` in the role of `ξ`, `g′(ρ₀)/√Var g′` in the role of `ν`, and
  `J/√Var g′` the strength (A9 is `J/√V → ∞`). Their cut-offs would not
  carry over, because our `g` is quadratic in `ρ` and the root is confined
  to (−1, 1). Their method would: compute the worst-case Wald size over
  `ϱ` as a function of the strength, and test the strength with the
  standardised `g′`. In `tc_ar.jl`, `CS` was no longer than the Wald
  interval when `ρ` was well identified, so a pre-test would only tell
  the user when the Wald interval may also be reported. The discussion
  after Proposition 6 already treats a wide `CS` as the diagnostic.

## The first step in `CS` (2026-11-25)

Propositions 6 and 6″, and Lemmas 7–12, are stated for a fixed `C`.
`root_rho`'s projection path tests `ρ` with REsd's `C(ρ̃)`, where `ρ̃` is the
first-step root, or `C(0)` (the first-step matrix) when there is no
first-step root. `validation/mc_root_rho_hc2_skew.jl` found that
`Var y₀′C(ρ̃)y₀` over draws was 1.41 × `V` at `n` = 196.

**Corollary 6‴ (the first step does not change `CS`'s limit; proved, given
Propositions 1 and 1′).** Assume Proposition 1's conditions, so that
`ρ̃ − ρ₀ = O_p(n^{−1/2})`, and the conditions of Proposition 6 (`K/n → 0`)
or 6″ (`K/n → θ > 0`) for `C(ρ₀)`. Then `root_rho`'s `CS`, formed with
`C(ρ̃)`, has the same limiting coverage as the set formed with `C(ρ₀)`.

*Proof.* `ρ₀ ∈ CS` if and only if `g₀(ρ̃)² ≤ z²V̂_{C(ρ̃)}(ρ₀)`.
Proposition 1's step 3 gives `g₀(ρ̃) − g₀(ρ₀) = O_p(1)`, which is
`o_p(√V)` by A5. Proposition 1′(c)'s step 5 gives
`V̂_{C(ρ̃)} − V̂_{C(ρ₀)} = O_p(n^{3/4}) = o_p(V)`. It is written at `ρ̂`, but
it uses only `‖C(ρ̃) − C(ρ₀)‖_op = O_p(n^{−1/2})` and the size of `s` and
`b̂`, which are the same at `ρ₀`. Both statistics therefore differ from
those at `C(ρ₀)` by `o_p` of their scale, and Slutsky's lemma finishes. ∎

The reason is Proposition 1's step 2: `diag C(ϱ) = 0` and `C(ϱ)f = 0` hold
for every `ϱ`, so `ġ = y₀′C_ϱ(ρ₀)y₀` has mean 0 and is `O_p(√n)`. If its
mean were of order `n`, the first step would move `g₀` by `O_p(√n)`, a
first-order change.

**Not covered: the first step without identification.** Proposition 6 is
valid without A9 because it uses the moment at `ρ₀` with a fixed `C`. With
REsd's plug-in, `g₀(ρ̃)/√V_{C(ρ̃)}` is the process `Z(ϱ) = g_ϱ(ρ₀)/√V_ϱ`
evaluated at a data-dependent `ϱ`. Each `Z(ϱ)` is asymptotically `N(0, 1)`,
but when `ρ̃` does not converge, `Z(ρ̃)` need not be. The bound
`P(|Z(ρ̃)| > z) ≤ P(sup_ϱ |Z(ϱ)| > z)` holds, but is not computed. A set
that tests each candidate `ρ` with `C(ρ)` itself, continuously updated,
uses the fixed `C(ρ₀)` at `ρ₀`, so Proposition 6 covers it as it stands. It
would cost an `n × n` solve per grid point, because it is no longer a
quartic in `ρ`. Its coverage is the "fixed `C(ρ₀)`" column below.

**Measured (`tc_first_step.jl`).** The released `root_rho` is run on
`y = (I − ρ₀W)⁻¹(f + ε)` with `ρ₀` = 0.4 and the basis `[x, tensor hats]`.
For each draw, the script compares the moment at `C(ρ̃)` with the moment at
`C(ρ₀)`. It reports `d = g₀(ρ̃) − g₀(ρ₀)`, its linear term
`d_lin = (ρ̃ − ρ₀)·y₀′C_ϱ(ρ₀)y₀` (`C_ϱ` by central difference), and
`V_own`, the exact `V` at the draw's `C(ρ̃)` held fixed. Coverage at `ρ₀`
is computed on the same draws for four sets: `root_rho`'s `CS`; the oracle
`|g₀(ρ̃)| ≤ 1.96√V_own`; and the HC2 test at the fixed `C(ρ₀)` and at the
fixed `C(0)`.

| part | cells | `√n·sd ρ̃` | `n·Var d/V` | corr(`d`, `d_lin`) | `CS` | fixed `C(ρ₀)` | `CS` − fixed `C(ρ₀)`, same draws |
|---|---|---|---|---|---|---|---|
| A: kNN-6, n = 196 → 1600, K/n ≈ 0.09 | 16 | 1.35–1.59 | 1.47–2.46 | 0.955 → 0.994 | 0.940–0.961 | 0.938–0.958 | −0.004 to +0.003 |
| B: kNN-20, n = 400, K/n 0.21 and 0.31 | 8 | 5.25–6.39 | 7.4–22.1 | 0.67–0.79 | 0.946–0.967 | 0.949–0.973 | −0.009 to +0.003 |
| C: the skew cell, n = 196 | 1 | 2.74 | 27.9 | 0.78 | 0.947 | 0.946 | +0.001 |

- **Identified (A): the corollary's rate is visible.** `n·Var d/V` stays
  at 1.47–2.46 from `n` = 196 to 1600, with no trend, so `d = O_p(1)`
  against `√V = O(√n)`. `d_lin` explains `d`: the correlation rises with
  `n`, from 0.955–0.968 at `n` = 196 to 0.991–0.994 at 1600, and the regression slope
  is 0.96–1.06. Membership of `ρ₀` in `CS` and in the fixed-`C(ρ₀)` set
  differs by at most 0.4 points in coverage. `g₀(ρ̃)/√V_own` has variance
  0.955–1.081 (`a` = 1 and 4, constant and rough variances).
- **Weakly identified (B): no damage measured.** These are `tc_ar.jl`'s
  weak cells, with `sd ρ̃` 0.26–0.32. There is no first-step root in 1.8–5.4%
  of draws. The second-order terms matter here (`corr(d, d_lin)`
  0.67–0.79), and `Var d` is 2–6% of `V`. `CS` covers 0.946–0.967. The
  fixed `C(ρ₀)` covers 0.949–0.973 and the fixed `C(0)` 0.952–0.976. So
  REsd's plug-in lowers coverage by at most 0.9 points against the
  continuously updated set, and never below 0.946. This is evidence, not
  proof. The gap above stays open.
- **The 1.41 is a scale mixture, not a failure (C).** Here
  `Var g₀(ρ̃)/V` = 1.355 and `E V_own/V` = 1.114, but
  `g₀(ρ̃)/√V_own` has variance 0.969 and `CS` covers 0.947. Since
  `g₀(ρ̃) = t√V_own` with `t = g₀(ρ̃)/√V_own`,
  `E g₀(ρ̃)² = E V_own·E t² + Cov(V_own, t²)`. The covariance is about
  0.27 `V`: draws whose `C(ρ̃)` carries a larger variance also have larger
  standardised moments. `V̂` is formed at the same `C(ρ̃)`, so it tracks
  `V_own`. The right target for a validation is `V_own`, as part 2 of that
  script already used, not the variance across draws.

## Two real-data runs (2026-11-25)

Everything above is checked on simulated designs. These two runs put
`root_rho` on real `W`, real leverage and real errors, to see which
assumptions bind and where the guards fire. Both use Portuguese data from
INE on CAOP boundaries (notebooks/data; the INE and DGT credits are in the
scripts and the provenance files).

- `tc_portugal.jl`: the 278 mainland municipalities. y = purchasing power
  (2023), or its log; X = log density and the ageing ratio (notebook 11's
  SAR).
- `tc_portugal_parishes.jl`: the 2,882 mainland parishes, on the 2013
  parish map. y = log mean gross declared income per taxpayer (2021); X =
  log density, unemployment rate and illiteracy rate (Census 2021).

The surface is `tensor_pspline` on the centroids, in km. W is queen
contiguity and kNN-6 (rook as well for the municipalities).

**What was found in the code.** The penalised path refused every basis
with empty columns, which is every `tensor_pspline` on an irregular region,
because the full-rank check ran before the path was chosen (AUDIT 37,
fixed). The projection ran only at small `k`: `k = 4` for the
municipalities, `k = 6` for the parishes. Beyond that some unit is alone
in a hat's support, its leverage is 1, and the 0.99 guard refuses the fit,
correctly. So on real regions the penalised smoother is the usable path,
and the projection is a coarse check on it. At `n` = 2,882 each fit took
1 to 2 s.

**What was found in the data.** `ρ̂` (queen):

| fit | municipalities, y = pp | parishes, y = log income |
|---|---|---|
| ML SAR, no surface | 0.38 | 0.70 |
| `root_rho`, no surface | 0.40 | 0.62 |
| projection (k = 4; k = 6) | 0.17, CS includes 0 | 0.47, CS [0.42, 0.53] |
| smoother, stiffest (λ = 100) | 0.24–0.25 (df 6.6–8.3) | 0.505–0.518 (df 15–21) |
| smoother, most flexible | −0.09 to +0.21 (df ≥ 12) | 0.428 (df 226) |

- **Municipalities.** Over all 72 smoother fits (two forms of `y`, three
  `W`, `k` = 8, 12, 16, λ = 0.1–100), `ρ̂` is 0.18 to 0.27 at `df` 6.6 to
  9.5, where `CS` excludes 0 in 22 of 24, and −0.09 to +0.21 at `df ≥ 12`,
  where `CS` includes 0 in all 48. With 278 units a surface with more than
  about 12 degrees of freedom leaves too little to identify `ρ`, and what
  can be identified is small. The 0.4 of the SAR is mostly the trend.
- **Parishes.** The lag survives. Over all 16 smoother fits (two `W`,
  `k` = 16 and 24, λ = 0.1–100), `ρ̂` is 0.43 to 0.55 and every `CS`
  excludes 0, with a half-width of about 0.05. The surface takes about a
  third of the no-surface `ρ̂`, not all of it.
- **The drift.** In both runs `ρ̂` falls as the surface becomes more
  flexible: at fixed `k` as λ falls, and at fixed λ as `k` grows. On the
  parishes (queen) it goes from 0.518 at `df` 15 to 0.428 at `df` 226,
  and it has not levelled off. The theory reads this two ways. The
  shrinkage bias of the smoother is `f′Af` at the true `ρ`, and it grows
  with λ (Proposition 4); a stiffer fit leaves part of `f` in the residual,
  and that part loads on `Wy`. So the stiff fits are biased upwards, and
  the flexible end is the one to report, as "Choosing the basis" in the
  docs says. But the flexible end has no plateau, and no result covers
  that case: Geniaux's appendices A–C, as read here, treat a fixed basis,
  and give no theory for choosing where `ρ̂` levels off. The
  bias-aware interval is the principled answer, and here it cannot be used:
  its pilot is a projection, and the projection does not run past `k = 6`.
- **The errors.** The parish residuals (queen, `k` = 24, λ = 1) have
  skewness 0.36, excess kurtosis 2.1, and spatially clustered variance
  (Moran's I of `e²`, z = 7.8). The largest are rich urban parishes
  (Parque das Nações +6.0, Belém +5.6 standard deviations). The municipal
  residuals have skewness 0.95 and Moran's I of `e²` z = 3.0. Both are
  outside the homoskedastic worst case of Lemma 8, and inside the case
  Lemma 11 bounds only by a rate: `V̂`'s bias under heteroskedasticity has
  no usable constant yet (item 3 of "Still to do"). On the smoother path
  `vhat_worst_bias` is not computed at all.

**What it points to.** Three items, recorded as item 8 of "Still to do":
a pilot for the bias-aware interval that runs on an irregular region (the
smoother itself, or a projection on the occupied cells only); a usable
heteroskedastic constant, since the real errors are heteroskedastic; and a
rule for the flexible end when `ρ̂` does not level off.

## A smoother as the pilot (2026-11-25)

Proposition 7's plug-in estimates `q = v′Π⁺v` from the projection
`P_Zy₀(ρ̂₀)`. On an irregular region the projection does not run at the `k`
the smoother needs ("Two real-data runs"): a unit alone in the support of a
basis function has leverage 1, and `Z` is rank-deficient. Here the pilot is
a second smoother, `S_p = Z G_p⁻¹Z′` with `G_p = Z′Z + λ_pΩ̃`, `λ_p > 0` and
the candidates' own penalty `Ω̃`. It needs only `G_p ≻ 0`, as the smoother
itself does (AUDIT 37). The price is that it shrinks `f`, so it estimates
`‖Υ_pf‖`, not `‖Υf‖`. Lemma 13 bounds the gap by two constants that the
data do not enter.

Notation, in `root_rho`'s terms. `Z = [X, B]`, and `Ω̃` is the penalty on
`Z` (zero on the `X` block). `N` has rows spanning `range(Ω̃)` and
`N′N = Ω̃⁺` (`_penalty_parts`). For a candidate `λ`, `T = Z′M_λW`, so
Lemma 4's linear term is `ℛ‖NTf‖` and `q = ‖NTf‖²`. For the pilot,
`M_p = I − S_p`, `mᵢ = (M_p²)ᵢᵢ`, `Υ_p = NTS_p` and `cᵢ = ‖Υ_peᵢ‖²`. Fix
`m̲ ∈ (0, 1)` (0.01 in the package), let `𝒪 = {i : mᵢ ≥ m̲}`, and

- `ω_p = ‖NTM_pZN′‖_op`, the pilot's shrinkage seen through the candidate;
- `r_p = ‖M_pZN′‖_op`, the largest `‖M_pf‖/ℛ` over the class;
- `c̄_p = max_{i∈𝒪} cᵢ/mᵢ`.

`M_pZ = λ_pZG_p⁻¹Ω̃`, so both norms are of `K`-column matrices.

**Lemma 13 (a smoother as the pilot; proved).** Let `f = Zψ` with
`ψ′Ω̃ψ ≤ ℛ²`, and `y₀ = f + ε` with independent errors, `E εᵢ = 0`,
`E εᵢ² = σᵢ² ≤ σ̄²`. Let `e = M_py₀`, `ŝᵢ = eᵢ²/mᵢ` for `i ∈ 𝒪` and
`ŝᵢ = 0` otherwise, and

    q̂_p = ‖Υ_py₀‖² − Σᵢ cᵢŝᵢ + c̄_p ℛ²r_p².

Then:

(a) `‖NTf‖ ≤ ‖NTS_pf‖ + ℛω_p`, and `‖M_pf‖ ≤ ℛr_p`.

(b) `E‖Υ_py₀‖² = ‖NTS_pf‖² + Σᵢ σᵢ²cᵢ`.

(c) `E Σᵢ cᵢŝᵢ = Σ_{i∈𝒪} cᵢ((M_pf)ᵢ² + Σⱼ(M_p)ᵢⱼ²σⱼ²)/mᵢ`.

(d) `E q̂_p ≥ ‖NTS_pf‖² + Σ_{i∉𝒪} σᵢ²cᵢ − Δ`, with
`|Δ| ≤ σ̄²m̲⁻¹ Σᵢ cᵢ(S_p²)ᵢᵢ ≤ σ̄²m̲⁻¹‖Υ_p‖_op‖Υ_p‖_F (tr S_p²)^{1/2}`. With
equal variances, `Δ = 0`.

*Proof.* (a) Split `ψ = ψ₀ + ψ₁` with `ψ₀ ∈ null(Ω̃)` and
`ψ₁ ∈ range(Ω̃)`. As in Lemma 4(a), `G_pψ₀ = Z′Zψ₀`, so `S_pZψ₀ = Zψ₀` and
`M_pf = M_pZψ₁`. With `N = Λ^{−1/2}E′` (`E` the eigenvectors of `Ω̃` on its
range, `Λ` their eigenvalues), `z = Λ^{1/2}E′ψ₁` gives `N′z = EE′ψ₁ = ψ₁`
and `‖z‖² = ψ′Ω̃ψ ≤ ℛ²`. So `M_pf = M_pZN′z`, which gives the second
claim, and `NTf = NTS_pf + NTM_pZN′z`, which gives the first.
(b) `Υ_pf = NTS_pf`, and `E ε′Υ_p′Υ_pε = Σᵢ σᵢ²cᵢ` for independent,
mean-zero errors.
(c) `eᵢ = (M_pf)ᵢ + (M_pε)ᵢ`, so `E eᵢ² = (M_pf)ᵢ² + Σⱼ(M_p)ᵢⱼ²σⱼ²`.
(d) By (b) and (c), `E q̂_p − ‖NTS_pf‖²` is the sum of three parts.
- `c̄_pℛ²r_p² − Σ_{i∈𝒪} cᵢ(M_pf)ᵢ²/mᵢ ≥ c̄_pℛ²r_p² − c̄_p‖M_pf‖² ≥ 0`, by (a).
- `Σ_{i∉𝒪} σᵢ²cᵢ`.
- `Σ_{i∈𝒪} cᵢ(σᵢ² − Σⱼ(M_p)ᵢⱼ²σⱼ²/mᵢ) =: −Δ`. Since `mᵢ = Σⱼ(M_p)ᵢⱼ²`,
  the bracket is `Σ_{j≠i}(S_p)ᵢⱼ²(σᵢ² − σⱼ²)/mᵢ`, which is 0 with equal
  variances and at most `σ̄²(S_p²)ᵢᵢ/m̲` in absolute value. The eigenvalues
  of `S_p` are in `[0, 1]`, so `(S_p²)ᵢᵢ ≤ 1` and
  `Σᵢ(S_p²)ᵢᵢ² ≤ tr S_p²`. Cauchy–Schwarz with
  `Σcᵢ² ≤ maxᵢcᵢ · Σcᵢ ≤ ‖Υ_p‖_op²‖Υ_p‖_F²` gives the last bound. ∎

So the plug-in errs upwards, except for `Δ`. Units outside `𝒪` are not
dropped: their `σᵢ²cᵢ` stays in `q̂_p`, which makes it larger. Nothing in
(d) needs `Z` to have full rank, or a unit to have leverage below 1 in a
projection.

**Proposition 7″ (the bias-aware interval with a smoother as the pilot;
proved, given Proposition 7 and Lemma 13).** In Proposition 7, replace
`ρ̂₀` by the root `ρ̂_p` of the pilot smoother's moment `A_p` (the sign
rule), the debiased `q̂_λ` by `q̂_p` of Lemma 13 at `y₀(ρ̂_p)` (with
`e = M_py₀(ρ̂_p)`), and the bound by

    b̂_λ = ℛ(q̂_p)₊^{1/2} + ℛ²(χ̄_λ + ω_{p,λ}),   t̂_λ = b̂_λ/√V̂_λ.

Assume, along `f = f_n ∈ F(ℛ)`:
- (i″) the conditions of Proposition 4(c) and of the Corollary for `A_p`,
  with `|f′A_pf|/√V_p = O(1)`, so that `ρ̂_p − ρ₀ = O_p(n^{−1/2})`;
- (ii) and (iii) of Proposition 7;
- (iv″) (iv) with `Υ_p` in place of `Υ_λ` and `tr S_p²` in place of `K`:
  `u_p = ℛ‖Υ_p‖_op/√V_λ → 0`, `w_p = ℛ‖Υ_p‖_F/√V_λ = O(1)`, and
  `u_p(tr S_p²)^{1/2} → 0`;
- (v″) `u_pℛr_p = O(1)`.

Then (a), (c) and (d) of Proposition 7 hold, and so does (b) with
`ℓ⁺_λ = cv(t̄⁺_λ)√V_λ/J_λ`, where
`t̄⁺_λ = (ℛ(q⁺)₊^{1/2} + ℛ²(χ̄_λ + ω_{p,λ}))/√V_λ` and `q⁺ = E q̂_p` at
`ρ₀`.

*Proof.* Follow Proposition 7, step 2, with `Υ_p` for `Υ`.
- **The square.** `‖Υ_py₀(ρ̂_p)‖²` expands as in step 2, with `t₀ = ρ̂_p − ρ₀`.
  Its terms beyond `‖Υ_pf‖² + ‖Υ_pε‖²` are `o_p(V/ℛ²)` under (iv″).
- **The correction.** `Σ_{i∈𝒪} cᵢeᵢ²/mᵢ = y₀′M_pDM_py₀`, with
  `D = diag(cᵢ/mᵢ)` on `𝒪` and 0 elsewhere.
  - Its quadratic part in `ε` has variance at most `c‖M_pDM_p‖_F² ≤ c‖D‖_F²`,
    since `‖M_p‖_op ≤ 1`. Also `‖D‖_F² ≤ m̲⁻²Σcᵢ² ≤ m̲⁻²‖Υ_p‖_op²‖Υ_p‖_F²`.
    Scaled by `ℛ²/V`, it is `O_p(u_pw_p) → 0`.
  - Its linear part, `2f′M_pDM_pε`, has variance at most
    `4σ̄²c̄_p²‖M_pf‖² ≤ 4σ̄²c̄_p²ℛ²r_p²`. With `c̄_p ≤ ‖Υ_p‖_op²/m̲`, it is
    `O_p(u_p²ℛr_p) = O_p(u_p) → 0` when scaled, by (v″).
  - Moving from `ρ₀` to `ρ̂_p` changes `eᵢ` by `−t₀(M_pWy)ᵢ`. With `mᵢ ≥ m̲`
    on `𝒪`, step 2's bound applies with `M_p` for `M₀`, and
    `Σᵢcᵢ²eᵢ² ≤ 2Σᵢcᵢ²(M_pε)ᵢ² + 2 maxᵢcᵢ²‖M_pf‖²`. The first part gives
    `O_p(u_pw_p + u_p²)` as there. The second adds `O_p(u_p²ℛr_p) = O_p(u_p)`
    by (v″). Both vanish.
- **The constant.** `ℛ²c̄_pℛ²r_p²/V ≤ (u_pℛr_p)²/m̲ = O(1)` by (v″). So it is
  bounded, and it is not random.
- **Lemma 13(d).** `ℛ²|Δ|/V ≤ σ̄²m̲⁻¹·w_p·u_p(tr S_p²)^{1/2} → 0` by (iv″).

So `ℛ²(q̂_p − q⁺)/V → 0` in probability, and `t̂_λ − t̄⁺_λ → 0`. By
Lemma 13(a) and (d), `ℛ√q ≤ ℛ‖NTS_pf‖ + ℛ²ω_p ≤ ℛ(q⁺ + |Δ|)^{1/2} + ℛ²ω_p`,
since `‖NTS_pf‖² ≤ q⁺ + |Δ|` by Lemma 13(d). So `t̄⁺_λ ≥ t̄_λ − o(1)`. `cv` is increasing and 1-Lipschitz (step 1), so
`cv(t̂_λ) ≥ cv(t̄_λ) − o_p(1)`, and steps 3 and 4 apply unchanged. For (b),
the half-lengths converge to `ℓ⁺_λ`, which is deterministic. ∎

**What the pilot costs, and how to choose `λ_p`.** `ω_p` and `c̄_pr_p²`
are paid at every `ℛ`. As `λ_p → 0`, `S_p` tends to `P_Z` when
`G_p ≻ 0`, so `M_pZ → 0` and both constants vanish: the pilot becomes the
projection, and Proposition 7's plug-in is recovered where the projection
runs. But on an irregular region the units of leverage 1 then have
`mᵢ → 0`. They leave `𝒪` and add their `σᵢ²cᵢ` to `q̂_p`. A larger `λ_p`
keeps them in `𝒪` and makes `q̂_p` less noisy, but `ω_p` and `r_p` grow.
Neither end is always better, so `λ_p` is a tuning constant, not an
estimate. Any fixed `λ_p` gives valid intervals. Choosing it from the data
needs no Bonferroni correction, unlike λ in Proposition 7(c): see Corollary 7⁗
("Choosing `λ_p` by the bound", after Proposition 7‴). The package uses the
smallest candidate λ by default. (Until 2026-12-03 this remark said that
choosing `λ_p` from the data needs Bonferroni; that was too strict.)

**Measured** (`validation/mc_root_rho_pilot.jl`, through `root_rho`, R = 300
per cell, λ on `10^(-2:0.5:2)`, the pilot at `λ_p = 0.01`). Design A: n = 900
uniform on the triangle `u + v ≤ 1`, `tensor_pspline(u, v; k = 15)` over the
box (89 of 225 columns empty, rank 137 of 226), kNN-6, heteroskedastic
normal errors, `f = x + a·sin(2πu)cos(πv)`. Design B: the same `f` on the
full square, with a 15 × 15 hat basis of full rank, where both pilots run.

| design | `a` | `ℛ` | coverage | half-length | mean `b̂/√V̂` |
|---|---|---|---|---|---|
| A | 1 | 0 | 0.550 | 0.064 | 0 |
| A | 1 | `ℛ*` | 0.953 | 0.091 | 0.47 |
| A | 1 | `4ℛ*` | 0.940 | 0.108 | 0.25 |
| A | 4 | 0 | 0.000 | 0.036 | 0 |
| A | 4 | `ℛ*` | 0.973 | 0.105 | 0.26 |
| A | 4 | `4ℛ*` | 1.000 | 0.162 | 1.47 |
| B, projection pilot | 1 | `ℛ*` | 0.960 | 0.1007 | 0.40 |
| B, smoother pilot | 1 | `ℛ*` | 0.960 | 0.1009 | 0.40 |
| B, projection pilot | 4 | `ℛ*` | 0.970 | 0.1300 | 0.63 |
| B, smoother pilot | 4 | `ℛ*` | 0.973 | 0.1303 | 0.63 |

- **Validity holds in every cell.** No cell with `ℛ ≥ ℛ*` covers below
  0.940 (Monte Carlo SE 0.013). The criterion set before the run was
  0.93–0.99, and one cell is above it: A, `a = 4`, `4ℛ*`, at 1.000. That is
  the conservative side, and it has a cause. `ω_p` and `c̄_pℛ²r_p²` grow with
  `ℛ²`, and the chosen λ is then the pilot's own (0.01), where `b̂/√V̂` is
  1.47 against 0.26 at `ℛ*`. So an `ℛ` that is too large costs more length
  with this pilot than with the projection. The criterion is recorded as
  failed in the output, and not moved.
- **Power.** Without a bias allowance the shrinkage bias is not covered
  (0.550 and 0.000), so the constants are doing work.
- **Where both pilots run, the smoother costs nothing.** In design B the
  half-lengths agree to 0.3%, and the coverages to one draw in 300. At
  `λ_p = 0.01` the pilot is close to the projection, as the remark above
  predicts.
- **No unit left `𝒪`** in any draw of either design.
- **Real data.** On the 2,882 Portuguese parishes (queen, `k` = 24,
  λ ∈ {0.1, 1, 10, 100}), with `ℛ` stated as m times the roughness `ℛ̂` of
  the smoother's own surface at λ = 1, the chosen interval is
  [0.370, 0.487], [0.355, 0.502] and [0.310, 0.547] for m = 1, 2 and 4, and
  λ = 0.1 is chosen each time. On the 278 municipalities (`k` = 12) it is
  [−0.16, 0.47] to [−0.34, 0.64]. The stiff fits, whose `ρ̂` is near 0.5 on
  the parishes, get half-lengths from 0.34 (m = 1) to 1.7 (m = 4), so their
  upward bias is priced and they are not chosen. That answers item 8(c) for
  this data set: the drift of `ρ̂` with `df` is within what the bound allows
  for the stiff fits, and the interval at the flexible end excludes 0 even
  at m = 4 (`examples/34_root_rho.jl`, section 8). It does not give a
  general stopping rule.

## A smoother as the pilot, with a reference basis (2026-12-03)

Lemma 13 needs `f = Zψ`, so it does not cover Lemma 5's class on a finer
reference basis. Lemma 5 in turn splits `Wf = W·P_Zf + W·Mf` with the
projection, which does not run where Lemma 13 is needed. But Lemma 5 uses
`P_Z` only as an algebraic split: any pilot that reproduces the unpenalised
functions splits `f` as well, and the pilot's shrinkage then moves into the
quadratic term, where Lemma 5 already puts the projection's remainder.

Notation as in "A smoother as the pilot" and Lemma 5: `Z = [X, B]` with
penalty `Ω̃`; `Z̃ = [X, B̃]` with penalty `Π̃` (zero on the `X` block),
`Ñ` with rows spanning `range(Π̃)` and `Ñ′Ñ = Π̃⁺`; `S_p = ZG_p⁻¹Z′`,
`G_p = Z′Z + λ_pΩ̃ ≻ 0`, `M_p = I − S_p`. For a candidate `λ`,
`A_λ = M_λW + M_λD_λM_λ`, and

- `T̃_λ = (M_λZ̃)′W` and `Υ̃_p = ÑT̃_λS_p`, with `cᵢ = ‖Υ̃_peᵢ‖²`;
- `Q̃_{p,λ} = (M_λZ̃)′W(M_pZ̃) + (M_λZ̃)′D_λ(M_λZ̃)`, and `χ̃_{p,λ}` the
  largest `|eigenvalue|` of `Ñ sym(Q̃_{p,λ}) Ñ′`;
- `r̃_p = ‖M_pZ̃Ñ′‖_op`, the largest `‖M_pf‖/ℛ̃` over the class;
- `mᵢ`, `𝒪` and `c̄_p = max_{i∈𝒪} cᵢ/mᵢ` as in Lemma 13.

`M_pZ̃ = Z̃ − Z(G_p⁻¹Z′Z̃)`, so it costs one `K × K̃` solve.

**Lemma 14 (a smoother pilot on a reference basis; proved).** Assume
Lemma 5's (R), read for `Z`: `Z̃·null(Π̃) ⊂ Z·null(Ω̃)`. Let
`f = Z̃ψ̃ ∈ F̃(ℛ̃)`, split `ψ̃ = ψ̃₀ + ψ̃₁` as in Lemma 4, and let
`y₀ = f + ε` with independent errors, `E εᵢ = 0`, `E εᵢ² = σᵢ² ≤ σ̄²`.
Then:

(a) `M_pZ̃ψ̃₀ = 0` and `M_λZ̃ψ̃₀ = 0`, so `M_pf = M_pZ̃ψ̃₁`.

(b) `β(λ) = f′A_λf = ψ̃₁′ṽ_p + ψ̃₁′Q̃_{p,λ}ψ̃₁`, with `ṽ_p = T̃_λS_pf`.

(c) `ṽ_p ∈ range(Π̃)` and `Q̃_{p,λ}ψ̃₀ = 0 = ψ̃₀′Q̃_{p,λ}`, so
`|β(λ)| ≤ ℛ̃‖Ñṽ_p‖ + ℛ̃²χ̃_{p,λ}`.

(d) With `q̂_p = ‖Υ̃_py₀‖² − Σᵢ cᵢŝᵢ + c̄_pℛ̃²r̃_p²` (Lemma 13's form),
`E q̂_p ≥ ‖Ñṽ_p‖² + Σ_{i∉𝒪} σᵢ²cᵢ − Δ`, with `Δ` and its bound as in
Lemma 13(d).

(e) With `S_p = P_Z` (the projection pilot), `ṽ_p` and `Q̃_{p,λ}` are
Lemma 5's `ṽ_λ` and `Q̃_λ`.

*Proof.* (a) By (R), `Z̃ψ̃₀ = Zφ₀` with `Ω̃φ₀ = 0`, so `G_pφ₀ = Z′Zφ₀`
and `S_pZφ₀ = Zφ₀`; the same holds for `S_λ` (Lemma 4(a)).
(b) Lemma 4(a)'s argument uses only `M_λf₀ = 0`, so
`β = f₁′M_λWf + f₁′M_λD_λM_λf₁`. Write `Wf = WS_pf + WM_pf` and use (a):
`M_pf = M_pZ̃ψ̃₁` and `M_λf₁ = M_λZ̃ψ̃₁`.
(c) `ψ̃₀′ṽ_p = (M_λZ̃ψ̃₀)′WS_pf = 0` by (a). Both factors of each term of
`Q̃_{p,λ}` are `M_λZ̃` or `M_pZ̃`, which vanish on `ψ̃₀`. The rest is
Lemma 4(b) and (c).
(d) `Υ̃_pf = ÑT̃_λS_pf = Ñṽ_p`, so (b)–(d) of Lemma 13 hold with `Υ̃_p` for
`Υ_p`. In its first part, `‖M_pf‖ ≤ ℛ̃r̃_p` by (a), as `‖M_pf‖ ≤ ℛr_p` was.
(e) `P_ZM = 0` gives `M_pZ̃ = MZ̃` and `S_pf = f_B`. ∎

(e) is about `ṽ_p` and `Q̃_{p,λ}`, not the whole bound. As `λ_p → 0` the
smoother pilot's `b̂_λ` tends to a limit near the projection pilot's but not
equal to it, for two reasons. The smoother keeps `c̄_pℛ̃²r̃_p²`, which tends
to `c̄ℛ̃²r̄²` (`r̄` of Proposition 7′), a term Proposition 7′ drops by its
condition (v). And the two pilots' first-step roots differ. Measured on
testset 54c's draw (n = 400, `k` = 6, reference `k` = 10): the limit is
0.06% from the projection's bound on Julia 1.13 and 0.45% on 1.10.

**Compared with Lemma 13, there is no `ω_p`.** The linear term's target is
`‖Υ̃_pf‖` itself, which `Υ̃_py₀` estimates, and the pilot's shrinkage
`WM_pf` is in `Q̃_{p,λ}` instead. Lemma 13 could be written the same way;
`χ̃` of the joined matrix is at most `χ̄_λ + ω_p`, so it would be no looser.
It is left as it is.

**Proposition 7‴ (the bias-aware interval with a smoother pilot and a
reference basis; proved, given Proposition 7″ and Lemma 14).** In
Proposition 7″, replace `F(ℛ)` by `F̃(ℛ̃)`, `q̂_p` by Lemma 14's, and the
bound by `b̂_λ = ℛ̃(q̂_p)₊^{1/2} + ℛ̃²χ̃_{p,λ}`. Assume (i″), (ii) and (iii)
of Proposition 7″, and (iv″) and (v″) with `Υ̃_p`, `ℛ̃` and `r̃_p`. Then the
conclusions of Proposition 7″ hold over `F̃(ℛ̃)`.

*Proof.* Proposition 7″'s proof, with Lemma 14 in place of Lemma 13. Its
last step becomes `ℛ̃‖Ñṽ_p‖ ≤ ℛ̃(q⁺ + |Δ|)^{1/2}`, by Lemma 14(d), with no
`ω` term. `f ∉ span(Z)` enters only through (i″): the pilot's root has the
bias `f′A_pf/J_p`, which (i″) keeps `O(n^{−1/2})`, as Proposition 7′(i)
does for the projection. ∎

**Checked** (`tc_pilot_reference.jl`, rules fixed before the run; n = 900 on
the triangle, `[X, B]` of rank 138 of 226, `λ_p` = 0.01, reference
`tensor_pspline(u, v; k = 20)`): the decomposition (b) holds to 9e-16 over
60 draws, `ψ̃` up to 50 times the unit scale; (c)'s range conditions to
6e-15, and its bound in every draw; the exact `E q̂_p` matches Monte Carlo
(R = 4000) within |z| ≤ 1.23 in six cells, and errs upward by 3–49%; and on
the square, with a full-rank `Z`, `ṽ_p` and `Q̃_{p,λ}` tend to Lemma 5's as
`λ_p` falls (relative difference 0.22, 3.7e-3, 3.7e-5 at `λ_p` = 1e-2,
1e-4, 1e-6).

**Validated** (`validation/mc_root_rho_pilot_reference.jl`, criteria fixed
before the run; n = 900, R = 300, reference `k = 30`, the released
`root_rho` with λ chosen by length). On the triangle, with the smoother
pilot:

| Cell | `k` | `a` | `ℛ` | Coverage | Half-length |
|---|---|---|---|---|---|
| 1 | 15 | 4 | `ℛ̃*` | 0.987 | 0.111 |
| 2 | 15 | 1 | `ℛ̃*` | 0.947 | 0.080 |
| 3 | 15 | 4 | `4ℛ̃*` | 1.000 | 0.318 |
| 4 | 6 | 4 | `ℛ̃*` | 1.000 | 0.315 |
| 5, no reference | 6 | 4 | `ℛ̃*` | 0.320 | 0.067 |

On the square (full rank, both pilots, the same draws), `k = 15`, `a = 4`,
`ℛ̃*`: the projection pilot covered 0.977 (half-length 0.1396), the
smoother pilot 0.977 (0.1398, a ratio of 1.001). Both criteria are met:
cells 1–4 and the square's smoother cell within 0.93–1.00, and cell 5 below
0.90. Without the reference, the coarse basis's remainder is not covered
(0.320), so the reference is doing work. No unit left `𝒪` in any cell.
Cell 5's `ℛ` was changed after a smoke run at R = 2 and before the real run:
the first plan stated it by `basis_roughness(f, basis, penalty; X)`, which on
this rank-deficient basis gave 1438. The script's header records this.

### Choosing `λ_p` by the bound (2026-12-03)

The choice of λ in Proposition 7(c) changes which estimator is reported, so
the selection must be paid for. `λ_p` changes only the estimate of the bias
bound for a fixed estimator `ρ̂_λ`. For each fixed `λ_p`, the proofs of
Propositions 7″ and 7‴ give a deterministic limit `t̄⁺_{λ,p}` of the
scaled bound `t̂_{λ,p} = b̂_{λ,p}/√V̂_λ` with `t̄⁺_{λ,p} ≥ t̄_λ − o(1)`. Each
limit lies above the true scaled bias, so their minimum does too.

**Corollary 7⁗ (the shortest pilot over a fixed grid; proved, given
Propositions 7″ and 7‴).** Let `𝒫` be a finite set of pilot values `λ_p`,
fixed in advance or chosen from the design (`X`, `W`, the bases, the
penalties and `ℛ`) but not from `y`. Assume the conditions of
Proposition 7″ (or 7‴) for every `λ_p ∈ 𝒫`. For each candidate λ, let
`t̂_λ = min_{p∈𝒫} t̂_{λ,p}`. Then (a), (c) and (d) of Proposition 7 hold
with `t̂_λ` in place of the single pilot's, and (b) holds with
`t̄⁺_λ = min_{p∈𝒫} t̄⁺_{λ,p}`. If a pilot has no admissible root in a
sample and is dropped from the minimum, the conclusions still hold.

*Proof.* `𝒫` is finite, so the convergence `t̂_{λ,p} − t̄⁺_{λ,p} → 0` in
probability holds jointly over `p ∈ 𝒫`. The minimum is 1-Lipschitz in the
sup norm, so `t̂_λ − min_p t̄⁺_{λ,p} → 0` in probability. Every `t̄⁺_{λ,p}`
is at least `t̄_λ − o(1)`, so their minimum is too. So
`cv(t̂_λ) ≥ cv(t̄_λ) − o_p(1)`, which is all that steps 3 and 4 of
Proposition 7's proof use. The limit in (b) is deterministic. A pilot
with no admissible root has `ρ̂_p` undefined with probability tending to 0
under (i″), and dropping a member of `𝒫` can only raise the minimum. ∎

The corollary does not need Bonferroni because the minimum is over
estimates of a bound, each consistent for a number above the truth. It is
an asymptotic statement. In a finite sample the minimum of several noisy
estimates sits below the minimum of their means, which is why it was
measured.

**Measured** (`tc_pilot_grid.jl`, rules fixed before the run). The design
is the triangle with n = 900 and `k = 15` (`[X, B]` rank-deficient), with
`𝒫 = {1e-3, 1e-2, 1e-1, 1}`. No pilot was dropped: the largest `Sᵢᵢ` is
0.979 at `λ_p = 1e-3`. Candidates λ ∈ {0.1, 1, 10}, `f` exactly in the
class with `a ∈ {1, 4}`, and the bound at `ℛ` and `4ℛ`, for both Lemma 13
and Lemma 14. There are R = 2000 draws per surface, each pilot's root is
estimated in every draw, and V is exact. The implied coverage
`E[Φ(c − t̄) − Φ(−c − t̄)]`, with `c = cv(t̂)`, isolates the bound's
estimation.
- C1 passes: at every pilot's limit `q⁺_p`, the bound covers `|β|` in
  every cell.
- C2 passes: the shortest pilot's implied coverage is 0.9502–1.000 over
  the 24 cells, against the rule of at least 0.94. It is at most 0.0049
  below the lowest single pilot and at most 0.0083 below `λ_p = 0.01`. The
  lowest cell (0.9502) is one where the bias is negligible (`t̄` = 0.007).
- **The pull** of the minimum below the smallest mean is 0.01–0.45 sd of
  `t̂_min`.
- **The gain is small.** The mean ratio of the shortest pilot's `cv`
  to the `cv` at `λ_p = 0.01` is 0.970–1.000, so the interval is at most
  3% shorter.
- **The picks spread over the whole grid**, and `λ_p = 1e-3` is picked
  most often. In the cells at `4ℛ`, `λ_p = 1` is almost never picked. In
  the cells at `ℛ`, it is picked often, because there `c̄_pℛ²r_p²` is small
  and the larger `λ_p` is less noisy.

## A third real-data run: the Dutch districts (2026-11-26)

`tc_netherlands_districts.jl`: the 3,182 Dutch districts (wijken) of CBS's
Wijk- en Buurtkaart 2023 (notebooks/data; the CBS credit, CC BY 4.0, is in
the script and the provenance file). y = log mean WOZ value of a dwelling;
X = log density, % owner-occupied, % with a country of origin outside
Europe. W is queen contiguity (5.6 neighbours on average). House values
have a strong national gradient, so this is a harder test of whether the
lag is a trend than the Portuguese income data.

**What was found in the code.** The positive-definiteness check of
`Z′Z + λΩ̃` used the raw eigenvalue ratio, which depends on the units of
`X`; with two percentage columns it refused the fit at `k = 16`,
λ = 0.1 (AUDIT 38, fixed: the check is now made on the equilibrated
matrix). The smoother pilot ran with no unit left out of `𝒪`. Each
bias-aware fit (four λ) took 6 to 9 s.

**What was found in the data.** `ρ̂` (queen):

| fit | k = 16 | k = 24 |
|---|---|---|
| ML SAR, no surface | 0.742 | |
| `root_rho`, no surface | 0.729, CS [0.705, 0.754] | |
| smoother, λ = 100 | 0.509 (df 15.5) | 0.478 (df 20.7) |
| smoother, λ = 10 | 0.421 (df 32.4) | 0.392 (df 46.9) |
| smoother, λ = 1 | 0.347 (df 69.0) | 0.321 (df 109.3) |
| smoother, λ = 0.1 | 0.309 (df 116.4) | 0.269 (df 209.8) |
| bias-aware, `ℛ = ℛ̂` | [0.262, 0.356] | [0.216, 0.323] |
| bias-aware, `ℛ = 2ℛ̂` | [0.251, 0.367] | [0.195, 0.343] |
| bias-aware, `ℛ = 4ℛ̂` | [0.216, 0.402] | [0.139, 0.400] |

(`ℛ̂` = 2.01 and 2.16, the roughness of the λ = 1 surface. The bias-aware
interval chooses λ = 0.1 in all six.)

- **The lag survives, but small.** Every interval excludes 0, at
  `4ℛ̂` too. The surface takes about 60% of the no-surface `ρ̂`, against
  about a third on the parishes.
- **The drift is steeper.** From 0.509 to 0.269 over `df` 15 to 210, with
  no plateau, and the two `k` disagree at the flexible end by more than
  the drift on the parishes. The intervals at `k` = 16 and 24 overlap at
  every m, so they are consistent, but neither `k` is a stopping point:
  item 8(c) stays open. A larger `k` or a smaller λ was not tried here.
- **The errors.** Residual skewness 0.77, excess kurtosis 2.7, Moran's I
  of `e²` z = 15.4, much more clustered than on the parishes (7.8). The
  largest residuals are rich suburbs (Huizen +5.9, Wassenaar +5.4,
  Aerdenhout +5.0 standard deviations). So item 3, a usable
  heteroskedastic constant, binds harder here.

## A fourth real-data run: Dutch income on the 2021 districts (2026-11-26)

`tc_netherlands_income.jl`: is the drift of the third run a property of
house prices or of the method? Two outcomes on the same districts and the
same `W`, both designs fixed before any fit. The districts are those of
CBS's Wijk- en Buurtkaart 2021, with every attribute from the final
StatLine table 85039NED (corrected 2024-12-20). The map's own income
columns were frozen before CBS published income, and are filled for 54% of
land districts. StatLine's are filled for 96%. There are 3,027 districts
in one queen component (notebooks/data, `netherlands_districts_2021*`;
credit in the script and the provenance file).

- **income**: y = log mean income per inhabitant (2021); X = log density,
  % owner-occupied, % with a non-Western migration background, % aged 65
  or over, % under 15.
- **house**: y = log mean WOZ value (2021); X = log density,
  % owner-occupied, % non-Western (the third run's design, with the 2021
  migration category).

`ρ̂` (queen):

| fit | income, k = 16 | income, k = 24 | house, k = 16 | house, k = 24 |
|---|---|---|---|---|
| ML SAR, no surface | 0.687 | | 0.728 | |
| `root_rho`, no surface | 0.673, CS [0.637, 0.710] | | 0.712, CS [0.686, 0.740] | |
| smoother, λ = 100 | 0.508 (df 17.2) | 0.490 (df 22.3) | 0.488 (df 15.3) | 0.455 (df 20.3) |
| smoother, λ = 10 | 0.457 (df 33.7) | 0.436 (df 47.8) | 0.393 (df 31.7) | 0.359 (df 45.8) |
| smoother, λ = 1 | 0.408 (df 69.5) | 0.381 (df 108.6) | 0.313 (df 67.5) | 0.281 (df 106.7) |
| smoother, λ = 0.1 | 0.380 (df 116.3) | 0.339 (df 207.3) | 0.275 (df 114.4) | 0.226 (df 205.4) |
| bias-aware, `ℛ = ℛ̂` | [0.323, 0.437] | [0.275, 0.402] | [0.227, 0.323] | [0.170, 0.282] |
| bias-aware, `ℛ = 2ℛ̂` | [0.317, 0.443] | [0.262, 0.416] | [0.215, 0.335] | [0.147, 0.305] |
| bias-aware, `ℛ = 4ℛ̂` | [0.292, 0.468] | [0.216, 0.462] | [0.176, 0.373] | [0.081, 0.371] |

(`ℛ̂` = 1.04 and 1.20 for income, 2.22 and 2.38 for house value. The
bias-aware interval chooses λ = 0.1 in all twelve, and the smoother pilot
left out no unit.)

- **The drift is not specific to house prices.** Income drifts too, from
  0.490 to 0.339 at `k` = 24, and does not level off: −0.042 from λ = 1
  to 0.1, against −0.055 for house value. So all three income or house
  designs on irregular regions (the parishes, the 2021 districts twice)
  show a `ρ̂` that falls as the surface's `df` rises. That is what a
  spillover absorbed by a flexible surface would look like. It is also
  what a lag that the surface cannot tell apart from short-range trend
  would look like. The data alone do not separate the two. At `k` = 24 the
  knots are 11 to 13 km apart (260 and 304 km over 23 intervals). Queen
  neighbours' centroids are a median 3.3 km apart (quartiles 1.9 and
  4.8 km).
- **The size differs.** The surface takes about half of the no-surface
  `ρ̂` for income (0.673 to 0.339) and about two-thirds for house value
  (0.712 to 0.226). Every income interval is bounded well away from 0
  ([0.216, 0.462] at `4ℛ̂`). The house intervals exclude 0 too, but only
  just at `4ℛ̂`, `k` = 24 ([0.081, 0.371]).
- **Consistent with the third run.** House value on the 2021 districts
  gives 0.226 at `k` = 24, λ = 0.1, against 0.269 on the 2023 districts
  (155 more districts, a different migration variable, a different year).
- **The errors.** Income residuals are skewed (1.08) and heavy-tailed
  (excess kurtosis 7.5), with Moran's I of `e²` z = 13.3. The largest is
  Uilenstede, Kronenburg (Amstelveen), a student-housing district, at −9.6
  standard deviations. House residuals: skewness 0.75, excess kurtosis 3.0,
  z = 13.9.
- **What would separate the two readings** (not done): a placebo on this
  geometry. Draw y from the fitted `f` with a known `ρ₀` (0 and the
  no-surface value) and errors resampled from the residuals, and fit the
  same λ path. If `ρ̂` drifts with λ when the truth has a fixed `ρ₀`,
  the drift is the method. If it is flat, the drift in the data is
  evidence about the lag. Done the same day: the next section.

## The placebo on the Dutch districts (2026-11-26)

`tc_netherlands_placebo.jl` (output committed): the income design, `k` =
24, on the real geometry and `W`. The truth is `y* = (I − ρ₀W)⁻¹(μ + ε*)`.
Here `μ = Zψ` is the penalised fit of the real y at `λ_true` and `ρ₀`, and
`ε*` is a wild (Rademacher) bootstrap of that fit's residuals, scaled by
`√(n/(n − df))`, so the spatially clustered variance is kept. Each draw
is fitted at λ = 100, 10, 1, 0.1, with R = 100 draws per cell. The design
and the decision rules were fixed in the script's header before the run.
A check that the truth uses the same smoother: `tr S` by hand at λ = 1 is
108.62, the same as `root_rho`'s `df`.

Mean `ρ̂` (Monte Carlo se 0.003 to 0.005), with the CS coverage of `ρ₀`
in brackets:

| fit λ | A: smooth truth, λ_true = 100, ρ₀ = 0.490 | B: rough truth, λ_true = 0.1, ρ₀ = 0.339 | C: no lag, λ_true = 1, ρ₀ = 0 | data |
|---|---|---|---|---|
| 100 | 0.507 (0.89) | 0.528 (0.00) | 0.259 (0.00) | 0.490 |
| 10 | 0.497 (0.96) | 0.470 (0.02) | 0.142 (0.01) | 0.436 |
| 1 | 0.496 (0.96) | 0.405 (0.39) | 0.043 (0.85) | 0.381 |
| 0.1 | 0.497 (0.93) | 0.356 (0.90) | 0.005 (0.97) | 0.339 |
| Δ = ρ̂(100) − ρ̂(0.1) | 0.010 (se 0.0013) | 0.172 (se 0.0022) | 0.253 (se 0.0025) | 0.151 |

Against the pre-set rules:

- **A passed.** |Δ| = 0.010 < 0.03. Under a smooth truth, `ρ̂` does not
  fall as the fit's `df` grows from 22 to 207. Reading (ii), that the
  method pulls `ρ̂` down by itself, is rejected on this geometry.
- **B failed as written.** The rule asked each placebo mean to be within
  0.03 of the data path. The differences are +0.038, +0.034, +0.024 and
  +0.017, so two of four miss. The shape is reproduced (Δ 0.172 against
  0.151), but the placebo path lies above the data at every λ. That is in
  the direction that a true `ρ` below 0.339, or a truth rougher than the
  λ = 0.1 fit, would give. This run does not tell which.
- **C (descriptive).** With no lag at all, a smooth trend makes a spurious
  `ρ̂` = 0.26 at λ = 100, and its CS never covers 0. At λ = 0.1 the mean is
  0.005, and the CS covers 0 in 97% of draws.

What this shows:

- **The drift in the data is smoothing bias, not an artefact.** The
  drift appears only when the truth is rougher than the fit. A trend that
  the fit leaves in the error loads on `Wy` and pushes `ρ̂` up (cells B and
  C). When the fit is at least as flexible as the truth, `ρ̂` stays flat
  (cell A).
- **Fitting at the true λ is not enough.** The bias at `λ = λ_true` is
  +0.017 (A), +0.017 (B) and +0.043 (C), and the CS coverage is 0.89, 0.90
  and 0.85. The smoother shrinks the true surface, and the part it leaves
  out acts as a small rough trend. One step more flexible than the truth
  removes most of it (A at λ = 10 and below: +0.006 to +0.007, coverage
  0.93 to 0.96; C at λ = 0.1: +0.005, 0.97). This is the shrinkage bias
  that the bias-aware interval prices (Lemma 13). It agrees with that
  interval choosing λ = 0.1 on every real-data run.
- **So the flexible end is the one to report, and it is an upper value.**
  The data path has not levelled off at λ = 0.1. Under reading (i), the
  truth is then at least as rough as the λ = 0.1 fit, and the placebo
  says `ρ̂` at a fit that is not more flexible than the truth is biased
  upward. So 0.339 is more likely too high than too low. The statement
  that allows for this is the bias-aware interval, [0.216, 0.462] at
  `4ℛ̂`, whose lower end is far from 0.
- **Limits.** Each truth is a fitted surface, so it lies in the span of
  the basis. A truth outside it (Lemma 5's case) was not tried. The errors
  are a wild bootstrap, so they keep each unit's variance but not any
  spatial correlation in `ε`. There was one design (income) and one `k`.
  The next section tests the first two limits.

## The second placebo: a rougher truth and correlated errors (2026-11-26)

`tc_netherlands_placebo2.jl` (one output file per cell,
`tc_netherlands_placebo2_<cell>.txt`): the income design again, with fits
at `k` = 24. Each draw adds the bias-aware interval with ℛ = m·ℛ̂ (m = 1,
4), where ℛ̂ is the roughness of that draw's λ = 1 fit, as on the real
data. R = 150 per cell. The cells and the rules were fixed in the header
before the run. (The progress lines in the output print "0s": a slip in
the script, corrected after the run. The "done in" times are right.)

| cell | truth | `ρ₀` | `ρ̂` at λ = 100 / 1 / 0.1 | CS at 0.1 | bias-aware 1·ℛ̂ | bias-aware 4·ℛ̂ |
|---|---|---|---|---|---|---|
| B | `k` 24, λ 0.1 | 0.339 | 0.532 / 0.408 / 0.359 | 0.900 | 0.920 | **0.993** |
| C | `k` 24, λ 1 | 0 | 0.259 / 0.044 / 0.007 | 0.967 | 0.967 | **0.993** |
| D | `k` 32, λ 0.1 (outside the fits' basis) | 0.300 | 0.531 / 0.420 / 0.375 | 0.347 | 0.400 | **0.927** |
| E2 | as C, errors `(I − 0.2W)⁻¹ε` | 0 | 0.346 / 0.175 / 0.146 | 0.160 | 0.173 | **0.553** |
| E5 | as C, errors `(I − 0.5W)⁻¹ε` | 0 | 0.510 / 0.415 / 0.397 | 0.000 | 0.000 | **0.000** |
| real data | | | 0.490 / 0.381 / 0.339 | | | |

(Coverage of `ρ₀`, Monte Carlo se at most 0.041. The bias-aware interval
chose λ = 0.1 in 1,499 of 1,500 fits.)

Against the pre-set rules:

- **Rule 1 passed.** At `4ℛ̂` the bias-aware interval covers `ρ₀` in 0.993,
  0.993 and 0.927 of draws in B, C and D (the bar was 0.91). This includes
  D, whose truth is outside the basis and rougher than any fit. At `1ℛ̂` it
  fails there (0.400): ℛ̂ from a λ = 1 fit understates the roughness of
  such a truth, and a multiple of about 4 was needed. The 4ℛ̂ intervals
  are 0.26 to 0.32 long.
- **Rule 2 (D).** At λ = 0.1 the bias is +0.075 (ρ̂ 0.375 for ρ₀ =
  0.300). That is the size by which the flexible end can overstate `ρ`
  when the trend is rougher than the basis.
- **Rule 3 failed: correlated errors pass for a lag.** With no lag at
  all, errors that follow a spatial autoregression give `ρ̂` = 0.146 at
  λ_e = 0.2 (E2) and 0.397 at λ_e = 0.5 (E5) at the flexible end. The
  bias-aware interval covers the true 0 in 0.553 and 0.000 of draws. E5's
  path, 0.510 / 0.415 / 0.397, is close to the real data's,
  0.490 / 0.381 / 0.339.

What this shows:

- **The reason is in the assumptions, not the code.** The theory assumes
  independent errors (A4 in "The test-inversion set when K/n → θ > 0",
  and Lemma 13's setting). The moment `E ε′C(ρ₀)ε = 0` uses
  `diag C = 0`, which gives zero mean only when `E εᵢεⱼ = 0` for `i ≠ j`.
  Under `ε = (I − λ_eW)⁻¹η`, `E ε′Cε = tr(C Σ_ε) ≠ 0`, and the root moves.
  The bias-aware interval prices bias from the surface, not this.
- **So "the lag survives" must be qualified on all four real-data runs.**
  `root_rho` measures spatial dependence that a smooth surface does not
  absorb, whether it comes from `ρWy` or from `ε`. The Dutch income data
  are consistent with a lag of about 0.3 under independent errors (cells B
  and D) and also with no lag and error correlation near 0.5 (E5). This
  run does not tell them apart. The residuals' Moran's I of `e²`
  (z ≈ 13) shows clustered variance, which is not itself correlation of
  `ε`, but it is a warning sign.
- **What could tell them apart** (not done). A lag passes `X` to the
  neighbours, and error correlation does not. So an instrumental-variable
  estimate of `ρ` with instruments `WX, W²X` and the surface as controls
  (the first step of Kelejian & Prucha's GS2SLS) stays consistent under
  SAR errors, and should be near 0 in E2 and E5. Its strength on the real
  data, with a flexible surface absorbing much of `WX`'s variation, is
  the open question. A first step is to measure it in E5 and on the data.
- **Documentation gap.** The `root_rho` docstring does not say that the
  errors must be independent across units. It should say so, and say
  that spatially correlated errors are read as a lag. Done the same day
  (AUDIT 39, a28a11e).

## An instrumental-variable check: lag or correlated errors? (2026-11-26)

`tc_iv_check.jl` (output committed). The estimator is written in the
script, not the package. Partial `[X, basis]` out with `root_rho`'s
penalised smoother `S` (`X` is unpenalised, so `SX = X` exactly), then
instrument `M Wy` with `M[WX, W²X]` (q = 10), `M = I − S`. Under SAR
errors the instruments stay valid, so `ρ̂_IV` should not read error
correlation as a lag (Kelejian & Prucha, 1998, first step). The variance
is a Conley-type spatial HAC (Bartlett kernel on centroid distances,
cut-offs 10 and 25 km, 37 and 169 neighbours per unit), and HC0. `F` is
the first stage's robust Wald statistic per instrument (25 km). Part 1
repeats the second placebo's truths with R = 500 per cell. Part 2 is the
real data. The rules were fixed in the header before any run. Part 2 is
deterministic, and a 3-draw smoke test had already printed it before the
full run. The rules were not changed after it.

Part 1, at `k` = 24 (MC se of the means ≤ 0.0045):

| cell | `ρ₀` | `ρ̂_IV` at λ = 100 / 1 / 0.1 | sd at 0.1 | median F at 0.1 | 25 km covers `ρ₀` at 0.1 | `root_rho` at 0.1 (second placebo) |
|---|---|---|---|---|---|---|
| B rough truth | 0.339 | 0.263 / 0.252 / 0.332 | 0.059 | 142 | 0.924 | 0.359 |
| C no lag | 0 | −0.059 / −0.027 / 0.006 | 0.072 | 139 | 0.910 | 0.007 |
| D outside the basis | 0.300 | 0.317 / 0.177 / 0.225 | 0.065 | 123 | 0.708 | 0.375 |
| E2 SAR errors 0.2 | 0 | −0.047 / −0.015 / 0.020 | 0.078 | 129 | 0.882 | 0.146 |
| E5 SAR errors 0.5 | 0 | −0.016 / 0.009 / 0.044 | 0.086 | 94 | 0.856 | 0.397 |

Against the rules (`k` = 24, λ = 0.1):

- **Rule 1 passed.** `|mean ρ̂_IV|` is 0.020 (E2) and 0.044 (E5), below
  0.05, where `root_rho` gave 0.146 and 0.397. The IV does not read error
  correlation as a lag, though E5's +0.044 is 11 MC se from 0.
- **Rule 2 passed in B (−0.007) and failed in D (−0.075).** When the
  truth is rougher than the basis, the IV is biased down by about as much
  as `root_rho` is biased up (+0.075).
- **Rule 3 failed in every cell.** The 25 km interval covers 0.708 to
  0.924, against the bar of 0.93. HC0 covers 0.736, 0.898 and 0.822 in D,
  E2 and E5, so it does not cover either. The
  shortfall in C, with independent errors, means the HAC itself
  understates the variance at these cut-offs. Bias adds to it in D and E5.
- **Rule 4's reading is not made**, as fixed in advance.

Part 2, the real data (`k` = 24; `k` = 16 in brackets):

| λ | `ρ̂_IV` | 25 km interval | F | `root_rho` |
|---|---|---|---|---|
| 100 | 0.220 (0.301) | [−0.030, 0.469] ([0.049, 0.552]) | 52 (49) | 0.490 (0.508) |
| 10 | 0.065 (0.076) | [−0.186, 0.317] | 69 (61) | 0.436 (0.457) |
| 1 | 0.098 (0.011) | [−0.160, 0.356] | 89 (78) | 0.381 (0.408) |
| 0.1 | 0.134 (−0.011) | [−0.120, 0.388] ([−0.248, 0.227]) | 109 (91) | 0.339 (0.380) |

What this shows, with the rules' verdict that the reading is not formal:

- **The instruments are strong but the estimate is imprecise.** F is 50
  to 140 everywhere, but the sd of `ρ̂_IV` is 0.06 to 0.09, 1.5 to 2.3
  times `root_rho`'s. Its intervals on the data are about 0.5 long and, given
  rule 3, too short if anything. With a flexible surface, WX's local
  variation is what is left to identify `ρ`.
- **On the data the IV is well below `root_rho`.** It is 0.134 against
  0.339 at `k` = 24, and −0.011 against 0.380 at `k` = 16. Both readings
  stay open: the 25 km interval at `k` = 24 contains 0 and 0.339. The
  `k` = 16 interval, [−0.248, 0.227], excludes `root_rho`'s 0.380.
  Part 1 says the IV can be biased down by about 0.075 under a rough
  truth (D), which does not close that gap. So the data lean towards a
  part of `root_rho`'s `ρ̂` being error correlation rather than a lag,
  but without the coverage that rule 3 required.
- **The limit is information, not the estimator.** Under a SARAR model
  with one `W`, the lag and the error correlation are told apart only by
  how `X` passes to the neighbours. That is the IV's information, whatever
  estimator uses it. A sharper answer needs either a better variance (a
  HAC that covers in C; a Bartlett HAC at a fixed cut-off undercovered
  here) or more information: a second outcome, a panel, or an
  `X` with more local variation.

Open: an interval that covers here (a larger or data-driven cut-off, a
wild bootstrap of the IV under the null with spatial blocks, or a
SARAR-type joint moment that estimates `λ_e`). No change to `root_rho`.
The first of these is the next section.

## A spatial-block bootstrap for the IV (2026-11-26)

`tc_iv_bootstrap.jl` (output committed). It applies a wild restricted
efficient (WRE) cluster bootstrap (Davidson & MacKinnon, 2010) to the IV of
the previous section, at `k` = 24 and λ = 0.1. The test of `ρ = r` imposes
the null, regenerates both the structural and the first-stage equation
from their residuals, and draws one Rademacher sign per spatial block. The
`t` statistic uses the cluster-robust variance on the same blocks. The
interval inverts the test on a grid. The blocks are grid squares of side
40 km (primary; 38 blocks, median 68 units) and 20 km (120 blocks, median
21). The bootstrap treats the residualised data as the data and does not
re-apply `M`. There were 500 placebo draws per cell, with B = 399. The
rules were fixed in the header before any run. As before, a 4-draw smoke
test printed Part 2 before the full run. The rules were not changed.

Part 1, the coverage of `ρ₀` (MC se 0.010 to 0.019):

| cell | `ρ₀` | WRE, 40 km | WRE, 20 km | analytic cluster-robust, 40 km | Conley 25 km (previous section) |
|---|---|---|---|---|---|
| B rough truth | 0.339 | 0.936 | 0.942 | 0.892 | 0.924 |
| C no lag | 0 | 0.942 | 0.930 | 0.872 | 0.910 |
| D outside the basis | 0.300 | 0.748 | 0.790 | 0.648 | 0.708 |
| E2 SAR errors 0.2 | 0 | 0.940 | 0.924 | 0.854 | 0.882 |
| E5 SAR errors 0.5 | 0 | **0.928** | 0.908 | 0.816 | 0.856 |

- **Rule 1 failed, narrowly.** It asked for at least 0.93 in each of B,
  C, E2 and E5 at 40 km. E5 gave 0.928, within one MC se of the bar but
  below it. So rule 2's reading of the real data is not made. The bar
  was not moved and the run was not repeated. A confirmatory run with
  fresh seeds would have to be planned as such, with the rule unchanged.
- **The bootstrap is a large improvement.** At 40 km it raises coverage
  by 4 to 11 points over the analytic cluster-robust interval and by 1 to
  7 points over the Conley HAC, and it is near 0.93 to 0.94 everywhere
  except D. D stays at 0.75 to 0.79, as expected: its `ρ̂_IV` is biased
  (−0.075), and no interval centred on it can cover. E5's shortfall is
  probably its bias too (+0.044, half an sd).

Part 2, the real data, λ = 0.1, B = 999 (descriptive only, as rule 1
failed):

| `k` | `ρ̂_IV` | WRE 95% set, 40 km | p at 0 | `root_rho`'s `ρ̂` | p there |
|---|---|---|---|---|---|
| 24 | 0.134 | [−0.200, 0.410] | 0.517 | 0.339 | 0.164 |
| 16 | −0.011 | [−0.330, 0.260] (and the single grid point 0.270) | 0.965 | 0.380 | 0.018 |

(At 20 km: [−0.125, 0.380] with an isolated point at −0.135 at `k` = 24,
and [−0.310, 0.220] at `k` = 16, where `p` at 0.380 is below 0.001. The
isolated points are bootstrap noise near `p` = 0.05.)

What the numbers say, without the formal reading:

- No bootstrap set excludes 0. So the IV finds no lag that error
  correlation could not explain.
- At `k` = 24 the set contains `root_rho`'s 0.339 too, so nothing is
  decided there. At `k` = 16 it excludes 0.380 (p = 0.018 at 40 km).
  Part of `root_rho`'s `ρ̂` at `k` = 16 is then not a lag. A bias of the
  kind seen in D is down, and at about 0.075 it is too small to bridge
  the gap.
- The two `k` disagree, as `root_rho`'s did, and the IV sets are 0.5 to
  0.6 long. On these data, separating a lag from error correlation is
  possible in principle, but too imprecise to say how much of the
  dependence is a lag.

Where this leaves the four real-data runs: `root_rho` finds spatial
dependence that a smooth surface does not absorb. On the Dutch income data,
the only information that can split it into a lag and error correlation
gives intervals that contain 0. A sharper answer needs more information
(a panel, a second outcome, or regressors with more local variation), not
another estimator of the same moments.

**The confirmatory run (2026-11-26): rule 1 fails again.** The plan,
`tc_iv_bootstrap_CONFIRM_PLAN.md`, was committed before the run (5299df9):
R = 2,000 draws, fresh seeds (`IVB_SEED=20261127`), rules unchanged, one
run only. Output: `tc_iv_bootstrap_confirm_output.txt`. At 40 km the WRE
bootstrap covered ρ₀ in 0.956 (B), 0.939 (C), 0.935 (E2) and **0.926
(E5)**, MC se 0.005 to 0.006, against the bar of 0.93. D: 0.771. The
analytic cluster-robust interval: 0.827 to 0.900. So rule 1 fails, and
under the plan this is final: the formal real-data reading is not made.

- E5's coverage is about 0.926 ± 0.006 in both runs (0.928 at R = 500).
  The bootstrap undercovers slightly when the errors are strongly
  correlated (λ_e = 0.5), which is consistent with that cell's bias of
  +0.041 (about half an sd). The other three cells pass.
- Part 2 moved only at the grid's resolution: at 40 km, `k` = 24 gives
  [−0.200, 0.420] (with an isolated point at 0.435) and `k` = 16 gives
  [−0.325, 0.260] (and 0.270), with `p` = 0.013 at `root_rho`'s 0.380.
  The descriptive reading of the exploratory run stands as description:
  no set excludes 0, and the `k` = 16 set excludes `root_rho`'s `ρ̂`.
- The conclusion of this line of work is unchanged by the failure, as it
  did not rest on rule 2: `root_rho`'s `ρ̂` is spatial dependence that the
  surface does not absorb, and on these data the IV cannot split it into
  a lag and error correlation with a validated interval.

## The placebo on the Portuguese parishes (2026-11-26)

`tc_portugal_parishes_placebo.jl` (output committed), for notebook 11's
new section 8. It uses notebook 11's parish design (`n` = 2,882, `k` = 24),
R = 100 per cell, with the rules for what the notebook may say fixed in the
header before the run. At λ = 0.1 the data give `ρ̂` = 0.428.

| world | mean `ρ̂` at λ = 100 / 1 / 0.1 | CS covers the truth at 0.1 |
|---|---|---|
| no lag, λ_e = 0.2 | 0.314 / 0.184 / 0.155 | 0.01 |
| no lag, λ_e = 0.5 | 0.487 / 0.421 / 0.407 | 0.00 |
| no lag, λ_e = 0.7 | 0.636 / 0.602 / 0.594 | 0.00 |
| lag 0.43, independent errors | 0.557 / 0.488 / 0.449 | 0.91 |

Against the rules: λ_e = 0.5 and 0.7 pass for a lag (mean ≥ 0.2, coverage
of 0 below one half), and λ_e = 0.2 is reported without that claim (0.155
< 0.2). Of the three, 0.7 is the smallest λ_e whose mean reaches 0.43 (0.5
gives 0.407). The lag cell recovers 0.43 within 0.05 (0.449), so the
notebook uses the placebo. The parish map behaves like the Dutch one:
correlated errors with no lag reproduce the data's `ρ̂`. Note that
the no-lag paths are flatter in λ than the lag path, as in the Dutch E5
cell. This is not a test, since a lag under a rough trend also drifts.

## Panel data for the lag-or-errors question: a survey (2026-11-30)

One cross-section cannot separate a lag from correlated errors: they share
`y`'s covariance and differ only in how a change in `X` reaches the
neighbours. The information needed is variation in `X` over time or a local
shock. This survey asked which panels are available. No estimation was run.

**Dutch districts.** `nl_panel_boundaries.py`, with its definitions and rule
in the header before the run. CBS publishes one "Kerncijfers wijken en
buurten" table a year (2017 83765NED to 2024 85984NED). A district is stable
between two years if its code stays and its land area changes by at most
max(1 ha, 1 %), a proxy for the boundary. The rule: usable if at least 80 %
of the first year's districts are stable over the window and income is
filled for at least 90 % of them in every year.

| window | stable | (a) | (b) income filled | rule |
|---|---|---|---|---|
| 2019–2023 (main) | 2,514 / 3,164 = 79.5 % | fail | 96 % to 97 %, pass | not usable |
| 2017–2023 | 65.1 % | fail | pass | not usable |
| 2020–2024 | 80.4 % | pass | 56 % in 2024, fail | not usable |

Year to year, 91 % to 98 % of districts are stable. The districts lost over
2019–2023 hold 20.6 % of the 2019 population. Of the 359 area changes beyond
the tolerance, 173 are under 5 % (border adjustments) and the quartiles are
1.8 % and 41.5 % (redivisions). Not pre-specified, so descriptive only:
2020–2023 keeps 82.6 %. The rule's next step is matching on PDOK geometry.

**INE parishes.** INE's full catalogue (13,290 indicators, `lang=PT`) lists
123 parish-level series outside the census. Measured on the 2,882 mainland
parishes, 2018–2023, with parish and year effects removed:

| series | filled | within share of variance |
|---|---|---|
| IRS income per taxpayer 0012748, taxpayers 0012747, tax households 0013318 | 2,882 every year | about 1 % |
| buildings licensed 0008307 | 2,882 | 8.5 % (15.4 % in logs), 18 % zeros |
| dwellings licensed 0008308 | 2,882 | 23.4 % (14.8 % in logs), 33 % zeros |
| live births 0008234, deaths 0008235 | 2,882 | 1 % (5 % in logs) |
| house prices 0012254 (from 2019) | about 310 | |
| rents 0012600 (from 2020) | about 170 | |
| firms 0014449 | 2023 only | |
| completed buildings 0008320 | none at parish level | |

The NUTS-2013 versions of each series are on the 2013 parish map. The
NUTS-2024 versions move to the restored 3,184-parish map from 2021, so they
break a 2018–2023 panel. The income outcome hardly varies within parishes,
so a parish fixed-effects panel has little to work with.

**Other sources.** INE has 1,899 annual series at municipality level (278
mainland units; coverage not measured). Eurostat has NUTS 3 panels: GDP per
inhabitant (nama_10r_3gdp) complete over 2015–2022 for 1,288 codes,
employment (nama_10r_3empers) 1,210, population (demo_r_pjanaggr3) 1,356.
The NUTS version and the non-EU codes in those counts are still to be
checked. The next step is that check.

**Eurostat NUTS 3, checked.** `eu_nuts3_panel_check.py`, rule in the header
before the run: usable if (a) all three tables are on one identified NUTS
version, (b) the balanced 2015–2022 panel holds at least 95 % of that
version's EU27 regions, and (c) at least 5 % of the variance of log GDP per
inhabitant is left after region and year effects.

- (a) **Fail.** GDP per inhabitant and employment are on NUTS 2024 (1,165
  EU27 regions, no code outside it). Population (demo_r_pjanaggr3) also keeps
  older codes, 79 of them outside NUTS 2016 (e.g. BE224), so no single
  version is identified.
- (b) **Pass.** 1,161 of 1,165 NUTS 2024 regions (99.7 %) have all three
  series in every year; the 4 missing are Irish.
- (c) **Fail.** The within share is 0.9 % for log GDP per inhabitant (0.1 %
  for log employment).

Not usable. In practice (a) looks harmless, since population has values on
every NUTS 2024 code, but the rule stands as written. Finding (c) repeats the
parish one (about 1 %): regional levels hardly move against the differences
between regions, whatever the source. The share may be the wrong yardstick,
since identification depends on how much within variation there is and
whether the neighbours' `X` moves it, but that bar was set before the run.
A design built on changes is a new check with its own header, not this one
relaxed.

**Shift-share design, step 0 failed (2026-11-30).** `tc_eu_shiftshare.jl`'s
header (a53ef12, rules before code) uses a Bartik shock built from 10 sectors.
Its step 0 (`tc_eu_shiftshare_data.py`, output
`tc_eu_shiftshare_step0_output.txt`): only 669 of 1,165 regions (57.4 %)
have all 10 sectors and the total in every year 2010–2019, against 95 %.
Germany (398), Austria (35) and Spain (59) publish only A, B–E, F and the
total at NUTS 3. The sum check passed (99.8 % within 1 %). As the header
says, the run stopped. The next plan uses four sectors (A, B–E, F and the
remainder) in its own file, committed before its run.

**Shift-share design with four sectors: step 1 failed (2026-11-30).**
`tc_eu_shiftshare_PLAN4.md` (02d9109, before its code) changes only the
sectors and step 0. Step 0 passed (`tc_eu_shiftshare_step0_plan4_output.txt`):
1,164 of 1,165 regions; the remainder is positive everywhere; 34 regions
with no shared vertex (islands, Ceuta, Melilla) linked to the nearest.
`tc_eu_shiftshare.jl`, output `tc_eu_shiftshare_output.txt`:

- Geometry: median centroid distance between contiguous neighbours 50.2 km,
  Conley cutoff 150.7 km (38.6 kernel non-zeros per region). corr(B, WB) =
  0.968, corr(WB, W²B) = 0.993.
- Step 1, rejection rates (R = 500):

  | cell | R² 0.05: T1 / T2 | R² 0.20: T1 / T2 | mean θ1 (0.05 / 0.20) |
  |---|---|---|---|
  | E1 λ = 0.3 | 0.046 / 0.064 | 0.072 / 0.060 | 0.000 / 0.000 |
  | E1 λ = 0.6 | 0.098 / 0.082 | 0.098 / 0.082 | −0.002 / 0.005 |
  | E2 ρ = 0.2 | 0.852 / 0.066 | 1.000 / 0.130 | 0.220 / 0.224 |
  | E2 ρ = 0.4 | 1.000 / 0.298 | 1.000 / 0.904 | 0.540 / 0.540 |
  | E3 θ1 = 0.4 | 1.000 / 0.046 | 1.000 / 0.068 | 0.402 / 0.398 |

- The real within R² of Δy on B alone is 0.0173 (the only real-data number
  read), nearest grid point 0.05. There: rule (i) **fails** (0.098 at
  λ = 0.6, against 0.08), rule (ii) passes (1.000), rule (iii) fails (T2
  power 0.298). The real-data reading is not made. The placebo and θ1 on
  the real data were not computed.

What it shows: T1 has power and is unbiased (θ1 near ρβ under a lag, near
0.4 under SLX), but the Conley errors at this cutoff are somewhat too narrow
when correlated errors are strong (λ = 0.6). The rate is 0.098 at both
noise levels. The real shock is weaker than either grid point (R² 0.017
against 0.05), so the power at the real noise is likely below the simulated
one. With WB and W²B correlated at 0.993, a lag cannot be told from SLX
at the real noise. A fix for (i) is a different variance (a wider cutoff
fixed in advance, or a spatial-block wild bootstrap as for the IV), in a
new plan whose step 1 must show the size at λ = 0.6. Not this cutoff or
this bar moved.

**Shift-share design, plan 5: the reading is made (2026-11-30).**
`tc_eu_shiftshare_PLAN5.md` (ccfc538, before its code) changes the variance,
runs step 1 at the real noise level (within R² 0.0173) and drops T2. It is
the last plan on this line. Code `tc_eu_shiftshare_plan5.jl`, output
`tc_eu_shiftshare_plan5_output.txt`. V1 is Conley at 6 × the median
contiguous distance = 301.4 km. (The plan wrote 301.2 from the rounded
50.2 km; the rule is the multiple.) 128.9 kernel non-zeros per region.

| cell (R = 500) | T1 rejects | mean θ1 (sd) |
|---|---|---|
| E1 λ = 0.3 | 0.066 | −0.001 (0.138) |
| E1 λ = 0.6 | 0.072 | −0.012 (0.179) |
| E2 ρ = 0.2 | 0.468 | 0.225 (0.122) |
| E2 ρ = 0.4 | 0.966 | 0.540 (0.145) |
| E3 θ1 = 0.4 | 0.930 | 0.407 (0.120) |

Rule (i) passes (0.066 and 0.072 ≤ 0.08), and so does rule (ii) (0.966 ≥
0.80). V1 is used, and V2 (the bootstrap) was not run.

Real data, NUTS 3 employment, 2011–2019, 1,164 regions:

- **Placebo, passed:** the lead (WB)_t+1 has coefficient 0.069 (se
  0.349), p = 0.84.
- **Own shock:** β = 1.009 (se 0.142).
- **Neighbours' shock:** θ1 = 0.148 (se 0.176), p = 0.40, 95 % interval
  [−0.196, 0.493]. **T1 does not reject.** The statement the header allows:
  no evidence that shocks spread. The interval says how large a spread the
  data can rule out.
- **GDP per inhabitant, descriptive** (10,380 of 10,476 region-years):
  β = −0.444 (se 0.160), θ1 = −0.019 (se 0.222). The sign of β is not
  read; nominal GDP per inhabitant is not what the shock predicts.

Reading the interval with step 1 as the ruler (β = 1 there, 1.009 here):
- A lag with ρ = 0.4 gives a mean θ1 of 0.540, above the upper bound of
  0.493, so it is ruled out.
- A lag with ρ = 0.2 gives 0.225, inside the interval, so it is not ruled
  out. Step 1 had said so: power at ρ = 0.2 was 0.468.

At NUTS 3, for employment, the data exclude a large spread of local
shocks. They cannot tell no spread from a modest one, nor a lag from a
spillover of `X` (corr(WB, W²B) = 0.993).

The scale and the outcome differ from the parishes, so this does not
test `root_rho`'s ρ̂ (about 0.4 there) directly. The line is parked, as
PLAN5 said. Reopening it needs finer units with an observed shock, or a
second outcome. Neither is in hand.

## The sign of J for the two-step moment (2027-01-02)

A9 assumes `J > 0`. For REsd's second step the sign can be derived when
`K/n → 0`, from `W ≥ 0` and `ρ₀ ≥ 0`, under any heteroskedasticity. Write
`G = G(ρ₀)`, `Δ = Diag(G′M)Diag(M)⁻¹`, `C(ρ₀) = (G′ − Δ)M`, and `J*` for its
`J`, as in Proposition 1. Define

    𝒯 = Σ_{i≠j} σᵢ² Gⱼᵢ(Gⱼᵢ + Gᵢⱼ).

**Proposition 9 (the sign of `J*`; proved).** Assume A1–A4 and A7.

(a) `J* = ‖MGf‖² − (MGf)′(MΔf) + 𝒯 + ℰ`, with

    |ℰ| ≤ σ̄²c_G² [4Σᵢ√hᵢᵢ/(1 − h̄) + 2K(1 + 1/√(1 − h̄))] ≤ c(√(nK) + K).

(b) So `J*/n ≥ (𝒯 − ‖MΔf‖²/4)/n − c(√(K/n) + K/n)`.

(c) If `W ≥ 0` entrywise, `ρ₀ ≥ 0`, and `ρ₀` times the spectral radius of
`W` is below 1 (for a row-standardised `W`, `0 ≤ ρ₀ < 1`), then
`𝒯 ≥ σ̲²‖W‖_F²` for any variances. If the errors are homoskedastic,
`𝒯 = (σ²/2)‖G₀ + G₀′‖_F² ≥ 0` for any `W` and `ρ₀`, with `G₀` the matrix `G`
with its diagonal set to 0.

(d) Therefore A9 holds for `C(ρ₀)`, with `J* > 0`, whenever `K/n → 0`, the
conditions of (c) for `W ≥ 0` hold, `‖W‖_F² ≥ κ_W n`, and

    limsup ‖MΔf‖²/(4n) < σ̲²κ_W.

*Proof.* (a) *The signal.* `Mf = 0` gives `C(ρ₀)f = 0`, so
`2f′G′Cs f = f′G′C(ρ₀)′f = f′G′M(G − Δ)f = ‖MGf‖² − (MGf)′(MΔf)`.

*The noise.* Write `G₀ = G − Diag(G)`. Since `M = I − P_B`,

    C(ρ₀) = G₀′ + (Diag(G) − Δ) − (G′ − Δ)P_B.

The noise part of `J*` is `2tr(G′ sym(·) Σ)` of this sum, with
`sym(Y) = (Y + Y′)/2`.
- The first term gives
  `Σᵢ σᵢ² Σ_{j≠i} Gⱼᵢ(Gⱼᵢ + Gᵢⱼ) = 𝒯`.
- The second gives `2Σᵢ Gᵢᵢσᵢ²(Gᵢᵢ − Δᵢᵢ)`. Here
  `Δᵢᵢ = (Gᵢᵢ − (G′P_B)ᵢᵢ)/(1 − hᵢᵢ)`, so
  `Gᵢᵢ − Δᵢᵢ = ((G′P_B)ᵢᵢ − hᵢᵢGᵢᵢ)/(1 − hᵢᵢ)`. By Cauchy–Schwarz
  `|(G′P_B)ᵢᵢ| ≤ ‖Geᵢ‖‖P_Beᵢ‖ ≤ c_G√hᵢᵢ`, and `hᵢᵢ ≤ √hᵢᵢ`, so
  `|Gᵢᵢ − Δᵢᵢ| ≤ 2c_G√hᵢᵢ/(1 − h̄)`, and the term is at most
  `4σ̄²c_G² Σᵢ√hᵢᵢ/(1 − h̄)`.
- The third, with `Y = (G′ − Δ)P_B`, is `−tr(ΣG′Y) − tr(ΣG′Y′)`. `Y` has
  rank at most `K`, and `‖Y‖_op ≤ c_G(1 + 1/√(1 − h̄))` by Lemma 2(b). A
  trace is at most the rank times the operator norm, so each of the two is
  at most `Kσ̄²c_G²(1 + 1/√(1 − h̄))`.

`Σᵢ√hᵢᵢ ≤ √(nK)` by Cauchy–Schwarz, since `Σᵢhᵢᵢ = K`.

(b) `x² − xy ≥ −y²/4` with `x = ‖MGf‖` and `y = ‖MΔf‖`.

(c) Under the conditions `G = Σ_{k≥0} ρ₀ᵏW^{k+1}` converges, is non-negative,
and is at least `W` entrywise. So every term of `𝒯` is non-negative, and
`𝒯 ≥ σ̲²Σ_{i≠j}Gⱼᵢ² ≥ σ̲²‖W‖_F²`, as `diag(W) = 0`. With `σᵢ² = σ²`,
`Σ_{i≠j}Gⱼᵢ(Gⱼᵢ + Gᵢⱼ) = ½Σ_{i≠j}(Gⱼᵢ + Gᵢⱼ)²`.

(d) Combine (b) and (c). ∎

**What the last condition means.** As `Mf = 0`, for any constant `ḡ`,
`MΔf = M(Δ − ḡI)f`, and with (a)'s bound on `Gᵢᵢ − Δᵢᵢ`,

    ‖MΔf‖ ≤ maxᵢ|Gᵢᵢ − ḡ| ‖f‖ + (2c_G/(1 − h̄)) (Σᵢhᵢᵢfᵢ²)^{1/2}.

The second term is `o(√n)` when `f` is bounded and `K/n → 0`. So the
condition fails only if `Gᵢᵢ`, the weight with which a unit's own shock
returns to it, varies much across units. In a hub design it does; on a kNN
map it hardly does. At `ρ₀ = 0`, `G = W` has a zero diagonal and the first
term is 0.

**What it does not cover.**
- The first step, `C₁ = (W′ − Δ)M`. Its noise part is non-negative in the
  limit by the same argument, but its signal part is
  `(MGf)′M(W − Δ)f`, which is not a square and can be negative. REsd uses the
  first step only for `ρ̃`, but Proposition 1 assumes A9 for it as well, so
  that assumption stays.
- `K/n → θ > 0`: `ℰ/n` does not vanish, and its bound is far too loose to
  help (see the check).
- `f ∉ span(B)`.
- `ρ₀ < 0` with unequal variances: `𝒯` can then have negative terms.

**Numerical check (`tc_jsign.jl`).** The rules were fixed in the header before
the run, and all four passed.
- On kNN-6 maps with variance ratios up to e⁶, `J*/n` is 0.24 to 2.94 in the
  12 cells (`ρ₀` = −0.5 to 0.8, n = 400 to 1600). `ℰ` is negative in all of
  them, and `|ℰ|/n` falls with `K/n`: from 0.259 to 0.146 to 0.094 at
  `ρ₀` = 0.4, as `K/n` goes from 0.065 to 0.029 to 0.016. `‖MΔf‖²/(4n)` is
  below 0.003. The bound on `|ℰ|` holds and is 140 to 380 times loose.
- In the 3,000 hub designs of `tc_sign.jl`, `J < 0` in 22 for the first step
  and in 3 for the two-step. In the 2,919 designs with
  `𝒯 + ℰ > ‖MΔf‖²/4`, `J*` was never negative. So the two-step moment reduces
  the sign problem and does not remove it, and the 2SLS check in `root_rho`
  is still needed.

## A lag or correlated errors: a set for a stated error correlation (2027-01-02)

Every reading of `ρ̂` as a lag rests on independent errors ("The second
placebo"). This section gives a set that is valid when the errors are
correlated, for a correlation the user states, and says exactly what the
data can and cannot add.

Let `y = ρ₀Wy + f + u` with `𝒲(λ₀)u = ε`, where `ε` satisfies A1 and
`λ ↦ 𝒲(λ)` is a known family of invertible matrices: `𝒲(λ) = I − λW_e` for
SAR errors on weights `W_e`, or `𝒲(λ) = (I + λW_e)⁻¹` for moving-average
errors. Write

    η(ρ, λ) = 𝒲(λ)(I − ρW)y.

For each `λ` let `B_λ` be a basis with `𝒲(λ)f ∈ span(B_λ)`, and `C_λ` a
matrix with `diag C_λ = 0`, built from `W` and `B_λ` as before. Let
`CS(λ)` be the set of `ρ` with `g² ≤ z²V̂`, both computed from `C_λ` at
`η(ρ, λ)`, and for a set `𝓛` of values let `CS(𝓛) = ∪_{λ∈𝓛} CS(λ)`.

**Proposition 10 (correlated errors of a stated form; proved, given
Propositions 6 and 6″).**

(a) At the true `λ₀`, `CS(λ₀)` covers `ρ₀` with the limit of Proposition 6,
or of 6″, provided that proposition's conditions hold for `W`, `B_{λ₀}` and
`𝒲(λ₀)f` in place of `W`, `B` and `f`.

(b) If `λ₀ ∈ 𝓛`, then `P(ρ₀ ∈ CS(𝓛)) ≥ P(ρ₀ ∈ CS(λ₀))`. No correction for
the number of values in `𝓛` is needed.

(c) Let `𝒲(λ) = I − λW`, and let `B_λ = B*` and `C_λ` be the same for every
`λ`, for example `B* = [B, WB]`. Then `ρ ∈ CS(λ)` if and only if
`λ ∈ CS(ρ)`. In particular `0 ∈ CS(λ)` if and only if `λ ∈ CS(0)`.

(d) Let `𝒲(λ) = I − λW`. The law of `y` under `(ρ₀, λ₀, f)` is its law under
`(λ₀, ρ₀, f̃)`, with

    f̃ = (I − λ₀W)(I − ρ₀W)⁻¹f = f + (ρ₀ − λ₀)Gf,   G = W(I − ρ₀W)⁻¹.

So for `f ∈ span(B)` and `ρ₀ ≠ λ₀`, `f̃ ∈ span(B)` **if and only if**
`MGf = 0`. Two cases, both with `ρ₀ ≠ λ₀`: if `f = Bψ` with `ψ ≠ 0` and
`rank[B, WB] = 2K`, then `f̃ ∉ span(B)`. If instead `W` is row-standardised
and `span(B)` and `span(WB)` share only the constants, then `f̃ ∈ span(B)`
only if `Wf` is constant.

*Proof.* (a) `(I − ρ₀W)y = f + u`, so `η(ρ₀, λ₀) = 𝒲(λ₀)f + ε`. `g` and `V̂`
at `ρ₀` depend on the data only through `η(ρ₀, λ₀)`, which has the form
"a vector in the span of the basis, plus errors that satisfy A1". That is
all that the proofs of Propositions 6 and 6″ use, since both work at `ρ₀`.

(b) `ρ₀ ∈ CS(λ₀)` implies `ρ₀ ∈ CS(𝓛)`.

(c) `W` commutes with itself, so
`η(ρ, λ) = (I − λW)(I − ρW)y = η(λ, ρ)`, and the statistic is a fixed
function of `η`.

(d) `y = (I − ρ₀W)⁻¹f + (I − ρ₀W)⁻¹(I − λ₀W)⁻¹ε`. The second term is
symmetric in `(ρ₀, λ₀)`, and the first equals `(I − λ₀W)⁻¹f̃`. Writing
`I − λ₀W = (I − ρ₀W) + (ρ₀ − λ₀)W` gives the second form of `f̃`, and
`Mf̃ = (ρ₀ − λ₀)MGf` gives the equivalence. For the two cases, suppose
`f̃ = Bψ̃`. Then `(I − ρ₀W)Bψ̃ = (I − λ₀W)Bψ`, that is
`B(ψ̃ − ψ) = WB(ρ₀ψ̃ − λ₀ψ)`. With `[B, WB]` of full column rank both
coefficients are 0, so `ψ̃ = ψ` and `(ρ₀ − λ₀)ψ = 0`, a contradiction. In
the second case both sides lie in the shared span, so each is `c·1` for some
number `c`. The left side gives `f̃ = f + c·1`. The right side gives
`W(ρ₀f̃ − λ₀f) = c·1`, and with `W1 = 1`,
`(ρ₀ − λ₀)Wf = c(1 − ρ₀)·1`, so `Wf` is constant. ∎

**Corollary 10′ (the whole interval of `λ`, without a grid; proved).** Let
`𝒲(λ) = I − λW_e`, and let `B_λ = B*` and `C_λ` be the same for every `λ`. For
fixed `ρ`, `F_ρ(λ) = g² − z²V̂`, computed at `η(ρ, λ)`, is a polynomial in
`λ` of degree at most 4, and

    ρ ∈ CS([λ̲, λ̄])   if and only if   min over [λ̲, λ̄] of F_ρ ≤ 0.

The minimum is at an end of the interval or at a real root of a cubic. So if
`λ₀ ∈ [λ̲, λ̄]` and `B*` contains `(I − λ₀W_e)f`, the set covers `ρ₀` with at
least the limit in (a), with no condition that `λ₀` is on a grid.

*Proof.* `η(ρ, λ) = (I − ρW)y − λW_e(I − ρW)y` is affine in `λ`. `g` is
quadratic in `η` and `V̂` quartic. `CS([λ̲, λ̄])` is the union over the
interval by definition, a continuous function attains its minimum there, and
(b) gives the coverage. ∎

`W_e` need not equal `W`. `root_rho`'s `_inversion_set`, with
`(I − ρW)y` and `W_e(I − ρW)y` in place of `y` and `Wy`, answers the
question for one `ρ`: the set is non-empty. The values of `ρ` still need a
search. `error_breakdown` does it on the 5 × 5 coefficients of `F_ρ(λ)` as a polynomial in
both: it halves intervals of `ρ`, and leaves one out only when the smallest
Bernstein coefficient shows `F > 0` on all of it, so no narrow piece is lost.

Two points about the fixed basis when `W_e ≠ W` or covariates have spillovers:
- The moment matrix is built from the lag's `W`, `C = (W′ − Δ)M` with
  `M = I − P_{[Z, W_eZ]}`. Only the data are filtered with `W_e`. Building `C`
  from `W_e` gives a different test: on the Columbus data the smallest `|λ|` that
  accepts `ρ = 0` is 0.524 with the first and 0.256 with the second.
- `[Z, W_eZ]` covers the filter, not direct effects. If `f = Zψ + W_eZγ`, then
  `(I − λW_e)f = Zψ + W_eZ(γ − λψ) − λW_e²Zγ`, and the last term is in general
  outside the basis. Such effects must be in `Z` themselves.

Both are from the author's second review (2027-01-02). The function is measured in
`validation/mc_error_breakdown.jl`: its four rules, fixed before the run, passed
in all 36 cells. With `λ₀` between grid points, a fixed grid of step 0.5 covers
0.947, 0.183, 0.000 and 0.000 at n = 300, 600, 1200 and 2400, and the whole interval
covers in every draw.

**Two real maps (`tc_breakdown_maps.jl`; an illustration, not a test).** Log income,
the covariates and weights of `tc_surface.jl`, the same weights for the errors.
On the Dutch districts the smallest `|λ|` that accepts `ρ = 0` is 0.428, 0.447,
0.447, 0.451 and 0.491 at `min_units` 2, 5, 10, 20 and 40. On the Portuguese
parishes it is 0.553, 0.523, 0.531, 0.540 and 0.550. With `WX` added at
`min_units` = 2 it is 0.418 and 0.549. So error dependence of that size would
be enough to do without a lag on these maps, and nothing here says whether it
is there.

**Corollary 10″ (when the swap cannot be detected; proved).** Take (d) with
`Σ` known, normal errors, `λ₀ = 0`, `ρ₀ ≠ 0` and `f ∈ span(B)`, and let
`𝒟ₙ = ρ₀²‖MGf‖²/n`, which is `‖f̃ − P_Bf̃‖²/n`. Let `σ̲²` be the smallest
variance. Any test of "no lag" that rejects with probability at most `α`
at every `(0, λ, f*)` with `f* ∈ span(B)` and `|λ| ≤ |ρ₀|` has power at
`(ρ₀, 0, f)` of at most

    α + (1 + |ρ₀|c_W)·√(n𝒟ₙ)/(2σ̲).

So if `n𝒟ₙ → 0`, no such test can do better than its size.

*Proof.* By (d) the truth has the law of `(0, ρ₀, f̃)`. Compare it with the
null point `(0, ρ₀, P_Bf̃)`. Multiplying `y` by `I − ρ₀W`, which is
invertible, gives normal vectors with the same variance `Σ` and means
that differ by `(I − ρ₀W)Mf̃`. Their Kullback–Leibler divergence is
`½‖Σ^{−1/2}(I − ρ₀W)Mf̃‖² ≤ (1 + |ρ₀|c_W)²n𝒟ₙ/(2σ̲²)`, and Pinsker's
inequality bounds the difference in rejection probability by the square root
of half of that. ∎

This is one side of a detection boundary. Whether some test has power when
`n𝒟ₙ → ∞` is open.

The second case is the usual one: a basis that holds the constant, as in the
check below, where `[B, WB]` has rank 73 and not 74.

**What this says about the question.**
- **Without a restriction on `f`, no method can tell a lag from SAR errors on
  the same `W`.** By (d), swapping the two parameters and changing `f` leaves
  the law of `y` unchanged.
- **The only information is that `f` is in `span(B)` and `f̃` is not**: the
  coefficients on `WB` are tied to those on `B`. For covariates `B_x` this is
  the information the IV uses. For a surface basis `B_s` it is the claim that
  the surface is in `span(B_s)` exactly, which is hard to defend. Putting
  `WB_s` in the basis with free coefficients, and filtering only `B_x`
  (`B_λ = [(I − λW)B_x, B_s, WB_s]`), weakens that claim. Proposition 11
  uses this basis.
- **With the fixed basis `[B, WB]` the breakdown value is not new
  information.** By (c), the smallest `λ` that lets `ρ = 0` in is the end of
  the unfiltered set nearest to 0. It restates `CS(0)`.
- **The filtered basis `B_λ = (I − λW)B` uses the restriction**, has `K`
  columns instead of about `2K`, and is the better choice where the
  restriction is believed.

The construction is a standard one: a test at each value of a nuisance
parameter, and the union of the sets. The filter is the one Kelejian &
Prucha (1998) use for SARAR models. A literature search on 2027-01-02
(alphaXiv, Scite and the web) found no earlier use for this question, but it
was not exhaustive, and (c) and (d) may well be known.

**Numerical check (`tc_sensitivity.jl`).** n = 600, kNN-6, K = 37 (73 for
the fixed basis), variance ratio up to e³, R = 500 (MC se about 0.010). The
rules were fixed in the header before the run, and all three passed. The
sets `CS([0, L])` use a grid of step 0.1. Normal errors; the `χ²₃` cells
agree to within 0.06 in every entry.

| `ρ₀`, `λ₀` | unfiltered covers | `CS(λ₀)`: fixed, filtered | `CS([0, 0.5])`: fixed, filtered | `CS([0, 0.3])` holds 0: fixed, filtered |
|---|---|---|---|---|
| 0, 0 | 0.960 | 0.960, 0.960 | 0.988, 0.980 | 0.988, 0.980 |
| 0, 0.2 | 0.544 | 0.944, 0.938 | 1.000, 1.000 | 0.996, 0.990 |
| 0, 0.35 | 0.088 | 0.958, 0.960 | 1.000, 1.000 | 0.918, 0.934 |
| 0, 0.5 | 0.002 | 0.940, 0.952 | 0.962, 0.968 | 0.364, 0.392 |
| 0.4, 0 | 0.960 | 0.960, 0.960 | 0.990, 0.988 | 0.768, 0.126 |
| 0.4, 0.3 | 0.246 | 0.964, 0.974 | 1.000, 1.000 | 0.016, 0.000 |

- **The set covers when `λ₀` is in the stated range**, also between grid
  points (`λ₀` = 0.35). **It fails when it is not**: at `λ₀` = 0.5 the set
  for `[0, 0.3]` covers 0.364 and 0.392.
- **The filtered basis separates better.** With a lag of 0.4 and independent
  errors, `CS([0, 0.3])` still holds 0 in 0.126 of draws, against 0.768 with
  the fixed basis. At `L` = 0.5 both hold it in most draws (0.888 and 1.000).
- **Other weights.** With SAR 0.5 errors on kNN-15 weights and the filter on
  the same weights, which do not commute with `W`, `CS(λ₀)` covers 0.942 to
  0.964, and `CS([0, 0.7])` holds 0 in 0.002 of draws when `ρ₀` = 0.4.
- **Wrong form.** Two error processes were filtered as SAR on `W` when they
  were not: a moving average (0.5) and SAR on kNN-15. `CS([0, 0.5])` covered
  0.994 or more in all three cells, and `CS([0, 0.3])` 0.668 to 0.738 under
  the moving average. That is a measurement for three cells, not a guarantee.

**Limits.** The user must state the form of the correlation, its weights and
its largest size. The set is conservative, since it is a union. If `𝓛` is a
grid, (b) covers only its points. **A fixed grid can fail badly in large
samples**: as each test grows sharper, no grid value near `λ₀` is accepted.
The check above, with step 0.1 at n = 600, does not show otherwise. In
`tc_review.jl` (n = 600, `ρ₀` = 0.4, `λ₀` = 0.25) a grid of step 0.5 covers
`ρ₀` in 0.138 of draws, and the whole interval in all of them. For the fixed basis, Corollary 10′
removes the grid. For the filtered basis, whose moment matrix changes with
`λ`, the problem stays. (a) is stated for a `C_λ`
that does not depend on the data; with `root_rho`'s `C(ρ̃)` the first step of
Corollary 6‴ would have to be redone at each `λ`.

**Next.** The joint test with the covariates' lags is Proposition 11, below.

## The joint test: a set that does not need the size of the error correlation (2027-01-02)

Proposition 10 needs a stated range for `λ₀`, because its moment is nearly
symmetric in `(ρ, λ)`. The covariates break the symmetry. This section adds
their excluded lags as linear moments.

Take the model of Proposition 10 with `𝒲(λ) = I − λW_e` and
`f = B_xψ_x + B_sψ_s`: covariates `B_x` and a surface basis `B_s`. Let

    B_λ = [(I − λW_e)B_x, B_s, W_eB_s],   M_λ = I − P_{B_λ},

and let `𝒵` hold `n_𝒵` excluded lags, for example `WB_x`. Two moments at
`η = η(ρ, λ)`:

    𝓆(ρ, λ) = η′A⁰_λη,   A⁰_λ = M_λ(W + D⁰_λ)M_λ,
    𝓂(ρ, λ) = 𝒵_λ′η,     𝒵_λ = M_λ𝒵,

with `D⁰_λ = Diag(d⁰_λ)` the solution of `(M_λ∘M_λ)d⁰_λ = −diag(M_λWM_λ)`, so
that `diag A⁰_λ = 0`. With `û = M_λη`, `sᵢ = ûᵢ²/(M_λ)ᵢᵢ` and
`Ω⁰ = sym(A⁰_λ)∘sym(A⁰_λ)`, let

    𝒥(ρ, λ) = 𝓆²/(2s′Ω⁰s) + 𝓂′[𝒵_λ′Diag(s)𝒵_λ]⁻¹𝓂,

    JS(𝓛) = {ρ : 𝒥(ρ, λ) ≤ χ²_{1+n_𝒵, 1−α} for some λ ∈ 𝓛}.

**Why two projections.** The moment `g` of the earlier sections has `M` on
one side only, so it has a linear part `b′ε` that depends on `f`. Here both
sides are projected, and `A⁰_λ(I − λW_e)f = 0`. The two are related by

    g = 𝓆 + û′W P_{B_λ}η + û′(D − D⁰_λ)û.

The second term is a linear moment whose instrument is the lag of the fitted
values, surface included. `𝓆` drops it, and `𝓂` puts back the part that
comes from chosen covariates. So the surface's lag is no longer used as
evidence about `ρ`.

**Proposition 11 (the joint test; proved, given Theorem 1).** Assume A1 with
four moments, A2 for `W` and `W_e`, and, for `B_{λ₀}` with `K` columns:
- (i) A3, `‖d⁰‖_∞ ≤ c`, and `K/n → 0`. If `h̄ < 1/2` the bound on `d⁰` is
  automatic, with `c = c_W/((1 − h̄)(1 − 2h̄))`;
- (ii) `‖sym(W)‖_F² ≥ cn`, for which `W ≥ 0` and `‖W‖_F² ≥ κ_W n` suffice;
- (iii) `n_𝒵` is fixed, the eigenvalues of `𝒵_{λ₀}′𝒵_{λ₀}/n` lie between two
  positive constants, and `maxᵢ ‖𝒵_{λ₀}′eᵢ‖²/n → 0`;
- (iv) `Σᵢ hᵢᵢ‖𝒵_{λ₀}′eᵢ‖² = o(n)`: the instruments do not sit on
  high-leverage units. This is A10 for `𝒵_{λ₀}` in place of `b`. It holds if
  `maxᵢ hᵢᵢ → 0`, or if `maxᵢ ‖𝒵_{λ₀}′eᵢ‖` is bounded. It was added on
  2027-01-02, and (b) is false without it (below).

(a) At the truth, `𝓆 = ε′A⁰ε` and `𝓂 = 𝒵_{λ₀}′ε`, whatever `f` is. Both have
mean 0 and they are uncorrelated, for any error law allowed by A1.

(b) `𝒥(ρ₀, λ₀) ⇒ χ²_{1+n_𝒵}`. So if `λ₀ ∈ 𝓛`,
`liminf P(ρ₀ ∈ JS(𝓛)) ≥ 1 − α`. Identification of `ρ` or `λ` is not needed.

(c) `E 𝓂(ρ, λ) = (ρ₀ − ρ)𝒵_λ′(I − λW_e)Gf` for every `(ρ, λ)`. In
particular it is 0 at `ρ₀` for every `λ`.

(d) Let `𝓛` be finite and `ρ ≠ ρ₀` fixed. If A7 and A8 hold,
`‖(I − λ₀W_e)⁻¹‖_op` is bounded, `𝒵_λ` satisfies (iii) and A3 holds for each
`λ ∈ 𝓛`, and

    liminf ‖𝒵_λ′(I − λW_e)Gf‖/n > 0   for each λ ∈ 𝓛,      (relevance)

then `P(ρ ∈ JS(𝓛)) → 0`.

*Proof.* (a) `(I − λ₀W_e)f` is in `span(B_{λ₀})`, so `M_{λ₀}` annihilates it
and `η(ρ₀, λ₀) = (I − λ₀W_e)f + ε`. This gives both forms. The means are 0
because `diag A⁰ = 0` and `E ε = 0`. The covariance is a sum of
`A⁰ᵢⱼ(𝒵_{λ₀})ₖ. E εᵢεⱼεₖ` with `i ≠ j`, and each expectation is 0.

(b) *Sizes.* Under (i) `‖A⁰‖_op ≤ c_W + c`. For the automatic bound, row `i`
of `M∘M` has diagonal entry `(1 − hᵢᵢ)²` and off-diagonal sum
`hᵢᵢ(1 − hᵢᵢ)`, so it is diagonally dominant with margin
`(1 − hᵢᵢ)(1 − 2hᵢᵢ)`, and the largest row sum of its inverse is at most
`1/((1 − h̄)(1 − 2h̄))`. Also `|(MWM)ᵢᵢ| ≤ c_W`. Write
`Y = sym(W) + D⁰`. As `diag(W) = 0`, `‖Y‖_F ≥ ‖sym(W)‖_F`, and
`‖Y − MYM‖_F ≤ ‖P_BY‖_F + ‖MYP_B‖_F ≤ 2√K‖Y‖_op`. So
`‖sym(A⁰)‖_F² ≥ cn` for large `n`, by (ii) and `K/n → 0`. If `W ≥ 0`,
`‖sym(W)‖_F² ≥ ‖W‖_F²/2`.

*Joint normality.* Let `V_𝓆 = 2σ²′Ω⁰σ²` and `V_𝓂 = 𝒵_{λ₀}′Σ𝒵_{λ₀}`. Take
fixed `a₁` and `a₂` with `a₁² + ‖a₂‖² = 1`. By (a),
`a₁𝓆/√V_𝓆 + a₂′V_𝓂^{−1/2}𝓂` has variance 1. It has the form of Theorem 1,
with moment matrix `a₁A⁰/√V_𝓆` and linear coefficient
`𝒵_{λ₀}V_𝓂^{−1/2}a₂`. Theorem 1's proof uses its `b` only through (c′), so any
`b` is allowed. (c′) holds because the squared entries of the coefficient are
at most `maxᵢ‖𝒵_{λ₀}′eᵢ‖²/(cn) → 0`. If `a₁ ≠ 0`, (a) of Theorem 1 holds
because `‖sym(A⁰)‖_op/‖sym(A⁰)‖_F = O(n^{−1/2})`. If `a₁ = 0` the sum is
linear, and Lyapunov's condition follows from (c′). So every such
combination is asymptotically `N(0, 1)`, and the Cramér–Wold device gives
joint convergence to `N(0, I)`.

*Variances.* At the truth `û = M_{λ₀}ε`, so `s` is the one in Proposition 2's
proof, `sᵢ = εᵢ² + νᵢ` with `E νᵢ² ≤ chᵢᵢ`. Step 1 there uses only that the
matrix has a zero diagonal and a bounded operator norm, so
`2s′Ω⁰s/V_𝓆 → 1`. For `𝓂`, take entry `(j, k)` of
`𝒵_{λ₀}′Diag(s − σ²)𝒵_{λ₀}` and write `zᵢ = 𝒵_{λ₀}′eᵢ`. The part in
`εᵢ² − σᵢ²` has mean 0 and variance at most
`μ₄Σᵢ‖zᵢ‖⁴ ≤ μ₄maxᵢ‖zᵢ‖² · Σᵢ‖zᵢ‖² = o(n²)`. The part in `νᵢ` has absolute
mean at most
`cΣᵢ‖zᵢ‖²√hᵢᵢ ≤ c(Σᵢ‖zᵢ‖²)^{1/2}(Σᵢhᵢᵢ‖zᵢ‖²)^{1/2} = O(√n)·o(√n) = o(n)`, by
(iii) and (iv). So the estimate is
`V_𝓂 + o_p(n)`, and the eigenvalues of `V_𝓂` are at least `cn`. Slutsky's
lemma gives the limit, and `ρ₀ ∈ JS(𝓛)` whenever `𝒥(ρ₀, λ₀)` is below the
critical value.

(c) `(I − ρW)(I − ρ₀W)⁻¹ = I + (ρ₀ − ρ)G`, so the mean of `η(ρ, λ)` is
`(I − λW_e)[f + (ρ₀ − ρ)Gf]`. `(I − λW_e)f` is in `span(B_λ)` for every `λ`,
so `M_λ` removes it.

(d) `𝓂 − E 𝓂 = 𝒵_λ′(I − λW_e)(I + (ρ₀ − ρ)G)(I − λ₀W_e)⁻¹ε`, whose variance
is `O(n)`. So `‖𝓂‖ ≥ cn` with probability tending to 1. The largest
eigenvalue of `𝒵_λ′Diag(s)𝒵_λ` is at most
`maxᵢ‖𝒵_λ′eᵢ‖² · Σᵢsᵢ = o(n)·O_p(n)`, because
`Σᵢsᵢ ≤ ‖η‖²/(1 − h̄) = O_p(n)` by A7 and A8. So
`𝒥 ≥ (cn)²/o_p(n²) → ∞` at each of the finitely many `λ`. ∎

**Why (iv) is needed (a counterexample from the review).** The first version
of this proof bounded the last sum by `(Σᵢ‖zᵢ‖⁴)^{1/2}√K` and called that
`o(n)`. It is not: (iii) gives only `Σᵢ‖zᵢ‖⁴ = o(n²)`, and `√K` can undo it.
Take `m` directed triangles and `2m²` units in reciprocal pairs, and
`ρ₀ = λ₀ = 0`. On each triangle `x = √(n/m)(1, −1, 0)′` and the variances are
`(1, 1, 4)`; elsewhere `x = 0` and the variance is 1. `B_s` holds the
triangles' indicators, and `𝒵 = Wx`. Then `K/n → 0`, `maxᵢhᵢᵢ → 1/3`,
`‖d⁰‖_∞ = 1/2`, and (i)–(iii) hold. But `𝒵_{λ₀}` is proportional to
`(−½, −½, 1)′` on each triangle, where `E s → (3/2, 3/2, 3)′`. So the
variance estimate tends to `3.75/4.5 = 5/6` of `V_𝓂`, and
`𝒥 ⇒ χ²₁ + (6/5)χ²₁` with independent parts, which the 95% value accepts with
probability 0.934 instead of 0.95. Part 1 of `tc_review.jl` confirms it: the
ratio is 0.8391, 0.8361 and 0.8351 at `m` = 8, 16 and 24, and at `m` = 24 the
linear test accepts 0.930 (limit 0.926) and the joint test 0.938.

**How much (iv) matters in a given sample.** Let
`L_𝒵 = Σᵢhᵢᵢ‖zᵢ‖²/Σᵢ‖zᵢ‖²`, which (iv) sends to 0. For one instrument,
`E s_i − σᵢ² = Σ_{j≠i}Mᵢⱼ²(σⱼ² − σᵢ²)/Mᵢᵢ` and `Σ_{j≠i}Mᵢⱼ²/Mᵢᵢ = hᵢᵢ`. So the
variance estimate's relative bias is at most `L_𝒵(σ̄² − σ̲²)/σ̲²` in size,
where `σ̲²` and `σ̄²` are the smallest and largest variance, and it is 0 when the
variances are equal. In the counterexample `L_𝒵` is 1/3. In `tc_joint.jl` it
is 0.068 to 0.078. For each covariate's lag it is 0.027 to 0.035 on the Dutch
map and 0.039 to 0.043 on the Portuguese one, with the surface bases of
`tc_surface.jl` and over all `λ` from −0.4 to 0.9.

**What this says.**
- **The size of `λ₀` need not be stated**, but (b) needs `λ₀ ∈ 𝓛`. `𝓛` can be a
  grid over the whole stable range, and then the guarantee is for its points
  only, as after Proposition 10. The basis changes with `λ`, so Corollary 10′
  does not remove the grid here. The weights and the form of the error
  correlation must be stated.
- **All of this rests on relevance.** `ρ` is separated from `λ` only through
  `M_λ(I − λW_e)Gf`, the part of the lagged signal that the basis does not
  explain. If the covariates vary as smoothly as the surface, it is small,
  and `JS` is wide, as it should be. It stays valid.
- **It also rests on the exclusion.** If a neighbour's covariate affects `y`
  directly, `WB_x` is not a valid instrument. Then `WB_x` belongs in the
  basis (filtered), and `𝒵` must start at `W²B_x`.
- **An empty set rejects the model** at every `ρ` and `λ` on the grid.

**Numerical check (`tc_joint.jl`).** n = 600, kNN-6, one covariate with
coefficient 1, a 5 × 5 hat basis, K = 50, variance ratio up to e³, R = 500 (MC
se about 0.010). `𝓛` is −0.5 to 0.9 in steps of 0.1. The rules were fixed in
the header before the run, and all four passed. The largest leverage was
0.72, so `h̄ < 1/2` fails, but `maxᵢ|d⁰ᵢ|` was 0.19. In the table `𝒵 = WB_x`
(`n_𝒵` = 1; the script calls it `ℓ`) and the errors are normal.

| covariate | `ρ₀`, `λ₀` | accepted at the truth | `JS` covers | `JS` holds 0 | linear moments alone hold 0 | Proposition 10's union holds 0 |
|---|---|---|---|---|---|---|
| noise | 0, 0 | 0.958 | 0.990 | 0.990 | 0.998 | 1.000 |
| noise | 0, 0.5 | 0.956 | 0.992 | 0.992 | 0.996 | 1.000 |
| noise | 0.4, 0 | 0.938 | 0.978 | 0.314 | 0.562 | 1.000 |
| noise | 0.4, 0.35 | 0.954 | 0.990 | 0.480 | 0.490 | 1.000 |
| smooth | 0, 0 | 0.946 | 0.984 | 0.984 | 0.998 | 1.000 |
| smooth | 0, 0.5 | 0.956 | 0.986 | 0.986 | 0.996 | 1.000 |
| smooth | 0.4, 0 | 0.952 | 0.992 | 0.934 | 0.978 | 1.000 |
| smooth | 0.4, 0.35 | 0.960 | 0.984 | 0.938 | 0.948 | 1.000 |

- **It can tell a lag from correlated errors, with no limit on `λ`.** With a
  lag of 0.4 and a covariate that is independent across units, the set leaves
  out 0 in 52 to 69% of draws. Proposition 10's union over the same `λ` never
  does.
- **With a smooth covariate it mostly cannot.** The set holds 0 in 93% of
  draws, and keeps 74 to 83% of the grid of `ρ`. In real data on regions,
  covariates are often of this kind.
- **The quadratic moment helps when the errors are independent** (0.314
  against 0.562 for the linear moments alone), and adds almost nothing at
  `λ₀` = 0.35.
- **A second instrument, `W²B_x`, did not help**: 0.390 against 0.314, and
  0.544 against 0.480.
- **The projected set is conservative**, 0.972 to 0.992, as projections are.
- With `χ²₃` errors (noise covariate) the test accepts 0.932 to 0.968 at the
  truth. The correlation of the two moments is at most 0.094 in size over
  all 12 cells (4 MC se is 0.18).
- **A false exclusion breaks it.** With an effect of 0.5 from the
  neighbours' covariate, the set covers 0.248, and it is empty in none of the
  draws (2.8% with two instruments). So it does not warn.
- With a surface outside `span(B_s)`, the test at the truth accepts only
  0.574. The set still covered in every draw, but only because other values
  of `λ` were accepted. That is not a guarantee.

**Prior work.** Combining linear and zero-diagonal quadratic moments is
standard in spatial GMM: Lee (2007), and under unknown heteroskedasticity
Lin & Lee (2010) and Kelejian & Prucha (2010); Lee & Liu (2010) and Jin, Lee
& Yang (2024) treat SAR models with SAR errors. Inverting a joint moment test
is the Anderson–Rubin device, and Andrews & Guggenberger (2019) give a
general theory, with tests for part of the parameter vector. What is done
here is to put the two together with `K → ∞` basis columns and a surface that
drops out exactly. A search on 2027-01-02 (Scite, the web, and parts of
Gupta's 2026 survey) found no Anderson–Rubin set for the lag–error model. It
was not exhaustive. Larch & Walde (2008), "Lag or Error?", could not be
opened. None of the papers named here has been read in full.

**Open.** (1) Smaller critical values: projection uses `1 + n_𝒵` degrees of
freedom although only `ρ` is of interest. (2) `K/n → θ > 0`. (3) The bias from
a surface outside `span(B_s)`. (4) The Dutch and Portuguese data, with `𝒵`,
the basis and `𝓛` fixed in a plan committed before the run. Relevance is
measured first, in the next section.

## Relevance on the Dutch and Portuguese maps (2027-01-02)

`tc_relevance.jl` (output committed) measures Proposition 11's relevance
condition without reading the outcome. For each covariate it gives the share
of `𝒵` that `B₀` does not explain, and the partial `R²` the covariate must
have in the outcome equation for the linear moment to reject `ρ = 0` with
probability 0.80, when `ρ₀` = 0.4, `λ₀` = 0 and the errors are homoskedastic.
The need is given at the swapped point `λ` = 0.4, where `𝓆` has almost no
power, and at the worst `λ` on −0.4 to 0.8. Dutch districts (2021) and
Portuguese parishes, queen contiguity, `B_s = tensor_pspline(u, v; k)`.

| map, k | covariate | `WB_x`: unexplained | need: swap, worst | `W²B_x`: unexplained | need: swap, worst |
|---|---|---|---|---|---|
| Dutch, 8 | density | 0.299 | 0.034, 0.083 | 0.053 | 0.503, 0.692 |
| | owner-occupied | 0.362 | 0.025, 0.061 | 0.065 | 0.447, 0.660 |
| | non-Western | 0.253 | 0.028, 0.070 | 0.038 | 0.428, 0.624 |
| | aged 65+ | 0.578 | 0.049, 0.121 | 0.108 | 0.590, 0.772 |
| | under 15 | 0.620 | 0.049, 0.113 | 0.136 | 0.571, 0.765 |
| Portuguese, 6 | density | 0.093 | 0.043, 0.116 | 0.015 | 0.450, 0.671 |
| | unemployment | 0.511 | 0.073, 0.185 | 0.092 | 0.693, 0.855 |
| | illiteracy | 0.243 | 0.056, 0.137 | 0.040 | 0.631, 0.807 |

**The reading fixed before the run is not "worth a plan".** It asked for
largest leverage ≤ 0.95, `maxᵢ|d⁰ᵢ| ≤ 1`, and a worst-case need ≤ 0.05.
- **No basis tried meets the two conditions on either map.** Dutch `k` = 8
  comes close (leverage 0.740, `maxᵢ|d⁰ᵢ|` 1.03). From `k` = 12 on the Dutch
  map and `k` = 8 on the Portuguese one, some units have leverage 1, so `𝓆` is
  not defined. At `k` = 24, the basis of the earlier runs, 41 districts and
  224 parishes are above 0.95.
- **The smallest worst-case need is 0.060**, just above the bar.

What the numbers show beyond the rule:
- **The covariates are not too smooth.** 25 to 62% of the Dutch lags' variation
  is left, and 9 to 51% of the Portuguese, against 1.2% for the smooth
  covariate of `tc_joint.jl` and 74% for its noise covariate. With five times
  that design's `n`, a partial `R²` of 0.02 to 0.07 is enough at the swap.
- **The obstacle for the first lag is the surface basis.** Tensor splines on
  an irregular map leave columns that only one or two units touch.
- **Without the exclusion there is almost nothing.** If neighbours' covariates
  have effects of their own and `W²B_x` is the instrument, the worst-case
  need is 0.60 to 0.86: "not worth one" by the same rule. So a result on
  these data would rest on the claim that, for example, the share of owners in the next
  district does not affect income here directly. That claim was not
  tested here, and `tc_joint.jl` shows that the set does not warn when it is
  false.

**Limits.** `k` = 6 and 10 and the swap column were added after a first run
that had completed for the Dutch map only; the reading was not changed. The
calculation takes one covariate at a time, and homoskedastic errors. It
ignores `𝓆`'s power, which makes the worst case pessimistic. On
`tc_joint.jl`'s design it agrees in direction with the simulation: the noise
covariate's true partial `R²` (0.475) equals the need at the swap (0.477),
and the joint set left out 0 in 69% of draws; the smooth covariate's (0.090)
is far below its need (0.436), and the set left out 0 in 7%.

**Next.** A surface basis without near-empty columns, chosen on leverage
alone, and a stated bound in place of the exclusion. Both are in the next
section.

## When neighbours' covariates have a direct effect of stated size (2027-01-02)

Proposition 11 needs `WB_x` to have no effect of its own. This section
replaces that by a stated bound, for one covariate `x`. The other covariates
`B_o` keep free coefficients on their lags. The model is that of Proposition
11 with

    f = β_x(x + ϖ₀Wx) + [B_o, WB_o]ψ_o + B_sψ_s,

so `ϖ₀` is the neighbours' direct effect as a multiple of the own effect. For
a trial `ϖ` let

    B_{λ,ϖ} = [(I − λW_e)(x + ϖWx), (I − λW_e)B_o, (I − λW_e)WB_o, B_s, W_eB_s],

`𝒵 = Wx`, and `𝒥(ρ, λ, ϖ)` the statistic of Proposition 11 on this basis. Let
`JS(𝓛, ϖ̄)` be the union of its sets over `λ ∈ 𝓛` and a grid of `ϖ` in
`[0, ϖ̄]`, and let the breakdown value `ϖ*` be the smallest grid value `ϖ̄` at
which `0 ∈ JS(𝓛, ϖ̄)` (`∞` if there is none).

**Proposition 12 (a stated direct effect; proved, given Proposition 11).**
Assume Proposition 11's conditions, (iv) included, for `B_{λ₀,ϖ₀}`, with
`λ₀ ∈ 𝓛` and `ϖ₀` on the grid.

(a) If `ϖ₀ ≤ ϖ̄`, then `liminf P(ρ₀ ∈ JS(𝓛, ϖ̄)) ≥ 1 − α`.

(b) If `ρ₀ = 0`, then `limsup P(ϖ* > ϖ₀) ≤ α`. So "there is a lag unless the
neighbours' direct effect is at least `ϖ*` times the own effect" is wrong
with probability at most `α`, whatever `ϖ₀` is.

(c) `E 𝓂 = 𝒵_{λ,ϖ}′(I − λW_e)[(ϖ₀ − ϖ)β_xWx + (ρ₀ − ρ)Gf]`.

(d) Let `W_e = W` and `f = β_xx`. At `(ρ, λ, ϖ) = (0, ρ₀, ρ₀)`, when the
truth is `(ρ₀, 0, 0)`, `η = β_xx + ε`, and the basis column is
`(I − ρ₀W)(x + ρ₀Wx) = x − ρ₀²W²x`. So that false point differs from a correct one only
by a term of order `ρ₀²`.

*Proof.* (a) With covariates `[x + ϖ₀Wx, B_o, WB_o]` the model is Proposition
11's, and `Wx` is excluded from it. Part (b) of that proposition applies at
`ϖ₀`, and the union contains that set. (b) If `0 ∈ JS(𝓛, ϖ₀)` then
`ϖ* ≤ ϖ₀`, and (a) applies with `ϖ̄ = ϖ₀`. (c) As Proposition 11(c), with
`f = f_ϖ + (ϖ₀ − ϖ)β_xWx`, where `(I − λW_e)f_ϖ` is in the span of the
basis. (d) `(I − ρ₀W)(I − 0·W)y = f + ε`, and the product is
`x + ρ₀Wx − ρ₀Wx − ρ₀²W²x`. ∎

**What (d) means.** A lag `ρ₀` looks, to first order, like no lag, error
correlation `ρ₀` and a direct effect `ρ₀`. This is the known link between the
spatial error model and the spatial Durbin model. So `ϖ*` will be at most
about `ρ₀` unless the sample is very large: the data can defend a lag only
against direct effects smaller than the lag itself.

**A surface basis for irregular maps (`tc_surface.jl`).** Without reading the
outcome: take the tensor basis, merge each column with a total weight below
`τ` units into its nearest neighbour on the knot grid, and keep the finest
result with every leverage below 1/2, so that Proposition 11's bound on
`d⁰` is automatic. It works on both maps: 48 columns on the Dutch one (k = 16,
`τ` = 40, largest leverage 0.421) and 54 on the Portuguese one (k = 12,
`τ` = 20, 0.437). So the obstacle found in the previous section is removed. The cost is a
coarser surface than the 16 × 16 or 24 × 24 knots of the earlier runs.

The merging is now a package function, `merge_basis`. Its validation
(`validation/mc_merge_basis.jl`) shows that the cost can be large. On an
irregular region with 292 units and `ρ₀` = 0.4, the projection's `CS` covers
0.930 to 0.973 when `f` is in the merged span. When `f` is a smooth surface
outside it, with error sd 0.5, `CS` covers 0.963, 0.857, 0.280 and 0.000 as
`τ` goes from 2 to 16, and `ρ̂` rises from 0.382 to 0.645. This is
Proposition 3's bias `f′Cf`, not a failure of the theory for `f` in the span.
So leverage below 1/2, the rule used above, buys Proposition 11's condition
at the risk of a surface that is too coarse. The "rough" cells below show the
same risk for the joint test.

**Numerical check (`tc_exclusion.jl`; the script writes `c` for `ϖ`).** The
Dutch map, `x` the share under 15, with simulated outcomes calibrated to the
data as in the placebos: coefficients, residual sizes and the partial `R²`
of `x` come from log income, and no statistic about `ρ` was computed from
it. `𝓛` is −0.4 to 0.9 in steps of 0.1, R = 400 (MC se 0.011). Rules fixed in
the header before the run.

| `ρ₀`, `λ₀`, `ϖ₀` | accepted at the truth | set covers `ρ₀`, `ϖ̄` = 0 / 0.1 / 0.2 / 0.4 | set leaves out 0, same `ϖ̄` |
|---|---|---|---|
| 0, 0, 0 | 0.948 | 0.993 / 0.993 / 0.993 / 0.993 | 0.007 / 0.007 / 0.007 / 0.007 |
| 0, 0.5, 0 | 0.948 | 0.985 / 0.993 / 0.993 / 0.993 | 0.015 / 0.007 / 0.007 / 0.007 |
| 0, 0.5, 0.2 | 0.943 | 0.958 / 0.975 / 0.983 / 0.998 | 0.042 / 0.025 / 0.017 / 0.002 |
| 0.34, 0, 0 | 0.943 | 0.970 / 0.978 / 0.988 / 0.990 | 0.315 / 0.195 / 0.103 / 0.037 |
| 0.34, 0.3, 0 | 0.948 | 0.973 / 0.983 / 0.983 / 0.983 | 0.240 / 0.167 / 0.075 / 0.022 |
| 0.34, 0, 0.2 | 0.953 | 0.925 / 0.963 / 0.990 / 1.000 | 0.677 / 0.552 / 0.373 / 0.130 |
| 0.6, 0, 0 | 0.955 | 0.988 / 0.998 / 0.998 / 0.998 | 0.858 / 0.765 / 0.633 / 0.390 |

- **Rules 1 and 2 passed.** The test and the sets are valid in all nine
  correctly specified cells, the two with `χ²₃` errors included (0.960 and
  0.938 at the truth).
- **Rule 3 failed: no go.** With a lag of 0.34 and `ϖ̄` = 0.1 the set leaves
  out 0 in 0.195 of draws, against the 0.80 required. Even with full
  exclusion (`ϖ̄` = 0) it is 0.315. So the real outcome was not tested, and no
  plan is written for it.
- **Why.** `x` has a partial `R²` of 0.036 here, below the 0.049 that the
  previous section asked for at the swap with a larger lag (0.4).
- **The set gives way as (d) predicts.** At `ϖ̄` = 0.4, just above the lag
  of 0.34, it leaves out 0 in 0.037 of draws.
- **A surface rougher than the basis breaks the test at the truth.** With the
  surface from a k = 24 basis the test at the truth accepts 0.120
  (`ρ₀` = 0, `λ₀` = 0.5) and 0.000 (`ρ₀` = 0.34). The set still covered (0.938
  to 1.000), because other values of `λ` absorb the roughness as error
  correlation. That is helpful here and not guaranteed by anything proved.

**Conclusion on these data.** On the Dutch districts, with this covariate, a
lag of the size `root_rho` estimates cannot be told from correlated errors by
the joint test. This closes the line for this map and covariate. It does not say that there is no lag.

## Corrections after the author's review (2027-01-02)

Nigel Randsley reviewed this note. The review looked at Theorem 1 and
Propositions 2, 6″ and 9–12, and did not certify every proof. Each point was checked
again here before it was used (`tc_review.jl`).

| Point | What was wrong | Now |
|---|---|---|
| Proposition 11(b) | the linear moment's variance estimate can be inconsistent | condition (iv), with the counterexample |
| Proposition 12 | inherits it | assumes (iv) |
| Proposition 10(d) | its second case needs `ρ₀ ≠ λ₀` | stated, with the exact condition `MGf = 0` |
| Propositions 10 and 11, grids | a fixed grid of `λ` has no guarantee between its points | said so; Corollary 10′ for the fixed basis |
| A6 | small leverage was said to imply it | removed, with a counterexample |
| Proposition 6″(b) | a small-bias expansion was used at `θ > 0` | the exact loss |
| `root_rho`'s documentation | called `CS` valid under weak identification without saying that the first step is not covered | qualified |
| `root_rho`'s code | a root lost its digits when the quadratic term was negligible, and a set that is one point came out empty | both fixed, testset 46 |

The measured results of `tc_joint.jl` and `tc_exclusion.jl` stand as
measurements. The review found Proposition 10 sound. It is not an
outside check.

**The outside check (2027-01-02).** A colleague of the author read
`reader_note.pdf` against this file and found no mathematical error. That covers
Theorem 1 under four moments, Propositions 2′, 6 and 10(a)–(c), and Corollary 10′.
The colleague also pointed to two lines
of earlier work. Taking the union over `λ` is the projection method: see Dufour
(1997, doi:10.2307/2171740, not read), and above all Dufour (1990,
doi:10.2307/2938212, abstract read), who uses it for a regression with
autoregressive errors. And `breakdown` belongs with Masten & Poirier (2020,
doi:10.3982/QE1288, read in arXiv 1705.04765), whose supplement inverts a
pointwise confidence band for a scalar breakdown point.

**The second part (2027-01-02)** covers this file: Theorem 1 under `2 + δ`
moments, the Corollary, Propositions 1–5, 6, 6″, 7–7‴ and 9 (with 1′, 2′ and
4(c)), Corollaries 6‴, 7′ and 7⁗, and Lemmas 4–14. All were found right, two
of them with a repair:

| Point | What was wrong | Now |
|---|---|---|
| Proposition 4 | `‖A‖_op ≤ c` was used, but Lemma 2 bounds `Δ`, not `d` | condition (bd), sufficient when `s̄ < 1/2`, with an example where it fails at leverage 1/2 (`tc_exact_diagonal.jl`) |
| Proposition 7, step 2 | `Σᵢ(M₀Wy)ᵢ⁴ = O_p(n)` does not follow from A8; 7′, 7″ and 7‴ inherit it | the step is proved without it, so no assumption is added |

The colleague suggested bounding `d` for the first and `‖M₀Gf‖₄⁴` for the
second. Both would do. The versions here ask for less, and the colleague has
since checked them (the fourth part, below).

**The third part (2027-01-02)** covers what was left: Lemma 6 again,
Propositions 8, 10(d), 11 and 12, and Corollary 10″. All were found right, with
no repair. So the colleague had then checked every proposition and numbered
corollary here, and the lemmas they use.

**The fourth part (2027-01-02)** covers the final text of the two repairs:
condition (bd) with its sufficient bound and the list of results that inherit
it, and Proposition 7's step 2 with its extensions in 7′ and 7″. Both were found
right, and with them every proof then in this file. None of this is peer review.

**Added since, and not checked by the colleague:** Corollary 2′, and the rate `1/(8√δ)` in
Proposition 4's example. Both results were proposed in the author's review of 2027-01-02.

## Comparison with Armstrong & Kolesár (read 2026-11-24)

Read from the arXiv full texts: Armstrong & Kolesár (2021), §1, §2, §4.1
and §4.3 (arXiv 1808.07387); the abstracts and introductions of Armstrong
& Kolesár (2018) (arXiv 1511.06028) and Armstrong & Kolesár (2020) (arXiv
1606.01200). The quotations are prose from those texts, with line-break hyphens
and subscripts restored. No formula of theirs is used here.

**What is the same.**
- **The interval.** Armstrong & Kolesár (2021) take a moment condition that
  holds only approximately at the truth, `g(θ₀) = c/√n` with `c ∈ C`, a
  known set (their eq. (1)). Their CI (eq. (7)) is an asymptotically
  linear estimator plus and minus its standard error times a critical
  value, where "cv_α(t) is the 1 − α quantile of |Z|, with Z ∼ N(t, 1)",
  evaluated at the worst-case bias over `C` divided by the standard error.
  With one moment and one parameter, that is Proposition 7's `I_λ`: the
  bias of the moment is `β`, the sensitivity is `1/J`, and `cv` is the same
  function. Their local regime (bias of the order of the standard error) is
  Proposition 3's `c_β = O(1)`. They also note that adding the worst-case
  bias to `z_{1−α/2}` times the standard error is valid but conservative,
  which is why Proposition 7 uses `cv`.
- **The bound cannot come from the data.** Armstrong & Kolesár (2018) show,
  for a convex centrosymmetric class, that "it is impossible to form CIs
  that are substantively tighter using data-dependent tuning parameters,
  and maintain coverage over the whole function class". Armstrong & Kolesár
  (2021, §4.3.3) "recommend reporting results for a range of sets C(M)
  indexed by a scalar M that bounds the magnitude of misspecification".
  That is "Choosing ℛ"'s advice. Their results do not cover our case,
  because the bias is not linear in `f` (below), and the remark in
  "Choosing ℛ" is proved separately, from Kullback–Leibler and Pinsker.
- **The tuning parameter chosen by the length of the CI.** Armstrong &
  Kolesár (2020) choose the bandwidth that minimises the honest CI's
  length, and find that "this approach leads to CIs that are more efficient
  than conventional CIs that achieve coverage by undersmoothing or
  subtracting an estimate of the bias". Proposition 7(b) and Corollary 7′
  do the same for λ and the basis. The measured gains over the projection
  (33–53% in `tc_honest.jl`, 26–44% in
  `validation/mc_root_rho_bias_aware.jl`) and the finest basis chosen in
  `validation/mc_root_rho_basis_grid.jl` agree with that finding.

**What is different.**
1. **The bias is quadratic in `f`, and its worst case is infinite.** Their
   estimators are linear in the data, so the bias `k′c` is linear in `c`.
   Over a bounded `C`, its worst case is a number that does not depend on
   the data. They also restrict attention to estimators "that do not have
   infinite worst-case bias when θ is unrestricted". Our moment is
   quadratic, and its bias `β` has a linear term in `f₀`, which the class
   leaves free (the remark after Lemma 4). No moment in our family has a
   bias that does not depend on `f₀`. So `b̄` and `b̃` are bounds for each
   `f`, estimated from the data through `f_B`. This has three
   consequences:
   - **Choosing λ needs more.** In their setting, the length of each
     candidate is known up to `Σ̂`, so choosing by length is harmless. In
     ours, it depends on the estimated `b̂`. That is why Proposition 7(b)
     needs a separation condition, and why Proposition 8 cannot claim
     (b).
   - **The uniformity is over a smaller class.** Proposition 7(d) holds
     over the `f` for which (i)–(iv) hold uniformly. (iii) needs
     `b̄/√V = O(1)`, and `b̄` grows with `f₀`. So (d) can hold on
     `F(ℛ) ∩ {f : ‖f₀‖ ≤ L√n}` for a fixed `L`, but not on all of `F(ℛ)`.
     Their CIs are honest over the whole class.
   - **The joint bound has no exact analogue.** For a linear functional,
     their `sup_{c∈C}|k′c|` is the exact worst case. Lemma 6's `b_TR` is
     the exact worst case only with `ã` held fixed.
2. **The efficiency bound is not shown here.** Armstrong & Kolesár (2021,
   Theorem 4.1) bound the expected length of any valid CI against theirs,
   in the limiting experiment, for a convex centrosymmetric `C`: "For α =
   0.05, this universal lower bound evaluates to 71.7%." For one candidate
   with `f_B` known, the limit of Proposition 3 is a one-dimensional
   experiment of that kind, with `C = [−b̃, b̃]`, and the bound would apply.
   With `f_B` estimated, and over the choice of λ, it is not proved.
3. **One candidate, not a combination.** Armstrong & Kolesár (2021, §2.2)
   choose the optimal linear combination of all the moments, which trades
   the variance against the worst-case bias. Proposition 7 picks one moment
   from the grid, which is a restriction of that problem. By Lemma 5, the
   bias of a combination `Σ_λ w_λ g_λ` is again linear plus quadratic in
   `z̃`, with `ã_w = Σ w_λ ã_λ` and `H̃_w = Σ w_λ H̃_λ`. So Lemmas 5 and 6
   bound it, and their trade-off can be computed. It needs the covariance
   of the moments across λ.

   **Measured** (`tc_combine.jl`, the oracle). The design is tc_trust's,
   with all quantities exact for `f̃` (normal errors, so the covariance
   needs no fourth moments). The candidates are REsd at `ρ₀` and the
   smoother at 11 values of λ. The script minimises
   `ℓ(w) = cv(b̃(w)/√V_w)√V_w` over `w′J = 1` by Nelder–Mead, started at
   the best single candidate. The optimiser recovers a closed-form (GLS)
   optimum to 2.4e-11. The criterion, set before the run, was a gain of
   10% at `k = 15` for both `ℛ̃*` and `4ℛ̃*`.

   | k | a | `ℛ̃` | best single | combination | change |
   |---|---|---|---|---|---|
   | 5 | 1 | `ℛ̃*` | 0.146 | 0.142 | −3.0% |
   | 5 | 1 | `4ℛ̃*` | 0.614 | 0.327 | −46.7% |
   | 15 | 1 | `ℛ̃*` | 0.118 | 0.117 | −1.1% |
   | 15 | 1 | `4ℛ̃*` | 0.177 | 0.175 | −0.6% |
   | 5 | 4 | `ℛ̃*` | 0.352 | 0.286 | −18.6% |
   | 5 | 4 | `4ℛ̃*` | 1.864 | 1.375 | −26.2% |
   | 15 | 4 | `ℛ̃*` | 0.160 | 0.159 | −0.7% |
   | 15 | 4 | `4ℛ̃*` | 0.429 | 0.422 | −1.8% |

   The entries are half-lengths. The oracle coverage of every row is
   0.967–1.000. At `k = 15` the gain is 0.6–1.8%, so the criterion is not
   met, and the combination is not built. Neighbouring moments are highly
   correlated (0.93–1.00). At the coarse basis the combination cancels part
   of the worst-case bias and gains up to 47%, but it is still longer than
   the best single candidate at `k = 15` (1.375 against 0.429 at `a = 4`,
   `4ℛ̃*`), which Corollary 7′ would choose. A plug-in can only lose more,
   because the oracle uses the true `ã_j`.

Armstrong & Kolesár (2018) also cover a coefficient in a partly linear
regression with the nonparametric part in a convex class. That is the
non-spatial analogue of this setting, at `ρ = 0`, where the estimator is
linear in `y`.

## Still to do

1. Theorem 1 and the Corollary are proved (2026-11-19), the Corollary
   under the sign rule for the root and the identification condition A9.
   Proposition 1 (REsd, the two-step) is proved too: the plug-in `ρ̃` costs
   nothing in the limit, and Proposition 1′ drops A4 from it. Step 1 has no sketched parts left. Proposition 3
   replaces the sketched Remark 1: the approximation-error bias is
   `β = r′(W + D)r + r′r_W`, the second term was missing, and the interval
   is valid if and only if `β = o(√n)` (`tc_approx.jl`). Proposition 4
   replaces Remark 3: the theory carries over to a symmetric penalised
   smoother with `Sᵢᵢ` in place of `hᵢᵢ`, provided the moment is formed as
   `y₀′Ay₀` and not by the idempotent shortcut (`tc_smoother.jl`). Its
   `V̂` is consistent if `tr S/n → 0` and `‖Mf‖² = o(n)` (Proposition 4(c),
   `tc_smoother_vhat.jl`).
2. A5: Proposition 5 derives it from `W` for K/n → 0 and, in its spectral
   form, whenever the weighted overlap `π̄_w` of `B` with the eigenvectors
   of `Ws + D` stays below 1/2 (up to K/n ≈ 0.05–0.10 in `tc_a5.jl`).
   Still open: a condition that keeps `‖P_BXP_B‖_F²`, which the bound drops,
   and so covers the designs where `π̄_w ≥ 1/2` but A5 still holds.
3. Theory step 2: the conjecture is checked numerically (`tc_vhat.jl`),
   and so are Kline, Saggio & Sølvsten's leave-one-out variances
   (`tc_vhat_lo.jl`, `tc_vhat_lo_lin.jl`). Neither is safe everywhere: HC2
   fails when the quadratic part dominates and the variances are rough, and
   leave-one-out fails with a strong signal, even with bounded leverage
   (`tc_vhat_lo_hat.jl`). Leverage 1 rules out any estimator free of `f`.
   CJN is within 2% at K/n ≤ 0.11 with bounded leverage, at both signal
   strengths, and biased down beyond that by an amount that does not depend
   on `f`. Proposition 2 proves the coded HC2 `V̂` consistent for
   K/n → 0 under four moments and A10. Coverage is measured (`tc_coverage_vhat.jl`): HC2 covers
   0.94–0.97 in every cell, and leave-one-out and CJN under-cover at
   K/n = 0.25. CJN's quadratic-part bias has an exact, distribution-free
   formula (`tc_cjn_bias.jl`), and so does its linear part
   (`tc_cjn_lin.jl`). With both corrected, CJN is within 1.6% of `V` at
   K/n ≤ 0.19, and worse than uncorrected at 0.25. Coverage with the
   corrected `V̂` (`tc_coverage_cjnc.jl`) gains at most 0.5 points and
   loses up to 3.6 at K/n = 0.25, so HC2 stays the recommended `V̂`. Four
   `W`, n = 400–1600 and K/n up to 0.30 (`tc_coverage_robust.jl`, 90
   cells): HC2 is within −2.6 to +1.8 points of the oracle everywhere, and
   covers 0.930–0.966 wherever `sd(ρ̂)` < 0.39. The 7 failing cells are
   weak identification (a dense `W` at n = 400), where the oracle fails
   too. Proposition 6 gives the remedy: the test-inversion set `CS` is
   valid without A9 and covers 0.938–0.981 in those cells, with normal and
   `χ²₃` errors (`tc_ar.jl`), at no cost in length where identification is
   strong. Over the whole grid with normal and `χ²₃` errors (180 cells),
   `CS` covers 0.932–0.992, and over-covers (to 0.99) only where the
   leverage is near 0.95. `CS` for K/n → θ > 0 is Proposition 6″, in "The
   test-inversion set when K/n → θ > 0". Lemma 7 gives the HC2 `V̂(ρ₀)`'s
   exact bias for any error law (`tc_hc2_bias.jl`). It is −1% to +20% up
   to K/n = 0.40, and `CS` covers 0.931–0.971 there, as the oracle does.
   Lemma 8 gives its worst case over symmetric homoskedastic laws, which
   is Rademacher errors at `f = 0`, computable from the design. In ten
   designs it is −0.4% to −2.3%, a coverage of at least 0.947
   (`tc_hc2_worst.jl`). Lemma 9 bounds it by `O(K/n)`, and Lemma 10
   proves that `V̂` concentrates with a local basis (`tc_hc2_rate.jl`).
   Proposition 6″: the coverage tends to `2Φ(z√(1 + β_V)) − 1`, and is at
   least `2Φ(z√(1 + β_min)) − 1` under Lemma 8's errors. `root_rho`
   reports `β_min` as `vhat_worst_bias`
   (`validation/mc_root_rho_hc2_worst.jl`). With heteroskedastic errors the
   worst case is 3 to 6 times larger at a variance ratio of 4
   (`tc_hc2_hetero.jl`). Lemma 11 proves the rate `O(q²K/n)` for variance
   ratio `q`, with a bound that holds but is 155–3,052 times loose. The
   measured constant is about 0.35 at `q = 4` (`tc_hc2_hetero_rate.jl`).
   Lemma 12 gives the exact worst case with skewed errors (one law,
   `|γ| ≤ γ̄`), and its order `O(γ̄h̄)` (`tc_hc2_skew.jl`). Anatolyev &
   Sølvsten's leave-three-out `V̂` was measured (`tc_l3o.jl`). It is
   unbiased, but with a strong signal its `CS` covers 0.78–0.89, against
   HC2's 0.94–0.97, so it is not to be built. Open: a usable constant with
   heteroskedastic errors.
4. Proposition 4(c) proves the smoother's `V̂` consistent. Choosing λ is
   measured, not solved (`tc_lambda.jl`): GCV over-smooths (coverage 0.888
   and 0.320), the RMSE-best λ is already too large, and a plug-in `ĉ_β` is
   too noisy (sd 0.8–2.9) to choose λ. Bias-corrected moments
   (`tc_rbc.jl`) give the guarantee but gain only 3–4% over the projection.
   A bias-aware interval over `F(ℛ) = {Bψ : ψ′Πψ ≤ ℛ²}` (`tc_honest.jl`)
   covers 0.954 and 0.964 at its chosen λ with `ℛ` true, and is 33–53%
   shorter than the projection's. Proposition 7 proves its coverage at each
   λ, at a chosen λ (under a separation condition, or with Bonferroni), and
   uniformly over the part of `F(ℛ)` on which its conditions hold
   uniformly, which bounds `f₀` (see "Comparison with Armstrong &
   Kolesár"). Lemma 5 and Proposition 7′ cover `f ∉ span(B)`,
   with the class on a finer reference basis (`tc_refbasis.jl`): the
   released rule covers 0.050–0.973 at a coarse `B`, the new one
   0.960–1.000, at a price that is small only for a fine `B`. Corollary 7′
   chooses the basis by the same length over a grid of `(basis, λ)` pairs
   against one reference (`root_rho` with a vector `basis`). Lemma 6 gives
   the joint bound of the linear and quadratic terms, and Proposition 8 its
   plug-in (`tc_trust.jl`). Most of Lemma 5's looseness is in the class,
   and the gain at a fine basis is 0–11%, so the joint bound is not in
   `root_rho`. Armstrong & Kolesár are read and compared (the section
   before this one): the interval is theirs for one moment, and the
   differences come from a bias that is quadratic in `f` with `f₀` free.
   The optimal combination of the candidate moments is measured in that
   section (`tc_combine.jl`): it gains under 2% at a fine basis, so it is
   not built. Still open: a sharper form of (iv)'s third condition; and
   the efficiency bound with `f_B` estimated. "Choosing ℛ" (`tc_rchoice.jl`) answers how to pick `ℛ`: state
   it through a reference surface or a curvature bound, err large, and
   report the result across `ℛ`. The data cannot certify it (a remark,
   proved), and every plug-in rule tried under-covers.
5. Reading: de Jong (1987), Bhansali, Giraitis & Kokoszka (2007), Kelejian &
   Prucha (2001) and Hall & Heyde's §3.2 are read. Cattaneo, Jansson & Newey
   (2018) §3 and Kline, Saggio & Sølvsten (2020) §4.2 have been read via
   alphaXiv. Matsaev's theorem (1961b, Theorem 1) and the duality step for
   `p > 2` (Gohberg & Krein 1961, Theorem 2) were read on 2026-11-20; the
   proof for `1 < p < 2` is outlined in the note, not given in full. Von Bahr & Esseen's inequality (1965) and
   Rosenthal's inequality (1970) are used as they are usually stated, and the
   author has not read them. The colleague who checked this note confirmed
   both in the form used here (independent, mean-zero, not identically
   distributed terms).
6. Theorem 1 now needs `2 + δ` moments (done 2026-11-19). Consistency of
   `V̂` needs four (Proposition 2); eighth moments would be needed only for
   a rate or for the variance of `V̂`.
7. A9's sign: Proposition 9 (2027-01-02) derives it for the two-step moment
   when `K/n → 0`, `W ≥ 0`, `ρ₀ ≥ 0` and the diagonal of `G` does not vary
   too much. Still assumed: the first step's sign, and `K/n → θ > 0`.
   `J < 0` occurs in 0.7% of the hub designs of `tc_sign.jl` for the first
   step and 0.1% for the two-step, and in none of the kNN designs measured.
8. From the two real-data runs (the section "Two real-data runs"). (a)
   Done 2026-11-26: the smoother as the pilot (Lemma 13, Proposition 7″,
   "A smoother as the pilot"), with `pilot = :auto` in `root_rho`. The
   smoother pilot with a `reference` basis is Lemma 14 and Proposition 7‴
   (2026-12-03, "A smoother as the pilot, with a reference basis"). A
   data-driven `λ_p` is Corollary 7⁗ (2026-12-03): the shortest pilot over a
   fixed grid needs no Bonferroni correction, and gains at most 3% in
   `tc_pilot_grid.jl`. (b) Real
   errors are heteroskedastic with spatially clustered variance, so the
   heteroskedastic constant of item 3 is the one that matters. (c) `ρ̂`
   drifted down as `df` grew, with no plateau up to `df` 226; a rule for
   where to stop is open. The Dutch runs (third and fourth) show the same
   drift for income and for house value. The placebo ("The placebo on the
   Dutch districts") shows that the method does not make it under a smooth
   truth. It is smoothing bias under a rough truth, so the flexible end is
   an upper value. A stopping rule is still open.
   The second placebo: the bias-aware interval at 4ℛ̂ covers even a truth
   outside the basis (0.927), but spatially correlated errors with no lag
   pass for a lag (E5: ρ̂ 0.397, coverage 0). Every real-data "the lag
   survives" is conditional on independent errors. Proposition 10
   (2027-01-02) replaces that condition with a stated form and largest size
   of the correlation. Proposition 11 (2027-01-02) needs the form but not the
   size, if the covariates' lags are excluded and relevant. On the Dutch and
   Portuguese maps the lags are relevant enough, but no tensor-spline basis
   tried meets the leverage conditions ("Relevance on the Dutch and
   Portuguese maps"). Merged columns fix that, and Proposition 12 replaces the
   exclusion by a stated bound. On the Dutch map the power is then too low
   (0.195 against 0.80), so the real data were not tested. Open: a surface
   outside `span(B_s)`.

## References

All have been checked to exist (via Scite, or by resolving the DOI), except
the two Matsaev notes and Gohberg & Krein (1961), which have no DOI; they
were checked against their Math-Net.Ru records (dan25286, dan25330,
dan24853), and all three are read. Read for this
note: de Jong (1987), §2 and §5, from the page
images of Springer's free copy; Cattaneo, Jansson & Newey (2018), §3 (arXiv
1507.02493); Kline, Saggio & Sølvsten (2020), §4.2 (arXiv 1806.01494); and,
from the page images of the copies in `ExtRef/`, Bhansali, Giraitis &
Kokoszka (2007), all of it; Kelejian & Prucha (2001), §3.1 and the proof of
Theorem 1; Hall & Heyde (1980), §3.2; and Lee (2004)'s CLT, as restated in
Lee (2023), ch. 1, §1.8.3 and Appendix 1A; and Armstrong & Kolesár, as
listed in "Comparison with Armstrong & Kolesár"; Anatolyev & Sølvsten
(2023), §§2.3–2.7 (arXiv 2003.07320v3), and Mikusheva & Sun (2022), §§1–7
(arXiv 2004.12445v3), from the page images of the copies in `ExtRef/`. The
others have not been read.
- Anatolyev, S., & Sølvsten, M. (2023). Testing many restrictions under
  heteroskedasticity. *Journal of Econometrics*, 236(1), 105473.
  doi:10.1016/j.jeconom.2023.03.011
- Anderson, T. W., & Rubin, H. (1949). Estimation of the parameters of a
  single equation in a complete system of stochastic equations. *Annals of
  Mathematical Statistics*, 20(1), 46–63. doi:10.1214/aoms/1177730090
- Andrews, D. W. K., & Guggenberger, P. (2019). Identification- and
  singularity-robust inference for moment condition models. *Quantitative
  Economics*. doi:10.3982/QE1219 (abstract only)
- Armstrong, T. B., & Kolesár, M. (2018). Optimal inference in a class of
  regression models. *Econometrica*, 86(2), 655–683. doi:10.3982/ECTA14434
- Armstrong, T. B., & Kolesár, M. (2020). Simple and honest confidence
  intervals in nonparametric regression. *Quantitative Economics*, 11(1),
  1–39. doi:10.3982/QE1199
- Armstrong, T. B., & Kolesár, M. (2021). Sensitivity analysis using
  approximate moment condition models. *Quantitative Economics*, 12(1),
  77–108. doi:10.3982/QE1609
- Bhansali, R. J., Giraitis, L., & Kokoszka, P. S. (2007). Convergence of
  quadratic forms with nonvanishing diagonal. *Statistics & Probability
  Letters*, 77(7), 726–734. doi:10.1016/j.spl.2006.11.007
- Cattaneo, M. D., Jansson, M., & Newey, W. K. (2018). Inference in linear
  regression models with many covariates and heteroscedasticity. *Journal of
  the American Statistical Association*, 113(523), 1350–1361.
  doi:10.1080/01621459.2017.1328360
- Davidson, R., & MacKinnon, J. G. (2010). Wild bootstrap tests for IV
  regression. *Journal of Business & Economic Statistics*, 28(1), 128–144.
  doi:10.1198/jbes.2009.07221 (cited for the WRE bootstrap; not read for
  this note)
- Demko, S., Moss, W. F., & Smith, P. W. (1984). Decay rates for inverses of
  band matrices. *Mathematics of Computation*, 43(168), 491–499.
  doi:10.2307/2008290
- de Jong, P. (1987). A central limit theorem for generalized quadratic forms.
  *Probability Theory and Related Fields*, 75, 261–277. doi:10.1007/BF00354037
- Hall, P., & Heyde, C. C. (1980). *Martingale Limit Theory and Its
  Application*. Academic Press. doi:10.1016/C2013-0-10818-5
- Gupta, A. (2026). Recent developments in spatial econometrics.
  arXiv:2611.14673 (§§1, 2 and 6 read in part)
- Jin, F., Lee, L.-F., & Yang, K. (2024). Best linear and quadratic moments
  for spatial econometric models with an application to spatial
  interdependence patterns of employment growth in US counties. *Journal of
  Applied Econometrics*. doi:10.1002/jae.3046 (abstract only)
- Kelejian, H. H., & Prucha, I. R. (1998). A generalized spatial two-stage
  least squares procedure for estimating a spatial autoregressive model
  with autoregressive disturbances. *Journal of Real Estate Finance and
  Economics*, 17(1), 99–121. doi:10.1023/A:1007707430416 (cited for its
  first step, instruments `WX, W²X`; not read for this note)
- Kelejian, H. H., & Prucha, I. R. (2001). On the asymptotic distribution of
  the Moran I test statistic with applications. *Journal of Econometrics*,
  104(2), 219–257. doi:10.1016/S0304-4076(01)00064-1
- Kline, P., Saggio, R., & Sølvsten, M. (2020). Leave-out estimation of
  variance components. *Econometrica*, 88(5), 1859–1898.
  doi:10.3982/ECTA16410
- Kelejian, H. H., & Prucha, I. R. (2010). Specification and estimation of
  spatial autoregressive models with autoregressive and heteroskedastic
  disturbances. *Journal of Econometrics*, 157(1), 53–67.
  doi:10.1016/j.jeconom.2009.10.025
- Larch, M., & Walde, J. F. (2008). Lag or error? Detecting the nature of
  spatial correlation. doi:10.1007/978-3-540-78246-9_36
- Lee, L.-F. (2007). GMM and 2SLS estimation of mixed regressive, spatial
  autoregressive models. *Journal of Econometrics*, 137(2), 489–514.
  doi:10.1016/j.jeconom.2005.10.004
- Lee, L.-F., & Liu, X. (2010). Efficient GMM estimation of high order
  spatial autoregressive models with autoregressive disturbances.
  *Econometric Theory*, 26(1), 187–230. doi:10.1017/S0266466609090653
- Lin, X., & Lee, L.-F. (2010). GMM estimation of spatial autoregressive
  models with unknown heteroskedasticity. *Journal of Econometrics*, 157(1),
  34–52. doi:10.1016/j.jeconom.2009.10.035
- Lee, L.-F. (2023). Spatial econometric models: model specifications and
  basic statistics. In *Spatial Econometrics: Spatial Autoregressive Models*
  (ch. 1, pp. 1–56). World Scientific. doi:10.1142/9789811270499_0001.
  The book is doi:10.1142/13253; Crossref lists Lee as its only author.
- Lee, L.-F. (2004). Asymptotic distributions of quasi-maximum likelihood
  estimators for spatial autoregressive models. *Econometrica*, 72(6),
  1899–1925. doi:10.1111/j.1468-0262.2004.00558.x
- Mikusheva, A., & Sun, L. (2022). Inference with many weak instruments.
  *Review of Economic Studies*, 89(5), 2663–2686. doi:10.1093/restud/rdab097
- Rosenthal, H. P. (1970). On the subspaces of Lᵖ (p > 2) spanned by
  sequences of independent random variables. *Israel Journal of
  Mathematics*, 8(3), 273–303. doi:10.1007/BF02771562
- Stock, J. H., & Wright, J. H. (2000). GMM with weak identification.
  *Econometrica*, 68(5), 1055–1096. doi:10.1111/1468-0262.00151
- von Bahr, B., & Esseen, C.-G. (1965). Inequalities for the rth absolute
  moment of a sum of random variables, 1 ≤ r ≤ 2. *The Annals of
  Mathematical Statistics*, 36(1), 299–303. doi:10.1214/aoms/1177700291
- Gohberg, I. C., & Krein, M. G. (1961). On the theory of triangular
  representations of nonselfadjoint operators. *Doklady Akademii Nauk
  SSSR*, 137(5), 1034–1037 (in Russian). Math-Net.Ru dan24853. Read
  2026-11-20; its Theorem 2 is the duality step for `p > 2`.
- Matsaev (Macaev), V. I. (1961a). A class of completely continuous
  operators. *Doklady Akademii Nauk SSSR*, 139(3), 548–551 (in Russian).
  Math-Net.Ru dan25286. Read 2026-11-20. Cited by Bhansali et al. for the
  `𝔖_p` bound, which is not in it: its theorem is on `𝔖_ω`.
- Matsaev (Macaev), V. I. (1961b). Volterra operators obtained from
  self-adjoint operators by perturbation. *Doklady Akademii Nauk SSSR*,
  139(4), 810–813 (in Russian). Math-Net.Ru dan25330. Read 2026-11-20; its
  Theorem 1 is the `𝔖_p` bound used for Theorem 1 here.
- Kwapień, S., & Pełczyński, A. (1970). The main triangle projection in matrix
  spaces and its applications. *Studia Mathematica*, 34, 43–67.
  doi:10.4064/sm-34-1-43-67

Read, and held in `ExtRef/`: Jin & Lee (2012); Lu, Tian & Yang (2024).
