# Provenance Ledger — how each claim moved, and why

**Purpose.** The current value of a claim is in `CLAIM_INDEX.md`. This file
records the **trail**: what was claimed, what went wrong, what the corrected
value is, and which check caught it. When something later fails, this is how you
find where the mistake entered rather than re-deriving it.

**Rule.** No claim is silently updated. A value that changes gets an entry here
with its predecessor, the reason, and the catch.

---

## 1. κ — the A² coefficient in the pinned asymmetry

The most-corrected number in the programme, and the one that reached a
lab-facing document twice while wrong.

| version | value | why wrong | caught by |
|---|---|---|---|
| first | **0.30** | hand-arithmetic in prose: divided by −0.2 instead of the leading term −2 | external referee |
| second | **0.0305** | FFT-peak frequency estimator, biased 1.8–2.0× at short records | independent reimplementation |
| third | **0.0799** | RETRACTED 2026-09-24: reference seeded each direction with the other's root | P-1 investigation; confirmed with separate code (§6o) |
| **current** | **−0.0187** (β = 0.05, A = 0.30); **−0.0184 ± 0.00033** β-sweep | — | own-root seeding; agrees with second-order PT −0.0175 |

**Diagnostic that settled it:** `estimator_calibration.py` against the exact
Duffing shift 3ε/(8ω₀²) = 0.044263. Phase regression recovers it to **0.4%**;
FFT-peak is off by **2.0×** at T = 300 and by 1.8× on the quadratic case, in
*opposite* directions.

**Why the second error survived so long:** timestep convergence was checked and
passed — κ = 0.03109 from DT = 0.02 down to 0.0025. **Convergence tests the
integrator, not the instrument reading it.** Two internally consistent sweeps
also agreed, but they shared one biased estimator; internal consistency is not
accuracy.

**Reference implementation:** `pinned_asymmetry_reference.py` (DOP853,
rtol 10⁻⁹, T = 900, weighted phase regression).

---

## 2. u(3) ordering splitting

| version | measured | control | verdict |
|---|---|---|---|
| first | 44.891° | **14.987°** where theory says 0 | uninterpretable |
| corrected control | 65.876° | **36.43°** with different strengths | still failing |
| **current** | **65.12°** vs **64.97°** predicted | **0.0137°** | **passes** |
| **readout corrected 2026-11-12** (t = 300; §6z) | **65.11°** (65.1124°) vs **64.97°** predicted | **0.0001°** | **passes, at every gap tested** |

**Four defects, found in sequence, each isolated by a test that could fail:**

1. **Integrator** — velocity-Verlet is not symplectic for velocity-dependent
   forces (the gyroscopic κ𝕁v and directional Wv terms). Drift 7.4×10⁻¹ → 3×10⁻⁷
   with RK4.
2. **Readout** — single-site `argmax` extraction let packet spreading leak in.
   Replaced by the whole-lattice density matrix.
3. **Composition order** — the prediction composed `U(a)@U(b)` where the packet
   meets the *first* segment first. Flipping it dropped residuals from ~70° to
   7.6°.
4. **Inter-segment propagation** — the prediction has no free-evolution operator
   between segments. At a 60-site gap the Abelian control reads 62°; at 40 sites
   29°; **at 20 sites 0.0169°.** Residuals scale with the gap. [**CORRECTED 2026-11-12 (§6z):** this diagnosis is wrong. The control failed at wider gaps because the packet had not cleared the second segment by the readout at t = 180; read at t = 300 the control is 0.0001° (gap 20), 0.0002° (gap 30) and 0.0004° (gap 40). The result does not depend on the gap once the readout is late enough, and the gap need not be short.]

**The first "control" could not fail** — it ran the identical spec twice, so
0.0000° was a determinism check, not a commutativity check. A real control needs
the same axis at *different strengths* in both orders.

**Near-miss worth recording:** at the intermediate stage, measured 65.88° against
predicted 63.28° looked like agreement while sim-vs-pred was 70–113° in every
case. **Two numbers landing near each other while the underlying states are 100°
apart.** Comparing only the splittings would have declared success.

**Scripts:** `phi_gauge_u3_working.py` (applied), `phi_gauge_u3.py` (annotated
handoff, raises `NotImplementedError` by design).

---

## 3. A-2 leg (ii) — introduced, withdrawn, and twice replaced

Three distinct claims have travelled under one label. Separating them:

| claim | status | script |
|---|---|---|
| leg (ii) as originally written | **withdrawn** — reading-dependent | `a2_leg_ii.py` |
| **replacement: intrinsic torsion** | **verified, four classes** | `a2_intrinsic_torsion.py` |
| **holonomies preserve the algebra** | **verified**, residual 6.3×10⁻¹⁶ | in the C1S2 correction record |

**Why the original is reading-dependent, not simply false.** On the weak reading
(sign flips) |A| = 896 with ≥120 elements outside B — leg (ii) **fails**. On the
strong reading (colouring plus induced orientation) |A| = |B| = **1344 exactly**
and it **holds by construction**, because the role assignment was built to
determine the multiplication. Neither reading gives independent support.

**The replacement is a real result.** Of **147** torsion components, **98** are
absorbable by re-choosing the G₂-compatible connection and **49** are not,
splitting into **four irreducible classes: 1 + 7 + 14 + 27**, identical across
all 16 valid algebras. So "is the octonion structure background or dynamical" is
**not** yes/no — it has exactly four independent switches, 2⁴ = 16 possible
partial closures. Any replacement for leg (ii) must say which of the four it
turns off.

**The holonomy result is also real and was nearly lost.** The claim that *no*
transport built from multiplications preserves the algebra is **false**: g₂ sits
inside the span of the commutators [L_a, L_b] at **6.3×10⁻¹⁶**. Single generators
are orthogonal to g₂ and do not preserve; **closed-loop holonomies can.**

**Filing defect this exposes:** both positive results sat *inside* a retraction
paragraph, where they read as part of the withdrawal. A verified claim with a
machine-precision residual should never be filed only as a footnote to a
retraction.

---

## 4. Base signature

| version | claim | why wrong |
|---|---|---|
| C1S §14 | *"the ladder cannot be Lorentzian"* | persistence constrains the **fibre**; compact Euclidean fibres over an indefinite base are ordinary gauge theory |
| **current** | (1,3), **conditional on a base existing** | — |

**Standing caveat:** C1S2 §§1–3 derive the base's signature, dimension, Lovelock
form and Maxwell — all **given that a base exists**, which nothing supplies. The
invariant torus (q = 1) is excluded because so(1) = 0 gives no centrifugal term.

---

## 5. su(3) — two routes, one forgotten

| route | source | status |
|---|---|---|
| G₂ stabiliser of a unit imaginary octonion | Günaydin–Gürsey 1973 | **imported**, not the programme's own |
| **trimer, Rank 3, passivity ⟹ u(3)** | spec v5.3 line 113 | **the programme's own**, and it was overlooked for the whole D8 derivation |

**n = 3 is the role triad** and it is forced: blocks of a Steiner triple system
have cardinality three because there are three roles (Formal Proofs §3). The
algebra corroborates — at n = 2 the associator is **1.1×10⁻¹⁶** (observer and
observed with no observation; nothing is carried) against **0.81** on the full
algebra.

**How it was missed:** a search of eight platform files for four keywords
reported u(3) absent. It was in the spec.

---

## 6. Withdrawn, and not to be re-derived

| claim | status | source |
|---|---|---|
| Wick coefficient **28** | **withdrawn** — control test failed | `REVISION_2_BASE.md` |
| soft-region mechanism | **withdrawn** | `REVISION_2_BASE.md` |
| Ladder Two irregular spectrum | **withdrawn** — Ω is chosen; Colbois–Dryden–El Soufi makes any Ω uninformative | `LADDER_TWO.md` §6a |
| forced spectra matching data | **failed** — mismatch of functional *form* | `INPUT_LEDGER.md` §5 |
| Nekhoroshev route | **closed practically** — signal 10⁹ below integrator drift | `HIERARCHIES.md` §3 |

---

## 6b. Corrections banked in the input-derivation pass

| claim | was | now |
|---|---|---|
| invariant antisymmetric forms on the structure sphere | script reported **0**, contradicting its own conclusion | **1** — relative-only rank threshold on an identically-zero matrix (max singular value 5.3×10⁻¹⁶) |
| residual coupling form | C_r·mul(g, **x**) — does work, F·v = 12.6 | C_r·mul(g, **v**) — F·v = 2.2×10⁻¹⁵ |
| C_r "saturation" | B insensitive to a fourfold coupling change | **not saturation** — B *oscillates*; a fixed readout time samples an arbitrary phase. f_res ∝ C_r |
| Kaluza–Klein 15 = 10 + 4 + 1 | cited as the gravity–EM relation | **holds only for a circle fibre.** S² gives 21 = 10 + 3 + 8. The KK gauge group is Isom(fibre), not the passivity u(n) |
| dimensionless inputs | stated as a **theorem forbidding** dimensionful outputs | a **scoping statement** about the current principle set. Adding inputs is legitimate; the test is conditions vs parameters |

| **which cycle is physical** | two candidates, n = 4 vs n = 8, unsettled | **settled**: structure manifold is Gr(k,n); n = 3 gives ℂP², so **n_flux = 4**. Gr(1,2) = S² recovers the n = 2 case as a control |
| **G from Kaluza–Klein** | claimed derived, then claimed **dimensionally short by L³** | **the shortfall claim was wrong.** Both were errors: the second used the c ≠ 1 form of [G_D] *and* took D = 5 for a **four**-dimensional fibre. With [G_D] = L^(D−3)/M and D = 8, the reduction is consistent. What is open is c₈, and whether ℓ_f = ℓ |
| input count | three → four | **three or four**, pending whether the cone identifies ℓ_f with ℓ |

**Failure mode, corrected:** the lesson is *not* "a negative read as a positive"
— that was itself a wrong diagnosis. It is **do dimensional arithmetic in code
before drawing a structural conclusion from it.** The exponents were written by
hand in prose, the same class of error as the factor-of-ten κ.

**And a process note:** the erroneous condemnation was caught only because it was
challenged before commit. A negative verdict deserves the same verification as a
positive one.

**New, derived:** [**SUPERSEDED 2026-09-25:** retracted — §6d and `MODEL_SPEC.md` §4c.2a-R; a generator normalisation is not a metric scale, and integrality leaves n ∈ {1, 2, 4, 8, …} unselected] ℏ = (μℓ_f²/T)/**4**, with the cycle fixed by the node size — J² = −I forces
tr(JᵀJ) = 4 at zero spread over 400 samples, rescaling breaks J² = −I, and ℝ²
gives n = 4 as a dimension-sensitivity control.

## 6c. The three externally proposed lemma sets

Each was checked rather than accepted. **All three conclusions survived; all
three arguments needed correction.**

| proposal | conclusion | correction required |
|---|---|---|
| **ℏ, three lemmas** | ℏ = (μℓ_f²/T)/4 — **holds** [**SUPERSEDED 2026-09-25:** the conclusion does not hold — retracted in §6d and `MODEL_SPEC.md` §4c.2a-R: tr(λ_aλ_b) = 2δ_ab is a generator normalisation, not a metric scale, and integrality leaves n ∈ {1, 2, 4, 8, …} unselected] | Lemma A used Fubini–Study (area π), Lemma C the round convention (4π); **the 1/4 was π/4π, a convention mismatch.** The model's own su(3) normalisation tr(λ_aλ_b) = 2δ_ab gives n = 4 directly |
| **Lemma B, nodal mass** | ℓ never enters — **holds, and is the important part** | the chain multiplied by T to "convert to an action"; **a U(1) moment map already *is* an action**, μωℓ_f² = μℓ_f²/T = M·L. The extra T over-counts by one length |
| **D = 8 by holonomy** | D = 8 — **holds, by arithmetic** | neither dim 7 nor 8 preserves both a complex structure and a 3-form. **SU(3) in dim 6 does** — which is the trimer node, giving a *second route to n = 3* rather than to D |

**Net gain:** the ℂP³ corollary excludes the n = 8 flux route structurally; ℓ_f/ℓ
is shown **irrelevant to ℏ** rather than left open; and n = 3 now has two
independent derivations.

## 6d. Near-misses recorded and refused

Numbers in this model that land close to physical targets, kept visible so they
are not rediscovered and written up.

| number | model source | target | proximity | verdict |
|---|---|---|---|---|
| **exp(42)** = 1.74×10¹⁸ | ‖c‖², the nonzero structure-constant count | 10¹⁷ electroweak–Planck | factor 17 | **numerology** — no mechanism puts ‖c‖² in an exponent |
| **128** | the orientation count (16 valid of 128) | α⁻¹ = 137.036 | 7% | **refused** — no rule selects it; proximity after seeing the target |
| 147, 168, 189 | incidence-data products | 137.036 | 7–38% | **refused**, same reason |
| **ζ = 1/4** (formerly written β) | B-2 Fisher–Rao candidate for the cone deficit | α = 1/137 | factor 34 | not α; a cone deficit is not a QFT coupling [the row first said "a lattice gyroscopic ratio" — corrected 2026-09-25: the candidate is the cone deficit ζ, not the lattice β] |

| **ℏ = (μℓ_f²/T)/4** | flux quantum on ℂP¹ ⊂ ℂP² | a derived ℏ | — | **RETRACTED** — `tr(λλ)=2` is a *generator* normalisation, not a *metric scale*. Integrality permits n ∈ {1,2,4,8,…} and selects none |

**The ℏ retraction is the second time today a result of mine was wrong in both
directions** — G was claimed derived, then claimed dimensionally impossible, and
both were wrong; ℏ was claimed unfixed (correctly, in C1S §9), then claimed
derived, and the original was right. **A reversal of a prior cautious assessment
deserves more scrutiny than a new claim, not less.**

**The rule that catches all four:** compute the factor from a stated rule
*before* comparing to the target. Every entry above fails that test, and each was
found while looking at the target rather than at the model.

## 6e. The q = 3 port

| claim | status |
|---|---|
| pinned asymmetry at q = 3 | **survives** — 0.100001 vs theory 0.100000 |
| **κ at q = 3** | **does NOT survive** — 0.0799 → 0.0168 (w=2), 0.0311 (w=3), and depends on transverse width [all measured with swapped seeding: 0.0799 RETRACTED. κ(w = 2, side) re-measured: −0.00447 → −0.00047 over side 8–32, then **CLOSED** — κ → 0 with box size, no box-independent localised κ; w = 3 and the geometry table UNVERIFIED, since SUPERSEDED by the width scan (w = 3 CLOSED: −0.00478 at L = 12 … −0.00060 at L = 48) — §6o] |
| gates 5–8 in `model.py` | measured at **q = 1**; 7–8 not yet re-run at q = 3 |

**A vacuous test was caught and is now documented.** The first q = 3 run gave
results **bit-identical** to q = 1 at every β — because the seed was a
transverse-uniform plane wave whose transverse Laplacian is identically zero, so
the 3D problem reduced exactly to 1D. **Identical numbers from a supposedly
different configuration are a red flag, not a confirmation.** Third instance in
one session of a test that could not fail.

**A bug that produced a wrong conclusion:** `model.py`'s `energy()` computed the
**1D** gradient on a q-dimensional lattice, making q = 3 appear non-convergent at
9.5×10⁻³ *independent of timestep*. Insensitivity to DT was the tell — truncation
error falls with DT. Fixed; drift is 3.8×10⁻⁸ falling to 3.7×10⁻¹¹, proper RK4.
**The 3D base worked the whole time; the measurement did not.**

## 6f. The q = 3 gate port — five traps

Every q = 3 number in this thread was wrong at least once before it was right.
The traps, in the order they were hit: **flat indexing** (rolls addressed the
last spatial axis), **flat segment placement**, a **transverse-uniform seed**
(3D reduced exactly to 1D, bit-identical output), **overlapping segments** (12-long
ramps placed 3 apart), and **wrap-around** (modular position cannot detect it —
cumulative displacement is required).

**The unifying signature: identical or exactly-zero results from configurations
that should differ.** An equal-strength ordering control makes the two specs the
same array; it cannot fail, and it returned 0.000° three separate times.

| **1-D Bloch map at q = 3** | reported as failing by ~10–12×, "a prediction limitation" | **RETRACTED — it holds to 1.7°.** The discrepancy was tube clipping (rotation falls 0.885 → 0.582 → 0.270 as the gauge region narrows below the packet's transverse support), plus mid-segment readout, plus a flat `np.roll` in one working copy |

**Retracted below:** the matched single-segment comparison (same ramp, cumulative-exit readout,
no wrap either side): q = 1 gives 4.0°/5.6°/6.5° and q = 3 gives 41.5°/62.0°/77.1°
at g = 0.08/0.12/0.15 — a stable ~10–12× ratio scaling with g, with the g → 0
control at exactly 0.00° in both. **The 1-D Bloch map is adequate at q = 1 and
fails by an order of magnitude at q = 3.**

**Final q = 3 gate status:** free evolution, residual selection rule, gate 8
(0.39°), single-segment map (~2°) all **pass**; gate 7 **provisional pass**
(~3° per order, ~6° split error — decomposed as ~1.4° kinematic from unequal
\|g\|, removable by equal strengths, plus **~4–5° that survives equal strengths**
because the spatial profile arriving at the second segment is order-dependent
when the axes do not commute; a pure product U_B·U_A carries no spatial
information between segments and cannot represent it); gate 6 (κ) is **geometry-dependent** and is the only result the base
change actually alters.

**What survived:** gates 5 and 8 and the residual selection rule pass at q = 3;
gate 6 (κ) is geometry-dependent; gate 7 is unverified because the 1-D Bloch
segment map does not describe a localised packet on a 3-D base — measured as
4.0°/15.9°/44.9° at g = 0.01/0.04/0.12 against 0.01°/0.02°/0.05° at q = 1, with
the g → 0 control at exactly 0.00° in both.

## 6g. A-2 closed

The residual/torsion selection rule was re-measured on a live instrument.
**Baseline Δω = 0.100020 (ratio 1.0002)** — the original
`residual_selection_rule.py` returned 0.000000 for every case *including the
baseline*, so it never demonstrated its instrument was alive.

**The class: field-cubic, nearest-neighbour difference, odd under k → −k.**
Even (f = ε·x³) leaves Δω pinned to 10⁻⁶–10⁻⁵; odd (f = ε·(x₊−x₋)·x²) shifts it
by +0.61 at ε = 0.005. The observable is **Δω**, not energy drift.

**A stand-in built on spatial sin/cos parity tests a different operator class**
and its negative result carries no information about A-2. Retired.

## 6h. First joint observable

**Gauge holonomy vs on-site stiffness.** +10% stiffness gives a measured
Δ = **−7.96°** against a predicted **−6.34°** from `k_branch`/`U_segment` with no
new fitted constant. Sign correct; ~20% residual on the shift; the ~10° absolute
offset is the single-segment protocol floor and cancels in the difference.

**Why the sign matters:** higher stiffness gives a *longer* dwell, so the naive
reading predicts *more* rotation. Measured is less — the ω-dependence in
`k_branch` outweighs the dwell term, and the code encoded that before the
measurement.

**Not gravity** — no field equation, no source, no G. An index-of-refraction
effect. Its value is that it is **coupled**: neither sector alone produces it.

**Second joint observable — pin vs base stiffness.** Independent channel:
scalar U(1) rather than su(2) segments, frequency asymmetry rather than Bloch
angle. **Linear pin NULL to 1.2×10⁻⁵** across a 20% stiffness range, exactly as
the algebra requires (stiffness enters both branches identically and cancels in
the difference). **Liveness check passes** — branch frequencies move by +0.109,
so the null is not vacuous. **κ SIGNAL: 0.0959 → 0.0799 → 0.0677**, a 35% swing.
[κ values RETRACTED — swapped seeding, §6o. Re-measured: −0.0214, −0.0187,
−0.0165, a 26% spread; the linear pin null holds (0.99999). The result stands.]

**Joint #4 WITHDRAWN as a law** (numbering: #1 holonomy, #2 pin null, #3 κ, #4 gradient). A stiffness gradient appeared to couple as
Δ ∝ (∇s)², C = −1337 at 2% scatter — but only for a linear ramp. For Gaussian
bumps, **max\|∇s\| falls while the shift rises**, peaking near σ ≈ 16, which a
quadratic-in-gradient law forbids. Three local functionals were tested (spreads
57%, 57%, 28%); none constant. **The adiabatic shift is provably zero** — s
enters ω₀² identically in both branches and cancels locally — so the mechanism is
non-adiabatic mode mixing, not a redshift analogue. Retained as an observation.

**σ\* is box-independent:** 8 at both N = 64 and N = 128, doubling to 16 when k
halves, σ\*·k = 4π throughout — so **σ\* = 2λ**, carrier-locked, not a finite-size
artifact. A recovery of #4 must predict that peak and the sign change at
k = π/4 without fitting.

**A process note:** the withdrawal came from *deriving* the expected law rather
than testing a fourth functional. Searching functionals until one fits is
curve-fitting on the two profiles in hand — the exp(42) failure mode in another
costume.

**The pin/κ split is structural.** Two independent knobs — transverse geometry
and base stiffness — and the pinning is protected against both while κ varies
under both. The pinning carries the falsifiable content; κ is contingent.

## 6i. Joint #5 derived; residual certified

**Joint #5: δ(Δω) = −¼·β·s²·S², derived.** Kernel IR limit K = −β·s²/2 (ratio
1.0006 across 2× in β, 16× in s²); fold gives C = K/2. Shape-independent to 0.4%
across four localised profiles including **disconnected support**. Measured by
ε-continuation, the only estimator that survived §5b.4.

**Joint #5 is q = 1 only, and two mechanisms were proposed and retracted.**
C_q(N) fails to converge for **every** q ≥ 2, identically — spread 244% at q = 2
and 243% at q = 3, both flipping sign, against 0.6% at q = 1. So the observable
only exists in one dimension; it is not about 3-D being hard.

| retracted | why |
|---|---|
| "the branch sits in a degenerate multiplet" | dense diagnosis gives **multiplicity 1**; the "2 within 1e-9" was a duplicate listing |
| "the probe gap collapses as ~1/N in 3-D" | those 10⁻⁴ gaps came from `eigs` near a shift returning near-duplicates; **dense spectra give O(10⁻²), not falling** |

**Both were built on sparse `eigs` artifacts, and the same artifact class had
already been caught once** (the multiplicity-2 duplicate). I built an explanation
on it a second time. Dense diagonalisation is authoritative for spectral
questions; a windowed solver is not.

**What survives:** C₃(N) = −0.188, +1.458, −1.429 at sides 8/12/16, every point
resolved and S-extrapolated — a measured non-limit **without** a named mechanism. [**2026-09-27: mechanism named** — every box from side 8 to 32 at q = 2, 3 equals the exact second-order kernel summed over its own grid; the kernel grows as 1/p⊥² transverse to the probe, so C is a small remainder of nearly cancelling terms growing ~L², plus sporadic near-resonances; no infinite-volume limit at q ≥ 2 (MODEL_SPEC §5b.6a). Predictions committed first (23e4206). Instrument corrections: the S³ term in the fit, the symmetry-sector reduction. Misses: the q = 2 records at sides 10, 12 not reproduced (protocol unrecorded); the S-range re-measure added after side 20 missed; the q = 2 shape prediction.] [**2026-09-27, scattering rate:** for a fixed localised bump at q ≥ 2 the frequency shift has no box-size-independent limit, even broadened (the broadened shift added after the raw one failed), while the golden-rule rate does — converged at q = 2 within 0.7% (sides 256, 512), approaching at q = 3 (−2.6% at side 96) — and carries the pin's nonreciprocity, Γ(+k) − Γ(−k) ≈ −1% of Γ at q = 2 (matching the box sums), about −1.8% at q = 3 (not yet settled). Predictions first (61dbc5d): R1–R3 held, R2 slower than predicted; R4 (fixed-bump shift converges) missed. Two bugs fixed (q = 1 continuum transverse factor and forward root; probe's own term in the box sums). MODEL_SPEC §5b.6a.] [**2026-09-27, q = 3 confirmed:** box rates meet the continuum within 0.16% at side 256, the continuum stable to five digits; Γ(+k) − Γ(−k) = −1.552, ν = −1.76%, set by the continuum. Q2 missed (extrapolated box difference −1.84); the fixed-broadening average −1.52 ± 0.1 chosen after the miss. ν not universal (∝ ~1/σ², shape-dependent); only ν → 0 at k = π/2 for wide bumps is. Census: `UNIVERSAL_RELATIONS.md`.]
The IR/dense split does not rescue it (C_IR moves 44% and carries ~2% of the
total), and additivity checks to ~1%, so that is not a method artifact either.

**Two near-misses refused on the way.** −1/16 sits 0.3% from the default-parameter
C — a parameter scan run *before* writing showed C ∝ β·s², so the agreement was an
artifact. And σ\* = 2λ / 4λ / ∝1/k were all withdrawn when ε-continuation showed
the spectral response is monotone.

**The three "confirmations" of the σ peak shared one fault.** FFT and Prony are
both phase-slope fits on a projection; the coherent block used max-overlap
selection at full ε. All three carry the same mode-purity / label-swap disease. I
called Prony an "independent estimator" — it was not. Only ε-continuation, which
follows eigenvectors stepwise from ε = 0, is free of it.

**Residual certified base-stable on q = 3:** inert at C_r = 0, B ∝ C_r² (ratios
3.83–3.88), drift ~10⁻⁷, working range C_r ≲ 0.05. The turnover above 0.1 is
fixed-T phase sampling of the residual oscillation, not saturation. ~20% box
dependence on \|B\| — do not quote a universal value.

## 6j. The cone — repaired, not retracted

§0a had flagged the cone as particle mechanics that fails to transfer to the
field model (null: 5.9554 vs 5.9555). **Wrong on two counts:** it tested spatial
circulation on a lattice when the cone is the **node's internal ℝ²** (per the D2
rung), and it ran at amplitude 1 when the platform runs at 10⁻³.

At the right object and regime: D2 turning points reproduced to three digits in
the linear limit (L conserved to 6×10⁻⁹), and r_min/r₀ = 0.5000 with L drift
3×10⁻⁴ at platform amplitude. C1's elementwise u∘u is anisotropic but that only
bites at \|u\| ≳ 0.1.

**Process note:** the fix came from reading the ladder's history (D2 first)
before testing at q = 3. The earlier failure skipped that step.

## 6k. First machine-verified result, and an error it exposed in C1

**Lean 4 / Prove2Me:** "The passivity-admissible couplings have dimension
n² = dim u(n)" — goal and milestones M1–M4 proved with no `sorry`, relying only
on Lean's three standard axioms (`#print axioms`). Statements published publicly
and launched for moderator review 2026-09-23. The proof: every admissible
coupling corresponds one-to-one with an ordinary n×n real matrix X, via its
symmetric and antisymmetric halves slotted into [[S, −K], [K, S]].

**ERROR IN C1 FORMAL PROOFS, THEOREM 6.1.** It writes the neighbour coupling
Σᵢ⟨vᵢ, W(vᵢ₊₁ − vᵢ₋₁)⟩ and states passivity forces W **skew**-symmetric. For
that expression the correct answer is **symmetric**: reindexing gives
P = Σᵢ vᵢ(W − Wᵀ)vᵢ₊₁. Verified numerically — symmetric W gives |P| ≤ 6×10⁻¹⁵,
skew gives 61.6. "Skew" is the rule for the **on-site** gyroscopic term K·v
(skew gives 2×10⁻¹⁵, symmetric gives 95). The theorem also maps skew matrices
to Hermitian ones, which is inconsistent on its own terms (skew + J-commuting is
anti-Hermitian).

**Consequence:** symmetric J-commuting matrices are **Hermitian** — iu(n), not
u(n). They match u(n) in dimension; the Lie algebra appears only after
multiplying by i. The mission title was changed from "admits exactly u(n)" to
"dimension n² = dim u(n)" *before* submission, which avoided publishing the
slip as a permanent statement. `model.py` and the mission are correct; the
document is not.

**Caveat for any future formalisation of the premise — CORRECTED.** The model's
coupling has **one matrix per link**, Wᵢvᵢ₊₁ − Wᵢ₋₁vᵢ₋₁, and for that form the
premise needs **N ≥ 3** for a sharper reason than first recorded:

- **N = 1** is vacuous: the power is zero for every W.
- **N = 2** is **false, not vacuous**: the power reduces to v₀·(D − Dᵀ)v₁ with
  D = W₀ − W₁, so two links sharing the **same non-symmetric** matrix do exactly
  zero work (verified: 0.000, against ~33 at N = 3, 4).

An earlier note here called N ≤ 2 vacuous; that is true only for a single shared
W. The general identity P = Σᵢ vᵢ·(Wᵢ − Wᵢᵀ)vᵢ₊₁ holds for every N (7×10⁻¹⁵).
Proved and submitted as Prove2Me mission 2 (goal and M1–M3 accepted, In review
2026-09-23), with the N = 2 counterexample also proved locally.

## 6l. Mission 3 — the pinned asymmetry, proved exactly

Prove2Me mission 3, "The propagation asymmetry does not depend on the on-site
stiffness": ω(q) − ω(−q) = 2βc·sin q for the upper-branch frequency, with a
milestone showing ω solves the dispersion relation and a corollary that any two
stiffnesses give the same asymmetry. Goal, M1, M2 and corollary proved with no
`sorry`; In review 2026-09-23. Scope stated in the mission: linear order and
uniform stiffness only — the nonlinear coefficient κ and non-uniform stiffness
both break the protection, as measured (§5b.2, §5b.4 of MODEL_SPEC).

**Running total: three missions, 13 theorems, all machine-verified.**

**Missions 4a and 4b (2026-09-24):** the passivity and asymmetry results extended
to a lattice with any number of axes, so they cover q = 3 directly; each reduces
to missions 2 and 3 at q = 1. 4b adds a protection that only exists above one
dimension — the asymmetry is independent of transverse wavenumbers — and its
formula was checked against the eigenvalues of an actual q = 3 lattice
(1.8×10⁻¹⁴) before drafting. The L = 2 counterexample is proved for every q ≥ 1.
All ten theorems accepted; both missions In review.

**Running total: five missions, 23 theorems, all machine-verified.**

**First publication (2026-09-24): mission 3 approved by Prove2Me moderator
Shuze Chen.**
The review cited the self-contained mathematics, M1 tying the formula to the
dispersion relation, M2 showing the radicand is even, and — explicitly — that the
description "states plainly that only the linear asymmetry on a uniform lattice is
covered." The scope limits written into the description were read as intended.

**Second publication (2026-09-24): mission 5 approved by Prove2Me moderator
Shuze Chen.** Mission 5: a Steiner triple system with at least one point
admitting a role colouring has exactly 7 points (the point count only, not that
the system is the Fano plane). The moderator verified the mathematics
independently rather than relying on the description, and noted that the
source the mission cites was not public at the time of review — so the approval
rests on the mathematics as stated in the mission, not on that source. The cited
source is the C1 Formal Proofs, `01_source/proofs/ShapeZero_C1_Formal_Proofs.pdf`,
§3: the mission draft cites its Definition 3.5 and Theorems 3.3 and 3.6. All
three were verified against the PDF by text extraction (2026-09-24): Definition
3.5 ("A role colouring of an STS(n) is an assignment, to each line, of a
bijection…"), Theorem 3.3 ("Reduction to Fano") and Theorem 3.6 ("Roles Force
Fano"). Drafting
this mission is also where the two §3 corrections were found (Theorem 3.3,
condition (a), and Theorem 3.6): `01_source/proofs/ERRATUM_Theorem_6.1.md`.

**Mission sources made public (2026-09-24).** The source fields of all 36 items
in missions 1, 2, 3, 4a, 4b and 5 were updated to cite the public C1 Formal Proofs
(`01_source/proofs/ShapeZero_C1_Formal_Proofs.pdf`) and its erratum
(`01_source/proofs/ERRATUM_Theorem_6.1.md`) at the exact section. Mission 5's
items also cite the public references from its description, as the moderator
suggested. Both files are linked from those fields and must not be moved or
renamed (top-level README).

The 36 items are definitions as well as theorems, which reconciles the count
with the 28-theorem running total:

| mission | definitions | theorems | items |
|---|---|---|---|
| 1 | 2 | 5 | 7 |
| 2 | 1 | 4 | 5 |
| 3 | 1 | 4 | 5 |
| 4a | 1 | 5 | 6 |
| 4b | 1 | 5 | 6 |
| 5 | 2 | 5 | 7 |
| *missions 1–5 (the 36 above)* | *8* | *28* | *36* |
| 6 | 1 | 7 | 8 |
| 7 | 2 | 8 | 10 |
| 8 | 0 | 5 | 5 |
| **total** | **11** | **48** | **59** |

Mission 6 (below) adds one definition (IsFano) and seven theorems; it imports
mission 5's STS and fano as references, which are not counted again.
Mission 7 (below) adds two definitions (the flow and the blocks) and eight
theorems; it imports mission 5's fano as a reference, which is not counted again.
Mission 8 adds five theorems and no definitions.

**Priority, recorded as it happened.** All five mission-5 theorems were first
solved by another solver within minutes of publication, before our proofs were
submitted. Ours were accepted as later solves. The result is machine-verified
either way; the first solves are not ours.

Mission 5 has five theorems — the goal, milestones M1 and M2, and corollaries A
and B — all accepted.

**Running total: six missions, 28 theorems, all machine-verified.**

**Mission 6 (launched 2026-09-24, in review): "Every seven-point Steiner triple
system is the Fano plane — so the role postulates force the Fano plane."** All
seven theorems — three milestones, the goal, two corollaries and the capstone —
were proved and accepted as **first solves**, submitted within two minutes of
launch. It adds 7 theorems and 1 definition (IsFano), and imports mission 5's
STS and fano as references. **Together with mission 5, C1 Theorem 3.6 ("Roles
Force Fano") is now fully machine-verified:** mission 5 proves the role
postulates force 7 points, and mission 6 that every STS(7) is the Fano plane.
The uniqueness of STS(7), which C1 §3 asserts without reference or argument, is
among what mission 6 proves (erratum, Section 3).

**Running total: seven missions, 35 theorems, all machine-verified.**

**Third publication (2026-09-24, 8:08 PM): mission 6 approved by Prove2Me
moderator Shuze Chen.** The review confirmed that the definitions
`RolesForceSeven.STS`, `RoleColouring` and `fano` are mission 5's published ones,
unchanged, and match C1 Definitions 3.1 and 3.5; that `IsFano` is the standard
notion of isomorphism to the Fano plane; and that the goal is the classical
uniqueness of STS(7) that C1 Theorem 3.3 cites. The moderator independently
checked that both completions, A and B, cover the twelve cross pairs exactly
once, confirmed the corollaries and the capstone — including that the capstone
keeps 0 < n, as the erratum requires — and made no changes.

**Approvals of missions 1, 2, 4a and 4b (2026-09-24), all by Prove2Me moderator
Shuze Chen.** Recorded from the platform's review records; times are UTC. By
those timestamps mission 1 (04:07) and mission 2 (04:40:29) were approved before
mission 3 (04:40:30), so the "First / Second / Third publication" labels above
give the order in which approvals were recorded here, not the order in which
they were granted.

- **Mission 1 (04:07 UTC).** The review read the admissible class as the
  intersection of the symmetric matrices with those commuting with J, both kernels
  of linear maps, and the goal as the standard fact that this is the real form of
  the n × n Hermitian matrices, of dimension n². It confirmed that M1–M4 (J² = −1,
  the block form of commuting with J, the symmetry condition, and the dimension
  count in ℕ with exact floor division) are the description's milestones, that the
  n = 0 case is included honestly, and that the description separates the linear
  algebra from the unverified physical premise — "the right thing to do."
- **Mission 2 (04:40 UTC).** The review followed the argument through: the power
  is defined with wrap-around indices, M1 follows by reindexing the incoming term,
  symmetric links give zero power on every ring, and for at least three sites a
  velocity on two neighbouring sites isolates one link, giving the converse. It
  noted that the description correctly explains why three sites are necessary and
  separates what is proved from the premise about the complex structure.
- **Mission 4a (05:02 UTC).** Read as the lattice form of the released ring
  result, with one matrix per site and axis on a periodic cubic lattice of any
  dimension. The review confirmed the power identity, both directions of the goal
  and the reindexing lemma, agreed that L ≥ 3 is necessary for the reason given
  (at L = 2 the forward and backward neighbours coincide), and noted that the
  description is explicit that commuting with the complex structure is not
  derived.
- **Mission 4b (05:02 UTC).** Read as the q-dimensional version of the released
  pinned-asymmetry mission: reversing axis 0 leaves the radicand unchanged, so the
  square roots cancel and the asymmetry is 2βc·sin k₀ for all real parameters,
  including where `Real.sqrt` returns 0. The review noted that the branch-frequency
  milestone carries the non-negativity hypothesis it needs and that both
  corollaries in the title follow from the goal.

With these, **all seven missions before mission 7 are approved and published.**

**Mission 7 (launched 2026-09-27, 05:27 UTC, in review): "The spectrum of the
octonionic two-generator flow."** For a = e₁ and b = c e₁ + s e₂ with c² + s² = 1,
the characteristic polynomial of M = R_a + L_b on the octonions is
X²(X² + 4)(X² + (2 − 2c))², so the frequencies are 0, 2 and 2 sin(θ/2). The
mission is motivated by the D8 flow (MODEL_SPEC §1b) and makes no claim about how
the model uses it. All eight theorems — three milestones (the block-diagonal form
in the basis (e₀, e₁, e₂, e₄ | e₃, e₅, e₆, e₇) and the two blocks' characteristic
polynomials), the goal, three further results (the norm is multiplicative, so the
table is the octonions; the flow matrix is antisymmetric; an annihilating
polynomial) and the eigenvalue corollary — were proved and accepted as **first
solves**, submitted within six seconds of launch. It adds 8 theorems and 2
definitions (the flow and the blocks), and imports mission 5's fano as a
reference, which is not counted again.

**Running total: eight missions, 43 theorems, all machine-verified.**

**Mission 8 (launched 2026-09-27, 06:36 UTC, in review): "Every quadratic-force
oscillator is the same oscillator in different units."** For a ≠ 0 and real roots
r₁ ≠ r₂, one fixed shift and scaling of the value and one fixed rescaling of time —
chosen before any solution is considered — turn x″ = −a(x − r₁)(x − r₂) into
z″ = −(z² − 1), for every twice continuously differentiable solution on ℝ, in both
directions. The golden-ratio well x″ = −(x² − x − 1) is the explicit instance
(m = ½, d = √5/2, ω = √(√5/2)): its φ is a coordinate choice. The mission is
motivated by the scaling analysis (MODEL_SPEC §1b) and makes no claim about how any
model uses it. All five theorems — three milestones (the force in shifted, scaled
form; the choice of the sign of d; the chain rule for the rescaling), the goal and
the golden-ratio corollary — were proved and accepted as **first solves**, submitted
within four seconds of launch. It adds 5 theorems and no definitions.

**Running total: nine missions, 48 theorems, all machine-verified.**

**Approvals of missions 7 and 8 (2026-09-27), both by Prove2Me moderator Shuze
Chen.** Recorded from the platform's review records; times are UTC.

- **Mission 8 (14:21 UTC).** The moderator verified all five items independently:
  the shifted, scaled form of the force (M1), the sign of d that makes a·d > 0
  (M2), the chain rule z″(τ) = x″(τ/ω)/(ω²d) (M3), the goal in both directions
  with ω² = ad (the converse by τ = ωt), and the golden-ratio corollary with
  m = ½, d = √5/2, ω = (√5/2)^½. The review confirmed that m, d and ω are
  correctly chosen before the solution x. It noted, with no action required, that
  the type is Textbook while the sources are Wikipedia pages and a motivational
  repository, and that the mathematics is self-contained and does not depend on
  that repository. No changes made.
- **Mission 7 (14:21 UTC).** Read as pure linear algebra about an explicitly
  defined octonion table, built from the published Fano plane (mission 5's `fano`,
  unchanged) with the stated cyclic orientation; the review noted that the
  eight-square identity among the proved items certifies the table is a
  composition algebra, hence the octonions. It confirmed the flow and block
  definitions against their descriptions, and that the goal, the block-diagonal
  milestones, antisymmetry, the annihilating polynomial and the eigenvalue
  multiset are consistent with each other and with a direct computation of the
  8×8 matrix, and that the description limits the claim to the canonical pair and
  one Fano orientation. It noted, with no action required, that **the type is
  Textbook while the references are Wikipedia and a motivational repository.** No
  changes made.

With these, **all nine missions are approved and published.** Mission 8's M3
milestone text, damaged at upload (primes and τ lost), was corrected on the live
mission after approval; its goal and M3 titles had been corrected before.

## 6m. J-compatibility — the one premise, classified CHOSEN

Hypothesis tested (Claude, this session): J-compatibility follows from requiring
the coupling to preserve the D2 isotropy, via minimality. **Half right.** The
J-rotations are the cone's phase, and "commutes with J" is exactly "conserves
total phase charge." **But it fails at three points:** minimality favours W = aI
(dimension 1), not n²; "preserve the ladder's symmetry" is ambiguous at n ≥ 2
(O(2n) or U(n) give dimension 1; only the single U(1) generated by J gives n²,
and that U(1) is selected by the gyroscopic term, not by D2); and D2's symmetry
is per node, whereas any nonzero coupling can only conserve a global phase.

Counts (numerically verified): symmetric W commuting with nothing / J / U(n) /
O(2n) have dimension 3, 1, 1, 1 at n = 1; 10, 4, 1, 1 at n = 2; 21, 9, 1, 1 at
n = 3.

**Status: CHOSEN** — the principle "the coupling conserves total phase charge."
Physically natural (it is the standard global-symmetry step of gauge theory) and
it extends conservativity from energy to phase, but it is new content.

**Open, testable:** a rotating-wave derivation. Averaging a general symmetric W
over one internal phase cycle leaves exactly (W − JWJ)/2. If the model's
dynamics suppress the n(n+1) extra directions by ~g/ω, J-compatibility is
derived approximately rather than chosen.

**Also corrected:** MODEL_SPEC §3 no longer says passivity alone gives u(n) or
u(4); the erratum now covers C1 Theorem 2.10.

**Then partly derived.** The rotating-wave route failed as framed (the ratio at
the model's k₀ = π/2 levels off at ~0.08, not ∝ g/ω), but the experiment found
the real mechanism: suppression happens when the **opposite-chirality channel is
closed** at the packet frequency. A dispersion calculation then predicted the
model's own parameters close it for k₀ < 1.45 and open it above; the prediction
was stated before rerunning at π/4 and 3π/4 and **held on both sides**. The gates'
k₀ = π/2 sits just past the threshold, which is why the first test saw no
suppression. Status upgraded to **derived at long wavelength, chosen at short**.
[Superseded 2026-09-25 — §6p.]

## 6n. q = 3 readout check — a guard that was the error

`run_until_exit()`, written this session specifically to prevent readout errors,
certifies exit by centroid position and **fires with 98% of the packet still in
the segment windows** at q = 3. Every q = 3 gate number in §4d was read that way.

Under a clearing readout (< 10⁻⁶ in every window, 320×12×12 full slab):
**the Abelian floor is exactly 0** for u(2) and u(3) — the "~1.4° kinematic" row
and gate 8's 0.39° were both the packet read mid-exit, not unequal group
velocities. **The centroid readout's apparently excellent agreement (u(3) split
error 0.06°) was a coincidence of mid-exit timing** — a near-miss agreement from
a faulty instrument, the pattern this ledger exists to catch. **The real split
error is 4.4–5.1°**, and a single segment misses by 2.70°: intrinsic to the
single-wavenumber prediction.

**Provenance gap:** the original q = 3 runs were interactive and unsaved, so
§4d's numbers cannot be reproduced; the rerun rebuilt the protocol and gets a
u(2) split of ~106° where §4d quoted ~30°. Old-vs-new comparisons are on
identical runs, so the conclusions hold; the archived absolute values do not.

**Lesson:** configurations for headline numbers must be saved as scripts, not
run interactively.

**Then closed.** Averaging the prediction over the packet's wavenumber content
(prediction stated before running) brings the q = 3 errors from 2.7–5.1° to
0.04–0.17°: u(2) split 105.89° measured vs 105.85° predicted, u(3) 60.54° vs
60.71°. **Retracted:** the claim that the ~4–5° was irreducible because "a pure
product carries no spatial information." The product works mode by mode; the
single-carrier approximation was the error. The q = 3 gauge sector is
quantitatively verified to ~0.1°, matching q = 1.

**Saved.** All scripts and results are committed to the public repository
(commit `0badafb`, `shape_zero_tests/`), with both model versions pinned by
SHA-256 and reproduction verified from the repository alone. Four printed-only
checks remain regenerable by rerunning their scripts; the q = 3 old-vs-new table
is now a saved file.

**Made permanent.** `q3_gate.py` (commit `ed32937`) passes at 0.10–0.18° with the
averaged prediction and fails at 2.4–5.1° with the single-wavenumber one, on the
same runs. **Its own no-wrap guard had a bug** — it ignored the packet's width on
the backward side and accepted a 240-site lattice that a direct run showed
failing (a stray wave re-entered the second segment at t ≈ 350). Fixed in commit
`e410714`. Another instance of the day's pattern — a guard is only trustworthy
once tested against a case known to be bad.

Commit fcbca27's message cites PROVENANCE §6f; the record of the e410714 fix is here, in §6n.

## 6o. κ = 0.0799 retracted; P-1 decay window not supported (2026-09-24)

**How it was found.** Investigating why `phi_gauge_decaymap.py` predicts the P-1
window moving down while its measured map moves up, the sign of the amplitude
term was checked against MODEL_SPEC §5. The script's second-order PT gives the
asymmetry correction as +0.0349 βA², i.e. κ = −0.0175; §5 quoted +0.0799.

**κ — what was wrong.** `pinned_asymmetry_reference.py` has gyro term
βc(v[n−1] − v[n+1]), opposite in sign to the platform scripts. In its lattice +k
is the **upper** root (B + d)/2; the code seeded "+" with (−B + d)/2 and "−" with
(B + d)/2 — each direction with the other's root. Its measured Δω is therefore
+0.1007 at β = 0.05, A = 0.30, and its own main block (d0 = −0.1 hard-coded) could
not have printed 0.0799; the quoted value is (|Δ/Δ₀| − 1)/A². The O(β) velocity
mismatch seeds a counter-rotating admixture read in the same FFT bin, whose
frequency pulling biased κ — the mechanism `phi_gauge_delta.py` Part 2 records
for v5.2. Signature in hindsight: the phase residual grew in proportion to β
(0.009 → 0.076 over the β-sweep); after the fix it is flat at 0.0054–0.0057.

| run, `pinned_asymmetry_reference.py` | old (swapped) | new (own root) |
|---|---|---|
| amplitude sweep, β = 0.05, A = 0.10 / 0.20 / 0.30 / 0.40 | +0.0773 / +0.0783 / +0.0799 / +0.0821 | −0.0176 / −0.0179 / −0.0187 / −0.0200 |
| β-sweep, A = 0.30, β = 0.02 / 0.05 / 0.10 / 0.20: \|Δ/Δ₀\| | 1.007227 / 1.007190 / 1.007262 / 1.007051 | 0.998339 / 0.998316 / 0.998390 / 0.998316 |
| β-sweep κ | +0.0798 ± 0.00089 | **−0.0184 ± 0.00033** |
| linear, A = 0.02, β = 0.05: \|Δω\| − 2cβ sin k | +3.1×10⁻⁶ | −7×10⁻⁷ |

Corrected κ = −0.0187 at β = 0.05, A = 0.30 was confirmed independently with
separate code. [That is the plain-cosine-launch value; the exact travelling wave
gives −0.01775 at A = 0.30 — "κ to fourth order, and the launch", below.] `model.py` gate 6 also took abs() of the drift, so it could not
report a negative κ; it is now signed. A search for the same swap (a direction
seeded with the other direction's root) found no other instance:
`phi_gauge_delta.py`, `phi_gauge_decaymap.py` and `s2_universality.py` use the
platform sign and seed with w_lin(direction·K), which is correct.
`phi_gauge_nonlinear.py` (and so `pinned_asymmetry_headline.py`,
`phi_gauge_closure.py`) seeds both directions at the β = 0 frequency — an O(β)
mismatch but not a swap; not changed here, and its superseded 0.0305 carries
that bias as well as the estimator bias. [Since fixed the same day — see
"`phi_gauge_nonlinear.py` re-seeded" below.] The two frozen `model.py` snapshots in
`shape_zero_tests/model_versions/` are left as recorded.

**Unaffected:** the linear pinned asymmetry Δω = −2cβ sin k and the Lean missions
(Prove2Me 2, 3, 4a, 4b), all linear-order. The β-collapse survives the fix.
**Unverified pending re-measurement:** the κ(w, side) investigation (§5, §6e),
measured with the swapped seeding; no script for it is in this repository.
[Since re-measured for w = 2 — see "κ(w = 2, side) re-measured" below; now
**CLOSED**. Other widths remain unverified.] [w = 3 since re-measured by the
width scan and CLOSED; the old w = 3 value and geometry table superseded.]

**κ versus stiffness re-measured (same day).** `shape_zero_tests/joint3_kappa_stiffness.py`,
seeding each direction at its own root, gives κ = −0.0214, −0.0187, −0.0165 at
stiffness 0.90, 1.00, 1.10 (26% spread; retracted: 0.0959, 0.0799, 0.0677, 35%)
with the linear ratio 0.999992 / 0.999993 / 0.999994. Its unit-stiffness A = 0.30
ratio, 0.998316, equals the fixed reference β-sweep value. MODEL_SPEC §5b.2
Joint #3 and §5b.3 carry the corrected values; the qualitative result — the linear
pin is protected against stiffness, κ is not — stands.

**`phi_gauge_nonlinear.py` re-seeded (same day).** Each direction now starts at
its own linear root, `w_lin(direction·K, β)`. That script uses the platform gyro
sign, so +k is the **lower** root there — the reverse of the reference; a fixed
"+k upper" rule would have re-created the swap (MODEL_SPEC §5, sign-convention
table). Counter-propagating admixture at A = 0.001, β = 0.05: 1.25×10⁻² with the
β = 0 seed, 1.5×10⁻³ with the own root (the finite-record floor), 2.4×10⁻² with
the other direction's root. Hypothesis beforehand: linear results move < 10⁻⁵,
nonlinear ones may move. Both held.

| output | old (β = 0 seed) — RETRACTED | new (own root) |
|---|---|---|
| `phi_gauge_nonlinear.py`, β = 0 rows and β = 0.05, A = 0.001 row | 2.00878 / 2.10878 / −0.10000 | unchanged to 5 decimals |
| same, β = 0.05, Δω at A = 0.1 / 0.2 / 0.3 / 0.4 | −0.10003 / −0.10012 / −0.10028 / −0.10050 | −0.09998 / −0.09993 / −0.09983 / −0.09968 |
| same, ω(+k) / ω(−k) at A = 0.4 | 1.99237 / 2.09287 | 1.99278 / 2.09246 (centre 2.04262 unchanged) |
| residual/A², β = 0.05, A = 0.1–0.4 (PINNED_ASYMMETRY_TEST §3b) | −0.002978 … −0.003109 | +0.001757 … +0.001996 |
| coeff/β at β = 0.02 / 0.05 / 0.10 / 0.20 (§3b) | −0.06146 / −0.06091 / −0.06302 / −0.05891 | +0.03670 / +0.03707 / +0.03510 / +0.03721 |
| `phi_gauge_closure.py` fit | δ = −0.0598·β, max residual 1.28×10⁻⁴ (1.4%) | **δ = +0.0357·β**, 8.35×10⁻⁵ (1.5%) |
| closure δ(0.05) (its docstring) | −0.0031 (printed −0.00303) | +0.00179 |
| closure parity sum | −3.7×10⁻¹⁴ | −2.0×10⁻¹⁴ |
| `pinned_asymmetry_headline.py` drift/A², A = 0.1 / 0.2 / 0.3 / 0.4 | 0.0662 / 0.0471 / 0.0307 / 0.0311 | +0.0180 / −0.0029 / −0.0203 / −0.0205 |
| headline coefficient | 0.044 ± 0.015 (mean over all A) | **−0.0205** (fit over A ≥ 0.3) |

The closure fit now agrees with second-order PT (+0.0349·β) to 2%, and
κ = −δ/(2c β sin k) = −0.0179 agrees with the reference β-sweep (−0.0184 ± 0.00033).
The sign of the platform-script correction was an artifact of the seed.

`pinned_asymmetry_headline.py` also changed how it fits. Its T = 300 readout does
not resolve the drift at A ≤ 0.2: halving the record moves the reading by as much
as the drift (it prints this check per amplitude), and averaging those points gave
−0.006 ± 0.016 even after the re-seed. It now fits only A ≥ 0.3, where the drift
exceeds twice the record-length check. It had been printing 0.044, not the 0.0305
AUDIT.md attributed to it; that claim is corrected. `phi_gauge_decaymap.py` saves
its map next to itself instead of to `/home/claude`, and reproduces
`shape_zero_tests/p1/t0.txt`.

**κ(w = 2, side) re-measured (same day) — measured and open [now CLOSED, below].** `shape_zero_tests/kappa_readout_test.py` (β = 0.05, A = 0.30, q = 3, transverse
width w = 2, periodic BC, T = 300, uniform transverse readout). Its gyro term is
the reference convention, but it had seeded +k with the lower root — the §6o
swap — and one carrier frequency for every transverse component. It now builds
the initial velocity in Fourier space, each wavevector at its own branch
frequency (counter-propagating content 10⁻¹⁶; one carrier at the right root
still leaves 1.8–2.2%, the swap 4.0%). Outputs: `kappa_readout_test_output.txt`
(fixed) and `kappa_readout_test_swapped.txt` (`--swapped-seed`, the original run).

| side | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|
| transverse fill fraction | 0.194 | 0.087 | 0.049 | 0.022 | 0.012 |
| **κ, own-branch seed** | **−0.00447** | **−0.00289** | **−0.00204** | **−0.00115** | **−0.00047** |
| κ / κ(plane wave, −0.01869) | 0.239 | 0.155 | 0.109 | 0.062 | 0.025 |
| that ratio / fill fraction | 1.23 | 1.77 | 2.22 | 2.82 | 2.05 |
| κ, swapped seed, re-run — RETRACTED | +0.01772 | +0.01128 | +0.00801 | +0.00457 | +0.00185 |
| κ, swapped seed, as quoted in the script's docstring — RETRACTED | 0.0175 | 0.0113 | 0.0082 | **0.0027** (does not reproduce) | 0.0018 |

- **Plane-wave control: κ = −0.01869** (linear ratio 0.999993) at every side and
  readout — the **fourth independent confirmation** of the corrected value, after
  the fixed `pinned_asymmetry_reference.py`, the separate-code check, and
  `joint3_kappa_stiffness.py`. (Swapped seed: +0.07994, the retracted value.) It
  cannot test the readouts: a transverse-uniform wave is the 1D problem at every
  side.
- **Linear pinning holds** at 0.999997–1.000000 for every side and readout.
- **κ still has no side-independent limit.** It falls tenfold from side 8 to 32
  and steepens at the end (≈ side⁻³ from 24 to 32) [within error — below]. **No κ(w) is published.**
- **Mechanism unresolved** [since CLOSED — a fixed dilution with factor F = 2 − s, below]. It is **not seeding**: new/old is −0.25 at every side
  to 1%, so the fix changed κ's sign and scale but not its side-dependence. It
  is **not readout**: the uniform readout is clean (phase residual 0.003–0.011);
  the weighted and centre readouts are invalid as frequency readouts (residual
  0.5–3.5 rad) and show the same trend. It is **not proportional to fill
  fraction** — predicted before the run (transverse spreading dilutes the
  amplitude driving the shift) and **failed**: |κ|/(|κ_pw|·fill) runs 1.23 →
  2.82, not constant.
- **The original docstring's 0.0027 at side 24 does not reproduce**: the
  original script, re-run as supplied, gives +0.00457. The other four sides
  agree with it to ~2%.

Status: κ(w = 2, side) was **measured and open**; it is now **CLOSED** — below. The other transverse widths
(w = 3, the geometry table) were measured with `pinned_asymmetry_reference.py`'s
single-carrier seed and remain **unverified**. [Since SUPERSEDED by the width
scan — "κ across beam widths" below.]

**κ(w = 2, side) — CLOSED (2026-09-24).** Three GPU scans (Google Colab, Tesla
T4, PyTorch float64, fixed-step RK4 dt = 0.01; physics, Fourier-space seed and
uniform readout identical to `kappa_readout_test.py`), each with its output in
`shape_zero_tests/`: `kappa_side_gpu.py`, `kappa_boxscan_gpu.py`,
`kappa_extended_gpu.py` (`*_colab_output.txt`). All passed every validation
check; `kappa_extended_gpu.py` reproduces the table above exactly at every side
and extends it to L = 80. Re-measured here on CPU with the saved
`kappa_extended_gpu.py` (NumPy backend) at L = 20, 24, 28, 32: every κ, error bar,
[0, 150] value and energy drift identical to the Colab output.

| L | fill | κ ± err | F = κ/(κ_pw·fill) ± err | model 2 − s |
|---|---|---|---|---|
| 8 | 0.19387 | −0.00447 ± 0.00011 | 1.23 ± 0.03 | 1.35 |
| 12 | 0.08726 | −0.00289 ± 0.00014 | 1.77 ± 0.08 | 1.66 |
| 16 | 0.04909 | −0.00204 ± 0.00021 | 2.22 ± 0.23 | 1.80 |
| 20 | 0.03142 | −0.00147 ± 0.00030 | 2.50 ± 0.52 | 1.87 |
| 24 | 0.02182 | −0.00115 ± 0.00036 | 2.81 ± 0.89 | 1.91 |
| 28 | 0.01603 | −0.00075 ± 0.00034 | 2.49 ± 1.13 | 1.94 |
| 32 | 0.01227 | −0.00047 ± 0.00015 | 2.03 ± 0.63 | 1.95 |
| 36 | 0.00970 | −0.00040 ± 0.00016 | 2.22 ± 0.86 | 1.96 |
| 40 | 0.00785 | −0.00033 ± 0.00017 | 2.26 ± 1.16 | 1.97 |
| 48 | 0.00545 | −0.00025 ± 0.00019 | 2.43 ± 1.83 | 1.98 |
| 64 | 0.00307 | −0.00018 ± 0.00021 | 3.22 ± 3.64 | 1.99 |
| 80 | 0.00196 | −0.00017 ± 0.00022 | 4.59 ± 5.91 | 1.99 |

(κ over [0, 300]; the error bar is the larger of the weighted-vs-unweighted
phase-fit difference and the fit's standard error. s = share of the beam's power
in its box-wide transverse component.)

1. **The box-size dependence is static in origin.** It is present from t = 0 —
   κ(L = 16) over [0, 150] and over [0, 300] are both −0.00204 — and it is a clean
   A² coefficient (−0.00201 / −0.00202 / −0.00204 at A = 0.10 / 0.20 / 0.30, flat
   to 1%). **The prediction of a dynamic origin failed.** A slow secondary energy
   transfer into the measured wave is also present, riding on top and not the
   cause: its amplitude grows up to 11% (L = 16, T = 1200) and κ drifts ~10% over
   long runs (−0.00204 at T = 300 → −0.00184 at T = 1200), while the plane-wave
   control stays put (−0.01869 early, −0.01874 late). `kappa_side_gpu.py`.
2. **κ_box = κ_pw × fill × F**, with F rising from 1.23 ± 0.03 at L = 8 toward
   about 2. The cross-versus-self model **F = 2 − s** (the box-wide component is
   shifted by itself with weight 1 and by the beam's sideways components with
   weight 2; nothing fitted) is consistent within error — within two error bars,
   largest 1.8σ at L = 16 — at every L ≥ 12, though all eleven of those points
   lie above it. It is **9% high at L = 8** (1.35 against 1.23 ± 0.03). Deriving
   the exact cross factor for this lattice is the one refinement left. [Done:
   derived below — "The cross-modulation factor F, derived".]
   **What failed earlier still stands as failed:** dilution alone (F = 1, κ ∝
   fill — the measured F is 1.2–2.8) and dilution by transverse spreading during
   the run (the origin is static; and, as `kappa_side_gpu.py` notes, spreading
   alone cannot change the box average, since total energy is conserved). **What fits is a fixed dilution with factor
   F = 2 − s.**
3. **κ goes to zero as the box grows, keeping its sign.** Every measured value is
   negative. From L = 64 it cannot be distinguished from zero by this method
   (−0.00018 ± 0.00021 at 64, −0.00017 ± 0.00022 at 80); nothing suggests a sign
   change.
4. **No oscillation in F is resolved.** Every departure from its neighbours is
   within its error bar — e.g. +13% ± 32% at L = 24, −14% ± 31% at L = 32. The
   "oscillation" and "does not settle" readings of `kappa_boxscan_gpu.py`, which
   has no error bars, are withdrawn; so is the steepening noted above (≈ side⁻³
   from 24 to 32), which is inside the error bars.
5. **Only the plane-wave κ = −0.0187 is a real coefficient.** [−0.0187 is the
   plain-cosine-launch value at A = 0.3; the exact travelling wave gives −0.01775
   there, and −0.017480 at small amplitude — "κ to fourth order", below.] A localised beam's
   box-averaged κ has no box-independent value. **A localised-beam κ quoted
   without a box size is not a property of the beam.** The w = 3 value and the
   geometry table remain **unverified**; by this result, even re-measured they
   would describe a beam in a particular box. [Both since SUPERSEDED by the width
   scan below; the w = 3 item is CLOSED.]

*Provenance of the outputs:* the three `_colab_output.txt` files are annotated
transcripts, not raw output; the raw outputs are in the matching
`*_colab_raw.txt` files. Each opens with a note; the verdicts printed by the
first versions of `kappa_side_gpu.py` ("DYNAMIC") and `kappa_boxscan_gpu.py`
(Q1 "NO BUMP", Q2 "DOES NOT SETTLE") were wrong and were corrected afterwards,
and the scripts saved here carry the corrected reading code — re-running them
prints different verdict text over the same tables. The extended output's
validation and Q2 lines are condensed from the per-size lines the script
prints. The tables are the result.

**κ across beam widths — w = 3 CLOSED (2026-09-24).** `kappa_widthscan_gpu.py`
(Colab, Tesla T4; raw `kappa_widthscan_gpu_colab_raw.txt`, reading
`kappa_widthscan_gpu_colab_output.txt`) measures F in four groups of matched
proportions w/L, since a Gaussian beam's fill and s depend on w/L alone.
`kappa_resolution_test.py` (NumPy on CPU; `kappa_resolution_test_raw.txt`) holds
w/L = 1/4 and varies w from 1 to 6; it reproduced the Colab values for w = 2, 3
and 4 exactly. Physics, seed, readout and error bar as `kappa_extended_gpu.py`.

| w/L | w = 1 | w = 1.5 | w = 2 | w = 3 | w = 4 | w = 5 | w = 6 | 2 − s |
|---|---|---|---|---|---|---|---|---|
| 1/4 | 1.15 ± 0.01 | — | 1.23 ± 0.03 | 1.32 ± 0.04 | 1.33 ± 0.07 | 1.29 ± 0.10 | 1.34 ± 0.16 | 1.34–1.38 |
| 1/8 | — | 2.01 ± 0.12 | 2.22 ± 0.23 | 2.38 ± 0.65 | 1.61 ± 0.53 | — | — | 1.80 |
| 1/12 | — | — | 2.81 ± 0.89 | 1.99 ± 0.83 | 2.78 ± 1.66 | — | — | 1.91 |
| 1/16 | — | 2.86 ± 0.86 | 2.03 ± 0.63 | 2.60 ± 1.85 | 4.82 ± 3.09 | — | — | 1.95 |

(F = κ/(κ_pw·fill). The w = 1, 5, 6 entries are from the resolution test.)

1. **The box-size mechanism is general, not tuned to w = 2.** At matched w/L, F
   agrees across beam widths 1.5 to 4 within two combined error bars in every
   group (largest differences 1.8, 1.1, 0.7, 0.9). The test is sharp only at
   w/L = 1/4 (error bars ±0.03–0.07), partly sharp at 1/8, and **not a real test
   at 1/12 and 1/16**, where error bars reach ±3 — agreement there means only
   "not resolved".
2. **The 9% gap between F and 2 − s at w = 2, L = 8 is a narrow-beam lattice
   effect, established at w/L = 1/4:** the gap is −16.5% at w = 1 (18.6 of its
   error bars) and −8.8% at w = 2 (4.0), and within error for w = 3 to 6 (−2.2%,
   −1.4%, −3.7%, −0.1%). Holding w/L fixed holds the beam's geometry fixed, so the
   gap tracks the beam's width itself. The reading: a narrow beam carries sideways
   ripples on the scale of single lattice sites, where lattice waves differ from
   smooth space, and the model assumes smooth. It is **not** coarse sampling of
   the beam's shape — fill and s are computed on the actual grid. The prediction
   (the gap grows as the beam narrows and vanishes for wide beams) was stated
   before running and **held**. [**CORRECTED 2026-09-24:** at A = 0.30 the gap
   is **not a pure lattice effect**. It is partly the derived lattice kernel and
   partly fourth order in amplitude: from A = 0.10 to 0.30 the plane-wave κ grows
   6.5% while the narrow beam's barely changes, and at A = 0.10 the derived kernel
   accounts for the whole gap (w = 1: 1.221 ± 0.018 against 1.225; w = 2: 1.312 ±
   0.031 against 1.318). The prediction's result stands; its reading is corrected —
   see "The cross-modulation factor F, derived" below.] [**CORRECTED 2026-09-25:** the
   plane-wave growth that lowers F at A = 0.30 is **mostly a launch effect**, not
   fourth-order physics, acting through the plane-wave normalisation. With
   orbit-consistent (second-order) launches F at A = 0.30 is 1.201 (w = 1) and
   1.281 (w = 2), against 1.154 and 1.234 from plain cosines and 1.225 and 1.318
   derived at second order: the launch accounts for 66% and 56% of the gap, and the
   rest matches the plane wave's true fourth-order and velocity terms — "κ to fourth
   order, and the launch", below.]
3. **Unresolved:** whether F exceeds 2 − s at smaller w/L (10 of 14 width-scan
   points lie above it). The error bars there are too large to say. [**Since
   resolved:** it does, and the phase-coherent off-diagonal terms are why —
   derived below.]
4. **w = 3 κ, correctly seeded:** −0.00478 ± 0.00013 at L = 12, −0.00218 ± 0.00059
   at L = 24, −0.00081 ± 0.00034 at L = 36, −0.00060 ± 0.00043 at L = 48. These
   **supersede** the old w = 3 value (0.0311) and the old geometry table (1D 0.0799,
   w = 2 0.0168, w = 3 0.0311; swapped seeding, single carrier), which stay
   visible where they were quoted. By result 5 above, each is a beam in a
   particular box. **The w = 3 item is CLOSED.**

**The cross-modulation factor F, derived (2026-09-24).** `kappa_cross_pt.py`
extends the second-order perturbation theory behind the closure result
(δ = +0.0349β; the script reproduces the plane-wave κ as −0.01748 against
−0.01745) to the **cross kernel** R(q⊥) = K(q⊥)/K(0) on the lattice: the
direction-odd shift of the box-wide component caused by one sideways component
q⊥, per unit of that component's amplitude², in units of the self term. It keeps
the intermediate sum mode (2K, q⊥), the difference mode (0, −q⊥) and the DC mode,
each at its own lattice frequency. Nothing is fitted.

- **R → 2 as q⊥ → 0**, recovering the smooth model's cross-versus-self factor;
  on the lattice it falls to 1.39 at q⊥ = (π, 0) and 1.12 at (π, π).
- **The direction-odd part comes only from the sum mode.** The difference mode
  (kx = 0, frequency Ω₀ − Ω_q, the same in both directions), the DC mode and the
  frequency denominator are all even in direction; the odd part is carried by the
  sum mode at (π, q⊥), whose detuning grows with q⊥. That is why a narrow beam's
  sideways components cross-modulate less.
- **Checked directly** (`kappa_cross_kernel.py`, two-wave runs: a probe at (K, 0)
  plus one pump at (K, q⊥), 16 values of q⊥): at pump amplitude 0.10 the measured
  R matches the derived kernel within about one error bar at 15 of 16 points
  (1.389 ± 0.012 against 1.391 at (π, 0); 1.116 ± 0.011 against 1.118 at (π, π)),
  2.8σ at the smallest q⊥. At 0.30 it sits 3–4% below at large q⊥ — beyond second
  order.

Two predictions for F were recorded before comparison
(`kappa_cross_pt_output.txt`): **P3a** sums the kernel over each beam's grid
components (the diagonal terms only); **P3b** also keeps the **phase-coherent
off-diagonal terms** — three components such as (a, 0), (0, b) and (a, b) that
stay in step on the lattice, because the lattice dispersion is a sum over axes —
read out over the experiment's [0, 300] window, with linear detunings.
`kappa_cross_compare.py`, against every measured F (sharp = error bar ≤ 0.25,
match = within two error bars):

| | sharp points matched |
|---|---|
| 2 − s (smooth model) | 7 of 9 |
| P3a, diagonal kernel sum | 4 of 9 |
| **P3b, all triads** | **7 of 9** — every point except w = 1, L = 4 (1.225 against 1.15 ± 0.01) and w = 2, L = 8 (1.318 against 1.23 ± 0.03), both at A = 0.30 |

**The rise of F above 2 − s at small w/L comes from the phase-coherent
off-diagonal terms** (item 3 above): P3a stays below 2 − s there and misses the
sharp w/L = 1/8 and L = 12 points; P3b rises above it and lies within 1.1 error
bars of every non-sharp point.

**The two narrow-beam misses are fourth order in amplitude** (`kappa_cross_amplitude.py`).
Re-measured at A = 0.10 they give 1.221 ± 0.018 (w = 1, L = 4; derived 1.225)
and 1.312 ± 0.031 (w = 2, L = 8; derived 1.318). From A = 0.10 to 0.30 the
plane-wave κ grows 6.5% (−0.01755 → −0.01869) while the narrow beam's κ barely
changes (−0.004121 → −0.004147), so F, which divides by the plane-wave κ, falls.
[**CORRECTED 2026-09-25:** that plane-wave growth is mostly the plain-cosine launch,
not fourth-order physics — the exact travelling wave grows 1.5% from A → 0 to 0.30,
not 6.9% — see "κ to fourth order, and the launch", below.]

**Out-of-sample test** (`kappa_cross_oos.py`). Three never-measured beams, chosen
where P3a and P3b differ most in small boxes, measured at A = 0.10; both
predictions recorded and committed before the run
(`kappa_cross_oos_predictions.txt`, commit `3b19bf7` on branch
`claude/p1-resonance-window-disagreement-o3m1zm`). Validation passed, including
an 8 × 4 × 4 box reproducing the cubic L = 4 value (x length does not matter).

| beam | measured F | P3a | P3b |
|---|---|---|---|
| w = 0.75, 8 × 6 × 6 | 1.421 ± 0.111 | 1.536 (+1.0σ) | **1.425 (0.0σ)** |
| w = 1.25, 8 × 10 × 10 | 1.988 ± 0.123 | 1.676 (−2.6σ) | **1.994 (+0.1σ)** |
| w = 1.0, 12 × 12 × 12 | 2.127 ± 0.175 | 1.732 (−2.3σ) | **2.131 (0.0σ)** |

P3b lands on all three, including the one where it predicts **below** P3a. The
discrimination is weaker than planned: the error bars at A = 0.10 came out
0.11–0.18, not the 0.02–0.12 expected, so no configuration separates the two
predictions by the four error bars set in advance; P3a is excluded at 2.6σ and
2.3σ, and the first beam does not discriminate (1.0σ). The formal four-error-bar
criterion was **not met**. But P3b's three predictions land within **0.006** of
the measured F while the error bars are 0.11–0.18 — agreement that close would be
very unlikely by chance if those error bars reflected the true uncertainty. So at
A = 0.10 the error-bar estimator (the disagreement between weighted and unweighted
fits) is likely **conservative**.

*Caveat on order of work:* the measured F values were seen before the theory was
written. Nothing in the theory is adjustable, and neither prediction was changed
after comparison.

**Open:** the **fourth-order calculation** — the A⁴ terms that move the plane-wave
κ and the narrow-beam F at A = 0.30. P3b's detunings are also linear; the O(A²)
nonlinear shifts of the components are not in them. [**Done for the plane wave, 2026-09-25** — below;
the beam's fourth order remains open.]

**κ to fourth order, and the launch (2026-09-25).** `shape_zero_tests/kappa_pw4_pt.py`
derives the plane wave's A⁴ term by harmonic balance on the lattice (reference
convention; static shift and second harmonic to O(A⁴), third harmonic to O(A³)):

    κ(A) = −0.017480 − 0.002947·A²

It is confirmed by an exact 24-harmonic solution (the same κ₄ to every printed
digit) and by simulation launched on the exact travelling wave
(`kappa_pw4_seed.py`), which reproduces it to every printed digit with a zero
error bar. The physical value is **−0.01751 at A = 0.1**, **−0.01775 at A = 0.3**
and **−0.01797 at A = 0.4** (exact solution; the A² truncation gives −0.01795 at
0.4). The true fourth-order term adds about **1.5%** at A = 0.3.

**The measured amplitude sweep is mostly a launch effect.** The sweep −0.0176,
−0.0179, −0.0187, −0.0200 at A = 0.1–0.4 (`pinned_asymmetry_reference.py`; the same
on the side-8 cube and on a 1-D ring: −0.01755, −0.01792, −0.01869, −0.01996)
starts from a plain cosine, which omits the wave's static shift and second
harmonic and sets the velocity at the linear frequency. That adds **−0.00094 at
A = 0.3**, about **80%** of the apparent growth over −0.01748. Attribution at
A = 0.3 (`kappa_pw4_attrib.py`: the exact wave with pieces removed; identical at
T = 300 and T = 900, so a frequency shift, not a transient):

| omitted from the launch | κ increment | status |
|---|---|---|
| velocity at the linear frequency | −0.00016 | **derived** (forward/backward split of the fundamental; matches) |
| static shift | −0.00029 | **measured, not derived** |
| second harmonic | −0.00031 | **measured, not derived** |
| interaction of the two | about −0.00024 | **measured, not derived** |
| total, plain-cosine launch | −0.00094 | −0.01869 against the wave's −0.01775 |

**The static-shift and second-harmonic pieces are measured, not derived.** [**Since
derived, 2026-09-25** — "The launch pieces derived", below; the table's status column
is kept as first written.] The
leading cross-modulation formula for the free oscillations the launch leaves
behind does not capture them: for the uniform mode its direction-odd part
vanishes identically, and for the staggered (k = π) mode it gives a sixth to a
third of the measured shift (−2.5×10⁻⁶ against −1.55×10⁻⁵ and −9.9×10⁻⁶ against
−3.6×10⁻⁵ per direction), which grows roughly linearly with that mode's amplitude
while the formula grows quadratically (`kappa_pw4_attrib.py`, part 2). **Adding the second-order field
to the launch** (`kappa_seed2_test.py`) gives **−0.01787 ± 0.00006** at A = 0.3,
against the derived exact wave plus velocity term, −0.01791.

**Beam fourth-order tests** (`kappa4_predict.py`, predictions committed before
any comparison in commit `0e7f269`; `kappa4_compare.py`; `kappa4_measure.py`).
Every fourth-order term is quartic in the component amplitudes, so relative to
the second-order term it carries one more factor of the fill; the kernel is not
derived. Three hypotheses for the beam's own growth, as a fraction r of the
plane wave's: **H0** none; **S1** all quartic terms survive (incoherent local
sextic), r = fill·(6 − 3P₂ − 6s + 4s²)/F₂; **S2** only the box-wide component's
own term, r = fill·s²/F₂. At the nine sharp points (A = 0.30): H0 9/9, S1 8/9
(w = 1, L = 4 at +2.1σ), S2 9/9; the second-order F₂ alone 7/9. Two never-measured
large-fill beams at A = 0.10 and 0.30: the second-order F₂ holds there (1.0063 ±
0.014 against 1.0076; 1.0316 ± 0.014 against 1.0338), and **H0 is excluded at
large fill** — w = 3, L = 4: F(0.30)/F(0.10) at −2.2σ, F(0.30) at −3.4σ; w = 2,
L = 4: F(0.30) at −2.4σ; the box κ grows 4.4% and 3.0%. S1 and S2 both pass
(within 0.8σ), so **S1 against S2 is unresolved**; the narrow-beam evidence that
favours S2 was seen before the predictions were written. **These tests used
plain-cosine launches, so they mix physics with launch effects.** Redoing them
with orbit-consistent launches is open (MODEL_SPEC §9). [**Done 2026-09-25** — below.]

**The launch pieces derived (2026-09-25)** (`kappa_launch_pt.py`; measured by
`kappa_launch_attrib.py`, the exact wave with pieces removed, on a 1-D ring at
T = 900).

*First order — energy projection.* The energy E is conserved, so its differential
dE is invariant under the flow linearised about the wave: it vanishes on every
Floquet mode with multiplier ≠ 1 and on the phase direction. A launch error δ
therefore moves the wave's amplitude by exactly dA = dE(δ)/E′(A), and its
frequency by W′(A)·dE(δ)/E′(A). Closed forms, with W₂ and c₂ the A² coefficients
of the frequency and second harmonic and √(b² + Q) (b = cβ sin sK) the same in
both directions:

    velocity at the linear frequency:   δW = −W₂² A⁴ / √(b² + Q)
    missing second harmonic:            δW = −32 W W₂ c₂² A⁴ / √(b² + Q)
    missing static shift:               dE(δ) = 0 identically — second order

(the uniform deviation has dE = −Σₙ u″ₙ = 0 on a travelling wave). These agree with
the exact projection at small A (velocity −0.000037 against −0.000038, second
harmonic −0.000092 against −0.000093 at A = 0.15).

*Second order — a three-frequency torus.* The launch leaves free oscillations of
the uniform (k = 0) and staggered (k = π) modes. The motion is solved as a torus
u = Σ c_mjl exp i(mθ + jφ₀ + lφ_π) by harmonic balance (every term at its own
lattice wavevector and frequency; Newton with an analytic Jacobian; converged in
truncation), matched to the launch by its uniform and staggered displacements and
its energy.

| A | static shift (derived / measured) | second harmonic | fundamental only | plain cosine |
|---|---|---|---|---|
| 0.15 | −0.000029 / −0.000030 | −0.000072 / −0.000071 | −0.000112 / −0.000108 | −0.000150 / −0.000146 |
| 0.20 | −0.000079 / −0.000080 | −0.000131 / −0.000131 | −0.000254 / −0.000252 | −0.000323 / −0.000321 |
| 0.30 | −0.000278 / −0.000278 | −0.000311 / −0.000313 | −0.000794 / −0.000786 | −0.000959 / −0.000954 |
| 0.40 | −0.000583 / −0.000574 | −0.000581 / −0.000582 | −0.001698 / −0.001681 | −0.002022 / −0.002014 |

(κ increments over the exact wave.) **Derived and measured agree within about 1%
from A = 0.15 to 0.4.** Directly, the exact wave plus an explicit free uniform
mode gives per-direction shifts within 0.04% (A = 0.3, amplitude 0.02).

*The mechanism.* The wave's second harmonic (k = π, frequency 2W) is
**near-resonant with the sum of the two free-mode frequencies**, 2W ≈ Ω₀ + Ω_π —
the **same (0, π) channel as the P-1 decay window** (PROVENANCE §6o, "P-1 — what
was found": the pump's four-wave decay k₀ + k₀ → 0 + π). The detuning is **0.04
for −k against 0.24 for +k** at A = 0.3, so a free uniform mode drives a staggered
one about seven times more strongly for −k. That direction asymmetry is the
static-shift piece's odd part, and it is why the two pieces interact. A torus that
leaves the staggered mode out is 2% wrong for −k and correct for +k.

**Beam fourth-order tests, redone with orbit-consistent launches (2026-09-25)**
(`kappa4_orbit_launch.py`; predictions committed before any beam run, commit
`9e2c4c5`). The launch is the second-order forced field plus every transverse
component's velocity at its second-order nonlinear frequency. **Plane-wave check:**
it removes **96%** of the launch effect, the error bars are **25 times smaller**,
and the residual, **+0.000039 at A = 0.3**, is the missing third harmonic. The test
compares κ_box(A)/κ_box(0.10) at A = 0.30 and 0.40 against (1 + r g(A))/(1 + r g(0.10)),
with g the plane wave's derived physical growth and r from each hypothesis.

- **H0 and S1 are excluded.** H0 fails every L = 4 beam with fill ≥ 0.38 (−14σ to
  −142σ); S1 fails every L = 4 beam (+3σ to +31σ at T = 900).
- **S2's status, exactly:** by the criterion committed in advance it **passed three
  of four L = 4 beams** (w = 1, 1.5, 2) and **failed w = 3, L = 4 by +18σ** (A = 0.4,
  T = 900; +10.7σ at 0.3). It is consistent there only under a band that allows the
  launch's third-harmonic residual, and that band was **chosen after seeing the
  data — post hoc** (`kappa4_orbit_compare.py`). Under it S2 fits all eight L = 4
  points and S1 none. [**CORRECTED 2026-09-25:** with the third harmonic added to the
  launch (plane-wave residual down from +0.000039 to −0.000006 at A = 0.3;
  `kappa4_orbit3_launch.py`), **S2 fails three of the four L = 4 beams** by the
  criterion committed in advance (commit `de96bc3`): w = 1.5 (−6.1σ, −11.1σ at
  A = 0.30, 0.40; T = 900), w = 2 (−11.7σ, −21.9σ) and w = 3 (−9.9σ, −21.3σ) grow
  **more** than S2 allows. The earlier "passed three of four" came from the old
  launch's missing third harmonic, which under-read the beams' growth. The failures
  at w = 1.5 and w = 2 are **robust**; w = 3 is **marginal** — a 0.05% miss, within
  about two of the estimated remaining launch residuals (each order added to the
  launch moves the plane wave by about a sixth of the previous step); w = 1 **does
  not discriminate** (±0.0017).]
- **Post hoc** (`kappa4_orbit3_reading_output.txt`, written after the run): the
  beams' growth is a **clean A² law** — the implied r is consistent between
  A = 0.30 and 0.40 (0.351/0.350 at w = 1.5, 0.547/0.549 at w = 2, 0.750/0.758 at
  w = 3) — and it lies **0.33, 0.50 and 0.68 of the way from S2 to S1** at fills
  0.38, 0.53 and 0.74. **The fourth-order cross terms are partly present, not
  zero.** Also post hoc: each fraction is close to 0.9 × the fill (0.34, 0.48, 0.66).
- **w = 2, L = 8 was excluded:** its κ changes 2.5% with record length at A = 0.10
  (−0.004463 at T = 300, −0.004350 at T = 900), from the slow secondary energy
  transfer seen in larger boxes (`kappa_side_gpu.py`); the L = 4 boxes agree between
  T = 300 and 900.

~~Open (MODEL_SPEC §9): test S2 at w = 3, L = 4 with the third harmonic added to the launch,
and derive why the fourth-order cross terms cancel.~~ [**Superseded 2026-09-25:** the
test was done — S2 fails three of four — and the cross terms do not cancel.] Open
(MODEL_SPEC §9): derive the beam's fourth-order cross kernel, with the measured r values as
the target.

**P-1 — what was found** (annotated in `shape_zero_predictions_v1.md`):

1. `beta_res()` in `phi_gauge_decaymap.py` holds w(0) + w(π) at the linear value
   and lets only the pump soften, giving −0.0991 A² exactly — an incomplete
   resonance condition. A Hill/Floquet analysis of the exact travelling wave puts
   the (0, π) band midpoint at ≈ 0.063 + 0.08 A², moving up.
2. The measured map is an artifact of the plain-cosine start (it seeds the q = 0
   and q = π product modes at O(A²); retention is independent of the noise to
   four digits and is 0.9998 from the exact wave) and of the fixed T = 400
   readout (the dip moves from β = 0.075 to 0.0675 with readout time) —
   MODEL_SPEC §4d.1 trap 6.
3. A clean start shows broad instability across β = 0.05–0.10 at A = 0.3–0.4
   (other pair channels grow as fast or faster), not a window.
4. The reverse-direction (−k) protection holds on every channel checked.

The investigation scripts and outputs are in `shape_zero_tests/p1/`, with a README
mapping each file to the finding it produced.

**Catch:** a sign comparison between a prediction script and the spec, made
while chasing a different discrepancy. Failure mode: #2 below in a new form —
the instrument was calibrated, the *preparation* was not. Also a case of
recurring mode #1's cousin: a quoted value that the script's own main block
could not have printed.

## 6p. J-compatibility adopted as a principle; κ moved to its floor (2026-09-25)

Question (user): if J-compatibility must be derived at every wavelength rather
than chosen at short wavelength, what does that require of κ? Hypothesis stated
first (band edge binds, κ\* = 2c/√(K + 2c) ≈ 0.972, lower bound only) — it held.
Derivation κ_req(k₀) = x/√(K + x), x = c(1 − cos k₀); numerical confirmation at π/2,
0.75π, 0.9π and a κ sweep through κ_req (`jcompat_kappa.py`); all eleven gates pass
at 0.5, κ\*, 1.0 (`jcompat_gates.py`). Recorded as a candidate (280ce09, 147bbe5).

q = 3: the floor is 0.972 if the segments conserve transverse momentum, 2.091 if
not. Settled from `make_links` (full slabs) and by `jcompat_q3.py`, predictions
committed first (9bb9951), output and reading 54cac3d; two post-hoc corrections
labelled there (the ratio criterion misapplied to the staggered control; a wrong
"open" prediction that omitted the upper band edge).

Adopted by the user: J-compatibility **required at every wavelength** is a
principle; κ ≥ κ\* is its derived consequence; `model.py` KAPPA = κ\* is a **chosen**
operating point; the exact κ remains a genuine parameter. Every κ-dependent
result listed for re-run was re-run at κ\* (`kstar_rerun_summary.py`). Old values
are **superseded by the change of operating point, not retracted**: they were
correct at κ = 0.5.

**Found while re-running:** the q = 3 Abelian floor reads 0.066° / 0.030° at κ\*,
not 0; and MODEL_SPEC §6b's u(3) gate-7 entry (65.1166 / 64.9712) is not what the
current `model.py` prints at κ = 0.5 (117.92 / 118.29). Both open (MODEL_SPEC §9).
[The second is resolved: the entry is the platform benchmark `phi_gauge_u3_working.py`,
which reproduces 65.1166 / 64.9712 exactly; §6b had labelled it as `model.py`'s gate 7.
Label corrected 2026-09-25.]
[The first is resolved too: a readout-timing artefact (carrier launch + unequal
readout times), found by `q3_floor_probe.py` with hypotheses committed first; fixed in
`q3_gate.py` and `model.py` gates 3, 7, 8; floor 0.000° at both κ (MODEL_SPEC §4d.1).]
Also: `model.py` must be run from `04_scripts/session/` — run from elsewhere, gate 11
cannot find `d16_spectrum_v2.py` and FAILs (seen once in this re-run; re-run from
the right directory, it passes).

## 6q. The node form: the radial well adopted (2026-09-26)

Sequence (all in `shape_zero_tests/`, predictions committed before each run):
persistence at every wavelength (`persist_*`) found the elementwise nonlinearity
J-breaking at κ\* (R1, second harmonic into the opposite chirality). The radial well (A)
was tested (`radial_model.py`, `persist_radial.py`): phase charge conserved at every
order, R1's conversion at 9.9×10⁻¹⁷ A, the persistence windows [κ\*, ∞). The ring reading
(B) of MODEL_SPEC §0 was tested (`ring_model.py`, `ring_spectrum.py`): massless phase mode,
conflicts with the D2 rung, gates 3 and 7 fail as written. A bounded-motion test found
the elementwise form lets a node escape (above energy 1.863 per component). Adopted by
the user: (A), selected by the principles alone; the method rule recorded (MODEL_SPEC
§1a). `model.py`: `J_WELL = "radial"`; elementwise kept (`SZ_J_WELL=elementwise`,
`SZ_GATE7_READOUT=fixed` reproduces the earlier gate output exactly). Gate 7 now reads
out after clearing and its prediction includes the derived first-order self-precession:
per-order errors 0.16–0.41° (were 3.4–3.8° without it), but the floor is over-predicted
~1.8× and gate 7 fails its floor criterion — recorded, with the slice model proposed; the
amplitude was not lowered. P-3 replaced by Ω = A(cos χ − sin χ)/(2ω + κ), the old law kept
as superseded.

**Amplitude scaling (same day, predictions first):** every deviation linear in A; q = 3
intercepts zero, q = 1 floor zero and split/per-order intercepts at the single-carrier
error, as predicted. Adopted as a certification test (`certify_gates.py`, run when the
model changes); the routine gate 7 reports its floor without a pass/fail.

**Slice-resolved self-precession (same day):** predictions committed (294fe46) before the
comparison (806ea86). Disclosure: the q = 1 u(2) floor value was seen during setup (time-step
and baseline checks); the u(3) floor was not, and matches equally. Adopted as gate 7's floor
prediction at q = 1 only; the q = 3 and split failures are recorded in MODEL_SPEC §4d.

**Scaling analysis (same day):** two free scalings (amplitude, time) leave five invariants
(ĉ, κ̂, β̂, Ĉ_r, θ_ab); the well contributes none; checked numerically
(`scale_invariance.py`). Corrected: κ\* = 2φ^(−3/2) needs the chosen c = 1 as well as K = √5;
the barrier 1.863 is E/K³ = 1/6; "φ is in the force law itself" is a coordinate artifact
(MODEL_SPEC §1, §1b, §3).

**C_r = 0 adopted (same day):** the coded residual coupling is block-diagonal (never couples the
octonion half to the level above) and breaks J-compatibility inside the octonion half; no source ties
it to colour, generations or a classical limit. Gate 11 now tests the inert half; `SZ_RESIDUAL=coded`
reproduces the earlier gate. Open: the residual as the tower acting on D ≤ 8 (MODEL_SPEC §9).

**Node form (A′) adopted (2026-09-27):** predictions committed first (8d5a507), runs 337a509; chosen
under the selection rule on §0's cone reading and the criterion that an on-site self-interaction
shares the gauge class's symmetry — the criterion written after the comparison ran. Form (A) is
`SZ_J_WELL=radial`.

**Catch:** the node form was an inherited platform choice ("per-component"), never
derived, whose O(2) breaking the spec itself noted (v5.3, Result 4, line 143) and on which
a prediction (P-3) was built. Failure mode #1's cousin: a modelling choice carried forward
as if it were a result.

## 6r. φ's origin (recorded 2026-09-27)

**How φ entered the project.** The golden ratio came in as a **label an AI gave** to the
author's thought exercise about how nothing becomes everything: a mix of sets and
counting that, within a few steps, grows beyond anyone's ability to track. **The author
did not derive φ and did not choose it.** It was attached to the exercise from outside
and was then carried into the force law (PREMISE_LEDGER P9).

**What the exercise is.** That exercise is the cumulative hierarchy of sets — ∅, then
{∅}, then every set of what came before, with sizes 1, 2, 4, 16, 65,536, … — now recorded
as the ground premise P0 (PREMISE_LEDGER §1a-0). **The cumulative hierarchy does not
produce φ.** Nothing in its construction yields the golden ratio; the label did not come
from the structure it named.

**Consistency with mission 8.** Mission 8 (MODEL_SPEC §1b) proves that every oscillator
x″ = −a(x − r₁)(x − r₂) with two distinct real roots is z″ = −(z² − 1) in different
units, so the golden-ratio well's φ is a coordinate choice. The origin recorded here is
consistent with that: φ was neither derived from the premise nor needed by the
dynamics; it is a label, and in the force law a choice of units.

## 6s. The populated tower under (A′) — PARTIAL (2026-09-27)

Sequence: `shape_zero_tests/tower_env_test.py` (E1–E3b; predictions 6e49d2d, output 38c08af; no
document change then) started the upper components at zero, an invariant set under (A′). Under
non-isolation (PREMISE_LEDGER P0) every level is populated, so `tower_populated_test.py` reran it
with every upper component incoherent at low amplitude. Hypotheses, the criteria for
"environment" and "not an environment", and the predictions were committed with the script before
any run (bc7c827); output and post-hoc checks 9acb9c0. The first launch stopped at `import numpy`
(not installed in the container) before any dynamics ran; the output is from the second launch.

**Recorded result: PARTIAL under the criteria as pre-registered** (MODEL_SPEC §4b.1, "MEASURED
2026-09-27"; PREMISE_LEDGER C47): (a) secular loss not met — the D ≤ 8 part **gains** energy, one
way, below 1%; (b) growth with D met; (c) no return met; (d) dephasing not met — coherence kept.

**Misses against the committed predictions:**
- P2: max\|ΔE_l\|/E_l predicted in 1×10⁻⁵ – 1×10⁻³; observed 1.2×10⁻³ – 7.2×10⁻³.
- P2: \|seed-mean late ΔE_l/E_l\| predicted < 1×10⁻³; observed +1.7×10⁻³, +2.6×10⁻³, +5.2×10⁻³
  (D16, D32, D64) — and of positive sign: a gain, where the hypotheses framed any secular flow as
  a loss toward equipartition.
- P2: more than 3 sign changes predicted; observed 0–8, several runs 0 or 2.
- P2: total energy conserved to ≤ 1×10⁻⁶ predicted; observed 9.3×10⁻⁶ – 2.0×10⁻⁵.
- P3: a finite first near-return time at every D and seed predicted; there is none in any run.
- P1 (upper part): charge conserved to ≤ 1×10⁻⁵ relative predicted; observed up to 5.8×10⁻²
  relative (D64 seed 2).
- P4: overlap with the isolated packet at T predicted in 0.3–0.99; D64 gave 0.24–0.27.
- P4: chirality purity change predicted < 0.01; observed 0.044–0.068 (the isolated reference itself
  changes by 0.038, which the prediction did not anticipate).
- The predicted verdict, NOT AN ENVIRONMENT, was wrong: PARTIAL.

**Hits:** P1 for the D ≤ 8 charge (1.9×10⁻⁶, as isolated); P2's growth factor of max\|ΔE_l\| from
D16 to D64 between 1 and 3 (observed 2.98); P2's control F not growing (it falls); P4's
inter-realisation overlap > 0.95 (min 0.962) and phase spread < 0.3 rad (≤ 0.04), the phase drifting
negative with magnitude in 0.3–20 rad (0.55–3.21) and growing with D; P5, the empty tower
reproducing the isolated D8 node exactly (0.0).

**Post-hoc checks — written after the output was seen** (`tower_populated_checks.py`, output
`tower_populated_checks_output.txt`; not part of the pre-registered test):
1. The upper-part charge: the both-branch incoherent state carries nearly cancelling charge
   (Q_u(0) = −5.5×10⁻⁵ at D64 seed 2, against Q_l(0) = −7.5×10⁻²), so the relative drift had a
   near-zero denominator. In units of \|Q_l(0)\| the drift is 4.3×10⁻⁵ (D64 seed 2) and 6.0×10⁻⁶
   (D16 seed 0), and it falls 32× at DT = 0.01 (to 1.9×10⁻⁷): integration error, not flow.
2. The time step: D16 seed 0 at DT = 0.01 gives late ΔE_l/E_l = +1.821×10⁻³ against +1.819×10⁻³ at
   DT = 0.02; slope unchanged (+1.14×10⁻⁶ per unit time); total-energy drift 3.0×10⁻⁷ against
   9.6×10⁻⁶. The gain is not an integration artifact; the P2 energy-drift miss is integration
   accuracy.

**Untested hypothesis — the parametric-heating reading.** The D ≤ 8 part feels the upper levels only
as a random, site- and time-dependent extra stiffness Δ = \|u\| − \|u_l\|; an oscillator driven by
random stiffness modulation absorbs energy on average, whatever the sign of each fluctuation. This
reading is consistent with the sign being the same in every realisation, with the roughly linear
growth, and with control F, but it has **not been tested**.
[2026-09-27: tested — SUPPORTED under the pre-registered criteria, §6u.]

## 6t. The κ-gradient force — from the natural-physics branch, on `main`'s terms (2026-09-27)

- **Where it came from.** Branch `natural-physics` scoped electromagnetism as an adaptation. It
  found that a uniform κ is a uniform electrostatic potential (`natural/EM_SCOPE.md` §4), and it
  listed "a κ gradient acts as an electric field" among the joint theory's candidate predictions
  (`natural/JOINT_PREDICTIONS.md`, candidate 3).
- **Why it belongs on `main`.** The effect needs **no adaptation**: it follows from `main`'s own
  force law with κ made site-dependent, the local form of MODEL_SPEC §1c's rotating-frame reading.
- **How it was tested.**
  - Hypothesis and numbers committed first (`natural/KGRAD_HYPOTHESIS.md`, 0b12001, on that branch).
  - Run there (3c1a445), then re-run here on `main`'s `model.py` with identical output.
  - Result: a_a − a_b = c·κ′/ω_rot to −0.23%, the common part to −0.4%.
- **Recorded as** MODEL_SPEC §1c and UNIVERSAL_RELATIONS row 12.
- **Merged under the branch's charter rule 6:** it closes on `main`'s own terms. The branch's
  electromagnetic reading of it (κ = 2eA₀) stays on the branch.
- **Independence, tested before the merge: it is IMPLIED, so it does not raise the count.**
  - **Ray kinematics:** a packet at rest at k = 0 accelerates at ẍ = −(∂²ω/∂k²)(∂ω/∂x).
  - **Row 5 locally:** with ω_b = ω_a + κ(x) holding at every k, the two branches share one band
    curvature 1/m\*, and their x-derivatives differ by exactly κ′.
  - **Hence** a_a − a_b = (1/m\*)·∂ₓ(ω_b − ω_a).
  - **The curvature is band shape:** differentiating ω_a² + κω_a = Q twice at k = 0 gives
    1/m\* = 2c/(2ω_a + κ) = c/ω̄ — the calibration that fixes ĉ.
  - The common part follows the same way, from ∂ω̄/∂x.
  - **What the run verified beyond that:** that ray kinematics applies with no correction — no
    anomalous (Berry-type) velocity and no first-order gradient term. The branches' circular
    polarisations do not depend on k or x, so no such term can arise. That is structural, not an
    independent condition.
  - **Recorded as** a verified consequence (UNIVERSAL_RELATIONS row 12). The strict-prediction
    count stays at four (three).

## 6u. Parametric heating tested — SUPPORTED; the phase refractive — SUPPORTED (2026-09-27)

Test: `shape_zero_tests/tower_heating_test.py`; hypothesis, criteria and predictions committed with
the script before any run (4b82759); output and post-hoc checks 6991acb. Recorded result:
MODEL_SPEC §4b.1, "TESTED 2026-09-27"; PREMISE_LEDGER C48. Both readings are SUPPORTED under the
pre-registered criteria, with two qualifications stated plainly:
1. **Criterion (iv), no reversal in the long runs, rests on a labelled post-hoc rerun.** The test
   printed min f over the whole run only (−1.3×10⁻⁵ and −8.8×10⁻⁵ at D16, early in the run); the
   rerun gives min f over [2000, 20 000] = +2.4×10⁻³ and +1.1×10⁻³. D64's whole-run minimum was 0.
2. **U2 as built was a weak test.** Its components' fixed golden-angle phases 2.39996·c make the beat
   terms of s nearly cancel: modulation depth 0.064 of the mean. It passed its threshold (−0.4%) but
   hardly tested time modulation. **Post hoc**, with aligned phases (full modulation, s from 4.8×10⁻⁷
   to 2.0×10⁻⁴), the rate is +1.25×10⁻⁸, about 1% of the incoherent rate at the same mean, and the
   phase −0.595 rad.

**The long-run gain** is non-reversing and still rising at T = 20 000, but decelerating unevenly —
neither linear nor saturated; no saturation is reached (the rough equipartition estimate of ~9% is
not approached).

**Misses against the committed predictions:**
- (2) D16 late-to-early rate ratio predicted in [0.6, 1.2]: seed 1 gave 0.28 (seed 0: 1.03).
- (2) f(20 000) predicted in [+1%, +3%] at D16: +0.91% and +0.69%.
- (2) D64 f(20 000) predicted in [+3%, +7%]: +1.94% (its ratio, 0.77, was in range).
- (2) the predicted shape — D16 roughly linear, D64 bending toward a ~9% saturation — was wrong: all
  three runs decelerate unevenly after a fast first few thousand time units, and none nears 9%.
- C2 in the long runs (integration accuracy over 10× the time): D ≤ 8 charge drift 1.8–1.9×10⁻⁵
  against ≤ 1×10⁻⁵; upper charge drift 4.1×10⁻⁴ of \|Q_l\| at D64 against ≤ 1×10⁻⁴; total energy
  0.95–2.0×10⁻⁴ against ≤ 5×10⁻⁵. The total-energy drift is 1.5–3.6% of the measured gain.
- D1 (diagnostic): "≥ 20% of dE_a + dE_b in every incoherent run" is undefined for A_U = 0.0025
  seed 1, where dE_a + dE_b < 0 (dE_a −1.17×10⁻⁴, dE_b +9.3×10⁻⁵); dE_b > 0 held in every run.
- The design flaw in U2 (above), and the script's not printing what criterion (iv) needed.

**Hits:** (1a) p = 2.92 in [2.0, 3.5], and all four amplitude-scan rates in range; (1b) fixed-mean
ratios 0.255 and 0.062 in range, rate(1) = 1.70×10⁻⁶ in range, monotone, fitted exponent 1.07;
(3a) x = 0 at −0.3%; (3b) U2 at −0.4% (weak, above); (4a) phase spread 3.8% with the rate changing
16×; (4b) γ = 0.87 and all four phases in range; (4c) U2's phase ratio 1.010; C1, the reused seeds
reproducing the earlier late means exactly (+1.819×10⁻³, +9.968×10⁻⁴); C2 in every T = 2000 run.

**Diagnostic, not a result:** the opposite-chirality linear energy of the populated D ≤ 8 component
grew in every incoherent run, carrying 28–92% of the linear-energy gain where that gain is
positive. Consistent with pair creation; not a demonstration of it.

## 6v. Pair creation SUPPORTED; universal refraction REFUTED under the literal criterion (2026-09-27)

Test: `shape_zero_tests/tower_pairs_refraction_test.py`; hypotheses, criteria and predictions
committed with the script before any run (3063afd); output and post-hoc checks c8f1d79. Recorded
result: MODEL_SPEC §4b.1, "TESTED 2026-09-27 — pair creation …"; PREMISE_LEDGER C49, C50.

**(1) Pair creation — SUPPORTED** on every criterion (b-branch growth > 0 in every incoherent run;
coherent uniform tower ~0% of the x = 1 pair rate; pair-rate exponent 1.06 against the energy's 1.07;
pair fraction 0.74 ≥ 0.5). Hits beyond the criteria: 1a's magnitudes (4.6–6.7×10⁻⁴ in
[2×10⁻⁴, 1.5×10⁻³]; ×7.2 and ×10.7 at A_U = 0.01, in [4, 12]); the pair fraction in [0.5, 1.2].
Misses, all in runs with little or no gain:
- 1d, a-branch redistribution \|fraction\| < 0.5: x = 0.25 gave +0.592 (seed 0) and −1.264 (seed 1,
  gain 6.4×10⁻⁵).
- 1d, linear energy within 20% of the gain: x = 0.25 seed 1 gave 1.598; x = 0 gave 0.490 of a gain
  that is zero (−7.4×10⁻⁵).
- In the same x = 0.25 seed 1 run the pair fraction is 2.862 — a ratio to a near-zero gain.

**(2) Universal refraction — REFUTED under the literal pre-registered criterion.** The criterion read
"REFUTED if chirality or node size changes dK_eff or dp by more than 10%". In the gradient runs dp
differed between the a- and b-branch probes by 27% (k0 = π/4: −1.548×10⁻³ against −1.966×10⁻³), 26%
(π/2) and 24% (3π/4). Misses that go with it: 2d's "a and b within 5%" and "dp (2ω_a + κ) across k0
within 20%" (43%).
**The trajectory confound, stated beside the verdict:** the test launched the b-branch probes with
carrier e^{+ik0x}, so they travelled toward −x while the a-branch probes travelled toward +x. The
prediction claimed the two sampled mirror gradients; that holds for s = s0(1 + 0.5 sin), not for
√s, whose gradient is steeper on the −x side. Each probe matched its own ray prediction to within
0.5% (ratios 0.995–1.003), so the difference is the path, not the chirality.
**Post hoc, labelled as written after the output was seen** (`tower_pairs_refraction_checks.py`):
with the b-branch probes relaunched with carrier e^{−ik0x}, on the a-probes' trajectory, **b/a =
1.0000** for dp and for dx at every carrier.
**Displacement misses:** the predicted dx signs were wrong for three of six probes (a at π/2 and 3π/4,
b at π/4), and the magnitudes off for the other three (by factors 1.7–5); the prediction varied only the wavenumber and omitted the
background's direct slowing of the group velocity (higher stiffness raises ω). Post hoc, with that
term, the ray displacement matches to within 4×10⁻⁴ sites (e.g. −0.0421 against −0.0421).
**Hits:** 2a — dK_eff/√⟨s⟩ = 0.993–0.995 in [0.98, 1.00], spread 0.0023 ≤ 0.02, a = b to six digits,
the dw ratios; 2b — a/b within 0.8%, dK_eff/⟨√s⟩ = 1.004, 0.996, ⟨√s⟩/√⟨s⟩ = 0.969; 2c — 0.93, 0.49,
0.15, each in range; 2d — dp < 0 for every probe, ratios in [0.95, 1.05], \|dp\| in range, D16 = D32
= D64 to four digits.
A fresh, pre-registered chirality comparison with matched trajectories follows.
[2026-09-27: done — §6w; universal refraction SUPPORTED under its own criteria. The verdict above is unchanged.]

## 6w. Universal refraction with matched trajectories — SUPPORTED (2026-09-27)

Test: `shape_zero_tests/tower_chirality_matched_test.py`; hypothesis, criteria and predictions committed
with the script before any run (c66115b), with the numbers already seen disclosed (the D16 matched-
trajectory gradient values from §6v's post-hoc check; the earlier phase results); output 62f1eb5.
Recorded result: MODEL_SPEC §4b.1, "TESTED 2026-09-27 — universal refraction SUPPORTED with matched
trajectories"; PREMISE_LEDGER C51, with a note on C50. **§6v's literal REFUTED verdict (C50) is left
unchanged**: this is a fresh test under its own criteria, not a revision of that one.

| criterion (fixed in advance) | limit | measured |
|---|---|---|
| (i) uniform background: \|b/a − 1\| of dK_eff, three carriers × D16, D32, D64, D128 | ≤ 1×10⁻³ | **3.4×10⁻⁷** at worst |
| (ii) uniform background: \|D/D16 − 1\| of dK_eff, every kind | ≤ 1×10⁻³ | **1.1×10⁻¹⁵** |
| (iii) gradient: \|b/a − 1\| of dp and dx; \|D/D16 − 1\| of dp | ≤ 1×10⁻² | **3.4×10⁻⁵**; **4.2×10⁻¹³** |
| (iv) wavenumber pushed away from the denser region | every probe | **yes** — dp < 0 in all 24 gradient runs, dp > 0 in all 4 mirrored-gradient runs |

Predictions, all hit: dK_eff/√⟨s⟩ = 0.993–0.995 (predicted [0.990, 0.997]); dw = 2.839×10⁻³,
2.345×10⁻³, 2.049×10⁻³ at k0 = π/4, π/2, 3π/4, i.e. dK_eff/(2ω_a + κ); incoherent background a and b
within 3×10⁻⁷ at D16, D32, D64 (predicted ≤ 5×10⁻³), dK_eff/⟨√s⟩ = 0.995–1.006 (predicted
[0.97, 1.03]); gradient dp/dp_ray = 0.9954–0.9988 (predicted [0.99, 1.01]) and dx within 4×10⁻⁴ sites
of the ray value (predicted 5×10⁻³); the D16 gradient values seen in the earlier post-hoc check
(disclosed in the predictions file) reproduced at every node size up to D128; mirrored gradient
dp = +1.329×10⁻³ for both chiralities (b/a = 1.000000), dp/dp_ray = 1.0022. No post-hoc checks.
**Observation:** the displacement is −0.041 sites (k0 = π/2) in both the normal and the mirrored
gradient — the background's uniform slowing of the group velocity dominates it, not deflection.

**Misses:** none.

**Reading:** in the weak-packet limit the populated tower acts on every D ≤ 8 packet as **one universal
stiffness shift √s** — the same for both chiralities, every colour and every node size — pushing the
wavenumber away from denser regions. It is not a universal frequency shift (dw = √s/(2ω_a + κ)) or
displacement, and it does not hold for strong packets (C50). **This universality follows from A′'s
single shared radius, and A′ was selected under the selection rule (MODEL_SPEC §1a), so it is recorded
as a verified consequence, not counted as an independent prediction** (UNIVERSAL_RELATIONS row 13).

## 6x. Anomalies A and E followed (2026-09-29)

From the anomaly census of 2026-09-29 (a report, no documents changed). Predictions and expectation
committed before any run: c9297a1 (`shape_zero_tests/ampA_link_predict.py`, `ampA_PREDICTIONS.md`,
`ampA_link_predictions.txt`, `anomalyE_purity.py`); runs 125823c, 0ad11d3, 99c8a0e. Recorded result:
MODEL_SPEC §1a, "TRACED 2026-09-29", and §9; PREMISE_LEDGER C52, C53, and notes on P9 and C43.

**Anomaly A — half explained.** Hypothesis: under (A′) the frequency shift δω = ⟨\|ψ\|⟩/(2ω + κ) is
common to every component (a global phase) and reaches the gauge readout only through the link sector,
per eigen-direction δθ_j = g h_j δω/(1 + (gωh_j)²), with no new parameter. The (A′) certification was
rerun and reproduced the recorded runs exactly (identical Bloch coordinates at every amplitude).

| slope (deg per 10⁻³) | predicted | measured | sign |
|---|---|---|---|
| q = 1 u(2) split | −0.0144 | −0.0044 | ✓ |
| q = 1 u(3) split | +0.0279 | +0.0169 | ✓ |
| q = 3 u(2) split | −0.0058 | −0.0095 | ✓ |
| q = 3 u(3) split | −0.0120 | +0.0076 | **✗** |
| q = 1 per-order u(2) AB / BA | 0.0273 / 0.0223 | 0.0160 / 0.0126 | — |
| q = 1 per-order u(3) AB / BA | 0.0253 / 0.0291 | 0.0133 / 0.0173 | — |
| q = 3 (q3_gate) per-order u(2) AB / BA | 0.0158 / 0.0125 | 0.0111 / 0.0076 | — |
| q = 3 (q3_gate) per-order u(3) AB / BA | 0.0136 / 0.0136 | 0.0153 / 0.0236 | — |

The angle law gets the order of magnitude and 3 of 4 split signs. At q = 1 the measured slopes are
about 0.57× the predicted per-order slopes (0.53–0.60) and 0.30× the predicted u(2) split. It gets the
q = 3 u(3) sign wrong and does not produce the q = 3 u(3) AB/BA asymmetry (equal strengths give equal
predicted per-order slopes). Under the tolerance (sign, and \|pred − meas\| ≤ 0.3\|meas\| + 0.002)
1 of 4 split slopes and 2 of 8 per-order slopes pass; the floors pass only through the 0.002 term and
do not discriminate. The secondary variant (full branch equation at ω + δω, Q fixed) is identical at
k₀ = π/2, where the hopping renormalisation vanishes. **An unidentified first-order mechanism remains
open.**

Smooth-force diagnostic −(√5 + \|ψ\|²)ψ (`SZ_J_WELL=smooth`, a diagnostic only, not a change of
premise): every slope ≤ 1×10⁻⁵ per 10⁻³ at q = 1 and q = 3 (committed: < 0.001); intercepts as
predicted (q = 1 split +0.2605 / −0.0166, per-order 0.118 / 0.273 and 0.395 / 0.263; q = 3 ≤ 0.004°).
The deviations (~10⁻⁵° at 10⁻³) lie below the 10⁻⁴° level the committed "dev/A² constant within 20%"
test required, so A² scaling was checked **post hoc** by the successive-difference ratio
\|co(A) − co(A/2)\| / \|co(A/2) − co(A/4)\|: **4.00 in all 16 cases** (A² gives 4, A gives 2; the
same check gives 2.00 under (A′)). The certifier prints "NOT CERTIFIED" for the smooth runs only
because its straight-line check fails on the curved (A²) residue. **So the linear-in-A gate residue
comes entirely from (A′)'s non-analytic force.**

**Disclosures:** the (A′) slope values were known before the derivation; the pass tolerance was set
after seeing the predictions; the A² ratio check is post hoc. **A second session derived the same
predictions independently, including the wrong u(3) sign, and reproduced anomaly E.**

**Anomaly E — closed.** The isolated reference packet of `tower_populated_test.py` (n = 4, N = 128,
amplitude 0.05, T = 2000) lost purity 0.9872 → 0.9494 under the carrier readout. The same run with the
per-mode readout (`readout_modes`) goes 1.0000 → 0.9968 (`anomalyE_purity_output.txt`): about 92% of
the 0.038 was the single-carrier readout. The per-mode remainder of 0.0032 appears within the first
100 time units and then stays flat (0.9961–0.9971) — a fixed nonlinear dressing, not ongoing loss.
Committed expectation (per-mode loss < 0.005): hit.

**On P9 (a fact, not a change of premise):** the gate residue is traced to the non-analyticity at the
origin of (A′)'s \|ψ\|ψ. An isotropic analytic force f(\|ψ\|²)ψ contains only odd powers — ψ,
\|ψ\|²ψ, and so on — so the φ-well's quadratic character is compatible with isotropy only through
non-analyticity: a three-way choice between isotropy, smoothness and the quadratic term.

## 6y. Anomaly A accounted for: two mechanisms and the 2/p law (2026-09-29 to 2026-10-01)

**Status: accounted for empirically, with no free parameter; mechanism open.** Recorded result:
MODEL_SPEC §1a, "ACCOUNTED FOR 2026-10-01", and §9; PREMISE_LEDGER C54, with notes on P9 and C52.

Five tests, each with predictions committed before its runs. All scripts and outputs are in
`shape_zero_tests/`.

| step | predictions | results | question |
|---|---|---|---|
| candidate mechanisms | 8b61310 (`ampA_MECHANISMS.md`) | fccf291 | which first-order mechanisms exist |
| masked first-order runs | e890e2a (`ampA_MASKED_PREDICTIONS.md`) | fb51f1b | inside / outside / everywhere |
| outside regions, transverse test, width scan | 000deb4 (`ampA_REGIONS_PREDICTIONS.md`) | ae17fc2 | where the factor lives; what the in-segment term is |
| stationary wave, smooth-well power test | 524653f (`ampA_POWER_PREDICTIONS.md`) | 20030b1 | is the factor 2/p |
| Whitham derivation, p = 6 | e928ab1 (`ampA_WHITHAM_PREDICTIONS.md`) | fe28a36 | the law from conserved quantities |

**Exact statements (derived).**
- At first order, (A′) acts as a scalar potential V = \|u₀\| common to every internal component.
- A first-order kick applied after the whole packet has passed the last segment leaves ρ unchanged (E3).
- u(3)'s axes 0 and 1 form the two-level problem.
- With equal strengths, an AB/BA asymmetry needs a rotation about the commutator axis.
- The exact plane-wave transfer matrix agrees with WKB to 10⁻⁶.

**Two mechanisms (8b61310, fccf291).**
- The per-direction angle law, plus **K4**: the shared radius acting on eigen-channels displaced by
  their group delays before the next segment.
- Together they give the direction of all 8 first-order Bloch-vector changes: cosine 0.965–0.991,
  against 0.40–0.99 for the angle law alone.
- They give the q = 3 u(3) AB/BA ratio: 1.49 predicted, 1.54 measured.
- Sizes are 0.57–0.83 of the model's.

**Masked runs (e890e2a, fb51f1b).**
- Checks: additivity ≤ 0.4%; ALL reproduces the recorded slopes to ≤ 0.2%.
- The OUT factor is 0.58–0.65 in all 8 cases.
- IN is 4–10% of ALL at q = 1 and 29–47% at q = 3.
- With the segments separated (60, 110), the q = 1 factor is 0.50–0.59: the instantaneous-segment
  approximation is **not** the cause.

**Regions, transverse test and width scan (000deb4, ae17fc2).**
- The four regions add up to ALL within 0.7%.
- BEFORE carries 0.62–0.73 of the model (one case 0.48).
- AFTER is 6–20% of ALL, anti-aligned with BEFORE (cosine −0.42 to −0.74): **the exit-edge
  contribution**.
- BETWEEN is about 0.40 of the K4 model.
- A transversely uniform q = 3 packet gives IN 29–50% of ALL, so **the in-segment term is not
  transverse**. That slab is exactly the 1-D problem with x-width 3, so the term is a narrow-packet
  effect.
- Width scan, single segment: factor 0.784 / **0.666 / 0.666 / 0.667** at widths 4 / 8 / 16 / 32,
  with cosine 0.52 / 0.964 / 0.9997 / 1.0000.
- My eikonal re-derivation predicted factor 1; **refuted**.

**Stationary wave and well power (524653f, 20030b1).**
- A flat-top wave read in its steady plateau gives factor **0.9999 (A′) and 1.0000 (smooth)**: the
  stationary transfer matrix is exact.
- The candidate "energy per action instead of frequency shift" predicts 2/p (yours). For the smooth
  well (p = 4), single segment, widths 8–32, the factor is **0.498–0.500**, with A² ratio 3.99–4.00.

**Whitham derivation and p = 6 (e928ab1, fe28a36).**
- From 𝓛 = ½(Ω² + κΩ − Q)a² − a^p/p: 𝒜 = Da²/2, on-shell 𝓛 = (½ − 1/p)a^p, and
  ℰ/𝒜 = ω_lin + (2/p)δΩ.
- A localised packet's conserved totals give E/I = ω_lin + (2/p)·⟨F^p⟩/⟨F²⟩/D. Numerical check on
  lattice packets: 0.6666, 0.5001 and 0.3333 for p = 3, 4 and 6.
- A stationary wave conserves fluxes, and their ratio is exactly Ω.
- With a \|ψ\|⁴ψ diagnostic well (p = 6; defined in the test script only, not a change of premise):
  - packet factor **0.330 / 0.333** (widths 16 / 32), fourth-order ratio 4.165 (expected 4.165);
  - stationary factor **1.0000**.
- **The 2/p law holds at three powers**, with no free parameter.

**Open.**
- A dynamical mechanism linking E/I to the segment rotation. The action-weighted mean frequency of
  the packet's field is the full shift (self-phase check: 0.01928 against 0.0192), not E/I.
- A derivation of the narrow-packet in-segment term.
- The exit-edge contribution is not derived either: ray theory misses it.

**Corrections.**
1. **The fccf291 reading** that K4 flips the q = 3 u(3) split sign is **corrected**. The positive split
   comes mainly from the in-segment narrow-width term: IN +0.0069 against OUT +0.0008.
2. **The wording that E3 required zero in the AFTER region** (`ampA_REGIONS_PREDICTIONS.md`, 000deb4)
   is **corrected**. E3 covers potential acting after the whole packet has passed the last segment. It
   does not cover the region downstream of the segment while the packet's tail is still inside it.
   Ray theory predicted zero there, and that prediction failed.
3. **The request's expectation that E/I reduces to the local frequency for a stationary wave was
   wrong.** For a nonlinear wave, ℰ/𝒜 ≠ Ω because 𝓛 ≠ 0 on-shell. The stationary factor 1 comes from
   the flux ratio.

**Disclosures.**
- The recorded (A′) slopes were known before every derivation.
- Model outputs were seen before each commit.
- From 8b61310 onward, tolerances were set after seeing the model numbers.
- Two bugs were fixed before 8b61310, after its first outputs:
  - a non-unitary Born term at A = 10⁻³, now run at 10⁻⁸ and scaled;
  - arccos precision in `model.angle`, now 2 arcsin(\|â − b̂\|/2).
- Readout times are the recorded protocol values.
- The separated-segment geometry and the width scan are ours.
- The energy-per-action (2/p) and E/I candidates are yours.
- The first regions launch was stopped at the background time limit with nothing saved. It was rerun
  unchanged, with incremental saving.
- The logged "mean \|u\| in window" in the power runs reads only the first complex component. No result
  uses it.
- The regions direction check (`ampA_regions_posthoc.py`) is post hoc.

**On P9 (a fact, not a change of premise):** the gate residue's size factor depends on the well's
power as 2/p. So the P9 choice is measurable in a realisation: 2/3 for (A′), 1/2 for a smooth force
such as a pendulum's, whose leading nonlinear term is quartic. The factor does not depend on the
term's sign.

## 6z. The u(3) platform benchmark: the gap diagnosis was a readout-timing error (2026-11-12)

**Script:** `04_scripts/platform/phi_gauge_u3_working.py`. Readout moved from t = 180 to t = 300; the
script was re-run (`shape_zero_tests/phi_gauge_u3_working_output_t300.txt`, with a gap scan).

**The old diagnosis** (§2 item 4; MODEL_SPEC §7 "Step 8 is not cosmetic"; the script's header):
the Abelian control grew with the inter-segment gap (0.0169° at 20 sites, 29° at 40, 62° at 60) because
"the prediction has no free-evolution operator between segments". So the gap was set to 20 sites and
recorded as a requirement: "the inter-segment gap must be short".

**Why it was wrong.**
- A segment-free stretch of lattice acts identically on every internal component. So the missing
  free-evolution operator cannot move the Bloch vector, and the gap cannot matter by itself.
- What the gap changes is when the packet clears the second segment. The packet starts at site 20
  with v_g ≈ 0.482. At t = 180 its centre is at about site 107, so at the wider gaps its trailing part
  is still inside the second segment when the state is read.
- Corrected control (same axis, strengths 0.15/0.10, both orders) at κ = 0.5:

  | gap | control, t = 180 | control, t = 300 | ordering split, t = 300 |
  |---|---|---|---|
  | 20 | 0.0137° | **0.0001°** | 65.1124° |
  | 30 | 1.137° | **0.0002°** | 65.1125° |
  | 40 | 36.21° | **0.0004°** | 65.1122° |

- The result is gap-independent once the readout is late enough.

**Corrected record at t = 300, gap 20:**
- Abelian control 0.0001°.
- sim vs prediction: 0.2831° / 0.2831° commuting, 0.5996° / 0.5996° non-commuting.
- Ordering splitting **65.1124° measured, 64.9712° predicted** (formerly 65.1166° / 64.9712°, "65.12°").
- Drift 5×10⁻⁷.
- The 62° (gap 60) and 29° (gap 40) values are kept as recorded; they were not re-run.

**How it was caught.**
- The correction (packet not cleared at t = 180) came in a review on 2026-11-12.
- It was confirmed here by re-running the script at both readout times and three gaps (table above).
- The same trap had already been found and fixed in `model.py`'s gate 7, which reads only after
  every segment window holds < 10⁻⁶ of the packet (MODEL_SPEC §3 and §4d.1, trap 6). The platform
  script kept its fixed readout time, and its "gap must be short" explanation was never tested
  against a later readout.

**The recurring failure mode.** A fixed readout time silently assumes the packet has left every
coupling region; with a fixed time, changing the geometry changes what is being read.

**Documents updated** with dated notes, old numbers kept: README §5, MODEL_SPEC (§3: the recorded-results
list, the "Not re-run" list and the §6b-label notes; §6b rows 7–8; §7 table and "Step 8"), INPUT_LEDGER §2b2, PREMISE_LEDGER C25,
§2 above. `model.py`'s and the archived models' module docstrings still carry the old "65.12° vs
64.97°" line (code comments, not documents; unchanged).

## 6aa. The octonion cover note's "theorem awaiting proof" withdrawn (2026-11-12)

`01_source/cover_notes/octonion_program.md`, Addendum 2.

**The original text** called the 48/48 role-colouring census "a numerically established theorem
awaiting proof": of 128 Fano-line orientations exactly 16 give valid normed algebras, and all 48
proper role colourings induce valid octonion multiplications, 3-to-1 onto those 16. Its closing
question asked whether "the role-coloring characterization of valid orientations" is known.

**Why it was wrong to present it so.**
- **The 16-of-128 count is classical.** There are 480 octonion multiplication tables: 30 labellings
  of the Fano plane on seven points (7!/168), times 16 valid orientations each.
- **Its structure is elementary.** Negating one basis element reverses the orientation of the three
  lines through that point. So the valid orientations form a coset of the GF(2) span of the seven
  point-stars, a 16-element subspace (checked: the span has exactly 16 elements).
- **The role-colouring correspondence** is plausibly forced by how proper role colourings are
  constructed. It does not stand as an open theorem.

**Change.** Addendum 2 now states the classical count and the coset structure, and **withdraws the
correspondence as a research ask**. Question (b)'s closing sentence was removed with it. The census
numbers themselves (16 of 128; 48 colourings, 3-to-1) are unchanged.

## 6ab. "Colour and isospin are transverse halves" — particle labels withdrawn (2026-11-12)

**Where.** README §5, AUDIT ("What is established"), C1S2 (the u(2)/m/su(3) table and the sentence
after it).

**What stays.** The mathematics:
- su(3) = u(2) ⊕ m;
- m is not a subalgebra, and [m, m] ⊆ u(2), so the split is a symmetric space;
- dim m = 4 = dim ℂP²;
- residuals 3.7×10⁻¹⁶ and 1.1×10⁻¹⁵ as stated in C1S2.

**What was withdrawn.** The labels "isospin" for the u(2) and "colour" for su(3), and the reading
"colour and isospin are transverse halves of one object, not independent factors needing a common
container".

**Why.**
- In the Standard Model, weak isospin SU(2) is **not a subgroup** of colour SU(3). The two are
  commuting, independent factors of SU(3) × SU(2) × U(1).
- A u(2) sitting inside su(3) is the **flavour-isospin** pattern (as in SU(3)-flavour ⊃ SU(2)-isospin),
  not the weak gauge factor.
- The label also **conflicted with this repository's own result**: passivity gives u(n) at node size
  n, so u(2) and u(3) arise at **different node sizes** (n = 2 and n = 3; README §5, "All three gauge
  factors from one theorem"), not one inside the other.

**Not changed here** (outside the three documents named): MODEL_SPEC's two ℂP² rows, which still
call ℂP² "the colour–isospin coset".

## 6ac. Passivity plus J at D8 contains no G₂ action, only its su(3) part (2026-11-13)

**Script:** `04_scripts/session/d8_passivity_targets.py` (output:
`shape_zero_tests/d8_passivity_targets_output.txt`). Octonions from the lines (1,2,4), (2,3,5),
(3,4,6), (4,5,7), (5,6,1), (6,7,2), (7,1,3); J = L_e1. Every value below was run and confirmed
before being written here.

**Recorded values re-derived** (MODEL_SPEC §3, "Second route, agreeing"; §9, the D8 two-generator row):

| quantity | value |
|---|---|
| symmetric 8×8 (passivity alone) | dimension **36** |
| symmetric, commuting with J | dimension **16** |
| also commuting with the projector onto span{1, e₁} | dimension **10** |
| ‖[R_e1, L_e1]‖ (Frobenius) | **0** |
| ‖[R_e1, L_e2]‖, and for every e_b with b = 2…7 | **4.0** |

**New result.**
- The transport algebra of the J-compatible class is u(4): the antisymmetric 8×8 matrices commuting
  with J, dimension **16**.
- The derivation algebra of the octonions is g₂: the nullspace of D(xy) = D(x)y + xD(y), dimension
  **14**.
- Their intersection has dimension exactly **8** (rank of the stacked bases: 22 = 16 + 14 − 8).
- The intersection is **su(3), the stabiliser in G₂ of the unit defining J**. Reason:
  [D, L_e1] = L_(D e1), so a derivation commutes with J exactly when it fixes e₁. Checked: the
  stabiliser has dimension 8, commutes with J to 1.9×10⁻¹⁵, annihilates span{1, e₁}, and acts on
  ℂ³ = span{e₂…e₇} with zero complex trace.

**Consequences.**
- Passivity plus J-compatibility contains **no G₂ action**, only its su(3) part.
- Imposing J-compatibility at D8 is **the same act as selecting a unit**. So the u(3) factor follows
  from the J premise and needs no separate unit choice.
- The lattice **cannot carry the full octonionic structure** while J-compatibility holds.

**Scope (checked, not asked for).** The second and third statements assume J is multiplication by a
unit.
- J = R_e1 gives the same intersection, dimension 8.
- `model.py`'s block J, written in this script's labelling of the units, is not an octonionic
  multiplication, and its intersection with g₂ has dimension **3**. This agrees with the §9 row's
  finding that 𝕁 is not an octonionic multiplication "in the model's present identification" (an
  unrecorded labelling choice).
- So "no G₂ action" holds in every case tested. "J-compatibility = selecting a unit" holds when J is
  identified with multiplication by a unit, which the present model identification does not do.

**Status of Phase 2.1** (BUILD_CHECKLIST): answered, by target — README §9, AUDIT, BUILD_CHECKLIST 2.1.

## 7. Recurring failure modes

Each has produced at least two errors in this programme.

1. **A number written in prose rather than emitted by a script.** → κ = 0.30.
2. **An uncalibrated instrument.** → κ = 0.0305; four estimator failures in one
   session, two caught only by external reruns.
3. **A control that cannot fail.** → the first u(3) control ran the identical
   spec twice.
4. **One sample read as the system.** → a single Hénon–Heiles initial condition
   reversed the conclusion; a single trajectory reported line spectra at every
   energy.
5. **A relative-only rank threshold.** → rank 67 against a true 22; spurious
   associator spans at dimensions 1 and 2.
6. **Lookup by whichever terms occurred to the searcher.** → u(3), the
   cone-at-D8, the Hénon–Heiles scope limit. This is what `CLAIM_INDEX.md` exists
   to fix.
7. **A positive result filed inside a retraction.** → the holonomy result and the
   intrinsic-torsion replacement.
