# MODEL SPEC — the machine, assembled

**What this is.** The buildable core, in build order, with every piece traced to
its source and its script. Not a research record — that is `PROVENANCE.md` and
the layered documents. This is what you type.

**Sorting rule used:** a piece is here if it **changes the code you write**.
Everything else is in the research record.

**Notation — overloaded symbols (added 2026-09-25; nothing renamed).** Three
letters carry two meanings each in this document. Read each section with the
meaning listed for it (`03_current/SCALE_SCOPING.md` §1b).

| symbol | meaning | sections using it |
|---|---|---|
| **κ** | intra-node **gyroscopic ratio**, F = κ𝕁v (`INPUT_LEDGER.md` §2d #3; `model.py` KAPPA) | §2, §3, §4b.1, §7 (build step 3) |
| **κ** | the **A² coefficient** of the pinned asymmetry, \|Δω\| = 2cβ sin k·[1 + κA²] | §4c.0, §4c.4b, §4d (gate notes), §4d.1, §5, §5b–§5b.7, §6b (gate 6), §7 (build step 5), §9 |
| κ_ℏ | the ℏ-scale constant in the §9 fibre-scale row | §9 only |
| **c** | inter-node **elastic coupling**, F = c(x₊ + x₋ − 2x), c = 1 in every script (`INPUT_LEDGER.md` §2d #6) | §1–§3, §4b, §5, §5b, §6b, §7 — every force law and dispersion relation |
| **c** | the **speed of light**, set to 1 for dimensional arithmetic | §4c (table, α = e²/ℏc), §4c.0, §4c.3, §4c.4 |
| ~~**β**~~ **ζ** | **cone deficit** of the D2 arena (`INPUT_LEDGER.md` §2d #2) — **renamed β → ζ, 2026-09-25**, so this collision is resolved | §0 |
| **β** | **lattice gyroscopic coupling**, βc(v₊ − v₋) — the synthetic U(1); β = 0.05 in the κ scripts, no derivation (`INPUT_LEDGER.md` §2d #7) | §3, §4b.1, §4b.2, §4c.4, §5, §5b, §6b, §7 |
| ~~**β**~~ | ~~**ambiguous**: §4c.4 calls the lattice coupling's "charge" β and cites the ledger's §2d, whose β is the cone deficit~~ **corrected 2026-09-25** — §4c.4 now says the lattice β is not the cone deficit | §4c.4 |

---

## 0. State

A node carries a point on the **cone**: a mass/radial coordinate and a shape/
angular coordinate.

    node state  =  (m, sigma)      m in R+ , sigma on the angular fibre

This resolves what looked like a conflict between the rung and platform state
spaces. The rung's flow preserves |psi| — that is the **shape** being unit. The
platform's node is an unbounded displacement in a phi-well — that is the
**radial** coordinate. Different coordinates on one object, not competing
descriptions.

| rung | angular fibre | node size n | real dim |
|---|---|---|---|
| D2 | S¹ | 1 | 2 |
| D4 | S² structure sphere → ℂ² | 2 | 4 |
| Rank 3 trimer | ℂ³ | **3** | 6 |
| D8 | S⁷ → ℂ⁴ | 4 | 8 |

**Source:** Formal Proofs §2.3 (the cone is forced at D2 — the centrifugal
barrier *is* the void repulsion, g = L²/2, eliminated in favour of a conserved
quantity of the state's own motion), §8 (HK convexity, the π/2 horizon).
`cone_vertex.py` closes the span: *"zeta is the cone's deficit and O is the
octonionic sector"* — a **D2-to-D8 observable**. (cone deficit renamed β → ζ on 2026-09-25; β now denotes only the lattice gyroscopic coupling).

---

### 0a. The cone — REPAIRED. It lives in the node, and it holds.

**An earlier version of this section flagged the cone as a foundations gap.**
That was wrong twice over, and the correction came from reading the ladder's
own history (the D2 rung) before testing anything at q = 3.

**What the cone is.** The D2 rung (`z1_d2_rung.py`) is a single degree of
freedom z ∈ ℝ² in its own plane — V = δ|z|²/2, L its angular momentum. The cone
is the statement that flat kinetic energy on ℝ², written in polar coordinates,
*is* the cone metric ds² = dr² + r²dθ², and the centrifugal term
V_eff = V + L²/2r² *is* the void repulsion with g = L²/2. **It is a statement
about one node's internal configuration space — not about the lattice.**

**The rung verifies it:** r\* = √L to four digits (1.00005 vs 1.00000), the
radial:angular ratio 2.04 (universal 2:1), and the turning point exact
(0.134464, 0.335186, 0.597908 at L = 0.2, 0.5, 0.9), with L = 0 reaching the
origin.

**The model node inherits it.** At n = 1 the node's internal space *is* ℝ².
In the linear limit the node reproduces D2's turning points to three digits
(0.133750, 0.334371, 0.601867) with L conserved to **6×10⁻⁹**.

**The φ-well's nonlinearity is anisotropic, and it does not matter where the
model runs.** C1's own `phi_gauge_chiral.py` uses −(√5·u + u∘u) with an
**elementwise** square — not rotationally invariant in the internal plane, so
Noether does not strictly apply. But the anisotropy scales with amplitude:

| amplitude r₀ | r_min/r₀ | L relative drift |
|---|---|---|
| 1 | 0.048 | 3.07 |
| 10⁻¹ | 0.496 | 3.2×10⁻² |
| 10⁻² | 0.4996 | 3.0×10⁻³ |
| **10⁻³ (platform)** | **0.5000** | **3.0×10⁻⁴** |

**At the platform amplitude the cone holds to 3×10⁻⁴.** It breaks only at
\|u\| ≳ 0.1. [**Superseded in the J sector, 2026-09-26:** the adopted radial node form (A)
is isotropic, so the internal-plane rotation is an exact symmetry at every amplitude
(§1a). The table above is the elementwise form's, kept as its record.]

**Why the earlier null was wrong.** It tested a packet circulating through
*space* on a 3-D lattice — the wrong object — at amplitude 1 — the wrong
regime. Neither is what the cone claims.

**Standing:** the cone state of §0 is the node's own configuration space,
derived at D2 and inherited by the model in its operating regime. Not an
imported particle-mechanical assumption.

## 0b. Normalisation — what fixes the constants, and what cannot be fixed

**The model has no scale of its own.** All five selection principles are
dimensionless: existence is a posit, conservativity says a quantity vanishes,
persistence is a topological condition on an orbit, minimality and plurality are
counts. Rescale every quantity and all five read identically, so no quantity
derived **from this principle set alone** carries a unit.

**SCOPE — read this before treating it as a wall.** That is a statement about
what the current principle set produces. It is **not** a statement that adding a
dimensionful input is illegitimate. Newton did not derive G; the Standard Model
takes nineteen parameters. A theory that posits a scale and then gets the physics
right is a derivation in the sense that matters.

**The test that separates derivation from fitting is countable**, and it is the
same one already used for anomaly cancellation in `INPUT_LEDGER.md` §3:

> Count the **independent conditions** the model imposes against the **free
> parameters** it takes. Conditions > parameters, and all satisfied, is evidence.
> Conditions ≤ parameters is fitting.

Anomaly cancellation passes it: five hypercharges, three independent linear
conditions plus one cubic, and the Standard Model assignment satisfies all four.

So the productive question is **not** "which values are forbidden." It is: **what
is the minimum set of dimensionful inputs, and does the model's output
overdetermine them?**

Every output is correspondingly a pure number: harmonic ratios 1, 2, 3; orbit
constants 2 and 6; ‖c‖² = 42; 16 of 128; dim Der = 14; Casimirs 0, 1/3, 4/3,
5/6; sin²θ_W = 3/8; multiplicities 1, 3, 3̄; block multiplicity 4 at every level
above 8.

**What fixes the constants that do appear.** The unit satisfies 1·1 = 1, which
with the composition law forces **|1| = 1**. That single normalisation fixes both
orbit metric scales — **2 at D4** and **6 at D8** — which were at one point
recorded as free and are not. G₂ is likewise *defined* as the stabiliser of the
unit. The unit is not a convention chosen for convenience; it is what the
construction's symmetry group is built around.

**Consequence for the build.** Every quantity the model produces is a **ratio**.
Nothing internal sets a metre, a second or a joule, so:

- the coupling constants 2 and 6 are **forced** and need no input
- ω, and any length or energy scale, must be **posited or matched to a
  measurement** — they do not follow from the five principles
  (`INPUT_LEDGER.md` §2d)
- **a dimensionful prediction claimed as following from the principles alone is
  an error**; a dimensionful prediction following from the principles *plus a
  stated input* is ordinary physics, and is judged by the conditions-versus-
  parameters count

**Under inversion x ↦ 1/x, 0 and ∞ exchange and 1 is the fixed point.** A theory
with no scale of its own is one written entirely at that fixed point, which is
why it produces pure numbers and nothing else. Note also that 0 × ∞ is
**indeterminate** — three sequences with the same limits give products 1, 0 and
∞ — so no limiting argument from either boundary determines a finite value.

---

## 1. On-site force

    F_onsite(x) = -(x^2 - x - 1)

Fixed points at the golden-ratio roots. **phi is in the force law itself**, not
decoration — the linearised stiffness is sqrt(5) and the packet oscillates about
PHI = 1.618034.
[**CORRECTED 2026-09-26 (§1b):** "φ is in the force law itself, not decoration" is a
**coordinate artifact**. Any quadratic force with two real roots is unit-equivalent to this
one: x = y + ½ gives −(y² − 5/4), and rescaling y and t gives −(z² − 1). The well
contributes **zero** dimensionless parameters; the stiffness √5 and the roots φ, −1/φ are
the coordinates in which it is written. This agrees with the v5.3 spec's own S2 verdict
that "the numerical value √5 is decorative in the dynamics layer" (`shape_zero_v5-3.txt`).]

**Script:** `phi_gauge_nonlinear.py`. **Present in all 7 platform files.**

### 1a. The node form — the φ-well at a dimer node (ADOPTED 2026-09-26)

The φ-well above is a scalar force. At a **dimer node** (the J sector, ψ = u₀ + iu₁ per
dimer) it can be applied in three ways, and the choice matters beyond linear order:

| node form | force per dimer | phase conservation at all orders | persistence as bounded motion (Formal Proofs, Principle (Persistence)) | the D2 rung's isotropic, origin-centred node | keeps κ\* |
|---|---|---|---|---|---|
| **elementwise** (`model.py` until 2026-09-26; the platform's "per-component phi restoring force") | −(√5u + u∘u) per real component | **no** — linear order only: at κ\* the ψ\*² term converts a-waves into the opposite chirality (§3, "CORRECTION"; R1, slope 0.991 × rA²) | **no** — the per-component potential √5u²/2 + u³/3 is unbounded below past the saddle u = −√5; a node **escapes above energy 1.863 per component** (5√5/6 [**2026-09-26:** in invariant form E/K³ = 1/6 for any quadratic well; 1.863 is 5√5/6 in the model's units, §1b]; a node launched with kinetic energy 5 escaped at t = 3.5, `shape_zero_tests/ring_spectrum.py`) | **no** — origin-centred but anisotropic (§0a) | yes |
| **(A) radial, per dimer** — ~~ADOPTED~~ **SUPERSEDED 2026-09-27 by (A′)** | −(√5 + \|ψ\|)ψ, i.e. V = √5r²/2 + r³/3, r = \|ψ\| | **yes** — U(1)-equivariant; phase charge conserved at every order (drift 2×10⁻⁷, RK4); R1's conversion vanishes (9.9×10⁻¹⁷ A) | **yes** — V ≥ 0 and confining at every energy (max \|u\| = 1.67 in the same test) | **yes** — isotropic, minimum at the origin, linear part the D2 quadratic confinement with δ = √5 | **yes** — the linear part is unchanged |
| **(A′) radial, whole node** — **ADOPTED 2026-09-27** | −(√5 + \|ψ\|)ψ with \|ψ\|² = Σ_j \|ψ_j\|² over all n complex components, V = √5r²/2 + r³/3 | **yes** — U(n)- (indeed O(2n)-) invariant; charge drift 7×10⁻⁷ at amplitude 0.3, as (A) | **yes** — V ≥ 0; a node with kinetic energy 5 stays within \|u\| ≤ 1.56 (n = 2), 1.23 (n = 3) | **yes** — fully isotropic; = (A) at n = 1 | **yes** — the linear part is unchanged |
| **(B) ring** — the well on x = \|ψ\|, minimum on \|ψ\| = φ (§0's "radial coordinate" sentence read literally) | −(x² − x − 1)ψ/x | yes (U(1)-symmetric) | yes (bounded, max \|u\| = 4.84) | **no** — minimum on a ring; the origin is not an equilibrium (unit outward force), so L = 0 motion cannot reach it | **no** — the phase mode is massless (acoustic, v² = c√5/(√5 + κ²)); no chirality branches |

**Only (A) satisfies all four.** **This choice was made by the principles alone**
(phase conservation, persistence as the Formal Proofs define it, the D2 rung) plus
keeping the already-derived floor κ\*; no physical criterion outside the model was
used, so the selection rule below was not needed for it. Scripts and tests:
`shape_zero_tests/radial_model.py`, `persist_radial.py`, `ring_model.py`,
`ring_spectrum.py`, `radialA_tests.py`.

**Selection rule (method).** The model's principles decide first. Where they leave a
choice open or unclear, the option that leads to known physical structure is selected;
where neither does, a chosen value from known physics is used. Any choice made this way
is recorded as "selected by physics" — an input, not a derivation — and any fact used in
making it cannot afterwards be counted as a prediction or as evidence for the model. The
physical criterion must be written down before options are compared.

**ADOPTED 2026-09-27 — (A′), the φ-well on the whole node's radius, under the selection rule.**
(Tests: `shape_zero_tests/nodewell_test.py`, `nodewell_criteria.py`; predictions committed first,
8d5a507; runs 337a509.) **The four criteria above and the principles do not decide between (A) and
(A′)**: both conserve phase at every order, both are bounded, both are isotropic and origin-centred
(identical at n = 1), both keep κ\*; passivity and J-compatibility are stated for couplings and say
nothing about the on-site potential. **The choice rests on two things:**
1. **§0's cone reading.** "A node carries a point on the **cone**: a mass/radial coordinate and a
   shape/angular coordinate … The platform's node is an unbounded displacement in a phi-well — that
   is the **radial** coordinate." `model.cone_split` defines that radial coordinate over the whole
   node (m = \|u\|²). (A′) is the φ-well on that coordinate; (A) is not.
2. **A physical criterion, stated under the selection rule:** *an on-site self-interaction must share
   the symmetry of the gauge class acting on the node.* (A) is invariant only under U(1)ⁿ and carries
   a preferred split of the node into dimers that nothing forces; gate 7's segment rotations change
   its potential Σ\|ψ_j\|³/3 by 4–26% (n = 2, 3), while (A′)'s is unchanged to 10⁻¹⁴. **This criterion
   was written after the comparison ran.** It does not use the gates' improvement as its reason; per
   the selection rule, what it selected (the absence of self-precession below) cannot be counted as
   evidence for the model.

**Consequences.**
- **The first-order self-precession vanishes**: the local frequency shift \|ψ\|/(2ω + κ) is common to
  all components. Gate 7's Abelian floors fall from 0.160 / 0.096° to 0.000° (5×10⁻⁵, 1.5×10⁻⁴);
  the per-order errors return to the single-carrier values (0.13 / 0.28°, 0.40 / 0.27°).
- **P-3's rate is exactly zero** for a plane wave of any internal state (an exact solution): measured
  10⁻¹⁸–10⁻¹⁹ against 0.006–0.029 under (A) — recorded in `shape_zero_predictions_v1.md` as a
  **prediction of absence**.
- **The slice-precession work (§4d) and gate 7's slice floor prediction belong to form (A)**; under
  (A′) gate 7's floor criterion is floor < 0.01° (its linear prediction, 0).
- **New certification slopes** (degrees per 10⁻³; both q = 1 and q = 3 CERTIFIED; intercepts
  unchanged; `certify_gates_output_nodewell.txt`, `certify_gates_slopes_nodewell.json`):
  q = 1 floors 0.00004 / 0.00014, per-order 0.016 / 0.013 (u(2)) and 0.013 / 0.017 (u(3)), split
  −0.0044 / +0.0169; q = 3 floors 0.00019 / 0.0016, per-order 0.011 / 0.0076 and 0.015 / 0.024, split
  −0.0095 / +0.0076 (form (A)'s: §4d, "Measured slopes").
- **Misses (predictions of 8d5a507):** the split slopes fell only **1.5–6×** (≥ 10× predicted); the u(3)
  split slope **changed sign** at both q; the q = 3 u(3) per-order slope is **0.024** (≤ 0.02
  predicted); q3_gate deviations at 10⁻³ are **0.011–0.020°** (≤ 0.01° predicted). A remaining
  amplitude-proportional effect, ∝ A·g, survives — open (§9).
- **[TRACED 2026-09-29 — anomaly A, half explained** (PROVENANCE §6x; PREMISE_LEDGER C52; predictions
  committed before any run, c9297a1).] **The linear-in-A gate residue comes entirely from (A′)'s
  non-analytic force.** With the diagnostic force −(√5 + \|ψ\|²)ψ (`SZ_J_WELL=smooth`, a diagnostic
  only, not a change of premise) every certification slope vanishes (≤ 1×10⁻⁵ per 10⁻³, against the
  committed < 0.001), every intercept is unchanged, and the residue scales exactly as A²
  (successive-difference ratio 4.00 in all 16 cases, against 2.00 for (A′) — a **post-hoc** check).
  The link-sector angle law δθ_j = g h_j δω/(1 + (gωh_j)²), δω = ⟨\|ψ\|⟩/(2ω + κ), with no new
  parameter, gets the order of magnitude and **3 of 4 split signs**, but at q = 1 the measured slopes
  are about **0.57×** the predicted per-order slopes (0.53–0.60) and **0.30×** the predicted u(2)
  split; it gets the **q = 3 u(3) sign wrong** (−0.0120 predicted, +0.0076 measured) and does not
  produce the q = 3 u(3) AB/BA asymmetry (0.0136 / 0.0136 predicted, 0.0153 / 0.0236 measured). **An
  unidentified first-order mechanism remains open** (§9). Disclosures: the (A′) values were known
  before the derivation; the pass tolerance was set after seeing the predictions.
- **[ACCOUNTED FOR 2026-10-01 — anomaly A: accounted for empirically, with no free parameter; mechanism
  open** (PROVENANCE §6y; PREMISE_LEDGER C54; every test with predictions committed first).]
  **Two first-order mechanisms:**
  - **the per-direction angle law** above;
  - **K4, the shared radius acting on eigen-channels displaced by their group delays** before a later
    segment.

  Together they give the direction of every first-order Bloch-vector change (cosine 0.965–0.991, all 8
  cases). They overstate its size by a factor that is **not** a modelling artefact: it is the same for
  a single segment and with the segments separated.

  **The 2/p law.** The size factor (measured/eikonal) depends only on the well's power p (potential
  ∝ \|u\|^p):

  | p | well | packet factor | stationary wave |
  |---|---|---|---|
  | 3 | (A′) | **2/3** (0.666–0.667) | **1** (0.9999) |
  | 4 | smooth diagnostic | **1/2** (0.498–0.500) | **1** (1.0000) |
  | 6 | \|ψ\|⁴ψ diagnostic | **1/3** (0.330–0.333) | **1** (1.0000) |

  The packet values are measured in the single-segment geometry at widths 8–32, each at its own order
  in amplitude (A, A², A⁴).

  **Identified with Whitham invariants.**
  - The averaged Lagrangian 𝓛 = ½(Ω² + κΩ − Q)a² − a^p/p gives action density 𝒜 = Da²/2 and
    on-shell 𝓛 = (½ − 1/p)a^p.
  - So energy per action is ℰ/𝒜 = ω_lin + (2/p)δΩ, where δΩ = a^{p−2}/D is the frequency shift the
    eikonal uses.
  - **The conserved totals E/I govern a localised packet** (factor 2/p, with the same envelope
    weighting ⟨F^p⟩/⟨F²⟩).
  - **The conserved fluxes govern a stationary wave**: energy flux/action flux = Ω exactly, factor 1.

  **Also measured:**
  - **A narrow-packet in-segment term** that ray theory does not capture: 29–50% of the total at
    x-width 3, whether or not the packet has transverse structure; 4–10% at width 8. It carries most of
    the positive q = 3 u(3) split.
  - **A small exit-edge contribution** from the region after the last segment, which ray theory also
    misses: 6–20% of the total, opposite to the main term.

  **Open:**
  - a dynamical mechanism linking E/I to the segment rotation;
  - a derivation of the narrow-packet in-segment term.

**Implemented** in `model.py`: `J_WELL = "node"` (default); **(A) stays available** as
`SZ_J_WELL=radial` (and the elementwise form as `SZ_J_WELL=elementwise`). Everything below and in §4d
about (A) is kept as written and is **superseded** for the model. [2026-09-29: `SZ_J_WELL=smooth`
(−(√5 + \|ψ\|²)ψ on the whole node's radius) added as a **diagnostic option only** — not a node form,
not a change of premise (anomaly A, above).]

**Implemented** [superseded 2026-09-27: (A′) is the default] in `04_scripts/session/model.py` (`J_WELL = "radial"`, default): the J
sector — every dimer node — uses (A); the **scalar β sector is unchanged** (per
component); the elementwise form is kept as an option (`SZ_J_WELL=elementwise`, with
`SZ_GATE7_READOUT=fixed` reproducing the earlier gate output exactly —
`shape_zero_tests/model_gates_elementwise_fixed_repro.txt`).

**Recorded with it:**
- **An isotropic cubic well cannot be analytic at the origin.** The only isotropic
  functions are functions of r² = \|ψ\|²; r³ = (r²)^{3/2} is not a polynomial in the
  components, so (A)'s force r·ψ is C¹ but not smooth at ψ = 0. A consequence: a
  multi-wave expansion of r·ψ has every harmonic order at the same power of the amplitude.
- **The D2 rung's own confinement is quadratic** (V = δ\|z\|²/2, `z1_d2_rung.py`); (A)
  matches it at linear order and adds the cubic r³/3, which comes from the φ-well, not from
  D2.
- **The φ-well remains an underived premise** (`INPUT_LEDGER.md` §2d, "Premise, not a
  parameter"; `03_current/PREMISE_LEDGER.md` P9). Adopting (A) chooses how the premise
  acts at a dimer node; it does not derive the premise.
- **What (A) changes:** the J-sector nonlinearity becomes **first order** in amplitude (a
  circular wave sees stiffness √5 + \|ψ\|; the elementwise self-phase shift is second
  order). Consequences: P-3 becomes Ω = A(cos χ − sin χ)/(2ω + κ) (confirmed,
  `radialA_tests.py`); the commuting-segment floor becomes a real 0.16° effect that
  survives the clearing readout and scales with amplitude (§4d, "Gate 7 under the radial
  well"); gate 7's prediction must include the self-precession.

### 1b. Scaling analysis — the independent dimensionless parameters (2026-09-26)

**The rescalings.** Every force term in `model.py` — √5u, cΔu, κ𝕁u̇, βc(u̇₊ − u̇₋),
c(W u̇₊ − W⁻u̇₋), C_r·mul(g, u̇) — is homogeneous of degree 1 in the displacement; only the
on-site nonlinearity (u∘u elementwise, \|ψ\|ψ in form (A)) is of degree 2. So two scalings
are free: amplitude, u = K w, and time, t = τ/√K (K = √5 the linear stiffness); length is
not, because the lattice spacing is one site. **Numerical check**
(`shape_zero_tests/scale_invariance.py`, `scale_invariance_output.txt`): the same run made
at K = √5, K′ = 2 (the z² − 1 form), 1 and 7.3, with the invariants below held fixed, gives
the same fields to 5×10⁻¹⁵–1.3×10⁻¹⁴ in every sector — radial u(2) lattice with gauge links
at κ\*, elementwise u(2), the scalar β sector, the n = 8 residual sector; changing c/K alone
by 20% changes them by 93% (control).

**The minimal independent dimensionless set:**

| invariant | value now | sector |
|---|---|---|
| **ĉ = c/K** | 1/√5 = 0.4472 | every lattice sector; cannot be scaled away on a lattice (a length unit only in the continuum limit) |
| **κ̂ = κ/√K** | κ\*/√K = 0.6498 | J sector (and the scalar sector when the gyroscopic term is on) |
| **β̂ = βc/√K** | 0.05/5^(1/4) = 0.0334 | scalar β sector |
| ~~**Ĉ_r = C_r/√K**~~ | — (0.05 in gate 11: 0.0334) | residual sector [**SUPERSEDED 2026-09-26:** C_r = 0 adopted for the coded coupling (§4b.1) — no longer a parameter] |
| **θ_ab** | chosen | D8 — a separate linear flow; a time rescaling leaves its frequency ratios unchanged. \|b\|/\|a\| is fixed at 1 (it would otherwise be a further parameter) [**2026-09-26:** acts only in the D8 derivation — the lattice realises no two-generator structure (§9)] |

**The lattice's invariants (updated 2026-09-26, C_r = 0 adopted):** **ĉ = c/K**, **κ̂ = κ/√K** with its floor κ̂ ≥ κ̂\* = 2ĉ/√(1 + 2ĉ), and **β̂ = βc/√K** (scalar sector). **θ_ab** acts only in the D8 derivation. The table is kept as written.

**θ_ab's observable in closed form (2026-09-26).** The generic D8 flow ψ̇ = ψa + bψ is linear, ψ̇ = Mψ with M = R_a + L_b antisymmetric. For unit imaginary a, b at angle θ its frequencies are exactly **{0, 2 sin(θ/2), 2}** (multiplicities: a 2-dimensional kernel, 2 sin(θ/2) twice, 2 once), so the frequency ratio is **1/sin(θ/2)** — 2 at 60°, √2 at 90°, φ at 76.345°, → 1 as θ → 180°. Confirmed for a fixed pair swept over θ and for random pairs, to 5×10⁻¹¹ (`shape_zero_tests/d8_closed_form.py`, `d8_closed_form_output.txt`). (INPUT_LEDGER §3.2.)

**Protocol settings, not physics:** the amplitude **A/K** (the nonlinear strength — the
nonlinear coefficient is absorbed into it), **ĝ = gc/√K**, k₀, the packet width, the
geometry, **T√K**, and the discrete choices **n** and **q**.

**The well contributes zero parameters.** Consequences: κ̂\* = κ\*/√K = 2ĉ/√(1 + 2ĉ) is a
function of ĉ alone; the elementwise escape barrier is E/K³ = 1/6 for every quadratic well.

**Unit equivalence, sector by sector** (the claim: the φ-well is unit-equivalent to every
quadratic-force well with two real roots, so φ and √5 are coordinate choices):
- **single scalar node — holds.** −a(x − r₁)(x − r₂), r₁ ≠ r₂ real, maps to z̈ = −(z² − 1)
  by a shift, an amplitude scale and a time scale (the sign of a by z → −z).
  [2026-09-27: **machine-verified for the single oscillator** — Prove2Me mission 8 proves
  this for every C² solution on ℝ, in both directions, with the transformation fixed
  before the solution; the golden-ratio well is its explicit instance. Coupled systems
  and the other sectors below are not covered by it.]
- **scalar β sector and the elementwise lattice — holds.** A uniform shift is a symmetry of
  every linear coupling term (the Laplacian of a constant vanishes; the velocity terms do
  not see it).
- **the radial node, form (A) — holds, more simply.** −(K + r)ψ has two coefficients, both
  removed by the scalings; its second root (r = −K) is unphysical, so the two-root
  structure is not even present.
- **the full lattice — holds.** φ and √5 are coordinates; the physics is ĉ, κ̂, β̂, Ĉ_r, θ_ab. [2026-09-26: with C_r = 0 adopted, ĉ, κ̂ (with its floor) and β̂; θ_ab acts only in the D8 derivation.]
- **The limit.** The equivalence needs the shift, available only where nothing else fixes
  the origin of x. In the ring form (B) the well acts on \|ψ\|, whose origin the U(1)
  symmetry fixes: three coefficients, two scalings, one invariant survives — the **root
  ratio −φ², which would be physics** in (B). (B) is not adopted (§1a).

**Every recorded φ, classified:**

| where | claim | verdict |
|---|---|---|
| §1 above; `shape_zero_v5-3.txt` l.100–101; PREMISE_LEDGER P9/K9; INPUT_LEDGER; SCALE_SCOPING §1b | fixed points φ, −1/φ; stiffness √5 = V″(φ); "φ is in the force law itself, not decoration" | **coordinate artifact.** What survives is V″(stable)/V″(saddle) = −1, true of every quadratic well; consistent with v5.3's S2 verdict ("√5 decorative") |
| §3 (CANDIDATE, ADOPTED); PREMISE_LEDGER C14 | κ\* = 2φ^(−3/2), "a consequence of K = √5" | **artifact.** It needs K + 2c = 2 + √5 = φ³, i.e. **K = √5 and the chosen c = 1**. Invariant: κ̂\* = 2ĉ/√(1 + 2ĉ) = 0.6498 at ĉ = 1/√5; in z² − 1 units κ\* = 0.9190 |
| `shape_zero_tests/jcompat_effects.txt` (no document) | at κ = 1, ω(π/2) = φ exactly; v_g = φ⁻³ | **artifact** of κ̂ = 5^(−1/4), ĉ = 5^(−1/2) |
| §1a; PREMISE_LEDGER C35; `ring_predictions.txt` | escape barrier 5√5/6 = 1.863 at u = −√5 | **artifact** in value; physics: E/K³ = 1/6 |
| §1a; `ring_predictions.txt` | (B) ring minimum at \|ψ\| = φ | **physics within (B)** (root ratio −φ²); (B) not adopted |
| §1a | (A)'s linear part is the D2 confinement with δ = √5 | **artifact**; δ is the unit |
| §3 ("β and c"); INPUT_LEDGER §2d #6; PREMISE_LEDGER K6 | c < 3√5/4 (1-D), √5/4 (3-D); c/√5 genuine | **physics as ĉ** (ĉ < 3/4, 1/4) — already recorded in invariant form |
| v5.3 l.135/140/153; the K-grid {√5/4, √5, 4√5, 16√5} (§3) | √5 in the dispersion and correction formulas; stiffness scans | **artifact** in form; a K scan at c = 1 is a ĉ scan |
| v5.3 l.157, "Where the golden ratio actually lives" | φ the fixed point of x = 1 + 1/x; Hurwitz's √5; the golden KAM torus; "endurance selects maximally irrational winding" | **survives rescaling in principle** (winding ratios are dimensionless) but **not a model result**: the model does not select φ (`HIERARCHIES.md`: "φ is not predicted"); S2b's +0.66 is a correlation with Diophantine badness in general; the Fibonacci argument is not dynamics. "The same √5" is a coincidence of normalisation — the stiffness equals √(discriminant) because the well is written as φ's minimal polynomial |
| `HIERARCHIES.md`; README; AUDIT | convergent denominators grow as φⁿ; golden-torus K_c = 0.971635 | **invariant number theory**, true of any noble winding; not a model output. K_c ≈ κ\* to four digits is a coincidence (κ\* depends on the chosen ĉ) |
| INPUT_LEDGER §3.2; C1S/D8_SYNTHESIS §7 | φ attainable near 76° of the a–b angle | **invariant; correctly recorded** as "attainability is not selection". No script in the repository performs the sweep — prose only [2026-09-26: the ratio is exactly 1/sin(θ/2); the recorded 23.9 at 5° is corrected to 22.93, a T = 600 resolution artifact (`shape_zero_tests/d8_angle_readout.py`; INPUT_LEDGER §3.2)] |
| v5.3 l.13–19, 74, 108–109, 200 | φ-governed recursion, universal attractor | **no dynamical content** to test |
| `shape_zero_predictions_v1.md`; Prove2Me | none | **no φ** (predictions_v1: they hold for any lattice in the model class) |

Not φ, despite the symbol or digits: the G₂ 3-form φ, the HK coordinate φ in the spec,
phase angles φ₀/φ_π, and "s = 0.618" in the κ⁴ files (a packet fill factor).

### 1c. The continuum limit — κ a rotating frame, β a moving frame (2026-09-27)

**Status: derived, then checked — not predicted.** No predictions were committed before the
derivation; the checks (`shape_zero_tests/continuum_checks.py`, output
`continuum_checks_output.txt`) were written after it.

**κ is a rotating frame — Larmor's theorem, exact on the lattice at all orders.** In the J
sector without links, write ψ(t) = e^{μt𝕁} φ(t) with μ = κ/2. The gyroscopic term cancels,
and φ obeys the same lattice with **κ = 0 and K → K′ = K + κ²/4**, at every order in the
amplitude, whenever the force commutes with the rotation: the elastic term and K always, and the
well for node forms **A′ and A**. Check: both systems integrated with `model.py`'s own force
(amplitude ≈ 1, n = 2, q = 1 and 2, T = 20) agree at RK4 accuracy — 1.4×10⁻⁸ (A′, q = 1),
falling ×16 per halving of dt. **Control:** the old elementwise form, which does not commute with
the rotation, fails (error 1.9 at q = 1, 1.1 at q = 2, independent of dt).

- **The lab-frame action** is a complex scalar at **chemical potential μ = κ/2**:
  L = ½\|(∂_t − μ𝕁)ψ\|² − ½c\|∇ψ\|² − ½(K + μ²)\|ψ\|² − ⅓\|ψ\|³, with **wave speed √c** and
  **mass² K + κ²/4** (in the rotating frame the dispersion is Ω² = K′ + ck² at long wavelength).
  Under A′ the rotating-frame theory is O(2n)-symmetric — it contains no 𝕁; the complex
  structure is the rotation plane of the frame (§2, "selected, not chosen").
- **In the J sector without links, κ̂ enters only through ĉ′ = ĉ/(1 + κ̂²/4)**, the one
  dimensionless lattice number of the rotating-frame theory. κ is physical **only through the
  links** (in the rotating frame a uniform link c W(v₊ − v₋) acquires a static position coupling
  cμW𝕁(w₊ − w₋), and at fixed frequency its Peierls angle depends on the lab frequency) **and
  through J-breaking terms**, which rotate at κ in that frame. The κ floor (§3, "CANDIDATE",
  "ADOPTED") is their no-resonance condition: an a-wave at k₀ reaches the b-branch at equal lab
  frequency iff κω_a ≤ c(1 − cos k₀) — the recorded closed-iff rule, agreeing at all 3600 points
  of a 60 × 60 (κ, k₀) grid. The Larmor splitting ω_b − ω_a = κ is the frame's 2μ.
- **A κ gradient pushes the two branches apart (derived and measured 2026-09-27).** For a static,
  site-dependent κ(x), the rotating-frame reading holds locally. Each branch's frequency is
  ω_{a,b}(k, x) = ω_rot(k, x) ∓ κ(x)/2, with ω_rot = √(K + κ²/4 + Q-part) and group velocity
  ck/ω_rot. So a packet at rest feels
  - **an opposite force on the two branches:** a_a − a_b = c·κ′/ω_rot;
  - **plus a common part:** −c·κκ′/(4ω_rot²) each, from κ entering ω_rot.
  - The a-branch moves toward larger κ. In measured quantities:
    **a_a − a_b = c·∂ₓ(ω_b − ω_a)/ω̄**, with ω̄ = (ω_a + ω_b)/2.
  - It is the electric-field analogue, with the two branches as opposite charges.
  - **Measured on `model.py`'s own force law** (node form A′, n = 1, q = 1), with only κ made
    site-dependent and no links: at κ\*, κ′ = 4×10⁻⁴, a_a − a_b = 2.538×10⁻⁴ against
    2.544×10⁻⁴ (−0.23%) and the common part −3.915×10⁻⁵ against −3.931×10⁻⁵ (−0.4%).
    Both are exactly reversed for κ′ < 0, the κ′ = 0 control is at zero, and energy drift is
    ≤ 10⁻⁶.
  - Predictions were committed before the run: branch `natural-physics`,
    `natural/KGRAD_HYPOTHESIS.md` (0b12001). Script: `shape_zero_tests/kgrad_test.py` → `kgrad_test_output.txt`.
  - **This is not an adaptation.** It uses `main`'s force law, with κ(x) as a configuration —
    like the stiffness bumps of joint #5.
  - **Not independent.** It follows from the Larmor splitting (census row 5) holding locally, plus
    ray kinematics, plus the band curvature c/ω̄. It is recorded as a **verified consequence**
    (UNIVERSAL_RELATIONS row 12) and does not raise the strict-prediction count (PROVENANCE §6t).

**β is a renamed coupling at long wavelength** (scalar sector).
- **At fixed frequency, exactly on the lattice, a Peierls phase growing with frequency:**
  ω² = K + 2c − 2c√(1 + β²ω²) cos(k + arctan βω) (residual 3×10⁻¹⁵) — the "synthetic U(1)"
  of `model.py`, with a charge proportional to frequency.
- **In the continuum, a uniform drift:** L = ½(u̇ + V u_x)² − ½s²u_x² − ½Ku² with **V = βc** and
  **s² = c + V²** — Klein–Gordon in a uniformly flowing medium, **a removable Galilean boost**:
  ω = Vk + √(K + s²k²), matching the lattice to 1.2×10⁻⁶ at k = 0.05 (departures fall about
  ×10 per halving of k). The **Mach number V/s = V/√(c + V²) is always below 1** (0.050 at
  β = 0.05, c = 1), so no horizon can form, even for a β varying in space. The frame reading holds
  for any local nonlinearity.
- **β is physical only relative to structures fixed to the lattice** — the lattice itself (sin k
  in place of k), bumps, boundaries.

**ĉ becomes a unit — the healing length ξ = √(c/K′) — only in a continuum the model does not
operate in.** In that limit ĉ′ survives only as the lattice spacing in units of ξ, in the
irrelevant k⁴ term (confirming the table above: "a length unit only in the continuum limit").
At the model's values ĉ′ = 0.4472/(1 + 0.6498²/4) = 0.4045, so **ξ = 0.64 lattice spacings**,
and the carrier k₀ = π/2 sits at **kξ ≈ 1.0** — at the cutoff. Every measured phenomenon
(the sin k shape, the segment holonomies, joint #5, ν) lives at the lattice scale. Dropping ĉ
would need ĉ ≫ 1, which is not the chosen model.

| sector | continuum | lattice, as run |
|---|---|---|
| J, no links | no dimensionless parameter; κ a frame rotation | ĉ′ = ĉ/(1 + κ̂²/4) |
| scalar β | no dimensionless parameter; β a frame velocity | ĉ, β̂ (β̂ as the Peierls angle against the lattice) |
| links | trace part a frame; traceless part not removable by any frame | κ physical through the lab frequency — open (§9) [**scoped 2026-09-28:** exact per-mode equation, splitting and product rules, component-dependent drift and bandwidth, q ≥ 2 locking and windings — all verified consequences; "The link sector" below] |

Census consequences: `UNIVERSAL_RELATIONS.md`, notes on rows 1, 2, 4 and 5, and "The count —
under the continuum reading".

**The link sector — scoped 2026-09-28 (answers the §9 item "the link sector in the continuum
reading").** Derivation, hypotheses and predictions committed before any check
(`shape_zero_tests/link_scoping_predictions.txt`, 93debc6); checks `shape_zero_tests/link_scoping_checks.py`
→ `link_scoping_checks_output.txt` (c1f7f08). **Every effect below is a verified consequence of census
rows 1–2 plus the link algebra (structural, row 10); none is counted as an independent prediction**
(UNIVERSAL_RELATIONS rows 14, 15).
- **The exact per-mode equation.** For a uniform link W = g·ρ(H) (H Hermitian, g a configuration
  strength, ĝ = gc/√K) and an internal eigen-direction Hχ = hχ, a plane wave χe^{i(kn ∓ ωt)} obeys
  - a-branch: ω² + (κ + 2cgh sin k)ω − Q(k) = 0,
  - b-branch: ω² − (κ + 2cgh sin k)ω − Q(k) = 0, with Q(k) = K + 2c(1 − cos k).
  On `model.py`'s own force (node form A′, κ\*, N = 128, g = 0.3) the plane-wave residual is
  **9.0×10⁻¹¹** for σ₁, σ₃ links (n = 2) and λ₁, λ₈ links (n = 3), three wavenumbers, both branches,
  every eigen-direction (check C1). Its roots give the **splitting rule** ω_b − ω_a = κ + 2cgh sin k
  (row 1's two-branch rule per eigen-direction; row 5 at g = 0) and the **product rule**
  ω_a ω_b = Q(k) (Vieta: a coupling linear in velocity changes only the linear coefficient).
- **The fixed-frequency reading.** ω² ± κω = K + 2c − 2c√(1 + tan²θ) cos(k ∓ θ), tan θ = gωh: a
  **Peierls shift opposite on the two branches, with tan θ proportional to the branch's own lab
  frequency** (the branches as opposite charges, as in row 12), **plus a hopping renormalisation**
  c → c√(1 + tan²θ), which is not a gauge phase. For the trace part (H ∝ I) both are removable by one
  frame: the common drift of §1c and the continuum's s² = c + V².
- **The traceless part's non-removable effects.** (i) **Component-dependent drift**, V_j ∝ h_j, which
  no single frame removes; in the free linear theory each is removable by its own boost, which stops
  being a symmetry once the components interact (A′'s shared radius; non-commuting links elsewhere).
  (ii) **Component-dependent bandwidth** for generators with unequal \|eigenvalues\| — a gauge- and
  frame-invariant effect: for λ₈ (eigenvalues 1, 1, −2 over √3) **tan θ₃ / tan θ₁ = −2 exactly**, so
  θ₃/θ₁ ≠ −2 (an ordinary unitary link would give angles in the eigenvalue ratio), and arctan(gωλ₈)
  carries a colour-blind trace part (2 arctan x − arctan 2x)/3 at third order (x = gω/√3). The q = 1
  holonomy effects of non-commuting segments are the existing ordering gates (6, 7).
- **At q ≥ 2: direction locking and windings.** Uniform non-commuting links on different axes (e.g.
  gσ₁ on x-bonds, gσ₂ on y-bonds) give per mode the link matrix 2cgω(sin k_x σ₁ + sin k_y σ₂) — a
  non-Abelian field strength −i[A_x, A_y] ≠ 0 from uniform links. The internal eigenbasis is **locked
  to the propagation direction** (axis at atan2(sin k_y, sin k_x)), and the internal splitting closes at
  the four band touchings (0,0), (π,0), (0,π), (π,π) with **windings +1, −1, −1, +1** (sum 0). Derived
  as algebra; not simulated — `model.py` has links on axis 0 only, and a test needs the same passive link
  term on a second axis (the same coupling class, not a new coupling).
- **Instrument failure and miss (check C2, dynamic frequencies, RK4, amplitude 10⁻⁶).** The first C2
  run failed as an instrument: the phase was sampled every 10 time units, advancing ~16 rad per sample,
  and the unwrapped readout aliased (kept as `link_scoping_checks_output_aliased.txt`). Fixed to 0.5,
  marked in the script, predictions unchanged. The rerun agrees with the derivation to
  **≤ 4×10⁻⁷**, against the predicted 1×10⁻⁸ — **a miss**. The **link-free control shows the same
  offset** (+4.0×10⁻⁷, +1.7×10⁻⁷, +5.0×10⁻⁸ at the three wavenumbers), consistent with A′'s own
  amplitude stiffness shift divided by Q, which the prediction ignored. Against that control the links
  change the branch product by ≤ 5×10⁻⁸ (the printout's rounding limit) while moving the splitting from
  0.28 to 1.57 (κ = 0.97); λ₈'s h = −2/√3 and +1/√3 directions share the product while their
  splittings differ.
- **Why the product rule is not counted.** It is Vieta's formula: in ω² + (linear term)ω − Q(k) = 0
  the product of the roots is the constant term, which no coupling linear in velocity — κ, β or links
  — can change; and its k-dependence Q(k) = K + 2c(1 − cos k) is the band shape the census already names
  as ĉ's calibration, whose cos k form tests the same nearest-neighbour range as the sin k form, so
  counting it would double-count. **It is a useful realisation diagnostic:** it distinguishes
  velocity-linear links (product unchanged) from ordinary unitary links (ω(k) = ω₀(k − θ), product
  changed).

---

## 2. Intra-node: the complex structure is selected, not chosen

    F_gyro = kappa * JJ * v          JJ = block-diag complex structure

The gyroscopic term **dynamically selects** a complex structure; it is not
imposed. This is Theorem 2.9 (the manifold of orthogonal complex structures on
R^4 is S², the Bloch sphere) and it is measured in `phi_gauge_chiral.py`.

At D8 the same mechanism works because **L_a² = −I exactly** for any unit
imaginary octonion — the Clifford relation, residual **0.00e+00**. So a unit is
selected dynamically at D8 exactly as a complex structure is at D4.

---

## 3. Inter-node coupling, and the gauge class

    F_elastic  = c * (x_{n+1} + x_{n-1} - 2 x_n)
    F_gauge    = c * (W_n v_{n+1} - W_{n-1} v_{n-1})

**Passivity forces symmetry; J-compatibility is a separate, CHOSEN condition.**
[**SUPERSEDED 2026-09-25:** J-compatibility is now a **principle — required at every
wavelength** — and follows dynamically once κ ≥ κ\*; see "ADOPTED" below. The text
that follows is kept as written.]
Zero net power requires each W symmetric (machine-verified, Prove2Me mission 2,
rings of N ≥ 3). Passivity alone allows all real symmetric 2n×2n matrices —
dimension **n(2n+1)**. Requiring W also to commute with 𝕁 cuts this to the
Hermitian matrices on ℂⁿ, dimension **n² = dim u(n)** (machine-verified,
mission 1); u(n) itself is obtained by multiplying by i.

**Commuting with 𝕁 is NOT derived.** It is equivalent to the coupling conserving
the **total phase charge** — the Noether charge of one simultaneous 𝕁-rotation
of every node. No existing principle forces it: passivity allows the n(n+1)
extra directions; minimality favours the 1-dimensional coupling W = aI (keeping
u(1), losing su(2) and su(3)); the D2 isotropy is the wrong size at n ≥ 2
(O(2n), preserving it gives dimension 1) and acts per node, while a nonzero
coupling can only conserve a *global* phase. Status: **CHOSEN** — "the coupling
conserves total phase charge," extending conservativity from energy to phase.
[Superseded 2026-09-25 by the principle "J-compatibility required at every
wavelength" — "ADOPTED" below.]

**UPDATE — EMERGENT AT LONG WAVELENGTH (measured, model's own parameters).** The
J-breaking part of a coupling is suppressed by the dynamics **exactly when the
opposite chirality has no travelling wave at the packet's frequency**, i.e. when
cos k′ = cos k₀ + κω/c lies outside [−1, 1]. At K = √5, κ = 0.5 that holds for
**k₀ < k_c ≈ 1.45 rad (0.46π)**. Predicted from the dispersion relation, then
confirmed before/after:

| k₀ | channel | ratio (J-breaking / J-respecting) as g → 0 |
|---|---|---|
| π/4 | closed (cos k′ = 1.43) | falls ∝ g: 0.043 → 0.0033; leaked weight 9×10⁻⁹ |
| π/2 | open (0.91) — **the gates' wavenumber** | levels off ≈ 0.08 |
| 3π/4 | open (0.36) | levels off ≈ 0.07; leaked weight grows as g² |

[**This table is at κ = 0.5 — superseded by the change of operating point (2026-09-25), not retracted.** At the operating point κ = κ\* every
row is closed and falls ∝ g; re-run values in "ADOPTED" below.]

Also varying stiffness at fixed k₀ = π/2: closed for K ≳ 3, open below; the
controlling variable is the channel, **not** g/ω (ratios at 4√5 and 16√5 agree
to 3% though ω differs by 2×). κ needed to close the channel at K = √5 runs from
0.02 (k = 0.25) to 0.97 (k → π); κ ≳ 1 would close it everywhere. [**Made exact
2026-09-25:** κ ≥ κ* = 0.971737 — see "CANDIDATE, NOT ADOPTED" below.]

**Status: DERIVED at long wavelength, CHOSEN at short.** Phase conservation is an
emergent low-energy symmetry of the model. [**SUPERSEDED 2026-09-25:** the premise
"chosen at short wavelength" is replaced by the principle "J-compatibility required
at every wavelength", whose derived consequence is κ ≥ κ\* — "ADOPTED" below.]

**The closed-channel suppression is complete at first order.** A residual ~10⁻³
reported at k₀ = π/4 was a **readout-timing artefact** — ~3% of the packet was
still inside the segment at readout. With readout after the packet has fully
cleared (weight in the segment window < 10⁻⁶, 1200-site lattice), the residual is
~10⁻⁵, **independent of packet width (8/16/32) and ramp length (12/24/48)** —
a numerical floor. The J-breaking/J-respecting ratio is exactly ∝ g. A static
segment cannot change a wave's frequency, so its edges cannot open a channel
closed at that frequency. **Open-channel values confirmed under clearing
readout**: at π/2 ratios 0.0762 → 0.1278 (g = 0.0025 → 0.04), at 3π/4
0.0699 → 0.1165, other W's unchanged — the ~3–12% first-order effect is real.
[κ = 0.5 — superseded by the change of operating point (2026-09-25), not retracted. At κ\* both rows are closed: π/2 0.0020 → 0.0327,
3π/4 0.0015 → 0.0251, ∝ g, leaked weight ≤ 8×10⁻¹⁰.]
Open: whether the second-order leftover in the closed channel commutes with J.
Scope: n = 2, q = 1, amplitude 10⁻³, three random W.

[**ADOPTED 2026-09-25** — see the next block; the candidate text is kept as written.]

**CANDIDATE, NOT ADOPTED (2026-09-25) — J-compatibility derived at every
wavelength, and what it requires of κ.** `model.py` keeps KAPPA = 0.5; nothing
below is adopted. If the channel is required closed at every wavenumber instead of
chosen at short wavelength:

- **Derivation.** The packet branch is ω² + κω = Q(k₀), Q(k) = K + 2c(1 − cos k);
  the channel is closed iff κω(k₀; κ) > c(1 − cos k₀). With x = c(1 − cos k₀) the
  boundary κω = x and ω² + κω = K + 2x give **κ_req(k₀) = x/√(K + x)**. It rises
  monotonically with x (d/dx = (K + x/2)/(K + x)^{3/2} > 0), so the band edge binds:
  **κ ≥ κ\* = 2c/√(K + 2c) = 0.971737** at c = 1, K = √5. At κ = κ\* every travelling
  wavenumber is strictly closed; only the standing mode k₀ = π is marginal (k′ = 0,
  v_g = 0). Values: κ_req(0.25) = 0.021, κ_req(π/2) = 0.556; at κ = 0.5 the channel is
  closed for k₀ < 1.4536 (the k_c above).
- **κ\* = 2φ^(−3/2)**, because 2 + √5 = φ³. This is a **consequence of K = √5**, not a
  selection: the bound is 2c/√(K + 2c) for any K and c.
  [**CORRECTED 2026-09-26 (§1b):** a consequence of K = √5 **and the chosen c = 1** (it needs
  K + 2c = φ³). Invariant form: **κ̂\* = κ\*/√K = 2ĉ/√(1 + 2ĉ) = 0.6498 at ĉ = 1/√5**; the φ
  is a coordinate artifact.]
- **Lower bound only.** No principle in the repository supplies an upper side:
  plurality excludes only κ = 0 (`C1S_SYNTHESIS.md` §12), and minimality ("no
  unforced parameters") admits κ by its exemption clause without choosing a value.
  **Adopting this fixes a floor, not a value.** κ stays fixed by the bench Larmor
  measurement (`INPUT_LEDGER.md` §3.1), which it would turn into a falsifiable
  inequality: the measured split must be ≥ 2c/√(K + 2c), with K and c from the
  same platform's linear spectroscopy. The floor scales with c (∝ √(2c) for c ≫ K).
- **Numerical confirmation** (`shape_zero_tests/jcompat_kappa.py`, `j_compat_test.py`
  machinery, width-16 packet, 400 sites). At κ = 1.15 κ_req the ratio falls ∝ g —
  0.255 (π/2), 0.247 (0.75π), 0.241 (0.9π) for g 0.04 → 0.01 — with leaked weight
  10⁻⁶–10⁻⁷. At κ = 0.85 κ_req the channel is open: at π/2 the ratio levels off (0.75)
  with leak 10⁻²; at 0.75π and 0.9π it stops falling at 0.0175 and 0.0216 by
  g = 0.0025. A κ sweep at g = 0.04 drops the leaked weight 3–4 orders at
  κ/κ_req = 1 (0.9π: 8.0×10⁻³ at 0.98 → 8.6×10⁻⁶ at 1.02; 0.75π edge smeared over
  1.02–1.05 by the packet's ~0.06 rad spread).
- **All eleven `model.py` gates pass at κ = 0.5, κ\* (0.9727) and 1.0**
  (`shape_zero_tests/jcompat_gates.py`). Gates 1, 2, 4, 5, 6, 10, 11 are identical at all
  three (gate 6's amplitude κ = −0.0184 is a different quantity — n = 1, no 𝕁 term).
  Values that move:

  | gate value | κ = 0.5 | κ\* | κ = 1.0 |
  |---|---|---|---|
  | 3 chirality purity | 0.9834 | 0.9818 | 0.9817 |
  | 7 u(2) split, measured / predicted | 101.12 / 100.80 | 98.76 / 98.28 | 99.61 / 99.12 |
  | 7 u(3) split, measured / predicted | 117.92 / 118.29 | 106.80 / 107.10 | 105.28 / 105.55 |
  | 8 Abelian floor | 0.016° | 0.049° | 0.052° |

- **Recorded κ = 0.5 results that would change on adoption:** this section's k_c ≈ 1.45
  (becomes the whole zone), its π/2 and 3π/4 "open" rows and the clearing-readout
  open-channel values (0.0762 → 0.1278, 0.0699 → 0.1165) — all would be closed-channel,
  ∝ g; the status line "CHOSEN at short" (becomes derived); `shape_zero_tests/README.md`'s
  kscan instrument check (π/2 ratio 0.0883); the gate tables' chirality purity 0.9834
  and ordering splittings (101.12/100.80, 59.86/59.84, 65.12/64.97 [2026-11-12: 65.11/64.97 at the corrected readout, PROVENANCE §6z], and the
  `INPUT_LEDGER.md` benchmark rows); the `gate7_readout.py` clearing values (105.89°, …)
  and `q3_gate.py` values (κ enters through ω and v_g; not re-run); the P-3
  simulation instance **C = −0.0896 → −0.0491** at κ\* (same formula,
  `shape_zero_tests/jcompat_effects.py`). Unaffected: the amplitude-κ results (β-collapse,
  fourth order), which have no gyroscopic term.
- **OPEN — which bound at q = 3.** κ\* = 0.972 holds if the coupling conserves
  transverse momentum (the opposite-chirality wave keeps k₀'s transverse part). If it
  does not, k′ can lie anywhere in the zone, the channel is closed iff
  2κω > Q(k₀) − K, and the zone corner binds: κ\*_q = 2qc/√(K + 2qc) = 1.602 (q = 2),
  **2.091 (q = 3)**. [**RESOLVED 2026-09-25:** 0.972 applies to the model's segments —
  "ADOPTED" below.]

**ADOPTED (2026-09-25) — J-compatibility REQUIRED AT EVERY WAVELENGTH (a principle),
and the operating point κ = κ\*.**

- **The principle.** It replaces the premise "J-compatibility chosen at short
  wavelength": *the J-breaking part of any coupling must be suppressed by the
  dynamics at every wavelength* — the opposite-chirality channel closed at every
  travelling wavenumber. J-compatibility is then derived from the dynamics, not
  imposed on W. Scope of that derivation: first order in g, n = 2, amplitude 10⁻³,
  q = 1 and full slabs at q = 3; the second-order leftover in a closed channel is
  still open (above). [**CORRECTED 2026-09-25:** κ ≥ κ\* closes the **linear**
  coupling channel at every wavelength. The model's own on-site nonlinearity −u∘u is
  itself J-breaking, and at κ\* it converts a-waves near k = 0.49 and 1.25 into the
  opposite chirality by second-harmonic resonance — so **at κ\*, J-compatibility holds
  at linear order only**. See "CORRECTION — the scope of J-compatibility at κ\*" below.]
- **Derived consequence: κ ≥ κ\* = 2c/√(K + 2c) = 0.971737** at c = 1, K = √5
  (derivation in the candidate block). κ\* = 2φ^(−3/2) is a **consequence of K = √5**
  (2 + √5 = φ³), **not a selection**. [**CORRECTED 2026-09-26:** of K = √5 **and the chosen
  c = 1**; invariant form κ̂\* = 2ĉ/√(1 + 2ĉ) = 0.6498 at ĉ = 1/√5 (§1b).] At κ = κ\* every travelling wavenumber is strictly
  closed; only the standing mode k₀ = π is marginal (k′ = 0, v_g = 0).
- **A floor, not a value.** No principle in the repository supplies an upper side
  (plurality excludes only κ = 0; minimality's exemption clause admits κ without
  choosing a value). **The floor is derived; the exact value remains a genuine
  parameter**, for experiment to fix — the Larmor splitting equals κ
  (`INPUT_LEDGER.md` §3.1). **The floor is a test the model can fail:** a platform
  realising this model whose measured Larmor splitting is below 2c/√(K + 2c), with K
  and c from its own linear spectroscopy, contradicts the principle.
- **Operating point: `model.py` KAPPA = κ\* — CHOSEN.** The reference value sits at the
  floor; nothing derives it. (Was 0.5.)
- **q = 3: the 0.972 floor applies**, because the model's segments conserve transverse
  momentum. From the code: `model.make_links` gives every site of a segment's
  axis-0 layer the same link (`W[start + j, :, :]`), the links act along axis 0 only,
  and every other term (φ-well, κ𝕁v, Laplacian, scalar β, C_r) is on-site or uniform;
  `q3_gate.py` uses the same `make_links`. Measured (`shape_zero_tests/jcompat_q3.py`,
  **predictions committed first, 9bb9951**): a packet with k⊥ = (π, π), kₓ = π/2 —
  the case where the two bounds differ — has its channel **closed at κ = 1.2**, below
  2.091, by the slab (ratio ×0.249 for g 0.04 → 0.01, leaked weight 3.5×10⁻⁷), while a
  (−1)^(y+z)-staggered control, which does not conserve k⊥, opens it (leak 8.1×10⁻²);
  the weight leaving k⊥ = (π, π) is 3×10⁻⁸, the no-segment reference's own floor.
  **Two post-hoc corrections**, labelled in `jcompat_q3_reading.txt`: (a) the printed
  ratio criterion does not apply to the stagger, whose J-respecting segment is also
  second order — its verdicts are read from eff_x and the leak (κ = 2.3 closed, not
  "open"); (b) the prediction "stagger open at κ = 0.25" was wrong — it omitted the
  upper edge of the k⊥ = (0, 0) target band [K, K + 4c]; measured closed, as the
  corrected condition gives. **Scope: full slabs across a periodic transverse box.** A
  segment of finite transverse width does not conserve k⊥ and would need the
  general bound 2qc/√(K + 2qc) = **2.091** at q = 3.
- **Every κ-dependent result re-run at κ\*** (`shape_zero_tests/kstar_rerun_summary.py`
  → `kstar_rerun_summary.txt`). **All pass.** The κ = 0.5 column is **superseded by
  the change of operating point, not retracted** — it was correct at κ = 0.5:

  | result | κ = 0.5 (superseded) | κ\* = 0.971737 |
  |---|---|---|
  | `model.py` gates | 11/11 PASS | **11/11 PASS** |
  | gate 3 chirality purity | 0.9834 | **0.9818** |
  | gate 7 u(2): split meas / pred; per-order | 101.12 / 100.80; 0.29 / 0.17° | **98.74 / 98.26; 0.27 / 0.23°** |
  | gate 7 u(3): split meas / pred; per-order | 117.92 / 118.29; 0.44 / 0.29° | **106.86 / 107.15; 0.43 / 0.33°** |
  | gate 7–8 Abelian floor (old readout) | 0.016° (u(2)), 0.014° (u(3)) | **0.049°, 0.043°** |
  | gate 9 angular kinetic term | 2.36×10⁻³ | **1.88×10⁻³** |
  | gate 10 drifts q = 1, 2, 3 | 3.3, 3.4, 4.2×10⁻⁸ | **1.7, 1.8, 2.3×10⁻⁸** |
  | gates 1, 2, 4, 5, 6, 11 | — | identical (gate 6's amplitude κ has no 𝕁 term) |
  | `gate7_readout.py` clearing, u(2): split / pred / floor | 101.12 / 100.80 / 0.00008° | **98.57 / 98.26 / 0.00004°** |
  | `gate7_readout.py` clearing, u(3): split / pred / floor | 117.93 / 118.29 / 0.00003° | **107.03 / 107.15 / 0.00003°** |
  | `q3_gate.py` (260×8×8, averaged) | PASS | **PASS** |
  | … u(2): split meas / pred; per-order; floor | 105.48 / 105.35; 0.14 / 0.14°; 0.000° | **99.88 / 99.98; 0.31 / 0.22°; 0.066°** |
  | … u(3): split meas / pred; per-order; floor | 62.31 / 62.48; 0.10 / 0.11°; 0.000° | **94.76 / 95.00; 0.20 / 0.24°; 0.030°** |
  | `q3_gate.py` carrier predictor (built to fail) | FAIL (split errors 4.68°, 2.66°) | **FAIL (1.62°, 7.76°)** |
  | J-compat π/4 (old readout), g 0.0025 → 0.04 | closed, 0.0033 → 0.0427 | **closed, 0.0018 → 0.0221** |
  | J-compat π/2 (clearing) | open, 0.0762 → 0.1278 | **closed, 0.0020 → 0.0327**; leak ≤ 8×10⁻¹⁰ |
  | J-compat 3π/4 (old readout) | open, 0.0702 → 0.1167 | **closed, 0.0027 → 0.0252** |
  | J-compat 3π/4 (clearing) | open, 0.0699 → 0.1165 | **closed, 0.0015 → 0.0251**; leak ≤ 10⁻¹¹ |
  | channel threshold k_c | 1.4536 rad | **whole zone** (k₀ = π marginal) |
  | stiffness threshold at π/2: closed iff K > x²/κ² − x, x = c(1 − cos k₀) = 1 (computed, not re-measured) | K > 3 (measured: closed for K ≳ 3) | **K > 0.059** |
  | README instrument check, π/2 ratio at g = 0.01 | 0.0883 | **0.0082** |
  | P-3 spinor precession C, predicted / measured | −0.0896 / −0.0899 | **−0.0491 / −0.0495** (max residual 0.4%) | [the elementwise form's law; under the adopted radial form P-3 is Ω = A(cos χ − sin χ)/(2ω + κ), §1a]

- **Two findings from the re-run, open (§9).** (1) The **q = 3 Abelian floor is not
  exactly 0 at κ\***: 0.066° (u(2)) and 0.030° (u(3)) under clearing readout, inside the
  0.5° tolerance but unlike the 0.000° at κ = 0.5; the cause is not investigated.
  [**RESOLVED 2026-09-25 — a readout-timing artefact, not physics:** a carrier launch (every Fourier mode at the carrier ω) leaves off-branch content that makes the carrier-ω readout oscillate in time — up to 0.066° (u(2)) and 0.082° (u(3)) within one run at κ\* — and the two floor runs were read at unequal clearing times (357 / 363 and 359 / 361). Read at
  equal times the floor was 0.00001° at both κ (`shape_zero_tests/q3_floor_probe.py`,
  hypotheses committed first). κ = 0.5's exact zero came from reading both floor runs at
  the same time **by coincidence** (346 / 346, 341 / 341). Fixed in `q3_gate.py` (per-mode
  launch; each pair read at one common time) and in `model.py` gates 3, 7, 8 (per-mode
  launch); values below.]
  (2) A **pre-existing mismatch**, found while re-running: §6b's gate-7 u(3) entry
  (65.1166 measured, 64.9712 predicted) is not what the current `model.py` printed
  at κ = 0.5 (117.92 / 118.29, `shape_zero_tests/jcompat_gates_k0.5.txt`); not resolved
  here. [**Resolved 2026-09-25:** the entry is the platform benchmark
  `phi_gauge_u3_working.py`, mislabelled as gate 7; the label is corrected in §6b.]
- **After the readout fixes (2026-09-25)** — `q3_gate.py` launches every Fourier mode at
  its own ω(k) and reads both runs of a pair at one common time; `model.py`'s gate 3 and
  `ordering_test` (gates 7, 8) use the per-mode launch (`packet(per_mode=True)`; the
  default stays the carrier launch, which gates 2, 9–11 need because it is purely angular
  at every site). The κ\* column above for these rows is **superseded by the readout fix**
  (`shape_zero_tests/q3_floor_fix_summary.py` → `q3_floor_fix_summary.txt`):

  | result | κ = 0.5, before → after | κ\*, before → after |
  |---|---|---|
  | `q3_gate` u(2) Abelian floor | 0.000° → **0.000°** | 0.066° → **0.000°** |
  | `q3_gate` u(3) Abelian floor | 0.000° → **0.000°** | 0.030° → **0.000°** |
  | `q3_gate` u(2) split meas / pred (error) | 105.48 / 105.35 (0.125°) → **106.33 / 106.33 (0.003°)** | 99.88 / 99.98 (0.101°) → **99.58 / 99.58 (0.001°)** |
  | `q3_gate` u(3) split meas / pred (error) | 62.31 / 62.48 (0.175°) → **60.89 / 60.89 (0.001°)** | 94.76 / 95.00 (0.242°) → **94.09 / 94.10 (0.003°)** |
  | `q3_gate` u(2) per-order AB / BA | 0.143 / 0.140° → **0.001 / 0.001°** | 0.311 / 0.222° → **0.001 / 0.001°** |
  | `q3_gate` u(3) per-order AB / BA | 0.104 / 0.107° → **0.005 / 0.005°** | 0.202 / 0.240° → **0.004 / 0.004°** |
  | `q3_gate` purity, carrier readout | 0.951–0.953 → **0.96555** | 0.945–0.949 → **0.96216** |
  | `q3_gate` purity, per-mode readout (new) | — → **0.99990** | — → **0.9987–0.9989** |
  | `q3_gate` carrier predictor (built to fail) | FAIL → **FAIL** (split errors 5.53°, 4.09°) | FAIL → **FAIL** (1.32°, 8.42°) |
  | gate 3 chirality purity (carrier readout) | 0.9834 → **0.9883** | 0.9818 → **0.9871** |
  | gate 7 u(2) split / pred; per-order; floor | 101.12 / 100.80; 0.29 / 0.17°; 0.016° → **101.20 / 100.80; 0.26 / 0.16°; 0.017°** | 98.74 / 98.26; 0.27 / 0.23°; 0.049° → **98.69 / 98.26; 0.25 / 0.20°; 0.050°** |
  | gate 7 u(3) split / pred; per-order; floor | 117.92 / 118.29; 0.44 / 0.29°; 0.014° → **117.86 / 118.29; 0.42 / 0.26°; 0.014°** | 106.86 / 107.15; 0.43 / 0.33°; 0.043° → **106.98 / 107.15; 0.43 / 0.28°; 0.044°** |
  | gate 8 Abelian control | 0.0164° → **0.0169°** | 0.0487° → **0.0498°** |

  All gates pass at both κ; `q3_gate` now matches its prediction to 0.001–0.005° (was
  0.10–0.31°). Gates 1, 2, 4–6, 9–11 are unchanged. `model.py`'s q = 1 gate-7 floor
  (~0.05° at κ\*) is trap 6, not the launch: it reads at a fixed T = 180 with the tail in
  the window, and is 0.00004° under clearing (`gate7_readout.py`).
  **Purity:** `readout()` splits chiralities with the carrier ω, so part of every
  "purity" it reports is the readout's own. Per mode the field is a e^{−iω_a t} +
  b e^{+iω_b t} (ω_b = ω_a + κ); `Lattice.readout_modes` splits it exactly. In gate 3's
  setup (`shape_zero_tests/gate3_purity_modes.py`): the carrier launch reads 1.00000 at
  t = 0 and 0.98342 / 0.98179 (κ = 0.5 / κ\*) at t = 60 on the carrier readout, but a
  constant **0.9897 / 0.9901 per mode** — its true off-branch content; the per-mode launch
  reads **1.00000 per mode** at t = 0 and 0.99982 / 0.99958 at t = 60 (in free
  evolution too, so not from the segments — plausibly the u² term, not investigated),
  and 0.98829 / 0.98715 on the carrier readout, constant in time.
- **Not re-run:** the platform benchmarks at κ = 0.5 (`04_scripts/platform/`: the u(2)
  59.86° / 59.84° and u(3) 65.12° / 64.97° orderings, `INPUT_LEDGER.md` §3) [2026-11-12: the u(3) benchmark was re-run at κ = 0.5 with its readout moved to t = 300 — 65.11° / 64.97°, control 0.0001° (PROVENANCE §6z)], and
  `grid.py`, `checks.py`, `resid.py` (§4, §5 of `shape_zero_tests/README.md`). They
  stand as κ = 0.5 records.

**CORRECTION (2026-09-25) — the scope of J-compatibility at κ\*.** κ ≥ κ\* closes the
*linear* coupling channel (a J-breaking W converting a packet into the opposite
chirality at the same frequency) at every wavelength. It does not close the
*nonlinear* one. `model.py`'s on-site term −(√5u + u∘u) squares each real component
separately; per dimer, with ψ = u₀ + iu₁, the square is
−(1−i)/4·ψ² − (1+i)/2·|ψ|² − (1−i)/4·ψ\*², which contains all three phase combinations —
it is J-breaking. With the two branches ω_a (the gates' chirality, ω² + κω = Q) and
ω_b = ω_a + κ (the opposite chirality), the ψ\*² term drives the b-branch at 2k from an
a-wave at k, resonantly where **2ω_a(k) = ω_b(2k)**. At κ\*, c = 1, q = 1 that holds at
**k = 0.492 and k = 1.255** (`shape_zero_tests/persist_resonance.py`). **Confirmed by
direct simulation** (`shape_zero_tests/persist_sim.py`, predictions committed first,
a213069): run R1 (N = 656, k = 2π·131/656, A = 0.01) grows the b-mode linearly with
slope **0.991 × rA²**, r = √2/(4(2ω_b(2k) − κ)); the detuned controls R2 (κ\*, π/2),
R3 (κ = 0.5), R4 (κ = 3.0) stay at their predicted bounded levels. **So at κ\*,
J-compatibility holds at linear order only.** The earlier text of this section, which
states the derivation without that qualification, is kept above.
[**Update 2026-09-26 — under the adopted radial node form (§1a):** the J-sector
nonlinearity is U(1)-equivariant, so phase charge is conserved at every order and the
conversion above (a+a → b, which changes the charge n_a − n_b) is **forbidden by
symmetry**: R1 rerun, the b-mode stays at 9.9×10⁻¹⁷ A (`shape_zero_tests/persist_radial.py`).
**J-compatibility in the sense of this section — conservation of total phase charge —
now holds at all orders with the linear floor κ ≥ κ\*.** What symmetry does not forbid:
populating the b-branch by charge-neutral **pair creation** (n a-waves → (n+1) a-waves +
one b-wave), energetically open at c = 1 from n = 4 at q = 1 and n = 2 at q = 3 at κ\*,
and at some n for every κ. The conversion above was a property of the elementwise form.]

**FINDING (2026-09-25) — persistence at every wavelength: what the model permits.**
*Recorded as a finding about the model, not as an adopted principle.* Question: does
requiring persistence at every wavelength — no resonant decay channel open for any
wave — constrain the parameters, as J-compatibility at every wavelength gave κ ≥ κ\*?
(`shape_zero_tests/persist_resonance.py`, `persist_q3_scan.py`, `persist_sim.py`,
`persist_sim3d.py`; predictions committed before each simulation, a213069 and 7215165.)

- **Channels.** Because ω_b = ω_a + κ exactly, every branch combination reduces to a
  function of ω_a: three-wave G(K, k₁) = ω_a(K) − ω_a(k₁) − ω_a(K − k₁) = mκ; a pump's own
  four-wave pair D(k, p) = 2ω_a(k) − ω_a(k+p) − ω_a(k−p) = mκ; and 1→3. There is no
  selection rule inside a dimer (the square has all phase combinations); dimers do not
  couple on a free lattice, so every node size reduces to one dimer. Four three-wave
  combinations can never resonate, for any parameters; what remains is a→aa and
  **a+a↔b** (second harmonic into the opposite chirality).
- **The strict form is unsatisfiable, for all parameters.** Same-branch four-wave
  quartets (a+a → a+a) are always open: in 1-D for pumps between the band's inflection
  point and π/2, in 3-D at every saddle of ω(k). Run R5 (a pump with an open quartet)
  grew its sidebands ×16 at p = 1.398 against the predicted 1.341.
- **The strongest form the model admits** — *identified after the strict form failed*,
  as the strongest one the model can satisfy: **no decay** (1 → 2, 1 → 3) **and no change
  of branch** (a ↔ b, three- or four-wave), with same-branch scattering allowed. Under
  that form, with κ ≥ κ\* also required, κ is confined to:

  | | c/√5 = 0.045 | 0.22 | **0.45 (c = 1)** | 0.89 | 1.34 |
  |---|---|---|---|---|---|
  | q = 1 | [0.26, 1.02] ∪ [1.24, 1.68] ∪ [1.92, ∞) | [2.52, ∞) | [3.15, ∞) | [4.10, ∞) | [4.90, 7.50] |
  | q = 3 | [0.8, 0.9] ∪ [1.6] ∪ [2.3, ∞) | [3.7, ∞) | **[4.9, 7.5]** | **none** | — |

  (q = 3 columns at c = 0.1, 0.5, 1, 2; "∞" means to the scan's end, κ = 8 at q = 1 and
  12 at q = 3.) **At q = 3, c = 1: κ ∈ [4.9, 7.5].** The lower side is 1→3 b→aaa
  closing; the **upper side** is three-wave a→aa opening along (1,1,1) — the a-branch's
  own second harmonic, 2ω_a(k) = ω_a(2k) — **confirmed by S1** (κ = 9.28, exactly
  resonant: slope 0.9986 × rA²; S2 at κ = 6 bounded as predicted). The window
  **vanishes for c/√5 between 0.45 and 0.89** (q = 3). **Inside the window the nonlinear
  chirality conversion is closed** (a+a↔b is one of the channels the form excludes).
  **κ\* = 0.972 lies outside every window at c = 1**; at q = 1 it sits inside the band
  0.90 ≲ κ ≲ 2.42 where a+a↔b is open.
- **Relations to J-compatibility.** The four-wave a+a → b+b threshold equals κ\* to four
  digits in 1-D (the b-branch's bottom touching the a-branch's top); at q = 3 the
  nonlinearity lets the two waves exchange transverse momentum and that threshold is
  the general bound 2qc/√(K + 2qc) = 2.091.
- **β and c.** In the scalar β sector three-wave stays closed for β up to 0.5 and
  same-branch four-wave is open at every β; the (0, π) channel of the −π/2 pump excludes
  the single point β = 0.06285 (linear dispersion). No bound on β. The rough check
  2ω_min > ω_max (c < 3√5/4 in 1-D, √5/4 in 3-D) is necessary, not sufficient:
  momentum conservation closes most channels (at κ = 0, c = 1, 1-D three-wave is closed
  with margin 1.29). The bound on c/√5 is the window's disappearance above.
- **Caveats.** The q = 3 ranges come from a multistart numerical optimiser, not proved
  extrema. κ resolution: 0.02–0.05 at q = 1, 0.1 at q = 3. Channels are counted by linear
  resonance; the four-wave coupling strengths are not derived (the three-wave ones are
  confirmed by R1 and S1). Run R6 (a pump with every linear channel closed) passed its
  committed criterion (×1.18 among sidebands with |D| > 0.05) but showed finite-amplitude
  **modulational growth** (×10.7 at p = 0.0096), phase-matched by the nonlinear shift — a
  linearly closed pump is not persistent at finite amplitude. The committed b-branch
  criterion ("no b-mode grows more than 10× above its initial noise") was **ill-posed**
  (the launch seeded only the a-branch, so the initial b level was rounding) and was
  replaced **post hoc**, labelled, by absolute levels (`persist_sim_posthoc.py`: R6's
  b-branch flat at 4.5×10⁻⁷ A).
- [**Update 2026-09-26 — under the adopted radial node form (§1a):** every
  branch-changing channel of this table's orders is forbidden by the U(1) selection
  rule, and the only remaining one (1 → 3 a → aab) is closed at every c and κ scanned.
  The windows become **[κ\*, ∞)** at every c tested, q = 1 and q = 3
  (`shape_zero_tests/persist_radial_report.txt`); the window [4.9, 7.5], its upper and lower
  sides and the c/√5 bound were properties of the elementwise form and are **superseded
  by the change of node form**. κ\* is no longer excluded. Unchanged: the strict form is
  still unsatisfiable (same-branch quartets), and pair creation populates the b-branch at
  some order for every κ.]

| n | dim admissible W | group | measured |
|---|---|---|---|
| 1 | 1 | u(1) | Δω = −2cβ sin k |
| 2 | 4 | u(2) = u(1)⊕su(2) | ordering measured, matches independent prediction (§4d) |
| 3 | **9** | **u(3) = u(1)⊕su(3)** | ordering measured, matches independent prediction (§4d) |
| 4 | 16 | u(4) | — |
| 5 | 25 | u(5) | — |

**MACHINE-VERIFIED (Lean 4, Prove2Me, 2026-09-23).** ~~Two results are now proved
for every size~~ [UPDATED 2026-09-27: nine missions, 48 theorems, are now proved —
the table below; `PROVENANCE.md` §6l], relying only on Lean's three standard axioms:

| mission | statement | status |
|---|---|---|
| 1 | symmetric real matrices commuting with J on ℝ²ⁿ form a space of dimension **n² = dim u(n)**, for every n | **APPROVED — published** 2026-09-24 (moderator Shuze Chen) (`PROVENANCE.md` §6l) |
| 2 | on a ring of **N ≥ 3** sites, the per-link coupling Wᵢvᵢ₊₁ − Wᵢ₋₁vᵢ₋₁ does no net work for all motions **iff every Wᵢ is symmetric** | **APPROVED — published** 2026-09-24 (moderator Shuze Chen) (`PROVENANCE.md` §6l) |
| 3 | on a uniform ring, ω(q) − ω(−q) = **2βc·sin q** for the branch frequency ω, so the propagation asymmetry is **independent of the on-site stiffness K**; ω is shown to be a root of the dispersion relation | **proved, APPROVED — published** |
| 4a | on a periodic lattice with **any number of axes q** and **L ≥ 3** sites per axis, the per-link coupling (one matrix per site per axis) does no net work for all motions **iff every link matrix is symmetric**; the L = 2 counterexample is also proved | **APPROVED — published** 2026-09-24 (moderator Shuze Chen) (`PROVENANCE.md` §6l) |
| 4b | on a uniform lattice with **any number of axes**, reversing the wave along the propagation axis changes its frequency by exactly **2βc·sin k₀** — **independent of the stiffness and of every transverse wavenumber**; the formula is checked against the eigenvalues of a real q = 3 lattice to 1.8×10⁻¹⁴ | **APPROVED — published** 2026-09-24 (moderator Shuze Chen) (`PROVENANCE.md` §6l) |
| 5 | a Steiner triple system with at least one point admitting a **role colouring has exactly 7 points** (the count, not that it is the Fano plane) | **APPROVED — published** 2026-09-24; first solved by another solver, ours accepted as later solves (`PROVENANCE.md` §6l) |
| 6 | **every seven-point Steiner triple system is the Fano plane** — so the role postulates force the Fano plane; defines IsFano and imports mission 5's STS and fano | **APPROVED — published** 2026-09-24 (moderator Shuze Chen); all seven theorems accepted as first solves (`PROVENANCE.md` §6l) |
| 7 | for a = e₁, b = c e₁ + s e₂ with c² + s² = 1, the characteristic polynomial of **M = R_a + L_b** on the octonions (table built from mission 5's Fano plane) is **X²(X² + 4)(X² + (2 − 2c))²**, so the frequencies are 0, 2 and 2 sin(θ/2); milestones: the block-diagonal form and the two blocks' characteristic polynomials; motivated by the D8 flow (§1b), no claim about the model's use | **APPROVED — published** 2026-09-27 (moderator Shuze Chen); launched 05:27 UTC; all eight theorems accepted as first solves (`PROVENANCE.md` §6l) |
| 8 | for a ≠ 0 and real roots r₁ ≠ r₂, one fixed shift and scaling of the value and one fixed rescaling of time, chosen before any solution, turn **x″ = −a(x − r₁)(x − r₂)** into **z″ = −(z² − 1)** for every C² solution on ℝ, in both directions; corollary: the golden-ratio well x″ = −(x² − x − 1) is the explicit instance, so its φ is a coordinate choice; motivated by the scaling analysis (§1b), no claim about any model's use | **APPROVED — published** 2026-09-27 (moderator Shuze Chen); launched 06:36 UTC; all five theorems accepted as first solves (`PROVENANCE.md` §6l) |

Missions 5 and 6 together machine-verify **C1 Theorem 3.6 ("Roles Force Fano")**
in full: the role postulates force 7 points (mission 5), and every STS(7) is the
Fano plane (mission 6).

Missions 4a and 4b reduce exactly to missions 2 and 3 at q = 1, so **the passivity
and asymmetry results hold on the three-dimensional base itself.**

Chain now machine-checked: **passive ⟹ symmetric**, and **symmetric +
J-compatible ⟹ dimension n²**. Still a premise: **why the coupling commutes with
J.** [2026-09-25: now answered by a principle — J-compatibility required at every
wavelength, which the dynamics deliver once κ ≥ κ\* (above).] And the coupling space is the **Hermitian** matrices — u(n) in dimension,
with the Lie algebra itself appearing after multiplying by i.

N ≥ 3 is necessary, not convenient: at N = 2 two links carrying the same
non-symmetric matrix do exactly zero work (proved in Lean with [[0,1],[0,0]]).

**One theorem, three node sizes.** Verified n = 1…5.

**Why n = 3 — forced, not chosen.** Blocks of a Steiner triple system have
cardinality three because there are **three roles**: observer, observed,
observation (Formal Proofs §3.1, §3.5). Role completeness plus role minimality
give r = 3, hence n = 7 and the Fano plane uniquely (Theorem 3.6); AG(2,3) is
excluded by pigeonhole (Corollary 3.7). **The node carries one block.**

**The algebra corroborates.** At n = 2 there is observer and observed with no
observation — the relation is unwitnessed — and that is exactly ℍ, associative,
**associator 1.1×10⁻¹⁶**: nothing is carried. On the full algebra the associator
is **0.81**. *The associator is the observation term.*

**Second route, agreeing.** An octonionic node (ℝ⁸ = ℂ⁴) gives u(4) under
passivity **plus 𝕁-compatibility** (passivity alone gives all symmetric 8×8
matrices, dimension 36, not 16); selecting a unit splits 𝕆 = ℂ ⊕ ℂ³ and the class drops to
**u(1) ⊕ u(3)**, dimension 10 = 1 + 9, with the ℂ³ block exactly **9**.

**Scripts:** `phi_gauge_test.py`, `phi_gauge_chiral.py`,
`phi_gauge_u3_working.py`.

---

## 4. Lattice

    ring of N nodes, periodic, nearest-neighbour

**The base exists as part of the given** (`INPUT_LEDGER.md` §1). The ordering
condition is one irreducible primitive with four inseparable elements — a time
parameter, an energy, **a configuration space**, and boundedness — and removing
the space element leaves no motion and no trajectory (verified,
`d1_given_irreducible.py`). So the base is not an unsupplied antecedent; it
arrives with the given, in the same single step.

**Dimension.** A lattice *is* a base. **q = 3** is the only value the ladder's
own principles admit:

| requirement | admits |
|---|---|
| a centrifugal term exists — so(q) non-trivial | q ≥ 2 |
| it beats the attraction — stable bound orbits | q ≤ 3 |
| gravity has local dof — D(D−3)/2 > 0 | q ≥ 3 |

At q = 1, so(1) = 0: no angular momentum, no barrier, nothing opposes r → 0.

**The current platform is a 1D chain** — correct as a bench analogue, where the
falsifiable prediction lives, and outside what the construction permits for bound
motion. **State which you are building.** The *existence* of a base is settled;
what a 1D chain does not do is satisfy the q = 3 requirement.

---

## 4b. The residual — what the projection leaves behind

**Without this the model is a fibre with no surround.** The distillation (§7b)
projects every level ≥ 16 onto 𝕆. The **residual** is what does not survive the
projection, and it is not discarded structure — it is the condition under which
the projected space has the dimension it has.

**The residual scalar.** Write a point of the level above as two octonion halves
p, q with imaginary parts p′, q′. Then

    B  =  (u₃ − u₁²)((1 − u₃) − u₂²) − (u₄ − u₁u₂)²

the Cauchy–Schwarz expression in the four invariants Re(a), Re(q), |p|², p·q.

| property | value | status |
|---|---|---|
| **exact potential** | V = −2 log(1 − 4B) | matches −log\|det L\| to **8.9×10⁻¹⁵** |
| range | B ∈ [0, ¼] | measured 0.0026–0.2491 over S¹⁵ |
| **zero divisors** | B = **¼ exactly** | V diverges there |
| composition holds | **B = 0** | this is where L_a is an isometry |

**It opens the dimension.** The quotient metric has **rank 3 at B = 0** and
**rank 4 for B > 0**, and the null direction at B = 0 **is ∇B** — the direction
that would carry you off the boundary. Measured eigenvalues on B = 0:
(0, 0.80, 1.00, 1.20); in the interior: (0.85, 0.91, 1.03, 1.09).

**So the residual coordinate exists as a direction only when the residual is
non-zero.** It is not a source — it is the condition for its own dimension to be
present. That is why it has no stress-energy signature and why looking for one
found nothing.

**The selection rule, and it is a theorem for this operator.** Residual couplings
decompose into direction-**even** and direction-**odd** parts:

| sector | effect on the synthetic-U(1) identity | status |
|---|---|---|
| **odd** | violates at **first order, no threshold** — resolvable at the smallest coupling tested, r\* = **0** | **forbidden outright** |
| **even** | shift ~10⁻⁷ at ε = 0.001, sign-changing — integrator noise | **unconstrained at any magnitude** |

The odd prohibition is **stable under a 40× even background** (shift changes by
4%). So the even sector is the dynamical one and the odd sector is excluded by
the same identity that carries the bench prediction.

### 4b.2 A-2 CLOSED — the torsion class is identified

**The selection rule was re-measured against a live instrument** (the original
`residual_selection_rule.py` returned 0.000000 for every case *including the
baseline*, which should have read −0.100 — a dead instrument, not a null result).

| test | result |
|---|---|
| **baseline Δω** | **0.100020**, ratio 1.0002 — instrument confirmed live |
| **even** residual, f = ε·x³ | shift 10⁻⁶–10⁻⁵ — **Δω stays pinned** |
| **odd** residual, f = ε·(x₊ − x₋)·x² | shift **+0.61** at ε = 0.005 — **breaks the pin** |

**The torsion class is: field-cubic, nearest-neighbour difference, odd under
k → −k.** Not a spatial parity operator — a stand-in built on spatial sin/cos
parity tests a different operator class entirely and carries no information
either way. It has been retired.

**The observable is Δω, not energy drift.** The identity Δω = −2cβ sin(k) is
exact for any W²; the on-site nonlinearity shifts W² but is direction-blind, so
it cancels in the difference. A residual term either preserves that blindness or
breaks it.

**Result:** even (on-site cubic) leaves the pinned asymmetry intact; odd
(difference × x²) shifts it at small coupling. This is the r\* = 0, no-threshold
statement of §4b, now confirmed on a live instrument.

### 4b.1 The coupling form — determined, not chosen

**ADOPTED 2026-09-26 — C_r = 0 for the coded residual coupling.** The coupling C_r·mul(g, v)
below is switched off in the model (`model.py`: C_r = 0 by default; `SZ_RESIDUAL=coded` restores
the earlier gate 11, and `Lattice` still accepts C_r and a tower, so every earlier result
reproduces). Reasons:
1. **It does not implement the residual as the tower beyond D8.** C_r·L_g is block-diagonal in the
   two octonion halves (‖LU‖ = ‖UL‖ = 0, ‖LL‖ = ‖UU‖ = 2.83), and every other term is too: it never
   couples the octonion half to the level above — a lower-half packet leaves the upper half at
   exactly 0.0 (`shape_zero_tests/residual_tower_check.py`).
2. **It breaks J-compatibility inside the octonion half**, through a second imaginary unit
   (lower-block ‖[𝕁, L_g]‖/‖L_g‖ = 1.30; the lower half's charge drifts −36% at κ = 0, the upper
   half's does not move). The same break already occurs in the quaternions (1.87 in ℍ; 1.78–1.93 in
   𝕆; 1.75–1.90 in 𝕊), so it is **not caused by leaving the division algebras** (§4b.1, FINDING;
   §4b.3; PREMISE_LEDGER C39, C41).
3. **No source ties it to colour, generations or a classical limit:** "Colour stays on n = 3 /
   u(3), not on the residual" (§5b.7); generations are closed negatively (§8); "The ladder is
   classical throughout" (`HIERARCHIES.md` §2) and no source links the residual or the tower to a
   classical limit.

**Lost:** the residual's coded dynamics (B stays at its initial value); gate 11's active half; C_r
as a parameter (Ĉ_r leaves the invariants, §1b). Several of its results had **no reproducing script**
— the 0.0204 / 0.0200 rows above, §5b.7's ratios 3.88 / 3.83 / 3.85, and f_res ∝ C_r. **Kept:** Prove2Me
missions 1–6; predictions P-1 to P-3; κ\*; gates 1–10; colour on u(3); and **the residual as a
coordinate of the state** (§4b: B, V = −2 log(1 − 4B), the rank-opening result, the tower's D8 fixed
point). Everything below in this section is kept as written and is **superseded** for the model;
it describes the coded coupling, which is an option, not the model. Open: the residual as the
tower acting on the D ≤ 8 structure (§9).

**MEASURED 2026-09-27 — the populated tower under (A′): PARTIAL, under the criteria as
pre-registered.** Under (A′) the node radius \|u\| runs over all of a D16/D32/D64 node's components,
so the octonion half (D ≤ 8, components 0–7) and the upper levels interact through it with **no new
coupling and no new parameter**. The earlier test (`shape_zero_tests/tower_env_test.py`, E1–E3b)
started the upper components at zero, an invariant set under (A′). Under non-isolation
(PREMISE_LEDGER P0) every level is populated from the start, so the test was rerun with the D ≤ 8
part in a coherent packet and every upper component incoherent at rms 0.005 per complex component
(`shape_zero_tests/tower_populated_test.py`; hypotheses, criteria and predictions committed first,
bc7c827; output `tower_populated_output.txt`; q = 1, N = 128, κ\*, T = 2000, four realisations per D).
Result, D16 / D32 / D64:
- **A one-way, non-reversing energy gain into the D ≤ 8 part**, growing with D: late-run change of
  its self-energy +0.17% / +0.26% / +0.52% (seed means), rising roughly linearly in time, same sign in
  every realisation, 5–13× its late-run fluctuation; no first near-return in any run. With the upper
  levels' total norm held at D16's (control F), the gain **falls** with D (+0.057% at D32, +0.043% at
  D64): it is set by the **site-to-site variation of the upper levels' combined size**, not by their
  number.
- **No charge flow.** (A′), and every other term, is invariant under separate phase rotations of the
  two parts, so each part's U(1) charge is separately conserved; the D ≤ 8 charge drifted 1.9×10⁻⁶,
  as in the isolated run.
- **A large, reproducible phase shift and distortion, growing with D**: phase against the isolated
  packet −0.61 / −1.40 / −3.16 rad, overlap with it 0.72 / 0.51 / 0.26 at T — but identical across
  realisations (inter-realisation overlap 0.998 / 0.984 / 0.997, phase spread 0.04 / 0.01 / 0.04 rad).
  **Coherence is kept; criterion (d) fails.**

Pre-registered criteria, as committed: (a) secular loss > 1% — **not met** (a gain, < 1%); (b) growth
with D — met; (c) no return — met; (d) dephasing — **not met**. Neither "environment" nor "not an
environment": **PARTIAL.** Misses against the committed predictions, and the post-hoc checks, are
listed in PROVENANCE §6s. **Untested hypothesis** (recorded, not established): the gain is
parametric heating — the D ≤ 8 part absorbs energy from the random, site- and time-dependent
stiffness Δ = \|u\| − \|u_l\| that the populated upper levels impose.

**TESTED 2026-09-27 — parametric heating SUPPORTED; the refractive reading SUPPORTED** (under the
criteria as pre-registered; `shape_zero_tests/tower_heating_test.py`, hypothesis, criteria and
predictions committed first, 4b82759; output `tower_heating_output.txt`; post-hoc checks
`tower_heating_checks.py`, labelled as written after the output was seen; PROVENANCE §6u). D16
unless stated; gain rate = slope of the D ≤ 8 part's fractional self-energy change over [T/4, T].
- **The gain goes with the site-to-site variance of s = \|u_upper\|².** At fixed mean s, with a
  fraction x of it incoherent and the rest coherent and spatially uniform, the rate falls as
  x = 1, 0.5, 0.25, 0 → 1 : 0.255 : 0.062 : −0.003, rate ∝ (var s)^1.07. Against the upper
  amplitude A_U = 0.0025 … 0.02 the rate goes as A_U^2.92, (var s)^0.73 — the mean size lowers it
  somewhat (exponent ≈ −0.7 at fixed variance).
- **No site-to-site variation, no gain:** the coherent uniform upper state (x = 0) gains at −0.3% of
  the x = 1 rate, zero within the fit error. The pre-registered time-modulated uniform state (U2)
  passed (−0.4%) but **was a weak test as built**: its four components' fixed phases nearly cancel,
  so s oscillated by only 6.4% of its mean. **Post hoc**, with aligned phases (s swinging fully
  between 0 and twice its mean) the rate is 1.25×10⁻⁸, about 1% of the incoherent rate at the same
  mean: uniform modulation in time alone does not heat either.
- **The long-run gain (T = 20 000; D16 two seeds, D64 one) is non-reversing and still rising at
  T = 20 000, but decelerating unevenly — neither linear nor saturated; no saturation is reached.**
  f(20 000) = +0.91%, +0.69% (D16), +1.94% (D64); late-to-early rate ratios 1.03, 0.28 (D16), 0.77
  (D64). Criterion (iv), no reversal, **rests on a post-hoc rerun**: min f over [2000, 20 000] is
  +2.4×10⁻³ and +1.1×10⁻³ (D16); D64's whole-run minimum is 0 (at t = 0).
- **The phase shift is refractive — set by the mean of s, not its variance:** −0.577 / −0.589 /
  −0.595 / −0.599 rad across the fixed-mean scan (spread 3.8%) while the rate changes 16×;
  \|phase\| ∝ ⟨s⟩^0.87 across the amplitude scan; −0.595 rad for aligned-phase U2.
- **Diagnostic, not a result:** the opposite-chirality (b-branch) linear energy of the populated
  D ≤ 8 component grew in every incoherent run, carrying 28–92% of the linear-energy gain where that
  gain is positive — consistent with pair creation, not a demonstration of it.
Misses: PROVENANCE §6u.

**TESTED 2026-09-27 — pair creation SUPPORTED; universal refraction REFUTED under the literal
criterion, with a trajectory confound** (`shape_zero_tests/tower_pairs_refraction_test.py`;
hypotheses, criteria and predictions committed first, 3063afd; output
`tower_pairs_refraction_output.txt`; post-hoc checks `tower_pairs_refraction_checks.py`, labelled as
written after the output was seen; PROVENANCE §6v). D ≤ 8 energy and populations resolved by
chirality branch, N = Σ(ω_a + κ/2)\|amplitude\|² per branch; the D ≤ 8 charge is **exactly**
N_b − N_a (1.9×10⁻¹⁶ at t = 0), so equal growth of the two branches is an identity of charge
conservation, checked (≤ 1×10⁻⁷ of N_a) and not counted.
- **(1) Pair creation — SUPPORTED.** Relative to the isolated packet (D16, T = 2000): the b-branch
  population grows in every incoherent run, +4.6×10⁻⁴ to +6.7×10⁻⁴ of N_a(0) at A_U = 0.005, 7–11×
  that at A_U = 0.01; ~0 for the coherent uniform tower. At fixed mean s the pair rate goes as
  (var s)^1.06, against (var s)^1.07 for the energy gain in the same runs. **Pairs account for 0.74 of
  the gain** (seed mean; 0.58–1.09), counted as ΔE_b + ω₀ΔN_b with ω₀ = 1.6293 the packet's
  a-frequency; the rest is redistribution within the a-branch (−0.06 to +0.42). Misses: PROVENANCE §6v.
- **(2) Universal refraction — REFUTED under the literal pre-registered criterion** ("chirality
  changes … dp by more than 10%"): in the gradient runs the a- and b-branch probes' wavenumber changes
  differed by up to 27% at the same carrier. **Beside it — the trajectory confound:** the test's
  b-branch probes travelled toward −x and its a-branch probes toward +x, and √s is not symmetric about
  the launch point, so they sampled different gradients; each matched its own ray prediction within
  0.5%. **Post hoc, labelled:** relaunched on the a-probes' trajectory, the b-branch probes give
  **b/a = 1.0000** for the wavenumber change and the displacement at every carrier.
  The other results held: weak probes in the uniform background sense a stiffness shift
  dK_eff/√⟨s⟩ = 0.993–0.995, identical to six digits across chirality, carrier, colour and node
  size (D16, D32, D64); the frequency shift scales as 1/(2ω_a + κ); in the incoherent background a and
  b agree within 0.8% and dK_eff/⟨√s⟩ = 1.004, 0.996; strong packets sense less (0.93, 0.49, 0.15 of
  the weak-probe value at amplitudes 10⁻³, 10⁻², 5×10⁻², as predicted — universality holds only in the
  weak-packet limit, because the packet's own amplitude is part of the shared radius); in a gradient
  the wavenumber is pushed **away from the denser region** for every probe, within 0.5% of the ray
  prediction. The displacement is dominated by the background's direct slowing of the group velocity,
  which the pre-registered displacement prediction omitted (post hoc, with that term: agreement
  within 4×10⁻⁴ sites).

**TESTED 2026-09-27 — universal refraction SUPPORTED with matched trajectories, under its own
pre-registered criteria** (`shape_zero_tests/tower_chirality_matched_test.py`; hypothesis, criteria and
predictions committed first, c66115b; output `tower_chirality_matched_output.txt`, 62f1eb5; PREMISE_LEDGER
C51; PROVENANCE §6w). The chirality comparison rerun as a fresh test: a-branch probes with carrier
e^{+ik0x}, b-branch probes with e^{−ik0x}, both travelling toward +x on the same path; weak probes
(10⁻⁴); k0 = π/4, π/2, 3π/4; node sizes D16, D32, D64, D128; uniform, incoherent, gradient and
mirrored-gradient backgrounds. C50's literal REFUTED verdict stands as recorded.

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

**Reading:** in the weak-packet limit the populated tower acts on every D ≤ 8 packet as **one universal
stiffness shift √s** — the same for both chiralities, every colour and every node size — pushing the
wavenumber away from denser regions. It is not a universal frequency shift (dw = √s/(2ω_a + κ)) or
displacement, and it does not hold for strong packets (C50). **This universality follows from A′'s
single shared radius, and A′ was selected under the selection rule (MODEL_SPEC §1a), so it is recorded
as a verified consequence, not counted as an independent prediction** (UNIVERSAL_RELATIONS row 13).

**The residual is not a separate field. It is a coordinate of the same state,
one level up.** The node carries a level-≥16 element; its octonionic part is the
shape the gauge structure acts on; **B** measures how far the state is from being
octonionic. So the attachment is not a term to invent — it is an extension of the
state, and the term follows.

    f_residual  =  C_r * mul(g_n, v_n)        g_n octonionic, imaginary

**Every constraint the selection rule imposes is satisfied by construction:**

| requirement | why it holds automatically | measured |
|---|---|---|
| **even in propagation direction** | a **single-node** term with no v₊ − v₋ difference, so k → −k leaves it unchanged; the odd sector is **unreachable**, not merely avoided | — |
| **does no net work** (conservativity) | built from **velocity** with a skew generator, exactly as the D4 gyroscopic κ𝕁v term | F·v = **2.2×10⁻¹⁵** |
| **norm-preserving** | composition returns when one factor is octonionic | **3.3×10⁻¹⁶**, and exactly **0.00e+00** at D64, D256, D1024 |
| **acts non-trivially on B** | the action moves the residual | changed in **200/200**, mean 0.046, max 0.144 |
| **reduces correctly at B = 0** | there the state *is* octonionic, so the term becomes the existing D8 structure [**CORRECTED 2026-11-13:** this overstates it. At B = 0 the term is L_g alone, **one generator**. That is the law D8's plurality argument excludes as the D8 dynamics (it is D2 motion; `z1_d8_plurality.py`); the D8 flow ψ̇ = ψa + bψ needs two generators, and exact J-compatibility forbids the second ([R_a, L_b] = 0 only for b ∥ a). So at B = 0 the term reduces to octonionic left multiplication, **not to the D8 rung's dynamics** (§9, "the D8 two-generator flow is not realised in the lattice"; PROVENANCE §6ac)] | — |

**Compare the gauge term.** βc(v₊ − v₋) is built from *velocity* and is the one
that is **odd** in k — which is exactly why it produces the dispersion asymmetry,
and exactly why an odd *residual* coupling would destroy the identity that
carries it (r\* = 0, no threshold).

**CORRECTION.** An earlier version of this section gave the form as
C_r·mul(g, x) — built from the **state**. That form **does work**: F·v measured at
**12.6**, violating conservativity. The conservative form is built from
**velocity**, F·v = 2.2×10⁻¹⁵, which is the same mechanism as the D4 gyroscopic
term one level up.

**Implemented and gated** (`04_scripts/session/model.py`):

| C_r | energy drift | B evolution |
|---|---|---|
| 0.00 | 1.4×10⁻⁷ | inert to **4.5×10⁻¹⁹** — reduces to the residual-free model |
| 0.05 | 1.4×10⁻⁷ | 0 → 0.0204 |
| 0.20 | 1.6×10⁻⁷ | 0 → 0.0200 |

**OPEN ANOMALY, recorded not buried:** [**CLOSED — label corrected 2026-09-26:** §9 and §5b.7 record it closed as the fixed-T phase sampling of the residual oscillation (f_res ∝ C_r); the text below is kept as written. **No saved script or output reproduces** this table's 0.0204 / 0.0200 rows, §5b.7's ratios 3.88 / 3.83 / 3.85, or the f_res ∝ C_r measurement — the current gate 11 gives B = 3.3×10⁻³ at C_r = 0.05 (`shape_zero_tests/model_gates_radialA_v3.txt`).] B lands near 0.020 at both C_r = 0.05 and
C_r = 0.20 — a fourfold change in coupling producing nearly the same result. That
is not linear response. Either the residual saturates quickly or something is
clamping it, and **C_r should not be treated as a meaningful dial until this is
understood.**

**FINDING 2026-09-26 — the residual coupling is not J-compatible** (`shape_zero_tests/kappa_cr_gate.py`, `kappa_cr_gate_output.txt`; predictions committed first, 53ce955). C_r·L_g does not commute with 𝕁: ‖[𝕁, L_g]‖/‖L_g‖ = **0.999**. So it **violates the adopted J-compatibility principle** (§3: [coupling, 𝕁] = 0) whenever κ > 0 and C_r > 0 — the requirements table above never listed J-compatibility, and gate 11 runs at κ = 0. Consequence: the U(1) phase charge N = Σ Im(ψ̄ψ̇) − (κ/2)\|ψ\|² is not conserved. At κ = 0 it drifts **−36%** (C_r = 0.05) and **−128%** (C_r = 0.20) over T = 20 (q = 1 and q = 3 alike); at **κ\*** it drifts −3.1×10⁻⁴ and −6.3×10⁻³ (q = 1; −4.8×10⁻⁴, −6.4×10⁻³ at q = 3) — **κ\* suppresses the violation to about (C_r/κ)², without removing it** (interpretation, not tested: the non-commuting part of L_g couples the two chirality branches, which κ detunes by κ at every k). Gate 11's criteria still pass at κ\*; energy drift ≤ 1×10⁻⁷ everywhere; at C_r = 0 the charge is conserved to 1×10⁻⁸. κ also changes B: at C_r = 0.05, 2.5× (q = 1) and 6.5× (q = 3) lower at κ\*. **Misses:** the charge drift was predicted to grow ∝ C_r — at κ\* it grows ∝ C_r² (×20 for ×4); B was predicted roughly ∝ C_r² — B(0.20)/B(0.05) = 1.6–1.9 at κ = 0 and 5.0–5.8 at κ\*, against 16 (consistent with the fixed-T turnover above C_r ≈ 0.1 recorded in §6b). [**CORRECTED 2026-09-26:** the charge used above, N = Σ Im(ψ̄ψ̇) − (κ/2)\|ψ\|², omits the C_r part of the Noether charge. With the full charge Q = v·𝕁u + ½u·(G𝕁)u, G = κ𝕁 + C_r L_g, the drift at κ\* is **−3.7×10⁻⁵ (C_r = 0.05) and −5.0×10⁻³ (0.20)** (q = 1; at κ = 0 unchanged, −36% / −131%); "about (C_r/κ)²" is **withdrawn** — κ\* strongly suppresses the violation without removing it, and its scaling is not established (`shape_zero_tests/residual_j_projection.py`, `residual_j_projection_output.txt`).]

### 4b.3 The octonionic field term (c1s) — not the residual, not in the model (2026-09-26)

The c1s package describes an **octonionic term** — cubic, G₂-covariant, parity-odd, built from
the octonionic 3-form c — in a sigma model on the D2/D8 arena (`04_scripts/c1s/scripts/
octonionic_term_*.py`, `d8_cubic_term.py`; `02_synthesis/REVISION_2_BASE.md`). Neither this
spec nor `model.py` ever incorporated it. Rechecked after Revision 2 (REVISION_2_BASE, "Needs
recheck", RECHECKED):
- **survive:** collinear-gradient vanishing; the (3, 3) term exists but is a **null Lagrangian**;
- **do not survive:** the 2D-base variation, covariant and parity results (the D8 base is ℝ⁷,
  where ε^{μν} does not exist); **uniqueness** (the 7D base has 14 non-null (3, 4) invariants).

**A different object from the lattice residual, never linked to it in the sources.** The
residual (§4b.1) is on-site, carries no base derivative, is linear in velocity and uses a fixed
g (breaking G₂ to the SU(3) fixing g); the octonionic term is cubic in fields, carries 3–4 base
derivatives, uses all of c and is G₂-invariant. The residual is neither its linearisation nor
its discretisation; no source relates the two.

**It cannot supply a D8 disturbance without being added.** The D8 flow is an equation for one
ψ on S⁷ with no base, so a derivative term vanishes on it; on the lattice's bases the cubic term
does not exist (q = 1) or is the pull-back of a closed constant 3-form, null by the same
mechanism (q = 3; argued, not run); on the 7D base the (3, 3) term is null and the 14 (3, 4)
candidates are not selected by anything ("existence of non-null terms is not selection").

**The octonion structure reduces 𝕁's U(1) to ℤ₃.** With 𝕁 = L_e (multiplication by the chosen
unit, 𝕆 = ℂ ⊕ ℂ³ — §2, §3), c splits into the Kähler part ω (an index along e; charge 0,
invariant) and Re Ω, the ℂ³ volume form, which carries **charge 3**: c is invariant under
e^{θ𝕁} **only for θ a multiple of 2π/3** (1×10⁻¹⁵ at 2π/3; the Re Ω change is |e^{3iθ} − 1|
exactly; `shape_zero_tests/octonionic_u1_check.py`).

**ℤ₃ phase conservation — tested, 2026-09-26** (hypothesis: in the octonionic sector the right
phase conservation is ℤ₃, invariance under e^{(2π/3)𝕁}, not U(1); predictions committed first,
43874d0; `shape_zero_tests/z3_test.py`, `z3_test_output.txt`, ef449b8). Two ℤ₃'s: **ℤ₃a** =
e^{(2π/3)𝕁} on all node components; **ℤ₃b** = the centre of the SU(3) fixing e (identity on
span{1, e}, e^{2πi/3} on ℂ³), an automorphism of 𝕆 (6×10⁻¹⁵; ℤ₃a is not, 17.6). **For every
linear coupling, commuting with e^{(2π/3)𝕁} is equivalent to commuting with 𝕁** (θ = 2π/3
separates 𝕁's eigenvalues), so ℤ₃ differs from U(1) only for nonlinear terms of charge 3.
- **The residual:** ‖[ℤ₃a, L_g]‖ = sin(2π/3)·‖[𝕁, L_g]‖ exactly (0.8660); L_g also breaks ℤ₃b
  (1.39) unless g = e. Its violation is **charge 2, not 3** (U(1)-charge content 0.866 at 0,
  0.353 at ±2, 0.000 at ±1, ±3, ±4), so the charge is not conserved mod 3. In the gate-11 runs the
  commuting part alone conserves the full Noether charge (10⁻⁸); the anticommuting (charge-2) part
  alone reproduces L_g's drift at κ = 0 (−0.36 vs −0.36; −1.69 vs −1.31). **Miss:** at κ\* it
  overshoots L_g by 2–7× (2.7×10⁻⁴ vs 3.7×10⁻⁵ at C_r = 0.05; 9.6×10⁻³ vs 5.0×10⁻³ at 0.20),
  where agreement within 30% was predicted.
- **Gauge class of an octonionic node** (symmetric couplings; 36 with passivity alone): ℤ₃a gives
  16 = u(4), the same as 𝕁; with the ℂ ⊕ ℂ³ split, 10 = u(1) ⊕ u(3), the same; **ℤ₃b gives 12** —
  u(3) plus all symmetric couplings on the (1, e) plane, i.e. u(1) ⊕ u(3) plus 2 𝕁-breaking
  directions on the ℂ line.
- **The D8 two-generator structure R_a + L_b is forbidden under both** (generic 1.49 / 1.72;
  a = e, generic b 1.24 / 1.24); it commutes only for a = b = e, which plurality excludes.
- **Where ℤ₃ differs:** c(u, u, u) vanishes identically (1×10⁻¹⁶); the neighbour cubic
  c(u_n, u_{n+1}, u_{n+2}) is ℤ₃b-invariant but not U(1)-invariant — multi-vector octonionic
  terms, which the model does not contain.
**Result: the hypothesis does not hold as a rescue.** ℤ₃ is the symmetry of c, but for every linear
coupling in the model ℤ₃-compatibility equals (ℤ₃a) or barely loosens (ℤ₃b, two directions on the
ℂ line) 𝕁-compatibility; the residual's violation is charge 2, which ℤ₃ also forbids.

**One free parameter appears: C_r**, the coupling strength. Dimensionless, and
recorded in `INPUT_LEDGER.md` §2d. Nothing yet fixes its value.

**Not a source of expansion.** ε_V ≥ 5.9 everywhere on the domain, diverging at
both ends, so the residual cannot slow-roll and cannot dominate. B = ¼ is a
potential **maximum** and a critical point of B (|∇B| = 0), so nothing drives a
field there.

---

## 4c. The dimensionful inputs, and what the model derives from them

**Three inputs, with a fourth pending a question.** ℓ (base lattice spacing) and
ℓ_f (fibre size) are written separately because nothing yet identifies them — see
§4c.3(2). If the cone relation identifies them, the count stays at three.

| input | fixes | anchor |
|---|---|---|
| ω | [T] | the D1 clock frequency |
| ℓ | [L] | lattice spacing |
| μ | [M] | node mass |
| ℓ_f | [L] | fibre size — **possibly = ℓ**, see §4c.3 |

| quantity | form | the number |
|---|---|---|
| **ℏ** | (μℓ_f²/T)/n | **NOT DERIVED** — n unfixed, §4c.2a-R |
| Newton **G** | [c₈/(2π²)]·(ℓ⁵/ℓ_f⁴)/μ | **c₈ not yet extracted** |
| **Λ** | (number)/ℓ² | not yet extracted |
| **α = e²/ℏc** | **dimensionless** — no input consumed | **NOT DERIVABLE**, §4c.4 |

**Three or four parameters depending on §4c.3(2) — the count is meaningful**, and it is
the same test used for anomaly cancellation (`INPUT_LEDGER.md` §3): conditions
exceeding parameters and all satisfied is evidence; conditions ≤ parameters is
fitting.

### 4c.1 ℏ — the flux quantum is forced

`04_scripts/session/flux_quantum.py`. Integrality on the structure sphere gives
(1/2πℏ)∮ω = n. The chain runs forward with no choice in it:

1. a complex structure on ℝ⁴ satisfies **J² = −I**, J skew
2. that forces **tr(JᵀJ) = 4** — measured across 400 sampled J, **zero spread**
3. so the sphere has radius **2** in the Frobenius metric — not a choice
4. flux = area = 4πr² = **16π**
5. **n = flux/2π = 8**

**The normalisation is not free.** Rescaling the ideal's basis by λ gives
|J² + I| = 0.75, 3.0, 48.0 — it **breaks** J² = −I. You cannot rescale to a
different radius; the defining condition of a complex structure fixes it.

**Controls.** ℝ² gives n = 4 against ℝ⁴'s n = 8, so the computation is
dimension-sensitive rather than measuring nothing. And the 2-cycle's symplectic
form is unique up to scale — the isotropy constraint matrix is identically zero
to **5.3×10⁻¹⁶**, so there is exactly one invariant antisymmetric form and one
invariant symmetric form.

*Correction banked:* `z1_d4_structure_sphere.py` reported **0** invariant
antisymmetric forms — a relative-only rank threshold on an identically-zero
matrix, the same fault caught four times elsewhere. Its stated conclusion was
right and its own check was not.

### 4c.4 α — searched hard, not derivable, and the reason is structural

**Decompose it.** α = α_GUT × (group factor) × (RG running):

| factor | model's reach |
|---|---|
| group-theoretic normalisation | **OWNED** — sin²θ_W = 3/8 exact (Tr T₃² = 2, Tr Q² = 16/3), so α = α_GUT × 5/8 at unification |
| **α_GUT** | **not derived** — a single dimensionless number |
| RG running to M_Z | needs particle content and scales — the model has neither |

**The model owns the ratio and not the magnitude.** α_GUT is a coupling *at a
scale*, and running needs a hierarchy whose **size** is fixed. §5 of
`HIERARCHIES.md` established the only mechanism the model has — Greene/Diophantine
— generates separations **without fixing their size**.

**A second route also fails.** The model's U(1) is *synthetic*: it comes from the
antisymmetric velocity coupling, so its "charge" is **β** — already dimensionless
and already an **input** (§2d of the ledger). Even the B-2 candidate β = 1/4
is off from α = 1/137.036 by a factor of 34, and nothing identifies a lattice
gyroscopic ratio with a quantum field theory coupling. [**CORRECTED 2026-09-25:**
the lattice U(1) coupling is **β**, the coefficient of βc(ẋ₊ − ẋ₋). It **carries the
dimension of time** — in the source spec's c_ij(x_j − x_i + β·ẋ_j)
(`01_source/spec/shape_zero_v5-3.txt`, "Coupled network") β·ẋ must have the units of
x — and is **dimensionless only in simulation units**. It is **not the cone deficit**:
the ledger's §2d #2 entry is the cone deficit, now named **ζ**, and the lattice β is
§2d #7 (chosen, 0.05, no derivation). The comparison of **1/4 with α concerns ζ**,
the B-2 cone candidate, not the lattice coupling — and neither is a QFT coupling.]

**All three untested hierarchy mechanisms were tried and none anchors a size:**

| mechanism | result |
|---|---|
| rarity / inverse-probability | 1/p = 8 from 16-of-128; reaching 10¹⁷ needs ~19 compounding events, and nothing selects 19 |
| thermodynamic penalty | exp(42) = 1.74×10¹⁸ against a 10¹⁷ target — **see the warning below** |
| attractor spectra | escape rates are exponential in *time*, so they need a time scale — same gap |

**⚠ THE exp(42) NEAR-MISS — recorded because it looked good.** 42 is ‖c‖², a
real quantity in the model, and exp(42) lands within a factor of 17 of the
electroweak–Planck hierarchy. **It is numerology.** The number was available, the
target was known, and they were put together *after seeing both*. No mechanism
says the free energy should be ‖c‖², and none says the hierarchy should be an
exponential. Found while *looking* for a hierarchy rather than while testing
whether hierarchies are anchorable, this would have been very easy to write up.

### 4c.4a The modular decomposition — computed, and still open

A modular form α⁻¹ = F_role × F_residual × F_dyn was proposed, with the first two
factors to be locked to verified architecture so only one number is at issue.
**Both computations were performed. Both factors remain free.**

**F_role — enumerated from the incidence data.** Base set: 3/8, 1, 2, 3, 4, 7, 8,
9, 14, 16, 21, 27, 28, 42, 49, 56, 128. All pairwise products and quotients plus
a sample of triples, filtered to (0.5, 2000). A large discrete set results, and
several land near 137 — **128, 147, 168, 189**. **None is singled out by any rule
already in the formal document** (role completeness, minimality, the passivity
dimension count, the block axiom).

**⚠ 128 is in the model** — it is the orientation count, of which 16 are valid —
and it sits 7% from 137.036. Like exp(42), it is *available* and *close*, and
selecting it would be proximity-after-seeing-the-target. **Forbidden.**

**F_residual — not computable at present.** C_r is a free parameter (§2d of the
ledger). No higher-order passivity or consistency condition currently normalises
it against the leading gauge coupling. A definite value needs a calculation that
does not yet exist.

**Verdict on the decomposition: three unknowns, one equation.** The modular form
is retained **only** as bookkeeping that keeps the required computations explicit
and makes post-hoc fitting visible. **No numerical claim about α is active.**

### 4c.4b CLOSED — α is an input, not a prediction

Five closure routes were proposed and tested against what the model has. **Four
are blocked by results the model itself established; the fifth fails an
arithmetic test.**

| route | verdict |
|---|---|
| geometric matching of node to continuum scale | **blocked** — needs the UV/IR ratio; HIERARCHIES §5 shows the only mechanism generates separations *without* fixing size |
| **topological integer from incidence data** | **blocked** — **137 is prime.** The model's integers factor over {2,3,7}, so **zero** products of up to three reach it. Sums reach it in several arbitrary ways (9+128, 2+7+128, 9+64+64) and therefore select nothing |
| infrared fixed point, C_r drops out | **blocked** — needs RG flow; the ladder is classical, no loops (HIERARCHIES §2) |
| an independent intermediate scale | **blocked** — ω, ℓ, μ, ℓ_f are all *inputs*; every derived quantity (κ = 0.0799 [retracted; corrected −0.0187, §5], 3/8, 2, 6, 42) is dimensionless. No derived scale exists |
| **withdraw the numerical claim** | **adopted** |

**The primality is a real obstruction, not a failed search.** A topological or
counting argument yields integers assembled from the model's structure — 7
points, 3 per line, 16 of 128, 42 constants — and every one factors over small
primes. **137 cannot be built from them multiplicatively.**

**CLOSURE: the model is consistent with the measured α and does not predict it.**
α normalises one free parameter, the same status ω, ℓ and μ hold. The
architectural statement survives — α receives contributions from the role
structure and the residual sector, and the model constrains their **form** while
the **value** is input.

**Do not re-attempt the four blocked routes.**

**Verdict.** Large numbers are *available*; **selection** is what is missing.
The model produces hierarchy **structure** and cannot produce hierarchy
**magnitude**. α needs magnitude. This is closed, not open.

### 4c.0 Dimensional arithmetic is done in code

`04_scripts/session/dimensions.py`. Every dimensional claim in this section is
checked by that module, not written by hand. **The same quantity was claimed
derived and then claimed dimensionally impossible, and both were wrong** —
hand-written exponents in prose, the same class of error as the factor-of-ten κ.
Dimensional analysis looks like reasoning rather than measurement, which is why
it escaped the Phase 0 rule. It is measurement.

Convention: c = 1, so [L] = [T] and the independent dimensions are L and M.
Anchor: r_s = 2GM in D = 4 gives [G₄] = L/M, and in general
**[G_D] = L^(D−3)/M**.

**A finding from the module:** ℏ and e² have the **same** dimensions, L·M. That
is why **α = e²/ℏc is dimensionless** — so the model does not need a scale for
the electromagnetic coupling. **α is a pure number the model either produces or
does not**, consuming no input. That is the same shape as the results that
worked, and a better target than e² itself.

### 4c.2b D = 8 — closed by arithmetic, not by holonomy

**D = dim(base) + dim(fibre) = 4 + dim(ℂP²) = 4 + 4 = 8.** Both are already
established: the base at q = 3 by three intersecting requirements (§2b of the
ledger), the fibre as ℂP² by the Grassmannian at n = 3 (§4c.2). No
special-holonomy argument is required.

**A proposed holonomy route does not hold, and its correction is worth keeping.**
The proposal was that a metric connection preserving both a complex structure and
a non-vanishing 3-form exists only in dimension 7 or 8. Against Berger's
classification:

| group | dim | preserves | note |
|---|---|---|---|
| G₂ | 7 | a **3-form** | **no complex structure** — 7 is odd |
| Spin(7) | 8 | a **4-form** (Cayley) | no complex structure |
| SU(4) | 8 | J and a **4-form** | not a 3-form |
| **SU(3)** | **6** | **J and a holomorphic 3-form Ω** | **both** |

**Neither 7 nor 8 has both.** The group preserving a complex structure *and* a
3-form is **SU(3) in dimension 6**.

**And 6 = ℝ⁶ = ℂ³ = the trimer node.** So the corrected argument is a **second,
independent route to n = 3** — passivity plus a role 3-form selects dimension 6,
which is the node the role triad already fixes. Two independent derivations of
the node size is stronger than one, and it is recorded here rather than as a
route to ambient D.

### 4c.3 G — dimensionally sound, one number owed

**The cycle question closed** (§4c.2): the structure manifold of an n-dimer node
is the Grassmannian Gr(k,n) = U(n)/(U(k)×U(n−k)). At n = 2 that is Gr(1,2) = S²,
recovering the structure sphere as a control. **At n = 3 — the model's node, by
the role triad — it is Gr(1,3) = ℂP².**

**And the two gauge routes then agree**, which is the strongest structural check
in this area: **Isom(ℂP²) = PSU(3), dimension 8**, exactly matching the su(3)
part of passivity's **u(3)**, dimension 9. The leftover u(1) is the one the
lattice supplies separately through the antisymmetric velocity coupling. The
mismatch flagged in §3 was a symptom of not having fixed the cycle.

**The reduction is dimensionally consistent.** With c = 1 the standard result is
[G_D] = L^(D−3)/M — checked against the Schwarzschild radius r_s = 2GM, giving
[G₄] = L/M. ℂP² is **four**-dimensional, so the total space is **D = 8**:

| fibre | f | D = 4+f | [G_D] | Vol | [G_D/Vol] |
|---|---|---|---|---|---|
| S¹ | 1 | 5 | L²/M | L¹ | **L/M** ✓ |
| S² | 2 | 6 | L³/M | L² | **L/M** ✓ |
| **ℂP²** | 4 | **8** | L⁵/M | L⁴ | **L/M** ✓ |

**G₄ = G₈/(2π²ℓ_f⁴)** is well-formed for any fibre dimension.

*Retraction:* an earlier version of this section claimed the reduction was short
by L³ and concluded G "does not follow". **That was an arithmetic error** — the
c ≠ 1 form of [G_D] combined with taking D = 5 for a four-dimensional fibre.
Recorded in `PROVENANCE.md`; the lesson is to do dimensional arithmetic **in
code** before drawing a structural conclusion from it.

**What remains open is narrower.** Writing G₈ = c₈ℓ⁵/μ:

    G₄ = [c₈/(2π²)] · (ℓ⁵/ℓ_f⁴) / μ

Two questions, both real and neither a dimensional inconsistency:

1. **the pure number c₈** — not yet extracted from the model
2. **whether ℓ_f = ℓ** — if so, G₄ = [c₈/(2π²)]·ℓ/μ and the input count stays
   at three

On (2): rigidity establishes the fibre has **no modulus** — deforming the
imaginary products destroys composition (1.4×10⁻¹ at 1% against 3.6×10⁻¹⁵ at
exact), and the 16 valid structures are discrete. That forbids the size
*varying*; it does not by itself *identify* ℓ_f with ℓ. The internal candidate is
the cone (§0): mass radial, shape angular, so the fibre's scale would be set by
the radial coordinate's own unit. Not established.

### 4c.2 Which cycle is physical — NOT SETTLED, and it is a factor of two

The n = 8 above was computed on **SO(4)/U(2)**, the **n = 2** structure sphere.
**The model's node is n = 3** by the role triad. So the calculation is internally
correct and may be about the wrong object.

**Topology eliminates two of four candidates outright:**

| cycle | H₂ | can carry integrality? |
|---|---|---|
| S² | ℤ | **yes** |
| **ℂP²** | ℤ | **yes** — the colour–isospin coset, the n = 3 structure |
| S³ | **0** | no 2-cycle |
| S⁷ | **0** | no 2-cycle |

So S³ and S⁷ cannot carry an integrality condition at all, and only two
candidates remain. **They disagree:**

| object | normalisation | radius | flux | **n** |
|---|---|---|---|---|
| structure sphere of ℝ⁴ | J² = −I forces tr(JᵀJ) = 4 | 2 | 16π | **8** |
| ℂP¹ inside ℂP² | su(3): tr(λ_aλ_b) = 2δ_ab, verified exactly | √2 | 8π | **4** |

Both are internally consistent. They are **different objects**, and nothing in
the model yet says which one physical quantisation sees.

### 4c.2a-R ℏ — RETRACTED. The derivation does not hold.

**The error.** `tr(λ_aλ_b) = 2δ_ab` normalises the **Lie-algebra generators**.
Converting that into a definite **geometric radius on ℂP²** is illegitimate —
they are different objects. A generator normalisation says nothing about the
overall scale of the metric on the quotient.

**What integrality actually gives.** Area(ℂP¹) = kπ ⟹ n = k/2, integral for every
**even** k. So n ∈ {1, 2, 4, 8, …} all satisfy integrality and **nothing selects
one member**.

**Three of my own statements were mutually inconsistent**, which is how the error
survived:

| statement | implied scale | n |
|---|---|---|
| "radius √2 → area 8π" | k = 8 | 4 |
| "lengths ×√2 → Vol = 2π²" | k = 2 | 1 |
| standard Fubini–Study, Vol = π²/2 | k = 1 | **½ — violates integrality** |

**Corrected status: ℏ = μℓ_f²/(T·n) with n an unfixed even-family integer.**
ℏ is the unit fixed by integrality, not an output.

**This returns the claim to C1S §9's original assessment** — *integrality
discretises, ℏ is the unit not the output.* That assessment was right and was
overturned here on an error.

**What survives, and it is real:**

| claim | status |
|---|---|
| the fundamental cycle is ℂP¹ ⊂ ℂP², fixed by node size | **stands** |
| the lattice spacing never enters the single-node moment map | **stands** |
| integrality **discretises** the scale rather than leaving it continuous | **stands** |
| a unique integer n is determined | **fails** |

*The section below is retained for the record and is superseded by this one.*

### 4c.2a [SUPERSEDED — full text in `PROVENANCE.md` §6c]

The three-lemma ℏ derivation, retained for the record. Its conclusion is
**retracted** by §4c.2a-R above; the corrections it required are in
`PROVENANCE.md` §6c. **Do not build from it.**

### 4c.2b D = 8 — closed by arithmetic, not by holonomy

**D = dim(base) + dim(fibre) = 4 + dim(ℂP²) = 4 + 4 = 8.** Both are already
established: the base at q = 3 by three intersecting requirements (§2b of the
ledger), the fibre as ℂP² by the Grassmannian at n = 3 (§4c.2). No
special-holonomy argument is required.

**A proposed holonomy route does not hold, and its correction is worth keeping.**
The proposal was that a metric connection preserving both a complex structure and
a non-vanishing 3-form exists only in dimension 7 or 8. Against Berger's
classification:

| group | dim | preserves | note |
|---|---|---|---|
| G₂ | 7 | a **3-form** | **no complex structure** — 7 is odd |
| Spin(7) | 8 | a **4-form** (Cayley) | no complex structure |
| SU(4) | 8 | J and a **4-form** | not a 3-form |
| **SU(3)** | **6** | **J and a holomorphic 3-form Ω** | **both** |

**Neither 7 nor 8 has both.** The group preserving a complex structure *and* a
3-form is **SU(3) in dimension 6**.

**And 6 = ℝ⁶ = ℂ³ = the trimer node.** So the corrected argument is a **second,
independent route to n = 3** — passivity plus a role 3-form selects dimension 6,
which is the node the role triad already fixes. Two independent derivations of
the node size is stronger than one, and it is recorded here rather than as a
route to ambient D.

### 4c.3 G — dimensionally sound, one number owed

**The cycle question closed** (§4c.2): the structure manifold of an n-dimer node
is the Grassmannian Gr(k,n) = U(n)/(U(k)×U(n−k)). At n = 2 that is Gr(1,2) = S²,
recovering the structure sphere as a control. **At n = 3 — the model's node, by
the role triad — it is Gr(1,3) = ℂP².**

**And the two gauge routes then agree**, which is the strongest structural check
in this area: **Isom(ℂP²) = PSU(3), dimension 8**, exactly matching the su(3)
part of passivity's **u(3)**, dimension 9. The leftover u(1) is the one the
lattice supplies separately through the antisymmetric velocity coupling. The
mismatch flagged in §3 was a symptom of not having fixed the cycle.

**The reduction is dimensionally consistent.** With c = 1 the standard result is
[G_D] = L^(D−3)/M — checked against the Schwarzschild radius r_s = 2GM, giving
[G₄] = L/M. ℂP² is **four**-dimensional, so the total space is **D = 8**:

| fibre | f | D = 4+f | [G_D] | Vol | [G_D/Vol] |
|---|---|---|---|---|---|
| S¹ | 1 | 5 | L²/M | L¹ | **L/M** ✓ |
| S² | 2 | 6 | L³/M | L² | **L/M** ✓ |
| **ℂP²** | 4 | **8** | L⁵/M | L⁴ | **L/M** ✓ |

**G₄ = G₈/(2π²ℓ_f⁴)** is well-formed for any fibre dimension.

*Retraction:* an earlier version of this section claimed the reduction was short
by L³ and concluded G "does not follow". **That was an arithmetic error** — the
c ≠ 1 form of [G_D] combined with taking D = 5 for a four-dimensional fibre.
Recorded in `PROVENANCE.md`; the lesson is to do dimensional arithmetic **in
code** before drawing a structural conclusion from it.

**What remains open is narrower.** Writing G₈ = c₈ℓ⁵/μ:

    G₄ = [c₈/(2π²)] · (ℓ⁵/ℓ_f⁴) / μ

Two questions, both real and neither a dimensional inconsistency:

1. **the pure number c₈** — not yet extracted from the model
2. **whether ℓ_f = ℓ** — if so, G₄ = [c₈/(2π²)]·ℓ/μ and the input count stays
   at three

On (2): rigidity establishes the fibre has **no modulus** — deforming the
imaginary products destroys composition (1.4×10⁻¹ at 1% against 3.6×10⁻¹⁵ at
exact), and the 16 valid structures are discrete. That forbids the size
*varying*; it does not by itself *identify* ℓ_f with ℓ. The internal candidate is
the cone (§0): mass radial, shape angular, so the fibre's scale would be set by
the radial coordinate's own unit. Not established.

### 4c.2 Which cycle is physical — NOT SETTLED, and it is a factor of two

The n = 8 above was computed on **SO(4)/U(2)**, the **n = 2** structure sphere.
**The model's node is n = 3** by the role triad. So the calculation is internally
correct and may be about the wrong object.

**Topology eliminates two of four candidates outright:**

| cycle | H₂ | can carry integrality? |
|---|---|---|
| S² | ℤ | **yes** |
| **ℂP²** | ℤ | **yes** — the colour–isospin coset, the n = 3 structure |
| S³ | **0** | no 2-cycle |
| S⁷ | **0** | no 2-cycle |

So S³ and S⁷ cannot carry an integrality condition at all, and only two
candidates remain. **They disagree:**

| object | normalisation | radius | flux | **n** |
|---|---|---|---|---|
| structure sphere of ℝ⁴ | J² = −I forces tr(JᵀJ) = 4 | 2 | 16π | **8** |
| ℂP¹ inside ℂP² | su(3): tr(λ_aλ_b) = 2δ_ab, verified exactly | √2 | 8π | **4** |

Both are internally consistent. They are **different objects**, and nothing in
the model yet says which one physical quantisation sees.

### 4c.2a-R ℏ — RETRACTED. The derivation does not hold.

**The error.** `tr(λ_aλ_b) = 2δ_ab` normalises the **Lie-algebra generators**.
Converting that into a definite **geometric radius on ℂP²** is illegitimate —
they are different objects. A generator normalisation says nothing about the
overall scale of the metric on the quotient.

**What integrality actually gives.** Area(ℂP¹) = kπ ⟹ n = k/2, integral for every
**even** k. So n ∈ {1, 2, 4, 8, …} all satisfy integrality and **nothing selects
one member**.

**Three of my own statements were mutually inconsistent**, which is how the error
survived:

| statement | implied scale | n |
|---|---|---|
| "radius √2 → area 8π" | k = 8 | 4 |
| "lengths ×√2 → Vol = 2π²" | k = 2 | 1 |
| standard Fubini–Study, Vol = π²/2 | k = 1 | **½ — violates integrality** |

**Corrected status: ℏ = μℓ_f²/(T·n) with n an unfixed even-family integer.**
ℏ is the unit fixed by integrality, not an output.

**This returns the claim to C1S §9's original assessment** — *integrality
discretises, ℏ is the unit not the output.* That assessment was right and was
overturned here on an error.

**What survives, and it is real:**

| claim | status |
|---|---|
| the fundamental cycle is ℂP¹ ⊂ ℂP², fixed by node size | **stands** |
| the lattice spacing never enters the single-node moment map | **stands** |
| integrality **discretises** the scale rather than leaving it continuous | **stands** |
| a unique integer n is determined | **fails** |

*The section below is retained for the record and is superseded by this one.*

### RESOLVED — the 1-D Bloch map DOES hold at q = 3

**Retraction.** An earlier version of this section reported a stable ~10–12×
discrepancy between q = 1 and q = 3 and concluded the 1-D segment map fails on a
3-D base. **That was wrong.** It was the product of three compounding protocol
faults, not physics.

**With axis-aware force, a FULL transverse slab, and post-exit readout certified
by cumulative displacement:**

| gauge region | cleared | B_y sim | B_y from U_1D | angle |
|---|---|---|---|---|
| **full slab** | yes | **+0.885** | **+0.884** | **1.7°** |
| tube r = 4 | yes | +0.582 | +0.884 | 21.5° |
| tube r = 2.5 | yes | +0.270 | +0.884 | 45.1° |

**q = 3 matches the 1-D prediction to 1.7° — the same quality as q = 1.**

**What the earlier discrepancy actually was**, in order of contribution:

1. **Tube clipping.** A gauge region narrower than the packet's transverse
   support reduces the effective coupling. The rotation falls monotonically with
   tube radius — 0.885 (slab) → 0.582 (r=4) → 0.270 (r=2.5) — which is exactly
   the "order of magnitude" that was misread as a q = 3 effect.
2. **Mid-segment readout.** Several runs measured while the packet was still
   inside the segment.
3. **A flat `np.roll` in `force`** in one working copy (the committed `model.py`
   has the axis-aware `_shift` and is correct).

### Gate 7 at q = 3 — provisional pass

Full slab, post-exit certified by cumulative displacement, axis-aware force:

| case | sim-vs-pred AB / BA | measured split | predicted | error |
|---|---|---|---|---|
| u(2), g = 0.12/0.08 | **3.1° / 3.2°** | 30.2° | 24.2° | 6.0° |
| u(3), g = 0.15/0.15 | **3.4° / 3.0°** | 61.4° | 55.7° | 5.7° |

Each individual ordering tracks the composed U_seg prediction to **~3°** — the
same quality as the single-segment test — with drift ~10⁻⁹ and
**non-commutativity clearly present** (splits of 30° and 61°, not zero).

**The ~6° split error has been decomposed**, and only part of it is removable:

| contribution | size | removable? |
|---|---|---|
| per-order tracking error (~3° each) | accumulates into the split | no — it is the map's own accuracy |
| ~~**kinematic**, from unequal \|g\| → differential group velocity~~ | ~~~1.4°~~ **0 — READOUT ARTEFACT** | see below |
| **order-dependent spatial profile**, non-commuting axes | **~4–5°** | **no** |
| **total** | **~6°** | — |

**⚠ CORRECTED (clearing-readout rerun).** The "~1.4° kinematic" row is wrong.
The q = 3 numbers in this section were read with the centroid certificate
(`run_until_exit`), which fires with **98% of the packet still inside the
segment windows** — it certifies exit 2 sites past the segment while the window
extends 10 further. Rerun on a 320×12×12 full slab, reading out only once every
window holds < 10⁻⁶ of the weight:

| | readout | weight in windows | split | predicted | split error | Abelian floor | per-order (AB/BA) |
|---|---|---|---|---|---|---|---|
| u(2) | centroid | 98% | 103.21° | 100.80° | 2.41° | 0.977° | 4.59° / 3.50° |
| u(2) | **clearing** | < 10⁻⁶ | 105.89° | 100.80° | **5.09°** | **0.000°** | **3.01° / 3.62°** |
| u(3) | centroid | 98% | 64.91° | 64.97° | 0.06° | 1.049° | 2.86° / 1.87° |
| u(3) | **clearing** | < 10⁻⁶ | 60.54° | 64.97° | **4.43°** | **0.000°** | **5.21° / 5.23°** |

**The Abelian floor is exactly 0 at q = 3**, as the algebra requires [at κ = 0.5; at
the operating point κ\* `q3_gate.py` reads 0.066° / 0.030° — open, §9] [**RESTORED
2026-09-25: exactly 0 at q = 3, at κ\* as at κ = 0.5** — `q3_gate.py` reads 0.000° for u(2)
and u(3) at both. The 0.066° / 0.030° was a readout-timing artefact: a carrier launch (every Fourier mode at the carrier ω) leaves off-branch content that makes the carrier-ω readout oscillate in time — up to 0.066° (u(2)) and 0.082° (u(3)) within one run at κ\* — and the two floor runs were read at unequal clearing times (357 / 363 and 359 / 361).
κ = 0.5's exact zero came from reading both floor runs at the same time by
coincidence. `q3_gate.py` now launches per mode and reads each pair at one time; §3,
"ADOPTED", and §4d.1]; ~1° was the
packet read mid-exit. Unequal strengths change *when* a packet arrives, not its
final internal state. **The centroid readout's good agreement (u(3): 0.06°) was a
coincidence of mid-exit timing.** A single segment misses its prediction by
**2.70°** after clearing. **The ~4–5° split error is real and intrinsic** to the
single-wavenumber product prediction; the candidate cause — the prediction uses
one wavenumber while a localised 3-D packet spans many — is **untested**.

**Provenance gap:** the original q = 3 configurations were run interactively and
never saved, so the numbers below and the ~30° u(2) split quoted elsewhere
cannot be reproduced. The rerun rebuilt the protocol from the stated
requirements; its u(2) split is ~106°, not ~30°, so it is **not** a
reproduction — old-vs-new comparisons are on identical runs.

**RESOLVED — the ~4–5° is the single-wavenumber approximation.** Averaging the
segment rotation over the packet's actual wavenumber content (17,112 Fourier
components of the regenerated initial field, each propagated with its own
frequency and transverse term, readout Σ P(k) U(k)ρ₀U(k)†) closes the gap. No
simulations rerun; the single-wavenumber column reproduces the old errors exactly:

| quantity | measured | single-k error | **spectrum-averaged error** |
|---|---|---|---|
| single segment, u(2) | — | 2.70° | **0.11°** |
| u(2) per-order AB / BA | — | 3.01° / 3.62° | **0.08° / 0.14°** |
| **u(2) split** | 105.89° | 5.09° (pred 100.80°) | **0.04°** (pred 105.85°) |
| u(3) per-order AB / BA | — | 5.21° / 5.23° | **0.10° / 0.10°** |
| **u(3) split** | 60.54° | 4.43° (pred 64.97°) | **0.17°** (pred 60.71°) |

[The tables in this subsection are at κ = 0.5 — superseded by the change of operating point (2026-09-25), not retracted. `q3_gate.py` at κ\*:
u(2) 99.88 / 99.98°, u(3) 94.76 / 95.00° — §3, "ADOPTED".] [After the readout fix
(per-mode launch, one readout time per pair): u(2) 99.58 / 99.58°, u(3) 94.09 / 94.10° at
κ\*; 106.33 / 106.33° and 60.89 / 60.89° at κ = 0.5; per-order ≤ 0.005°, floors 0.000° —
the spectrum-averaged prediction now agrees to 0.001–0.005°, not 0.04–0.17°.]

Retained weight: all but 5×10⁻¹¹. **The product U_B·U_A works when taken mode by
mode.** It fails as a single-carrier product because a 3-D packet this localised
spans a wide range of wavenumbers, including transverse ones that shift the
frequency. At q = 1 the width-8 packet is narrow in k and has no transverse
modes, which is why the carrier approximation suffices there (0.2–0.45°).

**⚠ The claim below that the ~4–5° is "irreducible" and that "a pure product
carries no spatial information" is WRONG** — retained for the record.

**Every q = 3 discrepancy in this line is now explained:** the floor and gate 8's
0.39° were readout timing (exactly 0 under clearing); the split error was the
carrier approximation (0.04–0.17° when averaged). **The gauge sector is
quantitatively verified on the three-dimensional base.** Scope: one geometry,
width-3 packet; reflections and in-segment chirality mixing neglected — the
agreement suggests both are small.

*The original text follows for the record.*

**The ~4–5° survives equal strengths**, so it is not kinematic. Its mechanism:
after the first segment the state is a *different eigenstate mixture* depending
on which segment came first, so the **spatial** profile arriving at the second
segment is order-dependent even when \|g\| matches. **A pure product U_B·U_A
cannot represent this** — it composes internal-space operators and carries no
spatial information between them.

### Gate 7 reformulated — control-subtracted, and it passes

**The unitary product is the wrong pass criterion.** Applying U₂ to the
**measured mid-state** gives 3.7° / 5.9°, *worse* than the plain product's
3.1° / 3.2°. So the residual is not "bad mid-state, good second map" — global
composition of internal unitaries is the wrong object once the packet carries
spatial structure. That rules out the obvious fix.

**Measurement form, requiring no theory map:**

| quantity | u(2) | u(3) |
|---|---|---|
| non-commuting split | ~30° | ~60° |
| **Abelian split, unequal \|g\| — the instrument's zero** | **~1.4°** | **~1.4°** |
| **non-commutative excess** | **~29°** | **~59°** |

**Pass criterion:**
1. Abelian unequal-\|g\| split < 3° — the floor is under control
2. non-commuting split ≫ that floor — the signal is present
3. sim-vs-U₂U₁ reported, **not** used as a gate

**Both conditions met, with a 20× separation.** Gate 7 measures dynamical
non-commutativity at q = 3 directly, independent of the theory residual.

**Boundary, so the excess is not over-read:** the Abelian floor removes the
*kinematic* contribution but **not** the ~4–5° order-dependent profile effect,
which exists only for non-commuting axes (commuting axes give the same mid-state
mixture either way). So 29°/59° is a **detection** of non-commutativity, not a
precise measurement of its magnitude. It should not later be quoted as "the
splitting is 29.0°."

**The profile-weighted map was built and tested at q = 1** (segments 60/80):

| predictor | split | residual vs measured |
|---|---|---|
| **measured** | **101.123°** | — |
| plain product U_B·U_A | 100.799° | **0.323°** |
| **profile-weighted U₂** | 100.880° | **0.242°** |
| global U₂ on the mid-state | 122.615° | **21.5°** |

[κ = 0.5 — superseded by the change of operating point (2026-09-25), not retracted. At κ\* the q = 1 split is 98.74° measured, 98.26°
predicted (§3, "ADOPTED").]

**Three findings:**

1. **Mid-state composition is definitively wrong** — 21.5°, an order of
   magnitude worse than the plain product. The obvious fix is not merely
   inadequate, it is actively harmful.
2. **Profile weighting is a marginal gain** — 0.24° against 0.32°. Directionally
   right, 0.08° of improvement, **not worth building** on the chain.
3. **The product residual at q = 1 is already sub-degree**, so the ~6° figure
   was a **q = 3 protocol** effect, not a missing bulk-arrival term. Two of the
   three items filed as "theory" were really protocol.

**Status: optional polish, not required for the gate.** A slice map would matter
more at q = 3, where the product residual is a few degrees — but that affects
*product agreement*, not the control-subtracted gate, which passes at ~6000×
separation.

**Consequence:** gap control and strength matching cannot remove this floor. A
full fix needs a spatial arrival model; otherwise the few-degree residual is
intrinsic to the short-gap protocol. This is the same *class* of limitation as
the ≤20-site gap requirement at q = 1 (§7 step 8), now quantified rather than
merely constrained.

**Provisional, not full, pass:** the physics is present and quantitative
agreement is a few degrees, but the split error sits just above a tight 5°
threshold and has a named unmodelled cause.

**Implemented in `model.py`:** `ordering_test(q=, side=, axes=)` with an
overlap assertion, `abelian_floor()` with a vacuous-equal-strength guard, gate 7
on the control-subtracted criterion with the product residual reported but not
gated, and **`run_until_exit()`** — which certifies clearance by **cumulative
displacement**, the check that modular position cannot perform.

**Requirements for any q = 3 gauge measurement**, learned here:

- **full slab**, or a tube large enough to contain the packet's transverse support
- **axis-aware** differences in *both* `force` and `make_links`
- **post-exit** readout certified by **cumulative displacement**, never modular
  position — a dispersed packet defeats `argmax` as well as wrap detection

**On gate 8's 0.39° — RESOLVED: readout timing, not group velocity.** Gate 8's
quantity is the u(2) Abelian floor, which is **exactly 0.000°** under clearing
readout at q = 3 (and at q = 1). The earlier attribution to arrival-profile
differences from unequal group velocities is **not supported**: it was the
packet read mid-exit.

**On gate 6:** κ is a property of the beam profile, not a universal constant.
[Superseded by the κ(w = 2, side) closure, §5: only the plane-wave κ = −0.0187 is
a real coefficient (the plain-cosine-launch value at A = 0.3; the exact wave gives
−0.01775 — §5, "κ to fourth order"); a localised beam's box-averaged κ depends on the box and goes
to zero as it grows, so it is not a property of the beam alone.]
The *pinning* survives every geometry; only the A² coefficient moves. See
`PINNED_ASYMMETRY_TEST.md`.

### 4d.1 Seven measurement traps, all encountered in this port

*(Six as first recorded; the seventh added 2026-09-25.)*

Recorded because each produced a plausible wrong number before being caught.

| trap | signature | cost |
|---|---|---|
| **flat indexing** | `np.roll(x, s, axis=0)` on a flat (N,D) array addresses the **last** spatial axis, not the first | gauge terms coupled along the wrong axis; drift 0.019 |
| **flat segment placement** | `W[start+j]` likewise placed a segment as a line along the last axis | same |
| **transverse-uniform seed** | q = 3 results **bit-identical** to q = 1 — zero transverse Laplacian, so 3D reduces exactly to 1D | a vacuous "verification" of κ |
| **overlapping segments** | segments 3 apart with RAMP length 12 overlap by 9 sites | a spurious 63° Abelian splitting |
| **wrap-around** | modular position **cannot** detect it — needs **cumulative displacement** | double traversal read as a single pass |
| readout before full clearing | a centroid past a segment does not mean the packet has left it: run_until_exit fires with 98% of the weight still in the segment windows at q = 3, and 16–18% remains at gate 7's fixed T = 180 at q = 1 | Abelian floors of ~1° (q = 3) and ~0.016° (q = 1) that are exactly 0 under a clearing readout; gate 8's 0.39° attributed to group velocity |
| **launching off the orbit** | a linearly seeded wave (plain cosine, velocity at the linear frequency, no static shift or harmonics) is **not the nonlinear wave**; the launch leaves free oscillations behind, and at fourth order the measured frequency depends on the launch | the plane-wave κ at A = 0.3 read as −0.01869 against the travelling wave's −0.01775 — about 80% of the apparent amplitude growth (§5, "κ to fourth order") |

**The pattern across the first five: identical or exactly-zero numbers from
configurations that should differ.** Equal strengths in an ordering test make the
two specs the *same array*; that control cannot fail and returned 0.000° three
times before being caught.

Trap 6 is a different pattern: a certificate that reports success without checking the thing it certifies. At q = 1, clearing leaves the gate-7 split unchanged to 0.01° and moves per-order residuals ≤ 0.09°, but takes the Abelian floor to exactly 0 — which made gate 7's old criterion, split > 10 × floor, impossible to fail. Gate 7 now tests the split against the independent prediction.

Trap 7 is a preparation error: the instrument was calibrated, the initial state was
not. It is invisible at second order — the linear launch gives the right A → 0
coefficient — and appears only when the amplitude dependence is read. A run launched
on the exact wave (`kappa_pw4_seed.py`) has a zero error bar; a launch-dependent one
shows the free oscillations as a weighted-versus-unweighted fit disagreement.

**Traps 6 and 7 combined (2026-09-25): the q = 3 Abelian floor at κ\*.** A carrier launch
(every Fourier mode given the carrier frequency — trap 7's kind of preparation error)
leaves off-branch content, which makes the carrier-ω readout oscillate in time by up to
0.07–0.08°; the clearing certificate (trap 6's kind of check) then reads each run at
its *own* clearing time, so two runs whose dynamics commute were compared at unequal
times (357 / 363) and differed by 0.066°. Either fix alone removes it: read both runs
at one time (floor 0.00001°), or launch each mode at its own ω(k) (readout constant,
floor ~0 at any times). κ = 0.5's 0.000° was the same instrument read at equal times
by coincidence — the pattern of the first five traps, an exactly-zero number from
configurations that should not have been trusted to give one. `q3_gate.py` now does
both.

**Gate 7 under the radial well (2026-09-26).** With the adopted node form (§1a) the
Abelian floor rose from 0.050° to 0.161° at the fixed readout. **It is not the readout
trap:** under the clearing readout it stays at 0.160° (u(2)) and 0.096° (u(3)) and halves
at half amplitude (ratio 0.501), while the elementwise floor falls to 4×10⁻⁵°
(`shape_zero_tests/radialA_tests.py`, predictions committed first). It is the radial form's
**first-order self-precession**: a circular a-wave in dimer j sees stiffness √5 + |ψ_j|,
so its local frequency shifts by |ψ_j|/(2ω + κ).

*Derivation added to the prediction* (`model.precession_prediction`): for
ψ_j(n, t) = s_j F(n, t), the lattice-summed density matrix acquires, to first order, the
rotation P = diag(exp(−i|s_j| I/(2ω + κ))), I = ∫A_eff dt, A_eff = ΣF³/ΣF² from the exact
linear free envelope; segments are applied as unitaries at their centre-crossing times.
Neglected: the O(A·g) change of the in-segment wavenumbers, O(A²), reflections — and the
finite crossing time (the segment is treated as instantaneous).

*Result* (predictions committed first, `shape_zero_tests/gate7A_predictions.txt`; the
clearing-readout measurements for this setup already existed from `radialA_tests.py` and
were not used to fit anything): the correction **captures the bulk precession** —
per-order errors fall from 3.4–3.8° (linear prediction) to **0.16 / 0.36°** (u(2)) and from
2.3–3.3° to **0.41 / 0.29°** (u(3)); splits agree to 0.22° and 0.02°. It **over-predicts the
order-dependent floor by a factor ~1.8** (0.294° vs 0.160°; 0.175° vs 0.096°), so gate 7
**fails** its floor criterion (|Δfloor| < 0.05°). The likely cause is the instantaneous-
segment approximation: the packet (FWHM ~19 sites) is as wide as the segment gap (20
sites) and the spinor rotates during each ~25-time-unit crossing, which is exactly where
the order-dependent part accumulates. **Proposed alternative, not done:** a slice model —
each packet slice crosses the ramp profile at the group velocity, rotating per link while
precessing at |s_j|F/(2ω + κ), the density matrix averaged over slices with weight F² —
with predictions committed before running. The amplitude was not lowered.

`q3_gate.py` under the radial form (its predictor has no precession term): **PASS**, with
looser agreement — per-order 0.40 / 0.45° (u(2)), 0.16 / 0.15° (u(3)), floors 0.101° and
0.053° (were 0.001–0.004° and 0.000°; `shape_zero_tests/q3_gate_radialA.txt`).

**Amplitude scaling — the small-amplitude limit (2026-09-26).** Gate 7 (clearing readout)
and `q3_gate.py` were run under the radial form at A = 10⁻³, 5×10⁻⁴, 2.5×10⁻⁴, and every
deviation from the **linear** gauge prediction was fitted against A (predictions and the
tolerance — an intercept is zero if |a| < max(2σ, 0.01°); linear if the 3-point residuals
are < 5% — committed before the run; `shape_zero_tests/amp_scaling.py`,
`amp_scaling_report.txt`). **In the small-amplitude limit the radial model reduces to the
linear gauge dynamics:**
- **q = 3: every intercept is zero** within max(2σ, 0.01°) — floors −0.00002 and −0.00001°,
  split errors −0.0016 and −0.0025°, per-order 0.0006 / 0.0005° (u(2)) and 0.0036 / 0.0038°
  (u(3); inside the floor, and equal to the spectrum-averaged predictor's own known
  accuracy).
- **q = 1: the floor is zero** (+0.0002 ± 0.0001°, +0.00004 ± 0.00002°), while the **split
  and per-order intercepts equal the single-carrier prediction's known error** (split
  +0.265° and −0.015°; per-order 0.15 / 0.31° and 0.39 / 0.26°, against the elementwise
  clearing values +0.26, −0.02, 0.12 / 0.27, 0.40 / 0.26°) — **as predicted before the run**.
- **Every deviation is linear in amplitude** (fits, and every Bloch-vector component), so
  **nothing beyond the first-order self-precession is present.**

[2026-09-27: form (A)'s slopes; form (A′)'s are in §1a, "ADOPTED 2026-09-27".] **Measured slopes — the targets for the next derivation** (degrees per 10⁻³ of amplitude;
per-order = the precession part of the vector fit at A = 10⁻³; `certify_gates_slopes.json`):

| quantity | q = 1 (gate 7) | q = 3 (q3_gate) |
|---|---|---|
| u(2) floor | 0.1601 | 0.1008 |
| u(3) floor | 0.0964 | 0.0528 |
| u(2) split error | −0.0248 | −0.0183 |
| u(3) split error | −0.0249 | −0.0030 |
| u(2) per-order AB / BA | 3.909 / 4.017 | 0.399 / 0.449 |
| u(3) per-order AB / BA | 2.325 / 2.252 | 0.159 / 0.149 |

(The impulsive derivation predicted the q = 1 floors at 0.294 and 0.175.)

**Certification test (adopted 2026-09-26; run when the model changes, not routinely)** —
`shape_zero_tests/certify_gates.py`: gate 7 and `q3_gate` at A, A/2, A/4 with the clearing
readout and one readout time per pair. **Certified** iff (1) q3_gate: every intercept within
max(2σ, 0.01°); gate 7: the floor intercept within max(2σ, 0.01°), the split and per-order
intercepts within 1° (the single-carrier error is expected there); (2) linearity: residuals
< 5% (per-order: component-wise); (3) the slopes are reported. **Current result: q = 1
CERTIFIED, q = 3 CERTIFIED** (`certify_gates_output.txt`).

**The routine single-amplitude gate 7:** its floor criterion **currently fails** — the
impulsive precession correction over-predicts the floor by about 1.8×. Until the
slice-resolved derivation exists, the routine gate reports the finite-amplitude floor
**without a pass/fail** (per-order and split criteria unchanged, against the
precession-corrected prediction); the linear claim rests on the certification result above.
[**Superseded the same day at q = 1** by the slice-resolved floor prediction below; q = 3
keeps the no-pass/fail reporting.]

[**2026-09-27: belongs to form (A)** — under the adopted (A′) there is no first-order self-precession (§1a).] **Slice-resolved self-precession (2026-09-26; predictions committed before comparison).**
`shape_zero_tests/slice_precession.py`: the packet is cut into slices, one per launched site
(weight F(x, 0)²; unit node state s). Every slice moves at the carrier group velocity; when it
crosses a link it takes that link's unitary (one factor of `U_segment`), so a slice inside a
segment is partly rotated; at every step each dimer component precesses at its **local**
amplitude, s_j ← exp(−i F_loc |s_j| dt/(2ω + κ)) s_j, F_loc the exact linear free envelope at
the slice's position. Predictions: `slice_precession_predictions.txt` (commit 294fe46);
comparison: `slice_precession_compare.txt` (806ea86). Slopes, degrees per 10⁻³:

| quantity | q = 1 predicted / measured (ratio) | q = 3 predicted / measured (ratio) |
|---|---|---|
| u(2) floor | 0.16005 / 0.16013 (1.000) | 0.0902 / 0.1008 (0.90) |
| u(3) floor | 0.09624 / 0.09642 (0.998) | 0.0405 / 0.0528 (0.77) |
| u(2) per-order AB / BA | 4.298 / 3.908, 4.405 / 4.017 (1.10, 1.10) | 0.487 / 0.399, 0.531 / 0.449 (1.22, 1.18) |
| u(3) per-order AB / BA | 2.505 / 2.325, 2.448 / 2.252 (1.08, 1.09) | 0.111 / 0.159, 0.110 / 0.149 (0.70, 0.73) |
| u(2) split | +0.0261 / −0.0248 (**wrong sign**) | +0.0265 / −0.0183 (**wrong sign**) |
| u(3) split | −0.0150 / −0.0249 (0.60) | −0.0011 / −0.0030 (0.35) |

- **Disclosure.** The q = 1 **u(2) floor** value (0.16005) was **seen during setup** — in the
  check that the precession-off run reproduces `U_segment`'s product and that the time step
  had converged — before the predictions file was written and committed; nothing in the model
  was changed after it. The measured slopes were known when the model was written. The q = 1
  **u(3) floor was not seen** before the commit, and matches equally well (0.998).
- **Matches:** the q = 1 floors (within 0.2%, where the impulsive correction was 1.8× high);
  the q = 3 u(2) floor within 10%.
- **Fails:** the per-order slopes are **~8–10% high at q = 1**; at **q = 3 the model is off
  by 10–30%** (u(2) per-order +20%, u(3) per-order −30%, u(3) floor −23%); the **split slopes
  are wrong** — sign wrong for u(2) at both q, too small (0.60×, 0.35×) for u(3). The split
  is a difference of two per-order shifts ~150× larger, so a 10% per-order error swamps it.
- **Likely causes (not tested):** every slice moves at the single carrier group velocity (the
  packet's own spread of k, and so of v_g, is dropped — a larger effect for the width-3 q = 3
  packet, whose transverse spectrum is broad); the segments' change of the group velocity and
  local amplitude inside a segment (k shifts by ~gλω per link) is ignored; at q = 3 the links
  use the mean transverse term Qt rather than the spectrum the linear predictor averages over.
  Why the slice resolution fixes the floor while the impulsive centre-time treatment does not
  is not isolated.

**Adopted (2026-09-26): the slice model is gate 7's floor prediction at q = 1 only.** [**SUPERSEDED 2026-09-27** with form (A): under (A′) gate 7's floor criterion is floor < 0.01°; `SZ_J_WELL=radial` restores the slice criterion.]
Criterion: **|floor − slice prediction| < 0.01°** at the routine amplitude 10⁻³
(`model.slice_prediction`; the observed agreement is ≤ 0.0002°). Gate 7's split and
per-order criteria are unchanged (< 1° against the impulsive-corrected product). At q = 3
the floors, and the slice model's split and per-order slopes everywhere, are **reported
without a pass/fail**.

---

## 5. What the assembled model predicts

Every number below is emitted by a script in this archive.

**Dispersion asymmetry** (n = 1 sector):

    Δω(k, A) = −2 c β sin(k) · [1 + κ A²]        κ = 0.0799  (PLANE WAVE / 1-D)  ← RETRACTED

**⚠ κ = 0.0799 IS RETRACTED (2026-09-24).** The reference script seeded each
direction with the *other* direction's root: its gyro term has the opposite sign
to the platform scripts, so +k is the upper root there, and "+" was seeded with
the lower. The O(β) velocity mismatch biased the A² coefficient (the same
mechanism `phi_gauge_delta.py` Part 2 documents for v5.2). Seeded with each
direction's own root, the same integrator and estimator give

    κ = −0.0187  (β = 0.05, A = 0.30)      κ = −0.0184 ± 0.00033  (β-sweep, A = 0.30)

— the asymmetry **magnitude shrinks** with amplitude, |Δ/Δ₀| = 0.998339,
0.998316, 0.998390, 0.998316 at β = 0.02, 0.05, 0.10, 0.20. This agrees with
second-order PT (−0.0175, from the +0.0349 βA² term in `phi_gauge_delta.py`) and
was confirmed with separate code, by `joint3_kappa_stiffness.py`, and — a fourth
independent confirmation — by the plane-wave control of `kappa_readout_test.py`
(−0.01869; see κ(w = 2, side) below). **Scripts:** `pinned_asymmetry_reference.py`
(fixed), `model.py` gate 6 (now signed). **Unaffected:** the linear pinned
asymmetry Δω = −2cβ sin k (reproduced to 10⁻⁵ before and after the fix) and the
Lean missions (Prove2Me 2, 3, 4a, 4b), which are linear-order and contain no κ.

*Headline κ = −0.0187 is the value **at A = 0.3**. The small-amplitude coefficient is **−0.0175** —
derived by perturbation theory (−0.01748) and measured (−0.0176 at A = 0.10) — and
a fourth-order term adds about 7% by A = 0.3.* [**CORRECTED 2026-09-25:** the
true fourth-order term adds about **1.5%** at A = 0.3. −0.0187 is the
**plain-cosine-launch** value at A = 0.3; the exact travelling wave gives
**−0.01775** there. About 80% of the growth over −0.0175 is a launch effect —
"κ to fourth order, and the launch", below.]

Trail: `PROVENANCE.md` §6o. The original text follows, kept as the record.

**⚠ κ = 0.0799 IS THE PLANE-WAVE / 1-D VALUE ONLY.** [RETRACTED values — the
κ(w, side) figures in this paragraph were measured with the swapped seeding;
κ(w = 2, side) is re-measured below and is **CLOSED**: only the plane-wave κ is a
real coefficient; a localised beam's box-averaged κ has no box-independent value.] For a transversely
localised beam κ is smaller and depends on the transverse **domain** as well as
the beam width — measured κ(w=2) falls 0.0177 → 0.0019 from side 8 to 32 and
does **not** converge. Readout dilution, fill-fraction scaling and A²
normalisation were each tested and ruled out; the mechanism is unresolved.
**There is no publishable κ(w).** Quote 0.0799 for a plane-wave or 1-D beam;
measure per profile otherwise.

**κ(w = 2, side) re-measured (2026-09-24) — measured and open [now CLOSED, below].** `shape_zero_tests/kappa_readout_test.py` (β = 0.05, A = 0.30, q = 3, transverse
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
with orbit-consistent launches is open (§9). [**Done 2026-09-25** — below.]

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

~~Open (§9): test S2 at w = 3, L = 4 with the third harmonic added to the launch,
and derive why the fourth-order cross terms cancel.~~ [**Superseded 2026-09-25:** the
test was done — S2 fails three of four — and the cross terms do not cancel.] Open
(§9): derive the beam's fourth-order cross kernel, with the measured r values as
the target.

**The PINNING is width-independent at every configuration tested** — that is the
invariance the experiment rests on, and it is unaffected.

- leading term from **linear spectroscopy alone** — c, β, k
- correction **proportional to β**, so the *normalised* drift is β-independent:
  |Δ/Δ₀| = 1.007227, 1.007190, 1.007262, 1.007051 across a tenfold β range
  [RETRACTED values, swapped seeding; corrected 0.998339, 0.998316, 0.998390,
  0.998316 — the collapse itself survives the fix]
- **the collapse is the experiment**: sweep amplitude at two or three couplings,
  the normalised curves must fall on one
- valid A ≲ 0.9; resolution required is ~10⁻⁴ for the pinning, **~10⁻⁵ for the
  A² law**

**Ordering splittings** (n = 2, n = 3): non-commuting axes give a definite
splitting matching independent Bloch-branch theory; commuting axes give zero.

**Script:** `pinned_asymmetry_reference.py`, `phi_gauge_u3_working.py`.

**Gyroscopic sign conventions — seed from each script's own dispersion
(2026-09-24).** The scalar gyro term appears with both signs in this archive:

| convention | gyro term | dispersion | +k root | scripts |
|---|---|---|---|---|
| platform | +cβ(v[n+1] − v[n−1]) | ω² + 2cβ sin k·ω − W² = 0 | **lower** | `phi_gauge_test.py`, `phi_gauge_delta.py`, `phi_gauge_nonlinear.py` (and via it `phi_gauge_closure.py`, `pinned_asymmetry_headline.py`), `phi_gauge_decaymap.py` (via `phi_gauge_delta.py`), `s2_universality.py`, `shape_zero_tests/p1/sim.py` |
| reference | +βc(v[n−1] − v[n+1]) | ω² − 2cβ sin k·ω − W² = 0 | **upper** | `pinned_asymmetry_reference.py`, `shape_zero_tests/joint3_kappa_stiffness.py`, `model.py` (scalar sector), `residual_selection_rule.py` |

The two are the same physics with k → −k, so |Δω| = 2cβ sin k either way. A
travelling-wave seed must take each direction's velocity from the dispersion
relation of **that script's** convention — e.g. `w_lin(direction·K, β)` in the
platform scripts — **never from a fixed "+k upper / −k lower" rule**, which is
right for one convention and is the §6o swap in the other. Both seeding errors
behind §6o were of this kind: `pinned_asymmetry_reference.py` swapped the roots;
`phi_gauge_nonlinear.py` used the β = 0 frequency for both. Check: the
counter-propagating admixture in the seeded mode should sit at the finite-record
floor (1.5×10⁻³ at A = 0.001, β = 0.05, T = 300 in `phi_gauge_nonlinear.py`);
the β = 0 seed leaves 1.25×10⁻² and the other direction's root 2.4×10⁻². The matrix-gauge scripts
(`phi_gauge_chiral.py`, `phi_gauge_u3*.py`) use the link matrices W and are not
covered by this table.

---

## 5b. JOINT observables — EM-like sector × base sector

**Four channels attempted; three stand, one withdrawn.** Numbering is fixed here
and used throughout:

| # | channel | status |
|---|---|---|
| **1** | holonomy × uniform stiffness | **passed** |
| **2** | pin null × uniform stiffness | **passed, derived** |
| **3** | κ × uniform stiffness | **passed** |
| **4** | pin × stiffness **gradient** | **WITHDRAWN as a law** (§5b.4) |

### 5b.1 Joint #1 — gauge clock × base potential

**What it is.** The gauge rotation through a segment depends on the branch
wavenumbers, which depend on ω, which is set by the **on-site well stiffness** —
a base-sector quantity. So changing the base changes the gauge holonomy. The
gauge sector is the clock; the base sector modulates it.

**Inputs fixed openly:** stiffness scale, g = 0.12, segment geometry, packet.
**No new fitted constant** — the prediction comes from `k_branch`/`U_segment`
as already written.

| | baseline | stiffness +10% | Δ |
|---|---|---|---|
| **measured** | 148.71° | 140.74° | **−7.96°** |
| **predicted** (`U_segment`) | 137.13° | 130.79° | **−6.34°** |
| sim − pred, absolute | +11.6° | +10.0° | — |

**The differential is the claim: −6.34° predicted against −7.96° measured**,
sign correct and ~20% residual on the shift. The **absolute** ~10° offset is the
known single-segment protocol floor and cancels in the difference.

**The sign is the non-trivial part.** Higher stiffness gives a *longer* dwell
(24.88 → 25.52 sites/v_g), so the naive reading predicts *more* rotation.
Measured is **less**. The ω-dependence inside `k_branch` outweighs the dwell
term — and the code already encoded that before the measurement was made.

**What this is not.** Not gravity: no field equation, no source, no G. It is an
index-of-refraction effect — the structural analogue of a clock rate varying
with local potential. What makes it worth having is that it is **checkable and
coupled**: neither sector alone produces the number.

**Status of the programme this marks.** Structure derived; inputs supplied
openly; a coupled observable predicted from structure and measured. That is
calibration-and-joint-prediction, which is where a physical theory normally
lives — not a failure to derive constants.

### 5b.2 Joint #2 — the pin null, and Joint #3 — κ

*Same stiffness scan at two amplitudes: A = 0.02 isolates the pin (#2), A = 0.30
the κ correction (#3). #2 is the only joint result with a derivation behind it
rather than a measurement alone.*

**Independent of the first**: different gauge sector (scalar U(1), not su(2)
segments), different readout (frequency asymmetry, not Bloch angle), same base
knob.

**Prediction, exact and parameter-free.** ω± = (∓B + √(B² + 4ω₀²))/2 with
B = 2cβ sin k. Stiffness enters **only** through ω₀², identically in both
branches, so **Δω = −B with no stiffness dependence.** Both frequencies move;
their difference does not.

| A | stiffness 0.90 / 1.00 / 1.10 | Δ from baseline |
|---|---|---|
| **0.02** (linear) | 1.000038 / 1.000033 / 1.000026 | **−1.2×10⁻⁵ — NULL** |
| **0.30** (nonlinear) | ~~1.008633 / 1.007192 / 1.006090~~ RETRACTED (swapped seeding) | ~~−2.5×10⁻³~~ |
| **0.02** (linear), corrected seeding | 0.999992 / 0.999993 / 0.999994 | **+2×10⁻⁶ — NULL** |
| **0.30** (nonlinear), corrected seeding | 0.998072 / 0.998316 / 0.998513 | **+4.4×10⁻⁴ — SIGNAL** |

*Corrected rows: `shape_zero_tests/joint3_kappa_stiffness.py` (stiffness factor f
multiplies the linear on-site stiffness √5; each direction seeded at its own root;
DOP853, weighted phase regression). At f = 1.00 its A = 0.30 ratio equals the fixed
`pinned_asymmetry_reference.py` β-sweep value to six digits.*

**Liveness check passes:** the branch frequencies move by **+0.109** across the
range, so the knob is connected and the null is not vacuous.

**The linear pin is protected** to 1.2×10⁻⁵ across a 20% stiffness range —
exactly as the algebra requires.

**κ is not.** Converting: **κ = 0.0959, 0.0799, 0.0677** at stiffness 0.90, 1.00,
1.10 — a **35% swing**, monotone, far outside noise. [**RETRACTED** — swapped
seeding, §5.]

**Joint #3, re-measured with correct seeding (2026-09-24):** **κ = −0.0214,
−0.0187, −0.0165** at stiffness 0.90, 1.00, 1.10 — a **26% spread**, monotone
(|κ| falls as stiffness rises, as the retracted values did), with the linear
ratio at 0.99999 throughout. Every value and the sign differ from the retracted
ones; **the qualitative result stands: the linear pin is protected against
stiffness, κ is not.** Script: `shape_zero_tests/joint3_kappa_stiffness.py`
(about a minute).

### 5b.3 The pin/κ split is structural, not merely geometric

| quantity | vs transverse geometry | vs base stiffness |
|---|---|---|
| **pinning** Δω = −2cβ sin k | **protected** | **protected** |
| **κ**, the A² coefficient | varies — w = 2: box-dependent, → 0 as the box grows (**CLOSED**, §5); w = 3 re-measured and **CLOSED** (width scan, §5) — the old w = 3 value and geometry table *superseded* | **varies, 26% over ±10%** (−0.0214 / −0.0187 / −0.0165) — ~~~35%, 0.0959 / 0.0799 / 0.0677~~ retracted |

*κ vs stiffness re-measured with correct seeding (`joint3_kappa_stiffness.py`);
the qualitative split stands. κ vs transverse geometry: w = 2 re-measured with
own-branch seeding and **CLOSED** (§5) — static fixed dilution, F = 2 − s, κ → 0 as
the box grows, no box-independent localised κ; the w = 3 value and the geometry
table were measured with the swapped seeding and remain unverified [since
SUPERSEDED by the width scan, §5: w = 3 CLOSED, the mechanism general across
widths 1.5–4].
The pinning rows are unaffected.*

Two independent knobs, same split. **The pinning carries the falsifiable content
of the U(1) sector; κ is a contingent coefficient** that must always be quoted
with its profile *and* its stiffness. [And, for a localised beam, its box: only the
plane-wave κ is a real coefficient — §5, κ(w = 2, side) CLOSED.]

### 5b.4 Joint #4 — WITHDRAWN as a law, retained as an observation

A **stiffness gradient** appeared to couple to the pin as Δ ∝ (∇s)² with
C = −1337 at 2% scatter over a linear ramp. **That law does not generalise and
is withdrawn.**

**The adiabatic contribution is provably zero.** Linearising,
ω² − 2βcω sin k − ω₀²(s) = 0 with ω₀²(s) = s√5 + 2c(1−cos k), so
ω(±k) = ±βc sin k + √(β²c²sin²k + ω₀²) and **Δω = 2βc sin k, independent of s.**
This holds **locally**, at every x — s enters only through ω₀², common to both
branches. **WKB therefore predicts zero pin shift for any profile.**

**And the measured effect contradicts the quadratic law.** For Gaussian bumps of
fixed amplitude and growing width, **max\|∇s\| falls monotonically
(1.4×10⁻² → 9.5×10⁻⁴) while the shift RISES** (−4.6×10⁻⁵ → −3.6×10⁻⁴), peaking
near σ ≈ 16 on N = 128 and falling by σ = 32. A law quadratic in the gradient
requires the shift to fall with the gradient. It does the opposite.

**Why every local-functional guess failed.** ⟨g²⟩ over the chain, Σg²/N², and
⟨\|g\|⟩² were each tested against four source rows; spreads 57%, 57%, 28%, none
constant. There is no local functional of ∇s because **the effect is not
governed by ∇s** — the σ-peak is resonance-like, consistent with non-adiabatic
mode mixing at a characteristic scale.

**What survives:** a non-uniform stiffness *does* perturb the pin, and the
adiabatic contribution is *proved* zero, so the mechanism is non-adiabatic mode
structure — **not a gravitational-redshift analogue.** It becomes a law only when
a mode-mixing calculation predicts the σ-peak.

### 5b.6 Joint #5 — a DERIVED law, source strength in, pin shift out

**δ(Δω) = −¼ · β · s² · S²**

The only pure number is **¼**, and it is derived, not fitted.

**Measured** (ε-continuation of the ±k eigenvalues — the one estimator that
survives, see §5b.4): C = −0.2507·β·s², constant to **0.3%** across a 2× range in
β and a 16× range in s². Quadratic in S to 0.1% for S ≤ 0.02, with a resolvable
S⁴ correction above.

**Derived:** the block kernel's IR limit is **K(p→0) = −β·s²/2** — verified to
ratio 1.0006 across the same parameter range. The fold over a unit-rms localised
profile gives δ = ½·K·S², since Parseval fixes Σ|η̂_p|² = rms² and the ½ is the
±p double count. Hence **C = −β·s²/4**.

| factor | origin |
|---|---|
| **β** | the pin's own antisymmetry — at β = 0 the dispersion is even in q and the shift vanishes identically |
| **s²** | the perturbation enters squared at second order |
| **¼** | ½ (kernel IR limit) × ½ (±p fold) |

**Shape-independence is explained by the same derivation.** The fold needs only
Σ|η̂_p|² and K is flat in the IR, so any localised mean-zero profile with the same
rms gives the same answer:

| shape | C |
|---|---|
| Gaussian σ = 8 | −0.06268 |
| Gaussian σ = 16 | −0.06256 |
| sech² w = 8 | −0.06277 |
| **two separated bumps** | −0.06284 |
| *linear ramp (different class)* | *−0.02807* |

Four profiles — different widths, different tails, **disconnected support** —
agree to **0.4%**. The ramp differs because it is discontinuous on the ring and
its spectrum reaches p where K is no longer flat.

**This retroactively explains the withdrawn ∇s law** (§5b.4): the ramp used to
calibrate it and the Gaussians it was applied to are in **different classes**.
The 8–11× miss and its tracking of spatial extent were class mismatch, not a
failed quadratic.

**⚠ −1/16 was a coincidence.** C = −0.0627 sits 0.3% from −1/16, and a parameter
scan was run *before* writing that up: C moves ∝ β and ∝ s², so the agreement was
an artifact of the default values. **−¼ survives the test −1/16 failed.**

**Still not Einstein:** no field equation, no stress-energy, no derived G. S is
posited. What is new is that the *response* to it is derived.

### 5b.6a Joint #5 is q = 1 ONLY — and the observable, not the geometry, is why

**C_q(N) fails to converge for every q ≥ 2, identically:**

| q | sides | C values | spread |
|---|---|---|---|
| **1** | 48, 64 | −0.06343, −0.06303 | **0.6%** |
| 2 | 10, 12 | −0.29050, +2.93361 | **244%** |
| 3 | 6, 8 | +1.92846, −0.18799 | **243%** |

q = 2 and q = 3 fail by the *same* amount and both flip sign. So this is **not**
about three dimensions being hard — **the observable only exists in one
dimension.** A single continued Bloch label is a stable quantity as N → ∞ at
q = 1 and at no higher q.

**At q = 3 specifically**, with every point resolved (shift ≪ gap) and
S-extrapolated at matched box fraction: C₃ = **−0.188, +1.458, −1.429** at sides
8, 12, 16. Each is well-defined *per box* — S-convergence is tight — and the
sequence does not approach a limit.

**The IR/dense split does not rescue it.** Partitioning the second-order sum at
\|p\| ≤ 2π/8 (the side-8 shell, rule fixed before looking): C_IR = **−0.0253**
at side 12 and **−0.0365** at side 16 — a 44% move, neither near the side-8
−0.188. C_IR + C_dense reproduces C_full to ~1%, so the additivity is sound and
the conclusion is not a method artifact. **Even the coarse sector is not a
constant**, and it carries only ~2% of the total: the result lives in the dense
modes.

**⚠ TWO MECHANISMS PROPOSED AND BOTH RETRACTED.**

*Degeneracy:* claimed the branch sits in a multiplet. **Wrong** — dense
diagnosis gives **multiplicity 1**, with clean k-content (2,0,0) at side 8 and
(3,0,0) at side 12. The "2 eigenvalues within 1e-9" was a duplicate listing.

*Collapsing gap:* claimed the probe gap falls as ~1/N in 3D. **Wrong** — those
values (5.8×10⁻⁴, 1.2×10⁻⁴) came from `eigs` near a shift returning near-duplicates.
**Dense spectra give O(10⁻²) at q = 3, not falling**, and comparable to q = 1:

| q | gaps across sides |
|---|---|
| 1 | 8.2×10⁻², 6.4×10⁻³, 6.4×10⁻³ |
| 2 | 3.8×10⁻², 6.9×10⁻³, 5.3×10⁻³ |
| 3 | 1.4×10⁻¹, 3.8×10⁻², 5.9×10⁻² |

**So C_q(N) not converging for q ≥ 2 is a measured fact without a named
mechanism.** [**SUPERSEDED 2026-09-27:** mechanism named, limit shown not to exist — below.] The label is isolated and the coefficient still refuses a limit —
isolation was never sufficient for a universal number, only for a well-defined
per-box one. A plausible unproven account: the second-order sum runs over *many*
modes, and as the box changes the discrete **k**-grid under a fixed blob fraction
moves, sampling different parts of a 3-D kernel that is not IR-flat. Sign flips
with N look like that. No collapsing neighbour required. [**Superseded 2026-09-27 — see below.**]

**MECHANISM NAMED, LIMIT SHOWN NOT TO EXIST (2026-09-27).** (Predictions committed before the
re-measurement, 23e4206; results 191ae32; `shape_zero_tests/joint5_cq.py` — ε-continuation on the
Hermitian-definite pencil — `joint5_kernel.py`, `joint5_mechanism.py`, `joint5_predictions.txt`,
`joint5_sweep_output.txt`.) **The non-convergence at q ≥ 2 is real and static**: every box from side 8
to 32 at q = 2 and q = 3 equals the **exact second-order kernel summed over its own k-grid**,

  C = s² Σ_{p≠k} |η̂(p − k)|² / [d_p(ω_k) d′_k(ω_k)] − (same at −k),
  d_p(ω) = s + 2c Σ_a(1 − cos p_a) + 2βcω sin p₀ − ω²,

within the error bar (the larger of the fit's standard error and the difference between two fits).

| L | C₂ measured | C₂ kernel | C₃ measured | C₃ kernel |
|---|---|---|---|---|
| 8 | −0.03972 ± 0.00005 | −0.03972 | −0.18840 ± 0.00001 | −0.18844 |
| 12 | +1.91737 ± 0.00058 | +1.91691 | +1.45807 ± 0.0034 | +1.45772 |
| 16 | −0.07367 ± 0.00014 | −0.07366 | −1.42713 ± 0.0083 | −1.42980 |
| 20 | −0.05473 ± 0.00010 | −0.05471 | −0.07131 ± 0.00004 | −0.07133 |
| 24 | −0.05303 ± 0.00011 | −0.05300 | −0.14692 ± 0.00024 | −0.14693 |
| 28 | −0.29769 ± 0.00029 | −0.29773 | −0.25613 ± 0.00071 | −0.25632 |
| 32 | −0.04966 ± 0.00011 | −0.04965 | −0.08961 ± 0.00014 | −0.08963 |

11 of the 12 successive steps depart by > 10% and 11–3364× the combined error bar (the exception:
q = 2, 20 → 24, 3%); the kernel keeps jumping beyond (q = 3: −0.42 at 40, −0.04 at 48).

**The mechanism.** The kernel grows as **1/p⊥²** transverse to the probe while staying flat along
it (pair sum at q = 3: −12, −49, −194, −777 as \|p⊥\| halves; −0.0128 longitudinally at every \|p\|).
So C is a **small remainder of large, nearly cancelling first-transverse-neighbour terms** — the
probe's neighbours (k, ±1, 0, …), denominator ≈ c(2π/L)², growing roughly as L² and cancelling
between +k and −k — **plus sporadic near-resonances** (e.g. q = 2, side 12: p = (2, −2), d = −0.028).
**q = 1 converges because it has no transverse directions**: its kernel is flat at small p, IR limit
−βs²/2. **So the second-order coefficient has no infinite-volume limit at q ≥ 2.** The plausible
account above ("a 3-D kernel that is not IR-flat") is confirmed and made specific.

**Validation against the records** (the original protocol recovered: K(x) = √5(1 + S η(x)), η a
mean-zero unit-rms Gaussian, **σ = L/8**, probe k = 2π(L/4)/L, β = 0.05, c = 1): q = 1, N = 128,
σ = 8 / 16: −0.06266 / −0.06255 (recorded −0.06268 / −0.06256); q = 1 sides 48 / 64 at σ = L/16:
−0.06366 / −0.06314 (recorded −0.06343 / −0.06303); **q = 3 sides 8 / 12 / 16: −0.18840 / +1.45807 /
−1.42713 (recorded −0.188 / +1.458 / −1.429)**, IR shares −0.0254 / −0.0369 (recorded −0.0253 /
−0.0365); q = 3 side 6 with m = 1: +1.937 (recorded +1.928). The recorded values were the S → 0
second-order coefficient on σ = L/8 boxes.

**Instrument corrections:** (1) δ(Δω) has a real **S³ term** (the blob is not symmetric under
η → −η); an S² + S⁴ fit biased C by 3–7%, and the fit is now C S² + E S³ + D S⁴. (2) The probe lives in
the sector even under transverse reflections and axis swaps; restricting to it is exact (reproduces
side 16 to 10⁻⁵) and cut memory ~8× — the full q = 3 side-24 factorisation had exceeded the container.

**Misses:** the first table's **q = 2 values at sides 10 and 12 (−0.2905, +2.9336) are not
reproduced** — no (m, σ) tried gives both; their protocol was unrecorded. The committed S-range rule
(admixture ≤ 0.05) left S⁴ shares above 5% at q = 3 sides 20–32 and q = 2 side 28; **a re-measure at
S_max/4 was added after side 20 missed**, and both values are in the output. **The q = 2 shape
prediction missed**: C₂ holds near −0.05 from 20 to 24 and then jumps to −0.30 at 28.

**Further findings.** The records' q ≥ 2 values used σ = L/8, so the blob's spectral width and the
grid spacing both scale as 1/L — the grid samples the singular transverse shell at L-dependent
positions. And at large boxes the **fixed-S response becomes non-perturbative**: the admixture at
S = 0.02 reaches 1.7 at q = 2, side 64, so at finite source strength the second-order law itself fails
there.

**Open:** the correct infinite-volume observable for a localised stiffness bump at q ≥ 2.
[**Superseded 2026-09-27 — answered below; open now: q = 3 rate convergence to be confirmed.**]

**THE INFINITE-VOLUME OBSERVABLE IS THE SCATTERING RATE (2026-09-27).** (Hypothesis and predictions
committed first, 61dbc5d; results a6af660; `shape_zero_tests/joint5_rate.py`, `joint5_rate_output.txt`,
`joint5_rate_predictions.txt`.) **Setup change:** the recorded protocol grows the bump with the box
(σ = L/8, unit rms over the box), so it has no fixed infinite-volume system; here the bump is **fixed**
(σ = 2, peak 1), K(x) = s(1 + S η), ⟨p|V|k⟩ = sS Φ(p − k)/V with Φ the bump's exact lattice transform.
With d_p → d_p(ω + i0) the same second-order sum splits into a principal part (the shift) and an
energy-shell part, the **golden-rule decay rate**
Γ(k) = (π s²S²/V²) Σ_p |Φ(p − k)|² δ(d_p(ω_k)) / |d′_k|, whose infinite-volume form is the shell integral
V·Γ/S² = π s² / ((2π)^q |d′_k|) ∫ |Φ(p − k)|² δ(d_p(ω_k)) d^q p.

| | continuum V·Γ/S² (+k / −k) | box sums (+k, ε → 0) | status |
|---|---|---|---|
| q = 2 | 26.04 / 26.30 | 27.3 (64), 27.8 (128), **25.87 (256), 25.86 (512)** | **converged within 0.7%** |
| q = 3 | 87.2 / 88.7 | 59.6 (32), 76.2 (48), 82.3 (64), **84.9 (96)** | **approaching, −2.6% at side 96** |
| q = 1 | ≈ 0 | — | a smooth bump does not reflect; forward scattering is the probe itself |

- **For a fixed bump the frequency shift has no box-size-independent limit, even broadened.** The raw ±k
  shift difference (V·δω/S²) swings −1.7, +5.5, +18.9, −10.3, −3.5 over q = 2 sides 32–512 and −58, −47,
  −46, +80, +4 over q = 3 sides 16–96; near-shell modes enter it as 1/d_p. **The broadened shift** (Re of
  the sum with d → d + iε) was **added after the raw shift failed**: it settles with box size at fixed ε
  at q = 2 (−0.618 at 256 and 512) but moves as ε → 0 (−0.32 → −0.62), and is still scattered at q = 3.
- **The golden-rule rate does have the limit**, and **it carries the pin's nonreciprocity**:
  Γ(+k) − Γ(−k) = −0.258 (≈ −1% of Γ) at q = 2, matched by the side-512 box sums; about −1.55 (−1.8%) at
  q = 3, where the box sums (−0.85 at side 96) have not yet settled.
- **Predictions:** R1 (both shift and rate ∝ 1/V; V·Γ is the box-independent quantity) held; R2 (V·Γ
  converges to the continuum integral) held but **more slowly than predicted** (side 256, not 64, at
  q = 2; about 96, not 32, at q = 3); R3 (nonreciprocity O(β)) held; **R4 (the fixed-bump shift also
  converges) missed**, meeting its own committed failure condition.
- **Two bugs found and fixed** before these numbers: the q = 1 continuum multiplied by a spurious
  transverse factor and counted the forward root (the probe itself) as a scattered state; the box sums
  included the probe's own term. At q = 1 a broadened box sum is not a valid rate estimator (it picks up
  the forward modes next to the probe).

**Open:** q = 3 rate convergence to be confirmed. [**CLOSED 2026-09-27 — below.**]

**q = 3 RATE CONVERGENCE CONFIRMED; ν NOT UNIVERSAL (2026-09-27).** (Predictions committed first,
db25603; results 07d12cd; `shape_zero_tests/joint5_rate2.py`, `joint5_rate2_A.txt`, `joint5_rate2_A2.txt`,
`joint5_rate2_B.txt`.) The q = 3 box rates meet the continuum shell integral **within 0.16% at side 256**
(+k 87.06, −k 88.89 against 87.198, 88.750; within 0.8% at side 192), and the continuum is **stable to
five digits** across transverse grids 600²–2000². **Γ(+k) − Γ(−k) = −1.552, ν = −1.76%**, set by the
continuum integral. **Miss (Q2):** the committed estimator — linear extrapolation of the broadening to
zero from its two smallest values — gives −1.84 at side 256, and at smaller broadening the box sums turn
grainy (−2.90, −0.37, −2.21 at sides 256, 320, 384); a fixed-broadening average (0.0125) gives −1.52 ± 0.1,
**an estimator chosen after the miss**. **ν is not universal:** it falls roughly as 1/σ² (Gaussian σ = 1 → 6:
−3.15% → −0.14% at q = 2, −4.63% → −0.27% at q = 3) and depends on shape at equal rms width (sech² vs
Gaussian 9–11%; two bumps vary with their separation). **Only the wide-bump limit ν → 0 at k = π/2 is
universal**: there |∂_p d| = 2c and |d′_k| are identical for ±k, and the nonreciprocity enters only through
the shell's O(β) curvature, weighted by the bump's shape. [**CORRECTED 2026-09-28** (predictions committed first, d47f9a1; `shape_zero_tests/joint5_rate3.py`, `joint5_rate3_h1.txt`, `joint5_rate3_h2.txt`): the limit is **not an independent universal relation — it is kinematic.** A wide bump's rate is a dwell-time law, Γ(±k) ∝ 1/\|v_g(±k)\|, so the limit is ν∞ = 2(\|v₋\| − \|v₊\|)/(\|v₊\| + \|v₋\|) with \|v₊\| − \|v₋\| = dΔω/dk = 2βc cos k — confirmed at k = π/4, π/3, 2π/3 within 2×10⁻⁵. It vanishes at π/2 because Δω = 2βc sin k is stationary there: **the stationary point of row 1's sin k shape.** The continuum drift alone would give ν∞ = −2V/v_g ≠ 0 (§1c). The leading correction is lim ν σ² = **−βΩ(q − 1)J**, Ω = √(β²c² + K + 2c), J = σ²∫η′²/∫η² of the transverse profile (Gaussian ½, sech² π²/15) — matched within 0.17% for Gaussian, sech² and two-bump at q = 2 and 3 — and it is **not universal**: 31.5% spread across shapes at equal rms width against the pre-registered 2%. The nonreciprocity at that order enters through the Jacobian on the displaced shell.] Census of the model's universal relations:
`UNIVERSAL_RELATIONS.md`.

**On (1,3):** the spectral behaviour singles out q = 1 and says **nothing about
how many** spatial dimensions follow — q = 2 and q = 3 fail identically. It is a
kinematic analogy, not a second route to the signature, which is derived
elsewhere from well-posedness (§2b of the ledger) and three intersecting
requirements.

### 5b.7 Residual sector — base-stable on q = 3

[**SUPERSEDED 2026-09-26** for the model: C_r = 0 is adopted (§4b.1); the table describes the coded coupling, and its ratios had no reproducing script. "Colour stays on n = 3 / u(3)" stands.]

| check | status |
|---|---|
| C_r = 0 inert | **pass** — both q = 3 sizes and q = 1 |
| B ∝ C_r² | **pass** — ratios 3.88, 3.83, 3.85 for 2× C_r [2026-09-26: **no saved script or output reproduces these ratios or f_res ∝ C_r**; at T = 20 the current runs give B(0.20)/B(0.05) = 1.6–1.9 at κ = 0 (`kappa_cr_gate_output.txt`)] |
| drift | **pass** — ~10⁻⁷ throughout |
| **working range** | **C_r ≲ 0.05** |
| side dependence | ~20% on \|B\| — flagged |

Above C_r ≈ 0.1 the response turns over. That is the **fixed-T phase sampling**
of the residual oscillation (f_res ∝ C_r, §4b.1), not saturation and not a
failure.

**Do not quote a universal \|B\|** — the ~20% box dependence is the same class of
issue that made κ unquotable. **Colour stays on n = 3 / u(3), not on the
residual.**

### 5b.5 Standing summary — EM-like × base

| perturbation | pin | κ | holonomy |
|---|---|---|---|
| transverse geometry | **protected** | varies | — |
| **uniform** base stiffness | **protected**, null 1.2×10⁻⁵, derived | **varies 26%** (~~~35%~~ retracted, §5b.2) | **moves, sign predicted** |
| **non-uniform** base stiffness | perturbed by **non-adiabatic** mode physics; adiabatic shift proved zero | — | — |

**Joints #1, #2 and #3 carry.** #4 is an observation without a law.

**Open:** the ~20% shift residual on joint #1 (readout timing, Qt, ramp
weighting), and a mode-mixing calculation for the σ-peak if #4 is to be
recovered.

**Target for that calculation, now measured and box-independent:** the kernel
must peak at **σ\* = 2λ = 4π/k** — verified σ\* = 8 at both N = 64 and N = 128
(so not finite-size), doubling to 16 when k halves, with σ\*·k = 4π in all three
runs. It must also reproduce the **sign change**: at k = π/4 the shifts are ~30×
larger and flip sign. Predict those before fitting the scan.

## 6. Harness — mandatory

    from harness import calibrate_all, freq_phase, rank_abs
    calibrate_all()      # locks anything that fails

`harness.py` refuses to report from an uncalibrated routine. It currently
**locks `freq_fft`** at 0.4985 relative error against the exact Duffing shift,
while `freq_phase` passes at 0.0028.

**Non-negotiable, because:** a factor-of-ten error and a factor-of-2.6 error both
reached a document intended for a lab, and neither was caught internally.
Convergence in timestep tests the integrator, **not** the instrument reading it.

Also required: **absolute** floors on rank tests, a control that **can fail**,
and more than one sample before a system is characterised.

---

## 6b. The assembled model — `04_scripts/session/model.py`

The spec is implemented. **One force law parameterised by node size**, replacing
three scripts with three node types. Run it:

    cd 04_scripts/session && python3 model.py

| gate | measured |
|---|---|
| 1 harness calibrated | freq_phase pass, **freq_fft LOCKED**, rank_abs pass |
| 2 free propagation | energy drift **2.0×10⁻⁷** |
| 3 complex structure selected | chirality purity **0.9834** |
| 4 passivity ⟹ u(n), dim n² | **1, 4, 9, 16, 25** |
| 5 n=1 asymmetry, measured | **0.100003** vs −2cβ sin k = 0.100000 |
| 6 κ and the β-collapse | **κ = 0.0798 ± 0.00089** across a tenfold β range — RETRACTED (swapped seeding, §5); corrected −0.0184 ± 0.00033 |
| 7 u(2) ordering | sim-vs-pred **0.285°, 0.165°**; splitting 101.12 measured, 100.80 predicted |
| 7 u(3) ordering | sim-vs-pred **0.615°, 0.566°**; splitting **65.1166** measured, **64.9712** predicted [**LABEL CORRECTED 2026-09-25:** these numbers are the **platform benchmark** `04_scripts/platform/phi_gauge_u3_working.py` (κ = 0.5, N = 200, segments 60/80, equal strengths 0.15), which reproduces them exactly (`shape_zero_tests/phi_gauge_u3_working_output.txt`: 0.6147°, 0.5658°, 65.1166°, 64.9712°) — **not `model.py`'s gate 7**, whose u(3) line at κ = 0.5 was split 117.92° measured, 118.29° predicted, per-order 0.44° / 0.29° (`shape_zero_tests/jcompat_gates_k0.5.txt`)] [**CORRECTED 2026-11-12:** read at t = 180, before the packet had cleared the second segment; at t = 300 the script gives splitting **65.11°** (65.1124°) against 64.9712° predicted, Abelian control **0.0001°**, independent of the inter-segment gap (PROVENANCE §6z); sim-vs-pred 0.5996° / 0.5996°] |
| 8 Abelian control | **0.0169°** where theory says 0 [**2026-11-12:** at the platform script's corrected readout (t = 300) this run-vs-run value is 0.0002° and the corrected control 0.0001° (PROVENANCE §6z)] [**LABEL CORRECTED 2026-09-25:** 0.0169° is the **platform script's** Abelian control (`04_scripts/platform/phi_gauge_u3_working.py`, "run-vs-run splitting", u(3), κ = 0.5), not `model.py`'s gate 8, which read **0.0164°** at κ = 0.5 with the carrier launch (`shape_zero_tests/jcompat_gates_k0.5.txt`). With the per-mode launch now in gate 8, `model.py` reads 0.0169° at κ = 0.5 — equal to the platform's by coincidence — and 0.0498° at κ\*] |
| residual sector | present, C_r = 0 by default, inert to 4.5×10⁻¹⁹ |

[The gate values above are at κ = 0.5 — superseded by the change of operating point (2026-09-25), not retracted. At κ\* (`model.py`
KAPPA since 2026-09-25) all eleven gates pass: purity 0.9818; gate 7 u(2) 98.74 / 98.26,
u(3) 106.86 / 107.15; gate 8 0.0487° (`shape_zero_tests/model_gates_kstar.txt`; full
table in §3, "ADOPTED"). The u(3) row's 65.1166 / 64.9712 does not match the current
`model.py` even at κ = 0.5 (117.92 / 118.29) — a pre-existing mismatch, §9.]
[Resolved 2026-09-25: the u(3) row is the platform benchmark, mislabelled — see the
row.] [After the per-mode launch (2026-09-25), `model.py` at κ\*: purity 0.9871; gate 7
u(2) 98.69 / 98.26, u(3) 106.98 / 107.15; gate 8 0.0498° (`shape_zero_tests/
model_gates_kstar_v2.txt`). The gate 8 row is also the platform's value — see the row.]
[**2026-09-26 — radial node form (§1a) and gate 7's clearing readout:** the κ\* values
just above are **superseded by the change of node form and readout**, not retracted
(they are reproduced exactly by `SZ_J_WELL=elementwise SZ_GATE7_READOUT=fixed`). Now
(`shape_zero_tests/model_gates_radialA.txt`): purity **0.9872**; gate 7 u(2) split
**98.50** vs predicted **98.28**, per-order **0.16 / 0.36°**, floor **0.160°** vs predicted
**0.294°** — **FAIL** on the floor criterion; u(3) **107.11** vs **107.13**, per-order
**0.41 / 0.29°**, floor **0.096°** vs **0.175°** — **FAIL** on the floor; gate 8 **0.1603°**
(PASS, < 3°); gate 11 B at C_r = 0: 3.1×10⁻¹⁸, 2.6×10⁻¹⁸. All other gates unchanged
and passing. See §4d, "Gate 7 under the radial well".]
[**2026-09-26 — routine gate 7 reports its floor without a pass/fail** (§4d, "Amplitude
scaling"): the floor criterion is removed until the slice-resolved derivation exists; the
linear claim is certified by `shape_zero_tests/certify_gates.py`. Now
(`shape_zero_tests/model_gates_radialA_v2.txt`, values unchanged): gate 7 u(2) and u(3)
**PASS** on split and per-order, floors **0.160°** and **0.096°** reported (impulsive
prediction 0.294 / 0.175); gate 8 0.1603° PASS; all gates pass.]
[**2026-09-26 — gate 7's floor against the slice-resolved prediction at q = 1** (§4d,
"Slice-resolved self-precession"; criterion |floor − slice| < 0.01°). Now
(`shape_zero_tests/model_gates_radialA_v3.txt`): u(2) floor **0.1603°** vs slice **0.1601°**,
u(3) **0.0965°** vs **0.0962°** — **PASS** (split and per-order unchanged: 98.50 vs 98.28,
0.16 / 0.36°; 107.11 vs 107.13, 0.41 / 0.29°); gate 8 0.1603° (slice 0.1601); all gates pass.]
[**2026-09-26 — C_r = 0 adopted (§4b.1):** gate 11 now tests the inert half only, "residual (C_r = 0 adopted): inert at q=1 and q=3" (`shape_zero_tests/model_gates_residual_off.txt`); its active-half values (B = 3.25×10⁻³ and 1.29×10⁻² at C_r = 0.05) are superseded and reproduce with `SZ_RESIDUAL=coded` (`model_gates_residual_coded_repro.txt`). Gates 1–10 unchanged.]
[**2026-09-27 — node form (A′) adopted (§1a):** all gates pass (`shape_zero_tests/model_gates_nodewell_adopted.txt`). Changed: gate 7 u(2) split **98.51** vs predicted **98.26** (was 98.50 vs 98.28), per-order **0.13 / 0.28°** (was 0.16 / 0.36), floor **0.0001°** vs 0 (was 0.1603 vs slice 0.1601); u(3) **107.16** vs **107.15** (was 107.11 vs 107.13), per-order **0.40 / 0.27°** (was 0.41 / 0.29), floor **0.0002°** (was 0.0965); gate 8 **0.0001°** (was 0.1603); gate 11 B **2.6×10⁻¹⁸ / −6.3×10⁻¹⁹** (was 3.1×10⁻¹⁸ / 2.6×10⁻¹⁸). Gates 1–6, 9, 10 unchanged. Form (A)'s values reproduce with `SZ_J_WELL=radial`.]

**One script now reproduces every verified result the programme has** — u(1),
u(2), u(3), the pinned asymmetry, κ, the β-collapse, both ordering splittings and
the control. `U_segment` is generic in node size: spectral projectors, one per
eigenvalue, with the u(2) two-eigenvalue case falling out as the degenerate
instance of su(3)'s three.

**Gates run in order and stop at the first failure**, because a later gate means
nothing if an earlier one is broken.

`force()` is a single function. [**2026-09-26: done** — the residual term is implemented,
`model.py` `force()`, `f + C_r·einsum(E, g, v)` (velocity form, §4b.1); gate 11 tests it.]
The residual term (§4b) would be **one more line
in it** — even in direction, respecting V = −2 log(1 − 4B), vanishing at B = 0.
That is now a concrete edit rather than an open design question.

## 7. Build order

| step | do | done when |
|---|---|---|
| 1 | import `harness`, call `calibrate_all()` | locked routines refuse |
| 2 | ring of N nodes, φ-well, elastic coupling | free packet propagates, drift < 10⁻⁶ |
| 3 | gyroscopic κ𝕁 | complex structure selected; chirality purity ~0.98 |
| 4 | n = 1 velocity coupling | Δω = −2cβ sin k reproduced |
| 5 | nonlinear regime | κ = 0.0799 reproduced, β-collapse holds — κ RETRACTED (§5); gate now reports −0.0184, collapse still holds |
| 6 | n = 2 nodes, Pauli W | ordering 59.86° vs 59.84° |
| 7 | n = 3 nodes, Gell-Mann W | ordering 65.12° vs 64.97°, control ~0 [2026-11-12: 65.11° vs 64.97° at t = 300] |
| 8 | segments at ≤ 20-site separation | Abelian control 0.0137° [**CORRECTED 2026-11-12:** the separation is not the condition — the readout time is; at t = 300 the control is 0.0001–0.0004° at gaps 20–40 (PROVENANCE §6z)] |

[Rows 3, 6–8 were done at κ = 0.5 — superseded by the change of operating point (2026-09-25), not retracted; values at κ\* in §3, "ADOPTED".]

**Step 8 is not cosmetic.** The prediction has no free-evolution operator between
segments; at a 60-site gap the Abelian control reads 62° where theory says 0. [**CORRECTED 2026-11-12:** wrong diagnosis. A segment-free stretch of lattice acts identically on every internal component, so the prediction needs no free-evolution operator; the wide-gap failures came from reading at t = 180, before the packet had cleared the second segment. At t = 300 the control is 0.0001° (gap 20), 0.0002° (gap 30), 0.0004° (gap 40) (PROVENANCE §6z).]

---

## 7b. Why the model stops at D8 — the tower says so

**D16 and above are not excluded material. They are the reason the build target
is D8**, and that is a verified result rather than a convention.

**The distillation operator.** Ask where composition survives at each level:

| algebra | configuration | \|LᵀL − \|a\|²I\| |
|---|---|---|
| 𝕊 (16) | both halves generic | 3.075 |
| 𝕊 (16) | one half zero — **octonionic** | **8.9×10⁻¹⁶** |
| A₅ (32) | both halves generic | 9.918 |
| A₅ (32) | Q = 0, P a generic **sedenion** | 3.638 |
| A₅ (32) | supported on the first 8 — **octonionic** | **3.6×10⁻¹⁵** |

**The composition locus of every level ≥ 16 is the octonions.** Not the
intermediate sedenions — a generic sedenion half still fails at level 32. So the
operator is a **projection, not a sequence**: it lands on D8 in one step from any
height, and D8 is its fixed point everywhere above.

**What that licenses, and what it does not.** The result is about
**composition**. It licenses: *nothing above adds structure to the composing
sector* — a model's octonionic fibre is complete at D8 and climbing adds no
composing structure.

**It does NOT license "nothing above matters."** The residual (§4b) is by
construction the part that does **not** compose, so the distillation says nothing
about it. Generalising a result about one sector into a claim about the tower was
an error and is corrected here.

**This matters for Standard Model reach.** C1S2 §8 item 4 establishes that **no
basis-independent 3 exists in 𝕆** — the three Fano lines through a point are a
single su(3) orbit, connected by finite elements at ~10⁻¹², so the discrete 3 is
a basis artifact. The conclusion filed was that *any generation structure
requires a genuinely new object.*

**The residual is that object**, and the generations question **was never asked
there.** It was asked at D8, answered negatively, and not re-asked above. So:

> A model consisting of the D8 fibre alone cannot carry a generation structure,
> by the programme's own D8 result. If generations are in scope, they must be in
> the residual sector or nowhere — and that has not been tested.

That is an open question, not a closed one, and §4b is in the model partly
because of it. [**SUPERSEDED — see §8:** generations are **closed negatively** — the tower
doubles, so three is unreachable at any height, and neither D8 nor the residual carries
generations.]

**The tower also saturates.** dim Der = 14 at dimensions 8, 16 and 32 alike
(Schafer 1954). Eigenvalue multiplicities of LᵀL are multiples of 4 at every
level — [4,8,4] at D16, all 4s at D32 (Biss–Christensen–Dugger–Isaksen 2009).
Block size does not grow; only the count does. Climbing buys repetition, not new
structure.

**Verified at D16, and standing:** non-homogeneous with orbits of dimension 11 in
S¹⁵ (codimension 4); four invariants Re(a), Re(q), |p|², p·q constant to 10⁻¹⁶;
zero divisors confined to (0, 0, ½, 0) with kernel exactly 4; that locus is
G₂/SU(2), stabiliser 3, bracket-closed at 1.4×10⁻¹⁵; the exact reduced metric,
drift and domain; det L = D₂² (Koebisu). Composition failure genuinely produces
non-round structure — σ_min 0.102–0.853 at D16 against 1.0000 exactly at D8.

**One D16 result is withdrawn**, and only one: the irregular spectrum, because Ω
is chosen and Colbois–Dryden–El Soufi makes any chosen Ω uninformative
(`LADDER_TWO.md` §6a).

---

## 8. Not in the build, and why

*These do not change the code you write. That is different from not being
established — see §7b.*

| piece | why not in the build |
|---|---|
| D16 structure (§7b) | **established**; it justifies the target rather than entering it |
| the reduced Laplacian **spectrum** | **withdrawn** — Ω is chosen, any Ω gives any spectrum |
| **generation structure (three-fold)** | **CLOSED NEGATIVELY — do not re-run.** The tower **doubles**: copies of the D8 content go 1, 2, 4, 8, 16 = 2^(k−3), every level a power of two. Three is unreachable at any height, not for want of searching but because doubling cannot produce it. Independently confirmed by eigenvalue multiplicities being multiples of 4 at every level (D8 [8], D16 [4,8,4], D32 all 4s). Together with C1S2 §8.4 — no basis-independent 3 in 𝕆, the three Fano lines being a single su(3) orbit at ~10⁻¹² — **neither D8 nor the residual carries generations.** The only three the programme owns is the **role triad**, which fixes node size n = 3; connecting node size to generation count is a separate and unsupported claim. |
| the reduced Laplacian and its spectrum | Ω is chosen, and any Ω gives any spectrum (Colbois–Dryden–El Soufi) |
| Nekhoroshev | practically inaccessible — signal 10⁹ below integrator drift |
| G₂-stabiliser su(3) | imported (Günaydin–Gürsey 1973); the trimer route is the programme's own |
| forced spectra vs data | failed on functional *form* — quadratic towers against linear Regge trajectories |

---

## 9. Open, and what each blocks

**Live items only.** Closed items are recorded in their own sections and in
`PROVENANCE.md`; they are not repeated here.

| question | blocks |
|---|---|
| **what fixes the fibre metric scale** | **the largest one — it blocks three numbers at once.** ℏ, c₈ and Λ are all functions of it (κ_ℏ ∝ 1/k, c₈ ∝ k², Λ ∝ 1/k). Nothing in the architecture supplies a length: structure constants are ±1, \|1\| = 1 is a norm, and 2, 6, 42, 3/8, 2π² are ratios. The φ-well does supply a length (√5) but it lives on the **radial** coordinate while ℂP² is the **angular** one, and the HK cone relation ties them only as k = m — which discretises the node mass without fixing its unit |
| ~~**what fixes C_r**~~ | the residual coupling *form* is determined (§4b.1); its *strength* is not [**SUPERSEDED 2026-09-26:** C_r = 0 adopted for the coded coupling (§4b.1)] |
| **the residual as the tower acting on the D ≤ 8 structure** | **not implemented**: the coded coupling (now off) never coupled the octonion half to the level above, and **the sources supply no coupling between the octonion half and higher levels**. Proposed test, once a coupling exists: run the tower at D16, D32 and D64 (`cd(4)`–`cd(6)`, n = 8, 16, 32) with the D ≤ 8 half excited and measure the energy and U(1)-phase flow into the residual components, whether it reverses, and whether the recurrence time grows with tower level (irreversible flow with a recurrence time growing with level would be the signature of an environment). **Any such coupling must be derived, or selected under the selection rule (§1a), not added silently.** No source links the residual or the tower to a classical limit [**2026-09-27:** under (A′) the node radius couples the octonion half to the upper levels with no new coupling; with every level populated (non-isolation, PREMISE_LEDGER P0) the test gave **PARTIAL** — a one-way energy gain into D ≤ 8 growing with D, no charge flow, coherence kept (§4b.1, "MEASURED 2026-09-27")] |
| ~~fourth-order cross-modulation (κ, F at A = 0.30)~~ **DONE for the plane wave, 2026-09-25** (§5, "κ to fourth order"); the original entry: | the derived F is second order; it matches every sharp point except the two narrowest beams at A = 0.30, which it matches at A = 0.10 (§5, "The cross-modulation factor F, derived") |
| ~~beam fourth order with orbit-consistent launches~~ **DONE 2026-09-25** (§5): launch pieces derived, H0 and S1 excluded; the original entry: | the beam fourth-order tests (H0 excluded at large fill; S1 against S2 unresolved) used plain-cosine launches, so they mix physics with launch effects. Redo them with orbit-consistent (second-order) launches (`kappa_seed2_test.py`), derive the beam's fourth-order kernel, and derive the launch's static-shift and second-harmonic pieces, which are measured, not derived (§5) |
| ~~S2 at w = 3, L = 4, and why the cross terms cancel~~ **SUPERSEDED 2026-09-25** (§5): with the third harmonic in the launch S2 fails three of four L = 4 beams, and the cross terms are partly present; the original entry: | two things: (1) test S2 at w = 3, L = 4 with the third harmonic added to the launch — S2 failed that beam by +18σ under the committed criterion and fits it only under a post-hoc third-harmonic band; (2) derive why the fourth-order cross terms cancel, leaving only the box-wide component's own term (S2 is a surviving hypothesis, not a derivation) |
| ~~which J-compatibility bound applies at q = 3~~ **RESOLVED 2026-09-25** (§3, "ADOPTED"): 0.972 — the model's slab segments conserve transverse momentum (code and `jcompat_q3.py`); a finite-width segment would need 2.091. The original entry: | κ ≥ 0.972 if the coupling segments conserve transverse momentum, κ ≥ 2.091 if not — decides the candidate floor on κ at the model's own dimension |
| ~~the q = 3 Abelian floor at κ\*~~ **RESOLVED 2026-09-25** (§3, "ADOPTED"; §4d; §4d.1): a readout-timing artefact — a carrier launch leaves off-branch content that makes the readout oscillate, and the two runs were read at unequal times; κ = 0.5's zero was equal-time reading by coincidence. With a per-mode launch and one readout time per pair the floor is 0.000° at both κ, and "exactly 0 at q = 3" is restored. The original entry: | `q3_gate.py` at the operating point κ\* reads 0.066° (u(2)) and 0.030° (u(3)) under clearing readout, not 0.000° as at κ = 0.5 — inside tolerance, cause not investigated; blocks the claim "exactly 0 at q = 3" at the current operating point (§3, "ADOPTED"; §4d) |
| ~~§6b's gate-7 u(3) entry~~ **RESOLVED 2026-09-25**: it is the platform benchmark `phi_gauge_u3_working.py` (reproduced exactly), mislabelled as `model.py`'s gate 7; label corrected in §6b. The original entry: | 65.1166 / 64.9712 is not reproduced by the current `model.py` at κ = 0.5 (117.92 / 118.29); pre-existing, found in the κ\* re-run — which configuration produced it is unrecorded |
| ~~the operating point against persistence~~ **RESOLVED 2026-09-26** by the change of node form (§1a): under the radial form the window is [κ\*, ∞) and κ\* is no longer excluded. The original entry: | the strongest persistence the model admits (no decay, no change of branch) confines κ to [4.9, 7.5] at q = 3, c = 1 and excludes the operating point κ\*, where the u∘u nonlinearity converts a-waves into the opposite chirality (§3, "FINDING", "CORRECTION"); whether to adopt that form, and so move the operating point, is undecided |
| **the D8 two-generator flow is not realised in the lattice** | the D8 flow ψ̇ = ψa + bψ needs two octonionic generators on one node; in the lattice 𝕁 is not an octonionic multiplication (neither L_x nor R_y nor L_x + R_y, best-fit residual 0.82–1.00), the residual term C_r·mul(g, v) supplies one generator, and κ and C_r have never been on together (gate 11 runs at κ = 0). θ_ab therefore has no lattice counterpart (INPUT_LEDGER §3.2; `shape_zero_tests/d8_theta.py`) [**REFINED 2026-09-26:** "𝕁 is not an octonionic multiplication" holds **in the model's present identification** of node components with octonion units (an unrecorded choice in the tower code). 𝕁 shares R_e's orientation class (Pfaffian +1, against −1 for L_e; `shape_zero_tests/d8_lattice_scoping.py`), so an orientation-preserving relabelling could make 𝕁 = R_a, and κ𝕁 + C_r L_g would then have the D8 form R_a + L_b — but §2 names **L_a**, which gives L_(κa + C_r g), one generator. **Exact J-compatibility forbids a second generator:** [R_a, L_b] = 0 only for b ∥ a. κ and C_r have now been run together (§4b.1, FINDING 2026-09-26). **New tension:** §4b.1 says the residual "becomes the existing D8 structure" at B = 0, but L_g alone is the one-generator law that D8's plurality argument excludes as the D8 dynamics (it is D2 motion; `z1_d8_plurality.py`).] [**2026-11-13:** tension resolved by marking §4b.1's row corrected — at B = 0 the residual term reduces to L_g, not to the D8 rung's dynamics. Also new: u(4) ∩ g₂ = su(3), dimension 8, so passivity plus J contains no G₂ action (PROVENANCE §6ac; `04_scripts/session/d8_passivity_targets.py`). **Open:** whether J-compatibility can be derived, or weakened to admit a second generator] |
| **the remaining amplitude-proportional effect under (A′)** | with the self-precession gone, deviations from the linear gauge prediction still grow ∝ A (≈ A·g): split slopes −0.0044 / +0.0169 (q = 1) and −0.0095 / +0.0076 (q = 3) per 10⁻³, only 1.5–6× below form (A)'s, u(3) changing sign; q = 3 u(3) per-order 0.024; q3_gate deviations 0.011–0.020° at 10⁻³. Not derived; a candidate is the common frequency shift changing each link's rotation angle (~ gλ δω). Open (§1a, "ADOPTED 2026-09-27") [**2026-09-29 — half explained** (§1a, "TRACED 2026-09-29"; PROVENANCE §6x): the residue comes entirely from (A′)'s non-analytic force (the smooth diagnostic removes every slope, residue ∝ A²); the angle-law candidate gets the magnitude order and 3 of 4 split signs but overpredicts at q = 1 (measured ≈ 0.57× per-order, 0.30× u(2) split), gets the q = 3 u(3) sign wrong and misses the q = 3 u(3) AB/BA asymmetry. **The remaining first-order mechanism is unidentified — open**] [**2026-10-01 — accounted for empirically, with no free parameter; mechanism open** (§1a, "ACCOUNTED FOR 2026-10-01"; PROVENANCE §6y). Two first-order mechanisms, the angle law and K4 (the shared radius on channels displaced by group delay), give every direction. The size follows the **2/p law** identified with Whitham invariants: packet factor 2/3 (A′, p = 3), 1/2 (smooth, p = 4), 1/3 (p = 6), set by the conserved totals E/I; stationary waves give 1, set by the conserved fluxes. Also measured: a narrow-packet in-segment term that ray theory does not capture, and a small exit-edge contribution. **Open:** a dynamical mechanism linking E/I to the segment rotation; a derivation of the narrow-packet in-segment term] |
| **gate 7's floor under the radial form** | [2026-09-27: form (A)'s — superseded by (A′), §1a]  the first-order self-precession correction captures the per-order errors but over-predicts the order-dependent floor ~1.8×; gate 7 fails its floor criterion. Next: the slice model (§4d, "Gate 7 under the radial well"), predictions first [2026-09-26: the routine gate now reports the floor without a pass/fail; the small-amplitude limit is certified (§4d, "Amplitude scaling"); the measured slopes there are the target for the slice derivation] [2026-09-26: the slice-resolved model matches the q = 1 floors (≤ 0.2%) and is adopted as gate 7's floor prediction at q = 1 (|Δ| < 0.01°); per-order ~10% high, q = 3 off 10–30%, split slopes wrong — open (§4d, "Slice-resolved")] |
| **four-wave coupling strengths** | the four-wave channels are counted by linear resonance only; their effective couplings are not derived (§3, "FINDING", caveats) |
| **the link sector in the continuum reading** | whether the traceless part of the matrix links W — a component-dependent drift that no frame can remove — carries physics beyond the fixed-frequency Peierls form arctan(ωW) (§1c; derived as algebra, not simulated) [**ANSWERED 2026-09-28** (§1c, "The link sector"): **yes, but nothing independent.** Beyond the Peierls shift the link renormalises the hopping, c → c√(1 + tan²θ); the traceless part gives component-dependent drift and, for generators with unequal \|eigenvalues\|, component-dependent bandwidth (λ₈: tan θ₃/tan θ₁ = −2); at q ≥ 2 non-commuting uniform links give direction locking and ±1 windings at the four band touchings. All are verified consequences of rows 1–2 plus the link algebra; the product rule ω_aω_b = Q(k) is Vieta's formula and double-counts the band shape — none raises the count (UNIVERSAL_RELATIONS rows 14, 15). Open within it: the q ≥ 2 locking and windings are derived, not simulated (links on axis 0 only)] |
| ~~**whether census row 9 is kinematic**~~ **CLOSED 2026-09-28** (§5b.6a, "CORRECTED 2026-09-28"): the wide-bump limit is kinematic — a dwell-time law, the stationary point of row 1's sin k shape — and its leading correction −βΩ(q − 1)J is not universal (31.5% spread against the pre-registered 2%); the original entry: | whether ν → 0 for wide bumps at k = π/2 (§5b.6a) is the moving-frame statement seen from the lattice (§1c); if so it leaves the count of genuine predictions (`UNIVERSAL_RELATIONS.md`) |
| **the exact value of κ** | only the floor κ ≥ κ\* is derived; the value is a genuine parameter, fixed by the Larmor measurement (`INPUT_LEDGER.md` §3.1); `model.py`'s κ = κ\* is a chosen operating point |
| **the beam's fourth-order cross kernel** | derive it — every fourth-order cross term between a beam's transverse components, on the lattice — with the measured r values as the target: 0.351/0.350 (w = 1.5), 0.547/0.549 (w = 2), 0.750/0.758 (w = 3) at L = 4, A = 0.30/0.40, which lie 0.33, 0.50, 0.68 of the way from the self-only limit S2 to the all-terms limit S1 (§5, measured with the third-harmonic launch, `kappa4_orbit3_launch.py`) |
| ~~verify the 0.39° attribution~~ | **CLOSED** — readout timing; the Abelian floor is exactly 0 under clearing readout at q = 1 and q = 3 |
| ~~wavenumber-averaged prediction at q = 3~~ | **CLOSED** — closes the gap to 0.04–0.17°; the q = 3 gauge sector is quantitatively verified |
| ~~save the q = 3 scripts~~ | **CLOSED** — all test scripts and results are in `shape_zero_tests/` in this repository, with both `model.py` versions pinned by content hash (`c49da46f` for q = 1 work, `948b09e8` for q = 3). Runs from the repository alone; `q3_kavg.py` reproduces its saved result with difference 0.0 |
| ~~permanent q = 3 gate~~ | **CLOSED** — `shape_zero_tests/q3_gate.py` (commit `ed32937`). u(2) and u(3), AB/BA plus Abelian floors, clearing readout, spectrum-averaged prediction; PASS needs every error < 1° and floors < 0.5°. On 260×8×8: **PASS at 0.10–0.18°**; the same runs scored with the single-wavenumber prediction **FAIL** (2.4–5.1°) — proof it can fail. Refuses a verdict if any window fails to clear or the lattice can wrap. 11.6 min wall on 4 workers. Slab kept at 8×8 to stay clear of the transverse-uniform trap |
| free-evolution operator between segments | would remove the ≤20-site gap constraint in §7 step 8. Note the profile-map test showed the q = 1 product residual is already sub-degree, so this matters at q = 3 or not at all |

### Closed this session

α (input, not predicted) · generations (tower doubles, never 3) · A-2 torsion
class (field-cubic, difference, odd in k) · the physical cycle (Gr(k,n), ℂP² at
n = 3) · D = 8 (arithmetic, 4 + 4) · n = 3 (role triad, plus SU(3)-in-6 as a
second route) · the q = 3 gate port · the spatial arrival model (optional,
0.08° gain) · the C_r saturation anomaly (oscillation, f_res ∝ C_r)

**Retracted this session:** ℏ = (μℓ_f²/T)/4 (generator normalisation is not a
metric scale) · the 1-D Bloch map failing at q = 3 (tube clipping) · G being
dimensionally impossible (hand arithmetic) · κ(w) as a publishable formula
(depends on the transverse domain, not just the beam) [κ(w = 2, side) re-measured
with own-branch seeding and CLOSED: static fixed dilution, κ_box = κ_pw·fill·F,
F ≈ 2 − s; κ → 0 as the box grows; no box-independent localised κ — §5]
