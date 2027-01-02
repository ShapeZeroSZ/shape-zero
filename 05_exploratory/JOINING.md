# Joining the base to the model: the tests

> **Status: not yet joined.** The folder's purpose is the base of the model. Until the tests below are run, any link between this folder and the model is
> speculation, in the owner's word. Written 2027-01-01. The plan is this side's; the owner has not yet approved it.

## In the owner's words

- 2026-12-30: "I'm working on the primal." "The base is the primal. I decided to work from my thoughts on the origin up."
- 2026-12-31: "|2⟩ = ( |0⟩ + e^(iφ) |1⟩ ) / √2 — That is what I suspect the base to be."
- 2027-01-01: "yes, set it up and score the machine. It's also what our model is missing."
- 2027-01-01, after the check-in:
  - "The machine work was for the base of the model. I meant for that work to be committed"
  - "The whole idea is the same as what the model is and I have just been working on the base."
  - "I probably meant ok that it could be labeled as not part of it but I meant that as not actually joined with it yet because it was still being worked on but it's purpose was always there"
  - "The work to actually connect them needs to be done. It's all speculation until that testing is worked out."

**What "not part of the model" meant.** This side first used the words, on 2026-12-31, when it offered to add the work "clearly marked as not part of the model".
The owner meant them as "not yet joined". The purpose was always the base. The check-in (`CHECK_IN.md`) wrote of the folder as if it stood apart. That was this
side's reading, and it is corrected here.

## One word, two meanings

| | "the base" in the owner's sense | "the base" in the model's documents |
|---|---|---|
| what | the foundation, "from my thoughts on the origin up": 0, 1 and 2 (what is, what isn't, the difference), the construction, the machine | the arena under the fibre: the spacetime the lattice stands for (`03_current/C1S2.md` §1; `00_START_HERE/MODEL_SPEC.md` §4) |
| status | built and checked in this folder; not yet joined | open: "Does a base exist? … the largest open question in the program" (`00_START_HERE/README.md` §9) |

Whether the first gives the second is one of the questions below (J9). It is not assumed. In this folder "base" means the owner's sense unless it says
otherwise.

## Where they already meet (tested)

| the construction | the model | test | result |
|---|---|---|---|
| doubling by the rule (p + qℓ)(r + sℓ) = (pr − s\*q) + (sp + qr\*)ℓ | the ladder's rungs D1, D2, D4, D8, and D16 where composition fails | same rule, written separately on each side | the same tower in outline; not yet checked table against table (J1) |
| the construction's tables at 2, 4, 8 and 16 parts (added 2027-01-01) | the model's tables as coded: the D4 rung, the D8 analysis, the D16 spectrum | `same_tower_check.py` (J1), predictions first (01d6feb) | **one tower.** Identical as written at 2, 4 and 16 parts. At 8 parts the D8 analysis uses other labels: e1 → e1, e2 → e2, e3 → e4, e4 → e3, e5 → e7, e6 → e5, e7 → −e6. All predictions hit. Known algebra |
| the √2 for each doubling, the owner's prediction, proved (added 2027-01-02) | the D16 distortion σ_max(L_a), sampled 1.128 to 1.411 | `stretch_ceiling_check.py` (J2), predictions first (e7681bf) | **the ceiling.** σ_max² = 1 + 2t with t = \|Im p × Im q\|, at most ½, so σ_max is at most √2. √2 is reached only at the invariants (0, 0, ½, 0), the point the model calls the zero-divisor point. All predictions hit. Reported, **not written into the model** |
| the machine runs backward by undoing every step (added 2027-01-02) | the model run backward: velocities reversed, and the keys κ, β and W reversed | `reversed_key_check.py` (J4), predictions first (7941cb3) | **backward is the reversed key.** With the keys reversed the packet returns to about 1e-7 at the model's step, the rest shrinking as the fifth power of the step; the motion reversed alone, or all keys but one, misses completely. Reported, **not written into the model** |
| the crossed wheel's four turns, A, B, A back and B back (added 2027-01-02) | the model's D4 rung: pulses about R_j and R_i, the key forward or reversed | `crossed_rung_check.py` (J5), predictions first (f90c8aa) | **each turn is one pulse, exactly, at any key strength; "back" is the key reversed.** The whole inner wheel comes out exactly at κ = 2/√(16m² − 1), and elsewhere within the rung's finite-κ deviation, which shrinks as κ². The rung's own printout at κ = 0.3, 89.306671°, was predicted before it was seen. Reported, **not written into the model** |
| the owner's six arrangements of 0, 1 and 2 on the seven clocks (added 2027-01-02) | the model's role colourings: observer, observed and observation on each triad, every point taking every role | `three_roles_check.py` (J3), on this side's definition, predictions first (ca81057) | **the same 48, 3 to 1 onto the same 16 settings.** The three in each are one naming turned by a third; swapping two names runs every clock backwards. The 2 alone keeps the clock one time in eight; all three names alike keep it every time. Which name is which role is not tested. Reported, **not written into the model** |
| the double wheel's one try: one place in four, for sure (added 2027-01-02) | a node of four complex parts (D8), a small packet, and standing lumps held by the model's own well | `lattice_try_check.py` (J6), on this side's definition, predictions first (23299e9) | **the lattice carries it.** 0.9998 of the energy comes out in the hidden part, at each of the four places, with no link. The look is what the well does to a small packet that passes a lump. Sure only for a searcher small beside the lumps; the rows are set up by hand; known for waves. Reported, **not written into the model** |
| the rule ℓ x = x⁻¹ ℓ, read as steps from place to place, for a thing of two parts with one key held (added 2027-01-02) | the model's links: every kind its passivity allows a node of two complex parts, each along a direction of its own | `how_many_directions_check.py` (J9), this side's idea, predictions first (509cf73) | **three of the ten directions stay open, all alike, and the shared step is as fast.** With no key held, nine. With one, three and four complex parts: none, eight and fifteen. For faint, long waves only; a direction for each kind, even links, and a place as a count of steps are put in by hand. Expected on paper, and known elsewhere. Reported, **not written into the model** |
| one key held, and moves by two other keys | the model's J-compatible turnings at D8, u(4) | `two_key_moves_check.py`, with the model's `04_scripts/session/d8_passivity_targets.py` | the same 16-dimensional space. Known algebra |
| a J that holds no single key | the open question: can J-compatibility be derived, or weakened to admit the D8 rung's second generator? | `second_generator_test.py`, predictions first | 14 of 14 hit: such a J admits both generators, the price being u(2) in place of su(3). Reported, **not written into the model**; it waits for the owner's word |

## The joins still to test

Each join will be one script. Its predictions, with what would count as a miss, go in its docstring and are committed before any run, as for every test in
this folder. Results go in `TRIAD_CHAIN_NOTE.md`. A model document changes only after a report and the owner's word.

"Known" below means the mathematics is known. A pass would then check the bridge between the two bodies of code and text, not nature.

### Ready to write

**J1. The same tower, table against table.**
- *Claim.* The construction's algebras at 2, 4, 8 and 16 parts are the model's ℂ, ℍ, octonions and D16, as the model codes them:
  - the quaternion generators of `04_scripts/rungs/z1_d4_rung.py`;
  - the octonions of `04_scripts/session/d8_passivity_targets.py`;
  - the D16 of `04_scripts/session/d16_spectrum_v2.py`.
- *Test.* For each size, look for a relabelling of the basis units, with signs, that turns the construction's multiplication table into the model's.
- *Pass.* One is found at every size, and all products agree exactly (the tables are whole numbers).
- *Fail.* None exists at some size. Then look for any isomorphism, not only a relabelling, and report which.
- *Known.* Yes: different conventions for the doubling are expected to give the same algebras. J1 comes first because every other join reads one side in
  the other's labels.
- *Cost.* Small: one script, seconds to run.
- *Result, 2027-01-01.* Run: all predictions hit. See the table "Where they already meet" above and `TRIAD_CHAIN_NOTE.md`, "J1: the same tower, table
  against table".

**J2. The √2 for each doubling is the model's D16 stretch.**
- *Claim.* The owner predicted √2 for each doubling past 8. It was proved (`ROOT_TWO_PROOF.md`; known, Biss, Christensen, Dugger and Isaksen 2009). That
  √2 is the ceiling of the model's D16 distortion: σ_max sampled 1.128 to 1.411 (`03_current/C1S2.md` §5b; `03_current/LADDER_TWO.md` §4).
- *Test.* In the model's own D16 multiplication, with the labels from J1:
  - take the extremal elements of the proof's Part 2 and find their stretch;
  - climb σ_max over the sphere from many random starts;
  - at the extremal elements, split the stretch between the model's invariant gradient span and its orbit directions.
- *Pass.*
  - σ_max = √2 to 1e-12 at the extremal elements, and no start goes above it.
  - The model's sampled 1.411 lies below √2.
  - The stretch √2 lies wholly along the orbit directions, while the invariant span stays exactly unstretched. The model's theorem is that L_aᵀL_a is the
    identity there (`03_current/INPUT_LEDGER.md` §5), with σ² from 0.086 to 1.914 on the orbit directions in its sample.
- *Fail.*
  - Any stretch above √2: the two D16s are not the same algebra, so back to J1.
  - Any stretch of the invariant span at those elements: the theorem would fail off the model's sample.
- *Known.* The ceiling is known. Where the ceiling lies relative to the model's split is not known to this side.
- *Cost.* Small.
- *Result, 2027-01-02.* Run: all predictions hit. See the table "Where they already meet" above and `TRIAD_CHAIN_NOTE.md`, "J2: the √2 is the
  model's D16 stretch".
- *The owner's word, 2027-01-02.* Asked whether to add dated lines recording J2 to the model's Ladder Two document, or keep J2 in the exploratory folder for now and go on to J4 and J5, the owner (2027-01-02): "Keep it in the exploratory folder for now, I don't believe we have dimension, gravity or quantum elements yet and those matter and may change other results." So J2 stays here, not written into the model.

**J4. Running backward is the model with its keys reversed.**
- *Claim.* The construction "can run forward and backwards through itself", and the machine runs backward by reversing every step. In the model, the terms
  that turn with the velocity are these (`04_scripts/session/model.py`):
  - the held key, κ𝕁v;
  - the scalar gauge term, −βc(v₊ − v₋);
  - the gauge links, c(W v₊ − W v₋).
  Running the model backward should need exactly those reversed: κ → −κ, β → −β, W → −W. That is a reversed key.
- *Test.* Run a packet forward for a time T. Reverse every velocity and flip those three signs, then run for T again.
- *Pass.*
  - The packet returns to its start, with an error that shrinks as the fourth power of the step (the model's RK4).
  - Reversing the velocities without flipping the signs does not return it.
  - The pinned asymmetry Δω = −2cβ sin k changes sign with β.
- *Fail.* A return without the flips, or no return with them.
- *Known.* Yes: it is how a magnetic field behaves when time is reversed. A pass says the construction's "backward" is the model's reversed key.
- *Cost.* Small to moderate: it uses the model's own code unchanged.
- *Result, 2027-01-02.* Run: all predictions hit. See the table "Where they already meet" above and `TRIAD_CHAIN_NOTE.md`, "J4: running
  backward is the model with its keys reversed". The pass line above says the fourth power of the step; it is the fifth, as worked out before the
  run. The line is kept as written.

**J5. The crossed wheel is the model's D4 rung.**
- *Claim.* The double wheel's inner turns are A, a quarter turn about one axis, and B, a quarter turn about the axis at right angles. They are the model's
  D4 rung: orthogonal π/2 pulses, whose ordering splitting converges to exactly 90° (89.9992° at κ = 0.1; `01_source/shape_zero_zero_ladder.md`;
  `04_scripts/rungs/z1_d4_rung.py`).
- *Test.* Drive the model's D4 node with the wheel's sequence, A, B, A back, B back, twice over, as pulses. Compare the final spinor with the machine's
  matrices.
- *Pass.*
  - A before B against B before A: 90° apart, as the rung.
  - The full sequence reproduces the machine's result within the rung's own finite-κ deviation, and the deviation shrinks toward soft pulses.
- *Fail.* A difference that does not shrink, or an order of turns that the rung cannot make.
- *Known.* Yes, on both sides separately. A pass says the owner's inner wheel and the model's D4 rung are one thing, written twice.
- *Cost.* Small.
- *Result, 2027-01-02.* Run: all predictions hit. See the table "Where they already meet" above and `TRIAD_CHAIN_NOTE.md`, "J5: the
  crossed wheel is the model's D4 rung". Both pass lines hold. A before B against B before A gives 89.310645° at κ = 0.3 and 90.000110° at 0.1.
  The deviation shrinks as κ², and it is zero at κ = 2/√(16m² − 1).

### Need one definition first

**J3. The owner's three and the model's three roles.**
- *Claim.* The machine is built from the six arrangements of 0, 1 and 2: what is, what isn't, and the difference. The model has three roles, observer,
  observed and observation (`03_current/PREMISE_LEDGER.md` P7). They give n = 3 (C11), and with a role colouring the triads are forced to be the Fano
  plane (C10). There are 48 proper role colourings, 3 to 1 onto the 16 valid orientations of 128 (`00_START_HERE/PROVENANCE.md` §6aa, classical). The
  pairing of the owner's three with the model's roles is this side's, and untested.
- *Definition needed.* What the owner's three is at 8 parts: a line of the Fano plane (three keys that close under multiplication) with 0, 1 and 2 as its
  roles, or something else. The owner's answer comes first.
- *The owner's answer, 2027-01-02.* Asked whether the three at 8 parts is "a set of three keys that multiply into one another, with 0, 1 and 2 as their
  roles", the owner: "I would say I don't know and that's why I'm using AI for this." So the definition falls to this side. It will be proposed, labelled
  this side's, and committed with the predictions before any run; if more than one definition is reasonable, each is tested and all are reported.
- *Test, once defined.* Map the six arrangements onto the role colourings.
- *Pass.* The 48 come out 3 to 1 onto the 16.
- *Fail.* Any other count.
- *Cost.* Small.
- *Result, 2027-01-02.* Run, on this side's definition: all predictions hit. See the table "Where they already meet" above and
  `TRIAD_CHAIN_NOTE.md`, "J3: the owner's three and the model's three roles". Which of 0, 1 and 2 is which role is not settled by it.
- *The owner's answer on the roles, 2027-01-02.* "0 is observer, 1 is observation, and 2 is observed. 0 sees it is something and is 1 and
  has seen that it is 2 things." No count changes. With the roles matched by meaning, the base's forward runs every clock the other way from the
  model's reading (observer -> observed -> observation, `04_scripts/rungs/z1_d8_attempt.py`). The model's own D8 script finds both ways good.
  Which way is forward is the owner's to decide at the join. The model's documents make observation the relation between the other two. In
  the base, 2 is the difference between the other two, and the owner's answer makes 2 the observed. See `TRIAD_CHAIN_NOTE.md`, "The owner
  names the three roles".

**J6. The model's lattice carries one try.**
- *Claim.* The double wheel finds one place in four in one try, for sure (`one_try_test.py`). The model's node at D8 is four complex parts (n = 4), and
  its gauge links turn a passing packet by an element of U(4). So the lattice should carry the same try: one link segment as the look (a sign on one part),
  one as the turn back about the even spread.
- *Definition needed.* How the look is made from the model's own terms. A link set by hand would test the links, not the look.
- *Test, once defined.* Start a small packet (amplitude 1e-3) in the even spread over the four parts and pass it through the two segments.
- *Pass.* At least 99 in a hundred of its energy in the marked part.
- *Fail.* Below that, because of dispersion, the held key's splitting, or non-linearity.
- *Known.* The search is known; whether the model's links carry it cleanly is not.
- *Cost.* Moderate. The model's gates cover node sizes 1 to 3, so n = 4 would be new there.
- *Definition, this side's, 2027-01-02.* The owner: "Yes please, go on to J6". The look is the meeting of J7: a small packet passes through a row of standing lumps
  that are all in the hidden part. The well feels one size over all the parts, so it turns the lumps' own part further than the rest. The turn back is a second row, in
  the searcher's own even mix. No link is used.
- *Result, 2027-01-02.* **It passes.** `lattice_try_check.py`, predictions first (23299e9). At each of the four places 0.9998 of the energy comes out in the hidden part.
  Missed: three of the four numbers for a stronger searcher, and one for low lumps that stand too close. The try is sure only while the searcher is small beside what
  it meets. It is what waves do, and the rows are set up by hand. See `TRIAD_CHAIN_NOTE.md`, "J6: the model's lattice carries one try".

**J7. The square rule and the model's triad.**
- *Claim.* The square rule here comes from a whole split in three, given that chance goes by amount alone (`SQUARE_RULE.md`). With a split in two, rules other
  than the square pass the same conditions, for instance 3t² − 2t³. The model does not derive the Born rule (open thread B-4, `03_current/C1S2.md`), and its n = 3 comes from three roles (P7).
- *Definition needed.* What "chance by amount" is in the model, for instance each colour's share of a packet's energy at n = 3.
- *Test, once defined.* Check that share against the conditions `SQUARE_RULE.md` uses: it depends on amount alone, and it adds over splits.
- *Pass.* The conditions hold, so the square follows inside the model at n = 3 and not at n = 2.
- *Fail.* A condition fails, for instance through the held key's cross terms.
- *Known.* The mathematics is known (Gleason 1957 for three or more parts). Whether the model meets its conditions is not.
- *Cost.* Moderate; mostly thought.
- *Definition, this side's, 2027-01-02.* The owner: "Yes please, go on to J7". The amount is a colour's share of the charge the held turn keeps. It adds over
  every split, and it never changes while a packet is alone. So, alone, nothing in the model picks a colour. What can pick is a meeting: a lump of three
  colours, met again and again by packets of one pure colour each. The random order of those packets is the chance, and it is put in by hand.
- *First run, 2027-01-02.* `who_picks_check.py`, predictions first (156067e). Not passed, as predicted, but most of the numbers missed, and the lump was read
  before it had come to rest. Its chances at settings 1 to 3 are not to be used.
- *Result, 2027-01-02.* **It does not pass.** Run again with that flaw mended: `who_picks_rested_check.py`, predictions first (4f75374); all hit but one check. A low lump
  goes over to one colour, but not as often as its share. From a share of 0.6 the chance runs from 0.82 in a low lump to 0.41 in a tall one, and it is the
  share near one height only. So the proof's first condition, that the chance goes by amount alone, is not met. The model brings the three, and
  not the condition. This is one way of meeting; others are not ruled out. See `TRIAD_CHAIN_NOTE.md`, "J7, second run".

### Open: no test yet

**J8. Why J, and which key is held.**
- *Where it stands.*
  - The model takes J-compatibility as a premise (`00_START_HERE/README.md` §9).
  - The construction's three-step clock always holds something still (`two_meets_three.py`).
  - `CHECK_IN.md` proposes a test: do the couplings that keep step with a clock holding one key form exactly the model's classes?
  - `second_generator_test.py` then showed that a J holding no single key also works, at a price.
- *What is needed.* A way to decide between a held key and none, from the construction. Until then the clock test would move the premise, not remove it.
- *Added 2027-01-02.* The idea proposed under J9 bears on this. There the held key is what leaves three directions, and not nine.
- *Added 2027-01-02, after J9's run.* J9 passes. For a node of two complex parts, holding one key and having three open directions go together; with no key there are nine. So J8 and J9
  are one question now. It is not answered: J9 does not say why one key is held.

**J9. Does the owner's base give the model's base?**
- *Where it stands.*
  - The model: persistence applied to the base selects one direction of time (`04_scripts/session/base_lorentzian_forced.py`).
  - Three directions of space are "noted once and left unbuilt" (`01_source/shape_zero_zero_ladder.md`).
  - The construction reaches a solid sphere by flipping the full circle sideways, and runs forward and backward through itself.
- *A reading, this side's, not tested.* The flip gives three directions, as the three imaginary keys of the quaternions. Running both ways gives one time.
  Together that is the model's one time and three space.
- *What is needed.* A mechanism that places nodes side by side from the algebra, not only inside one node. Nothing here yet does that. This is the model's
  largest open question, and no result here bears on it.
- *An idea that can fail, this side's, 2027-01-02. Not run; it waits for the owner's word.* (The owner, asked whether to look for one: "Yes".)
  - *From the construction.* The rule ℓ x = x⁻¹ ℓ says that what carries the whole forward carries its inversion back. Read x as one step to the next place. Then, of
    two parts, one steps forward while the other steps back.
  - *In the model.* Such steps are there already: its links (`00_START_HERE/MODEL_SPEC.md` §3). For a node of two complex parts (n = 2), passivity allows ten independent kinds;
    those that respect the held key J are four. The case of two directions was worked out on paper and "not simulated" (§1c there; row 15 of `UNIVERSAL_RELATIONS.md`). How many
    directions links can open was not asked.
  - *The question.* Offer a node every kind of step that passivity allows, each along a direction of its own, and choose none. In how many directions does a wave that
    starts at rest run, at a speed that does not fade as the wave is made longer?
  - *Pass.* At the model's own κ: exactly three that pull the two parts apart, all at one speed, and one step that both parts take together, just as fast. The other six
    fade as the wave gets longer. With κ = 0: nine, at uneven speeds. For nodes of one, three and four complex parts, at
    the model's κ: none, eight and fifteen, the last two uneven.
  - *Fail.* Any other number than three, or three at different speeds, or others that do not fade. It is then recorded as a failure. And if another
    node gives three at one speed as well, the two is not what makes it.
  - *What a pass would say.* Three directions come from a thing of two parts with one key held. The model now takes the three from orbits and gravity (`00_START_HERE/MODEL_SPEC.md` §4) and
    the held key from a separate principle. They would be one fact, and J8 and J9 one question.
  - *What a pass would not say.*
    - *Where places come from.* A place here is only a count of steps taken, and the counting is put in by this side.
    - *That the other directions are gone.* They fade for long waves. The model's springs tie neighbours in every direction offered, so a short wave can still run along any of them.
  - *The price, on paper already.* A node of eight real parts cannot have both three directions and three colours. Running in three directions at one speed, it keeps
    at most u(2), which has no room for colour; with three colours alike, it has one direction. Both together need twelve real parts: two times three complex ones.
  - *Known.* That space has three directions because it is built from yes-or-no things: C. F. von Weizsäcker, 1954, as a suggestion (told by H. Lyre, https://arxiv.org/abs/quant-ph/0309183).
    Three, proved from stated assumptions: Müller and Masanes, 2013 (https://arxiv.org/abs/1206.0630). Two-part things stepping on a lattice: Bialynicki-Birula, 1994
    (https://arxiv.org/abs/hep-th/9304070); D'Ariano and Perinotti, 2014 (https://arxiv.org/abs/1306.1934). The ten as four and six: Fronsdal (told by Vasiliev, https://arxiv.org/abs/0707.1085).
    Open is only whether this model does it by its own rules, with its held key as the reason.
  - *How sure.* The formulas for single waves have been worked through on paper, and they say it passes. The lattice has not been run.
  - *Added 2027-01-02.* The owner, asked whether to commit the predictions and run it: "Yes". The predictions, and the pass line in numbers, are in the header of
    `how_many_directions_check.py`, committed before the run.
  - *Added 2027-01-02, before the run.* The plan above had missed something. The model's well pushes every wave apart, in every direction offered, at a speed set by the wave's
    height and not by its length. So "the other six fade" can hold for faint waves only. The pass line is read for faint waves, and stronger ones are predicted not to fade (P8 there).
  - *Result, 2027-01-02.* **It passes.** Predictions first (509cf73); every number hit. Of ten directions offered, three stay open, all at one speed, and they are the three that respect the
    held key and pull the parts apart. The shared step is as fast. The other six fade. With no key: nine, not alike. Nodes of one, three and four complex parts: none, eight and fifteen, the
    last two not alike. The formulas had said so, so this shows that the lattice follows them, and not that space comes from the base. Where places come from stays open, the three
    speeds are equal because the offer is even, and strong waves are pushed apart in all ten. See `TRIAD_CHAIN_NOTE.md`, "J9: of every kind of step, three directions stay open".

## Order and rules

- **Added 2027-01-01.** J1 has been run: all hit. Next, as planned: J2, J4 and J5.
- **Order.** J1 first, since the other joins read across it. Then J2, J4 and J5, each small and fully specified. Then J3, J6 and J7, once their definitions
  are settled; J3's needs the owner. J8 and J9 wait for an idea that can fail.
- **Added 2027-01-02.** The owner has answered for J3 (above): the definition is this side's to propose. J2 is being run next.
- **Added 2027-01-02.** J2 has been run: all hit. Next, as planned: J4 and J5.
- **Added 2027-01-02.** The owner: dimension, gravity and quantum elements are not in yet, "and those matter and may change other results" (under
  J2). So every join stays in this folder for now, whatever its result; none is written into the model.
- **Added 2027-01-02.** J4 has been run: all hit. Next, as planned: J5.
- **Added 2027-01-02.** J5 has been run: all hit. J1, J2, J4 and J5 are done. Next, as planned: J3, J6 and J7, once their definitions
  are settled. J3's is this side's to propose, at the owner's answer above.
- **Added 2027-01-02.** The owner: "Yes please, open the pull request and go on to J3". J3 has been run, on this side's definition: all
  hit. Next, as planned: J6 and J7, once their definitions are settled.
- **Added 2027-01-02.** The owner: "Yes please, go on to J7". J7 has been run, twice, on this side's definition: **it does not pass**. It is the first join
  that fails, and it is recorded as a failure. Next, as planned: J6, once its definition is settled.
- **Added 2027-01-02.** The owner: "Yes please, go on to J6". J6 has been run, on this side's definition: **it passes**, with four numbers missed beside the pass line.
  J1 to J7 have now all been run: six pass and J7 does not. What is left are J8 and J9, which wait for an idea that can fail.
- **Added 2027-01-02.** The owner: "Yes", to looking for a testable idea for J9. One is proposed under J9. It has not been run, and waits for the owner's word.
- **Added 2027-01-02.** The owner: "Yes", to committing the predictions for J9 and running it. J9 is being run next.
- **Added 2027-01-02.** J9 has been run, on this side's idea: **it passes**, every number hit. Eight joins have now been run: seven pass and J7 does not. What is left is J8, why one key is
  held. J9 has made it the same question as why there are three directions, and it has no test yet.
- **Each test, as before.** Predictions and misses committed first. Run. Then record hits and misses in `TRIAD_CHAIN_NOTE.md`, with the owner's words where
  given.
- **Model documents.** Untouched until a join passes, the result is reported, and the owner says so. A failed join is recorded as a failure and not
  reworded.
  - Added 2027-01-01: one exception, at the owner's word ("Yes please"): a row in the directory map of `00_START_HERE/README.md` §4 that points to
    this folder as the base, not yet joined.
- **What is not a join.** The readings in words, the religious and astronomical sources of ideas, and the search results of the four double wheels. Those
  results are about the machine (`FOUR_DOUBLE_WHEELS_HANDOFF.md`); they bear on the model only through J5 and J6.
