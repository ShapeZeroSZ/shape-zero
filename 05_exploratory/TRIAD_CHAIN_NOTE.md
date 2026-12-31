# Exploratory note: one rule, copied and mirrored

> **NOT PART OF THE MODEL.** Nothing here is a premise, result or prediction of Shape Zero, and no
> other document in this repository depends on it. No predictions were committed before these checks.
> The checks are run; the reading of them as physics has not been audited.

*2026-12-31. The starting equation, "copy", "mirror", "one sphere of spheres" and the stop are the
owner's. The answers marked (triad log) came from a separate session working on the owner's triad log
and were re-checked here. Script: `05_exploratory/triad_chain_checks.py`; output beside it.*

## Correction, read first

- **The chain stops at five copyings:** 32 = 16 + 16.
- **The 72 and the 240 (E₆ and E₈ patterns) are set aside.** They are known mathematics with no
  observation behind them here: they bring mirror families and 11 unseen states per family.
- Five is bounded on both sides by observation. With fewer there is no room for three colours and a
  weak pair together; with six or more, families and mirror families share a hand and cancel. This
  says where nature sits. **It does not say why**, and the chain did not predict it.
- Left turning minus right turning was tried as the source of handedness and **failed**.
- **Retracted (triad log, 2026-12-31):** that the third-turn new at 16 is "the right shape for
  families". Inside this construction it is, on the coloured parts, a third of a turn of the weak pair
  (see "A conflict found here"), so it cannot serve for families here.

## The rule

    start     Ψ₀ = ±1
    repeat    Ψₙ₊₁ = cos θ · Ψₙ + sin θ · Ψ′ₙ ℓ
    with      ℓ² = −1,  ℓΨ = Ψ*ℓ
    combine   (a + bℓ)(c + dℓ) = (ac − d*b) + (da + bc*)ℓ

The owner's equation is step 2 at θ = 45°, up to an overall turn: |2⟩ = (|0⟩ + e^(iφ)|1⟩)/√2.
The rule is the Cayley–Dickson construction (known). Sizes combine exactly up to 8 parts and fail
at 16. Without the mirror they already fail at 4.

## What five yes/no choices hold

Three choices for colour and two for the weak pair (**the 3 + 2 split is put in by hand**), even
fillings: 16 states with the charges of one family and a neutrino partner; odd fillings are their
opposites. ΣY = ΣY³ = 0, and the mixing number at the joined state is 3/8. Known: Baez and Huerta 2010.

## Answers (triad log), re-checked

**Q1. The hand.** Count the hand as a sixth yes/no and keep only an even total: 16 states of one hand
and their 16 opposites of the other. **Counting the hand in is by hand.** A filling and its opposite
are of different kind only for an odd number of copyings (3, 5, 7). One family, not three.

**Q2. Two different third-turns.**

| | parts left fixed (of 16) | mixes the two 8s |
|---|---|---|
| the one that first exists at 16 | 2 | yes |
| the triad's own | 4 | no |

Both keep the multiplication. They commute, and the new one commutes with all of colour.

**Q3. In print.** Five-bit code: Baez, Huerta 2010. The third-turn at 16 used for three families:
Gillard, Gresnigt 2019; Gresnigt, Gourlay, Varma 2023. The orbifold step: Dixon, Harvey, Vafa,
Witten 1985. *(References as supplied; not looked up again here.)*

**The turns that keep the multiplication** have dimension 3, 14, 14, 14 at 4, 8, 16, 32 parts. They
hold colour (hold one unit still: 14 → 8). They do not hold the weak pair's turning.

## Where the weak pair's turning can come from

Sixteen parts are two 8s, a + bℓ. Look for turns that keep **sizes**, not the multiplication, and that
commute with colour.

- On the 12 coloured parts these are u(2), dimension 4: **one** weak-type su(2) and one phase, and no
  more. On the 4 uncoloured parts there are 6. In all, 10.
- One su(2) acts on both kinds at once: it **turns the two 8s into each other**. It commutes with
  colour, and all 16 parts sit in pairs under it: three colours and one uncoloured, the pattern of a
  quark pair and a lepton pair.
- It is the turning of θ and φ in the last blend. **The weak pair would be 0 and 1 again**, one
  level up: the first 8 and its copy.
- **It needs the held turn.** Without one (commuting with all of g₂) only dimension 2 is left and
  there is no su(2). The same held unit gives colour and allows the pair.

**By hand in this:** asking the turning to commute with colour, which is what keeps three and two
apart; using the same su(2) on coloured and uncoloured parts; ignoring turns that keep sizes but do
not commute with colour (there are many).

**Not explained:** why only one hand feels it. The 16 parts hold only paired states; the partners that
do not feel the weak force have no place in them. [Answered in part below: they are in the other 16.]

**A conflict found here.** On the coloured parts the third-turn that is new at 16 **is** a third of a
turn of this same su(2). It does not commute with the su(2) as a whole. So in this construction one
cannot use that third-turn for families *and* this su(2) for the weak force as independent things.
Whether this touches the published three-family models was not checked; their set-up differs.
[Added 2026-12-31: Gresnigt, arXiv 2601.07857, avoids it by *defining* the forces as what commutes with
the S₃, in ℂℓ(10). Title and abstract checked; the paper itself was not read here.]

**A lead.** The 16-part algebra's own multiplication by the held unit acts on the coloured parts as the
third direction of the pair's turning. So holding that unit also singles out one weak direction there,
though not on the uncoloured parts.

## Status

| | |
|---|---|
| known mathematics | the rule; the mirror; 16 + 16; the dimensions; both third-turns |
| put in by hand | 3 + 2; the hand; the held unit; commuting with colour; the phase that sets the charges; stopping |
| missing | three families; what holds the unit; what tips the last mirror; matter over antimatter; strengths; masses; any rule for change |
| failed | left minus right as the source of handedness |
| retracted | the third-turn at 16 as the source of families, inside this construction |

## The last mirror, 16 → 32 (triad log's test; re-checked here with separate code)

The expected answer was written in the triad log before that run. It was not committed in this
repository.

1. **Passes.** The pair's turning can act on one 16 only. It still closes, and it commutes with colour.
2. **The missing partners are there.** The other 16 holds exactly the eight that ignore this turning,
   6 coloured and 2 uncoloured. With one phase added **by hand** the charges are 2/3 (×3), −1/3 (×3),
   0 and −1 on **both** sides.
3. **Nothing picks a side.** The other 16 has an equally good weak turning of its own, and swapping the
   two 16s exchanges them. Known shape: Pati and Salam 1974.
4. **A turning that respects the last copying must act on both 16s.** This holds whether "respects"
   means commuting with x → xℓ or with x → ℓx.

**What 4 does and does not say.** If the weak force acts on one hand only, the last mirror is not exact.
The triad log called these "the same statement". **Checked: only that one direction holds.** The mirror
can also be uneven while the weak turning still acts on both 16s, for example through a phase that
acts on one 16 only. So finding something that tips the mirror would not by itself give a one-handed
weak force; it has to tip the weak turning.

**Where it stops.** The chain has no rule of change, so nothing in it can tip the last mirror.

## Open, being worked on in the triad log

Can the lowest state be uneven by itself? By point 4 as corrected, a useful answer has to show the
unevenness in the weak turning, not only somewhere.
