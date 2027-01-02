# Two figures in the grid: predictions, committed before any run

> NOT PART OF THE MODEL. Exploratory. Script: `two_figures_test.py`. Not run in any form before this commit.

**Question.** Two things are set down at rest in this repository's grid of places. Do they move toward each other, apart, or not at all?

| | the owner (2026-12-31) | this side |
|---|---|---|
| direction | **"They're pull at each other"**: toward | apart |
| fall-off with distance | not stated | much faster than gravity's: only where they overlap |

**Why this side expects "apart":** in the adopted force a place that is more filled is stiffer, and an earlier result (PREMISE_LEDGER C51) had packets pushed
away from denser regions.

**Marks**
- **PULL (the owner's hit):** at every separation where the movement is more than 100 times the movement of one alone, it is toward the other, in 1 and in 3
  directions, with and without the held turn.
- **PUSH (this side's hit):** the same, away.
- **Like gravity:** PULL, and in 3 directions the step-by-step power of distance lies between −1.5 and −2.5 throughout.
- **Instrument:** the softening well, which is not the model, must show the opposite direction. If it does not, no verdict.

**What this does and does not test.** It tests the owner's guess in the model's existing rule for how places affect each other. The construction (line, cross,
double, full) does not yet have a rule of its own for that, so a miss is a miss for this rule, not for every rule the construction might be given.

---

# Result (added after the run; predictions above unchanged, commit d371e50)

Output: `two_figures_output.txt`. Edge check, added after the run: `two_figures_edge_check.py` and its output.

| | verdict |
|---|---|
| the instrument (softening well shows the opposite sign) | **works**: toward, at every separation, by the end |
| **PULL** (the owner) | **MISS**: by the end of the run the two are further apart at every separation, in 1 and 3 directions, held turn on or off |
| **PUSH** (this side) | **by the end, yes at every separation; not at every moment**: with the held turn on, the things wobble and briefly move toward each other. As written, the mark did not allow for that |
| **like gravity** | **no**: away, not toward, and it dies much faster than gravity |

- **Fall-off in 3 directions** (held turn off, less the edge effect), step by step from 6 to 16 apart: powers of about −2.6, −4.3, −5.2, −6.0. Gravity is −2
  throughout. They affect each other only where they overlap, and the reach grows only because each one spreads.
- **Edge effect.** At 14 and 16 apart in 3 directions the raw late numbers turn toward (+). One thing alone at the same place shows the same drift, because it
  spreads to the edge of the box. Taken off, the movement is away there too.

**Reading.** In this repository's rule a fuller place is stiffer, so things leave each other. The softening well pulls, but it is not the model and nothing
derives it. The owner's construction has still not been given a rule of its own for how two figures act on each other; this miss is for the model's rule.

