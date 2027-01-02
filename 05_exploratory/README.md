# 05_exploratory: the base

> **The base of the model, in the owner's sense: not yet joined to it.** The owner, 2027-01-01: "The whole idea is the same as what the model is and I have
> just been working on the base." And on the label "not part of the model": "I meant that as not actually joined with it yet because it was still being
> worked on but it's purpose was always there."
> No model result depends on anything here. How the joining will be tested: `JOINING.md`.

**"Base" here** means the owner's foundation: 0, 1 and 2 (what is, what isn't, the difference), built up into a construction and a machine. The model's
documents use "base" for something else: the arena under the fibre, whose existence is the model's largest open question (`00_START_HERE/README.md` §9).
Whether the first gives the second is a question, not an assumption (`JOINING.md`, J9).

## Where to start

| read | for |
|---|---|
| `THE_CONSTRUCTION.md` | the construction on one page, in the owner's words: line, cross, double, full; a whole and its inversion |
| `CHECK_IN.md` | the state of the record on 2027-01-01: every printout run again, the record checked against git, the 23 pre-registered tests and their misses |
| `JOINING.md` | what already meets the model, and the tests still to run before anything here is joined |
| `FOUR_DOUBLE_WHEELS_HANDOFF.md` | the four double wheels, written for an outside cross-check |
| `TRIAD_CHAIN_NOTE.md` | the full working, in date order, with every correction kept in place |

## How the work is done

- The ideas, the construction and the questions are the owner's. This side (the AI assistant) turns each into exact mathematics, writes down what should
  happen, checks it by script, draws it and records it.
- **Predictions first.** Since commit d371e50, each test's predictions, with what would count as a miss, were committed before any run. Misses are kept.
- **Records by adding.** Wording is added to, not deleted. Corrections, by the owner or by this side, stay where they were made.
- **Known mathematics is credited** where used. Nothing is claimed as new until the literature has been properly checked.
- **Tools.**
  - `rerun_all.py` runs every script with a saved printout again and compares the two.
  - `record_check.py` checks the written record against git.
  - The repository's own checker is `00_START_HERE/check_consistency.py`.
- **Files.** Each script is named for what it tests, and its printout sits beside it under the same name with "output" added. A printout kept from a first
  run, before a fix, has "output_first". Each picture has its own picture script.
