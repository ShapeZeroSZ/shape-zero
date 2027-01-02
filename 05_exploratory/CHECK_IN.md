# Check-in, 2027-01-01

> **NOT PART OF THE MODEL.** Exploratory. Asked for by the owner (2027-01-01): "I should probably have you write it up and commit it to the repo. We kept solid records
> until now so a check in is in order." Tools: `rerun_all.py` (printout `rerun_all_output.txt`) and `record_check.py` (printout `record_check_output.txt`), both new,
> and the repository's own checker, `00_START_HERE/check_consistency.py`.
>
> **Added 2027-01-01, after this check-in's commit (acd216d).** The owner: "The machine work was for the base of the model. I meant for that work to be
> committed." And: "I probably meant ok that it could be labeled as not part of it but I meant that as not actually joined with it yet because it was still
> being worked on but it's purpose was always there." **This check-in read the folder as standing apart from the model** ("nothing here is part of the
> model", below). That was this side's misreading. The label means not yet joined; the purpose was always the base of the model. The tests that would
> join them: `JOINING.md`. `record_check_output.txt` is kept as printed for this check-in; `record_check.py` gives the present state.

## What this folder is

From 2026-12-31 to 2027-01-01 the owner built a construction of their own and a machine out of their six arrangements of 0, 1 and 2.
- **The construction:** line, cross, double, full; a whole and its inversion.
- **Method, each time:** the owner gave an idea; this side turned it into exact mathematics, wrote down what should happen, checked it by script, drew it and recorded it here.
- **Records:** the construction on one page is `THE_CONSTRUCTION.md`; the working, section by section, is `TRIAD_CHAIN_NOTE.md`.
- **Model untouched:** nothing here is part of the model, and no model document was changed.

## The record, checked

| check | result | tool |
|---|---|---|
| every saved printout, run again in a throw-away copy of the folder | **78 of 78 the same, line for line**: the 77 of the tests and 1 written for this check-in (lines giving running time aside) | `rerun_all.py` |
| commits named in the documents and script headers | 23, all exist | `record_check.py` |
| pictures shown in the documents | 36, all exist | `record_check.py` |
| scripts named in the documents | 84, all exist | `record_check.py` |
| commits that committed predictions before a run | 23; **not one line of those predictions has changed since**; none of the 23 holds a result of the test it registers | `record_check.py` |
| files outside this folder changed in this phase | **none**, in 140 commits (110 in this folder, 30 regenerating the claim index) | `record_check.py` |
| the repository's consistency checker | CLEAN | `00_START_HERE/check_consistency.py` |

Two things the record check first flagged turned out not to be faults. The script now tells them apart, as its header says.
- **A usage line** (`crossed_machine_test.py`) was changed when a mode was added. It is not a prediction.
- **Commit e03d727** committed the predictions for `zero_alone_test.py` together with a bug-fixed re-run of `emerge_test.py`. That test had been registered earlier, in aac0b3c.

## What was found, in short

The full list is the table "What stands" in `THE_CONSTRUCTION.md`.

- **The construction, as mathematics, is doubling by the Cayley–Dickson rule.** Everything checked about it is known mathematics.
  - The owner predicted a √2 stretch for each doubling past 8 parts. It came out as a hit, and was then proved for every size; it turned out to be known since 2009.
- **The machine is a reversible general computer built from the six arrangements**, one of the owner's ideas at a time:
  - rows that compute by passing, workers that write, pages that select workers, running everything backward, a three-step clock, healing, one wheel of 36 with each negative opposite, smooth mixing, all in one machine;
  - each part is a known method (Fredkin, Bennett 1973, Nakamura 1974, Barrington 1989, Cook 2004; credited where used);
  - it can compute anything an ordinary computer can, and no faster.
- **Given the equation's turn, with settling by the square only at the end, the machine follows quantum rules.**
  - What it reproduced: parted partners score 2√2, Grover's search, Long's search made exact with a smooth turn.
  - What was put in by hand is listed in each section. Two such things were later read off the construction itself:
    - the square rule, from a whole split in three, given that chance goes by amount alone;
    - a parted pair as one thing, from the 8-part numbers with one key held.
- **The program imitates quantum rules and saves nothing by it.** Fewer looks would be a real saving only where nature holds the ways; here the program carries them all, at a cost that doubles with each page.
- **Nothing here is evidence about the world.** The readings from religion, astrology and astronomy that suggested tests are kept as the sources of ideas, not as evidence.

## The 23 tests with predictions committed first

| commit | test (section or file) | outcome |
|---|---|---|
| d371e50 | Two figures in the grid (`TWO_FIGURES_PREDICTIONS.md`) | the owner's pull: **miss**; this side's push: met by the end, not at every moment, so not as written |
| 649e1f2 | Running by itself (`RUNS_ITSELF_PREDICTIONS.md`) | keeps going, all six matter: hits; not noise, lasting pieces: **misses** |
| 197319c | Ruling over disorder, fed by noise (`NOISE_PREDICTIONS.md`) | four of four hit |
| aac0b3c | Out of noise (`EMERGE_PREDICTIONS.md`) | four hits; many times over: **half missed** (a large field yes, a small one no); a counting bug fixed after the first run |
| e03d727 | Out of 0 (`ZERO_ALONE_PREDICTIONS.md`) | three of three hit, two narrowly |
| c531e8e | The row computes by itself | hits; some rows sampled, not all tried |
| fbe9591 | Feeding each answer back in | hits |
| 365026f | Workers that write and stay the same | all hit |
| ec00f52 | Pages that pick the next worker | hits |
| 7af0a45 | Everything backward once | hits |
| 86cb443 | Keeping time with the three-step clock | hits |
| dfb80df | Healing a knocked clock, and workers carried by workers | hits; the chains are true by construction, and were changed after the first run |
| 33a4af9 | Twelve points, three workers from each | hits; one surprise, not explained |
| f466091 | One wheel of 36 for every job | **miss**: without workers sent by "no", half the rules are out of reach |
| 9b2613f | Opposite is the negative | hit |
| 2bb9e00 | A smooth wheel | **miss**: settling once a turn still found every rule, many by a hair |
| 3578122 | The whole machine | **miss**, on the good side: with a knock every 1,000 wakings it did better than predicted |
| 2e26eaf | Parted partners | hits; a sign error in the scoring was fixed after the first run |
| 518cdd7 | The square rule, and Ezekiel's wheel | as expected |
| ffc1db6 | The crossed wheel in the machine | **miss**: 18 of 20 runs unharmed by knocks, at least 19 predicted |
| cab5009 | Four wheels, one try | all hit |
| dc40e9e | Four double wheels side by side | all hit |
| 841fa21 | The smooth wheel, four tries in a row | all hit; a loose guess **missed** |

- **Misses.** 8 of the 23 had at least one miss (counted by hand from the sections). Each is recorded where it happened; none was removed.
- **Many predictions were worked out on paper from known results.** Those hits check the sums and the code, not nature.
- **Before d371e50 nothing was committed first.** The first day's note says so in its header, and the expected answers of `crossover_test.py` were written in the script but not committed separately.
- **Added 2027-01-01, after this check-in.** Two more tests had their predictions committed first: 878b9f8, the D8 rung's second generator (14 of 14 hit),
  and d553222, the bound reached in Wu and Duan's own box (all hit; `FOUR_DOUBLE_WHEELS_HANDOFF.md` §5). `record_check.py` now counts 25.
- **Added 2027-01-01.** And 01d6feb, J1 of `JOINING.md`: the construction's tables against the model's (all hit). `record_check.py` counts 26.
- **Added 2027-01-02.** And e7681bf, J2 of `JOINING.md`: the √2 against the model's D16 stretch (all hit). `record_check.py` counts 27.
- **Added 2027-01-02.** And 7941cb3, J4 of `JOINING.md`: running backward with the keys reversed (all hit). `record_check.py` counts 28.
- **Added 2027-01-02.** And f90c8aa, J5 of `JOINING.md`: the crossed wheel against the model's D4 rung (all hit). `record_check.py` counts 29.
- **Added 2027-01-02.** And ca81057, J3 of `JOINING.md`: the owner's three against the model's three roles, on this side's definition (all
  hit). `record_check.py` counts 30.
- **Added 2027-01-02.** And two for J7 of `JOINING.md`, the square rule and the model's three colours: 156067e (most numbers **missed**, and a fault in the
  reading) and 4f75374, the same again with the fault mended (one check **missed**, the rest hit). The join does not pass. `record_check.py` counts 32.
- **Added 2027-01-02.** And one for J6 of `JOINING.md`, one try in the model's lattice: 23299e9 (four numbers **missed**, the rest hit). The join passes.
  `record_check.py` counts 33.
- **Added 2027-01-02.** And one for J9 of `JOINING.md`, how many directions stay open: 509cf73 (all hit; the formulas had been worked through first). The join passes.
  `record_check.py` counts 34.

## Corrections kept in place

- **Five first runs had a fault**, fixed and run again; both printouts are kept (`*_output_first.txt`):
  - a counting bug (`emerge`);
  - chains of a cheap kind (`heal`);
  - a sign error (`pair`);
  - a criterion added afterwards (`smooth`);
  - rule numbers read back to front (`whole_machine`).
- **Added 2027-01-02: a sixth,** J7's first run, which read the lump before it had come to rest. It was run again as a second script with its own predictions, and both
  printouts are kept (`who_picks_check_output.txt`, `who_picks_rested_check_output.txt`).
- **Misreadings and wrong statements by this side**, each recorded and corrected where it was made:
  - "four of those", read as four single wheels where the owner meant four whole machines;
  - three statements to the owner, corrected in the crossed-wheel section;
  - two earlier statements, corrected in "Workers that write";
  - retractions in the first day's note.
- **The owner's own corrections**, recorded as given: the ghost is not fainter, the middle is the focus, twelve characters by relative position, among others.

## What this check does not cover

- **Running again shows that the scripts still print what was saved**, not that they compute what the notes say. That was tested when each was written, with controls that could fail; it was not audited again now.
- **The readings in words** have had no second reader.
- **Old printouts.** The first-run printouts are not re-run: their scripts were changed, and git holds both versions.
- **Pictures.** The picture scripts print nothing. Each picture was looked at when it was drawn, not compared now.
- **Literature.**
  - Known results are credited where used.
  - One place says a bound was "shown here to be reached": Wu and Duan (2008) proved the bound for several machines asked at once and left open whether it can be reached.
  - Two web searches on 2027-01-01 found no later paper settling it, either way. It is not claimed as new until the literature has been properly checked.
  - Added 2027-01-01: a third search, an extended one, found nothing either. `bound_reached_check.py` then checked the construction in Wu and Duan's own
    box, which has no "ask nothing" slot: reached there too (`FOUR_DOUBLE_WHEELS_HANDOFF.md` §5). Still not claimed as new.

## The repository

- **This folder is not linked from anywhere.** It is named nowhere outside itself except in the claim index, which picks up every document. The start-here documents do not mention it, and adding a pointer would change model documents, so it waits for the owner.
  - Added 2027-01-01: the owner said yes ("Yes please"). The pointer is now a row in the directory map of `00_START_HERE/README.md` §4, and
    `record_check.py` reports that file as changed outside this folder.
- **Main is behind.** Before this check-in's own commit, this branch held 151 commits that main does not have, and main does not have this folder.
  - 11 of the 151 are model work from 2026-10-02 to 2026-11-13, among them Phase 2.1 answered by target (`04_scripts/session/d8_passivity_targets.py`) and the u(3) benchmark read at t = 300.
  - Main's last commit is from 2026-10-01.
  - Merging is the owner's call; no pull request has been opened.

## Turning it toward the repository (proposed, not run)

The owner (2027-01-01): "Let's turn it towards the repo for testing. Finding hidden things quickly isn't my goal."

**Where it meets the model.** `00_START_HERE/MODEL_SPEC.md` §9 and `03_current/BUILD_CHECKLIST.md` 2.1 leave one question open at D8: whether J-compatibility can be derived, or weakened to admit a second generator.

- **One key held is J.** Checked for this check-in (`two_key_moves_check.py`, using the model's own `04_scripts/session/d8_passivity_targets.py`):
  - the moves of `four_wheels_test.py` are the held key and moves by two other keys at a time;
  - together they are exactly the model's J-compatible turnings at D8, u(4);
  - a single other key is not among them.
  So the construction reads the model's J as "one key held". Known algebra. This is J as the model's D8 analysis takes it, multiplication by one unit; the J coded in `04_scripts/session/model.py` is not one in its present labelling (`00_START_HERE/PROVENANCE.md` §6ac).
- **Second half, a second generator: nothing new to test.** Because those moves are exactly the J-compatible turnings, "a flow built only from the construction's moves" is any J-compatible flow. Whether one of them does what the D8 rung's law does is the model's question as it stands.
- **First half, deriving J-compatibility: a candidate that can be tested.** The construction's three-step clock, run on the whole at 8 parts, always holds something still (`two_meets_three.py`).
  - **Proposed test:** do the couplings and turnings that keep step with a clock holding one key form exactly the model's classes, with J and after selecting a unit?
  - **How it could fail:** the clock may leave more freedom than J somewhere, for instance in the held key's own plane, or less.
  - **Scope:** it would move the premise rather than remove it. "Why a clock" would then be the premise, and which key is held would still not be picked.
- **The record.** Either result would be written in this folder first. A model document would change only after a report and the owner's word.
- **Not offered:** the model's largest open item, what fixes the fibre metric scale. The construction gives ratios only ("What is open" in `THE_CONSTRUCTION.md`).
- **Added after this check-in's commit (acd216d).** "Nothing new to test" above holds when J holds one key. A J that holds no single key is a different question, and it was taken up first, as this side's choice: `second_generator_test.py`, the section "The first test of the model" in `TRIAD_CHAIN_NOTE.md`.
