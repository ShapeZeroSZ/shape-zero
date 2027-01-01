# The four double wheels: a write-up for cross-checking

> Part of **the base**, the owner's work on the foundation of the model. **Not yet joined to the model** (the owner, 2027-01-01): no model result depends on it.
> Everything here runs on an ordinary computer, which imitates the quantum steps. Nothing was run on quantum hardware.
> Written 2027-01-01 so that someone outside the project can check it. Every number below is printed by a script named beside it. The five scripts were run
> again on 2027-01-01 with `rerun_all.py`, which compares each new printout with the saved one: `RERUN  5 printouts: same 5`.

**Who did what.** The questions are the owner's:
- "4 of the double wheels like in Ezekiel"
- "They run in parallel"
- "I feel like it should only take 1 try"

The build, the predictions and the analysis are this side's. "This side" is the AI assistant (Claude) working in this repository.

![four double wheels](four_double_wheels.png)

*Picture: `four_double_wheels_picture.py`. It repeats `four_at_once.png`, except that the right panel now shows the smooth wheel taking turns: 100 in a
hundred after four tries. The smooth run came after `four_at_once.png` was drawn, as the owner pointed out.*

## In short

- **The problem.** One thing is hidden in one of 32 drawers. Find it with as few tries as possible.
- **One double wheel** is a small machine built from the owner's parts: a wheel of 36 workers, with a crossed wheel of two quarter turns in its middle. It runs
  Grover's search (1996) on five pages. Its numbers match the textbook ones to the last printed digit.
- **Four double wheels side by side**, one try each, all at the same moment, cannot find the drawer for sure:
  - no four tries at once, however they are started and read, can pass **61.40** in a hundred;
  - the four double wheels, read together in the best way, get **57.76**;
  - four tries at once are sure only up to **11** drawers, and 32 drawers would need **14**.
- **The same four tries one after another** find it **100 in a hundred, for every drawer**, when every turn is the smooth 158.41° (Long 2001). With whole
  quarter clicks they find it 99.92 in a hundred. Three tries one after another can never be sure.
- **Known and new.** The bound behind "sure only with (N − √N)/2 at once" is known (Wu and Duan 2008). Those authors wrote that they did not know whether it can
  be reached. This side reaches it with a simple start state. **That is the point that most needs checking**, along with whether it is already in print.

## 1. The records' words in standard terms

| in the records | standard term |
|---|---|
| page (no, yes) | qubit (\|0⟩, \|1⟩) |
| drawer | one of the 2⁵ = 32 basis states of five qubits |
| size, amount | amplitude, probability (the amplitude's absolute value squared) |
| a look | one pass of the reversible circuit that asks "is this the drawer?" out (compute) or back (uncompute) |
| a try | one query to the phase oracle O_x \|j⟩ = (−1)^[j = x] \|j⟩: a look out, the sign, a look back. It counts as one query and two looks |
| the inner wheel A (the owner's equation at the equal split) | no → (no + yes)/√2, yes → (yes − no)/√2: the rotation R_y(π/2) |
| the crossed wheel B | no and yes keep their sizes and are turned against each other by a quarter: R_z(π/2) |
| the outer wheel of 36 workers | reversible classical gates; a job is which workers are marked to act |
| the return | uncomputation (Bennett 1973): every working page is blank again at the end |
| random waking, three-step clock, notes mended two against one | asynchronous scheduling with 3-state clocks (Nakamura 1974) and majority repair. With the clock the order of waking does not change the result; without it the search fails (§2) |
| settling by the square of the size | measurement by the Born rule, put in by hand |
| a round | one Grover iteration: the oracle, then the reflection about the start state |
| read together in the best way | the optimal joint measurement of the four machines' final states, across all four at once. It is computed, not built |
| ordinary machine | classical: k looks, then one guess, right with chance (k + 1)/32 |

## 2. One double wheel: the calibration

Script: `crossed_machine_test.py`. Predictions committed in ffc1db6, results in f0965e7.

**The setup.**
- Five places stand in a closed ring. Each holds one drawer page and two working pages.
- Places wake at random, and each waking moves one worker. An inner position turns a page by A or B, forward or back. An outer worker writes by its road.
- **The program.** A on all five drawer pages. Then each round:
  - the oracle: places 1 and 3 each check three drawer pages, and place 2 joins the two answers;
  - the sign is turned by two quarter clicks of B, and the checks are undone;
  - A backward on all five, the same sign-turn for "all no", and A forward on all five.
- The state is kept as a list of basis states, each with a complex amplitude: a state-vector imitation. Its cost doubles with each page.

| | predicted | found |
|---|---|---|
| found after 1 to 5 rounds, every drawer | 25.8, 60.2, 89.7, 99.9, 86.0, that is sin²((2k + 1) asin(1/√32)); working pages blank | the same to the last printed digit, all 32 drawers; working pages blank in every basis state; probabilities add to 1 within 2e-15 |
| settled at the end, after 4 rounds | | found 3,195 of 3,200 |
| without the crossed wheel B | no change | 99.92 (A twice and a swap make the sign). **This search does not need the second wheel** |
| without the minus | 3.1 | 3.12 |
| without the return | 16.4 | 16.39 |
| settling each page as soon as a job on it is done | 3.1; in 640 tries, 8 to 35 found | 12 found in 640 (1.9 in a hundred) |
| without the clock | under 50 on average (a guess) | 3.5 on average |
| a clock, hand or note knocked every 1,000 wakings | unharmed in at least 19 of 20 | **18 of 20: a miss.** 400 more runs: 398. Both harmed runs had a second knock on a place before the first was mended |

## 3. Four double wheels side by side: the claim

Script: `four_at_once_test.py`. Predictions committed in dc40e9e, results in 87aac2f. All predictions hit.

"Side by side" means four copies of the machine above. Nothing passes between them before the end. Each makes one try at the same moment, and then one
drawer must be named.

| the 32 drawers | found, in a hundred | how |
|---|---|---|
| four ordinary machines, one look each | 15.62 (two looks each: 28.12) | (looks + 1)/32 |
| four machines, the drawers shared out, 8 each; one drawer named | 19.53. The machine that has it is right 78.13, but nothing shows which machine that is | machine runs; sin²(3 asin(1/√8))/4 |
| one machine alone, one round | 25.83 | machine runs; sin²(3 asin(1/√32)) |
| four machines apart, the answer most of them give, ties by lot | 36.77 | each machine's answer chances from its runs; the vote computed exactly from them |
| four machines read together in the best way (one joint measurement across all four) | 57.76 | each machine's pages after its one try are the even spread with drawer x's sign turned. Two hiding places overlap by 7/8, so four machines overlap by (7/8)⁴ = 0.5862; best reading computed |
| **any four tries at once**, any start, any extra pages, any reading | **at most 61.40** | §4. Reached by asking about a random four-drawer set |
| one machine, four tries one after another, quarter clicks | 99.92 | machine runs, `crossed_machine_test.py` |
| **one machine, four tries one after another, smooth turn 158.41°** | **100.00 for all 32 drawers** (short of sure by 1.1e-15, rounding) | machine runs, `smooth_turn_test.py` (predictions 841fa21, results 29d4b80). The chance is computed from the machine's amplitudes; no sampled runs were made with this turn |

**The script's checks.**
- The machines: 128 runs finished with every working page blank, and the four machines gave the same pages.
- The rule of §4 on 1,000 random small machines: largest difference 3e-13.
- 200 random four-at-once machines: the best found was 61.33, and no reading could pass 61.33.

## 4. Why four at once cannot pass 61.40

In standard notation:
- N items, with x the hidden one.
- p queries are made in parallel, in one round.
- The start state is Σ_S \|S⟩\|φ_S⟩. Each register of S holds an item, or ∅ for "ask nothing". The \|φ_S⟩ are extra pages of any size.

1. **The rule.** After the queries the state is Σ_S (−1)^(n_x(S)) \|S⟩\|φ_S⟩, where n_x(S) is how many registers ask about x. Write w_S = ‖φ_S‖². Then
   ⟨ψ_x\|ψ_y⟩ = 1 − 2c_xy, where c_xy is the chance, under w, that exactly one of n_x and n_y is odd.
2. **Relabelling.** Relabelling the items changes no scheme's chance of success when every item is equally likely to be hidden. Average a scheme over all
   relabellings, with the relabelling held on an extra page. Its best chance of success cannot fall (read the relabelling, then undo it), and the overlaps
   become equal: G = (1 − a)I + aJ, with J the all-ones matrix, a = 1 − 2c̄ and c̄ = E_w[2k(N − k)]/(N(N − 1)). Here k is the number of items asked an odd
   number of times, so k ≤ p.
3. **Sure** means G = I, so c̄ = 1/2. Since 2k(N − k) ≤ 2p(N − p) for k ≤ p ≤ N/2, this needs 4p(N − p) ≥ N(N − 1), that is, **p ≥ (N − √N)/2**. Wu and
   Duan (2008) give this bound.
4. **Not sure.** For G = (1 − a)I + aJ the best reading is the square-root measurement. It is optimal for symmetric sets of states (Ban, Kurokawa, Momose and
   Hirota 1997; Eldar and Forney 2001). It succeeds with P(a) = [(√(1 + (N − 1)a) + (N − 1)√(1 − a))/N]², which falls as a grows from 0. For p ≤ N/2 the smallest reachable a
   is 1 − 4p(N − p)/(N(N − 1)). For p = 4 and N = 32 that is a = 17/31, so **P = 61.40**.
5. **Reached** by asking about a random set of p items, each once, all sets equally likely. That gives exactly that a. A random one of the 1,240
   four-drawer sets {a, b, c, a ⊕ b ⊕ c} gives it too (drawers numbered 0 to 31 in binary, ⊕ bitwise exclusive or): any three drawers lie in exactly one
   of these sets, so every pair of drawers is treated alike.

## 5. Sure: how many at once

- **Exact if and only if p ≥ (N − √N)/2**, for N ≥ 4. The bound is Wu and Duan's. Reaching it is this side's:
  - mix the random p-set (weight q) with a question that tells nothing (weight 1 − q);
  - choose q so that c̄ = 1/2 exactly;
  - the N pages are then orthonormal, and one measurement names the item.
- **Wu and Duan's box has no "ask nothing" slot.** In `four_at_once_test.py` "tells nothing" was that slot. `bound_reached_check.py` was written for this
  hand-off, coded separately, with its predictions committed first (d553222). It works in their box:
  - for even p, the question that tells nothing is item 0 asked p times;
  - for odd p, it is a random item asked once and item 0 the other p − 1 times. That tells at most one item apart, with c = 2/N.

| `bound_reached_check.py` | predicted | found |
|---|---|---|
| exact fractions, N = 4 to 60 | reached at the least p and at one more, for every N (so for every larger p too) | 57 of 57, and 57 of 57 |
| start states built as vectors on (C^N)^p, asked in every register: (N, p) = (4, 1), (6, 2), (9, 3), (11, 4), (13, 5), (16, 6), (18, 7), (20, 8) | length 1; Gram matrix the identity within 1e-12 | largest error 5e-15. (6, 2) is Wu and Duan's own example, reached with q = 15/16 |
| just below: (12, 4) and (32, 4), every 4-set equally likely | alike 1/33, best 99.78; alike 17/31, best 61.40 | the same |
| the most drawers 1 to 14 at once make sure | 4, 6, 9, 11, 13, 16, 18, 20, 22, 25, 27, 29, 31, 33 | the same; 32 drawers need 14 |

- **Every N from 4 up, on paper.** The p that satisfy 4p(N − p) ≥ N(N − 1) are those from (N − √N)/2 to (N + √N)/2. That stretch is √N ≥ 2 long, so it
  holds the least such p and the next one. At either, the random p-set alone has c ≥ 1/2, and the question that tells nothing has c = 0 or 2/N ≤ 1/2, so
  some q in [0, 1] gives exactly 1/2. A larger p is reached from p or p + 1, whichever has the same parity, by asking item 0 in each pair of extra
  registers, which changes no parity. The script checks the fractions for N = 4 to 60.
- **Entangled questions.** The random p-set is entangled across the p registers. Wu and Duan also treat questions that are not entangled, which need more
  (about 2N/3, by their account).

- **In print?** Wu and Duan wrote that they did not know whether the bound is tight, and gave a case that reaches it (N = 6 with 2 queries). Three searches on this side found no
  later paper that settles it: two standard searches, and one extended search on 2027-01-01. **Not claimed new.** The construction is simple. That makes it
  more likely to be known, or to hide a mistake.

## 6. What the owner asked: "it should only take 1 try"

- **One in four** is found in one try, always, by a single double wheel in one pass. `one_try_test.py` gives 100.00 for all four places. Four is the only
  number of drawers for which the plain search, in whole rounds, is exact (Diao 2010).
- **One in 32, one try:**
  - one double wheel: 25.83;
  - four double wheels at once: 57.76;
  - any four at once: at most 61.40.
- **One in 32, four tries one after another:** 100 in a hundred with the smooth turn, 99.92 with quarter clicks. Three tries one after another reach at most
  89.69 by any method (Zalka 1999).
- **Why order matters.** In a row, each try turns the whole a little further, so the chance grows with the square of the number of tries. Side by side, each
  try turns only its own machine. Zalka showed that as N grows, several machines at once do no better than sharing the drawers out.

## 7. What is put in by hand, and what is not built

- It is an imitation: every basis state is kept at once, so the cost doubles with each page.
- Put in by hand:
  - settling by the square of the size;
  - that exactly one thing is hidden;
  - when to stop.
- Computed, not built from workers:
  - reading the four machines together;
  - the best start for four at once (61.40).
- The crossed wheel B is not needed for this search, only for complex phases.
- Not to be confused with `four_wheels_test.py`. That was an earlier reading of "four wheels" as the four wheels of one 8-part number (two pages held as one
  pair), and the owner corrected it: they meant four double wheels.

## 8. To reproduce

    git clone https://github.com/ShapeZeroSZ/shape-zero
    cd shape-zero && git checkout claude/hierarchy-premise-non-isolation-awi0dp      # not on main yet
    cd 05_exploratory
    python3 four_at_once_test.py       # about 12 s here; compare with four_at_once_output.txt
    python3 bound_reached_check.py     # under 1 s; compare with bound_reached_output.txt
    python3 one_try_test.py            # a few seconds
    python3 smooth_turn_test.py        # about 10 s
    python3 crossed_machine_test.py    # under half a minute; with the word again, the 400 extra knock runs

- Needs Python 3 with NumPy; `smooth_turn_test.py` also needs SciPy, and the pictures need Matplotlib.
- Run the scripts from `05_exploratory`, because they import one another. The double wheel is built in `crossed_machine_test.py`, on top of
  `whole_machine_test.py`, `wheel_test.py`, `select_test.py` and `row_computes_test.py`.
- `rerun_all.py` runs every saved printout in the folder again and compares the output.

## 9. Questions for whoever checks it

1. §4, steps 1 and 2: are the rule and the relabelling argument right, including with extra pages?
2. §4, step 4: is the square-root measurement optimal for these symmetric sets, so that 61.40 and 57.76 are the true best values?
3. §5: is the simple mixture right in Wu and Duan's box? Is it already in print, in their paper or later?
4. §3: is (7/8)⁴ the right overlap for the four machines after one try each?
5. §3: the vote (36.77) breaks ties by lot. Is that computed right?
6. §2: does the machine do what it says? In particular: A is R_y(π/2); one try is one query (two looks); and the working pages are blank at the end.
7. Is the comparison with ordinary machines fair? It counts looks, and one try is two looks.

## Files and record

| file | what |
|---|---|
| `four_at_once_test.py`, `four_at_once_output.txt` | the four double wheels side by side (predictions dc40e9e, results 87aac2f) |
| `bound_reached_check.py`, `bound_reached_output.txt` | reaching the bound in Wu and Duan's box (predictions d553222) |
| `crossed_machine_test.py`, `crossed_machine_output.txt` | one double wheel (ffc1db6, f0965e7) |
| `smooth_turn_test.py`, `smooth_turn_output.txt` | four tries in a row made sure (841fa21, 29d4b80) |
| `one_try_test.py`, `one_try_output.txt` | one in four in one try (cab5009, b94ce04) |
| `four_double_wheels_picture.py`, `four_double_wheels.png` | the picture above |
| `TRIAD_CHAIN_NOTE.md` | the full record, in date order, sections "The crossed wheel in the machine", "Four wheels, one try", "Four double wheels side by side" and "The smooth wheel, four tries in a row" |

**Sources.** Grover 1996 (quant-ph/9605043). Zalka 1999 (quant-ph/9711070). Wu and Duan 2008 (arXiv 0709.3627, Phys. Rev. A 78, 012303). Long 2001
(quant-ph/0106071, Phys. Rev. A 64, 022307). Høyer 2000 (Phys. Rev. A 62, 052304). Diao 2010 (arXiv 1010.3652). Bennett 1973. Nakamura 1974. Ban,
Kurokawa, Momose and Hirota 1997. Eldar and Forney 2001. Giles and Selinger 2013 (arXiv 1212.0506).
