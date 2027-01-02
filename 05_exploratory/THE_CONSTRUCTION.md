# The construction

> **NOT PART OF THE MODEL.** Exploratory. The construction is the owner's; the mathematics in it is known. Working, checks and
> failures are in `TRIAD_CHAIN_NOTE.md`.
>
> **Check-in (2027-01-01):** `CHECK_IN.md`, with every saved printout run again, the written record checked against git, and where this meets the model's open questions.
>
> **Added 2027-01-01, after the check-in: "not part of the model" means not yet joined.** The owner: "I meant that as not actually joined with it yet because
> it was still being worked on but it's purpose was always there." The purpose is the base of the model. How the joining will be tested: `JOINING.md`. The
> folder's front page: `README.md`.

![the construction](construction.png)

**In the owner's words (2026-12-31): "what is, what isn't, and the difference between them."**

## In order

1. **A line**, 0 at one end and 1 at the other.
2. **A cross.** The second line is as far from 0 as from 1. Its end is **the 2**, the equal blend of both. *It has to start this way:* on
   the line alone there is only the jump from 0 to 1, and nothing between.
3. **Keep doubling** the lines until the circle is **full**.
4. **Flip it sideways.** Edge on, the circle is a line again. Cross it, double it, fill it: a solid sphere.
5. **Full, with no room left inside, it splits** into itself and its inversion, still joined at the middle. Two joined spheres are a new
   0 and 1: **a new line**.
6. **Cross it, double it, flip it, fill it**, and so on.

Every level is the same four moves: **line, cross, double, full.** Between levels it flips or splits.

**It is numbers and space at once:** each doubling is a √2, and each uses up room.

**Why it goes on:** "after having a new whole I'm missing the 2 and have to keep adding it but the act of adding it creates a new 1."

**What it is for (the owner, 2026-12-31):** **"It's doubling to stay what it is."**

**How it stays (the owner, 2026-12-31):** "It can run forward and backwards through itself." And: "it could go as far as it wants, it's a potential."

## As an equation

    |2⟩ = ( |0⟩ + e^(iφ) |1⟩ ) / √2                         the cross; φ is the flip
    next = cos θ · whole + sin θ · other ℓ,   ℓ x = x⁻¹ ℓ      the whole doubled by its inversion

Read with the owner's "ghost": the first term is the old self, left where it was; the second is its inversion; ℓ is a turn into a direction that was not there before.

**Corrected by the owner (2026-12-31): "The ghost can't be fainter otherwise there's no need to double. It ends."** So at the equal split the rule is, undivided,

    next = whole + inversion ℓ

The old self stays at full strength, 1, and the whole grows by √2 in size, twice in amount, at each doubling. Dividing by √2 each time, as written further up, keeps only the shares; it is the same state seen as parts of 1.

**A variant (2027-01-01), proposed on this side when the owner asked how the equation would have to change for the √2 and √3 systems to be equal.** Building stays as it is. Combining two things becomes, at 8 parts,

    x ⋆ y = τ(x̄) · τ²(ȳ)          both inverted; τ is the three-step clock: one step on the first, two on the second

It then is the system of 3 × 3 tables. It gains *three alike* and "through another and back" exactly, and loses the plain 1. Not adopted: whether the construction should combine this way is the owner's to say. `changed_equation_check.py`

## What stands

| | status | script |
|---|---|---|
| The cross is where turning begins: twice a quarter turn is the opposite | known | `von_neumann_check.py` |
| Doubling the lines never quite finishes; what is missing at each step is what builds the circle (√2 over and over gives π) | known, checked | `calculus_check.py` |
| Only 3 independent lines fit in one sphere; a fourth needs a second sphere | known, checked | `drawing_check.py` |
| A whole can run forward and back **through itself** and return exactly, at every size tried (to 64 parts) | the owner's words; known, checked | `through_itself_check.py` |
| What a whole does **to something else**, its inversion undoes at 1, 2, 4, 8 parts and not at 16 | known, checked | `inversion_check.py` |
| Past 8, the largest stretch is √2 for each doubling | **the owner's prediction, then measured to 128 parts, now proved for every size** (`ROOT_TWO_PROOF.md`; known since 2009, Biss and others) | `root_two_check.py`, `root_two_proof.py` |
| Doubling a whole into its own gaps, with balls √2 apart, fits exactly at 8 directions and leaves no room for a third | known, checked | `room_check.py` |
| The old self stays in the whole unturned and at full strength, and the whole grows √2 each doubling (as shares of 1: the old self is √2 less each time) | follows from the equation, checked to 128 parts | `full_ghost_check.py`, `ghost_equation_check.py` |
| A three-step clock (x to y to z and back to x) runs in **every** combination at 4 and 8 parts, and only in some from 16 on | the owner's requirement; known, counted | `clock_check.py` |
| Label each direction by is / isn't, one question for each doubling: two directions multiplied give the one where they differ, up to a sign | known, checked to 32 parts | `difference_check.py` |
| At 8 parts, *is / isn't / difference*, played either way, with the clock kept in every combination, leaves **one** set of numbers: all settings that work differ only by reversed keys | the owner's three requirements; known, counted | `both_ways_check.py` |
| Only at 8 parts do the threes overlap in every direction (each two share exactly one key) and behave as ones themselves: 7 keys, 7 threes | the owner's words; known, counted | `overlap_check.py` |
| From 4 parts on, *difference* and *does the order matter* are together enough to compute anything a computer can; at 2 parts they are not | the owner's proposal; known logic, checked | `compute_check.py` |
| The six arrangements are six ways of sending three things on, and deciding where to send is enough by itself to compute anything | the owner's proposal; known logic, checked | `routing_check.py` |
| From a single 0, "the whole, then its inversion" gives a sequence that is wholly ordered read straight, and passes as noise read at the square places | the owner's claim that 0 causes both; known theorem, checked | `zero_alone_test.py` |
| At 8 parts doubling meets threes: the same eight, used with the inversion and a three-step clock of the whole that holds one three still, is the system of 3 × 3 tables (√3) | the owner's "√2 equals √3", read this way; known, checked | `two_meets_three.py` |
| A row of the six arrangements, moving and turning one another, computes every yes/no rule of three inputs with nothing touched after the start; the 4-part keys manage 16 of 256 | the owner's "reactive computer"; worked out on paper, then predicted and checked | `row_computes_test.py` |
| Unchanging workers can write answers that are themselves read as the next question, without end: not with arrangements of three or four things; with the 60 even arrangements of five, yes | the owner's "the ones that do the work are consistent"; worked out on paper, then predicted and checked (the reason is known) | `workers_write_test.py` |
| With written pages selecting which worker goes (a worker, or the 0), the six arrangements are enough, and every worker comes home unchanged; the timetable is still set from outside | the owner's "it selects writers for it"; predicted, then checked | `select_test.py` |
| Run backward once, last to first, every working page is blank again and the kept answer stays; the pages can be used again | the owner's "returns at the end", matched on this side to a known method (Bennett 1973); predicted, then checked | `return_test.py` |
| A three-step clock in each place keeps the whole machine in time with no common beat; two steps or none fail; the order of workers within one job is still set from outside | the owner's three-step clock; predicted, then checked; known method (Nakamura 1974) | `keep_time_test.py` |
| With clock and two neighbours' notes, two against one, a knocked clock is put right; with one neighbour it is noticed but not put right | asked by the owner, the notes added on this side; predicted, then checked | `heal_test.py` |
| Any worker can be carried by a chain of three, and each of those again, with the same work at every size (built in, not arising by itself) | the owner's chains of workers; true by construction, checked to 3,888 | `heal_test.py` |
| Three workers leaving every filled place, a mark met twice cancelling: the starting figure comes back whole as 3, 9, 27 copies, each point's origin intact; true of any starting figure, not only the twelve | the owner's twelve points and three workers, the directions and combining chosen on this side; predicted, then checked (known) | `twelve_test.py` |
| Twelve points with three workers each are 12 different characters and 36 different workers by relative position alone, once one tip is first; marking the middle does not do it | the owner's twelve characters; counted | `twelve_characters_check.py` |
| One wheel of 36 workers, always in the same order, does all 256 rules of three inputs within two turns; a job is only which of them are marked to act; without workers sent by "no", half the rules are out of reach | the owner's lead from the 36 decans; predicted, then checked, with one miss | `wheel_test.py` |
| On the wheel of 36, if every character faces its negative straight across, a single turn does all 256 rules, for every one of the 46,080 such wheels; next to each other, only 60% of wheels manage it | the owner's "opposite is the negative"; predicted better, then every case tried | `opposite_test.py` |
| A character and its shadow make one: exactly one of the two is awake for any page. With side workers mixing 2/3 and 1/3 the wheel still computes exactly if it settles after every worker, and less surely the longer it waits; best with the shadow opposite | the owner's mixing and shadow, the shares chosen on this side; predicted, then checked, with one miss | `smooth_test.py` |
| The parts run together as one machine: wheel of 36, shadows across, mixing and settling, selecting, three-step clock, healing, and the return; 20 different jobs right and every page blank after, 20 of 20; an altered page is not mended | the owner's ingredients, the joining done on this side; predicted, then checked, with one miss | `whole_machine_test.py` |
| Two parted partners: the machine as it is scores 2, the most for any ordinary machine; with the equation's turn in the mixing, 2√2, the most for quantum physics. Settling by the square of the size, and the pair being one thing, are put in, not derived (*added later the same day:* the second is now read off at 8 parts, see the row on four wheels) | asked by the owner; predicted, then checked; known physics | `pair_test.py` |
| If the chance of an answer depends only on its amount and the whole can be split in three, the chance must be the size squared; splits in two do not force it | asked by the owner, proved on this side; known in a stronger form (Gleason) | `SQUARE_RULE.md`, `square_rule_check.py` |
| One wheel reaches a circle; two crossed at right angles reach the whole sphere, smoothly or by eighth turns | the owner's lead from Ezekiel, read on this side; known geometry, checked | `crossed_wheels_check.py` |
| With the equation's turn built into the machine and settling only at the end, one thing hidden in 32 drawers is found in 8 looks with 99.92 in a hundred, for every place; an ordinary machine reaches at most 28.1. It fails without the minus, the return, the clock, or settling last; the second, crossed wheel is not needed for it | asked by the owner; known method (Grover 1996); predicted, then checked, with one miss (knocks); an imitation, not a saving | `crossed_machine_test.py` |
| One wheel is the numbers of 2 parts, two crossed wheels those of 4 parts. In a game with two pairs prepared apart, two wheels reach 8.485; one wheel reaches the same only with one page shared by all, which nobody could be allowed to read | predicted, then checked; known physics; whether nature needs the second wheel is disputed | `two_wheels_score.py` |
| Something hidden in one of four places is found in one try, always; with 8, 16 and 32 places one try gives 78, 47 and 26 in a hundred. Four is the only case where it is certain | the owner's "it should only take 1 try"; predicted, then checked; known (Grover 1996, Diao 2010) | `one_try_test.py` |
| A number of 8 parts with its newest key held is two partners held as one thing: four wheels, one partner turned by the keys of the whole, the other by those of its inversion. The plain number 1 is a perfectly joined pair, score 2√2. Whole and inversion part completely only at the equal split. At 16 parts this way of making partners ends | the owner's four wheels and "splits into itself and its inversion", read on this side; predicted, then checked; the group is known | `four_wheels_test.py` |
| Four double wheels side by side, one try each, on 32 drawers: no machines trying at once can pass 61 in a hundred (the four read together: 58; apart: 37); four at once are sure only up to 11 drawers, and 32 need 14 side by side. The same four tries one after another: 99.9 | the owner's four double wheels in parallel; predicted, then checked; the limit known as a bound (Wu and Duan 2008), shown here to be reached | `four_at_once_test.py` |
| With the inner wheel turned smoothly, 158.41 degrees instead of whole clicks, four tries one after another find the thing hidden in 32 drawers always: 100 in a hundred, every drawer. Whole quarter or eighth clicks never make it sure (at best 99.92 and 99.95), and three tries never can | the owner's smooth wheel; predicted, then checked, one guess missed; the turn known (Long 2001), eighth clicks never exact (Giles and Selinger 2013) | `smooth_turn_test.py` |
| Turned toward the model: the D8 rung's second generator, which the model records as forbidden by J-compatibility, is forbidden only when J holds one key. A J that holds no single key (the whole turned by one key, the inversion from the other side) admits both at every angle. The model's own lattice J can be relabelled into one, keeping its orientation; the model's lattice then carries the rung's frequencies (0, 2, 2 sin(θ/2)) and keeps its handedness. The price: of G₂ only u(2) survives, against su(3) with a held key | this side's test of the model; predicted, then checked, 14 of 14; no model document changed | `second_generator_test.py` |

All scripts are in this folder; `construction_picture.py` draws the picture.

## What is assumed

- That being full makes it split. The mathematics says there is no room without a second sphere, not that one must appear.
- ~~That a whole must go on adding its 2.~~ **No longer assumed (the owner, 2026-12-31):** "it could go as far as it wants, it's a potential." Doubling is something a whole can do, not
  something it is made to do. Likewise, being full says where it can go next, not that it must.
- That the split is equal.
- That the grid of cross-steps, used to measure room, belongs to the construction.

**The drawing and the equation:** as shapes they agree at every round compared (2, 6, 14, 30 ways to move). The equation also multiplies states,
which the drawing does not.

## What failed or was withdrawn

- Folding further does not by itself bring out matter, colour or a weak force.
- The numbers 72 and 240, ranked shares, "acts like three", and the match with von Neumann's numbers do not belong to this construction.

## What is open

- One direction of seven has to be held still to get colour and charges in thirds. Nothing here picks it. A three-step clock run on the whole always holds something still: one key, or one whole three. With one key held, what is left is the symmetry of colour (8 of the 14 turnings; known). *Which* key is still not picked, and why the whole should run such a clock is open (`two_meets_three.py`). *Added 2027-01-01:* read as a pair, the held key has a job: it is the one turn both partners share, and no answer can ever show it (`four_wheels_test.py`). Which of the seven is still not picked; all work alike.
- Why there is only one weak force; why three families.
- Size and weight. The construction gives ratios only.
- **Time.** The owner (2026-12-31): 0,1,2 "only happens sequentially which simply is an illusion of time, space and motion. The illusion is real because we live in it." So "In order" above is the order in which one
  part needs another, not one thing happening after another. How the illusion arises, and why it runs one way, is open.
- **What makes a potential actual.** If a whole may stop at any level, the construction does not say which level we are at, or why. *Proposed by the owner (2026-12-31):* "all we need is something like the DNA of the world that keeps a
  three step clock in every combination." If that is required, nothing past 8 parts qualifies; 4 and 8 both do. Why it should be required is open.
- **What sets it going.** The owner: "0 forces it to double, it's whole is what nothing does." Stated, not yet put in a form that can be checked.
