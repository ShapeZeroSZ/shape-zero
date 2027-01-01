# Does it run by itself? Predictions, committed before any run

> NOT PART OF THE MODEL. Exploratory. Script: `runs_itself_test.py`. Not run in any form before this commit.

**Question.** `compute_check.py` needed someone to wire it. Here nothing is wired: each pair of neighbours makes the next state, left then right, and so on. The owner: "All six matter as they all are perspectives." The rule (SIX) uses
the six arrangements as equals; KEYS, the chain's numbers at 4 parts, is run beside it. Both rules, and the single row of places, are this side's choices.

| mark | counts as a hit |
|---|---|
| **Keeps going** | fewer than 10% of starts go out, and fewer than 10% are stuck or repeating |
| **All six matter** | SIX uses all six states, and changing only directions changes what comes up later in more than half of the pairs |
| **Not noise** | median order measure below 0.5 (1 is noise) |
| **Makes lasting pieces** | some starts make a separate piece that holds together, which is what is needed to compute unaided |

**This side's expectations, before the run.** Keeps going: yes. All six matter: yes for SIX; for KEYS, direction never changes which key comes. Not noise: yes, threes within threes. **Lasting pieces: no**, in either, because a state beside a
quiet place passes on unchanged, so every edge spreads for ever.
**The owner's:** that all six matter; nothing stated on the rest.

**What a miss would mean.** A miss on lasting pieces is a miss for these two rules on one row, not for every rule the construction might be given.

---

# Result (added after the run; predictions above unchanged, commit 649e1f2)

Output: `runs_itself_output.txt`. Picture: `runs_itself.png` (SIX).

| mark | SIX (the six arrangements) | KEYS (numbers at 4 parts) |
|---|---|---|
| Keeps going | **hit**: 0 of 180 go out, 0 stuck or repeating | **hit**: 0 and 0 of 448 |
| All six matter | **hit**: all six used; direction changes what comes up later in 104 of 105 pairs | fails: 0 of 256 (as expected) |
| Not noise | **MISS**: median 0.83, mark 0.5. Not pure noise either: no start above 0.84 | hit: 0.19 |
| Makes lasting pieces | **MISS**: 0 of 180 | **MISS**: 0 of 448 |

- This side expected "not noise" to be a hit for SIX and was wrong.
- A start of one arrangement that is its own opposite draws the nest of threes of `threes_check.py`, which the rule was not given. Three different ones side by side make something far less regular.
- **The owner's "all six matter" holds in SIX:** there direction feeds back into which comes next. In KEYS it never does.
- **It runs by itself but does not compute by itself.** Every edge spreads at full speed, so no piece stays separate to carry anything. That follows from the quiet state passing its neighbour on unchanged, and would hold for any rule of this kind.

