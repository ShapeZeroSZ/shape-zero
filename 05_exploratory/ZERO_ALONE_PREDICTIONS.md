# Is the 0 enough? Predictions, committed before any run

> NOT PART OF THE MODEL. Exploratory. Script: `zero_alone_test.py`. Not run in any form before this commit.

**The owner (2027-01-01):** "I think the 0 is enough. It causes both the order and the noise and it should compute them both."

**Put so it can fail.** Start from one 0 and use only the owner's rule, a whole followed by its inversion. No random numbers anywhere.

| mark | counts as a hit |
|---|---|
| **Order** | read straight, it squeezes to under 5% of its size |
| **Noise** | read at the square places, it does not squeeze (over 99%), all 256 patterns of eight occur, and rarest/commonest is above 0.8 |
| **Computes both** | fed by that noise in place of random numbers, the structure of `emerge_test.py` grows in at least 12 of 16 runs, with a median wait within a factor 2 of ordinary random numbers |

**Expectation:** all hit. The noise mark rests on a proved theorem, so it checks the script more than the idea. **Chosen by this side:** reading at the squares, and the rule by which the structure grows (`emerge_test.py`). The 0 does not supply those.

---

# Result (added after the run; predictions above unchanged, commit e03d727)

Output: `zero_alone_output.txt`.

| mark | result | verdict |
|---|---|---|
| Order | squeezes to 0.6% | **hit** |
| Noise | squeezes to 99.1%; all 256 patterns occur; rarest/commonest 0.84 (ordinary random numbers: 0.91) | **hit**, narrowly on the first |
| Computes both | 15 of 16 grow (random numbers: 16 of 16); median wait 785 against 665 | **hit** |

- Two marks were passed with little to spare, and the sequence at the squares has slightly more ones (0.5045) at this length than it has in the long run (0.5).
- **What it shows:** no chance has to be added from outside. One 0 and one rule give something wholly ordered which, read another way, serves as noise.
- **What it does not show:** that 0 *alone* is enough. The rule (add the inversion), the way of reading (squares) and the rule of growth are all supplied. Other simple rules do this too (known). Nor is it chance in the quantum sense: everything here could be
  worked out beforehand.

