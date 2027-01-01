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
