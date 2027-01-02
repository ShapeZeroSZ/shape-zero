# Why the square: a short proof

> **NOT PART OF THE MODEL.** Exploratory. Asked for by the owner (2027-01-01). A simpler relative of a **known** theorem (Gleason 1957, https://en.wikipedia.org/wiki/Gleason%27s_theorem), which also needs at least three answers and starts from a weaker assumption than 1 below.
> Worked out on this side; checked on a grid by `square_rule_check.py`.

**Question.** In `pair_test.py` the chance of an answer was the square of its size, taken from quantum physics. Is that forced?

**Given.** A whole of size 1 split by turns, as in the owner's equation next = cos(angle) whole + sin(angle) ℓ. Call the size squared of a part its *amount*. Since cos² + sin² = 1, amounts always add to 1, however often a part is split again. This is the owner's "√2 in size, 2 in amount".

**Assumed.**

1. The chance of an answer depends only on the amount of its part: chance = g(amount), the same g for every answer and every split.
2. The chances add to 1.
3. An answer with nothing in it never happens: g(0) = 0.
4. The whole can be split into three parts with any amounts adding to 1.

**Proof.** Take amounts s, t and u = 1 − s − t. Then g(s) + g(t) + g(u) = 1. Take instead s + t, 0 and the same u: g(s + t) + g(u) = 1. Subtract: **g(s + t) = g(s) + g(t).** A rule that adds in this way and never goes below 0 can only be g(t) = c·t, and g(1) = 1 gives c = 1. So the chance **is** the amount, the square of the size. ∎

**Three are needed.** If the whole is only ever split in two, all that is asked is g(t) + g(1 − t) = 1, and endless other rules do that, such as 3t² − 2t³. On the grid of 120, splitting in two leaves 59 free choices and splitting in three leaves none.

## What this does and does not give

- **It gives:** if settling is by chance, and the chance depends only on the amount, then no rule but the square keeps the whole whole.
- **It does not give** why there is chance at all, why one answer comes and the others do not, or assumption 1, which carries much of the weight.
- **It does not touch** the other thing put in by hand: that a parted pair is one thing.
- **For the model:** a candidate for part of open thread B-4, not a closing of it. No model document was changed.
- **Added later the same day:** a single page splits only in two, so by itself it does not meet assumption 4. Two pages held as one thing have four wheels and can be split with any amounts (`four_wheels_test.py`), so they do. Assumption 1 is unchanged. The same script also reads the pair being one thing off the 8-part numbers, so it need not be put in by hand there.
- **Added 2027-01-02.** Tried against the model as J7 of `JOINING.md`. In the one way of meeting tried, the model has the split in three (assumption 4), but the
  chance does not go by amount alone (assumption 1). So the square does not follow there. See `TRIAD_CHAIN_NOTE.md`, "J7, second run".
