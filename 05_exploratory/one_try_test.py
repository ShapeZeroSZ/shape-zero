#!/usr/bin/env python3
"""
one_try_test.py -- EXPLORATORY, not part of the model. The owner (2027-01-01), on Ezekiel's four wheels: "... or just what four of these machines working together would look like
automatically. I feel like it should only take 1 try to answer your problem."

ONE TRY in the machine of crossed_machine_test.py (random waking, three-step clock, roads, notes): one round and no more, for something hidden in one of 4, 8, 16 or 32 places.
For four places, two pages, the hidden workers need no notes. One pass is enough, three quarter clicks of the crossed wheel: one on each page, forward or back by what is asked of
that page, and one more on the second page, sent forward or back by the first: a worker and its shadow, straight across on the inner wheel.

PREDICTIONS, committed before any run:
  FOUR       100.00 in a hundred, wherever it is hidden, in one pass. An ordinary machine with one look: 50.
  MORE       8, 16 and 32 places: 78.13, 47.27, 25.83, out and back, 2 looks; ordinary machines with 2 looks 37.5, 18.75, 9.4.
             Known: four is the only case where this search is ever exact (Diao, arXiv 1010.3652), and with one question to the box nothing can beat these numbers (Zalka,
             quant-ph/9711070).
  SHARING    so, for the 32 drawers of crossed_machine_test.py, one try each: four machines with 8 drawers 78.13, eight machines with 4 drawers 100. One more look each then
             shows which machine has it. Known: sharing out the places is the best that several machines can do (Zalka).
  TOO EARLY  four places, each page settling as soon as its own job is done: 25, a bare guess; between 74 and 126 found in 400 tries.
  ODD EVEN   another kind of box. Every place has its own secret yes or no. Asked with five yes or no, the box says only whether the places where question and secret both say
             yes are odd or even in number. One pass shows the whole secret, 100.00 for all 32; an ordinary machine with one look has 1 chance in 16. Known: Bernstein and
             Vazirani (1993). So how many tries are needed depends on what the box is able to answer.
usage: python3 one_try_test.py
"""
import itertools
from multiprocessing import Pool
import numpy as np
from crossed_machine_test import A_BACK, A_ON, ALL_NO, B_HALF, DRAWERS, W, job, mark, run


def clicks(u, v, second):
    """Marks on the inner wheel for the look. 1: goes; 2: sent by the left page's no; 3: sent by its yes. Places 1 and 5 are B forward, 3 and 7 B back."""
    m = [0] * 8; m[1 if (v if second else u) > 0 else 3] = 1
    if second: m[5], m[7] = (2, 3) if u * v > 0 else (3, 2)
    return tuple(m)


def glance(h): u, v = (1 - 2 * q for q in h); return [{1: job(0, inner=clicks(u, v, False)), 2: job(0, inner=clicks(u, v, True))}]
def four(h): on, back = ([{1: job(0, inner=t), 2: job(0, inner=t)}] for t in (A_ON, A_BACK)); return on + glance(h) + back + glance((0, 0)) + on
def more(h, pages): on, back = ([{i: job(0, inner=t) for i in range(pages)}] for t in (A_ON, A_BACK)); return on + mark(h) + back + mark(ALL_NO) + on
def odd_even(h): on, back = ([{i: job(0, inner=t) for i in range(W)}] for t in (A_ON, A_BACK)); return on + [{i: job(0, inner=B_HALF) for i in range(W) if h[i]}] + back


def one(a):
    kind, h, seed = a
    if kind in ("four", "early"): p, full = four(h[1:3]), h
    elif kind == "odd": p, full = odd_even(h), h
    else: p, full = more(h, kind), h
    o = run(p, seed, settle=kind == "early"); return 100 * float(o["chance"][DRAWERS.index(full)]), o["blank"] and o["done"], abs(o["whole"] - 1)


def main():
    places = lambda n: [h for h in DRAWERS if not any(h[n:])]; pair = [(0, a, b, 0, 0) for a in (0, 1) for b in (0, 1)]
    with Pool(4) as pool:
        go = lambda kind, hs, seeds: pool.map(one, [(kind, h, s) for s in range(seeds) for h in hs], chunksize=4)
        say = lambda nm, R: print("%-34s %6.2f to %6.2f in a hundred; finished with every working page blank %d of %d; amounts add to 1 within %.0e" % (nm, min(x[0] for x in R), max(x[0] for x in R), sum(x[1] for x in R), len(R), max(x[2] for x in R)), flush=True)
        say("FOUR places, one pass:", go("four", pair, 20))
        for n in (2, 3, 4, 5): say("%2d places, one round, out and back:" % 2 ** n, go(n, places(n), 5))
        R = go("early", pair, 100); print("TOO EARLY: found %d of 400" % round(sum(x[0] for x in R) / 100)); say("ODD EVEN, 32 secrets, one pass:", go("odd", DRAWERS, 5))


if __name__ == "__main__":
    main()
