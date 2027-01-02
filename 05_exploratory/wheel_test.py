#!/usr/bin/env python3
"""
wheel_test.py -- EXPLORATORY, not part of the model. The owner (2027-01-01), on the old 12 signs with 3 decans each: "it might be a lead on how it works".
The decans were a clock: 36 in a fixed order, each handing over to the next. Here: 36 workers on a wheel that always turns in the same order.
  12 characters = the six arrangements x (goes when the page says yes | goes when it says no);   3 workers each = one for each page looked at (left, own, right).
  A job is only a list of marks: which of the 36 act as the wheel goes round. A page starts blank (one swap) and must end blank for no, written (another swap) for yes.
This reading of the 12 and the 3 is this side's. The arrangement 0,1,2 does nothing, so 6 of the 36 never have an effect.
Everything one turn can do is found by going through the wheel once and keeping every page outcome that some choice of marks gives (at most 3^8 = 6,561 outcomes).
PREDICTIONS, committed before any run.
  ALL    every one of the 256 rules of three inputs is done within 2 turns.    Whether one turn is enough is not known to this side.
  ORDER  the count after one turn depends on the order of the wheel: 200 shuffled wheels will not all agree with it.
  HALF   without the "goes when it says no" half (6 characters, 18 workers): all 256 too, but in more turns.
usage: python3 wheel_test.py
"""
import itertools
import numpy as np
from row_computes_test import IN, TURN
from select_test import NO, YES

WHEEL = [(e, want, i) for e in range(6) for want in (1, 0) for i in range(3)]
SW = sorted({int(TURN[NO][e]) for e in range(6)}); POW = 3 ** np.arange(8); STATE = (np.arange(3 ** 8)[:, None] // POW) % 3
START = int(sum(SW.index(NO) * p for p in POW)); RULES = [int(sum(SW.index(YES if v else NO) * p for v, p in zip(f, POW))) for f in itertools.product((0, 1), repeat=8)]


def act(w):
    """Where each outcome goes when this worker passes, in all eight cases at once."""
    e, want, i = w; go = np.array([x[i] == want for x in IN]); t = np.array([SW.index(int(TURN[s][e])) for s in SW]); return np.where(go, t[STATE], STATE) @ POW


ACT = {w: act(w) for w in WHEEL}


def turns(wheel, most):
    can = np.zeros(3 ** 8, bool); can[START] = True; out = []
    for _ in range(most):
        for w in wheel: new = can.copy(); new[ACT[w][can]] = True; can = new
        out.append(int(can[RULES].sum()))
    return out


def main():
    print("the wheel of 36: rules done after 1, 2, 3 turns:", turns(WHEEL, 3))
    r = np.random.default_rng(0); S = [turns([WHEEL[j] for j in r.permutation(36)], 1)[0] for _ in range(200)]; print("200 shuffled wheels, one turn: lowest %d, middle %d, highest %d; all 256 in %d of 200" % (min(S), np.median(S), max(S), sum(v == 256 for v in S)))
    print("only 'goes when yes', 18 workers, 1 to 5 turns:", turns([w for w in WHEEL if w[1]], 5))
    print("only the 3 swaps as characters (18 workers), 1 to 5 turns:", turns([w for w in WHEEL if w[0] in SW], 5)); print("only the 2 rotations (12 workers), 1 to 5 turns:", turns([w for w in WHEEL if w[0] not in SW and w[0]], 5))


if __name__ == "__main__":
    main()
