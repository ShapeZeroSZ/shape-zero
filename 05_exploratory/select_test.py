#!/usr/bin/env python3
"""
select_test.py -- EXPLORATORY, not part of the model. The owner (2027-01-01): "the computer doesn't do the writing, it selects writers for it";
"the 0 is the one no one has ever seen. So not even the workers see the king."
Can a written page itself pick the next worker? The six only, each in its two known roles: a piece that turns what passes it, and a junction of three roads.
  A worker waits on one of three roads; the other two hold the 0. They go through the page used as a junction. Whatever comes out on the reading road
  (the worker, or the 0) passes the blank page. Then all three go back through the same junction. No "if" anywhere in the program's answering.
ON PAPER FIRST: the two values of a page are swaps, and a swap undoes itself, so every worker should be back on its own road, unchanged.
PREDICTIONS, committed before any run.
  ZERO    passing the 0 changes none of the six, and passing any of the six never changes the 0 (36 of 36 each way: 6 and 6).
  SELECT  rule 110 on 120 places for 110 rounds, the six only, pages picking the workers: every answer right, every worker home and unchanged each time.
  Without the junction this was shown impossible for the six (workers_write_test.py).
usage: python3 select_test.py
"""
import itertools
import numpy as np
from row_computes_test import IN, R1, S, TURN, lay

P = list(itertools.permutations(range(3))); NO = S; YES = int(TURN[S][R1])
WAIT = next(a for a in range(3) if P[NO][a] != P[YES][a]); READ = P[YES][WAIT]
ROW = lay([0 if x in ((0, 0, 0), (1, 0, 0), (1, 1, 1)) else 1 for x in IN])


def through(page, roads):
    out = [None] * 3
    for a in range(3): out[P[page][a]] = roads[a]
    return out


def answer(pages, tally):
    q = NO
    for e, i in ROW:
        roads = [0, 0, 0]; roads[WAIT] = e; start = list(roads); roads = through(pages[i], roads); q = int(TURN[q][roads[READ]]); roads = through(pages[i], roads); tally[0] += 1; tally[1] += roads == start
    return q


def main():
    print("ZERO: unchanged by passing the 0: %d of 6; the 0 unchanged by passing each: %d of 6" % (sum(TURN[x][0] == x for x in range(6)), sum(TURN[0][x] == 0 for x in range(6))))
    print("a blank page is %s, a written page %s; inputs every worker needs: %s" % (P[NO], P[YES], all(i is not None for _, i in ROW)))
    W, T = 120, 110; s = [NO] * W; s[-2] = YES; b = np.zeros(W, int); b[-2] = 1; tally = [0, 0]; good = 0
    for _ in range(T):
        p = [NO] + s + [NO]; s = [answer(p[i:i + 3], tally) for i in range(W)]; z = np.r_[0, b, 0]; b = ((z[1:-1] | z[2:]) & (1 - (z[:-2] & z[1:-1] & z[2:])))
        good += sum(v == (YES if e else NO) for v, e in zip(s, b))
    print("SELECT: answers right %d of %d; workers sent %d, home and unchanged %d" % (good, W * T, *tally))


if __name__ == "__main__":
    main()
