#!/usr/bin/env python3
"""
return_test.py -- EXPLORATORY, not part of the model. The owner (2027-01-01): "run everything backward once and see if the pages clear".
The machine of select_test.py (the six only; written pages pick the workers). Forward: rule 110, 120 places, 110 rounds, every round on new blank pages.
Then the last round is copied onto 120 kept pages by the same kind of selecting, and everything else is run backward once: last written, first undone.
The method is known (Bennett 1973). The order of the return is set from outside, as the timetable was.
PREDICTIONS, committed before any run.
  RETURN   every one of the 13,200 pages is blank again; the kept answer is still there and right; every worker home.
  AGAIN    the same pages then serve for ten goes, each from a different start, right each time and clear after each.
  ORDER    control, first written is undone first: it does not clear.
  TOUCHED  control, one page altered before the return: on paper at most 4 pages stay unclean (that page and the three written from it); all else clears.
usage: python3 return_test.py
"""
import numpy as np
from row_computes_test import INV, R1, TURN
from select_test import NO, READ, ROW, WAIT, YES, through

W, T = 120, 110; home = [0, 0]


def send(pages, q, row, back=False):
    """Selected workers pass the page q. Backward: the same workers in the opposite order, each turning the other way."""
    for e, i in (reversed(row) if back else row):
        roads = [0, 0, 0]; roads[WAIT] = e; start = list(roads); roads = through(pages[i], roads); w = roads[READ]; q = int(TURN[q][INV[w] if back else w]); roads = through(pages[i], roads); home[0] += 1; home[1] += roads == start
    return q


def near(row, i): return [row[i - 1] if i else NO, row[i], row[i + 1] if i + 1 < W else NO]


def forward(first, H):
    for t in range(T):
        prev = H[t - 1] if t else first
        for i in range(W): H[t][i] = send(near(prev, i), H[t][i], ROW)


def backward(first, H, order):
    for t in order:
        prev = H[t - 1] if t else first
        for i in range(W): H[t][i] = send(near(prev, i), H[t][i], ROW, True)


def truth(b):
    for _ in range(T): z = np.r_[0, b, 0]; b = (z[1:-1] | z[2:]) & (1 - (z[:-2] & z[1:-1] & z[2:]))
    return [YES if v else NO for v in b]


def unclean(H): return sum(p != NO for r in H for p in r)


def main():
    b = np.zeros(W, int); b[-2] = 1; first = [YES if v else NO for v in b]; H = [[NO] * W for _ in range(T)]; last = range(T - 1, -1, -1)
    forward(first, H); full = [list(r) for r in H]; kept = [send([p], NO, [(R1, 0)]) for p in H[-1]]; print("after the work: pages written (not blank) %d of %d; answer right %s" % (unclean(H), W * T, H[-1] == truth(b)))
    backward(first, H, last); print("RETURN: pages not blank: %d; kept answer right: %s; workers sent %d, home %d" % (unclean(H), kept == truth(b), *home))
    r = np.random.default_rng(0); ok = []
    for _ in range(10): b = r.integers(0, 2, W); f = [YES if v else NO for v in b]; forward(f, H); k = [send([p], NO, [(R1, 0)]) for p in H[-1]]; backward(f, H, last); ok.append(k == truth(b) and unclean(H) == 0)
    print("AGAIN: goes on the same pages, right and clear after: %d of 10" % sum(ok))
    G = [list(x) for x in full]; backward(first, G, range(T)); print("ORDER: pages not blank: %d of %d" % (unclean(G), W * T))
    left = []
    for _ in range(20):
        G = [list(x) for x in full]; t, i = int(r.integers(0, T)), int(r.integers(0, W)); G[t][i] = NO if G[t][i] == YES else YES; backward(first, G, last); left.append(unclean(G))
    print("TOUCHED: one page altered, 20 tries: pages not blank:", sorted(left))


if __name__ == "__main__":
    main()
