#!/usr/bin/env python3
"""
feed_back_test.py -- EXPLORATORY, not part of the model. The owner (2027-01-01): "feed each answer back in and see if it keeps going".
Every answer below is worked out by a row of the six arrangements (row_computes_test.let_go), nothing looked up.
  WITH A HELPER: each answer is carried by hand, always in the same way, to the places where it is asked next.
     counter   three digits; the next count is asked of three rows
     field     a line of places; each asks one row about itself and its two neighbours (the rule known as 110, proved able to run any program: Cook 2004)
  NO HELPER: a closed ring of pieces, which pass and turn each other for ever.
     one-sided   the moving rule as it stands: only the piece from the left is turned
     in turns    on every other step it is the piece from the right that is turned
PREDICTIONS, committed before any run.
  counter: right for 400 rounds.   field: 120 places, 110 rounds, every answer right, no round the same as an earlier one, and not merely noise or stripes.
  one-sided ring: back to its start within 6 times round, 20 of 20 (so it does not keep going in any interesting sense).
  in turns: longer than one-sided; how much longer is not known to this side.  Any closed ring must come back in the end, since it can be run backward and has finitely many states.
usage: python3 feed_back_test.py [picture.png]
"""
import sys
from multiprocessing import Pool
import numpy as np
from row_computes_test import IN, INV, TURN, lay, let_go

ROW = lay([0 if x in ((0, 0, 0), (1, 0, 0), (1, 1, 1)) else 1 for x in IN])
COUNT = [lay([((4 * a + 2 * b + c + 1) % 8) >> q & 1 for a, b, c in IN]) for q in (2, 1, 0)]


def field(width, rounds):
    s = np.zeros(width, int); s[-2] = 1; out = [s]
    for _ in range(rounds): p = np.r_[0, s, 0]; s = np.array([let_go(ROW, p[i:i + 3]) for i in range(width)]); out.append(s)
    return np.array(out)


def ring(a):
    seed, turns, n, most = a; rng = np.random.default_rng(seed); s = [int(v) for v in np.where(rng.random(n) < .6, rng.integers(1, 6, n), 0)]; s0 = list(s); T = TURN.tolist(); I = INV.tolist()
    for r in range(1, most + 1):
        for t in range(n):
            for i in range(t % 2, n + t % 2, 2):
                j, k = i % n, (i + 1) % n; x, y = s[j], s[k]
                if turns and t % 4 > 1: s[j], s[k] = T[y][I[x]], x
                else: s[j], s[k] = y, T[x][y]
        if s == s0: return r
    return most + 1


def main():
    x = (0, 0, 0); ok = True
    for k in range(1, 401): x = tuple(let_go(w, x) for w in COUNT); ok &= 4 * x[0] + 2 * x[1] + x[2] == k % 8
    print("counter, 400 rounds: right every time:", ok)
    F = field(120, 110); G = [F[0]]
    for _ in range(110): p = np.r_[0, G[-1], 0]; G.append(((p[:-2] * 4 + p[1:-1] * 2 + p[2:]) [..., None] == np.array([1, 2, 3, 5, 6])).any(-1).astype(int))
    print("field, 120 places, 110 rounds, %d answers by rows of %d pieces: all right %s; rounds that repeat an earlier one: %d" % (120 * 110, len(ROW), np.array_equal(F, np.array(G)), len(F) - len({r.tobytes() for r in F})))
    with Pool(4) as p:
        for nm, tr in (("one-sided", 0), ("in turns", 1)):
            for n in (8, 12, 16): R = p.map(ring, [(i, tr, n, 4000) for i in range(20)], chunksize=1); print("ring, %-9s %2d places: times round before it is back at its start: median %g, longest %s" % (nm, n, np.median(R), max(R) if max(R) <= 4000 else "over 4000 (%d of 20)" % sum(r > 4000 for r in R)), flush=True)
    return F


if __name__ == "__main__":
    F = main()
    if len(sys.argv) > 1:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8.5, 8.2)); ax.imshow(F, cmap="Blues", vmin=0, vmax=1.25, interpolation="nearest"); ax.axis("off"); ax.set_title("Each answer fed back in. One 'yes' at the top right, and it runs downward.\nEvery square was answered by a row of the six perspectives.", fontsize=13); fig.tight_layout(); fig.savefig(sys.argv[1], dpi=115)
