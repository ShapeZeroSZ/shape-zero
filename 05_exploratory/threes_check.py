#!/usr/bin/env python3
"""
threes_check.py -- EXPLORATORY, not part of the model. The owner (2027-01-01): "0 is a three, 1 is a three, 2 is a three even inside the 0,1,2, which threes are
threes are threes are threes".
Is a nest of threes already in the is / isn't labels of difference_check.py? Take every pair of labels and mark the pairs with nothing in common
(no question where both say "is").
usage: python3 threes_check.py [picture.png]        No marks were written: known (the Sierpinski triangle), counted.
"""
import sys
import numpy as np


def marks(k): n = 2 ** k; i = np.arange(n); return (i[:, None] & i[None]) == 0


def main():
    print("doublings  parts  pairs  with nothing in common   made of three exact copies of the one before, and one empty quarter")
    for k in range(1, 9):
        M = marks(k); h = len(M) // 2; p = marks(k - 1); print("%6d %8d %7d %12d = 3^%d  %s" % (k, 2 ** k, M.size, M.sum(), k, M.sum() == 3 ** k and all(np.array_equal(q, p) for q in (M[:h, :h], M[:h, h:], M[h:, :h])) and not M[h:, h:].any()))


def picture(fn):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    col = ["#222222", "#2b5c8a", "#c98a1b"]; fig, ax = plt.subplots(1, 4, figsize=(14, 4.1)); H = np.sqrt(3) / 2
    for a, k in zip(ax, (1, 2, 3, 7)):
        n = 2 ** k; I, J = np.nonzero(marks(k)); x = (J + I / 2) / n; y = I * H / n; s = 1 / n; top = np.where(I >= n // 2, 2, np.where(J >= n // 2, 1, 0))
        a.add_collection(PolyCollection([[(p, q), (p + s, q), (p + s / 2, q + s * H)] for p, q in zip(x, y)], facecolors=[col[t] for t in top], edgecolors="white", linewidths=1.5 if k < 4 else .1))
        a.set_xlim(-.02, 1.02); a.set_ylim(-.14, .9); a.set_aspect("equal"); a.axis("off"); a.set_title({1: "a three", 2: "each one is a three", 3: "and each of those", 7: "and on"}[k], fontsize=14); a.text(.5, -.1, "doubled %d time%s: %s pieces" % (k, "s" if k > 1 else "", format(3 ** k, ",")), ha="center", fontsize=11.5, color="gray")
    for t, (p, q) in zip("012", ((.25, .12), (.75, .12), (.5, .55))): ax[0].text(p, q, t, color="white", ha="center", fontsize=19)
    fig.tight_layout(); fig.savefig(fn, dpi=110)


if __name__ == "__main__":
    main()
    if len(sys.argv) > 1: picture(sys.argv[1])
