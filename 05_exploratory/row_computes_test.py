#!/usr/bin/env python3
"""
row_computes_test.py -- EXPLORATORY, not part of the model. The open point of reactive_check.py: does the row of pieces compute by itself?
The moving rule is taken unchanged from reactive_check.step. A question is laid down as the starting row: one reader on the left, then pieces coming toward it.
A yes/no input decides whether its pieces are there or the place is quiet. After that nothing is touched. Answer = has the reader changed when it is through?
How a question is laid down (worked out on paper first): a rotation r turns the reader, and  r^-1 s r s = r  for a swap s, so "a and b" is a, b, a, b in a row.

PREDICTIONS, committed before any run.
  SIX    all 256 yes/no rules of three inputs, each right on all 8 inputs, run as real rows.
  KEYS   (the numbers at 4 parts): at most the 16 rules made of differences only, by trying every row of up to 5 pieces drawn from its keys.
usage: python3 row_computes_test.py [picture.png]
"""
import itertools
import sys
import numpy as np
from reactive_check import parts, step
from runs_itself_test import keys, six

T, D, _ = six(); INV, TURN = parts(T); S, R1 = 1, 3; R2 = int(INV[R1])             # a swap, a rotation, its inversion
IN = list(itertools.product((0, 1), repeat=3))


def undo(w): return [(int(INV[e]), i) for e, i in reversed(w)]


def term(c, inputs):
    """Pieces whose product is the rotation c when all the inputs are yes, and quiet otherwise."""
    if not inputs: return [({1: R1, 2: R2}[c], None)]
    if len(inputs) == 1: return [({1: R1, 2: R2}[c], inputs[0])]
    w = term(c, inputs[:-1]); s = [(S, inputs[-1])]; return undo(w) + s + w + s


def lay(f):
    """A row for any rule f of the inputs: its one way of being written with 'and' and counting in threes."""
    n = int(np.log2(len(f))); g = dict(zip(itertools.product((0, 1), repeat=n), f)); w = []
    for k in range(n + 1):
        for q in itertools.combinations(range(n), k):
            c = sum((-1) ** (k - m) * g[tuple(int(i in u) for i in range(n))] for m in range(k + 1) for u in itertools.combinations(q, m)) % 3
            if c: w += term(c, q)
    return w


def let_go(w, x, rule=(T, INV, TURN), reader=S, keep=False):
    k = len(w); s = np.zeros(4 * k + 4, int); s[0] = reader; s[1:2 * k:2] = [e if i is None or x[i] else 0 for e, i in w]; rows = [s]
    for t in range(k): s = step(s, t, *rule); rows.append(s)
    return rows if keep else int(s[k] != reader)


def main():
    good = 0; L = []
    for f in itertools.product((0, 1), repeat=8): w = lay(f); L.append(len(w)); good += all(let_go(w, x) == a for x, a in zip(IN, f)) if w else f == (0,) * 8
    print("SIX: rules of three inputs computed by the row alone, right on every input: %d of 256; longest row %d pieces" % (good, max(L)))
    add = [(lambda x: (x[0] + x[1] + x[2]) & 1), (lambda x: int(sum(x) > 1))]; print("     adding three digits, sum and carry:", [all(let_go(lay([h(x) for x in IN]), x) == h(x) for x in IN) for h in add])
    f4 = lambda x: int((2 * x[0] + x[1]) * (2 * x[2] + x[3]) >= 4); X = list(itertools.product((0, 1), repeat=4)); w = lay([f4(x) for x in X]); print("     four inputs, 'is a times b at least 4?': right on %d of 16, row of %d" % (sum(let_go(w, x) == f4(x) for x in X), len(w)))
    K, _, _ = keys(); ki, kt = parts(K); seen = set(); P = [(e, i) for e in (2, 4, 6) for i in (0, 1, 2, None)]
    for reader in (2, 4, 6):
        for k in range(1, 6):
            for w in itertools.product(P, repeat=k) if k < 4 else (tuple(P[j] for j in q) for q in np.random.default_rng(k).integers(0, len(P), (1500, k))): seen.add(tuple(let_go(list(w), x, (K, ki, kt), reader) for x in IN))
    print("KEYS: different rules met among its rows: %d" % len(seen))


def picture(fn):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    col = [None, "#2b5c8a", "#c98a1b", "#1f9e89", "#7a5a9a", "#b5482f"]; w = lay([0, 0, 0, 1]); fig, ax = plt.subplots(1, 4, figsize=(13.5, 4.2)); k = len(w)
    for a, x in zip(ax, itertools.product((0, 1), repeat=2)):
        rows = let_go(w, x, keep=True)
        for j in range(k):
            e, i = w[j]; v = e if i is None or x[i] else 0
            if v: a.plot([2 * j + 1, 2 * j + 1 - k], [0, k], color=col[v], lw=2, alpha=.55)
        for t in range(k): a.plot([t, t + .5], [t, t + .5], color=col[rows[t][t]], lw=5); a.plot([t + .5, t + 1], [t + .5, t + 1], color=col[rows[t + 1][t + 1]], lw=5)
        a.set_xlim(-.6, 2 * k); a.set_ylim(k + .4, -.4); a.axis("off"); a.set_title("first: %s, second: %s\nreader %s" % (*("yes" if q else "no" for q in x), "CHANGED: yes" if rows[-1][k] != S else "the same: no"), fontsize=12)
    fig.suptitle("The row answers 'are both yes?' by itself. Thick line: the reader. It runs downward.", fontsize=13); fig.tight_layout(); fig.savefig(fn, dpi=115)


if __name__ == "__main__":
    main()
    if len(sys.argv) > 1: picture(sys.argv[1])
