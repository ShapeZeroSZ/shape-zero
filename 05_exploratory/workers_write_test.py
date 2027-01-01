#!/usr/bin/env python3
"""
workers_write_test.py -- EXPLORATORY, not part of the model. The owner (2027-01-01): "I think they write, and there ends up being a buffer of sorts
between it and what's written. Like a permanent 'kingdom of heaven' where the ones that order it and do the work are consistent and not the king and queen itself".
Read as three layers:   the rule (never changes)  |  workers: fixed pieces, the same after every job  |  pages: pieces that get written on.
The moving rule is the old one: a page passing a piece e becomes e^-1 page e, and e is unchanged. A page starts blank (p0 = no) and may end changed (p1 = yes).
Unlike row_computes_test / feed_back_test, a written page must itself serve as the next question. Nobody translates it into "a piece is there / the place is quiet".

WORKED OUT ON PAPER FIRST (this side):
  a true 0 stays 0 whatever passes, so a page must be a piece, not a 0.
  Let c = p1 p0^-1 and A the smallest self-contained family holding c and all its turnings. If "both" can be written with the same p0, p1 as it was read, A must be
  made wholly of its own order-differences (x y x^-1 y^-1). The six have no such family, nor have any arrangements of four; the smallest is the 60 even arrangements of FIVE (known).
PREDICTIONS, committed before any run:
  six (3 things), 12 and 24 (4 things): "both" cannot be written in the same script, for any p0, p1. The six cannot write it in any script.
  sixty (5 things): it can, and with "not" it runs the field rule 110 on pages alone, all right, with every worker unchanged.
usage: python3 workers_write_test.py
"""
import itertools
import numpy as np


def arrangements(n, even):
    sign = lambda p: sum(p[i] > p[j] for i in range(n) for j in range(i + 1, n)) % 2
    P = [p for p in itertools.permutations(range(n)) if not (even and sign(p))]; ix = {p: i for i, p in enumerate(P)}
    M = np.array([[ix[tuple(a[j] for j in b)] for b in P] for a in P]); return P, M, np.argmin(M, axis=1) * 0 + np.array([int(np.where(r == 0)[0][0]) for r in M])


def reach(M, X, Y):
    """Everything workers and written pages can amount to, for the four cases no-no, no-yes, yes-no, yes-yes. Closed: includes pages written by pages, without end."""
    n = len(M); w = n ** np.arange(4); gens = [np.full(4, g) for g in range(1, n)] + [np.array(X), np.array(Y)]
    seen = np.zeros(n ** 4, bool); new = np.zeros((1, 4), int); seen[0] = True; out = [new]
    while len(new):
        c = np.concatenate([M[new, g] for g in gens]); k = np.unique(c @ w); k = k[~seen[k]]; seen[k] = True; new = (k[:, None] // w) % n; out.append(new)
    return np.concatenate(out)


def both(n, even):
    P, M, I = arrangements(n, even); same = anyw = pairs = 0
    for p0, p1 in itertools.permutations(range(1, len(P)), 2):
        if p1 not in {int(M[M[I[g], p0], g]) for g in range(len(P))}: continue       # a page can only turn into its own kind
        if p0 != min(int(M[M[I[g], p0], g]) for g in range(len(P))): continue         # the rest are the same up to turning everything
        pairs += 1; R = reach(M, (p0, p0, p1, p1), (p0, p1, p0, p1)); W = lambda q: M[M[I[R], q], R]; F = W(p0)
        same += bool((F == (p0, p0, p0, p1)).all(1).any()); anyw += any(((G[:, 0] == G[:, 1]) & (G[:, 0] == G[:, 2]) & (G[:, 0] != G[:, 3])).any() for G in map(W, range(1, len(P))))
    return pairs, same, anyw


def sixty():
    P, M, I = arrangements(5, True); n = len(P); turn = lambda q, e: int(M[M[I[e], q], e]); r = np.random.default_rng(0)
    for _ in range(200000):
        p0, g, h, k, t = (int(v) for v in r.integers(1, n, 5)); p1 = turn(p0, g)
        if p1 == p0 or turn(p0, t) != p1 or turn(p1, t) != p0: continue
        def rows(x, y): u = [I[h], x, I[p0], h]; v = [I[k], y, I[p0], k]; ui = [I[h], p0, I[x], h]; vi = [I[k], p0, I[y], k]; return [int(e) for e in u + v + ui + vi]
        def go(q, w):
            for e in w: q = turn(q, e)
            return q
        if all(go(p0, rows(x, y)) == (p1 if (x, y) == (p1, p1) else p0) for x in (p0, p1) for y in (p0, p1)): break
    else: return print("sixty: no way found")
    used = [0]
    def nand(x, y): used[0] += 1; return go(p0, rows(x, y) + [t])
    print("sixty: blank %s, written %s; 'both' takes %d passes" % (P[p0], P[p1], len(rows(p0, p0))))
    W, T = 80, 70; s = [p0] * W; s[-2] = p1; b = np.zeros(W, int); b[-2] = 1; ok = True
    for _ in range(T):
        q = [p0] + s + [p0]; nx = []
        for i in range(W): a, c, d = q[i:i + 3]; o = nand(nand(c, c), nand(d, d)); nx.append(nand(o, nand(a, nand(nand(c, d), nand(c, d)))))   # (c or d) and not (a and c and d)
        # the last nand gives the opposite, so one more page turns it over
        s = [nand(z, z) for z in nx]; z = np.r_[0, b, 0]; b = ((z[1:-1] | z[2:]) & ~(z[:-2] & z[1:-1] & z[2:]) & 1); ok &= all((v == p1) == bool(e) and v in (p0, p1) for v, e in zip(s, b))
    print("sixty: field rule 110, %d places, %d rounds, pages only: all right %s; pages written on: %d" % (W, T, ok, used[0]))


if __name__ == "__main__":
    for nm, n, ev in (("six (3 things)", 3, False), ("twelve (4 things, even)", 4, True), ("twenty-four (4 things)", 4, True and False)):
        print("%-24s blank/written pairs tried %d; can write 'both' in the same script: %d; in any script: %d" % ((nm,) + both(n, ev)), flush=True)
    sixty()
