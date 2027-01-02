#!/usr/bin/env python3
"""
reactive_check.py -- EXPLORATORY, not part of the model. The owner (2027-01-01): "I don't think it stops, maybe it does with the inversion but I'd guess it's a
reactive computer ... a context aware state dependent system."
Rule (this side's choice): pieces move; when two meet they pass, and the one coming from the left is turned by the other: forward through it, itself, back
through it:   a, b  ->  b, (b inverse) a (b).        A quiet place turns nothing and is turned by nothing.
Worked out on paper first (known: conjugation), so these are checks, not a blind test. SIX and KEYS as in runs_itself_test.py.
usage: python3 reactive_check.py [picture.png]
"""
import sys
import numpy as np
from runs_itself_test import keys, six


def parts(T):
    n = len(T); inv = np.array([int(np.flatnonzero(T[i] == 0)[0]) for i in range(n)]); turn = np.array([[T[T[inv[b], a], b] for b in range(n)] for a in range(n)]); return inv, turn


def step(s, t, T, inv, turn, back=False):
    s = np.roll(s, -(t % 2)); a, b = s[::2].copy(), s[1::2].copy()
    if back: s[1::2] = a; s[::2] = turn[b, inv[a]]
    else: s[::2] = b; s[1::2] = turn[a, b]
    return np.roll(s, t % 2)


def main():
    rng = np.random.default_rng(1)
    for nm, (T, d, where) in (("SIX", six()), ("KEYS", keys())):
        inv, turn = parts(T); n = len(T); N, M = 80, 1000; ok = back = 0; meet = ch = 0
        for _ in range(20):
            s0 = np.where(rng.random(N) < .25, rng.integers(1, n, N), 0); s = s0.copy()
            for t in range(M):
                q = np.roll(s, -(t % 2)); a, b = q[::2], q[1::2]; m = (a > 0) & (b > 0); meet += m.sum(); ch += (m & (turn[a, b] != a)).sum(); s = step(s, t, T, inv, turn)
            ok += (s > 0).sum() == (s0 > 0).sum(); z = s
            for t in reversed(range(M)): z = step(z, t, T, inv, turn, True)
            back += np.array_equal(z, s0)
        print("%-5s 20 starts, %d steps: number of pieces kept %d of 20; runs backward to its start exactly %d of 20; meetings that changed a piece: %.0f%%" % (nm, M, ok, back, 100 * ch / meet))
        kinds = {tuple(sorted(set(turn[a]))) for a in range(1, n)}; print("      kinds a piece stays within, whatever it meets:", sorted(len(k) for k in kinds))
        c = lambda a, b: T[T[T[inv[a], inv[b]], a], b]; S = {c(a, b) for a in range(n) for b in range(n)}; depth = []
        for _ in range(6): depth.append(len(S - {0})); S = {c(a, b) for a in S for b in range(n)}
        print("      reactions to reactions, results that are not quiet at depth 1 to 6:", depth)


def picture(fn):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    T, _, _ = six(); inv, turn = parts(T); col = [None, "#2b5c8a", "#c98a1b", "#1f9e89", "#7a5a9a", "#b5482f"]; rng = np.random.default_rng(0); N = 44; s = np.where(rng.random(N) < .3, rng.integers(1, 6, N), 0); fig, ax = plt.subplots(figsize=(11, 6))
    for t in range(46):
        o = t % 2; q = np.roll(s, -o); z = step(s, t, T, inv, turn); w = np.roll(z, -o)
        for i in range(0, N, 2):
            x = i + o
            if q[i]: ax.plot([x, x + .5], [t, t + .5], color=col[q[i]], lw=2.6); ax.plot([x + .5, x + 1], [t + .5, t + 1], color=col[w[i + 1]], lw=2.6)
            if q[i + 1]: ax.plot([x + 1, x], [t, t + 1], color=col[q[i + 1]], lw=2.6)
        s = z
    ax.invert_yaxis(); ax.axis("off"); ax.set_title("Pieces that last, pass, and change one another.\nEach color is one of the five perspectives other than 0,1,2. It runs downward.", fontsize=13); fig.tight_layout(); fig.savefig(fn, dpi=115)


if __name__ == "__main__":
    main()
    if len(sys.argv) > 1: picture(sys.argv[1])
