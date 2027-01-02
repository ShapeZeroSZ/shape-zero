#!/usr/bin/env python3
"""
partners_check.py -- EXPLORATORY, not part of the model. The owner (2027-01-01): "Think of it like a kingdom, it would want good reliable partners like protons and
electrons etc".
Partners (this side's reading): two arrangements that together make the quiet one, 0,1,2: a thing and its inversion.
  1  a stranger passes a pair (the turning of reactive_check.py). Do they stay partners? Does the pair turn the stranger?   Compared with pairs that are not partners.
  2  a kingdom: single pieces meet at random and turn each other. With or without a rule that partners who meet keep together (something is let go).
usage: python3 partners_check.py        Known algebra; 1 is exact, 2 is a count.
"""
import numpy as np
from runs_itself_test import six
from reactive_check import parts

T, D, _ = six(); INV, TURN = parts(T)


def kingdom(n, rng, keep, rounds=400):
    s = rng.integers(1, 6, n); free = np.ones(n, bool); last = None; hold = []
    for _ in range(rounds):
        f = rng.permutation(np.flatnonzero(free)); k = len(f) // 2; a, b = f[:k], f[k:2 * k]; good = T[s[a], s[b]] == 0
        if keep: free[a[good]] = free[b[good]] = False; a, b = a[~good], b[~good]
        x, y = s[a].copy(), s[b].copy(); s[a] = y * 0 + TURN[x, y]; s[b] = TURN[y, s[a]]; hold.append(good.mean() if k else np.nan)
    return 1 - free.mean(), np.nanmean(hold[:5])


def main():
    good = [(a, INV[a]) for a in range(1, 6)]; bad = [(a, b) for a in range(1, 6) for b in range(1, 6) if T[a, b] != 0]
    print("the partners:", good, " (numbers are the five arrangements other than 0,1,2; a number with itself is its own inversion)")
    for nm, S in (("partners", good), ("not partners", bad)):
        rows = [(T[TURN[a, g], TURN[b, g]] == 0, TURN[a, g] != a or TURN[b, g] != b, TURN[g, T[a, b]] == g) for a, b in S for g in range(1, 6)]; r = np.array(rows)
        print("1. %-13s stranger passes: still (or now) partners %3.0f%%;  one or both were changed %3.0f%%;  stranger left unchanged by the pair %3.0f%%   (%d cases)" % (nm, *(100 * r.mean(0)), len(r)))
    rng = np.random.default_rng(0)
    for keep in (False, True): R = np.array([kingdom(1000, rng, keep) for _ in range(20)]); print("2. kingdom of 1000, 400 rounds, partners keep together: %-5s -> share settled in pairs at the end %.1f%% (lowest %.1f%%); a random meeting is between partners %.0f%%" % (keep, 100 * R[:, 0].mean(), 100 * R[:, 0].min(), 100 * R[:, 1].mean()))


if __name__ == "__main__":
    main()
