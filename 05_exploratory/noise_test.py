#!/usr/bin/env python3
"""
noise_test.py -- EXPLORATORY, not part of the model. The owner (2027-01-01): "And it is ruling over disorder" / "Maybe feed it noise?"
Marks: NOISE_PREDICTIONS.md, committed before any run. No rule says partners stay together. Instead each joining can be undone:
    two partners who meet + an empty place for a flash   <->   a pair + a flash
1000 pieces. STIR q: each round this share of the free pieces is shuffled to a new neighbour, and each pair is struck with chance q. A joining needs the
place it picks at random out of ROOM to be empty; a struck pair breaks if the place it picks holds a flash. FED: flashes put in from outside at the start.
usage: python3 noise_test.py
"""
from multiprocessing import Pool
import numpy as np
from partners_check import INV, T, TURN

N = 1000


def run(a):
    q, room, fed, seed, rounds = a; rng = np.random.default_rng(seed); s = rng.integers(1, 6, N); free = np.ones(N, bool); pairs = []; light = fed; seat = rng.permutation(N); hist = []
    for t in range(rounds):
        f = seat[free[seat]]; mv = np.flatnonzero(rng.random(len(f)) < q); f[mv] = f[rng.permutation(mv)]; k = len(f) // 2; a, b = f[:2 * k:2], f[1:2 * k:2]; new = []
        for i in np.flatnonzero(T[s[a], s[b]] == 0):
            if rng.random() >= light / room: light += 1; free[a[i]] = free[b[i]] = False; new.append((a[i], b[i]))
        o = free[a]; x, y = s[a[o]], s[b[o]]; s[a[o]] = TURN[x, y]; s[b[o]] = TURN[y, TURN[x, y]]; left = []; out = []
        for p in pairs:
            if rng.random() < q and rng.random() < light / room: light -= 1; free[list(p)] = True; out += p
            else: left.append(p)
        pairs = left + new; seat = np.r_[f, np.array(out, int)]
        if t >= rounds * 3 // 4: hist.append(2 * len(pairs) / N)
    return float(np.mean(hist))


def main():
    C = [("no stirring at all, much room", 0., 100000, 0), ("a little stirring (1%)", .01, 100000, 0), ("stirring 10%", .1, 100000, 0), ("stirring 100%", 1., 100000, 0), ("stirring 10%, room 10,000", .1, 10000, 0), ("stirring 10%, room 1,000", .1, 1000, 0),
         ("stirring 10%, much room, half filled with flashes", .1, 100000, 50000), ("stirring 10%, much room, 95% filled", .1, 100000, 95000)]
    J = [(q, r, f, sd, 4000) for _, q, r, f in C for sd in range(4)]
    with Pool(4) as p: R = np.array(p.map(run, J, chunksize=1)).reshape(len(C), 4)
    print("share of pieces settled in pairs, last quarter of 4000 rounds, mean (lowest to highest of 4)")
    for (nm, *_), r in zip(C, R): print("  %-52s %5.1f%%  (%.1f to %.1f)" % (nm, 100 * r.mean(), 100 * r.min(), 100 * r.max()))


if __name__ == "__main__":
    main()
