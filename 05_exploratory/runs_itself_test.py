#!/usr/bin/env python3
"""
runs_itself_test.py -- EXPLORATORY, not part of the model. Does the system run by itself, each answer choosing the next? Marks: RUNS_ITSELF_PREDICTIONS.md,
committed before any run. The owner (2027-01-01): "All six matter as they all are perspectives".

A row of places; each holds one state. Next row: between every two neighbours, left then right, combined in that order. Nothing else is supplied.
  SIX    states = the six arrangements of 0,1,2; combining = one rearrangement after the other. 0,1,2 itself is the quiet state.
  KEYS   states = the three keys of the clock and "no key", each in two directions (8 states); combining = their product in the chain's numbers at 4 parts.
Starts: every row of 1 to 3 places, quiet elsewhere.
usage: python3 runs_itself_test.py [picture.png]
"""
import itertools
import sys
import zlib
import numpy as np
from triad_chain_checks import mul

STEPS = 256


def six():
    P = list(itertools.permutations(range(3))); T = np.array([[P.index(tuple(p[i] for i in q)) for q in P] for p in P]); d = np.array([round(np.linalg.det(np.eye(3)[list(p)])) for p in P]); where = np.array([p[0] for p in P])
    return T, d, where                                    # where: which of 0,1,2 stands first


def keys():
    E = [s * np.eye(4)[k] for k in range(4) for s in (1, -1)]; T = np.array([[next(i for i, e in enumerate(E) if np.allclose(e, mul(a, b))) for b in E] for a in E])
    return T, np.array([1, -1] * 4), np.repeat(np.arange(4), 2)


def run(T, seed):
    rows = [np.array(seed)]
    for _ in range(STEPS): r = np.r_[0, rows[-1], 0]; rows.append(T[r[:-1], r[1:]])
    return rows


def squeeze(rows, rng):
    a = b"".join(r.astype(np.uint8).tobytes() for r in rows); b = b"".join(rng.permutation(r).astype(np.uint8).tobytes() for r in rows); return len(zlib.compress(a, 9)) / len(zlib.compress(b, 9))


def main():
    rng = np.random.default_rng(0)
    for nm, (T, d, where) in (("SIX", six()), ("KEYS", keys())):
        n = len(T); S = [s for L in (1, 2, 3) for s in itertools.product(range(n), repeat=L) if s[0] and s[-1]]; out = stuck = 0; q = []; wide = 0; used = set(); feed = tot = 0
        for s in S:
            R = run(T, s); live = np.array([(r != 0).sum() for r in R]); out += live[-1] == 0; stuck += live[-1] > 0 and len(set(live[-64:])) == 1; q.append(squeeze(R, rng)); used |= set(np.unique(np.concatenate(R[1:])).tolist())
            ends = [np.flatnonzero(r != 0) for r in R]; wide += all(len(e) and e[0] == 0 and e[-1] == len(r) - 1 for e, r in zip(ends, R))
        by = {}
        for s in S: by.setdefault(tuple(where[list(s)]), []).append(s)
        for w, g in by.items():
            for s in g[1:5]: tot += 1; feed += any(not np.array_equal(where[a], where[b]) for a, b in zip(run(T, g[0]), run(T, s)))
        q = np.array(q); print("%-5s %d starts, %d steps: went out %d; stuck or repeating %d; states used %d of %d" % (nm, len(S), STEPS, out, stuck, len(used), n))
        print("      order kept (1 = pure noise): median %.2f, lowest %.2f, highest %.2f; share above 0.9: %.0f%%" % (np.median(q), q.min(), q.max(), 100 * (q > .9).mean()))
        print("      starts whose edges spread at full speed for ever, so that nothing in them stays a separate piece: %d of %d" % (wide, len(S)))
        print("      does changing only the directions change which one comes up later: %d of %d pairs of starts" % (feed, tot), flush=True)


def picture(fn):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    T, _, _ = six(); fig, ax = plt.subplots(1, 3, figsize=(14, 5)); cm = ListedColormap(["white", "#2b5c8a", "#c98a1b", "#b5482f", "#4a7c4e", "#7a5a9a"])
    for a, s in zip(ax, ((1,), (1, 2), (1, 3, 2))):
        R = run(T, s)[:128]; M = np.zeros((128, 2 * 131)); 
        for i, r in enumerate(R):
            for j, v in enumerate(r): x = 131 - len(r) + 2 * j; M[i, x:x + 2] = v
        a.imshow(M, cmap=cm, vmin=0, vmax=5, interpolation="nearest", aspect=1.75); a.axis("off"); a.set_title("start: " + " next to ".join(",".join(map(str, list(itertools.permutations(range(3)))[v])) for v in s), fontsize=12)
    fig.tight_layout(); fig.savefig(fn, dpi=110)


if __name__ == "__main__":
    main()
    if len(sys.argv) > 1: picture(sys.argv[1])
