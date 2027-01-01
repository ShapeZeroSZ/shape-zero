#!/usr/bin/env python3
"""
heal_test.py -- EXPLORATORY, not part of the model. The owner (2027-01-01): "see if the neighbors can notice a knocked clock and fix it, also I think workers
that do something would carry workers that do something in chains in that the central computer would be actively visible in scale".

HEAL. The machine of keep_time_test.py. On paper: a neighbour may properly be behind, level or ahead, and those are all the readings a three-step clock has, so a
knock can never be seen from the clocks alone. Added here (this side's choice): each neighbour keeps a note of what a place last showed. Clock and two notes: three witnesses.
  A place whose clock and notes disagree sets the odd one out right, by two against one. A neighbour whose note and the clock it sees disagree waits.
PREDICTIONS, committed before any run.
  ONE     one knock, of a clock or a note, at a random moment, any place but the two ends: 20 of 20 right and clear.
  STEADY  a knock every 1,000 wakings on average, all through: at least 16 of 20 right and clear.   Every 10 wakings: 0 of 10.
  END     a knocked clock at an end, which has one neighbour: noticed, not put right; everything comes to a stand. 5 of 5.
CHAINS. Every worker is replaced by three workers that together do its work, and each of those by three again, up to five times (16 workers become 3,888).
  Prediction: all 8 questions right at every size. This is true by the way it is built; it shows that such nesting is allowed, not that it comes about by itself.
usage: python3 heal_test.py [picture.png]
"""
import itertools
import sys
from multiprocessing import Pool
import numpy as np
from row_computes_test import IN, R1, TURN
from select_test import NO, ROW, YES
from return_test import T, W, send, truth


def run(a):
    seed, mode, rate = a; r = np.random.default_rng(seed); b = np.random.default_rng(1000 + seed).integers(0, 2, W); first = [YES if v else NO for v in b]
    H = [[first[i]] + [NO] * T for i in range(W)]; n = [0] * W; say = [[0, 0, 0] for _ in range(W)]; kept = [None] * W      # say[i]: its clock, note at the left, note at the right
    for i, q in ((0, 1), (W - 1, 2)): say[i][q] = None
    at = int(r.integers(5000, 40000)); k = idle = knocks = fixed = 0
    while idle < 50 * W and k < 3_000_000:
        k += 1
        if (mode == "steady" and r.random() < 1 / rate) or (mode in ("one", "end") and k == at): i = 0 if mode == "end" else int(r.integers(1, W - 1)); q = 0 if mode == "end" else int(r.integers(3)); say[i][q] = (say[i][q] + int(r.integers(1, 3))) % 3; knocks += 1
        i = int(r.integers(W)); v = say[i]
        if n[i] == 2 * T and len({x for x in v if x is not None}) == 1: idle += 1; continue
        if len({x for x in v if x is not None}) > 1:
            m = [x for x in v if x is not None and v.count(x) > 1]
            if m: say[i] = [m[0]] * 3; fixed += 1; idle = 0
            else: idle += 1
            continue
        s = n[i]; page = {}; ok = s < 2 * T
        for j, note in ((i - 1, 2), (i + 1, 1)):
            if not 0 <= j < W: page[j] = NO; continue
            d = (say[j][0] - v[0]) % 3
            if say[j][note] != say[j][0] or d == 2: ok = False; break
            m = n[j] - (d == 1); m = m if s < T else m + 1; m = m if m <= T else 2 * T - m; page[j] = H[j][min(max(m, 0), T)]
        if not ok: idle += 1; continue
        idle = 0; x, y = page[i - 1], page[i + 1]
        if s < T: H[i][s + 1] = send([x, H[i][s], y], H[i][s + 1], ROW)
        else:
            if s == T: kept[i] = send([H[i][T]], NO, [(R1, 0)])
            L = 2 * T - s; H[i][L] = send([x, H[i][L - 1], y], H[i][L], ROW, True)
        n[i] += 1; say[i] = [None if u is None else (u + 1) % 3 for u in v]
    return all(v == 2 * T for v in n) and kept == truth(b) and all(p == NO for h in H for p in h[1:]), sum(n), knocks, fixed


def through_all(q, w):
    for e in w: q = int(TURN[q][e])
    return q


def triples():
    """For each worker, three workers (none the 0) that together do the same to every page. Changed after the first run: no two side by side may undo each other."""
    idle = lambda a, b: all(through_all(q, (a, b)) == q for q in range(6))
    return {e: next(t for t in itertools.product(range(1, 6), repeat=3) if not idle(*t[:2]) and not idle(*t[1:]) and all(through_all(q, t) == TURN[q][e] for q in range(6))) for e in range(1, 6)}


def heal():
    with Pool(4) as p:
        R = p.map(run, [(s, "one", 0) for s in range(20)], chunksize=1); print("ONE: right and clear %d of 20; knocks put right %d" % (sum(x[0] for x in R), sum(x[3] for x in R)), flush=True)
        for rate, c in ((1000, 20), (10, 10)): R = p.map(run, [(s, "steady", rate) for s in range(c)], chunksize=1); print("STEADY, one in %4d: right and clear %d of %d; knocks in a run %d to %d" % (rate, sum(x[0] for x in R), c, min(x[2] for x in R), max(x[2] for x in R)), flush=True)
        R = p.map(run, [(s, "end", 0) for s in range(5)], chunksize=1); print("END: right and clear %d of 5; steps done of 26,400: %s; put right: %d" % (sum(x[0] for x in R), [x[1] for x in R], sum(x[3] for x in R)))


def main(only_chains=False):
    if not only_chains: heal()
    t = triples(); w = list(ROW); ans = [0 if x in ((0, 0, 0), (1, 0, 0), (1, 1, 1)) else 1 for x in IN]; out = []
    for _ in range(6): out.append((len(w), sum(send([YES if v else NO for v in x], NO, w) == (YES if a else NO) for x, a in zip(IN, ans)))); w = [(f, i) for e, i in w for f in t[e]]
    print("CHAINS: (workers, right of 8):", out, " each is carried by:", t)


if __name__ == "__main__":
    main('chains' in sys.argv)
    if len(sys.argv) > 1:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        col = [None, "#2b5c8a", "#c98a1b", "#b5482f", "#1f9e89", "#7a5a9a"]; t = triples(); fig, ax = plt.subplots(figsize=(11, 4.6)); w = [1]
        for d in range(6):
            for j, e in enumerate(w): ax.add_patch(plt.Rectangle((j / len(w), -d), 1 / len(w), .86, color=col[e], lw=0))
            ax.text(-.012, -d + .43, "%d" % len(w), ha="right", va="center", fontsize=12); w = [f for e in w for f in t[e]]
        ax.set_xlim(-.06, 1); ax.set_ylim(-5.1, 1); ax.axis("off"); ax.set_title("One worker, carried by three, each carried by three again. Every row does exactly the same job.", fontsize=12); fig.tight_layout(); fig.savefig(sys.argv[1], dpi=115)
