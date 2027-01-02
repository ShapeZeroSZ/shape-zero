#!/usr/bin/env python3
"""
keep_time_test.py -- EXPLORATORY, not part of the model. The owner (2027-01-01): "try the three-step clock and see if they keep time".
The machine of return_test.py, without its timetable. 120 places, each with its own pile of 110 blank pages and its own clock showing 0, 1 or 2.
Places wake at random, one at a time. One that wakes sees only its two neighbours: their clocks and the last two pages they worked on.
  If a neighbour's clock is one step behind, wait. Otherwise do one job and move the clock on. Neighbour level: use its last page; neighbour ahead: the one before.
  Pile full: copy the last page to a kept page, then undo one page per step. Pile empty: finished.
Three is the least that can tell behind, level and ahead apart. The method is known (Nakamura 1974 and others: a three-step clock for machines without a common beat).
PREDICTIONS, committed before any run.
  THREE  20 of 20 random orders: the kept answer is right, all pages are blank at the end, neighbours are never more than one step apart.
  TWO    a clock of two steps, waiting whenever it differs: stands still at once. Not waiting when it differs: wrong.
  NONE   no clock, always using the neighbour's last page: wrong.
  KNOCKED  one clock pushed on by one step in the middle of the work: this side expects trouble but does not know what kind. No prediction.
Still from outside: the order of the 16 workers within one job, and who wakes (chance).
usage: python3 keep_time_test.py [picture.png]
"""
import sys
import numpy as np
from row_computes_test import R1
from select_test import NO, ROW, YES
from return_test import T, W, send, truth


def run(seed, steps=3, wait=True, knock=False, limit=4_000_000, shot=None):
    r = np.random.default_rng(seed); b = np.random.default_rng(1000 + seed).integers(0, 2, W); first = [YES if v else NO for v in b]
    H = [[first[i]] + [NO] * T for i in range(W)]; n = [0] * W; clock = [0] * W; kept = [None] * W; gap = spread = idle = 0; pic = None; k = 0
    lev = lambda j, back: (lambda s: s if s <= T else 2 * T - s)(n[j] - back)          # the page a neighbour last worked on, or the one before it
    def see(i, j):
        if not 0 <= j < W: return NO, False
        d = (clock[j] - clock[i]) % steps if steps else 0
        ahead = d == 1; behind = d == steps - 1 if steps == 3 else (d == 1 and wait)
        m = n[j] - ahead; m = m if n[i] < T else m + 1                                   # on the way back the page needed lies one lower
        m = m if m <= T else 2 * T - m; return H[j][min(max(m, 0), T)], behind
    while k < limit and idle < 50 * W:
        k += 1; i = int(r.integers(W))
        if n[i] == 2 * T: idle += 1; continue
        (a, w1), (c, w2) = see(i, i - 1), see(i, i + 1)
        if w1 or w2: idle += 1; continue
        idle = 0; s = n[i]
        if s < T: H[i][s + 1] = send([a, H[i][s], c], H[i][s + 1], ROW)
        else:
            if s == T: kept[i] = send([H[i][T]], NO, [(R1, 0)])
            L = 2 * T - s; H[i][L] = send([a, H[i][L - 1], c], H[i][L], ROW, True)
        n[i] += 1; clock[i] = (clock[i] + 1) % steps if steps else 0; gap = max(gap, max(abs(n[i] - n[j]) for j in (i - 1, i + 1) if 0 <= j < W)); spread = max(spread, max(n) - min(n))
        if knock and sum(n) == W * T // 2: clock[W // 2] = (clock[W // 2] + 1) % steps; knock = False
        if shot and sum(n) == shot: pic = (list(n), [list(h) for h in H])
    want = truth(b); return dict(done=sum(v == 2 * T for v in n), right=sum(x == y for x, y in zip(kept, want)), dirty=sum(p != NO for h in H for p in h[1:]), gap=gap, spread=spread, moved=sum(n), pic=pic)


def main():
    R = [run(s) for s in range(20)]; print("THREE: right and clear, all finished: %d of 20; most any two neighbours were apart: %d; most any two places were apart: %d steps" % (sum(x["done"] == W and x["right"] == W and x["dirty"] == 0 for x in R), max(x["gap"] for x in R), max(x["spread"] for x in R)))
    for nm, kw in (("TWO, waiting when different", dict(steps=2)), ("TWO, not waiting", dict(steps=2, wait=False)), ("NONE", dict(steps=0)), ("KNOCKED", dict(knock=True))):
        R = [run(s, **kw) for s in range(5)]; print("%-28s finished places %s; kept pages right, of 120: %s; pages not blank: %s; steps taken: %s" % (nm, *([x[q] for x in R] for q in ("done", "right", "dirty", "moved"))), flush=True)


if __name__ == "__main__":
    main()
    if len(sys.argv) > 1:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        n, H = run(0, shot=W * 62)["pic"]; col = ["#2b5c8a", "#c98a1b", "#1f9e89"]; fig, ax = plt.subplots(figsize=(11, 5.6))
        ax.bar(range(W), n, color=[col[v % 3] for v in n], width=.9); ax.set_ylim(min(n) - 6, max(n) + 3); ax.set_xlabel("the 120 places"); ax.set_ylabel("steps done so far"); ax.spines[["top", "right"]].set_visible(False)
        ax.set_title("One moment in the middle of the work. Colour: what each clock shows (0, 1 or 2).\nThere is no common 'now', but no place is ever more than one step from its neighbour.", fontsize=12); fig.tight_layout(); fig.savefig(sys.argv[1], dpi=115)
