#!/usr/bin/env python3
"""
whole_machine_test.py -- EXPLORATORY, not part of the model. The owner (2027-01-01): "put the wheel into the whole machine". All at once:
  ring      120 places in a closed ring, each with a pile of 110 blank pages. Places wake at random, one at a time; each waking moves one worker at most.
  wheel     36 workers, every character straight across from its shadow; side workers mix 2/3 with 1/3 of the next character; the page settles after each worker.
  roads     a worker waits on a road and the looked-at page, as a junction, sends it or the 0 to the page being written (shadows wait on another road).
  clock     three steps; wait while a neighbour is behind.
  healing   clock and wheel hand are also noted by both neighbours; two against one.
  return    pile full: copy the last page to a kept one, then the wheel turns backward until every page is blank.
One machine for every job: a job is 36 marks and nothing else.
PREDICTIONS, committed before any run.
  JOBS     20 runs, 20 random rules out of 256, 20 random starts: kept answer right and every page blank, 20 of 20.
  KNOCKS   a knock of a clock, hand or note every 10,000 wakings: at least 18 of 20.    Every 1,000 wakings: at most 10 of 20 (two hits on one place before it can mend).
  PAGE     one page altered during the work, which nothing here protects: 0 of 20 both right and clear.
Still from outside: waking (chance), the comparing and waiting, the marks.
Corrected after the first run: inside this script a rule's digits are read from no-no-no up, the reverse of the usual numbering; printed numbers are now the usual ones,
and the picture is the usual rule 110 (118 in here). Nothing else changed.
usage: python3 whole_machine_test.py [picture.png]
"""
import sys
from multiprocessing import Pool
import numpy as np
from opposite_test import wheel
from row_computes_test import IN, INV, R1, TURN
from select_test import NO, P, READ, WAIT, YES, through
from wheel_test import ACT, POW, RULES, START, SW

W, T = 120, 110; ES = [1, 3, 2, 4, 5, 0]; CH = [(e, 1) for e in ES] + [(e, 0) for e in ES]; WH = wheel(CH); ROAD = {1: WAIT, 0: next(a for a in range(3) if P[NO][a] == READ)}


def passes(q, e, want, page, back):
    roads = [0, 0, 0]; roads[ROAD[want]] = e; w = through(page, roads)[READ]; return int(TURN[q][INV[w] if back else w])


def table():
    """What each place of the wheel does to a page, mixing and settling included: G[back][j][looked-at page says yes][page]."""
    G = {}
    for back in (0, 1):
        for j in range(36):
            c, i = divmod(j, 3)
            for yes in (0, 1):
                for q in SW:
                    sh = {s: 0.0 for s in SW}; page = YES if yes else NO; side = CH[(c + i - 1) % 12]
                    sh[passes(q, *CH[c], page, back)] += 1 if i == 1 else 2 / 3
                    if i != 1: sh[passes(q, *side, page, back)] += 1 / 3
                    G[back, j, yes, q] = max(sh, key=sh.get)
    return G


G = table()


def marks(rule):
    """Which workers act, for this rule, in one turn (worked backward from the answer)."""
    can = [np.zeros(3 ** 8, bool)]; can[0][START] = True
    for w in WH: n = can[-1].copy(); n[ACT[w][can[-1]]] = True; can.append(n)
    s = RULES[rule]; m = [0] * 36; assert can[36][s]
    for j in range(35, -1, -1):
        if can[j][s]: continue
        m[j] = 1; s = int(np.flatnonzero(can[j] & (ACT[WH[j]] == s))[0])
    return m


def truth(rule, b):
    f = [(rule >> (7 - k)) & 1 for k in range(8)]
    for _ in range(T): b = [f[4 * b[i - 1] + 2 * b[i] + b[(i + 1) % W]] for i in range(W)]
    return [YES if v else NO for v in b]


def run(a):
    seed, rate, hurt, shots = a; r = np.random.default_rng(seed); rule = 118 if shots else int(r.integers(256)); b = [int(i == W // 2) for i in range(W)] if shots else [int(v) for v in r.integers(0, 2, W)]; m = marks(rule)
    H = [[YES if v else NO] + [NO] * T for v in b]; n = [0] * W; say = [[(0, 0)] * 3 for _ in range(W)]; kept = [None] * W; k = idle = knocks = mended = jobs = 0; pics = []; at = int(r.integers(200_000, 900_000)) if hurt else -1
    wake = []
    while idle < 60 * W and k < 12_000_000:
        if not wake: wake = r.integers(0, W, 100000).tolist(); hit = (r.random(100000) < rate).tolist()
        i = wake.pop(); k += 1
        if hit.pop():
            j, q = int(r.integers(W)), int(r.integers(3)); c, h = say[j][q]; say[j][q] = ((c + int(r.integers(1, 3))) % 3, h) if r.random() < .5 else (c, (h + int(r.integers(1, 36))) % 36); knocks += 1
        if k == at: j, t = int(r.integers(W)), int(r.integers(1, T + 1)); H[j][t] = SW[(SW.index(H[j][t]) + int(r.integers(1, 3))) % 3]
        v = say[i]
        if not v[0] == v[1] == v[2]:
            x = v[0] if v[0] in v[1:] else v[1] if v[1] == v[2] else None
            if x is None: idle += 1
            else: say[i] = [x] * 3; mended += 1
            continue
        s = n[i]
        if s == 2 * T: idle += 1; continue
        (c, h) = v[0]; look = [None, H[i][s if s < T else 2 * T - s - 1], None]; ok = True
        for d, j, note in ((0, i - 1, 2), (2, (i + 1) % W, 1)):
            z = (say[j][0][0] - c) % 3
            if z == 2 or say[j][note] != say[j][0]: ok = False; break
            e = n[j] - (z == 1) + (s >= T); e = e if e <= T else 2 * T - e; look[d] = H[j][min(max(e, 0), T)]
        if not ok: idle += 1; continue
        idle = 0; back = int(s >= T); L = 2 * T - s if back else s + 1; w = 35 - h if back else h
        if s == T and h == 0: kept[i] = passes(NO, R1, 1, H[i][T], 0)
        if m[w]: H[i][L] = G[back, w, int(look[w % 3] == YES), H[i][L]]
        h += 1
        if h == 36:
            h = 0; c = (c + 1) % 3; n[i] += 1; jobs += 1
            if jobs in shots: pics.append([list(x) for x in H])
        say[i] = [(c, h)] * 3
    return kept == truth(rule, b), all(p == NO for x in H for p in x[1:]), rule, knocks, mended, k, pics


def main():
    both = lambda R: sum(x[0] and x[1] for x in R)
    with Pool(4) as p:
        R = p.map(run, [(s, 0, 0, ()) for s in range(20)], chunksize=1); print("JOBS: right and clear %d of 20; rules: %s; wakings in a run about %d" % (both(R), sorted(int(format(x[2], '08b')[::-1], 2) for x in R), np.mean([x[5] for x in R])), flush=True)
        for rate in (1e-4, 1e-3): R = p.map(run, [(100 + s, rate, 0, ()) for s in range(20)], chunksize=1); print("KNOCKS, one in %5d: right and clear %d of 20; knocks in a run about %d, mended about %d" % (1 / rate, both(R), np.median([x[3] for x in R]), np.median([x[4] for x in R])), flush=True)
        R = p.map(run, [(200 + s, 0, 1, ()) for s in range(20)], chunksize=1); print("PAGE: right and clear %d of 20; answer right %d, pages clear %d" % (both(R), sum(x[0] for x in R), sum(x[1] for x in R)))


if __name__ == "__main__":
    main()
    if len(sys.argv) > 1:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
        sh = [int(W * T * f) for f in (.5, 1, 1.5, 2)]; pics = run((0, 0, 0, sh))[6]; fig, ax = plt.subplots(1, 4, figsize=(15, 4.7)); cm = ListedColormap(["#f3f6fa", "#2b5c8a", "#c98a1b"])
        for x, q, t in zip(ax, pics, ("halfway through the work", "the work done", "halfway back", "after the return")): x.imshow(np.array([[{NO: 0, YES: 1}.get(v, 2) for v in row] for row in q]).T, cmap=cm, vmin=0, vmax=2, interpolation="nearest"); x.set_xticks([]); x.set_yticks([]); x.set_title(t, fontsize=13)
        fig.suptitle("The whole machine: every page of all 120 places (round the ring from left to right, the piles from top to bottom)", fontsize=13); fig.tight_layout(rect=(0, 0, 1, .96)); fig.savefig(sys.argv[1], dpi=130)
