#!/usr/bin/env python3
"""
crossed_machine_test.py -- EXPLORATORY, not part of the model. The owner (2027-01-01): "yes, build the crossed wheel into the machine".

THE MACHINE, as in whole_machine_test.py: places in a closed ring (here 5) with piles of blank pages; they wake at random and one waking moves one worker; the wheel of 36
with every shadow straight across; roads; the three-step clock; clock and hand noted by both neighbours and mended two against one; the return.
ADDED, a wheel in the middle of the wheel: four workers, two turns that cross at right angles, each both ways, every click a quarter turn. It goes round twice before the
outer wheel goes round once.
  A  the owner's equation at the equal split:  no -> (no + yes)/sqrt 2,   yes -> (yes - no)/sqrt 2
  B  the crossed one:  no and yes keep their sizes and are turned against each other by a quarter
The machine is then in several WAYS at once, each with a size that can be negative or turned. Equal ways that meet are added, and can cancel.
LEFT OUT: the mixing at the sides. It needed settling after every worker; here nothing settles until the end, and then by the square of the size (SQUARE_RULE.md).

THE JOB: 32 drawers (five pages, each yes or no), something hidden in one of them. A LOOK is one pass of the hidden workers, out or back, and tells only yes or no for a
whole drawer. One round: look, turn the sign of what says yes, look backward (the return); turn all five pages back, do the same for "all no", turn them forward again.
Every step outside the look is the same wherever it is hidden. That one thing is hidden, and when to stop, must be known. The method is Grover's (1996).
ORDINARY machines with k looks and then one guess: at most (k + 1)/32.

PREDICTIONS, committed before any run of the test (the parts were first tried for errors on programs without a look).
  FOUND    wherever it is hidden, after 1 to 5 rounds (2 looks each): 25.8, 60.2, 89.7, 99.9, 86.0 in a hundred, that is sin^2((2k+1) asin(1/sqrt 32));
           ordinary machines at most 9.4, 15.6, 21.9, 28.1, 34.4. All working pages blank again in every way.
  WITHOUT  one part, after four rounds:
     the second wheel   no change: the sign can also be made by A twice and a swap. So this job does not need the crossed wheel.
     the minus          (plain shares instead of sizes) 3.1, a bare guess
     the return         16.4, hardly more than an ordinary machine with its 4 looks (15.6)
     settling last      (each page settles as soon as a job on it is done) 3.1; in 640 tries between 8 and 35 found
     the clock          (nobody waits) under 50 on average; this side's guess
  KNOCKS   a knock of a clock, hand or note every 1,000 wakings: unharmed in at least 19 of 20.
Added after the first run, which had 18 of 20 unharmed (a miss): `again`, 400 more runs with knocks, and a count of second knocks on a place not yet mended.
Added for one_try_test.py: inner marks 2 and 3, a worker sent by the left page's no or yes, as on the outer wheel. Not used here; output unchanged.
Added for smooth_turn_test.py: an inner mark written with a point (1.76) is a smooth turn by that many quarter clicks. Not used here; output unchanged.
usage: python3 crossed_machine_test.py [picture.png | again]
"""
import itertools
import sys
from functools import lru_cache
from multiprocessing import Pool
import numpy as np
from row_computes_test import IN
from select_test import NO, YES
from wheel_test import SW
from whole_machine_test import WH, marks, passes

W, N = 5, 32; THIRD = next(s for s in SW if s not in (NO, YES)); DRAWERS = list(itertools.product((0, 1), repeat=W)); ALL_NO = (0,) * W
ACTS = np.zeros((2, 36, 6, 6), np.int8)                                     # [back][worker][looked-at page][page being written]: by the roads, as before
for back, (j, (e, want, _)), page, q in itertools.product((0, 1), enumerate(WH), SW, SW): ACTS[back, j, page, q] = passes(q, e, want, page, back)
INNER = [("A", 1), ("B", 1), ("A", -1), ("B", -1)] * 2; A_ON, A_BACK, A_HALF, B_HALF = (1, 0, 0, 0) * 1 + (0,) * 4, (0, 0, 1, 0) + (0,) * 4, (1, 0, 0, 0) * 2, (0, 1, 0, 0) * 2
SWAP = [int(e == THIRD and i == 0) for e, _, i in WH]                       # one worker and its shadow, both marked: exactly one goes, whatever the page says


@lru_cache(None)
def only(*want): return marks(int("".join(str(int(all(w is None or w == v for w, v in zip(want, x)))) for x in IN), 2))     # yes only for these three; None: no matter


def job(write, look=0, outer=None, back=0, inner=None): return write, look, outer, back, inner


def mark(h, lv=1, undo=True, second=True):
    """Turn the sign of drawer h alone. Places 1 and 3 each check three pages, place 2 joins them, the sign is turned, and all is undone."""
    ends = {1: only(*h[0:3]), 3: only(*h[2:5])}; joined = only(1, None, 1)
    s = [{i: job(lv, 0, m) for i, m in ends.items()}, {2: job(lv + 1, lv, joined)}, {2: job(lv + 1, lv, inner=B_HALF) if second else job(lv + 1, lv, SWAP, inner=A_HALF)}]
    return s + ([{2: job(lv + 1, lv, joined, 1)}, {i: job(lv, 0, m, 1) for i, m in ends.items()}] if undo else [])


def program(h, rounds, undo=True, second=True):
    every = lambda t: [{i: job(0, inner=t) for i in range(W)}]; p = every(A_ON)
    for r in range(rounds): p += mark(h, 1 if undo else 3 + 2 * r, undo, second) + every(A_BACK) + mark(ALL_NO, 1, True, second) + every(A_ON)
    return p


def turn(ways, size, p, wheel, way, shares, sent=True, clicks=1):
    col = ways[:, p]; no, yes = (col == NO) & sent, (col == YES) & sent; c, s = np.cos(np.pi / 4 * clicks), way * np.sin(np.pi / 4 * clicks)
    if wheel == "B": return ways, size if shares else size * np.where(no, c - 1j * s, np.where(yes, c + 1j * s, 1))
    other = ways.copy(); other[no, p] = YES; other[yes, p] = NO; both = no | yes
    stay, go = (np.where(both, .5, 1), np.where(both, .5, 0)) if shares else (np.where(both, c, 1), np.where(no, s, np.where(yes, -s, 0)))
    u, at = np.unique(np.concatenate([ways, other]), axis=0, return_inverse=True); z = np.zeros(len(u), complex); np.add.at(z, at.ravel(), np.concatenate([size * stay, size * go]))
    k = np.abs(z) > 1e-12; return u[k], z[k]


def run(prog, seed=0, rate=0., clock=True, shares=False, settle=False, top=3):
    r = np.random.default_rng(seed); ways = np.full((1, W * top), NO, np.int8); size = np.ones(1, complex); n = [0] * W; say = [[(0, 0)] * 3 for _ in range(W)]
    k = idle = knocks = mended = double = 0; most = 1; wake = []; S = len(prog)
    while idle < 40 * W and k < 3_000_000:
        if not wake: wake = r.integers(0, W, 20000).tolist(); hit = (r.random(20000) < rate).tolist()
        i = wake.pop(); k += 1
        if hit.pop(): j, q = int(r.integers(W)), int(r.integers(3)); double += not say[j][0] == say[j][1] == say[j][2]; c, h = say[j][q]; say[j][q] = ((c + int(r.integers(1, 3))) % 3, h) if r.random() < .5 else (c, (h + int(r.integers(1, 44))) % 44); knocks += 1
        v = say[i]
        if not v[0] == v[1] == v[2]:
            x = v[0] if v[0] in v[1:] else v[1] if v[1] == v[2] else None
            if x is None: idle += 1
            else: say[i] = [x] * 3; mended += 1
            continue
        if n[i] == S: idle += 1; continue
        (c, h) = v[0]
        if clock and any((say[j][0][0] - c) % 3 == 2 or say[j][note] != say[j][0] for j, note in (((i - 1) % W, 2), ((i + 1) % W, 1))): idle += 1; continue
        idle = 0; J = prog[n[i]].get(i)
        if J:
            write, look, outer, back, inner = J; p = i * top + write
            if h < 8:
                if inner and inner[h]: g = inner[h]; ways, size = turn(ways, size, p, *INNER[h], shares, g == 1 or isinstance(g, float) or ways[:, ((i - 1) % W) * top + look] == (NO if g == 2 else YES), g if isinstance(g, float) else 1); most = max(most, len(size))
            elif outer:
                w = 43 - h if back else h - 8
                if outer[w]: ways[:, p] = ACTS[back, w, ways[:, ((i + WH[w][2] - 1) % W) * top + look], ways[:, p]]
        h += 1
        if h == 44:
            h = 0; c = (c + 1) % 3; n[i] += 1
            if settle and J:
                amt = np.abs(size) ** 2; seen = ways[r.choice(len(amt), p=amt / amt.sum()), p]; keep = ways[:, p] == seen; ways, size = ways[keep], size[keep]; size = size / np.sqrt((np.abs(size) ** 2).sum())
        say[i] = [(c, h)] * 3
    amt = size.real if shares else np.abs(size) ** 2; items = ways[:, ::top] == YES; drawer = items @ (1 << np.arange(W)[::-1])
    rest = np.delete(ways, np.arange(0, W * top, top), axis=1); return dict(chance=np.bincount(drawer, amt, N), blank=bool((rest == NO).all()), whole=float(amt.sum()), done=all(v == S for v in n), most=most, knocks=knocks, mended=mended, double=double, wakings=k, size=size, drawer=drawer)


def one(a):
    kind, x, rounds, seed = a; h = DRAWERS[x]; kw = {}; p = dict(undo=kind != "return", second=kind != "wheel")
    if kind == "minus": kw = dict(shares=True)
    if kind == "return": kw = dict(top=3 + 2 * rounds)
    if kind == "settle": kw = dict(settle=True)
    if kind == "clock": kw = dict(clock=False)
    if kind == "knocks": kw = dict(rate=1e-3)
    o = run(program(h, rounds, **p), seed, **kw); return float(o["chance"][x]), o["blank"], o["whole"], o["done"], o["most"], o["knocks"], o["double"], o["wakings"], o["chance"]


def main():
    paper = lambda k: np.sin((2 * k + 1) * np.arcsin(N ** -.5)) ** 2; r = np.random.default_rng(0)
    with Pool(4) as pool:
        go = lambda kind, rounds, seeds=(0,): pool.map(one, [(kind, x, rounds, 1000 * s + x) for s in seeds for x in range(N)], chunksize=1)
        for k in range(1, 6):
            R = go("all", k); c = [x[0] for x in R]
            print("FOUND, %d looks: %.2f to %.2f in a hundred over the 32 drawers (paper %.2f; ordinary at most %.1f); pages blank in every way: %d of 32; amounts add to 1 within %.0e; most ways at once %d" % (2 * k, 100 * min(c), 100 * max(c), 100 * paper(k), 100 * (2 * k + 1) / N, sum(x[1] for x in R), max(abs(x[2] - 1) for x in R), max(x[4] for x in R)), flush=True)
            if k == 4: print("       settled at the end, 100 times for each drawer: found %d of 3,200" % sum(int((r.choice(N, 100, p=x[8] / x[8].sum()) == d).sum()) for d, x in enumerate(R)))
        for kind, nm in (("wheel", "the second wheel"), ("minus", "the minus"), ("return", "the return")): R = go(kind, 4); c = [x[0] for x in R]; print("WITHOUT %-17s: %.2f to %.2f" % (nm, 100 * min(c), 100 * max(c)), flush=True)
        R = go("settle", 4, range(20)); print("WITHOUT settling last    : found %d of 640 (%.1f in a hundred)" % (round(sum(x[0] for x in R)), sum(x[0] for x in R) / 6.4), flush=True)
        R = go("clock", 4); c = [x[0] for x in R]; print("WITHOUT the clock        : average %.1f, from %.1f to %.1f" % (100 * np.mean(c), 100 * min(c), 100 * max(c)), flush=True)
        R = pool.map(one, [("knocks", int(r.integers(N)), 4, 5000 + s) for s in range(20)], chunksize=1); print("KNOCKS: unharmed (finished, same chance, pages blank) %d of 20; knocks in a run %d to %d; wakings about %d" % (sum(x[3] and x[1] and abs(x[0] - paper(4)) < 1e-9 for x in R), min(x[5] for x in R), max(x[5] for x in R), np.mean([x[7] for x in R])))


def again(count=400):
    with Pool(4) as pool: R = pool.map(one, [("knocks", s % N, 4, 9000 + s) for s in range(count)], chunksize=5)
    good = [x[3] and x[1] and abs(x[0] - np.sin(9 * np.arcsin(N ** -.5)) ** 2) < 1e-9 for x in R]
    print("KNOCKS, %d more runs (added after the first run): unharmed %d; harmed %d, of which %d had a second knock on a place before the first was mended" % (count, sum(good), count - sum(good), sum(x[6] > 0 and not g for x, g in zip(R, good))))


if __name__ == "__main__":
    if "again" in sys.argv: again()
    elif len(sys.argv) > 1: from crossed_machine_picture import draw; draw(sys.argv[1])
    else: main()
