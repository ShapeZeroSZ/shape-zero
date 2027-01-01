#!/usr/bin/env python3
"""
smooth_test.py -- EXPLORATORY, not part of the model. The owner (2027-01-01): "the two workers at the sides of the 3, are they degrees of mixing so that the wheel is
smooth?" and "if each of the 12 is it's own 1 and it's shadow of the 6 then the mixing works".
The wheel of opposite_test.py, smoothed: a middle worker does its own character's work; a side worker 2/3 its own and 1/3 that of the character on that side.
A page then holds shares of the three swaps, always adding to 1. To settle: the largest share takes all.
PREDICTIONS, committed before any run.
  ONE     a character and its shadow: exactly one of the two is awake for any page, so 18 of the 36 always are. (True by how it is built.)
  EACH    settling after every worker: same answers as the clicking wheel, always. (True on paper: 2/3 beats 1/3.)
  TURN    settling only once, at the end of the turn: not all 256 rules can be found.
  SHADOW  settling after every character or at the end of the turn, wheels with the shadow opposite manage at least as many rules, on average, as wheels with it beside.
Looked for by trying 200,000 mark lists for each wheel, so the counts are "at least".
usage: python3 smooth_test.py
"""
import itertools
import numpy as np
from multiprocessing import Pool
from opposite_test import make, wheel
from row_computes_test import IN, TURN
from select_test import NO, YES
from wheel_test import SW

X = np.array(IN); ACT = np.array([[[float(SW.index(int(TURN[s][e])) == k) for s in SW] for k in range(3)] for e in range(6)], np.float32); I3 = np.eye(3, dtype=np.float32)


def job(a):
    kind, seed, lists = a; r = np.random.default_rng(seed); ch = make(kind, r); W = wheel(ch); m = r.random((lists, 36)) < r.choice([.15, .25, .35, .5], (lists, 1)); out = {}
    def does(c, i): e, want = ch[c % 12]; return np.array([ACT[e] if x[i] == want else I3 for x in X], np.float32)             # for each of the 8 cases
    for nm, gap in (("click", 0), ("each", 1), ("character", 3), ("half turn", 18), ("turn", 36)):
        p = np.zeros((lists, 8, 3), np.float32); p[..., SW.index(NO)] = 1
        for j in range(36):
            c, i = divmod(j, 3); A = does(c, i)
            if gap and i != 1: A = A * (2 / 3) + does(c + i - 1, i) / 3
            k = m[:, j]; p[k] = np.einsum("xab,lxb->lxa", A, p[k])
            if gap and (j + 1) % gap == 0: p = np.eye(3, dtype=np.float32)[p.argmax(-1)]
        q = p.argmax(-1); good = ((q == SW.index(NO)) | (q == SW.index(YES))).all(1); out[nm] = (len(np.unique((q[good] == SW.index(YES)) @ (1 << np.arange(8)))), q)
    awake = {sum(x[i] == w for _, w, i in W) for x in IN}
    return kind, {k: v[0] for k, v in out.items()}, bool(np.array_equal(out["click"][1], out["each"][1])), awake


def main():
    with Pool(4) as p: R = p.map(job, [(k, s, 200000) for k in ("OPPOSITE", "BESIDE") for s in range(8)], chunksize=1)
    print("ONE: workers awake, over all pages and wheels:", set().union(*(x[3] for x in R))); print("EACH: same as clicking, every list and case:", all(x[2] for x in R))
    for kind in ("OPPOSITE", "BESIDE"):
        for nm in ("click", "character", "half turn", "turn"): v = [x[1][nm] for x in R if x[0] == kind]; print("%-9s settling %-10s rules found, of 256: average %5.1f   %s" % (kind, nm, np.mean(v), v))


if __name__ == "__main__":
    main()
