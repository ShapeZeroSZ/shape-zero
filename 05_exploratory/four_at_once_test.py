#!/usr/bin/env python3
"""
four_at_once_test.py -- EXPLORATORY, not part of the model. The owner (2027-01-01): "I won't argue with your results but I meant 4 of the double wheels like in Ezekiel";
"They run in parallel"; "And I meant it on your original problem, finding the hidden item in 1 try or whatever that problem was to test quantum ability".

SO: four whole machines of crossed_machine_test.py, each with a wheel in the middle of its wheel, side by side on the 32 drawers. Each asks its own copy of the box once, all
at the same moment. One try is a look out, the sign and the look back, as in one_try_test.py. Then one drawer must be named. An ordinary machine's try is one look at one drawer.

PREDICTIONS, committed before any run (worked out on paper):
 THE FOUR MACHINES, each with its own random waking, clock and notes. Nothing passes between them before the end, so each is run on its own and the four are put together.
   ONE          one machine alone: 25.83
   APART        each reads its own answer; name the answer most of them give, ties by lot: 36.77. Nothing does better with four answers read this way.
   SHARED OUT   each takes 8 drawers: the one that has it is right 78.13, but nothing shows which one that is; naming one drawer: 19.53
   TOGETHER     each opens its own pages and makes its try, and the four are read together in the best possible way: 57.76
   ORDINARY     four ordinary machines at once, one look each: 15.63 (two looks each, as many passes of the box as one of these tries: 28.13)
 ANY MACHINE making four tries at once, however it starts and however it is read:
   32 drawers   at most 61.40, reached by asking about four drawers whose pages add up to nothing, chosen at random among all 1,240 such sets
   sure         only up to 11 drawers; for 12 at most 99.78. Known as a bound: one try each cannot be sure unless there are at least (N - sqrt N)/2 machines (Wu and
                Duan, arXiv 0709.3627). Shown here to be reached.
   side by side for 32 drawers, one try each: 1: 25.83, 2: 39.84, 4: 61.40, 8: 88.51, 13: 99.99, 14: 100
 IN A ROW       one machine, four tries one after another: 99.92 (measured in crossed_machine_test.py)
 CHECKS         the rule the limits rest on, on 1,000 random small machines: exact. How alike the pages are for two hiding places depends only on how often exactly one of
                the two is asked an odd number of times. 200 random four-at-once machines on 32 drawers, best reading searched, bounded from above: none above 61.40.
usage: python3 four_at_once_test.py
"""
import itertools
from fractions import Fraction as Fr
from math import comb
from multiprocessing import Pool
import numpy as np
from crossed_machine_test import A_ON, DRAWERS, N, W, job, mark, program, run
from one_try_test import more

PLANES = sorted({frozenset((a, b, c, a ^ b ^ c)) for a, b, c in itertools.combinations(range(N), 3)}, key=sorted)        # four drawers whose pages add up to nothing
PL = np.array([[-1.0 if x in t else 1.0 for x in range(N)] for t in PLANES])


def machine(a):
    """One machine, one hiding place: its pages after its one try; its own answer after a whole round; its answer when it has only its share of 8 drawers."""
    m, x, seed = a; h = DRAWERS[x]
    o = run([{i: job(0, inner=A_ON) for i in range(W)}] + mark(h), seed); v = np.zeros(N, complex); v[o["drawer"]] = o["size"]
    full = run(program(h, 1), seed + 1)["chance"]
    s = run(more(DRAWERS[x ^ m], 3), seed + 2)["chance"][np.arange(N) ^ m]        # its share: drawers ending like m; its last two pages relabelled
    return m, x, v, full, s, bool(o["blank"] and o["done"])


def read(G, steps=600):
    """Best reading of states whose likenesses are G: start from the square-root reading, climb (no step makes it worse), and bound from above (no reading beats it)."""
    n = len(G); w, V = np.linalg.eigh(G); R = (V * np.sqrt(np.clip(w, 0, None))) @ V.conj().T; U = np.eye(n, dtype=complex)
    for _ in range(steps): a = np.diag(U @ R); L, _, Vh = np.linalg.svd(R * a.conj()); U = (L @ Vh).conj().T
    d = np.diag(U @ R); low = float(np.mean(np.abs(d) ** 2)); Y = (R * d.conj()) @ U / n; Y = (Y + Y.conj().T) / 2
    t = max(0.0, max(np.linalg.eigvalsh(np.outer(R[:, x], R[:, x].conj()) / n - Y)[-1] for x in range(n))); return low, float(np.trace(Y).real + t * n)


def alike(n, q): return 1 - 2 * sum(w * Fr(2 * comb(n - 2, k - 1), comb(n, k)) for k, w in q.items() if k)       # tries ask about a random k-set with chance q[k]
def same(n, a): return (1 - float(a)) * np.eye(n) + float(a) * np.ones((n, n))


def side_by_side(n, p):
    """Best for p tries at once on n drawers: tries ask about a random p-set, mixed with asking nothing useful, as needed to make the pages as unlike as possible."""
    a = alike(n, {p: 1})
    if a > 0: return a, read(same(n, a), 1)
    q = 1 / (1 - a); return alike(n, {p: q, 0: 1 - q}), (1.0, 1.0)


def lemma(seed, n=6, p=2):
    r = np.random.default_rng(seed); S = np.array(list(itertools.product(range(n + 1), repeat=p))); v = r.normal(size=(len(S), 2)) + 1j * r.normal(size=(len(S), 2))    # 0: asks nothing
    odd = np.array([[(s == x + 1).sum() % 2 for x in range(n)] for s in S]); psi = np.array([(v * (1 - 2 * odd[:, [x]])).ravel() for x in range(n)])
    W_ = (np.abs(v) ** 2).sum(1); return float(np.abs(psi.conj() @ psi.T - ((1 - 2 * odd) * W_[:, None]).T @ (1 - 2 * odd)).max())


def random_machine(seed):
    r = np.random.default_rng(seed)
    if seed % 2: chi, w = PL, np.exp(r.normal(0, .5, len(PL)))                                           # near the best: the 1,240 sets, unevenly weighted
    else:
        chi = np.ones((300, N)); w = r.exponential(size=300)                                             # anything: 300 random sets of at most four drawers
        for row in chi: row[r.choice(N, int(r.integers(0, 5)), replace=False)] = -1
    w = w / w.sum(); return read((chi * w[:, None]).T @ chi)


def main():
    with Pool(4) as pool:
        R = pool.map(machine, [(m, x, 1000 * m + 10 * x) for m in range(4) for x in range(N)], chunksize=8)
        checks = pool.map(lemma, range(1000), chunksize=50); rand = pool.map(random_machine, range(200), chunksize=10)
    V = {(m, x): v for m, x, v, _, _, _ in R}; F = {(m, x): f for m, x, _, f, _, _ in R}; Sh = {(m, x): s for m, x, _, _, s, _ in R}
    print("machines: 128 runs finished with every working page blank: %d; same pages in all four machines: %s" % (sum(r[5] for r in R), all(abs(abs(np.vdot(V[0, x], V[m, x])) - 1) < 1e-9 for m in range(4) for x in range(N))))
    print("ONE         %.2f to %.2f" % (100 * min(F[m, x][x] for m in range(4) for x in range(N)), 100 * max(F[m, x][x] for m in range(4) for x in range(N))))
    o = np.array(list(itertools.product(range(N), repeat=4)), dtype=np.int8); c = (o[:, :, None] == o[:, None, :]).sum(2); M = c.max(1); k = (c == M[:, None]).sum(1) / M
    vote = [float(np.prod([F[m, x][o[:, m]] for m in range(4)], 0) @ (((o == x).sum(1) == M) / k)) for x in range(N)]
    print("APART       vote: %.2f to %.2f" % (100 * min(vote), 100 * max(vote)))
    right = [Sh[x % 4, x][x] for x in range(N)]; named = [np.mean([Sh[m, x][x] for m in range(4)]) for x in range(N)]
    print("SHARED OUT  the one that has it: %.2f to %.2f; one drawer named: %.2f to %.2f" % (100 * min(right), 100 * max(right), 100 * min(named), 100 * max(named)))
    G = np.prod([np.array([[np.vdot(V[m, x], V[m, y]) for y in range(N)] for x in range(N)]) for m in range(4)], 0); lo, up = read(G)
    print("TOGETHER    best reading %.2f, no reading above %.2f; pages alike %.4f" % (100 * lo, 100 * up, np.abs(G[~np.eye(N, dtype=bool)]).max()))
    print("ORDINARY    one look each %.2f, two looks each %.2f" % (100 * 5 / 32, 100 * 9 / 32))
    a, (lo, up) = side_by_side(N, 4); lo2, up2 = read(PL.T @ PL / len(PL))
    print("ANY, 4 AT ONCE, 32 drawers: pages alike %s, best %.2f, no reading above %.2f; the %d sets adding up to nothing: %.2f to %.2f" % (a, 100 * lo, 100 * up, len(PL), 100 * lo2, 100 * up2))
    sure = [(p, max(n for n in range(2, 80) if n < 2 * p or alike(n, {p: 1}) <= 0)) for p in range(1, 15)]; a12, (lo, up) = side_by_side(12, 4); a11, _ = side_by_side(11, 4)
    print("SURE        largest number of drawers, one try each: %s; four on 11: pages alike %s exactly; four on 12: %.2f" % (", ".join("%d: %d" % s for s in sure), a11, 100 * lo))
    print("SIDE BY SIDE, 32 drawers: " + ", ".join("%d: %.2f" % (p, 100 * side_by_side(N, p)[1][0]) for p in range(1, 15)) + "; 14 at once pages alike %s exactly" % side_by_side(N, 14)[0])
    print("CHECKS      rule on 1,000 small machines, largest difference %.0e; 200 random four-at-once machines: best found %.2f, highest bound %.2f" % (max(checks), 100 * max(r[0] for r in rand), 100 * max(r[1] for r in rand)))


if __name__ == "__main__":
    main()
