#!/usr/bin/env python3
"""
same_tower_check.py -- part of the base, not yet joined to the model. J1 of JOINING.md: the same tower, table against table.
Asked "Want me to start the connecting tests with J1 (your tables against the model's), ...", the owner (2027-01-01): "Yes please".

THE CLAIM (JOINING.md, J1): the construction's algebras at 2, 4, 8 and 16 parts are the model's complex numbers, quaternions, octonions and D16, as the model
codes them.
  the construction  mul of triad_chain_checks.py, the rule every script here uses: (a + b l)(c + d l) = (ac - d* b) + (da + b c*) l
  the model, read and not changed:
    4 parts   04_scripts/rungs/z1_d4_rung.py (the D4 rung): right multiplications R_i, R_j on u1 + u2 i + u3 j + u4 k. x y is read off R_y, with R_k = R_j R_i
              (x k = x (i j) = (x i) j; the rung's own i j is its k)
    8 parts   04_scripts/session/d8_passivity_targets.py (the D8 analysis): structure constants from the lines (1,2,4), (2,3,5), ..., (7,1,3)
    16 parts  04_scripts/session/d16_spectrum_v2.py (the D16 spectrum): cd(4), built by doubling. Its cd(1), cd(2), cd(3) give 2, 4 and 8 parts.
              The model codes the complex numbers only there: its D2 rung has no table.
A RELABELLING sends 1 to 1 and each other basis unit to plus or minus another, one to one. It WORKS if it carries every product in one table to the same
product in the other.
THE SEARCH: take generators (e1, then the first unit that products have not reached, and so on: e1, e2, e4, e8 for a table made by doubling). A relabelling
is fixed by where the generators go. So try every way of sending them to plus or minus a unit, follow the products to the rest, and keep those that work.
As a check on the search, every relabelling is also tried one by one at 4 and 8 parts (48 and 645,120 of them).

PREDICTIONS, committed before any run. They were worked out on paper from known results, so hits check the code and the bookkeeping, not nature.
  P2    2 parts: the construction and cd(1) identical as written. Relabellings that work: 2.
  P4    4 parts: the construction and the D4 rung's quaternions identical as written (e1, e2, e3 are i, j, k, with ij = k); so is cd(2).
        Relabellings that work: 24 (the automorphisms of the quaternion group, S4), by the search and by trying all 48.
  P8    8 parts: the construction and the D8 analysis NOT identical as written (e1 e2 = e3 here, e4 there). Relabellings that work: 1344, by the search and
        by trying all 645,120: the 168 orders that keep the lines, each with 8 choices of sign (the 480 octonion tables are one family under relabelling,
        and 645,120 / 1344 = 480). The construction and cd(3) identical as written.
        One working relabelling onto the D8 analysis's labels is printed. It carries the 7 lines here onto the 7 lines there.
  P16   16 parts: the construction and cd(4) identical as written. Relabellings that work: 2688. The automorphisms of the 16-part algebra are G2 x S3; those
        that relabel are the octonions' 1344 on both halves, with the second half's sign kept or turned. This side's reckoning from that known result,
        so a miss here could mean it is misremembered.
  MODEL the model's own tables agree: the D4 rung's with cd(2), identical as written; the D8 analysis's with cd(3), joined by 1344 relabellings.
  CONTROLS, where the answer must be no: 0 relabellings onto the model's table of the same size (the D4 rung's, the D8 analysis's, cd(4)), by the search,
        and at 8 parts also of all 645,120 tried:
        the 8-part table with one sign turned, e1 e2 only (every relabelling keeps e1 e2 = - e2 e1)
        the 8-part table with e1 e2 and e2 e1 both turned (then (e1 e2) e2 is not e1 (e2 e2), a law every relabelling keeps)
        the doubling without the mirror (mirror=False in triad_chain_checks.py) at 4, 8 and 16 parts (at 4 it is commutative: e1 e2 = e2 e1)
  A MISS is any other count, a table not identical where identical is predicted, or a control that finds a relabelling.
usage: python3 same_tower_check.py        (seconds)
"""
import itertools
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "04_scripts" / "session"), str(HERE.parent / "04_scripts" / "rungs")]
import d8_passivity_targets as d8                     # noqa: E402  the model's D8 analysis
import d16_spectrum_v2 as d16                         # noqa: E402  the model's D16 spectrum
import z1_d4_rung as d4                               # noqa: E402  the model's D4 rung
from triad_chain_checks import mul                    # noqa: E402  the construction


def construction(n, mirror=True):
    E = np.eye(n); return np.array([[mul(E[i], E[j], mirror) for j in range(n)] for i in range(n)])


def d4_table():
    assert np.array_equal(d4.R_j[:, 1], np.eye(4)[3])                       # the rung's own i j is its k
    R = [np.eye(4), d4.R_i, d4.R_j, d4.R_j @ d4.R_i]                          # x 1, x i, x j, x k
    return np.array([[R[j][:, i] for j in range(4)] for i in range(4)])     # e_i e_j = R_j e_i


def units(T):
    """e_a e_b = s[a, b] e_(k[a, b]): a table whose products of basis units are signed units. Any other is refused."""
    T = np.asarray(T, float); nz = np.abs(T) > 0.5
    assert (nz.sum(2) == 1).all() and np.allclose(np.abs(T[nz]), 1) and np.allclose(T[~nz], 0), "not a table of signed units"
    k = nz.argmax(2); return k, np.rint(np.take_along_axis(T, k[..., None], 2)[..., 0]).astype(int)


def turned(A, pairs):
    k, s = A; s = s.copy()
    for a, b in pairs: s[a, b] *= -1
    return k, s


def same(A, B): return all(np.array_equal(x, y) for x, y in zip(A, B))


def fits(p, g, A, B, idx):
    """On the units idx (closed under products): does e_i -> g[i] e_p[i] carry table A onto table B?"""
    (k, s), (tk, ts) = A, B; ix = np.ix_(idx, idx); q = p[idx]; kk = k[ix]
    return np.array_equal(p[kk], tk[np.ix_(q, q)]) and np.array_equal(g[kk] * s[ix], np.outer(g[idx], g[idx]) * ts[np.ix_(q, q)])


def search(A, B):
    """Every relabelling that carries A onto B, found from where the generators go. Returns the generators and the relabellings (p, g)."""
    (k, s), (tk, ts) = A, B; n = len(k); got = [0]; stages = []
    while len(got) < n:
        g0 = min(set(range(n)) - set(got)); got.append(g0); steps = []; grew = True
        while grew:
            grew = False
            for a, b in itertools.product(list(got), repeat=2):
                c = int(k[a, b])
                if c not in got: got.append(c); steps.append((c, a, b)); grew = True
        stages.append((g0, steps))
    found = []; p = np.zeros(n, int); g = np.ones(n, int)

    def go(i, done):
        if i == len(stages): found.append((p.copy(), g.copy())); return
        g0, steps = stages[i]; used = set(p[done])
        for j, e in itertools.product(range(1, n), (1, -1)):
            if j in used: continue
            p[g0], g[g0] = j, e; now = done + [g0]
            for c, a, b in steps: p[c] = tk[p[a], p[b]]; g[c] = s[a, b] * g[a] * g[b] * ts[p[a], p[b]]; now.append(c)
            if len(set(p[now])) == len(now) and fits(p, g, A, B, np.array(now)): go(i + 1, now)
    go(0, [0]); return [st[0] for st in stages], found


def brute(A, B):
    """Every relabelling tried, one by one. Returns how many work, and how many orders keep the products' places (before signs)."""
    (k, s), (tk, ts) = A, B; n = len(k); count = orders = 0
    G = np.hstack([np.ones((2 ** (n - 1), 1), int), np.array(list(itertools.product((1, -1), repeat=n - 1)))])
    for q in itertools.permutations(range(1, n)):
        p = np.array((0,) + q)
        if not np.array_equal(p[k], tk[np.ix_(p, p)]): continue
        orders += 1; count += int((G[:, k] * s == G[:, :, None] * G[:, None, :] * ts[np.ix_(p, p)]).all(axis=(1, 2)).sum())
    return count, orders


def lines(A):
    """The oriented lines (a, b, c), e_a e_b = + e_c, each written from its smallest unit."""
    k, s = A; n = len(k); out = set()
    for a, b in itertools.product(range(1, n), repeat=2):
        c = int(k[a, b])
        if a != b and c and s[a, b] == 1: out.add(min((a, b, c), (b, c, a), (c, a, b)))
    return sorted(out)


def carried(line, p, g):
    a, b, c = line; x = (int(p[a]), int(p[b]), int(p[c])) if g[a] * g[b] * g[c] == 1 else (int(p[b]), int(p[a]), int(p[c]))
    return min(x, x[1:] + x[:1], x[2:] + x[:2])


def main():
    C = {n: units(construction(n)) for n in (2, 4, 8, 16)}; M = {n: units(d16.cd(n.bit_length() - 1)) for n in (2, 4, 8, 16)}
    D4, D8 = units(d4_table()), units(d8.C)

    print("2 PARTS   the construction and the model's cd(1): identical as written %s; relabellings that work %d" % (same(C[2], M[2]), len(search(C[2], M[2])[1])))

    print("4 PARTS   the construction and the D4 rung (z1_d4_rung.py): identical as written %s; relabellings that work %d by the search, %d of all 48 tried; "
          "the construction and cd(2): identical as written %s" % (same(C[4], D4), len(search(C[4], D4)[1]), brute(C[4], D4)[0], same(C[4], M[4])))

    gens, found = search(C[8], D8); nb, orders = brute(C[8], D8); p, g = found[0]
    print("8 PARTS   the construction and the D8 analysis (d8_passivity_targets.py): identical as written %s; relabellings that work %d by the search "
          "(generators %s), %d of all 645,120 tried (%d orders that keep the products' places, each with %s choices of sign)"
          % (same(C[8], D8), len(found), ", ".join("e%d" % x for x in gens), nb, orders, "%g" % (nb / orders) if orders else "no"))
    print("          one of them, onto the D8 analysis's labels: " + ", ".join("e%d -> %se%d" % (i, "+" if g[i] > 0 else "-", p[i]) for i in range(1, 8)))
    here, there = lines(C[8]), lines(D8); onto = sorted(carried(L, p, g) for L in here)
    print("          the 7 lines here %s go onto %s; the D8 analysis's own lines %s; the same, with their orientation: %s"
          % (", ".join(map(str, here)), ", ".join(map(str, onto)), ", ".join(map(str, there)), onto == there))
    print("          the construction and cd(3): identical as written %s" % same(C[8], M[8]))

    print("16 PARTS  the construction and the model's cd(4) (d16_spectrum_v2.py): identical as written %s; relabellings that work %d by the search"
          % (same(C[16], M[16]), len(search(C[16], M[16])[1])))

    print("MODEL     the D4 rung and cd(2): identical as written %s; the D8 analysis and cd(3): identical as written %s, relabellings that work %d"
          % (same(D4, M[4]), same(D8, M[8]), len(search(D8, M[8])[1])))

    one, two = turned(C[8], [(1, 2)]), turned(C[8], [(1, 2), (2, 1)]); bare = {n: units(construction(n, mirror=False)) for n in (4, 8, 16)}
    print("CONTROLS  one sign turned (e1 e2 only), onto the D8 analysis: %d by the search, %d of 645,120 tried; e1 e2 and e2 e1 both turned: %d, %d"
          % (len(search(one, D8)[1]), brute(one, D8)[0], len(search(two, D8)[1]), brute(two, D8)[0]))
    print("          without the mirror, onto the D4 rung's, the D8 analysis's and cd(4): %d, %d, %d by the search, %d of 645,120 tried at 8 parts; "
          "at 4 parts e1 e2 = e2 e1: %s" % (len(search(bare[4], D4)[1]), len(search(bare[8], D8)[1]), len(search(bare[16], M[16])[1]), brute(bare[8], D8)[0],
                                             bare[4][0][1, 2] == bare[4][0][2, 1] and bare[4][1][1, 2] == bare[4][1][2, 1]))


if __name__ == "__main__":
    main()
