#!/usr/bin/env python3
"""
triad_chain_checks.py -- checks for TRIAD_CHAIN_NOTE.md. EXPLORATORY: not part of the model.

Doubling rule (Cayley-Dickson): (a + b l)(c + d l) = (ac - d* b) + (da + b c*) l.

  1  the size rule |xy| = |x||y| by number of parts, with and without the mirror
  2  five yes/no choices (3 colour + 2 weak, the split put in): one family and its mirror; six or more
  3  the hand counted in (triad log, Q1): which numbers of copyings allow a hand
  4  the third-turn that first exists at 16 parts against the triad's own (triad log, Q2)
  5  dimension of the turns that keep the multiplication at 4, 8, 16, 32 parts (triad log, NEW)
  6  the weak pair: turns of 16 parts = two 8s that commute with colour su(3)
  7  the last mirror, 16 -> 32: the pair's turning on one 16 only (triad log's test, own code)
  8  eight strands on one spot with a four-strand rule read off the 8-part multiplication
  9  the owner's "mirror": a jump that no turning reaches, and what the doubling does to it

usage: python3 triad_chain_checks.py     (under a minute)
"""
import itertools
import os
from collections import Counter
from fractions import Fraction as F

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np

rng = np.random.default_rng(0)


def conj(a):
    b = -a.copy(); b[0] = a[0]
    return b


def mul(a, b, mirror=True):
    n = len(a)
    if n == 1:
        return a * b
    h = n // 2
    p, q, r, s = a[:h], a[h:], b[:h], b[h:]
    c = conj if mirror else (lambda x: x)
    return np.concatenate([mul(p, r, mirror) - mul(c(s), q, mirror), mul(s, p, mirror) + mul(q, c(r), mirror)])


def unit(n):
    x = rng.normal(size=n)
    return x / np.linalg.norm(x)


def table(n):
    """T[i, j, k]: e_i e_j = sum_k T[i, j, k] e_k."""
    E = np.eye(n)
    return np.array([[mul(E[i], E[j]) for j in range(n)] for i in range(n)])


def null(A, tol=1e-9):
    w, V = np.linalg.eigh(A.T @ A)
    return V[:, w < tol * max(1.0, w[-1])].T


def derivations(T, extra=()):
    """Basis of D (acting x -> D x, D[k, i]) with D(xy) = D(x)y + xD(y); extra: units held fixed."""
    n = T.shape[0]; N = n * n; G = np.zeros((N, N))
    for i in range(n):
        for j in range(n):
            A = np.zeros((n, n, n))                      # rows m; unknown D[k, l] = A[m, k, l]
            for m in range(n):
                A[m, m, :] += T[i, j]                    # D(e_i e_j)
            A[:, :, i] -= T[:, j, :].T                   # D(e_i) e_j
            A[:, :, j] -= T[i, :, :].T                   # e_i D(e_j)
            A = A.reshape(n, N); G += A.T @ A
    for u in extra:
        for k in range(n):
            G[k * n + u, k * n + u] += 1.0
    w, V = np.linalg.eigh(G)
    return V[:, w < 1e-8].T.reshape(-1, n, n)


def commutant(gens, n):
    """Antisymmetric n x n matrices commuting with every generator."""
    idx = list(itertools.combinations(range(n), 2)); B = []
    for i, j in idx:
        M = np.zeros((n, n)); M[i, j], M[j, i] = 1, -1; B.append(M)
    A = np.array([np.concatenate([(M @ g - g @ M).ravel() for g in gens]) for M in B]).T
    return [sum(c * M for c, M in zip(v, B)) for v in null(A)]


def main():
    print("1. worst | |xy| - |x||y| | over 200 tries")
    for mir in (True, False):
        print("   second copy %-9s" % ("mirrored" if mir else "identical"),
              {n: "%.0e" % max(abs(np.linalg.norm(mul(unit(n), unit(n), mir)) - 1) for _ in range(200)) for n in (2, 4, 8, 16)})

    print("2. five choices (3 colour + 2 weak), even fillings")
    def half(n, odd=0):
        k = Counter()
        for s in itertools.product((0, 1), repeat=n):
            if sum(s) % 2 == odd:
                c, w = sum(s[:3]), sum(s[3:5]); k[(c % 3, w == 1, F(w, 2) - F(c, 3))] += 1
        return k
    fam, mir = half(5), half(5, 1); neutral = set(fam) & set(mir)
    T2 = Q2 = Y1 = Y3 = F(0)
    for s in itertools.product((0, 1), repeat=5):
        if sum(s) % 2 == 0:
            c, w = sum(s[:3]), sum(s[3:]); Y = F(w, 2) - F(c, 3); T = F(s[3] - s[4], 2)
            T2 += T * T; Q2 += (T + Y) ** 2; Y1 += Y; Y3 += Y ** 3
    print("   states %d; sum Y = %s, sum Y^3 = %s; mixing number sum T^2 / sum Q^2 = %s" % (sum(fam.values()), Y1, Y3, T2 / Q2))
    for n in range(5, 9):
        k = half(n)
        print("   %d choices: families %s, mirror families in the same half %s"
              % (n, {k[x] // fam[x] for x in fam if x not in neutral}, {k[x] // mir[x] for x in mir if x not in neutral}))

    print("3. hand counted in, even total")
    print("   a filling and its opposite are of different kind:", {n: n % 2 == 1 for n in range(3, 8)})
    hands = {h: Counter((c := sum(s[:3]), w := sum(s[3:]), F(w, 2) - F(c, 3)) for s in itertools.product((0, 1), repeat=5) if (sum(s) + h) % 2 == 0) for h in (0, 1)}
    print("   states per hand:", {h: sum(v.values()) for h, v in hands.items()},
          " second hand = opposites of the first:", hands[1] == Counter({(3 - c, 2 - w, -y): m for (c, w, y), m in hands[0].items()}))

    T8, T16 = table(8), table(16)
    su3 = derivations(T8, extra=(1,)); g2 = derivations(T8)
    two = lambda D: np.kron(np.eye(2), D)                # the same turn on both 8s: D(a + b l) = Da + (Db) l
    def psi_mat():
        def psi(x):
            A, B = x[:8], x[8:]; t = 3 ** .5
            return np.concatenate([(A + 3 * conj(A) + t * (B - conj(B))) / 4, (B + 3 * conj(B) - t * (A - conj(A))) / 4])
        return np.array([psi(e) for e in np.eye(16)]).T
    psi = psi_mat()
    J = T8[1].T                                          # left multiplication by e1
    P = np.diag([1.0, 1] + [0] * 6); C = np.eye(8) - P
    z3 = two(P + C @ (np.cos(2 * np.pi / 3) * np.eye(8) + np.sin(2 * np.pi / 3) * J))   # centre of su(3)
    keeps = lambda M: max(np.linalg.norm(M @ mul(a, b) - mul(M @ a, M @ b)) for a, b in ((unit(16), unit(16)) for _ in range(50)))
    fixed = lambda M: int(round(16 - np.linalg.matrix_rank(M - np.eye(16), tol=1e-9)))
    print("4. two third-turns at 16 parts")
    for name, M in (("new at 16", psi), ("the triad's own", z3)):
        print("   %-16s keeps products to %.0e, cubed = 1: %s, parts left fixed %d, mixes the two 8s: %s"
              % (name, keeps(M), np.allclose(np.linalg.matrix_power(M, 3), np.eye(16)), fixed(M), not np.allclose(M[8:, :8], 0)))
    print("   they commute:", np.allclose(psi @ z3, z3 @ psi), " new one commutes with all of colour:", all(np.allclose(psi @ two(D), two(D) @ psi) for D in su3))

    print("5. dimension of the turns that keep the multiplication:", {n: len(derivations(table(n))) for n in (4, 8, 16, 32)})

    print("6. turns of 16 = 8 + 8 that commute with colour (dim su(3) = %d)" % len(su3))
    com = commutant([two(D) for D in su3], 16)
    col = [i for i in range(16) if i % 8 > 1]; unc = [i for i in range(16) if i % 8 < 2]
    rank = lambda Ms, I: np.linalg.matrix_rank(np.array([M[np.ix_(I, I)].ravel() for M in Ms]), tol=1e-9)
    print("   in all %d; on the 12 coloured parts %d, on the 4 uncoloured %d" % (len(com), rank(com, col), rank(com, unc)))
    I2, sx, sy, sz = np.eye(2), np.array([[0, 1.], [1, 0]]), np.array([[0, -1.], [1, 0]]), np.diag([1., -1])
    W = [np.kron(sx, J) / 2, np.kron(sy, np.eye(8)) / 2, np.kron(sz, J) / 2]   # i sigma/2 on the pair of 8s, i = J
    cm = lambda A, B: A @ B - B @ A
    sgn = np.sign(np.sum(cm(W[0], W[1]) * W[2]))
    closes = all(np.allclose(cm(W[i], W[(i + 1) % 3]), sgn * W[(i + 2) % 3]) for i in range(3))
    print("   pair turning W = (sx J, sy, sz J)/2 between the two 8s: closes as su(2): %s; commutes with colour: %s; W^2 = -3/4 on all 16 (all doublets): %s"
          % (closes, all(np.allclose(cm(w, two(D)), 0) for w in W for D in su3), np.allclose(sum(w @ w for w in W), -.75 * np.eye(16))))
    print("   W keeps sizes (antisymmetric): %s; W keeps the multiplication: %s"
          % (all(np.allclose(w, -w.T) for w in W),
             [bool(max(np.linalg.norm(w @ mul(a, b) - mul(w @ a, b) - mul(a, w @ b)) for a, b in ((unit(16), unit(16)) for _ in range(20))) < 1e-9) for w in W]))
    print("   without a held turn (commuting with all 14 of g2): dim", len(commutant([two(D) for D in g2], 16)))
    ang = 2 * np.pi / 3
    R = np.cos(ang) * np.eye(16) + np.sin(ang) * 2 * W[1]; Rb = R.T
    onc = lambda M: M[np.ix_(col, col)]
    print("   new third-turn on the coloured parts = a third of a turn of the pair itself:", np.allclose(onc(psi), onc(R)) or np.allclose(onc(psi), onc(Rb)))
    print("   new third-turn commutes with W:", [bool(np.allclose(cm(psi, w), 0)) for w in W])
    H = T16[1].T                                         # the held turn as the 16-part algebra itself applies it
    print("   the algebra's own e1 on the coloured parts = +-(third pair turning): %s; on the uncoloured parts: %s"
          % (np.allclose(onc(H), onc(2 * W[2])), np.allclose(H[np.ix_(unc, unc)], (2 * W[2])[np.ix_(unc, unc)])))

    print("7. 32 = 16 + 16")
    O = np.zeros((16, 16)); on = lambda A, B: np.block([[A, O], [O, B]])
    W1, W2 = [on(w, O) for w in W], [on(O, w) for w in W]
    col32 = [on(two(D), two(D)) for D in su3]
    su2 = lambda V: any(all(np.allclose(cm(V[i], V[(i + 1) % 3]), e * V[(i + 2) % 3]) for i in range(3)) for e in (1, -1))
    print("   turning on the first 16 only: closes %s, commutes with colour %s, second 16 untouched %s"
          % (su2(W1), all(np.allclose(cm(w, D), 0) for w in W1 for D in col32), np.allclose(sum(w @ w for w in W1)[16:, 16:], 0)))
    print("   the second 16 has its own equal one: closes %s, commutes with the first %s; swapping the 16s exchanges them: %s"
          % (su2(W2), all(np.allclose(cm(a, b), 0) for a in W1 for b in W2),
             all(np.allclose(np.block([[O, np.eye(16)], [np.eye(16), O]]) @ a @ np.block([[O, np.eye(16)], [np.eye(16), O]]), b) for a, b in zip(W1, W2))))
    X = two((C / 6 - P / 2) @ J); J16 = two(J); Pi = (np.eye(32) - 1j * on(J16, J16)) / 2      # one complex half (J = +i)
    for name, A in (("first 16", on(W[2] + X, O)), ("second 16", on(O, W[2] + X))):
        keep = on(np.eye(16), O) if name[0] == "f" else on(O, np.eye(16)); Pk = Pi @ keep
        w, V = np.linalg.eigh(Pk @ (-1j * A) @ Pk + 50 * (np.eye(32) - Pk))
        print("   charges on the %s:" % name, dict(Counter(str(F(float(q)).limit_denominator(12)) for q in w if q < 10)))
    print("   on the second 16 the phase needed splits its pairs by its own third pair turning")
    l32 = np.zeros(32); l32[16] = 1; E = np.eye(32)
    Rl = np.array([mul(e, l32) for e in E]).T; Ll = np.array([mul(l32, e) for e in E]).T
    K = np.array([conj(e) for e in np.eye(16)]).T
    for name, M, twin in (("x -> x l", Rl, lambda w: w), ("x -> l x", Ll, lambda w: K @ w @ K)):
        # A on the first 16, B on the second: solve M diag(A, B) = diag(A, B) M  ->  B fixed by A
        one = [bool(np.allclose(cm(M, w), 0)) for w in W1]; both = [bool(np.allclose(cm(M, on(w, twin(w))), 0)) for w in W]
        print("   respects %s: turning one 16 only %s; both together %s" % (name, one, both))
    ph = on(J16, O); full = [on(w, w) for w in W]        # weak turning on both 16s, plus a phase on the first only
    print("   converse fails: a phase on one 16 only ignores x -> x l (%s), while the weak turning still acts on both and respects it (%s); they commute (%s)"
          % (not np.allclose(cm(Rl, ph), 0), all(np.allclose(cm(Rl, w), 0) for w in full), all(np.allclose(cm(ph, w), 0) for w in full)))

    print("8. eight strands on one spot (known: Fidkowski and Kitaev 2010)")
    f = lambda i, j, k: T8[i, j, k]                      # f_ijk, antisymmetric on the seven units
    s1 = [np.eye(2), np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]).astype(complex)]
    def kron(*m):
        o = np.eye(1)
        for x in m: o = np.kron(o, x)
        return o
    g = []
    for i in range(4):
        for x in (1, 2): g.append(kron(*([s1[3]] * i + [s1[x]] + [s1[0]] * (3 - i))))
    asc = lambda a, b, c, d: float((T8[T8[a, b].nonzero()[0][0], c] @ np.eye(8)[d]) * T8[a, b][T8[a, b].nonzero()[0][0]]
                                   - (T8[a, T8[b, c].nonzero()[0][0]] @ np.eye(8)[d]) * T8[b, c][T8[b, c].nonzero()[0][0]]) / 2
    terms = {(0, i, j, k): f(i, j, k) for i, j, k in itertools.combinations(range(1, 8), 3) if f(i, j, k)}
    terms.update({q: asc(*q) for q in itertools.combinations(range(1, 8), 4) if abs(asc(*q)) > 1e-9})
    for sg in (1, -1):
        H = sum(c * (sg if q[0] else 1) * g[q[0]] @ g[q[1]] @ g[q[2]] @ g[q[3]] for q, c in terms.items())
        for o in (1, -1):
            w, V = np.linalg.eigh(o * H); n0 = int((w < w[0] + 1e-9).sum())
            tie = max(abs(np.vdot(V[:, 0], g[a] @ g[b] @ V[:, 0])) for a, b in itertools.combinations(range(8), 2))
            print("   relative sign %+d, overall %+d: %d terms, lowest state count %d, gap/lowest %.3f, largest two-strand tie %.0e"
                  % (sg, o, len(terms), n0, (w[n0] - w[0]) / abs(w[0]) if n0 < 16 else 0, tie))

    print("9. the mirror as a jump (sign -1: no turning reaches it; +1: turning reaches it)")
    for n in (1, 2, 4, 8, 16):
        Cj = np.array([conj(e) for e in np.eye(n)]).T
        flip = -np.eye(1) if n == 1 else Cj              # first move: 1 -> -1 ; later: a -> a*
        l = np.zeros(2 * n); l[n] = 1; one = np.eye(2 * n)[0]; bad = size = 0
        for _ in range(20):
            a = np.concatenate([unit(n), np.zeros(n)])
            for t in np.linspace(0, 1, 9):
                if n == 1:
                    x = mul(np.cos(np.pi * t) * one + np.sin(np.pi * t) * l, a)
                else:
                    u, v = np.cos(np.pi * t / 2) * one + np.sin(np.pi * t / 2) * l, np.cos(np.pi * t / 2) * one - np.sin(np.pi * t / 2) * l
                    x = mul(mul(u, a), v)
                size = max(size, abs(np.linalg.norm(x) - 1))
            bad = max(bad, np.linalg.norm(x[:n] - flip @ a[:n]) + np.linalg.norm(x[n:]))
        print("   %2d parts: %-8s sign %+d;  after doubling, a smooth turn through l reaches it (miss %.0e, size drift %.0e)"
              % (n, "1 -> -1" if n == 1 else "a -> a*", round(np.linalg.det(flip)), bad, size))


if __name__ == "__main__":
    main()
