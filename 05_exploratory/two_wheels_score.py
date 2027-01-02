#!/usr/bin/env python3
"""
two_wheels_score.py -- EXPLORATORY, not part of the model. What is the second, crossed wheel for?

THE GAME (Renou and others, Nature 600, 625, 2021; arXiv 2101.10873). Two pairs of partners are prepared, apart from each other. The middle player holds one of each pair
and asks those two one joint question (four answers). The first player is asked one of three questions, the last one of six. The score T is their formula (E3).
  Known:  ordinary machines at most 6;   one wheel (sizes that are plain positive or negative numbers), with any number of pages, at most 7.66 IF pairs prepared apart
  are truly separate;   two crossed wheels 6 sqrt 2 = 8.485.   Measured: 8.09 +- 0.01 (Chen and others 2022, arXiv 2103.08123).
  Disputed:  Hoffreumon and Woods (2026, arXiv 2603.19208) show that one wheel can match everything if pairs prepared apart only have to LOOK separate.
HERE, with the machine's own moves only (turn A, turn B, one page selecting the swap of another, settle by the square of the size):
  TWO WHEELS   as in crossed_machine_test.py, with finer clicks.
  ONE WHEEL    the best that can be found with one page each, by climbing from 400 random starts, every state and question allowed that one wheel can make.
               The same climbing is run with two wheels to see that it finds the top.
  ONE + SHARED one wheel, and one more page that everybody's workers reach. A turn of B on a page is replaced: that page sends a turn of A to the shared page, one way
               for no and the other way for yes (the worker and its shadow).
  SEEN         what somebody would learn who could read the shared page.
  BASE         a page with both wheels against the owner's numbers at 4 parts, a + b l:  no = a, yes = the mirror of b; a worker is another such number and passing is
               multiplying.  A = cos + sin l with the newest key, B the same with the key of the doubling before.
PREDICTIONS, committed before any run (on paper these are known or short sums).
  TWO WHEELS 8.485.   ORDINARY 6.   ONE WHEEL above 6 and below 7.66.   ONE + SHARED 8.485.   BASE exact, 1,000 of 1,000.
  SEEN: no every time after the first player's first question, half the time after the third. So it could never be read by anyone without messages arriving at once.
usage: python3 two_wheels_score.py
"""
import itertools
from multiprocessing import Pool
import numpy as np
from triad_chain_checks import mul

Q = np.pi / 2; A, B1, B2, C = range(4)
FIRST = [(0, 0), (Q, 0), (Q, Q)]                                            # directions asked about: how far from "no", and which way round
LAST = [(Q / 2, 0), (-Q / 2, 0), (Q / 2, Q), (-Q / 2, Q), (Q, Q / 2), (Q, -Q / 2)]
K = np.zeros((2, 2, 3, 6))
for b1, b2 in itertools.product((0, 1), repeat=2):
    s1, s2 = (-1) ** b1, (-1) ** b2
    for x, z, v in ((0, 0, s2), (0, 1, s2), (1, 0, s1), (1, 1, -s1), (0, 2, s2), (0, 3, s2), (2, 2, -s1 * s2), (2, 3, s1 * s2), (1, 4, s1), (1, 5, s1), (2, 4, -s1 * s2), (2, 5, s1 * s2)): K[b1, b2, x, z] = v


def spin(x, t): c, s = np.cos(t / 2), np.sin(t / 2); return np.stack([c * x[..., 0] - s * x[..., 1], s * x[..., 0] + c * x[..., 1]], -1)


def turn(s, p, wheel, t, shared):
    s = np.moveaxis(s, p, 0); c, d = np.cos(t / 2), np.sin(t / 2)
    if wheel == "A": o = np.stack([c * s[0] - d * s[1], d * s[0] + c * s[1]])
    elif shared: o = np.stack([spin(s[0], -t), spin(s[1], t)])               # the shared page is the last one
    else: o = np.stack([(c - 1j * d) * s[0], (c + 1j * d) * s[1]])
    return np.moveaxis(o, 0, p)


def select(s, p, q):
    o = s.copy(); i = [slice(None)] * s.ndim; i[p] = 1; o[tuple(i)] = np.flip(s[tuple(i)], q - (p < q)); return o


def play(x, z, shared):
    s = np.zeros((2,) * (5 if shared else 4), complex); s[(0,) * s.ndim] = 1
    s = select(turn(s, A, "A", Q, shared), A, B1); s = select(turn(s, C, "A", Q, shared), C, B2); s = turn(select(s, B1, B2), B1, "A", -Q, shared)
    for p, (far, way) in ((A, FIRST[x]), (C, LAST[z])):
        if way: s = turn(s, p, "B", -way, shared)
        if far: s = turn(s, p, "A", -far, shared)
    return s


def score(shared):
    T = 0; real = True
    for x, z in itertools.product(range(3), range(6)):
        s = play(x, z, shared); real &= bool(np.abs(s.imag).max() < 1e-12); P = np.abs(s) ** 2; P = P.sum(-1) if shared else P
        E = P[0, :, :, 0] + P[1, :, :, 1] - P[0, :, :, 1] - P[1, :, :, 0]; T += (K[:, :, x, z] * E).sum()
    return T, real


def climb(a):
    """Best of all states, questions and joint questions, one page each: every part in turn is set to its best with the others held."""
    seed, two = a; r = np.random.default_rng(seed); rnd = lambda *n: r.normal(size=n) + (1j * r.normal(size=n) if two else 0); unit = lambda v: v / np.linalg.norm(v)
    k = K.reshape(4, 3, 6); best = lambda M: (lambda w, V: (V * np.where(w < 0, -1, 1)) @ V.conj().T)(*np.linalg.eigh((M + M.conj().T) / 2)); H = lambda n: np.array([best(rnd(2, 2)) for _ in range(n)])
    X, Z, f, g, V = H(3), H(6), unit(rnd(2, 2)), unit(rnd(2, 2)), np.linalg.qr(rnd(4, 4))[0].T.reshape(4, 2, 2); old = -9
    for step in range(3000):
        phi = np.einsum("ab,nbd,dc->nac", f, V, g); X = np.array([best(m) for m in np.einsum("nxz,npc,zqc,naq->xpa", k, phi, Z.conj(), phi.conj())])
        Z = np.array([best(m) for m in np.einsum("nxz,npq,xap,nac->zqc", k, phi, X, phi.conj())])
        R = np.einsum("ab,dc->acbd", f, g).reshape(4, 4); O = np.einsum("nxz,xap,zcq->nacpq", k, X, Z).reshape(4, 4, 4); G = np.array([R.conj().T @ o @ R for o in O]); lift = 1e-9 + max(0, -min(np.linalg.eigvalsh(m)[0] for m in G))
        u, _, v = np.linalg.svd(np.stack([(G[n] + lift * np.eye(4)) @ V[n].ravel() for n in range(4)])); V = (u @ v).reshape(4, 2, 2)
        Y = np.einsum("nbd,dc->nbc", V, g); w, e = np.linalg.eigh(np.einsum("nxz,xap,nbc,zcq,ndq->abpd", k, X, Y.conj(), Z, Y).reshape(4, 4)); f = e[:, -1].reshape(2, 2)
        Y = np.einsum("ab,nbd->nad", f, V); w, e = np.linalg.eigh(np.einsum("nxz,nad,xap,npe,zcq->dceq", k, Y.conj(), X, Y, Z).reshape(4, 4)); g = e[:, -1].reshape(2, 2)
        if w[-1] - old < 1e-10 and step > 30: break
        old = w[-1]
    return float(w[-1])


def main():
    r = np.random.default_rng(0); ok = 0
    for _ in range(1000):
        a = r.normal(size=4); a /= np.linalg.norm(a); page = np.array([a[0] + 1j * a[1], a[2] + 1j * a[3]]); num = np.array([a[0], a[1], a[2], -a[3]])
        for t, w in zip(r.uniform(-7, 7, 6), r.integers(0, 2, 6)):
            c, d = np.cos(t / 2), np.sin(t / 2); page = turn(page, 0, "B" if w else "A", t, False); num = mul(np.array([c, -d, 0, 0]) if w else np.array([c, 0, d, 0]), num)
        ok += np.allclose([page[0].real, page[0].imag, page[1].real, -page[1].imag], num)
    print("BASE: page with both wheels = the owner's number at 4 parts, six random turns each: %d of 1,000" % ok)
    print("ORDINARY: best %g" % max(np.einsum("xz,x,z", K[b], a, np.sign(np.einsum("xz,x->z", K[b], a)) + 0.0) for b in itertools.product((0, 1), repeat=2) for a in itertools.product((-1, 1), repeat=3)))
    print("TWO WHEELS: %.4f   (6 sqrt 2 = %.4f)" % (score(False)[0], 72 ** .5)); T, real = score(True); print("ONE WHEEL + A PAGE EVERYBODY SHARES: %.4f; all sizes plain numbers: %s" % (T, real))
    with Pool(4) as p:
        for nm, two, n in (("two wheels", 1, 60), ("ONE WHEEL", 0, 400)): v = np.array(p.map(climb, [(i, two) for i in range(n)], chunksize=5)); print("climbing with %-10s best of %d starts: %.4f   (reached within 0.001 by %d)" % (nm + ",", n, v.max(), (v > v.max() - 1e-3).sum()), flush=True)
    print("SEEN: the shared page says no, after the first player's question 1, 2, 3:", [round(float((np.abs(play(x, 0, True)[..., 0]) ** 2).sum()), 3) for x in range(3)])


if __name__ == "__main__":
    main()
