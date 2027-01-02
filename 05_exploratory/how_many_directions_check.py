#!/usr/bin/env python3
"""
how_many_directions_check.py -- part of the base, not yet joined to the model. J9 of JOINING.md: does the owner's base give the model's space?
Run at the owner's word (2027-01-02): "Yes", to committing these predictions and running the test. The idea is this side's proposal, written into JOINING.md before this
script existed (65a45b2). Like the other joins, J9 stays in this folder whatever its result.

THE CLAIM (JOINING.md, J9). The rule l x = x^-1 l: what carries the whole forward carries its inversion back. Read x as one step to the next place. Then, of two parts, one
steps forward while the other steps back. The model's links are such steps. So offer a node of two parts every kind of step the model allows, each along a direction of its
own, and choose none. Three directions should open, all alike, and no more: because there are two parts, and because one key is held.
THE WORDS
  A KIND OF STEP: which part of a node is pushed by the motion of which part of its neighbour. The model's rule for a link is that the pushing be mutual (its "passivity"). So a
    node of one, two, three, four complex parts has 3, 10, 21, 36 kinds.
  THE OFFER: every kind at once, each along its own direction, all equally strong, the same at every place. Nothing in it knows of the held key J.
  A WAVE: faint (a millionth high), still at the start, level across the direction it is sent along, and 16, 32 or 64 nodes wide along it.
  OPENING SPEED: how fast that wave widens along its direction, all parts alike at the start. A direction is OPEN if this speed stays as the wave is made longer.
HOW TEN DIRECTIONS ARE RUN. A wave that is level across its direction moves exactly as on a chain, so no lattice of ten directions has to be stored. That this is exact is
checked on a whole one, three nodes a side (59,049 nodes). Waves that are not level are run on whole lattices of two and three directions (P10).
SET BY HAND: the links, which are even and do not move; a direction for each kind; equal strength, counted by adding the squares of a kind's table (0.3, which for the three is
0.15 in the model's own counting; its gates use 0.08 to 0.15); and that a place is a count of steps. That the three come out equally fast rests on the equal offer. That they
are three does not (P7).
FOUND BY READING THE MODEL. Two directions with links of this sort are in UNIVERSAL_RELATIONS.md, row 15: "derived (algebra), not simulated". How many was not asked. That the
motion itself must suppress what does not respect J is a principle of the model (MODEL_SPEC.md sec 3), tested there along one direction.
KNOWN. The steps a thing of two parts can take, one key held, are the tables that make up one time and three directions of space; with no key, three keys or seven they make up
two, five or nine (Kugo and Townsend, told by Baez and Huerta, arXiv 0909.0551). Three such links on three axes give a still wave one speed every way: proposed for cold atoms
(Anderson and others, arXiv 1112.6022). That space has three directions because it is built of yes-or-no things: von Weizsaecker, 1954 (told by Lyre, arXiv quant-ph/0309183);
from stated assumptions, Mueller and Masanes (arXiv 1206.0630). So the three is not news. What is tested is whether this model's lattice, offered everything, opens those
three by its own law and its own held key.
WORKED OUT ON PAPER (2027-01-02), with formulas for single waves and no lattice. They say it passes. For faint waves they are exact. So the run can fail only if the lattice
does not do what they say, or if this side has read them wrongly.
  WHY THREE. Nine kinds pull two complex parts apart: three keys times three keys, those of the node's left hand and those of its right. J is one key of one hand. A step that
    does not respect J is undone by J's own turning. What is left are the three keys of the other hand.
  WHAT THE PLAN HAD MISSED. The model's well pushes every wave apart, in every direction offered, at 0.235 times the root of its height, however long it is. So the others
    fade for faint waves only (P8).

PREDICTIONS, committed before any run.
  P1  THE COUNT. Two complex parts, the model's own kappa. Three of the ten are open: 0.1056, 0.1041, 0.1038 for waves of 16, 32, 64 nodes, the three alike (within 1%). The
      other seven halve with each doubling: six at 0.0189, 0.0094, 0.0047, and one at 0.0199, 0.0099, 0.0050 (within 5%). The three are those that respect J and pull the
      parts apart, though nothing told the lattice so (0.999 or more of their span).
  P2  THE SHARED STEP. One direction carries the whole wave along and does not open it: 0.1036 at every length (within 1%), as fast as the three. It is the seventh in P1.
  P3  ANY DIRECTION. 24 directions drawn at random among the ten, each a mix of many kinds: the opening speed and the speed of the whole are what P1 and P2 give for that
      direction, within 0.001.
  P4  NO KEY HELD (kappa 0). Nine are open, and not alike. Along one the wave parts in three: a quarter goes 212 nodes one way, a quarter 212 the other, half stays. Along
      another it parts in two, half going 150 each way.
  P5  OTHER NODES, the key held. One complex part: none open. Three: eight. Four: fifteen. Not alike. Three parts: thirds at -104, 0 and 104 along one direction, a third at 120
      against two thirds at 60 along another. Four parts: quarters at 104 each way and half at rest along one, halves at 73 along another. With two parts, both directions
      tried give halves at 104. One complex part with NO key held, which is a thing of two real parts: two open, and alike, halves at 212. So two parts make the directions
      alike, and the one held key makes them three.
      (Places in P4 and P5: links of 0.6, read at time 500; places within 1%, or 1 node where nothing moves; shares within 0.01.)
  P6  THE KEY HELD LIGHTLY: kappa 0.02, a fiftieth of the model's. One of the six: 0.0426, 0.0254, 0.0152 for waves of 16, 32, 64 nodes (within 5%). For 32 nodes, 0.150 with no
      key and 0.082 with kappa 0.005. One of the three stays at 0.149 to 0.151 throughout. So however lightly the key is held, long enough waves find only three.
  P7  AN UNEVEN OFFER: each kind 0.4 to 1.7 times as strong, drawn at random. Still three, now at 0.161, 0.120 and 0.068 (within 1%), and the next below 0.001.
  P8  A STRONGER WAVE, 64 nodes: one of the three, one of the six, the shared one. Height 0.001: 0.1040, 0.0088, 0.0089. Height 0.01: 0.1064, 0.0239, 0.0240. Height 0.1: 0.128,
      0.074, 0.074 (each within 5%). And the six no longer fade with length: 0.0253 for 32 nodes at height 0.01. So the count of three is for faint waves. A strong wave is
      pushed apart in all ten.
  P9  THE OTHER SENSE OF TURNING. A node can turn with the key or against it; the model's own packets all turn one way. Waves that turn the other way find the same three (0.999
      or more of their span) and the same shared step, but at 0.1963 (within 1%). So the two senses do not share one speed.
  P10 TWO AND THREE DIRECTIONS AT ONCE. A small still wave in the middle of a whole lattice, links of 1.2, one kind of step along each direction. How far it has spread along
      each: two directions, 184 nodes a side, a wave of 7 nodes, time 100. No key held: every pair tried opens round, 44.3 and 44.3. The key held: two of the three: round,
      31.8 and 31.8; one of the three and one of the six: along the first only, 41.7 and 1.6; two of the six: it stays, 1.7 and 1.7. Three directions, 72 nodes a side, a
      wave of 4 nodes, time 40: the three, 11.4 along each, round. (Within 2%, or 0.5 node for the small ones; round: less than 0.02, where 0 is a circle or a ball and 1 a
      star along the axes.)
  CONTROLS. The model's own class, force and step give the same, to rounding (1e-12): for a chain with one link, and for links on three axes, by turning the lattice so that
      each axis in turn is the one the model puts links on. The whole lattice of ten directions moves as its chain (1e-12). A step of 0.02 in place of 0.1 changes an opening
      speed by less than 0.00001 (the runs of P6 use 0.05, those of P10 0.2). Energy is kept within 1 in 10,000.
  THE PASS LINE of JOINING.md, in numbers. J9 passes if: of the ten, exactly three keep more than 0.9 of their speed from 16 to 64 nodes and every other falls below 0.35; the
      three are within 1% of each other at 64 nodes, and the shared step within 1% of them; the other counts are 9 (no key), 0, 8 and 15; and there the fastest front is at
      least 1.1 times the slowest (by the formulas 1.41; 1.15 and 1.41). Otherwise it fails.
  A MISS: any number outside its range, whether or not J9 passes.
  BEFORE THE COMMIT the script was tried with every offered link set to zero and the time cut to 2 in 100, so that no direction could open. The trial did show what needs no
      link: the springs alone widen a wave at 0.0199, 0.0099 and 0.0050 (16, 32 and 64 nodes); the well pushes one of 64 nodes at 0.0089, 0.0240 and 0.0731 (heights 0.001, 0.01
      and 0.1); and the law agrees with the model's own class. So those parts of P1, P8 and the controls were seen beforehand. The scoring was tried on made-up waves that
      follow the formulas, with no lattice.
usage: python3 how_many_directions_check.py        (about three minutes on four cores)
"""
import who_picks_check as W                             # for the model's own file and the scoring words; nothing of J7 is run
import os
from multiprocessing import Pool
import numpy as np
import scipy.sparse as sp

M = W.M; K, C, KEY = M.SQ5, M.C, M.KAPPA; FAINT, H = 1e-6, .1
CUT, LINKS = 1., 1.                                     # below 1 only in the trial before the commit: the time, and the strength of every link
UNEVEN = (1.62, 1.02, 1.67, .41, 1.15, .83, 1.42, .54, 1.52, 1.06); SIZES = (16, 32, 64)


# ------------------------------------------------------------------------------------------------ the offer, and the model's law as sparse tables
def kinds(D):
    """Every kind of step: one symmetric table for each pair of real parts, its squares adding up to 1."""
    e = np.eye(D); t = [np.outer(e[i], e[j]) + np.outer(e[j], e[i]) for i in range(D) for j in range(i, D)]; return np.array([a / np.linalg.norm(a) for a in t])


def along(n, *steps):
    """A direction among the kinds, from the pairs of real parts (i, j, sign) it takes a step of."""
    at = {p: k for k, p in enumerate((i, j) for i in range(2 * n) for j in range(i, 2 * n))}; m = np.zeros(len(at))
    for i, j, s in steps: m[at[i, j]] = s
    return m


THREE, SIX, ALL = along(2, (0, 2, 1), (1, 3, 1)), along(2, (0, 2, 1), (1, 3, -1)), along(2, *((i, i, 1) for i in range(4)))      # one of the three; one of the six; the shared one


def tables(shape, n, kappa, links, springs=1):
    """The model's law on a periodic lattice of any number of directions, one even link along each: u'' = A u + B v - |u| u."""
    N, D = int(np.prod(shape)), 2 * n; at = np.arange(N).reshape(shape); A = -(K + 2 * C * springs * len(shape)) * sp.identity(N * D, format="csr"); B = sp.csr_matrix(kappa * sp.kron(sp.identity(N), M.rho(1j * np.eye(n))))
    for ax, link in enumerate(links): S = sp.csr_matrix((np.ones(N), (np.arange(N), np.roll(at, -1, ax).ravel())), shape=(N, N)); A = A + C * springs * sp.kron(S + S.T, sp.identity(D)); B = B + C * (sp.kron(S, link) - sp.kron(S.T, link))
    A, B = A.tocsr(), B.tocsr(); B.eliminate_zeros(); return A, B


def level(m, n, g=.3, offers=1.):
    """The chain on which a wave moves that is level across the direction m (steps of -1, 0 or 1 along each kind): its link, and how many steps it takes at once."""
    return LINKS * g * np.tensordot(m * np.array(offers), kinds(2 * n), 1), int((m * m).sum())


def force(A, B, D, u, v): w = u.reshape(-1, D, u.shape[1]); return A @ u + B @ v - (np.sqrt(np.einsum("nds,nds->ns", w, w))[:, None] * w).reshape(u.shape)


def go(A, B, D, u, v, T, h=H):
    for _ in range(int(round(T / h))):
        a = force(A, B, D, u, v); v2 = v + h / 2 * a; b = force(A, B, D, u + h / 2 * v, v2); v3 = v + h / 2 * b; c = force(A, B, D, u + h / 2 * v2, v3); v4 = v + h * c; d = force(A, B, D, u + h * v3, v4)
        u, v = u + h / 6 * (v + 2 * v2 + 2 * v3 + v4), v + h / 6 * (a + 2 * b + 2 * c + d)
    return u, v


def energy(shape, D, u, v, springs=1):
    """The model's energy at every node, one column for each start; a spring's share goes half to each of its ends."""
    y, z = u.reshape(shape + (D, -1)), v.reshape(shape + (D, -1)); r2 = (y * y).sum(-2); e = (z * z).sum(-2) / 2 + K / 2 * r2 + r2 ** 1.5 / 3
    for ax in range(len(shape)): b = ((np.roll(y, -1, ax) - y) ** 2).sum(-2); e = e + C * springs / 4 * (b + np.roll(b, 1, ax))
    return e


# ------------------------------------------------------------------------------------------------ the waves and how they are read
def starts(n, kappa, mixes=False, sense=-1):
    """A still node, one column for each part (and with mixes for every even mix of two): turning at the rate of an endless still wave, or, with no key held, its real parts let go at rest."""
    m = n if kappa else 2 * n; e = np.eye(m); z = [*e] + [(e[i] + w * e[j]) / np.sqrt(2) for i in range(m) for j in range(i + 1, m) for w in ((1, 1j) if kappa else (1,))] * mixes; z = np.array(z).T
    if not kappa: return z, 0 * z
    real = lambda q: np.stack([q.real, q.imag], 1).reshape(2 * n, -1); return real(z), real(sense * 1j * (np.sqrt(K + kappa ** 2 / 4) + sense * kappa / 2) * z)


def send(link, steps, n, kappa, size, T, height=FAINT, mixes=False, sense=-1, h=H):
    """Places along the direction; the energy there at the start and at time T, one column for each start."""
    D = 2 * n; far = T * np.linalg.norm(link, 2) * (1.31 if sense > 0 else 1) + .25 * T * np.sqrt(steps * height); N = 2 * int(far + 6.5 * np.sqrt(steps * (size ** 2 + (.35 * T / size) ** 2))); x = (np.arange(N) - N // 2) / np.sqrt(steps)
    f = height * np.exp(-x * x / 4 / size ** 2); u, v = (np.einsum("x,ds->xds", f, q).reshape(N * D, -1) for q in starts(n, kappa, mixes, sense)); A, B = tables((N,), n, kappa, [link], steps); e0 = energy((N,), D, u, v, steps)
    return x, e0, energy((N,), D, *go(A, B, D, u, v, T, h), steps)


def spread(m, size, height=FAINT, kappa=KEY, T=200., h=H):
    """Two complex parts, all starts together: the speed of the whole along m; the opening speed squared; how well the energy is kept."""
    T *= CUT; x, e0, e1 = send(*level(m, 2), 2, kappa, size, T, height, h=h); p, q = e0.sum(1) / e0.sum(), e1.sum(1) / e1.sum(); a, b = p @ x, q @ x; return (b - a) / T, (q @ (x - b) ** 2 - p @ (x - a) ** 2) / T ** 2, abs(e1.sum() / e0.sum() - 1)


def speeds(n, kappa, size, k, sense=-1, offers=1., T=100.):
    """Along the kind k alone: how fast the middle of each start moves, and from all of them the table of the speeds of the node's parts."""
    T *= CUT; x, e0, e1 = send(*level(np.eye(n * (2 * n + 1))[k], n, offers=offers), n, kappa, size, T, mixes=True, sense=sense); t = (x @ e1 / e1.sum(0) - x @ e0 / e0.sum(0)) / T; m = n if kappa else 2 * n; V = np.diag(t[:m]).astype(complex); at = m
    for i in range(m):
        for j in range(i + 1, m):
            V[i, j] = t[at] - (t[i] + t[j]) / 2; at += 1
            if kappa: V[i, j] -= 1j * (t[at] - (t[i] + t[j]) / 2); at += 1
            V[j, i] = V[i, j].conj()
    return V


def lumps(m, n, kappa): x, _, e = send(*level(m, n, .6), n, kappa, 16, 500. * CUT); return x, e.sum(1) / e.sum()


def at_once(steps, kappa, side, size, T, part=None, g=1.2):
    """No level wave: a small still one in the middle of a whole lattice, with one kind of step along each of its directions. The energy at every node at the start and at the end."""
    q = len(steps); shape = (side,) * q; x = np.indices(shape) - side // 2; f = FAINT * np.exp(-(x ** 2).sum(0) / 4 / size ** 2).ravel(); u, v = (np.einsum("x,ds->xds", f, a if part is None else a[:, [part]]).reshape(4 * f.size, -1) for a in starts(2, kappa))
    A, B = tables(shape, 2, kappa, [level(m, 2, g)[0] / np.linalg.norm(m) for m in steps]); e0 = energy(shape, 4, u, v); return e0.sum(-1), energy(shape, 4, *go(A, B, 4, u, v, T * CUT, .2)).sum(-1)


def ways(e0, e1):
    """How far the energy has spread along each direction, and how far from round it lies."""
    q = e0.ndim; x = np.indices(e0.shape) - e0.shape[0] // 2; s = lambda e, p: np.array([(e * x[a].astype(float) ** p).sum() for a in range(q)]) / e.sum(); r4 = (e1 * (x ** 2).sum(0).astype(float) ** 2).sum() / e1.sum()
    return np.sqrt(np.maximum(s(e1, 2) - s(e0, 2), 0)), (s(e1, 4).sum() / r4 - 3 / (q + 2)) / (1 - 3 / (q + 2))


def same_law():
    """The model's own class against this script's tables: 50 of its steps on a chain; its force with links on three axes, got by turning the lattice; and a whole lattice of ten directions against its chain."""
    rng = np.random.default_rng(1); new = lambda: (lambda a: .15 * (a + a.T))(rng.normal(size=(4, 4))); link = new(); lat = M.Lattice(2, N=60); u, v = .4 * rng.normal(size=(2, 60, 4)); A, B = tables((60,), 2, KEY, [link]); a, b = go(A, B, 4, u.reshape(-1, 1), v.reshape(-1, 1), 50 * M.DT, M.DT); w = np.broadcast_to(link, (60, 4, 4))
    for _ in range(50): u, v = lat.step_rk4(u, v, w, w)
    chain = max(abs(a[:, 0] - u.ravel()).max(), abs(b[:, 0] - v.ravel()).max()); s = 6; lat = M.Lattice(2, q=3, shape=s); links = [new() for _ in range(3)]; u, v = .4 * rng.normal(size=(2, s ** 3, 4)); f = lat.force(u, v)
    for ax, link in enumerate(links): w = np.broadcast_to(link, (s ** 3, 4, 4)); p, q = (np.moveaxis(z.reshape(s, s, s, 4), ax, 0).reshape(-1, 4) for z in (u, v)); f = f + np.moveaxis((lat.force(p, q, w, w) - lat.force(p, q)).reshape(s, s, s, 4), 0, ax).reshape(-1, 4)
    three = abs(force(*tables((s,) * 3, 2, KEY, links), 4, u.reshape(-1, 1), v.reshape(-1, 1))[:, 0] - f.ravel()).max()
    m = rng.integers(-1, 2, 10).astype(float); at = (np.tensordot(m, np.indices((3,) * 10), 1) % 3).astype(int).ravel(); c = .4 * rng.normal(size=(2, 3, 4)); u, v = go(*tables((3,) * 10, 2, KEY, [LINKS * .3 * t for t in kinds(4)]), 4, c[0][at].reshape(-1, 1), c[1][at].reshape(-1, 1), 2., .05)
    link, steps = level(m, 2); a, b = go(*tables((3,), 2, KEY, [link], steps), 4, c[0].reshape(-1, 1), c[1].reshape(-1, 1), 2., .05); return chain, three, max(abs(u[:, 0].reshape(-1, 4) - a.reshape(3, 4)[at]).max(), abs(v[:, 0].reshape(-1, 4) - b.reshape(3, 4)[at]).max())


# ------------------------------------------------------------------------------------------------ scoring
def work(job): return job[0], job[1](*job[2])
def near(x, want, by): return W.within(x, want - by, want + by)
def part(x, want, share=.01): return near(x, want, share * want)
def root(e): return np.sqrt(np.maximum(e, 0))


def opens(V):
    """From the tables of speeds of all the kinds: the speeds at which parts are carried apart (root mean square over the parts), largest first; those directions; and the shared speed."""
    m = V.shape[1]; t = np.trace(V, axis1=1, axis2=2).real / m; X = V - t[:, None, None] * np.eye(m); e, E = np.linalg.eigh(np.einsum("aij,bji->ab", X, X).real / m); return root(e[::-1]), E[:, ::-1], np.linalg.norm(t)


def span(E, F): return float((np.linalg.norm(np.linalg.qr(E)[0].T @ np.linalg.qr(F)[0]) ** 2) / E.shape[1])       # 1 if two sets of directions span the same space


def main():
    e10 = np.eye(10); dirs = [e10[a] for a in range(10)] + [e10[a] + e10[b] for a in range(10) for b in range(a + 1, 10)]; draw = np.random.default_rng(11).integers(-1, 2, (24, 10)).astype(float)
    cases = {"two parts": (2, KEY), "no key": (2, 0.), "one part": (1, KEY), "three parts": (3, KEY), "four parts": (4, KEY), "one part, no key": (1, 0.)}; pair = ((0, 2, 1), (1, 3, 1)); half = [(-103.65, .5), (103.65, .5)]
    both = {"two parts": [(along(2, *pair), half), (along(2, (0, 0, 1), (1, 1, 1), (2, 2, -1), (3, 3, -1)), half)],
            "no key": [(along(2, (0, 1, 1)), [(-212.13, .25), (0, .5), (212.13, .25)]), (along(2, *pair), [(-150, .5), (150, .5)])],
            "three parts": [(along(3, *pair), [(-103.65, 1 / 3), (0, 1 / 3), (103.65, 1 / 3)]), (along(3, *pair, (0, 4, 1), (1, 5, 1), (2, 4, 1), (3, 5, 1)), [(-119.68, 1 / 3), (59.84, 2 / 3)])],
            "four parts": [(along(4, *pair), [(-103.65, .25), (0, .5), (103.65, .25)]), (along(4, *pair, (4, 6, 1), (5, 7, 1)), [(-73.29, .5), (73.29, .5)])],
            "one part, no key": [(along(1, (0, 1, 1)), [(-212.13, .5), (212.13, .5)]), (along(1, (0, 0, 1), (1, 1, -1)), [(-212.13, .5), (212.13, .5)])]}
    s3, s3b = along(2, (0, 0, 1), (1, 1, 1), (2, 2, -1), (3, 3, -1)), along(2, (0, 0, 1), (1, 1, -1), (2, 2, -1), (3, 3, 1)); s2 = along(2, (0, 3, 1), (1, 2, -1)); pairs = {"two of the three": (THREE, s3), "one of the three, one of the six": (THREE, s3b), "two of the six": (SIX, s3b)}
    jobs = [(("ball", p), at_once, ((THREE, s2, s3), KEY, 72, 4, 40., p)) for p in (0, 1)] + [(("ring", k, name), at_once, (st, k, 184, 7, 100.)) for k in (0., KEY) for name, st in pairs.items()] + [("law", same_law, ())]
    jobs += [(("ten", s, i), spread, (m, s)) for s in SIZES[::-1] for i, m in enumerate(dirs)] + [(("light", k, s, i), spread, (m, s, FAINT, k, 1000., .05)) for k, s in ((.02, 64), (.02, 32), (.02, 16), (.005, 32), (0., 32)) for i, m in enumerate((THREE, SIX))]
    jobs += [(("apart", c, s, k), speeds, (n, kap, s, k)) for c, (n, kap) in cases.items() for s in SIZES[:2] for k in range(n * (2 * n + 1))] + [(("lumps", c, i), lumps, (m, *cases[c])) for c, two in both.items() for i, (m, _) in enumerate(two)]
    jobs += [(("any", i), spread, (m, 16)) for i, m in enumerate(draw)] + [(("uneven", k), speeds, (2, KEY, 32, k, -1, UNEVEN)) for k in range(10)] + [(("other", k), speeds, (2, KEY, 32, k, 1)) for k in range(10)]
    jobs += [(("strong", b, s, i), spread, (m, s, b)) for b, s in ((.001, 64), (.01, 64), (.1, 64), (.01, 32)) for i, m in enumerate((THREE, SIX, ALL))] + [("fine", spread, (THREE, 32, FAINT, KEY, 200., .02))]
    with Pool(min(4, os.cpu_count() or 1)) as pool: R = dict(pool.imap_unordered(work, jobs, chunksize=1))

    i, j = np.triu_indices(10); d = np.array([m / np.linalg.norm(m) for m in dirs]); ten, shared, G = {}, {}, {}
    for s in SIZES: g = np.linalg.solve(d[:, i] * d[:, j] * np.where(i == j, 1, 2), np.array([R["ten", s, a][1] for a in range(55)])); q = np.zeros((10, 10)); q[i, j] = q[j, i] = g; G[s] = q; e, E = np.linalg.eigh(q); ten[s] = root(e[::-1]), E[:, ::-1]; shared[s] = np.array([R["ten", s, a][0] for a in range(10)])
    J = M.rho(1j * np.eye(2)); B = kinds(4); X = (B - J @ B @ J) / 2; X = X - np.trace(X, axis1=1, axis2=2)[:, None, None] * np.eye(4) / 4; u, sv, _ = np.linalg.svd(X.reshape(10, -1)); mine = u[:, :3]
    want = {16: (.1056, .0199, .0189), 32: (.1041, .0099, .0094), 64: (.1038, .0050, .0047)}; top = {s: ten[s][0][:3] for s in SIZES}; rest = {s: ten[s][0][3:] for s in SIZES}; keep = ten[64][0] / np.maximum(ten[16][0], 1e-30); n_open = int((keep > .9).sum())
    print("THE COUNT  two complex parts, the model's own kappa (%.4f), ten kinds of step offered and none chosen. Opening speed of the ten, largest first:" % KEY)
    for s in SIZES: print("   waves of %d nodes: %s (%s) | %s (%s) | %s (%s)" % (s, W.row(top[s], 5), W.within(max(abs(top[s] / want[s][0] - 1)), 0, .01), W.row(rest[s][0], 5), part(rest[s][0], want[s][1], .05), W.row(rest[s][1:], 5), W.within(max(abs(rest[s][1:] / want[s][2] - 1)), 0, .05)))
    print("   open: %d (predicted 3). Kept from 16 to 64 nodes: %s by the first three, at most %.2f by the others. The three differ by %.2f%% at 64 nodes (%s)" % (n_open, W.row(keep[:3], 3), keep[3:].max(), 100 * (top[64].max() / max(top[64].min(), 1e-30) - 1), W.within(top[64].max() / max(top[64].min(), 1e-30), 1, 1.01)))
    print("   the three it opened are the three that respect J and pull the parts apart: %.6f of their span (%s)" % (span(ten[64][1][:, :3], mine), W.within(span(ten[64][1][:, :3], mine), .999, 1.0001)))
    t = {s: np.linalg.norm(shared[s]) for s in SIZES}; even = ALL / 2; print("THE SHARED STEP  the whole wave is carried at %s (%s), along the step that all parts take alike (%.6f); there it opens at %s" % (W.row([t[s] for s in SIZES], 5), W.within(max(abs(t[s] / .1036 - 1) for s in SIZES), 0, .01), abs(shared[64] @ even) / max(t[64], 1e-30), W.row([root(even @ G[s] @ even) for s in SIZES], 5)))
    un = draw / np.linalg.norm(draw, axis=1)[:, None]; got = np.array([(R["any", a][0], root(R["any", a][1])) for a in range(24)]); told = np.array([(a @ shared[16], root(a @ G[16] @ a)) for a in un]); off = abs(got - told).max(0)
    print("ANY DIRECTION  24 drawn at random: opening speeds %.4f to %.4f; off what the count gives by at most %.5f (%s), the speed of the whole by at most %.5f (%s)" % (got[:, 1].min(), got[:, 1].max(), off[1], W.within(off[1], 0, .001), off[0], W.within(off[0], 0, .001)))

    print("OTHER NODES, AND NO KEY  kinds offered; directions in which parts are carried apart (root mean square speed, waves of 16 and of 32 nodes); the whole"); counts, front = {}, {}
    for c, (n, kap) in cases.items():
        a = [opens(np.array([R["apart", c, s, k] for k in range(n * (2 * n + 1))])) for s in SIZES[:2]]; k = [int((x[0] > .01).sum()) for x in a]; counts[c] = k[0] if k[0] == k[1] else -1; aim = {"two parts": 3, "no key": 9, "one part": 0, "three parts": 8, "four parts": 15, "one part, no key": 2}[c]
        print("   %-17s %2d offered, %2d open (%s)%s; the next at most %.5f; the whole %.4f" % (c + ":", n * (2 * n + 1), counts[c], "as predicted" if counts[c] == aim else "NOT %d" % aim, "" if not k[0] else ": %s and %s" % tuple("%.4f to %.4f" % (x[0][:q].min(), x[0][:q].max()) for x, q in zip(a, k)), max(x[0][q] if q < len(x[0]) else 0 for x, q in zip(a, k)), a[1][2]))
    print("   where a wave of 16 nodes has gone by time 500, links of 0.6, along two directions of each")
    for c, two in both.items():
        front[c] = []
        for a, (m, spots) in enumerate(two):
            x, p = R["lumps", c, a]; cut = [-np.inf] + [(s[0] + r[0]) / 2 for s, r in zip(spots, spots[1:])] + [np.inf]; inside = [(x >= lo) & (x < hi) for lo, hi in zip(cut, cut[1:])]; sh = [p[w].sum() for w in inside]; at = [(p[w] @ x[w]) / max(p[w].sum(), 1e-30) for w in inside]; front[c].append((at[-1] - at[0]) / 2)
            ok = all(abs(g - s[1]) <= .01 and abs(y - s[0]) <= max(1, .01 * abs(s[0])) for g, y, s in zip(sh, at, spots)); print("   %-17s direction %d: %s (%s)" % (c + ":", a + 1, ";  ".join("%.3f at %+.1f" % (g, y) for g, y in zip(sh, at)), "in range" if ok else "OUT OF RANGE"))
    ratio = {c: max(f) / max(min(f), 1e-30) for c, f in front.items()}; print("   fastest front over slowest: %s" % ";  ".join("%s %.3f" % z for z in ratio.items()))

    g = lambda k, s: [root(R["light", k, s, a][1]) for a in (0, 1)]; print("THE KEY HELD LIGHTLY  one of the three | one of the six")
    for k, s, aim in ((.02, 16, .0426), (.02, 32, .0254), (.02, 64, .0152), (.005, 32, .082), (0., 32, .150)): a = g(k, s); print("   kappa %.3f, waves of %d nodes: %.4f (%s) | %.4f (%s)" % (k, s, a[0], W.within(a[0], .149, .151), a[1], part(a[1], aim, .05)))
    a = opens(np.array([R["uneven", k] for k in range(10)])); print("AN UNEVEN OFFER  %d open: %s (%s); the next %.5f (%s)" % ((a[0] > .01).sum(), W.row(a[0][:3], 4), W.within(max(abs(a[0][:3] / np.array([.1607, .1200, .0678]) - 1)), 0, .01), a[0][3], W.within(a[0][3], 0, .001)))
    print("A STRONGER WAVE  one of the three | one of the six | the shared one")
    for b, s, aim in ((.001, 64, (.1040, .0088, .0089)), (.01, 64, (.1064, .0239, .0240)), (.1, 64, (.128, .074, .074)), (.01, 32, (.1067, .0253, .0255))): a = [root(R["strong", b, s, k][1]) for k in range(3)]; print("   height %.3f, %d nodes: %s" % (b, s, " | ".join("%.4f (%s)" % (y, part(y, w, .05)) for y, w in zip(a, aim))))
    a, b = (opens(np.array([R[key + (k,)] for k in range(10)])) for key in (("other",), ("apart", "two parts", 32))); print("THE OTHER SENSE OF TURNING  %d open: %s (%s); the next %.5f; the whole %.4f (%s); the same three: %.6f of their span (%s)" % ((a[0] > .01).sum(), W.row(a[0][:3], 4), W.within(max(abs(a[0][:3] / .1963 - 1)), 0, .01), a[0][3], a[2], part(a[2], .1963), span(a[1][:, :3], b[1][:, :3]), W.within(span(a[1][:, :3], b[1][:, :3]), .999, 1.0001)))

    print("TWO AND THREE DIRECTIONS AT ONCE  how far a small still wave has spread along each, and how far from round (0 round, 1 a star along the axes)"); aims = {(0., n): (44.3, 44.3) for n in pairs}; aims.update({(KEY, n): a for n, a in zip(pairs, ((31.8, 31.8), (41.7, 1.6), (1.7, 1.7)))})
    for (k, n), aim in aims.items(): w, o = ways(*R["ring", k, n]); print("   %-12s %-34s %s (%s)%s" % ("key held," if k else "no key held,", n + ":", W.row(w, 2), "in range" if all(abs(y - z) <= max(.5, .02 * z) for y, z in zip(w, aim)) else "OUT OF RANGE", "" if aim[0] != aim[1] or aim[0] < 5 else "; from round %.4f (%s)" % (o, W.within(abs(o), 0, .02))))
    w, o = ways(*(R["ball", 0][a] + R["ball", 1][a] for a in (0, 1))); print("   %-12s %-34s %s (%s); from round %.4f (%s)" % ("key held,", "all of the three:", W.row(w, 2), "in range" if max(abs(w / 11.4 - 1)) <= .02 else "OUT OF RANGE", o, W.within(abs(o), 0, .02)))
    law = R["law"]; fine = root(R["fine"][1]) - root(R["ten", 32, 10 + [(a, b) for a in range(10) for b in range(a + 1, 10)].index((2, 6))][1]); kept = max(v[2] for k, v in R.items() if k[0] in ("ten", "any", "light", "strong"))
    print("CONTROLS  off the model's own class: a chain %.1e (%s), three axes %.1e (%s); a whole lattice of ten directions off its chain %.1e (%s); a step of 0.02: %.1e (%s); energy off by at most %.1e (%s)" % (law[0], W.within(law[0], 0, 1e-12), law[1], W.within(law[1], 0, 1e-12), law[2], W.within(law[2], 0, 1e-12), fine, W.within(abs(fine), 0, 1e-5), kept, W.within(kept, 0, 1e-4)))
    lines = {"exactly three of ten stay open": n_open == 3 and bool((keep[3:] < .35).all()), "they are alike": top[64].max() <= 1.01 * top[64].min(), "the shared step is as fast": abs(t[64] / max(top[64].mean(), 1e-30) - 1) <= .01,
             "the other counts": [counts[c] for c in ("no key", "one part", "three parts", "four parts")] == [9, 0, 8, 15], "the others are not alike": min(ratio[c] for c in ("no key", "three parts", "four parts")) >= 1.1}
    print("THE PASS LINE  %s.  J9 %s" % (";  ".join("%s: %s" % (k, "yes" if v else "NO") for k, v in lines.items()), "PASSES" if all(lines.values()) else "DOES NOT PASS"))


if __name__ == "__main__":
    main()
