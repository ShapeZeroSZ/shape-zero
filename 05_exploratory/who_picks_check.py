#!/usr/bin/env python3
"""
who_picks_check.py -- part of the base, not yet joined to the model. J7 of JOINING.md: the square rule and the model's triad.
Run at the owner's word (2027-01-02): "Yes please, go on to J7". The definitions and the way of meeting below are this side's, labelled as such. Like the
other joins, J7 stays in this folder whatever its result.

THE CLAIM (JOINING.md, J7). SQUARE_RULE.md proves: if the chance of an answer depends on its amount alone, and a whole can be split in three with any amounts,
then the chance is the amount, the square of the size. The model splits in three: its node can carry three colours, from the three roles (P7). But the model
has no chance in it, and is not known to have anything that picks one colour of the three (open thread B-4). So there are two questions. Does anything in
the model pick? If so, does it pick each colour as often as its amount?
FOUND BY READING THE MODEL (04_scripts/session/model.py; 00_START_HERE/MODEL_SPEC.md sec 1a), before any run.
  Colours act on one another in one place only: the well at each node, -(sqrt5 + |psi|) psi, where |psi| is one size over all the colours together. It treats
  every colour, and every mix of colours, alike. So do the held turn (kappa) and the coupling from node to node. It follows exactly that a packet left alone
  keeps each colour's amount for ever. Alone, nothing picks. What is left is a meeting: a second packet passing through the same nodes shares the one size
  |psi| with the first (the record's K4, C54 in 03_current/PREMISE_LEDGER.md). Links are left out: they turn colours, the same way whatever the amounts.
THE DEFINITIONS, this side's.
  AMOUNT: a colour's share of the charge that the held turn keeps, the sum over nodes of (kappa/2)|psi_j|^2 - Im(conj(psi_j) dpsi_j/dt). It adds over every
  split, and it stays fixed while the packet is alone. A CORRECTION: this side told the owner that a colour's share of the energy is its squared size by
  definition. That holds only for small packets. At larger sizes the energy has a part in |psi|^3 that belongs to all the colours at once.
  THE OBSERVED (the owner's 2): a lump that stands still in the lattice, neighbours opposite in sign, held together by the well. Every colour has the same
  shape, so its shares of charge, size and energy are one number.
  THE OBSERVER (the owner's 0): the model's own packet (width 8, K0 = pi/2), of one pure colour, sent through the lump. It leaves and is not seen again.
  THE OBSERVATION (the owner's 1): the meeting. Placing the owner's three names so is this side's reading.
  CHANCE IS PUT IN BY HAND: observers of each colour are equally likely and come in random order, from either side. Nothing in the model does this.
  SETTLED: one colour has more than 0.99 of the lump (0.9 in the direct runs).
  THE MAP: one visit is measured in the lattice at 13 shares and 4 timings. Many visits are then worked out from that table, as if the lump were otherwise
  the same each time. The direct runs test that "as if".
  FOUR SETTINGS, (height of the lump, height of the observer): 1 (0.1, 0.1), 2 (0.2, 0.2), 3 (0.8, 0.2), 4 (0.8, 0.4).
WORKED OUT ON PAPER (2027-01-02), and with a calculator that holds only these formulas, before any run.
  An observer pulls the lump towards its own colour: a share p rises by pull x p(1 - p), and the other colours keep their proportions. So visits in random
  order walk the lump to one pure colour, where it stays.
  The chance of ending in a colour is exactly its share if visits on average give nothing and take nothing. This is the fair game of the "gambler's ruin", used
  for the collapse of a state by P. Pearle (arXiv:1209.5082). With two colours it needs only the same pull at p and at 1 - p. With three it needs the same pull
  at every share, by the same adding-up step as in SQUARE_RULE.md's proof. Where the pull rises with the share, the largest share wins more often than its
  share; where it falls, less often.
  A simple theory of the meeting (both shapes stay rigid, and the two colours turn about their sum) gives a pull that is not the same at every share. Its
  numbers are the predictions, and it is rough: up to a third out in the pull for the tall lump.

PREDICTIONS, committed before any run.
  P1  ALONE: a packet of three colours with different shapes (amounts 0.5, 0.3, 0.2; size about 0.5), followed for 400 with the model's own code: no colour's
      amount changes by more than 0.00001. Its share of the energy, and of the squared size, moves by more than 0.001 and less than 0.05. At size 0.001 the
      three shares agree within 0.002.
  P2  ONE VISIT, every setting: the observer's colour gains at every share between 0 and 1. The other two colours keep their proportions. A colour not in
      the lump is not brought in (below 0.005). The lump stays one mix (one mix holds 0.98 of it) and keeps nine tenths of its charge.
  P3  THE PULL at half share: 1: 0.061 (0.05 to 0.075); 2: 0.17 (0.14 to 0.21); 3: 0.21 (0.15 to 0.28); 4: 1.7 (1.2 to 2.2). From share 0.05 to share 0.95 it
      rises by a tenth or more at 1 and 2, changes by less than a tenth at 3, and falls by half or more at 4.
  P4  THE CHANCE, the pass line: J7 passes if at all four settings every lump settles and each colour's chance is within 0.02 of its share. PREDICTED: it
      does not pass. Every lump settles, but from shares 0.6, 0.3, 0.1 the first colour's chance is 1: 0.81 (0.75 to 0.87); 2: 0.69 (0.64 to 0.74); 3: 0.61
      (0.57 to 0.65); 4: 0.53 (0.45 to 0.57).
  P5  THE AMOUNT ALONE (assumption 1 of SQUARE_RULE.md): a colour with 0.4, against one other colour and against two with 0.3 each, has the chances 1: 0.29 and
      0.475; 2: 0.36 and 0.43; 3: the same within 0.02; 4: 0.435 and 0.38 (each within 0.05, and ordered so). So the same amount has different chances.
  P6  TWO COLOURS: with only two colours, setting 2 gives close to SQUARE_RULE.md's own example of another rule, 3t^2 - 2t^3: within 0.03 at 0.1, 0.2, 0.3, 0.4.
  P7  DIRECT, setting 4: 96 lumps with shares 0.9, 0.05, 0.05, each followed in the lattice itself through 14 observers. At least 75 settle above 0.9. The
      first colour is on top in 60 to 80 of the 96, where its share would give 86, give or take 3. The map, given the same observers in the same order, names
      the same colour in at least 80 of 96.
  P8  DIRECT, setting 2: 16 lumps from 0.6, 0.3, 0.1 through 20 observers: the map follows each share within 0.03 on average.
  CONTROLS
      A pull that is 0.5 at every share gives each colour its share, within 0.01.
      Observers of random mixes of colour, setting 4: at most 4 of 24 lumps are above 0.9 after 14 visits. So the three answers come from the observers' three
      colours, not from the lump.
      One whole visit with the model's own code and step (0.02) gives the same share as this script's faster stepper (0.05), within 0.001.
      Reading the lump again 40 later changes no share by more than 0.003.
  A MISS: any number outside its range. If the chance is the share at every setting, the prediction is wrong and J7 passes as far as this way of meeting goes.
  BEFORE THE COMMIT the script was tried on random fields, and as a whole with the time cut to 3 in 100, so that no observer came near a lump. That trial
  showed P1's packets for the first 12 of their 400: the charge moved by less than 0.00001, the energy by 0.0038, the squared size by 0.0078, and at size
  0.001 the three shares agreed within 0.0002. So P1 is not blind. Its ranges were written before the trial and have not been changed.
usage: python3 who_picks_check.py        (about a minute on four cores)
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[_k] = "1"   # one thread in each worker
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "04_scripts" / "session"))
import model as M                                      # noqa: E402  the model, read and not changed

KAP, SQ5, H = M.KAPPA, M.SQ5, 0.05                      # H: this script's step; the model's own is 0.02
SPEED = np.sin(M.K0) / (M.Lattice(1).omega + KAP / 2)   # of the observer
# setting: lump, observer, nodes, start distance, distance at the reading, half-width of the window read
SETTINGS = {1: (0.1, 0.1, 240, 60, 68, 34), 2: (0.2, 0.2, 160, 48, 52, 24), 3: (0.8, 0.2, 160, 48, 52, 24), 4: (0.8, 0.4, 160, 48, 52, 24)}
SHARES = np.array([0, .02, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .98, 1])
AGAIN = 40.0                                            # the second reading, this much later
CUT = 1.0                                               # below 1 only in the trial before the commit


class Stepper:
    """The model's force and its RK4 for many one-dimensional lattices at once. Fields are (2, colours, lattices, nodes): real and imaginary parts."""

    def __init__(self, shape, h):
        self.h, self.a, self.U, self.W, self.du, self.dv, self.q = (h,) + tuple(np.zeros(shape) for _ in range(6))
        self.r = np.zeros(shape[2:])

    def force(self, u, v):
        a, q, r = self.a, self.q, self.r
        np.multiply(u, u, out=q); q.sum(axis=(0, 1), out=r); np.sqrt(r, out=r); r += SQ5 + 2 * M.C; np.multiply(u, r, out=q)
        np.add(u[..., 2:], u[..., :-2], out=a[..., 1:-1]); a[..., 0] = u[..., 1] + u[..., -1]; a[..., -1] = u[..., 0] + u[..., -2]
        a *= M.C; a -= q; np.multiply(v, KAP, out=q); a[0] -= q[1]; a[1] += q[0]

    def add(self, x, factor, to): np.multiply(x, factor, out=self.q); to += self.q

    def run(self, u, v, steps):
        h, a, U, W, du, dv = self.h, self.a, self.U, self.W, self.du, self.dv
        for _ in range(steps):
            self.force(u, v); np.multiply(v, h / 6, out=du); np.multiply(a, h / 6, out=dv)
            np.multiply(v, h / 2, out=U); U += u; np.multiply(a, h / 2, out=W); W += v
            for look in (h / 2, h):
                self.force(U, W); self.add(W, h / 3, du); self.add(a, h / 3, dv)
                np.multiply(W, look, out=U); U += u; np.multiply(a, look, out=W); W += v
            self.force(U, W); self.add(W, h / 6, du); self.add(a, h / 6, dv); u += du; v += dv


def lump(A, N):
    """The standing lump: E f = f^2 + f(x+1) + f(x-1), psi = (-1)^x f e^(-i Om t), Om^2 + kappa Om = sqrt5 + 2 + E. Newton from the smooth shape."""
    x = np.arange(N) - N // 2; E = 2 + A / 1.5; f = A / np.cosh(np.sqrt(A / 1.5) * x / 2) ** 2; near = np.roll(np.eye(N), 1, 0) + np.roll(np.eye(N), -1, 0)
    for _ in range(50): f = f - np.linalg.solve(np.diag(2 * f - E) + near, f * f - E * f + near @ f)
    return (-1.0) ** x * f, 0.5 * (-KAP + np.sqrt(KAP ** 2 + 4 * (SQ5 + 2 + E)))


def observer(b, N, D):
    """The model's own packet at one colour, from the left and, mirrored, from the right: field and its rate, each (2 sides, nodes)."""
    u, v = M.Lattice(1, N=N).packet(amp=b, n0=N // 2 - D, width=8.0, per_mode=True); back = (2 * (N // 2) - np.arange(N)) % N
    return tuple(np.stack([z, z[back]]) for z in (u[:, 0] + 1j * u[:, 1], v[:, 0] + 1j * v[:, 1]))


def real(z): return np.stack([z.real, z.imag])
def cplx(u): return u[0] + 1j * u[1]


def centre(u):
    """Where each lump is: the node with the most in the five around it, within 30 of the middle."""
    d = (u ** 2).sum((0, 1)); N = d.shape[-1]; s = sum(np.roll(d, k, -1) for k in range(-2, 3)); return N // 2 - 30 + s[:, N // 2 - 30:N // 2 + 31].argmax(-1)


def charge(u, v, mid, half):
    """The colour-by-colour charge (lattices, colours, colours) within `half` nodes of `mid`: its diagonal is each colour's charge."""
    idx = ((mid[:, None] + np.arange(-half, half + 1)) % u.shape[-1])[None]; P, D = (np.take_along_axis(cplx(z), idx, 2) for z in (u, v))
    s = lambda a, b: np.einsum("jbx,kbx->bjk", a, b.conj()); return KAP / 2 * s(P, P) + 0.5j * (s(D, P) - s(P, D))


def share(Q): d = np.einsum("bjj->bj", Q).real; return d / d.sum(1, keepdims=True)
def whole(Q): return np.einsum("bjj->b", Q).real
def onemix(Q): return np.linalg.eigvalsh(Q)[:, -1] / whole(Q)
def steps(D, away): return int(round(CUT * (D + away) / SPEED / H / 10)) * 10


def visit(job):
    """One observer of the first colour through lumps of the given mixes. Returns shares at the reading and again later, charge kept, one-mix, charge at start."""
    setting, mixes, phases = job; A, b, N, D, away, half = SETTINGS[setting]; f, Om = lump(A, N); ps, dps = observer(b, N, D)
    c = np.array(mixes, complex).T; o = np.zeros_like(c); o[0] = np.exp(1j * np.array(phases)); mid = np.full(c.shape[1], N // 2)
    u = real(c[..., None] * f + o[..., None] * ps[0]); v = real(-1j * Om * c[..., None] * f + o[..., None] * dps[0])
    Q0 = charge(u, v, mid, half); S = Stepper(u.shape, H); S.run(u, v, steps(D, away)); Q = charge(u, v, centre(u), half)
    S.run(u, v, int(CUT * AGAIN / H)); Q2 = charge(u, v, centre(u), half)
    return share(Q), share(Q2), whole(Q) / whole(Q0), onemix(Q)


def sequence(job):
    """Lumps followed in the lattice through many observers, one after another. After each visit the lump is moved to the middle and all else is cleared."""
    setting, start, count, visits, kind, chunk = job; A, b, N, D, away, half = SETTINGS[setting]; f, Om = lump(A, N); ps, dps = observer(b, N, D)
    rng = np.random.default_rng([setting, kind == "random", chunk]); order = rng.integers(0, 3, (visits, count)); side = rng.integers(0, 2, (visits, count))
    c = np.sqrt(np.array(start))[:, None] * np.ones(count); psi = c[..., None] * f.astype(complex); dpsi = -1j * Om * psi; B = np.arange(count); S = None; Qs = []
    for s in range(visits):
        o = np.zeros((3, count), complex); o[order[s], B] = 1
        if kind == "random": o = rng.normal(size=(3, count)) + 1j * rng.normal(size=(3, count)); o /= np.linalg.norm(o, axis=0)
        o = o * np.exp(2j * np.pi * rng.random(count)); u = real(psi + o[..., None] * ps[side[s]]); v = real(dpsi + o[..., None] * dps[side[s]])
        S = S or Stepper(u.shape, H); S.run(u, v, steps(D, away)); mid = centre(u); Qs.append(charge(u, v, mid, half))
        take = ((mid[:, None] + np.arange(-half, half + 1)) % N)[None]; keep = slice(N // 2 - half, N // 2 + half + 1)
        for new, old in ((psi, u), (dpsi, v)): new[...] = 0; new[..., keep] = np.take_along_axis(cplx(old), take, 2)
    N0 = (Om + KAP / 2) * (f ** 2).sum(); return order, np.array([share(Q) for Q in Qs]), np.array([whole(Q) for Q in Qs]) / N0, np.array([onemix(Q) for Q in Qs])


def own_code(job):
    """The same single visit with the model's own class, force and step (0.02)."""
    setting, mix = job; A, b, N, D, away, half = SETTINGS[setting]; f, Om = lump(A, N); lat = M.Lattice(2, N=N); c = np.array(mix)
    u, v = lat.packet(amp=b, n0=N // 2 - D, width=8.0, colour=0, per_mode=True)
    for j in range(2): u[:, 2 * j] += c[j] * f; v[:, 2 * j + 1] += -Om * c[j] * f
    for _ in range(int(round(steps(D, away) * H / M.DT))): u, v = lat.step_rk4(u, v, None, None)
    u, v = (np.stack([z[:, 0::2].T, z[:, 1::2].T])[:, :, None] for z in (u, v)); return share(charge(u, v, centre(u), half))[0]


def alone(size):
    """Three colours with different shapes, left alone, with the model's own code. Shares of charge, of energy and of squared size, every 2 in time."""
    lat = M.Lattice(3, N=256); w = np.array([4., 8., 12.]); a = np.sqrt(np.array([.5, .3, .2]) / w); a *= size / a[0]; u, v = np.zeros((2, 256, 6))
    for j, n0 in enumerate((60, 66, 54)): du, dv = lat.packet(amp=a[j], n0=n0, width=w[j], colour=j, per_mode=True); u += du; v += dv
    rows = []; off = 0
    for s in range(int(CUT * 400 / M.DT) + 1):
        if s % 100 == 0:
            P, D, r = u[:, 0::2] + 1j * u[:, 1::2], v[:, 0::2] + 1j * v[:, 1::2], np.linalg.norm(u, axis=1)[:, None]
            q = (KAP / 2 * abs(P) ** 2 - (P.conj() * D).imag).sum(0); z = (abs(P) ** 2).sum(0)
            e = (abs(D) ** 2 / 2 + SQ5 / 2 * abs(P) ** 2 + abs(np.roll(P, -1, 0) - P) ** 2 / 2 + r * abs(P) ** 2 / 3).sum(0)
            off = max(off, abs(e.sum() / lat.energy(u, v) - 1)); rows.append([x / x.sum() for x in (q, e, z)])
        u, v = lat.step_rk4(u, v, None, None)
    return np.array(rows), off


def still(setting):
    """The lump alone, for the length of a visit: the largest change of size at any node, as a part of its height."""
    A, b, N, D, away, half = SETTINGS[setting]; f, Om = lump(A, N); c = np.sqrt([.6, .3, .1])[:, None, None]; u, v = real(c * f + 0j), real(-1j * Om * c * f)
    S = Stepper(u.shape, H); S.run(u, v, steps(D, away)); return abs(f).max(), Om, abs(np.sqrt((u ** 2).sum((0, 1)))[0] - abs(f)).max() / abs(f).max()


def pulled(P, j, pull):
    """One visit on the map: lumps P (lumps, colours), observers' colours j."""
    i = np.arange(len(P)); p = P[i, j]; d = pull(p) * p * (1 - p); P = P * np.maximum((1 - p - d) / np.maximum(1 - p, 1e-15), 0)[:, None]; P[i, j] = p + d; return P


def chances(job):
    """How often lumps end in each colour: 20,000 lumps on the map, observers in random order, until one colour has more than 0.99."""
    table, start, seed = job; n = 20000; rng = np.random.default_rng(seed); m = len(start); P = np.tile(np.array(start, float), (n, 1)); won = np.zeros(m); when = []
    pull = lambda p: np.interp(p, *table)
    for s in range(1, 12001):
        P = pulled(P, rng.integers(0, m, len(P)), pull)
        done = P.max(1) > .99; won += np.bincount(P[done].argmax(1), minlength=m); when += [s] * int(done.sum()); P = P[~done]
        if not len(P): break
    return won / n, len(P), int(np.median(when)) if when else 0


def within(x, lo, hi): return "in range" if lo <= x <= hi else "OUT OF RANGE"
def row(x, d=3): return " ".join("%.*f" % (d, y) for y in np.atleast_1d(x))


def main():
    M_check = np.random.default_rng(1).normal(size=(2, 2, 3, 1, 64)) * .3; lat = M.Lattice(3, N=64); u, v = M_check[0].copy(), M_check[1].copy()
    flat = lambda z: np.stack([z[0, :, 0], z[1, :, 0]], 1).reshape(6, -1).T; mu, mv = flat(u), flat(v); Stepper(u.shape, M.DT).run(u, v, 25)
    for _ in range(25): mu, mv = lat.step_rk4(mu, mv, None, None)
    print("THE STEPPER is the model's: 25 steps of 0.02 on random fields, same to a part in 10^12: %s" % (max(abs(flat(u) - mu).max(), abs(flat(v) - mv).max()) < 1e-12))

    turn = np.pi / 2 * np.arange(4); mixes = [(np.sqrt(p), np.sqrt(1 - p)) for p in SHARES for _ in turn]; phases = list(turn) * len(SHARES); cut = len(mixes) // 4
    with Pool(min(4, os.cpu_count() or 1)) as pool:
        J = lambda f, *a: pool.apply_async(f, a)
        ask = {"alone": J(alone, .5), "small": J(alone, .001), "own": J(own_code, (4, mixes[28]))}
        seq = {4: [J(sequence, (4, (.9, .05, .05), 12, 14, "pure", k)) for k in range(8)], "random": [J(sequence, (4, (.6, .3, .1), 12, 14, "random", k)) for k in range(2)],
               2: [J(sequence, (2, (.6, .3, .1), 8, 20, "pure", k)) for k in range(2)]}
        one = {q: [J(visit, (q, mixes[i:i + cut], phases[i:i + cut])) for i in range(0, len(mixes), cut)] for q in SETTINGS}
        three = J(visit, (4, [np.sqrt([.5, .3, .2])], [0.])); stands = {q: J(still, q) for q in SETTINGS}

        (rows, off), (tiny, off2) = ask["alone"].get(), ask["small"].get(); moved = np.ptp(rows, axis=0).max(1); apart = np.ptp(tiny, axis=1).max()
        print("ALONE, size about 0.5, time 400, the model's own code: most any share moves: charge below 0.00001: %s;  energy %.4f (%s);  squared size %.4f (%s).  "
              "Size 0.001: the three shares agree within %.4f (%s).  Energies add to the model's: %s" %
              (moved[0] < 1e-5, moved[1], within(moved[1], .001, .05), moved[2], within(moved[2], .001, .05), apart, within(apart, 0, .002), max(off, off2) < 1e-9))
        print("   shares at the start: charge %s  energy %s  size %s;  at the end: charge %s  energy %s  size %s" % tuple(row(x) for x in (*rows[0], *rows[-1])))

        table = {}; inner = slice(1, -1)
        for q in SETTINGS:
            p1, p2, kept, mix = (np.concatenate(x) for x in zip(*(j.get() for j in one[q]))); p1, p2, kept, mix = (x.reshape(len(SHARES), 4, *x.shape[1:]) for x in (p1, p2, kept, mix))
            gain = p1[inner, :, 0] - SHARES[inner, None]; s = SHARES[inner]; pull = gain.mean(1) / (s * (1 - s)); table[q] = (s, pull); top, Om, wob = stands[q].get(); at = lambda p: np.interp(p, s, pull)
            lo, hi = {1: (.05, .075), 2: (.14, .21), 3: (.15, .28), 4: (1.2, 2.2)}[q]; slope = at(.95) / at(.05); want = {1: (1.1, 9), 2: (1.1, 9), 3: (.9, 1.1), 4: (0, .5)}[q]
            print("SETTING %d  lump %.3f high, turning at %.3f, alone it changes by less than 0.001: %s;  observer %.1f high" % (q, top, Om, wob < .001, SETTINGS[q][1]))
            print("   ONE VISIT  the observer's colour gains at every share: %s;  timing changes the gain by up to %.0f%%;  brought in from nothing %.4f (%s);  one mix holds at least %.3f "
                  "(%s);  charge kept %.3f to %.3f (%s);  read again 40 later: differs by at most %.4f (%s)" %
                  ((gain > 0).all(), 100 * (np.ptp(gain, axis=1) / gain.mean(1)).max(), p1[0, :, 0].max(), within(p1[0, :, 0].max(), -1, .005), mix.min(), within(mix.min(), .98, 1.001),
                   kept.min(), kept.max(), within(kept.min(), .9, 9), abs(p2 - p1).max(), within(abs(p2 - p1).max(), 0, .003)))
            print("   THE PULL  at shares .02 .05 .1 .3 .5 .7 .9 .95 .98:  %s;  at half %.3f (%s);  at .95 over at .05: %.3f (%s)" %
                  (row([at(p) for p in (.02, .05, .1, .3, .5, .7, .9, .95, .98)]), at(.5), within(at(.5), lo, hi), slope, within(slope, *want)))
            if q == 4: half4 = p1[7, 0, 0]
        t = three.get()[0][0]; print("THE OTHERS, setting 4: three colours .5 .3 .2 after a visit %s;  the other two keep their proportion: %s;  the first as with two colours: %s" %
                                     (row(t), abs(t[1] / t[2] - 1.5) < 1e-6, abs(t[0] - half4) < 1e-6))
        own = ask["own"].get()[0]; print("THE MODEL'S OWN CODE AND STEP, setting 4, share .5, one visit: %.4f;  this script's stepper %.4f (%s)" % (own, half4, within(abs(own - half4), 0, .001)))

        starts = [(.6, .3, .1), (.4, .6), (.4, .3, .3)]; ends = {(q, st): J(chances, (table[q], st, 10 * q + i)) for q in SETTINGS for i, st in enumerate(starts)}
        pairs = [J(chances, (table[2], (t, 1 - t), 90 + i)) for i, t in enumerate((.1, .2, .3, .4))]; flat_pull = J(chances, (([0, 1], [.5, .5]), (.6, .3, .1), 99))
        print("THE CHANCE, from the map (20,000 lumps each)"); ok = True
        for q in SETTINGS:
            (a, la, na), (b, lb, _), (c, lc, _) = (ends[q, st].get() for st in starts); k = lambda p: np.interp(p, *table[q]); p = starts[0]; ok &= abs(a - p).max() < .02 and la == 0
            mean = (k(p[0]) * p[0] * (1 - p[0]) - sum(k(x) * x for x in p[1:]) * p[0]) / 3; lo, hi = {1: (.75, .87), 2: (.64, .74), 3: (.57, .65), 4: (.45, .57)}[q]
            two, thr = {1: (.29, .475), 2: (.36, .43), 3: (None, None), 4: (.435, .38)}[q]
            fine = abs(b[0] - c[0]) < .02 if q == 3 else abs(b[0] - two) < .05 and abs(c[0] - thr) < .05 and (c[0] > b[0]) == (thr > two)
            print("   setting %d  shares .6 .3 .1 end in %s (first: %s);  not settled %d;  visits to settle, middle value %d;  the first colour's mean gain per visit %+.5f;  a share of .4 "
                  "against one other %.3f, against two %.3f (%s)" % (q, row(a), within(a[0], lo, hi), la + lb + lc, na, mean, b[0], c[0], "as predicted" if fine else "NOT AS PREDICTED"))
        print("   THE PASS LINE: every colour's chance within .02 of its share at all four settings: %s  (predicted: False)" % ok)
        h = np.array([x.get()[0][0] for x in pairs]); t = np.array([.1, .2, .3, .4]); rule = 3 * t ** 2 - 2 * t ** 3
        print("TWO COLOURS, setting 2, shares .1 .2 .3 .4: chance %s;  3t^2 - 2t^3 gives %s;  furthest apart %.3f (%s)" % (row(h), row(rule), abs(h - rule).max(), within(abs(h - rule).max(), 0, .03)))

        for q, start, want in ((4, (.9, .05, .05), None), (2, (.6, .3, .1), None)):
            order, S, kept, mix = (np.concatenate(x, 1) for x in zip(*(j.get() for j in seq[q]))); P = np.tile(start, (order.shape[1], 1)); path = []
            for j in order: P = pulled(P, j, lambda p: np.interp(p, *table[q])); path.append(P)
            path = np.array(path); gap = abs(S - path).mean(); n = order.shape[1]; top, mtop = S[-1].argmax(1), P.argmax(1); set_ = int((S[-1].max(1) > .9).sum()); first = int((top == 0).sum()); same = int((top == mtop).sum())
            if q == 4: print("DIRECT, setting 4, shares .9 .05 .05, 14 observers: settled above .9: %d of %d (%s);  first colour on top %d (%s), second %d, third %d;  its share would give %.0f, give "
                             "or take %.0f;  the map names the same colour %d times (%s), and puts the first on top %d times" %
                             (set_, n, within(set_, 75, 96), first, within(first, 60, 80), (top == 1).sum(), (top == 2).sum(), .9 * n, np.sqrt(.09 * n), same, within(same, 80, 96), (mtop == 0).sum()))
            else: print("DIRECT, setting 2, shares .6 .3 .1, 20 observers: %d lumps, the map follows each share within %.4f on average (%s);  mean of (lattice - map) for the first colour at the end %+.4f" %
                        (n, gap, within(gap, 0, .03), (S[-1, :, 0] - P[:, 0]).mean()))
            print("   the lumps at the end: charge %.3f to %.3f of the first, middle value %.3f;  one mix holds at least %.3f" % (kept[-1].min(), kept[-1].max(), np.median(kept[-1]), mix[-1].min()))

        f, left, _ = flat_pull.get(); _, R, _, _ = (np.concatenate(x, 1) for x in zip(*(j.get() for j in seq["random"]))); above = int((R[-1].max(1) > .9).sum())
        print("CONTROLS  the same pull at every share (0.5): .6 .3 .1 end in %s (%s);  observers of random mixes, setting 4, after 14: %d of %d lumps above .9 (%s)" %
              (row(f), within(abs(f - starts[0]).max(), 0, .01), above, R.shape[1], within(above, 0, 4)))


if __name__ == "__main__":
    main()
