#!/usr/bin/env python3
"""
crossed_rung_check.py -- part of the base, not yet joined to the model. J5 of JOINING.md: the crossed wheel is the model's D4 rung.
Asked "Should I add dated lines recording J2 to the model's Ladder Two document, or keep J2 in the exploratory folder for now and go on to J4 and J5?",
the owner (2027-01-02): "Keep it in the exploratory folder for now, I don't believe we have dimension, gravity or quantum elements yet and those matter and
may change other results." So J5 stays in this folder whatever its result, and the rung's record is not changed.

THE CLAIM (JOINING.md, J5). The double wheel's inner turns are A, a quarter turn about one axis, and B, a quarter turn about the axis at right angles
(crossed_machine_test.py, read and not changed; in standard terms A = R_y(pi/2), B = R_z(pi/2)). They should be the model's D4 rung: a node on R^4 whose
velocity is turned by a key kappa M, M = R_i or R_j, the rung's orthogonal pulses (04_scripts/rungs/z1_d4_rung.py, read and not changed). Its record
(01_source/shape_zero_zero_ladder.md): ordering splitting "converging to exactly 90 deg in the soft-pulse limit (89.9992 deg at kappa = 0.1), with one
recorded miss -- the finite-kappa deviation is an oscillating switching artifact, not the predicted power law".
THE TEST. The machine's own turns (its function turn) and its own inner wheel (its list INNER: A, B, A back, B back, twice over). The rung's own node: its
prep, its bloch, its evolve (RK4), its R_i and R_j. A quarter turn is a pulse of length pi/(2 kappa). This side's mapping, derived below: A = R_j with
+kappa, A back = R_j with -kappa, B = R_i with -kappa, B back = R_i with +kappa. So "back" is the key reversed, as in J4. The rung's step is 2e-4 and it
cuts each pulse to whole steps (int(T/DT)); here the step is set within a part in ten thousand of 2e-4 so that each pulse is a whole number of steps,
except where the rung is run as it stands. The miss is the angle between Bloch vectors, in radians.

WORKED OUT ON PAPER HERE (2027-01-02), before any run.
  The node. With z = (u1 + i u2, u3 + i u4), R_i is i sigma_z and R_j is -i sigma_y on z, and the rung's equation is z'' = -z + kappa G z', G G = -1.
  Its readout is c = z + i z' (the rung's bloch); its hidden partner is d = z - i z'. The rung's start has d = 0. Then exactly
      c' = -i c + (kappa/2) G (c - d),     d' = i d - (kappa/2) G (c - d),
  and over a pulse of length T, with w = sqrt(1 + kappa^2/4), E = exp(kappa T G/2), h = cos wT - i sin(wT)/w and s = kappa sin(wT)/(2w):
      c -> E (h c - s G d),     d -> E (-s G c + conj(h) d),     |h|^2 + s^2 = 1.
  At T = pi/(2 kappa), E = (1 + G)/sqrt 2: exactly the machine's turn (A for G = -i sigma_y, B for G = -i sigma_z).
  So one pulse from the rung's start turns the page exactly as the machine does, at any kappa, and a little leaks into d (s). At a switch to the crossed
  key the leak comes back into c turned the other way, at order s^2: that is the finite-kappa deviation. Along one axis it comes back as a plain number
  (G G = -1) and the direction is untouched. So the deviation is a switching effect, of order (kappa^2/4) sin^2(wT): it shrinks as kappa^2, goes up and
  down with the carrier's phase at the switches, and is zero whenever wT is a whole number of half carrier turns, at kappa_m = 2/sqrt(16 m^2 - 1),
  m = 1, 2, ... (0.5164, 0.2520, ..., and 0.10013 for m = 5, next to the record's 0.1).
  For the inner wheel from "no" the leading deviation is a turn of kappa^2 h(phi) radians, h = (sqrt 2/4)(1 - cos 2phi)|2 - 2q + q^3 - q^4|,
  q = e^{2i phi}, phi = wT: at most 3.12 kappa^2.
  The machine: U = B^-1 A^-1 B A (the inner wheel once round) is a third of a turn about (-1, 1, -1)/sqrt 3. Twice round (INNER), a page that starts at
  "no" ends at (0, -1, 0) on the sphere. Three times round, U^3 = -1: the page comes back with its sign turned.
  The numbers below were worked from these formulas by hand before any run, and checked with a calculator that imports nothing of the rung, the model or
  the machine.

PREDICTIONS, committed before any run. The guess is marked.
  P1  THE MACHINE'S TURNS, from its own function turn: A = [[1, -1], [1, 1]]/sqrt 2, B = diag(e^{-i pi/4}, e^{i pi/4}), the backs their inverses, to
      below 1e-15. Its inner wheel once round is a third of a turn (120 deg) about (-1, 1, -1)/sqrt 3; twice round from "no" the page ends at (0, -1, 0);
      three times round, -1, to below 1e-15.
  P2  ONE TURN IS EXACT: a single pulse from the rung's start gives the machine's turn, for all four turns and all six axis starts (no, yes and the four
      between), miss below 1e-9, at the rung's kappa = 0.3 and at 0.1.
  P3  THE FORMULA: the rung's own stepping agrees with the formula above through the whole inner wheel (eight pulses, six starts) to below 1e-9 of the
      state, at kappa = 0.3 and 0.1. The exact solution of the rung's equation (a matrix exponential) agrees with the formula to below 1e-10 wherever it
      is checked, from kappa = 0.3 down to 0.001.
  P4  THE ORDER, A before B against B before A, from "no": 89.3106 deg at kappa = 0.3 and 90.0001 deg at kappa = 0.1 (the formula; to 0.001 deg).
      The rung as it stands (its step 2e-4 and its cut pulses; its R_i then R_j against R_j then R_i, both with +kappa): 89.3067 deg at kappa = 0.3, its
      own printout, which this side has not seen; and 89.99917 deg at kappa = 0.1, the record's 89.9992. This side knew that number before the formula,
      so that one is post-hoc and not counted.
  P5  SOFT PULSES: the inner wheel's miss from "no" divided by kappa^2, largest over one whole turn of the switching phase (241 kappas about kappa_0), is
      3.12 +- 0.02 at kappa_0 = 0.01 and at 0.001, and within 10 per cent of 3.12 at kappa_0 = 0.1. So the deviation shrinks as kappa^2.
  P6  THE SWITCHING POINTS: at kappa = 2/sqrt 15 = 0.5164 (hard pulses, half a carrier turn each) and at 2/sqrt 63 = 0.2520, the rung's own stepping
      gives the machine's inner wheel exactly: miss below 1e-9. At kappa = 0.3, between them, it does not. Guess: a miss between 0.1 and 0.4 (the
      leading term, by hand, gives 0.22).
  CONTROLS  Along one axis, A then A back and B then B back at kappa = 0.3: back to the start from all six starts, miss below 1e-9.
  A MISS: any of these not met; a difference from the machine that does not shrink with kappa; or a turn of the machine that the rung cannot make.
usage: python3 crossed_rung_check.py        (about a minute and a half)
"""
import sys
from pathlib import Path
import numpy as np
from scipy.linalg import expm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "04_scripts" / "rungs"))
import z1_d4_rung as R                                 # noqa: E402  the model's D4 rung, read and not changed
import crossed_machine_test as C                       # noqa: E402  the machine with the crossed wheel, read and not changed
from select_test import NO, YES                        # noqa: E402

PULSE = {("A", 1): (R.R_j, 1), ("A", -1): (R.R_j, -1), ("B", 1): (R.R_i, -1), ("B", -1): (R.R_i, 1)}    # this side's mapping, derived above
pulse_of = lambda t: PULSE[t] if isinstance(t[0], str) else t                                         # a machine turn, or a rung key with its sign
S2 = np.sqrt(0.5)
STARTS = np.array([[1, 0], [0, 1], [S2, S2], [S2, -S2], [S2, 1j * S2], [S2, -1j * S2]]).T                    # no, yes, and the four between
NAMES = {("A", 1): "A", ("B", 1): "B", ("A", -1): "A back", ("B", -1): "B back"}


def machine(wheel, way):
    """The machine's own turn on one page, as a 2 x 2 matrix on (no, yes)."""
    M = np.zeros((2, 2), complex)
    for col, page in enumerate((NO, YES)):
        ways, size = C.turn(np.array([[page]]), np.array([1 + 0j]), 0, wheel, way, False)
        for w, z in zip(ways[:, 0], size): M[(NO, YES).index(w), col] += z
    return M


def sbloch(c):
    """Bloch vector of spinors c (2 x k), the same formula as the rung's bloch."""
    x = np.conj(c[0]) * c[1]; return np.array([2 * x.real, 2 * x.imag, abs(c[0]) ** 2 - abs(c[1]) ** 2]) / (abs(c[0]) ** 2 + abs(c[1]) ** 2)


def miss(a, b):
    """Angle between Bloch vectors (columns), robust for small angles."""
    a, b = a / np.linalg.norm(a, axis=0), b / np.linalg.norm(b, axis=0)
    return 2 * np.arctan2(np.linalg.norm(a - b, axis=0), np.linalg.norm(a + b, axis=0))


def cx(u): return np.array([u[0] + 1j * u[1], u[2] + 1j * u[3]])
def re(z): return np.array([z[0].real, z[0].imag, z[1].real, z[1].imag])


def key(M):
    """The rung's real 4 x 4 key as a complex 2 x 2 map on z."""
    G = np.column_stack([cx(M @ re(e)) for e in np.eye(2, dtype=complex)])
    assert all(np.allclose(cx(M @ re(1j * e)), 1j * (G @ e)) for e in np.eye(2, dtype=complex)) and np.allclose(G @ G, -np.eye(2))
    return G


def start():
    u, v = zip(*[R.prep(chi) for chi in STARTS.T]); return np.array(u).T, np.array(v).T


def whole(T):
    """A step within a part in ten thousand of the rung's 2e-4 that makes a pulse of length T a whole number of the rung's steps."""
    n = max(1, round(T / 2e-4)); dt = T / n
    while int(T / dt) < n: dt = np.nextafter(dt, 0)
    return dt


def rung(turns, k, T=None, dt=None):
    """The rung's own evolve, pulse by pulse; T = pi/(2k) and a whole-step dt unless given. Returns u, v (4 x 6)."""
    T = np.pi / 2 / k if T is None else T; keep = R.DT; R.DT = whole(T) if dt is None else dt; u, v = start()
    try:
        for t in turns: M, sg = pulse_of(t); u, v = R.evolve(u, v, M, sg * k, T)
    finally:
        R.DT = keep
    return u, v


def formula(turns, k, T=None):
    """The closed form worked out above, from the rung's start. Returns u, v (4 x 6)."""
    T = np.pi / 2 / k if T is None else T; u, v = start(); c, d = cx(u) + 1j * cx(v), cx(u) - 1j * cx(v)
    w = np.sqrt(1 + k * k / 4); h = np.cos(w * T) - 1j * np.sin(w * T) / w; s = k * np.sin(w * T) / (2 * w)
    for t in turns:
        M, sg = pulse_of(t); G = sg * key(M); E = np.cos(k * T / 2) * np.eye(2) + np.sin(k * T / 2) * G
        c, d = E @ (h * c - s * (G @ d)), E @ (-s * (G @ c) + np.conj(h) * d)
    return re((c + d) / 2), re((c - d) / 2j)


def exact(turns, k, T=None):
    """The rung's equation u'' = -u + kappa M u' solved exactly, pulse by pulse (a matrix exponential). Returns u, v (4 x 6)."""
    T = np.pi / 2 / k if T is None else T; x = np.vstack(start())
    for t in turns:
        M, sg = pulse_of(t); x = expm(T * np.block([[np.zeros((4, 4)), np.eye(4)], [-np.eye(4), sg * k * M]])) @ x
    return x[:4], x[4:]


def gap(a, b): return np.linalg.norm(np.vstack(a) - np.vstack(b), axis=0).max() / np.linalg.norm(np.vstack(a), axis=0).min()


def main():
    assert R.DELTA == 1 and R.W0 == 1
    T = {t: machine(*t) for t in NAMES}; U4 = T[("B", -1)] @ T[("A", -1)] @ T[("B", 1)] @ T[("A", 1)]
    inner = np.eye(2)
    for t in C.INNER: inner = T[t] @ inner
    ideal = {("A", 1): np.array([[1, -1], [1, 1]]) * S2, ("B", 1): np.diag([np.exp(-1j * np.pi / 4), np.exp(1j * np.pi / 4)])}
    ideal[("A", -1)], ideal[("B", -1)] = np.linalg.inv(ideal[("A", 1)]), np.linalg.inv(ideal[("B", 1)])
    turn_angle = 2 * np.degrees(np.arccos(np.clip(np.trace(U4).real / 2, -1, 1)))
    axis = np.array([1j * np.trace(U4 @ P) for P in (np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]))]).real
    print("MACHINE (crossed_machine_test.turn): A, B, A back, B back against the matrices above: largest miss %.1e;  the inner wheel once round: a turn of "
          "%.6f deg about (%+.5f, %+.5f, %+.5f);  INNER (%s) from no: the page ends at (%+.6f, %+.6f, %+.6f);  three times round: -1 to %.1e"
          % (max(abs(T[t] - ideal[t]).max() for t in T), turn_angle, *(axis / np.linalg.norm(axis)), ", ".join(NAMES[t] for t in C.INNER),
             *sbloch(inner @ np.array([1, 0])), abs(np.linalg.matrix_power(U4, 3) + np.eye(2)).max()))

    for k in (0.3, 0.1):
        worst = {NAMES[t]: miss(R.bloch(*rung([t], k)), sbloch(T[t] @ STARTS)).max() for t in NAMES}
        print("ONE TURN, the rung's node, kappa = %g, one pulse from each of the six starts: largest miss  %s"
              % (k, ",  ".join("%s %.1e" % kv for kv in worst.items())))

    runs = {}
    for k in (0.3, 0.1):
        runs[k] = rung(C.INNER, k)
        print("THE FORMULA against the rung's own stepping, the whole inner wheel, kappa = %g, six starts: largest difference %.1e of the state"
              % (k, gap(runs[k], formula(C.INNER, k))))
    checks = [0.3, 0.1] + [k0 * (1 + 1.2 * k0 * f) for k0 in (0.1, 0.01, 0.001) for f in (-1, 0, 1)]
    print("THE FORMULA against the exact solution (matrix exponential), the whole inner wheel, %d kappas from 0.3 to 0.001: largest difference %.1e"
          % (len(checks), max(gap(exact(C.INNER, k), formula(C.INNER, k)) for k in checks)))

    order = lambda f, k: np.degrees(miss(R.bloch(*f([("A", 1), ("B", 1)], k))[:, :1], R.bloch(*f([("B", 1), ("A", 1)], k))[:, :1]))[0]
    for k in (0.3, 0.1):
        Tc = np.pi / 2 / k; cut = int(Tc / 2e-4) * 2e-4
        own = [rung([(R.R_i, 1), (R.R_j, 1)], k, Tc, 2e-4), rung([(R.R_j, 1), (R.R_i, 1)], k, Tc, 2e-4)]
        fo = [formula([(R.R_i, 1), (R.R_j, 1)], k, cut), formula([(R.R_j, 1), (R.R_i, 1)], k, cut)]
        print("THE ORDER, kappa = %g, from no: A then B against B then A %.6f deg (the formula %.6f);  the rung as it stands (step 2e-4, pulses cut to "
              "%.4f; R_i then R_j against R_j then R_i) %.6f deg (the formula %.6f)"
              % (k, order(rung, k), order(formula, k), cut, np.degrees(miss(R.bloch(*own[0])[:, :1], R.bloch(*own[1])[:, :1]))[0],
                 np.degrees(miss(R.bloch(*fo[0])[:, :1], R.bloch(*fo[1])[:, :1]))[0]))

    target = sbloch(inner @ STARTS)
    for k in (2 / np.sqrt(15), 2 / np.sqrt(63)):
        runs[k] = rung(C.INNER, k)
    print("THE INNER WHEEL in the rung, from no, miss against the machine:  %s" % ",  ".join(
        "kappa = %.4f%s: %.2e" % (k, {0.3: "", 0.1: ""}.get(k, " (a switching point)"), miss(R.bloch(*runs[k])[:, :1], target[:, :1])[0])
        for k in sorted(runs, reverse=True)))
    soft = []
    for k0 in (0.1, 0.01, 0.001):
        ks = k0 * (1 + 1.2 * k0 * np.linspace(-1, 1, 241))
        soft.append(max(miss(R.bloch(*formula(C.INNER, k))[:, :1], target[:, :1])[0] / k ** 2 for k in ks))
    print("SOFT PULSES, the formula: the inner wheel's miss from no over kappa^2, largest over one whole turn of the switching phase:  %s"
          % ",  ".join("kappa_0 = %g: %.4f" % kv for kv in zip((0.1, 0.01, 0.001), soft)))

    ctrl = {n: miss(R.bloch(*rung(s, 0.3)), sbloch(STARTS)).max() for n, s in (("A then A back", [("A", 1), ("A", -1)]),
                                                                                ("B then B back", [("B", 1), ("B", -1)]))}
    print("CONTROLS, kappa = 0.3, six starts, miss against the start:  %s" % ",  ".join("%s %.1e" % kv for kv in ctrl.items()))


if __name__ == "__main__":
    main()
