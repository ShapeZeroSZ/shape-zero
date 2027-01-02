#!/usr/bin/env python3
"""
reversed_key_check.py -- part of the base, not yet joined to the model. J4 of JOINING.md: running backward is the model with its keys reversed.
Asked "Should I add dated lines recording J2 to the model's Ladder Two document, or keep J2 in the exploratory folder for now and go on to J4 and J5?",
the owner (2027-01-02): "Keep it in the exploratory folder for now, I don't believe we have dimension, gravity or quantum elements yet and those matter and
may change other results." So J4, like J2, stays in this folder whatever its result.

THE CLAIM (JOINING.md, J4). The construction "can run forward and backwards through itself", and the machine runs backward by reversing every step. In the
model (04_scripts/session/model.py, read and not changed) the terms that turn with the velocity are the held key kappa JJ v, the scalar gauge term
-beta c (v+ - v-) and the gauge links c (W v+ - Wm v-). Running the model backward should need exactly those reversed: kappa -> -kappa, beta -> -beta,
W -> -W. That is a reversed key. (The residual sector is also in velocity form, but the model has it off, C_r = 0 adopted, so it is not tested here.)
THE RUNS, all with the model's own Lattice, packets, links and RK4 step (Lattice.step_rk4; only its step size DT is set for each run):
  n = 1, the scalar gauge sector, beta = 0.05, the carrier launch the model uses there, T = 120;
  n = 2, gauge links with gate 7's u(2) strengths (0.12 on axis 0 at site 60, 0.08 on axis 1 at site 80), the per-mode launch, T = 180;
  n = 3, the same with gate 7's u(3) strengths (0.15, 0.10), T = 180.
  Each: forward for T; every velocity reversed; keys reversed (or not, as stated); back for T. The miss is |(u, -v) at the end - (u, v) at the start|,
  over |(u, v) at the start|. Amplitude 1e-3, as the model's packets.
THE PINNED ASYMMETRY: gate 5's own measurement, pinned_asymmetry_reference.delta(beta, 0.02), read and not changed. In that lattice d_omega = +2 c beta sin k
(its docstring; model.py writes -2 c beta sin k for the opposite sign of the same term). The model's saved gate printouts read |d_omega| 0.099999.

WORKED OUT ON PAPER HERE (2027-01-02), before any run. Every velocity term is linear in v and every other term depends on u alone, so reversing the velocities
and the keys together is an exact symmetry of the equations. RK4 then returns the packet up to its own error. JOINING.md's pass line says that error shrinks
as the fourth power of the step. But RK4's order, 4, is even: a step of -dt undoes a step of +dt except at the sixth power, and over the whole run the
backward half cancels the forward half's leading error. So the return error should shrink as the fifth power. For the linear part it is a loss of size,
about T w^6 dt^5 / 72 for a wave of frequency w (from 1.6 to 2.6 here), so below 1e-6 at the model's step 0.02.

PREDICTIONS, committed before any run. The one guess is marked.
  P1  KEYS REVERSED: in each of the three runs the packet returns to its start, miss below 1e-5 at the model's step 0.02.
  P2  THE ORDER: halving the step, 0.04 -> 0.02 -> 0.01, divides the miss by 2^4.5 to 2^5.5 (22.6 to 45.3) each time, in each run: the fifth power, not
      the fourth of JOINING.md's pass line. (If it is the fourth, that line holds and this prediction misses.)
  P3  KEYS NOT REVERSED, the velocities only: no return, miss above 0.1, in each run.
  P4  EACH KEY IS NEEDED: all keys reversed but one, no return, miss above 0.1: n = 1 with beta left as it was, and with kappa left; n = 2 and n = 3 with W
      left, and with kappa left.
  P5  THE ASYMMETRY CHANGES SIGN WITH THE KEY: d_omega = +0.099999 at beta = +0.05 (to the six places printed) and -0.099999 at beta = -0.05; the two add
      to zero within 1e-6 (the beta = -0.05 run is the mirror image of the beta = +0.05 run, direction for direction).
  CONTROLS
      No velocity terms (kappa = 0, no beta, no links: gate 2's free lattice, T = 120): the velocities reversed alone return the packet, miss below 1e-5.
      The packet moves: in each run its centre travels more than 20 sites before it comes back, so a return is not trivial.
      Nonlinear: n = 2 at amplitude 0.1, where the well bends the frequency by about 2 per cent: keys reversed, the packet still returns. Guess: miss below
      1e-5 (the well depends on u alone; the guess is that its pull does not amplify the step error by more than ten).
  A MISS: no return with the keys reversed, a return without them, or any prediction or guess above not met.
usage: python3 reversed_key_check.py        (about a minute and a half)
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "04_scripts" / "session"))
import model as M                                      # noqa: E402  the assembled model, read and not changed
import pinned_asymmetry_reference as ref               # noqa: E402  gate 5's own measurement, read and not changed

RUNS = [("n = 1, scalar gauge sector, beta = 0.05", 1, 0.05, None, 120.0),
        ("n = 2, gauge links 0.12 and 0.08 (gate 7's u(2))", 2, None, [(60, 0, 0.12), (80, 1, 0.08)], 180.0),
        ("n = 3, gauge links 0.15 and 0.10 (gate 7's u(3))", 3, None, [(60, 0, 0.15), (80, 1, 0.10)], 180.0)]


def run(lat, u, v, T, dt, W=None, Wm=None):
    """The model's own step, Lattice.step_rk4, round(T / dt) times, with the model's DT set to dt for the run."""
    keep = M.DT; M.DT = dt
    try:
        for _ in range(int(round(T / dt))):
            u, v = lat.step_rk4(u, v, W, Wm)
    finally:
        M.DT = keep
    return u, v


def centre(u):
    """The packet's centre on the ring of sites (a circular mean of the squared displacement)."""
    w = (u ** 2).sum(axis=1); N = len(w)
    return (np.angle((w * np.exp(2j * np.pi * np.arange(N) / N)).sum()) * N / (2 * np.pi)) % N


def there_and_back(n, beta, links, T, dt, flip=(True, True, True), amp=1e-3, free=False):
    """Forward for T; velocities reversed; kappa, beta and W reversed where flip says; back for T. Returns the miss and how far the centre travelled."""
    kappa = 0.0 if free else M.KAPPA
    fwd = M.Lattice(n=n, kappa=kappa, gyro_scalar=beta)
    W, Wm = M.make_links(fwd, links) if links else (None, None)
    u0, v0 = fwd.packet(amp=amp, per_mode=links is not None)
    u, v = run(fwd, u0, v0, T, dt, W, Wm)
    N = len(u0); moved = abs((centre(u) - centre(u0) + N / 2) % N - N / 2)
    fk, fb, fw = flip
    back = M.Lattice(n=n, kappa=-kappa if fk else kappa, gyro_scalar=(-beta if fb else beta) if beta else None)
    Wb, Wmb = ((-W, -Wm) if fw else (W, Wm)) if links else (None, None)
    u, v = run(back, u, -v, T, dt, Wb, Wmb)
    miss = np.sqrt(((u - u0) ** 2).sum() + ((-v - v0) ** 2).sum()) / np.sqrt((u0 ** 2).sum() + (v0 ** 2).sum())
    return miss, moved


def main():
    print("THERE AND BACK with the model's own step; miss = |(u, -v) at the end - (u, v) at the start| / |(u, v) at the start|")
    for label, n, beta, links, T in RUNS:
        r = {dt: there_and_back(n, beta, links, T, dt) for dt in (0.04, 0.02, 0.01)}
        e = [r[dt][0] for dt in (0.04, 0.02, 0.01)]
        print("%s, T = %g: centre travels %.1f sites; keys reversed: miss %.2e, %.2e, %.2e at steps 0.04, 0.02, 0.01; halving the step divides it by "
              "%.1f, then %.1f (powers %.2f, %.2f)" % (label, T, r[0.02][1], *e, e[0] / e[1], e[1] / e[2], np.log2(e[0] / e[1]), np.log2(e[1] / e[2])))
        others = ([("beta left", (True, False, False)), ("kappa left", (False, True, False))] if beta else
                  [("W left", (True, False, False)), ("kappa left", (False, False, True))])
        print("    at step 0.02: velocities only, keys not reversed: miss %.3f;  all keys reversed but one: %s"
              % (there_and_back(n, beta, links, T, 0.02, flip=(False, False, False))[0],
                 ";  ".join("%s, miss %.3f" % (name, there_and_back(n, beta, links, T, 0.02, flip=f)[0]) for name, f in others)))

    (dp, qp), (dm, qm) = ref.delta(0.05, 0.02), ref.delta(-0.05, 0.02)
    print("PINNED ASYMMETRY, gate 5's measurement (pinned_asymmetry_reference.delta, amplitude 0.02): beta = +0.05: d_omega %+.6f (resid %.3f);  "
          "beta = -0.05: d_omega %+.6f (resid %.3f);  the two added: %.1e;  2 c beta sin k = %.6f" % (dp, qp, dm, qm, dp + dm, 2 * ref.c * 0.05 * np.sin(ref.k)))

    free, fmoved = there_and_back(1, None, None, 120.0, 0.02, flip=(False, False, False), free=True)
    nl, nmoved = there_and_back(2, None, RUNS[1][3], 180.0, 0.02, amp=0.1)
    print("CONTROLS  no velocity terms (gate 2's free lattice, T = 120): velocities reversed alone, miss %.2e (centre travels %.1f sites);  "
          "n = 2 at amplitude 0.1, keys reversed: miss %.2e (centre travels %.1f sites)" % (free, fmoved, nl, nmoved))


if __name__ == "__main__":
    main()
