#!/usr/bin/env python3
"""
two_figures_test.py -- EXPLORATORY, not part of the model. Two things set down at rest in this repository's grid of places: do they move toward
each other, apart, or not at all? Marks: TWO_FIGURES_PREDICTIONS.md, committed before any run.

Each place holds two complex members (two 0-1 blends). One thing is in the first member, the other in the second, so they cannot interfere as waves;
they meet only through the size of the place, as in the model's adopted force (whole-node well, form A'):
    psi'' = -(sqrt5 + s |psi|) psi + c (sum of neighbours - 2 psi per direction) - i kappa psi',   |psi| over both members, s = +1.
One alone stays where it is (by symmetry), so any movement of its middle is caused by the other.
Instrument check, NOT the model: s = -1, a well that softens. It must show the opposite sign, or the test cannot tell pull from push.
usage: python3 two_figures_test.py      -> two_figures_output.txt
"""
import sys
import numpy as np

K, C = np.sqrt(5), 1.0
KSTAR = 2 * C / np.sqrt(K + 2 * C)


def run(dim, sep, s=1., kappa=0., A=.3, alone=False, same=False):
    n, w, T, dt = (320, 4., 60., .05) if dim == 1 else (44, 3., 30., .1)
    ax = np.arange(n) - (n - 1) / 2; X = np.meshgrid(*[ax] * dim, indexing="ij"); r2 = sum(x ** 2 for x in X[1:]) if dim > 1 else 0.
    g = lambda x0: A * np.exp(-((X[0] - x0) ** 2 + r2) / (2 * w * w)); u = np.zeros((2,) + X[0].shape, complex); u[0] = g(-sep / 2)
    if not alone: u[0 if same else 1] += g(sep / 2)
    om = (-kappa + np.sqrt(kappa ** 2 + 4 * K)) / 2; v = -1j * om * u
    def acc(u, v):
        f = -(K + s * np.sqrt((np.abs(u) ** 2).sum(0))) * u - 1j * kappa * v
        for d in range(1, dim + 1): f = f + C * (np.roll(u, 1, d) + np.roll(u, -1, d) - 2 * u)
        return f
    def mid(p): m = np.abs(p) ** 2; return (m * X[0]).sum() / m.sum()
    x0 = mid(u[0]); t = 0.; out = []; every = int(round(T / 6 / dt))
    for i in range(int(round(T / dt))):
        a1 = acc(u, v); u2 = u + dt / 2 * v; v2 = v + dt / 2 * a1; a2 = acc(u2, v2); u3 = u + dt / 2 * v2; v3 = v + dt / 2 * a2; a3 = acc(u3, v3); u4 = u + dt * v3; v4 = v + dt * a3; a4 = acc(u4, v4)
        u, v = u + dt / 6 * (v + 2 * v2 + 2 * v3 + v4), v + dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        if (i + 1) % every == 0: out.append(mid(u[0]) - x0)
    return np.array(out)                                 # movement of the left thing; + = toward the other


def main():
    print("movement of one thing toward (+) or away from (-) the other, in grid steps, at six equal times")
    for dim, S in ((1, (8, 12, 16, 20, 24, 32)), (3, (6, 8, 10, 12, 14, 16))):
        print("%d direction%s. alone: %s" % (dim, "s" if dim > 1 else "", run(dim, 0 if dim == 1 else 0, alone=True).round(9)[-1]))
        for name, s, k in (("the model", 1., 0.), ("the model with its held turn, kappa*", 1., KSTAR), ("instrument check: softening well, not the model", -1., 0.)):
            print("  " + name); F = []
            for d in S: m = run(dim, d, s, k); F.append(m[-1]); print("    %2d apart: %s" % (d, " ".join("%+.2e" % x for x in m)), flush=True)
            F = np.array(F); sl = np.diff(np.log(np.abs(F))) / np.diff(np.log(S)); print("    fall-off, as a power of distance, step by step: %s   (gravity in 3 directions: -2)" % " ".join("%.1f" % x for x in sl))


if __name__ == "__main__":
    main()
