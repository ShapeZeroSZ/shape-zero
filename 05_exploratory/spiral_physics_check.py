#!/usr/bin/env python3
"""
spiral_physics_check.py -- EXPLORATORY, not part of the model. The owner (2026-12-31): "Doesn't the spiral have physics that would say? ... I'm
interested because there's two of them."
Both answers are known and were worked out on paper first (Newton, Principia I.9; vortex pairs), so this is a check, not a blind test.
  1  a body moving freely along the golden spiral, pulled only toward the eye: how must the pull grow as it nears?
  2  two mirror-image spirals as two whirls, one turning each way: what do they do between them?
usage: python3 spiral_physics_check.py [picture.png]
"""
import sys
import numpy as np
from spiral_check import EYE, G


def fall(p, lean, r0=1., k=None, steps=400000, end=.02):
    """Pull ~ 1/r^p toward 0, launched on the golden spiral's slope. Returns r and angle turned."""
    v = np.array([-G, 1.]) * lean; v = v / np.hypot(*v); k = 1. if k is None else k
    x = np.array([r0, 0.]); R, A = [r0], [0.]; a = 0.
    f = lambda x: -k * x / np.hypot(*x) ** (p + 1)
    for _ in range(steps):
        h = 2e-3 * np.hypot(*x) / np.hypot(*v); k1 = f(x); k2 = f(x + h / 2 * v); x2 = x + h * v + h * h / 6 * (k1 + 2 * k2); v = v + h / 6 * (k1 + 4 * k2 + f(x2))
        a += np.arctan2(x[0] * x2[1] - x[1] * x2[0], x @ x2); x = x2; r = np.hypot(*x); R.append(r); A.append(a)
        if r < end or r > 3 * r0 or a > 8 * np.pi: break
    return np.array(R), np.array(A)


def flow(X, Y, both=True):
    """Each whirl: round and inward, in the golden spiral's proportion. Mirror image on the right."""
    U = V = 0.
    for m in ((1, -1) if both else (1,)):
        dx, dy = X - m * EYE[0], Y - EYE[1]; r2 = dx * dx + dy * dy; U = U + (m * dy - G * dx) / r2; V = V + (-m * dx - G * dy) / r2
    return U, V


def main():
    print("1. launched along the golden spiral with the pull that just keeps it there at the start")
    for p, w in ((1, "1/r   (gravity in a flat world of 2 directions)"), (2, "1/r^2 (gravity in 3 directions: ours)"), (3, "1/r^3 (gravity in 4 directions)")):
        R, A = fall(p, 1.); t = np.exp(-G * A); m = np.abs(np.log(R / t)).max()
        print("   %-50s %s" % (w, "stays on the spiral all the way in, to %.0e" % m if m < 1e-4 else "leaves it: nearest it gets is %.2f of the start, then out again" % R.min()))
    print("   (its speed grows as it nears: distance x speed is the same all the way, so 10 times nearer is 10 times faster)")
    y = np.array([.866, 0., EYE[1], -1.5, -1.936]); U, V = flow(np.zeros_like(y), y)
    print("2. on the upright itself, sideways motion:", np.abs(U).max(), "; motion along it at heights", y.round(3).tolist(), ":", V.round(3).tolist(), "(minus = down)")
    U1, V1 = flow(np.array([-EYE[0]]), np.array([EYE[1]]), both=False); print("   the run down the upright stops and turns back at height %.3f, beyond the foot at -1.936" % (EYE[1] + EYE[0] / G)); print("   at the other eye, one whirl pushes: sideways %.3f, along %.3f" % (U1[0], V1[0]))

    print("3. how much do the two undo each other on the upright?  height: each whirl alone, both together, share undone")
    for nm, h in (("far above", 50.), ("top", .866025), ("spirals cross (head)", .61358), ("bar", 0.), ("between the eyes", EYE[1]), ("spirals cross (foot)", -1.925269)):
        a = np.hypot(*(q[0] for q in flow(np.zeros(1), np.array([h]), both=False))); b = np.hypot(*(q[0] for q in flow(np.zeros(1), np.array([h])))); print("   %-22s %8.3f: %.3f  %.3f  %3.0f%%" % (nm, h, a, b, 100 * (1 - b / (2 * a))))


def picture(fn):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.8)); blue, red, gold = "#2b5c8a", "#b5482f", "#c98a1b"
    x = ax[0]; x.set_aspect("equal"); x.axis("off"); x.set_title("What pull keeps a falling thing\non the golden spiral?", fontsize=13)
    for p, k, l in ((3, gold, "1/r³: stays on it"), (2, blue, "1/r², our gravity: leaves it")):
        R, A = fall(p, 1.); x.plot(R * np.cos(A), R * np.sin(A), color=k, lw=2.6 if p == 3 else 1.8, label=l)
    x.plot(0, 0, "o", color="black", ms=7); x.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, -.02), fontsize=11); x.set_ylim(-1.75, 1.15)
    x = ax[1]; x.set_aspect("equal"); x.axis("off"); X, Y = np.meshgrid(np.linspace(-1.5, 1.5, 240), np.linspace(-2.6, .9, 280)); U, V = flow(X, Y); s = np.hypot(U, V)
    x.streamplot(X, Y, U, V, color=np.log(s), cmap="copper_r", density=1.7, linewidth=1, arrowsize=1); x.plot([0, 0], [-1.936, .866], color=red, lw=3, alpha=.6); x.plot([EYE[0], -EYE[0]], [EYE[1]] * 2, "o", color="black", ms=7)
    x.set_title("Two whirls, one each way:\nbetween them everything runs down the upright", fontsize=13); fig.tight_layout(); fig.savefig(fn, dpi=115)


if __name__ == "__main__":
    main()
    if len(sys.argv) > 1: picture(sys.argv[1])
