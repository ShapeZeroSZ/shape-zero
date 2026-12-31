#!/usr/bin/env python3
"""
solid_cube_check.py -- EXPLORATORY, not part of the model. The owner (2026-12-31), on the drawn cube: "That's hollow though, that's not
an object".
Each edge of the cube of three members is a 0-1 line, and a filled 0-1 line is a sphere. So: three filled spheres, one per member; for
each state note how far each member is from 0 to 1 (its share of "full"). Where do those three numbers land?
  1  do they fill the cube right through, and evenly?
  2  how many turns are still free at an inside point, a face, an edge, a corner?
  3  what is the charge at an inside point?
usage: python3 solid_cube_check.py [picture.png]        No marks were written. Known: Archimedes (sphere and cylinder).
"""
import itertools
import sys
import numpy as np

rng = np.random.default_rng(0)


def spheres(n):
    """n states of three separate members, even over each sphere: cos(t)|0> + e^(i phi) sin(t)|1>."""
    z = rng.normal(size=(n, 3, 2)) + 1j * rng.normal(size=(n, 3, 2))
    return z / np.linalg.norm(z, axis=2)[:, :, None]


def main():
    n = 4000000; full = np.abs(spheres(n)[:, :, 1]) ** 2; H = np.histogramdd(full, bins=(10, 10, 10), range=[(0, 1)] * 3)[0] / (n / 1000)
    inner = H[4:6, 4:6, 4:6].mean(); print("1. a thousand small blocks: emptiest %.3f, fullest %.3f of the average (chance alone gives about +-0.05); the very middle %.3f" % (H.min(), H.max(), inner))
    print("2. free turns, one for each member that is neither empty nor full:")
    for name, p in (("inside", (.3, .6, .5)), ("face", (0, .6, .5)), ("edge", (0, 1, .5)), ("corner", (0, 1, 1))):
        def st(ph): return _join([np.array([np.sqrt(1 - q), np.exp(1j * a) * np.sqrt(q)]) for q, a in zip(p, ph)])
        s = st((0, 0, 0)); D = []
        for i in range(3):
            e = np.zeros(3); e[i] = 1e-6; d = (st(e) - st(-e)) / 2e-6; d = d - s * np.vdot(s, d); D.append(np.r_[d.real, d.imag])
        print("   %-7s %d" % (name, np.linalg.matrix_rank(np.array(D), tol=1e-6)))
    p = np.array([.3, .6, .5]); c = list(itertools.product((0, 1), repeat=3)); w = np.array([np.prod(np.where(k, p, 1 - p)) for k in c]); q = np.array([sum(k) / 3 for k in c])
    print("3. at the inside point", p.tolist(), "the average charge is %.4f, but every single look finds a corner:" % (w @ q), {k: round(float(w[np.isclose(q, v)].sum()), 3) for k, v in (("0", 0), ("1/3", 1 / 3), ("2/3", 2 / 3), ("1", 1))})


def _join(L):
    o = np.ones(1, complex)
    for v in L: o = np.kron(o, v)
    return o


def picture(fn):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib.colors import LinearSegmentedColormap
    blue, red, green = "#2b5c8a", "#b5482f", "#4a7c4e"; fig = plt.figure(figsize=(13, 5.2)); gs = fig.add_gridspec(3, 5, width_ratios=[1, .28, 1.9, .1, 2.1])
    for i, c in enumerate((green, red, blue)):
        ax = fig.add_subplot(gs[i, 0], projection="3d"); ax.set_axis_off(); ax.set_box_aspect((1, 1, 1), zoom=1.45); u = rng.normal(size=(420, 3)); u /= np.linalg.norm(u, axis=1)[:, None]
        for v in u: ax.plot(*[[-x, x] for x in v], color=c, lw=.45)
        ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)
        if i == 0: ax.set_title("Three filled 0-1 lines", fontsize=12)
    ax = fig.add_subplot(gs[:, 1]); ax.axis("off"); ax.text(.5, .5, "→", fontsize=34, ha="center", va="center")
    cm = LinearSegmentedColormap.from_list("q", ["#111111", blue, red, "#e0a52e"]); m = 18; x, y, z = np.indices((m,) * 3); q = (x + y + z) / (3 * (m - 1.)); cut = ~((x >= m // 2) & (y < m // 2) & (z >= m // 2))
    def box(pos, vox, t):
        ax = fig.add_subplot(pos, projection="3d", proj_type="ortho"); ax.set_axis_off(); ax.set_box_aspect((1, 1, 1), zoom=1.12); ax.view_init(24, -52); ax.voxels(vox, facecolors=cm(q), edgecolor=None, shade=True); ax.set_title(t, fontsize=12)
    box(gs[:, 2], np.ones_like(cut), "One solid cube, evenly filled"); box(gs[:, 4], cut, "Cut open: solid right through.\nColor is charge, from 0 (black) to 1 (gold)")
    fig.subplots_adjust(left=.01, right=.99, top=.88, bottom=.02, wspace=0); fig.savefig(fn, dpi=120)


if __name__ == "__main__":
    main()
    if len(sys.argv) > 1: picture(sys.argv[1])
