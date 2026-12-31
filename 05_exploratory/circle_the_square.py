#!/usr/bin/env python3
"""
circle_the_square.py -- EXPLORATORY, not part of the model. The owner (2026-12-31): "You have to circle the square so I'm guessing you have
the order backwards". solid_cube_check.py went from spheres to the cube. Here: from the square and the cube to the sphere.
  1  wind: a flat sheet, (0-1 line) x (one full turn), wound round and closed at 0 and at 1. Does it become the sphere, keeping every area?
  2  double: a cube in a ball, every face cut in four and pushed out to the ball, over and over. Does it become the ball?
  3  can you go back? what does the cube keep of a sphere, and what does it lose?
usage: python3 circle_the_square.py [picture.png]        No marks were written. Known: Archimedes (sphere and cylinder).
"""
import itertools
import sys
import numpy as np

rng = np.random.default_rng(0)


def wind(q, a):
    """q from 0 to 1 along the line, a the turn. Point of the unit sphere: height 1 - 2q."""
    z = 1 - 2 * q; r = np.sqrt(np.clip(1 - z ** 2, 0, 1)); return np.array([r * np.cos(a), r * np.sin(a), z])


def faces(k):
    """The cube's six faces, each cut in 4 k times, corners pushed out to the ball."""
    t = np.linspace(-1, 1, 2 ** k + 1); Q = []
    for ax in range(3):
        for s in (1, -1):
            g = np.zeros((len(t), len(t), 3)); u, v = np.meshgrid(t, t, indexing="ij"); g[..., ax] = s; g[..., (ax + 1) % 3] = u; g[..., (ax + 2) % 3] = v * s
            g /= np.linalg.norm(g, axis=2)[..., None]; Q.append(np.stack([g[:-1, :-1], g[1:, :-1], g[1:, 1:], g[:-1, 1:]], 2).reshape(-1, 4, 3))
    return np.concatenate(Q)


def measure(Q):
    a, b, c, d = Q.transpose(1, 0, 2); tri = ((a, b, c), (a, c, d))
    return sum(np.linalg.norm(np.cross(y - x, z - x), axis=1).sum() / 2 for x, y, z in tri), abs(sum(np.einsum("ij,ij->i", x, np.cross(y, z)).sum() / 6 for x, y, z in tri))


def main():
    h = 1e-5; q, a = rng.uniform(.01, .99, 2000), rng.uniform(0, 2 * np.pi, 2000)
    J = np.linalg.norm(np.cross((wind(q + h, a) - wind(q - h, a)).T, (wind(q, a + h) - wind(q, a - h)).T), axis=1) / (4 * h * h)
    print("1. sheet 0-1 by one turn: a small patch keeps its area at every place tried, factor %.6f to %.6f (line drawn 2 long, as 0 to 1 across the ball)" % (J.min() / 2, J.max() / 2))
    print("   whole sheet 2 x 2 pi = %.6f; whole sphere 4 pi = %.6f; both ends of the sheet close to a point: %s" % (4 * np.pi, 4 * np.pi, np.allclose(wind(0, 1.), wind(0, 4.)) and np.allclose(wind(1, 1.), wind(1, 4.))))
    print("2. cut in four, over and over:   faces      skin        inside")
    for k in range(8): A, V = measure(faces(k)); print("   %27d %12.6f %12.6f" % (6 * 4 ** k, A, V))
    print("   the ball itself:%24s %12.6f %12.6f" % ("", 4 * np.pi, 4 * np.pi / 3))
    a1, a2 = wind(.3, 0.), wind(.3, 2.); print("3. two different sphere points, same place on the line: %s; the line forgets the turn. For three members the cube keeps 3 numbers of 6." % (not np.allclose(a1, a2)))


def picture(fn):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib.colors import LinearSegmentedColormap; from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    cm = LinearSegmentedColormap.from_list("q", ["#111111", "#2b5c8a", "#b5482f", "#e0a52e"]); fig = plt.figure(figsize=(13, 7.4)); q, a = np.meshgrid(np.linspace(0, 1, 25), np.linspace(-np.pi, np.pi, 49), indexing="ij")
    def ax3(i, t, lim, e=16, az=30, zoom=1.15):
        ax = fig.add_subplot(2, 4, i, projection="3d", proj_type="ortho"); ax.set_axis_off(); ax.set_box_aspect((1, 1, 1), zoom=zoom); ax.view_init(e, az); ax.set_title(t, fontsize=11.5)
        for f in (ax.set_xlim, ax.set_ylim, ax.set_zlim): f(-lim, lim)
        return ax
    for i, (s, t) in enumerate(((0., "A flat sheet: the 0-1 line\nby one full turn"), (.55, "Circle it"), (1., "Wound round"), (2., "Closed at 0 and at 1:\na sphere, same area")), 1):
        w = min(s, 1.); z = 1 - 2 * q; r = np.sqrt(np.clip(1 - z ** 2, 0, 1)) if s > 1 else np.ones_like(z); c = 1 / w if w > 0 else 1e6
        X = (c * np.cos(a * w) - c + w) * (r if s > 1 else 1) if s <= 1 else r * np.cos(a); Y = c * np.sin(a / c) * (1 if s <= 1 else 1) if s <= 1 else r * np.sin(a)
        ax3(i, t, 1.25 if s >= 1 else 2.2, 14, 25, 1.2).plot_surface(X, Y, z, facecolors=cm(q[:-1, :-1]), rstride=1, cstride=1, linewidth=.15, edgecolor=(1, 1, 1, .25), shade=False)
    for i, k in enumerate((0, 1, 2, 4), 5):
        F = faces(k); m = F.mean(1); g = (m @ np.ones(3) / np.sqrt(3) + 1) / 2; ax = ax3(i, ("The cube: 6 faces", "Cut in four: 24", "Again: 96", "Again and again: a sphere")[i - 5], .82, 22, -52, 1.2)
        L = np.cross(F[:, 1] - F[:, 0], F[:, 2] - F[:, 0]); L /= np.linalg.norm(L, axis=1)[:, None]; L *= np.sign((L * m).sum(1))[:, None]; li = .62 + .38 * np.clip(L @ np.array([.45, -.55, .7]), 0, 1); C = cm(g); C[:, :3] *= li[:, None]
        ax.add_collection3d(Poly3DCollection(F, facecolors=C, edgecolors=(1, 1, 1, .5), linewidths=.6 if k < 4 else .15))
    fig.tight_layout(); fig.savefig(fn, dpi=120)


if __name__ == "__main__":
    main()
    if len(sys.argv) > 1: picture(sys.argv[1])
