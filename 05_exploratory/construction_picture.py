#!/usr/bin/env python3
"""construction_picture.py -- EXPLORATORY, not part of the model. The owner's construction in his order: at every level a line, then a cross,
then doubling until full, then a flip. usage: python3 construction_picture.py out.png"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, RED = "#2b5c8a", "#b5482f"
TH = np.linspace(0, 2 * np.pi, 160)
U, V = np.mgrid[0:2 * np.pi:21j, 0:np.pi:11j]
S = np.array([np.cos(U) * np.sin(V), np.sin(U) * np.sin(V), np.cos(V)])


def ball(ax, c, r, col, al): ax.plot_surface(*(r * S + np.array(c)[:, None, None]), color=col, alpha=al, linewidth=0, shade=True)


def main(fn):
    fig = plt.figure(figsize=(12, 12.6)); head = ("A line", "A cross", "Keep doubling", "Full")
    rows = ("Lines\nmake a circle", "Circles\nmake a sphere", "Spheres\nmake a ring", "Rings make a\nbigger sphere")
    def flat(i, j):
        ax = fig.add_axes([.17 + .205 * j, .735 - .235 * i, .2, .2]); ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3); return ax
    def deep(i, j, lim, e=16, a=24):
        ax = fig.add_axes([.17 + .205 * j, .735 - .235 * i, .2, .2], projection="3d", proj_type="ortho"); ax.set_axis_off(); ax.set_box_aspect((1, 1, 1), zoom=1.35); ax.view_init(e, a)
        for f in (ax.set_xlim, ax.set_ylim, ax.set_zlim): f(-lim, lim)
        return ax
    for j, h in enumerate(head): fig.text(.27 + .205 * j, .955, h, ha="center", fontsize=15, weight="bold")
    for i, r in enumerate(rows): fig.text(.085, .835 - .235 * i, r, ha="center", va="center", fontsize=13)
    for i in range(3): fig.text(.085, .73 - .235 * i, "flip sideways ↓" if i != 1 else "full: it splits ↓", ha="center", fontsize=11, color="gray")
    fig.text(.085, .012, "full: it splits.\nTwo joined, a new line ↺", ha="center", fontsize=11, color="gray")
    for j, n in enumerate((1, 2, 8, 90)):
        ax = flat(0, j)
        for q in np.arange(n) * np.pi / n: ax.plot([np.sin(q), -np.sin(q)], [np.cos(q), -np.cos(q)], color=BLUE, lw=2 if n < 9 else .8)
        if j < 2: ax.text(0, 1.08, "0", ha="center", fontsize=13); ax.text(0, -1.27, "1", ha="center", fontsize=13)
        if j == 1: ax.text(1.12, -.05, "2", fontsize=13, color=RED)
    for j, n in enumerate((1, 2, 6, 24)):
        ax = deep(1, j, .95, 10, 0)
        for q in np.arange(n) * np.pi / n:
            for p in np.arange(24 if n < 24 else 14) * np.pi / (24 if n < 24 else 14):
                d = np.array([np.sin(p) * np.cos(q), np.sin(p) * np.sin(q), np.cos(p)]); ax.plot(*[[-x, x] for x in d], color=BLUE, lw=.7)
    ring = lambda ax, n, tilt, r, al: [ball(ax, (np.sin(t) * np.cos(tilt), np.sin(t) * np.sin(tilt), np.cos(t)), r, BLUE if k < n else RED, al) for k, t in enumerate(np.arange(2 * n) * np.pi / n)]
    for j, (n, al) in enumerate(((1, .95), (2, .6), (4, .3), (12, .09))): ax = deep(2, j, 1.75, 8, 0); ring(ax, n, np.pi / 2, 1, al)
    for j, (m, al) in enumerate(((1, .4), (2, .22), (4, .1), (8, .05))):
        ax = deep(3, j, 1.75, 12, 0)
        for t in np.arange(m) * np.pi / m: ring(ax, 6, t, 1, al)
    fig.savefig(fn, dpi=105)


if __name__ == "__main__":
    main(sys.argv[1])
