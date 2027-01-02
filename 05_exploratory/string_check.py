#!/usr/bin/env python3
"""
string_check.py -- EXPLORATORY, not part of the model. The owner (2027-01-01): "Each is another 1 in the 0,1,2 sequence (a new key on the piano or a set of keys
being played together) it's basically another string note because the piano isn't the keys, it's the vibration of the strings".
A string held at 0 and at 1; note n has the shape sin(n pi x).
usage: python3 string_check.py [picture.png]        No marks were written: known physics, checked.
"""
import sys
import numpy as np

x = np.linspace(0, 1, 100001); note = lambda n, t=0.: np.sin(n * np.pi * x) * np.cos(n * np.pi * t)


def main():
    print("held at both ends, only whole notes fit: size at the far end for 1, 1.5, 2, 2.5, 3:", [round(abs(float(np.sin(n * np.pi))), 3) for n in (1, 1.5, 2, 2.5, 3)])
    t = .13; both = (np.sin(np.pi * (x - t)) + np.sin(np.pi * (x + t))) / 2; print("a note is a wave running forward and back at once:", np.allclose(both, note(1, t)))
    for n in (1, 2, 4, 8):
        s = note(n); h = len(x) // 2
        print("note %d: middle %s; turned end for end and upside down it is the same: %s; ups and downs add to %.3f; its left half is the whole note before, at half the length: %s" % (
            n, "still" if abs(s[h]) < 1e-9 else "moving", np.allclose(-s[::-1], s), s.mean(), np.allclose(np.interp(x / 2, x, s), note(n // 2)) if n > 1 else "-"))


def picture(fn):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    blue, red = "#2b5c8a", "#b5482f"; fig, ax = plt.subplots(4, 1, figsize=(8.5, 7.6)); q = x[::100]
    for a, n, l in zip(ax, (1, 2, 4, 8), ("the string's first note: one whole", "doubled: a whole and its inversion, joined at a still middle", "doubled again", "and again")):
        for c in (1, .6, .2, -.2, -.6, -1):
            y = c * np.sin(n * np.pi * q); k = np.floor(q * n - 1e-9).clip(0).astype(int) % 2
            for v, col in ((0, blue), (1, red)): a.plot(q, np.where(k == v, y, np.nan), color=col, lw=2.6 if c == 1 else .9, alpha=1 if c == 1 else .35)
        a.plot(np.arange(n + 1) / n, np.zeros(n + 1), "o", color="black", ms=7, zorder=5); a.axis("off"); a.set_ylim(-1.15, 1.15); a.set_title(l, fontsize=12.5, pad=3)
    ax[0].text(-.03, 0, "0", fontsize=14, va="center"); ax[0].text(1.02, 0, "1", fontsize=14, va="center"); fig.tight_layout(); fig.savefig(fn, dpi=115)


if __name__ == "__main__":
    main()
    if len(sys.argv) > 1: picture(sys.argv[1])
