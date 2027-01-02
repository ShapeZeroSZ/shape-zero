#!/usr/bin/env python3
"""lattice_try_picture.py -- part of the base; not yet joined to the model. Draws lattice_try.png for TRIAD_CHAIN_NOTE.md (2027-01-02).
One passage of lattice_try_check.py (searcher 0.001 high, two rows of four lumps 0.4 high, hidden in part 1), followed on its way. A picture of that run, not a test.
The same lattice is run with the searcher and without it, and the second is taken from the first. What is left is the searcher, also while it is inside a lump.
usage: python3 lattice_try_picture.py [picture.png]"""
import sys
import lattice_try_check as L                           # first: it sets one thread for numpy
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from four_at_once_picture import BLUE, GRID, INK, REST, SOFT

W, B, BOX = L.W, .001, dict(facecolor="white", edgecolor="none", pad=1.5)


def follow():
    """Where the searcher is, each part's share of it, how far the hidden part is turned against the rest, and its shape at three moments; and the lumps' places."""
    s, h = L.even(4), L.part(4); a, b = (L.lay([(x, s, .4, 4, h, 4, s)], 4, 80, 1) for x in (B, 0.)); u, v = (np.concatenate([a[i], b[i]], 2) for i in (0, 1)); N = u.shape[-1]; S = W.Stepper(u.shape, W.H)
    lumps = [(at, first) for _, at, _, first in a[3]]; where, amount, turn, shape = [], [], [], {}; t = 0; T = L.travel(N); marks = [L.START, 215, N - L.TAIL]
    for k in range(176):
        at = L.START + W.SPEED * t; d = W.cplx(u)[:, 0] - W.cplx(u)[:, 1]; w = d[:, max(0, int(at) - 45):int(at) + 46]; p = (abs(w) ** 2).sum(1); where.append(at); amount.append(p / p.sum()); turn.append(-np.degrees(np.angle((w[0] * w[1].conj()).sum())))
        for m in marks:
            if m not in shape and at >= m - 1.01: shape[m] = (np.sqrt((abs(d) ** 2).sum(0)), p / p.sum())
        n = int(round(T * (k + 1) / 175 / W.H)) - int(round(t / W.H)); S.run(u, v, n); t += n * W.H
    return np.array(where), np.array(amount), np.unwrap(np.radians(turn)) * 180 / np.pi, shape, lumps, W.lump(.4, N)[0], N


def bands(ax, x, y, parts):
    """A bump cut in bands, one for each part, as thick as its share: the hidden part at the bottom."""
    x, y = x[y > .02 * y.max()], y[y > .02 * y.max()]; low = np.zeros_like(y); edges = []
    for i, q in enumerate(parts):
        if q > .01: ax.fill_between(x, low, low + q * y, color=REST if i else BLUE, lw=0); edges.append(low + q * y)
        low = low + q * y
    for e in edges[:-1]: ax.plot(x, e, color="white", lw=1.4)


def main(fn):
    where, amount, turn, shape, lumps, f, N = follow(); x = np.arange(N); fig, ax = plt.subplots(4, 1, figsize=(11, 8.2), sharex=True, gridspec_kw=dict(height_ratios=[1, 1, 1.05, 1.4], left=.085, right=.97, top=.84, bottom=.07, hspace=.5))
    for m, (y, p) in shape.items(): k = slice(max(0, m - 42), min(N, m + 43)); bands(ax[0], x[k], y[k] / B, p)
    for at, first in lumps: k = slice(at - 14, at + 15); y = abs(np.roll(f, at - N // 2)); bands(ax[1], x[k], y[k], [1, 0, 0, 0] if first else [.25] * 4)
    for m, text in ((L.START, "before: an even mix"), (215, "after the look: still even"), (N - L.TAIL, "after the turn back")): ax[0].text(m, 1.12, text, ha="center", fontsize=10.5, color=INK)
    for m, side, text in ((208, "right", "the look: all in the hidden part"), (222, "left", "the turn back: the searcher's own mix")): ax[1].text(m, .45, text, ha=side, fontsize=10.5, color=INK)
    stop = where < 222; ax[2].plot(where[stop], turn[stop], color=BLUE, lw=2, solid_capstyle="round"); ax[2].plot(where[stop][-1], turn[stop][-1], "o", ms=8, color=BLUE, mec="white", mew=1.4); ax[2].text(where[stop][-1] + 7, turn[stop][-1], "about half round", fontsize=10.5, color=INK, va="center", bbox=BOX)
    ax[3].plot(where, 100 * amount[:, 1], color=SOFT, lw=2, solid_capstyle="round"); ax[3].plot(where, 100 * amount[:, 0], color=BLUE, lw=2, solid_capstyle="round")
    for y, c, text in ((amount[-1, 0], BLUE, "hidden part"), (amount[-1, 1], SOFT, "each of the other three")): ax[3].plot(where[-1], 100 * y, "o", ms=8, color=c, mec="white", mew=1.4, clip_on=False, zorder=5); ax[3].text(where[-1] + 7, 100 * y, text, fontsize=10.5, color=INK, va="center", bbox=BOX)
    ax[2].set_yticks([0, 90, 180]); ax[2].set_yticklabels(["0°", "90°", "180°"]); ax[2].set_ylim(-12, 205); ax[3].set_yticks([0, 25, 50, 75, 100]); ax[3].set_yticklabels(["0%", "25%", "50%", "75%", "100%"]); ax[3].set_ylim(-4, 106); ax[0].set_ylim(0, 1.375); ax[1].set_ylim(0, .55)          # the same scale but for the 400
    for q, title in zip(ax, ("The searcher at three moments (drawn 400 times taller than it is, beside the lumps)", "The lumps it passes", "How far the hidden part is turned against the other three", "How much of the searcher is in each part")):
        q.set_title(title, fontsize=11.5, color=INK, loc="left", pad=7, weight="bold"); q.spines[["top", "right", "left"]].set_visible(False); q.spines["bottom"].set_color(GRID); q.tick_params(length=0, colors=SOFT, labelsize=10)
    for q in ax[:2]: q.set_yticks([])
    for q in ax[2:]: q.grid(axis="y", color=GRID, lw=.8); q.set_axisbelow(True)
    ax[3].set_xlabel("place along the lattice, in nodes (the searcher goes from left to right)", color=SOFT, fontsize=10.5); ax[3].set_xlim(0, 480)
    fig.text(.085, .955, "One try in the model's lattice", fontsize=17, color=INK, weight="bold")
    fig.text(.085, .935, "Blue is the hidden part, grey the other three. The look turns the hidden part and changes no amount. The turn back\nmakes that turn into an amount: everything comes out in the hidden part.", fontsize=11, color=SOFT, va="top")
    fig.savefig(fn, dpi=150, facecolor="white")
    print("turn after the look %.1f degrees; shares between the rows %s; at the end %s" % (turn[stop][-1], W.row(amount[stop][-1], 4), W.row(amount[-1], 4)))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "lattice_try.png")
