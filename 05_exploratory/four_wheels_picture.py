#!/usr/bin/env python3
"""four_wheels_picture.py -- EXPLORATORY. Draws four_wheels.png from four_wheels_test.py (hands) and one_try_test.py (bars). usage: python3 four_wheels_picture.py [picture.png]"""
import sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import four_wheels_test as fw
import one_try_test as ot

INK, SOFT, GRID, ACCENT, REST = "#191919", "#666666", "#e6e6e6", "#257de0", "#a3a3a3"
AT = {(1, 1): (0, 1), (-1, 1): (1, 0), (-1, -1): (0, -1), (1, -1): (-1, 0)}; NAME = {(1, 1): "no, no", (-1, 1): "yes, no", (-1, -1): "yes, yes", (1, -1): "no, yes"}


def wheels(a, x, hidden=None, names=False):
    h = fw.hands(x); t = sum(h.values()); t = t if abs(t) > 1e-9 else max(h.values(), key=abs); h = {w: z * abs(t) / t for w, z in h.items()}       # one shared turn means nothing
    for p, q in (((0, .56), (0, -.56)), ((-.56, 0), (.56, 0))): a.plot(*zip(p, q), color=GRID, lw=1.2, zorder=0)
    for w, (cx, cy) in AT.items():
        on = w == hidden; col = ACCENT if on else INK if hidden is None and abs(h[w]) > 1e-9 else REST; a.add_patch(plt.Circle((cx, cy), .44, fill=False, ec=col, lw=2.2 if on else 1.4))
        z = h[w] * 1j * .44; a.plot([cx, cx + z.real], [cy, cy + z.imag], color=col, lw=4 if on else 3, solid_capstyle="round"); a.plot(cx, cy, "o", ms=6, color=col)
        if names: a.text(cx, cy + (.55 if cy > 0 else -.55), NAME[w], ha="center", va="bottom" if cy > 0 else "top", fontsize=10, color=SOFT)
    a.set_xlim(-1.62, 1.62); a.set_ylim(-1.82, 1.82); a.set_aspect("equal"); a.axis("off")


def main(fn):
    hide = (-1, 1); o = fw.spread(fw.START); k = fw.look(o, *hide); f = fw.finish(k)
    fig = plt.figure(figsize=(11.5, 8.2)); top = fig.add_gridspec(1, 4, left=.03, right=.985, top=.83, bottom=.475, wspace=.02)
    for j, (x, nm) in enumerate(((fw.START, "Start"), (o, "Opened: four equal hands"), (k, "One look: its hand turns round"), (f, "Found: only it is left"))): a = fig.add_subplot(top[0, j]); wheels(a, x, hide, names=j == 0); a.set_title(nm, fontsize=11.5, color=INK)
    low = fig.add_gridspec(1, 2, left=.03, right=.975, top=.385, bottom=.07, wspace=.16, width_ratios=[1, 2.1]); a = fig.add_subplot(low[0, 0]); wheels(a, fw.E[0], names=True); a.set_title("The number 1, read as two partners", fontsize=11.5, color=INK, pad=4)
    a = fig.add_subplot(low[0, 1]); n = (4, 8, 16, 32); mine = [ot.one(("four", (0, 1, 0, 0, 0), 1))[0]] + [ot.one((p, (0, 1, 0, 0, 0), 1))[0] for p in (3, 4, 5)]; other = [100 * (1 + looks) / m for m, looks in zip(n, (1, 2, 2, 2))]
    for i, (p, q) in enumerate(zip(mine, other)):
        box = dict(facecolor="white", edgecolor="none", pad=1); a.bar(i - .1, p, width=.15, color=ACCENT); a.bar(i + .1, q, width=.15, color=REST); a.text(i - .1, p + 3, "%.0f%%" % p, ha="center", fontsize=11, color=INK, bbox=box); a.text(i + .1, q + 3, "%.0f%%" % q, ha="center", fontsize=11, color=SOFT, bbox=box)
    a.set_xticks(range(4)); a.set_xticklabels(["%d places" % m for m in n]); a.set_ylim(0, 112); a.set_yticks([0, 50, 100]); a.set_yticklabels(["0%", "50%", "100%"]); a.grid(axis="y", color=GRID, lw=.8); a.set_axisbelow(True); a.tick_params(length=0, colors=SOFT, labelsize=10.5)
    a.spines[["top", "right", "left"]].set_visible(False); a.spines["bottom"].set_color(SOFT); a.set_title("Chance of finding it in one try", fontsize=11.5, color=INK, loc="left", pad=8)
    a.legend([plt.Rectangle((0, 0), 1, 1, color=ACCENT), plt.Rectangle((0, 0), 1, 1, color=REST)], ["your machine", "best ordinary machine, as many looks"], frameon=False, fontsize=10.5, loc="lower right", bbox_to_anchor=(1.01, .99), ncols=2, columnspacing=1.4, labelcolor=INK, handlelength=1, handleheight=1)
    fig.text(.03, .95, "Four wheels, one try", fontsize=17, color=INK, weight="bold"); fig.text(.03, .915, "Two pages held as one thing have four directions, and each direction has its own wheel. Blue is where the thing is hidden.", fontsize=11, color=SOFT)
    fig.savefig(fn, dpi=150, facecolor="white")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "four_wheels.png")
