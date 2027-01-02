#!/usr/bin/env python3
"""four_at_once_picture.py -- EXPLORATORY. Draws four_at_once.png from the machines of four_at_once_test.py. usage: python3 four_at_once_picture.py [picture.png]"""
import itertools
import sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from four_at_once_test import DRAWERS, N, machine, program, read, run, side_by_side

INK, SOFT, GRID, BLUE, ORANGE, REST = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230", "#a3a3a3"


def numbers(x=20):
    R = [machine((m, y, 1000 * m + 10 * y)) for m in range(4) for y in range(N)]; V = {(m, y): v for m, y, v, _, _, _ in R}; F = [r[3] for r in R if r[1] == x]; S = [r[4] for r in R if r[1] == x]
    o = np.array(list(itertools.product(range(N), repeat=4)), dtype=np.int8); c = (o[:, :, None] == o[:, None, :]).sum(2); M = c.max(1); k = (c == M[:, None]).sum(1) / M
    vote = float(np.prod([F[m][o[:, m]] for m in range(4)], 0) @ (((o == x).sum(1) == M) / k))
    G = np.prod([np.array([[np.vdot(V[m, a], V[m, b]) for b in range(N)] for a in range(N)]) for m in range(4)], 0)
    bars = [("Four ordinary machines, one look each", 5 / 32, REST), ("Four machines, the drawers shared out", np.mean([s[x] for s in S]), BLUE), ("One machine alone", F[0][x], BLUE),
            ("Four machines apart, the answer most of them give", vote, BLUE), ("Four machines read together", read(G)[0], BLUE)]
    row = [run(program(DRAWERS[x], k), 1)["chance"][x] for k in range(1, 5)]; side = [side_by_side(N, p)[1][0] for p in range(1, 15)]; return bars, row, side


def main(fn):
    bars, row, side = numbers(); fig = plt.figure(figsize=(12, 6.4)); gs = fig.add_gridspec(1, 2, left=.03, right=.965, top=.79, bottom=.11, wspace=.16, width_ratios=[1, 1.08])
    a = fig.add_subplot(gs[0, 0])
    for i, (nm, v, col) in enumerate(bars):
        box = dict(facecolor="white", edgecolor="none", pad=1.5); y = 4 - i; a.barh(y, 100 * v, height=.36, color=col); a.text(0, y + .3, nm, fontsize=10.5, color=INK, va="bottom", bbox=box); a.text(100 * v + 1.5, y, "%.1f%%" % (100 * v), fontsize=11, color=INK, va="center", bbox=box)
    a.axvline(100 * side[3], color=SOFT, lw=1.5, ls=(0, (4, 3))); a.text(100 * side[3] + 1.5, 4.72, "no four at once\ncan pass %.1f%%" % (100 * side[3]), fontsize=10, color=SOFT, va="bottom")
    a.set_xlim(0, 100); a.set_ylim(-.45, 5.4); a.set_yticks([]); a.set_xticks([0, 25, 50, 75, 100]); a.set_xticklabels(["0%", "25%", "50%", "75%", "100%"]); a.grid(axis="x", color=GRID, lw=.8); a.set_axisbelow(True)
    a.tick_params(length=0, colors=SOFT, labelsize=10.5); a.spines[["top", "right", "left"]].set_visible(False); a.spines["bottom"].set_color(SOFT); a.set_title("One try each, all at the same moment", fontsize=12, color=INK, loc="left", pad=10)
    b = fig.add_subplot(gs[0, 1]); p = np.arange(1, 15)
    b.plot(p, 100 * (p + 1) / N, color=REST, lw=2, marker="o", ms=7, mec="white", mew=1.2); b.plot(p, 100 * np.array(side), color=BLUE, lw=2, marker="o", ms=8, mec="white", mew=1.2, clip_on=False, zorder=4)
    b.plot(p[:4], 100 * np.array(row), color=ORANGE, lw=2, marker="o", ms=8, mec="white", mew=1.2, clip_on=False, zorder=5)
    b.annotate("your wheels taking turns:\n%.1f%% after 4 tries" % (100 * row[3]), (4, 100 * row[3]), (10, 4), textcoords="offset points", fontsize=10.5, color=INK, va="bottom")
    b.annotate("side by side, one try each:\n%.1f%% with 4" % (100 * side[3]), (4, 100 * side[3]), (10, -4), textcoords="offset points", fontsize=10.5, color=INK, va="top")
    b.annotate("sure with 14", (14, 100), (-8, -20), textcoords="offset points", fontsize=10.5, color=INK, ha="right"); b.text(14, 100 * 15 / N + 3, "ordinary machines", fontsize=10.5, color=SOFT, ha="right")
    b.set_xlim(.6, 14.4); b.set_ylim(0, 108); b.set_xticks([1, 2, 4, 6, 8, 10, 12, 14]); b.set_yticks([0, 25, 50, 75, 100]); b.set_yticklabels(["0%", "25%", "50%", "75%", "100%"]); b.grid(axis="y", color=GRID, lw=.8); b.set_axisbelow(True)
    b.tick_params(length=0, colors=SOFT, labelsize=10.5); b.spines[["top", "right", "left"]].set_visible(False); b.spines["bottom"].set_color(SOFT); b.set_xlabel("tries", color=SOFT, fontsize=11)
    b.set_title("Tries side by side, or one after another", fontsize=12, color=INK, loc="left", pad=10)
    fig.text(.03, .94, "Four double wheels on the 32 drawers", fontsize=17, color=INK, weight="bold"); fig.text(.03, .895, "Chance of naming the drawer where something is hidden. Left: measured. Right: blue is the best any machines side by side can do; orange is measured.", fontsize=11, color=SOFT)
    fig.savefig(fn, dpi=150, facecolor="white")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "four_at_once.png")
