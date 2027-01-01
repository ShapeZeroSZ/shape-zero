#!/usr/bin/env python3
"""four_double_wheels_picture.py -- part of the base; not yet joined to the model. Draws four_double_wheels.png for FOUR_DOUBLE_WHEELS_HANDOFF.md (2027-01-01).
It is four_at_once.png again, with one change the owner pointed out: the wheels taking turns are now shown with the smooth turn of smooth_turn_test.py
(158.41 degrees, 100 in a hundred after four tries, every drawer), which was run after four_at_once.png was drawn. four_at_once.png is kept as it was.
Numbers from the machines of four_at_once_test.py and smooth_turn_test.py. usage: python3 four_double_wheels_picture.py [picture.png]"""
import sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from four_at_once_picture import BLUE, GRID, INK, ORANGE, REST, SOFT, numbers
from four_at_once_test import N
from smooth_turn_test import TURN, machine


def main(fn):
    bars, row, side = numbers(); smooth = [machine((20, [(TURN, TURN)] * k, 1))[0] for k in range(1, 5)]
    fig = plt.figure(figsize=(12, 6.4)); gs = fig.add_gridspec(1, 2, left=.03, right=.965, top=.75, bottom=.11, wspace=.16, width_ratios=[1, 1.08])
    a = fig.add_subplot(gs[0, 0])
    for i, (nm, v, col) in enumerate(bars):
        box = dict(facecolor="white", edgecolor="none", pad=1.5); y = 4 - i; a.barh(y, 100 * v, height=.36, color=col); a.text(0, y + .3, nm, fontsize=10.5, color=INK, va="bottom", bbox=box); a.text(100 * v + 1.5, y, "%.1f%%" % (100 * v), fontsize=11, color=INK, va="center", bbox=box)
    a.axvline(100 * side[3], color=SOFT, lw=1.5, ls=(0, (4, 3))); a.text(100 * side[3] + 1.5, 4.72, "no four at once\ncan pass %.1f%%" % (100 * side[3]), fontsize=10, color=SOFT, va="bottom")
    a.set_xlim(0, 100); a.set_ylim(-.45, 5.4); a.set_yticks([]); a.set_xticks([0, 25, 50, 75, 100]); a.set_xticklabels(["0%", "25%", "50%", "75%", "100%"]); a.grid(axis="x", color=GRID, lw=.8); a.set_axisbelow(True)
    a.tick_params(length=0, colors=SOFT, labelsize=10.5); a.spines[["top", "right", "left"]].set_visible(False); a.spines["bottom"].set_color(SOFT); a.set_title("One try each, all at the same moment", fontsize=12, color=INK, loc="left", pad=10)
    b = fig.add_subplot(gs[0, 1]); p = np.arange(1, 15)
    b.plot(p, 100 * (p + 1) / N, color=REST, lw=2, marker="o", ms=7, mec="white", mew=1.2); b.plot(p, 100 * np.array(side), color=BLUE, lw=2, marker="o", ms=8, mec="white", mew=1.2, clip_on=False, zorder=4)
    b.plot(p[:4], 100 * np.array(smooth), color=ORANGE, lw=2, marker="o", ms=8, mec="white", mew=1.2, clip_on=False, zorder=5)
    b.annotate("your smooth wheel taking turns:\n%.0f%% after 4 tries, every drawer" % (100 * smooth[3]), (4, 100 * smooth[3]), (10, 4), textcoords="offset points", fontsize=10.5, color=INK, va="bottom")
    b.annotate("(quarter clicks: %.1f%%)" % (100 * row[3]), (4, 100 * smooth[3]), (10, -6), textcoords="offset points", fontsize=10, color=SOFT, va="top")
    b.annotate("side by side, one try each:\n%.1f%% with 4" % (100 * side[3]), (4, 100 * side[3]), (10, -4), textcoords="offset points", fontsize=10.5, color=INK, va="top")
    b.annotate("sure with 14", (14, 100), (-8, -20), textcoords="offset points", fontsize=10.5, color=INK, ha="right"); b.text(14, 100 * 15 / N + 3, "ordinary machines", fontsize=10.5, color=SOFT, ha="right")
    b.set_xlim(.6, 14.4); b.set_ylim(0, 108); b.set_xticks([1, 2, 4, 6, 8, 10, 12, 14]); b.set_yticks([0, 25, 50, 75, 100]); b.set_yticklabels(["0%", "25%", "50%", "75%", "100%"]); b.grid(axis="y", color=GRID, lw=.8); b.set_axisbelow(True)
    b.tick_params(length=0, colors=SOFT, labelsize=10.5); b.spines[["top", "right", "left"]].set_visible(False); b.spines["bottom"].set_color(SOFT); b.set_xlabel("tries", color=SOFT, fontsize=11)
    b.set_title("Tries side by side, or one after another", fontsize=12, color=INK, loc="left", pad=10)
    fig.text(.03, .945, "Four double wheels on the 32 drawers", fontsize=17, color=INK, weight="bold")
    fig.text(.03, .9, "Chance of naming the drawer where something is hidden. Left: from the machines; the last bar is the best reading of their pages, computed. Right: blue is the\nbest any machines side by side can do; orange is the smooth wheel (158.41° each turn), measured in the machine.", fontsize=10.5, color=SOFT, va="top")
    fig.savefig(fn, dpi=150, facecolor="white")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "four_double_wheels.png")
