#!/usr/bin/env python3
"""smooth_turn_picture.py -- EXPLORATORY. Draws smooth_turn.png: where the turn that makes four tries sure lies among the clicks. Numbers from smooth_turn_test.py. usage: python3 smooth_turn_picture.py [picture.png]"""
import sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from smooth_turn_test import TURN, clicks, found

INK, SOFT, GRID, BLUE, ORANGE, REST = "#191919", "#666666", "#d9d9d9", "#257de0", "#f47230", "#a3a3a3"


def main(fn):
    plain = found([(np.pi, np.pi)] * 4); eighth = clicks(8, 4)[0]; smooth = found([(TURN, TURN)] * 4); at = lambda d, r=1: (r * np.sin(np.radians(d)), r * np.cos(np.radians(d)))    # 0 at the top, clockwise
    fig, a = plt.subplots(figsize=(10, 7.4)); fig.subplots_adjust(left=.02, right=.98, top=.83, bottom=.02)
    a.add_patch(plt.Circle((0, 0), 1, fill=False, ec=GRID, lw=2))
    for d in range(0, 360, 45):
        big = d % 90 == 0; x0, y0 = at(d, .9 if big else .94); x1, y1 = at(d, 1.06 if big else 1.03); a.plot([x0, x1], [y0, y1], color=SOFT, lw=2 if big else 1.3)
        if big: tx, ty = at(d, 1.15); a.text(tx, ty, "%d°" % d, ha="center", va="center", fontsize=10.5, color=SOFT)
    for d, col, lw in ((180, REST, 3), (135, ORANGE, 3), (np.degrees(TURN), BLUE, 4)):
        x, y = at(d, .86); a.annotate("", (x, y), (0, 0), arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, mutation_scale=18, shrinkA=0, shrinkB=0))
    a.plot(0, 0, "o", ms=7, color=INK)
    for x, y, col, txt, bold in ((-1.5, -1.3, REST, "two quarter clicks, 180°: the plain search,\nfound %.2f%% after four tries" % (100 * plain), False),
                                 (.92, -.5, ORANGE, "eighth clicks, 135° for some turns:\nat best %.2f%%" % (100 * eighth), False),
                                 (.3, -1.3, BLUE, "your smooth wheel, %.2f° every time:\nfound %.0f%%, every drawer" % (np.degrees(TURN), 100 * smooth), True)):
        a.plot([x - .14, x - .04], [y - .075, y - .075], color=col, lw=4, solid_capstyle="round"); a.text(x, y, txt, fontsize=11, color=INK, ha="left", va="top", weight="bold" if bold else "normal")
    a.set_xlim(-1.75, 2.3); a.set_ylim(-1.75, 1.3); a.set_aspect("equal"); a.axis("off")
    fig.text(.04, .93, "The turn that makes four tries sure lies between the clicks", fontsize=16, color=INK, weight="bold")
    fig.text(.04, .885, "How far the page that says yes is turned in each try. Something hidden in one of 32 drawers; four tries, one after another.", fontsize=11, color=SOFT)
    fig.savefig(fn, dpi=150, facecolor="white")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "smooth_turn.png")
