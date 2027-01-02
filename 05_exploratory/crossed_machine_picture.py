#!/usr/bin/env python3
"""crossed_machine_picture.py -- EXPLORATORY. Draws crossed_machine.png from runs of crossed_machine_test.py. usage: python3 crossed_machine_test.py picture.png"""
import numpy as np
from crossed_machine_test import DRAWERS, N, program, run

INK, SOFT, GRID, ACCENT, REST = "#191919", "#666666", "#e6e6e6", "#257de0", "#a3a3a3"


def draw(fn, hidden=20):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    full = program(DRAWERS[hidden], 5); sizes = []
    for steps in (1, 6, 13, 49):
        o = run(full[:steps], 1); z = np.zeros(N, complex); z[o["drawer"]] = o["size"]; z = z / (z.sum() / abs(z.sum())); assert np.abs(z.imag).max() < 1e-9; sizes.append(z.real)        # one overall sign means nothing: it is set so that the sizes add to a positive number
    fig = plt.figure(figsize=(11.5, 8.3)); gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.55], hspace=.3, wspace=.1, left=.075, right=.975, top=.84, bottom=.085)
    for j, (v, nm) in enumerate(zip(sizes, ("Start: all drawers equal", "First look: it turns to minus", "First round done: it has grown", "Four rounds: nearly only it"))):
        a = fig.add_subplot(gs[0, j]); a.bar(range(N), v, width=.72, color=[ACCENT if i == hidden else REST for i in range(N)]); a.axhline(0, color=SOFT, lw=.8); a.set_ylim(-.24, 1.08); assert v.min() > -.24 and v.max() < 1.08; a.set_xticks([]); a.set_title(nm, fontsize=11, color=INK, loc="left")
        a.spines[["top", "right", "bottom", "left"]].set_visible(False); a.set_yticks([0, .5, 1]); a.grid(axis="y", color=GRID, lw=.8); a.set_axisbelow(True); a.tick_params(length=0, colors=SOFT, labelsize=10); a.set_yticklabels(["0", "0.5", "1"] if j == 0 else [])
        if j == 0: a.set_ylabel("size of each drawer", color=SOFT, fontsize=10.5)
    a = fig.add_subplot(gs[1, :]); k = np.arange(0, 6); c = [100 * run(program(DRAWERS[hidden], int(q)), 1)["chance"][hidden] for q in k]; ordinary = 100 * (2 * k + 1) / N
    a.grid(axis="y", color=GRID, lw=.8); a.set_axisbelow(True); a.plot(2 * k, ordinary, color=REST, lw=2, marker="o", ms=8, mec="white", mew=1.5); a.plot(2 * k, c, color=ACCENT, lw=2, marker="o", ms=9, mec="white", mew=1.5, clip_on=False, zorder=5)
    a.annotate("your machine: 99.9%", (8, c[4]), (0, 11), textcoords="offset points", ha="center", color=INK, fontsize=12); a.annotate("best an ordinary machine can do: 28.1%", (8, ordinary[4]), (6, 13), textcoords="offset points", ha="right", color=INK, fontsize=12); a.annotate("one round too many: 86.0%", (10, c[5]), (4, -37), textcoords="offset points", ha="right", color=SOFT, fontsize=10.5)
    a.set_ylim(0, 112); a.set_xlim(-.3, 10.4); a.set_yticks([0, 25, 50, 75, 100]); a.set_yticklabels(["0%", "25%", "50%", "75%", "100%"]); a.set_xticks(2 * k); a.set_xlabel("looks", color=SOFT, fontsize=11); a.set_ylabel("chance of naming the right drawer", color=SOFT, fontsize=10.5); a.tick_params(length=0, colors=SOFT, labelsize=10.5); a.spines[["top", "right", "left"]].set_visible(False); a.spines["bottom"].set_color(SOFT)
    fig.text(.075, .945, "Finding one thing hidden in 32 drawers", fontsize=16, color=INK, weight="bold"); fig.text(.075, .908, "Top: the 32 drawers, all held at once. Blue is where it is hidden. Bottom: how sure the machine is after each pair of looks.", fontsize=11, color=SOFT)
    fig.savefig(fn, dpi=150, facecolor="white")
