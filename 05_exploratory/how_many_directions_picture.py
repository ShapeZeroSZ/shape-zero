#!/usr/bin/env python3
"""how_many_directions_picture.py -- part of the base; not yet joined to the model. Draws how_many_directions.png for TRIAD_CHAIN_NOTE.md (2027-01-02).
Above: the ten opening speeds, read from how_many_directions_check_output.txt. Below: the six two-direction lattices of P10 in how_many_directions_check.py, run again. A picture of
that run, not a test. Each square is shaded to its own brightest node, so brightness cannot be compared between squares; places can.
usage: python3 how_many_directions_picture.py [picture.png]        (about half a minute on four cores)"""
import os, re, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import how_many_directions_check as H
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from four_at_once_picture import BLUE, GRID, INK, REST, SOFT

HERE = Path(__file__).resolve().parent; NUM = r"\d\.\d{5}"
S3, S3B = H.along(2, (0, 0, 1), (1, 1, 1), (2, 2, -1), (3, 3, -1)), H.along(2, (0, 0, 1), (1, 1, -1), (2, 2, -1), (3, 3, 1))      # another of the three; another of the six
PAIRS = (("two of the three", H.THREE, S3), ("one of the three (across)\nand one of the six (up)", H.THREE, S3B), ("two of the six", H.SIX, S3B))


def square(job): return H.at_once(job[:2], job[2], 184, 7, 100.)[1]


def main(out):
    text = (HERE / "how_many_directions_check_output.txt").read_text(); ten = {int(m.group(1)): [float(x) for x in re.findall(NUM, m.group(2))] for m in re.finditer(r"waves of (\d+) nodes: (\d.*\|.*\|.*)", text)}; whole = [float(x) for x in re.findall(NUM, re.search(r"carried at ([^(]*)", text).group(1))]
    with Pool(min(4, os.cpu_count() or 1)) as pool: seen = pool.map(square, [(a, b, k) for k in (0., H.KEY) for _, a, b in PAIRS], chunksize=1)
    plt.rcParams.update({"font.size": 10.5, "font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": SOFT})
    fig = plt.figure(figsize=(10.6, 11.7), facecolor="white"); top = fig.add_gridspec(1, 3, left=.085, right=.975, top=.89, bottom=.67, wspace=.08); low = fig.add_gridspec(2, 3, left=.085, right=.975, top=.545, bottom=.02, wspace=.06, hspace=.06)
    fig.text(.085, .972, "A node of two parts, offered ten kinds of step: three directions stay open", fontsize=15, fontweight="bold", va="top")
    fig.text(.085, .943, "How fast a still, faint wave widens along each of the ten. Make the wave longer, and three keep their speed; the others fade.", fontsize=10.5, color=SOFT, va="top")
    for c, (s, w) in enumerate(zip(ten, whole)):
        ax = fig.add_subplot(top[c]); v = ten[s]; ax.bar(range(10), v, .62, color=[BLUE] * 3 + [REST] * 7, zorder=3); ax.bar([3], [w], .62, facecolor="none", edgecolor=INK, linewidth=1.1, zorder=4)
        ax.set_ylim(0, .125); ax.set_xlim(-.7, 9.7); ax.set_xticks([]); ax.set_yticks([0, .05, .1]); ax.grid(axis="y", color=GRID, linewidth=.8, zorder=0); ax.tick_params(length=0); ax.set_title("a wave %d nodes wide" % s, fontsize=10.5, pad=5)
        for side in ("top", "right", "left"): ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(SOFT)
        if c: ax.set_yticklabels([])
        else: ax.set_ylabel("opening speed\n(nodes per unit of time)")
        if c == 0: ax.text(1, .1125, "the three", ha="center", color=INK, fontsize=9.5); ax.text(3.55, .1005, "the shared step: carries the\nwhole wave as fast, and\ndoes not open it", color=INK, fontsize=9, va="top"); ax.text(6.5, .026, "the six", ha="center", color=INK, fontsize=9.5)
    fig.text(.085, .628, "Two kinds of step at once, on a whole lattice", fontsize=12.5, fontweight="bold", va="top")
    fig.text(.085, .606, "A small still wave starts in the middle of every square. This is where its energy is at time 100.", fontsize=10.5, color=SOFT, va="top"); shade = LinearSegmentedColormap.from_list("one", ["#ffffff", "#cfe2f8", "#86b6ec", BLUE, "#0f3f7a"])
    for i, e in enumerate(seen):
        r, c = divmod(i, 3); ax = fig.add_subplot(low[r, c]); ax.imshow(e.T / e.max(), origin="lower", cmap=shade, vmin=0, vmax=1, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
        for side in ax.spines.values(): side.set_color(GRID)
        if r == 0: ax.set_title(PAIRS[c][0], fontsize=10.5, pad=6)
        if c == 0: ax.set_ylabel(("no key held", "the key held")[r], fontsize=11.5, labelpad=8)
        if i == 0: ax.plot([8, 58], [10, 10], color=INK, linewidth=1.6); ax.text(33, 13, "50 nodes", ha="center", fontsize=9)
    fig.savefig(out, dpi=150); print("drawn:", Path(out).name)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else HERE / "how_many_directions.png")
