#!/usr/bin/env python3
"""
top_funnel_check.py -- EXPLORATORY, not part of the model. The owner (2026-12-31): "there is still a funnel from the spiral at the top. I was trying to
see if that had a measured force".
The funnel: the two arms above the point where they cross at the head. The flow: the two inward whirls of spiral_physics_check.py, held fixed.
The force measured is the push on something carried by the flow: its change of speed.
usage: python3 top_funnel_check.py [picture.png]        No marks were written: measurements.
"""
import sys
import numpy as np
from almond_check import tip
from spiral_check import EYE, spiral
from spiral_physics_check import flow

t = np.linspace(-1.3, .6, 200001); ARM = spiral(t); i0 = int(np.argmin(np.abs(ARM[0]))); HEAD = ARM[:, i0]
OUT = ARM[:, :i0 + 1][:, ::-1]                            # one arm from the crossing outward (to the left)


def push(x, y, h=1e-4):
    U, V = flow(x, y); dx = [(p - q) / (2 * h) for p, q in zip(flow(x + h, y), flow(x - h, y))]; dy = [(p - q) / (2 * h) for p, q in zip(flow(x, y + h), flow(x, y - h))]
    return U * dx[0] + V * dy[0], U * dx[1] + V * dy[1]


def main():
    k = int(np.argmax(OUT[1])); s = (OUT[:, 200] - OUT[:, 0]); ang = np.degrees(np.arctan2(s[1], -s[0]))
    print("1. shape: the arms part at height %.4f, opening %.1f degrees wide; the rim is at height %.4f, %.4f to each side. Top of the cross: %.4f" % (HEAD[1], 180 - 2 * ang, OUT[1, k], -OUT[0, k], tip(1)))
    print("2. across the mouth at the rim's height: sideways and downward speed, by distance from the upright")
    X = np.array([0, .1, .25, .5, .75, 1.]); U, V = flow(X, np.full(6, OUT[1, k])); print("   out   ", X); print("   in    ", (-U).round(3)); print("   down  ", (-V).round(3))
    y = np.array([.6136, .866, 1.2, 2., 4., 8., 20., 80.]); z = 0 * y; V = flow(z, y)[1]; F = push(z, y)[1]; d = y - EYE[1]
    e = 1e-3; pw = lambda f: ((np.log(np.abs(f(d * (1 + e)))) - np.log(np.abs(f(d * (1 - e))))) / (np.log(1 + e) - np.log(1 - e))).round(2)
    print("3. on the upright, from the head up:\n   height        ", y); print("   speed down    ", (-V).round(4)); print("   push down     ", (-F).round(5)); print("   push, as a power of the distance from the eyes", pw(lambda q: push(0 * q, q + EYE[1])[1]), "  (gravity: -2)")
    q = np.linspace(0, np.pi, 7); X, Y = 40 * np.cos(q), EYE[1] + 40 * np.sin(q); fx, fy = push(X, Y); print("   far off, does it depend on the side you stand on? push at one distance, seven directions:", (np.hypot(fx, fy) / np.hypot(fx, fy).mean()).round(2))


def picture(fn):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 5.4), gridspec_kw=dict(width_ratios=[1.35, 1])); gold, pur = "#c98a1b", "#7a5a9a"; x = ax[0]; x.set_aspect("equal"); x.axis("off"); x.set_xlim(-1.45, 1.45); x.set_ylim(-.55, 1.55)
    X, Y = np.meshgrid(np.linspace(-1.45, 1.45, 200), np.linspace(-.55, 1.55, 150)); U, V = flow(X, Y); x.streamplot(X, Y, U, V, color="#bbbbbb", density=1.1, linewidth=.9, arrowsize=.9); x.plot([0, 0], [-.55, .866], color="black", lw=5, alpha=.7); x.plot([-.5, .5], [0, 0], color="black", lw=5, alpha=.7)
    T = np.linspace(-1.3, 2.2, 1200); S = spiral(T); x.plot(S[0], S[1], color=gold, lw=3); x.plot(-S[0], S[1], color=pur, lw=3); x.plot(*HEAD, "o", color="black", ms=9, zorder=6); x.set_title("The funnel at the top: the arms open,\nand everything runs in and down", fontsize=13)
    x = ax[1]; y = np.linspace(-1.1, 4, 400); F = -push(0 * y, y)[1]; x.semilogx(F, y, color="black", lw=2.5); x.axhline(HEAD[1], color=gold, lw=1.4); x.text(F.min() * 1.1, HEAD[1] + .08, "the head", color="#8a5e10", fontsize=12); x.axhline(EYE[1], color="gray", lw=1); x.text(F.min() * 1.1, EYE[1] + .08, "between the eyes", color="gray", fontsize=12); x.set_xlabel("push down the upright", fontsize=12); x.set_ylabel("height", fontsize=12); x.spines[["top", "right"]].set_visible(False); x.set_title("How hard it pushes", fontsize=13)
    fig.tight_layout(); fig.savefig(fn, dpi=110, bbox_inches="tight", pad_inches=.15)


if __name__ == "__main__":
    main()
    if len(sys.argv) > 1: picture(sys.argv[1])
