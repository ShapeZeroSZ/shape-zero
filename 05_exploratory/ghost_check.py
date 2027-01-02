#!/usr/bin/env python3
"""
ghost_check.py -- EXPLORATORY, not part of the model. The owner (2026-12-31): "each turn of itself is like a quantum spin where it leave it's old self
behind like a ghost".
Reading (this side's): at each quarter turn the state turns and hands a share of itself to a place that keeps it. Nothing is lost in the whole.
usage: python3 ghost_check.py        No marks were written: geometry and known quantum mechanics, checked.
"""
import numpy as np

PHI = (1 + np.sqrt(5)) / 2


def walk(keep, steps, room):
    """z: the thing. g: the places its ghosts go, used in order and reused if room runs out. Each step is a lossless blend of the two."""
    z, g, out = 1 + 0j, np.zeros(room, complex), []; s = np.sqrt(1 - keep ** 2)
    for n in range(steps): z = z * 1j; k = n % room; z, g[k] = keep * z - s * g[k], s * z + keep * g[k]; out.append((abs(z), abs(z) ** 2 + (abs(g) ** 2).sum()))
    return np.array(out)


def main():
    print("1. the golden rectangle: cut off the square, and what remains is the same shape, a quarter turn on")
    print("   share of the area left behind %.6f, kept %.6f; size of what is kept %.6f = 1/golden" % (1 / PHI, 1 - 1 / PHI, np.sqrt(1 - 1 / PHI)))
    print("2. a state that hands over a share each quarter turn, always to a fresh place")
    for nm, k in (("golden: size x 1/1.618", 1 / PHI), ("his equal split: size x 1/sqrt2", np.sqrt(.5)), ("no ghost", 1.)):
        o = walk(k, 8, 8); print("   %-32s size after each quarter turn %s  lean %.2f deg  whole kept: %s" % (nm, o[:4, 0].round(3), np.degrees(np.arctan(-np.log(k) / (np.pi / 2))), np.allclose(o[:, 1], 1)))
    for r in (4, 1000): print("3. equal split, room for %d ghosts: largest size seen again after the first round of 4 steps: %.3f" % (r, walk(np.sqrt(.5), 1000, r)[4:, 0].max()))
    R = lambda deg: np.diag(np.exp([-.5j * np.radians(deg), .5j * np.radians(deg)])); print("4. quantum spin: one full turn gives %+.0f times itself, two give %+.0f" % (R(360)[0, 0].real, R(720)[0, 0].real))


if __name__ == "__main__":
    main()
