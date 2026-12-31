#!/usr/bin/env python3
"""
driven_cross_check.py -- EXPLORATORY, not part of the model. The owner (2026-12-31): "it looked like the cross is being driven into the ground by it. That
would be a narrow straight downward force". Same assumed flow as spiral_physics_check.py (an ordinary fluid on a flat page, two held inward whirls).
usage: python3 driven_cross_check.py        No marks were written: measurements.
"""
import numpy as np
from spiral_check import EYE, G
from spiral_physics_check import flow


def main():
    x = np.linspace(0, 6, 600001); w = -EYE[0]; print("eyes %.3f to each side of the upright" % w)
    print("height   speed down on the upright   how far out it falls to half   a thing slightly off the upright is carried")
    for n, y in (("head", .6136), ("bar", 0.), ("", -.6), ("", -.9), ("between the eyes", EYE[1]), ("", -1.5), ("foot", -1.9365), ("", -2.2)):
        U, V = flow(x, 0 * x + y); half = x[np.argmax(-V < -V[0] / 2)]; k = (flow(np.array([1e-5]), np.array([y]))[0] / 1e-5)[0]
        print("%7.3f %12.3f %30.3f        %s (%.2f)   %s" % (y, -V[0], half, "back toward it" if k < 0 else "away from it", abs(k), n))
    k = np.array([flow(np.full(1, 1e-5), np.array([q]))[0][0] for q in np.linspace(-1.9365, .866, 4001)]); q = np.linspace(-1.9365, .866, 4001); z = q[np.flatnonzero(np.diff(np.sign(k)))]
    print("gathering turns to spreading at height", z.round(3)); g = EYE[1] + EYE[0] / G
    print("the run meets its floor at %.3f, %.3f below the foot: speed there %.1e; just beside it things go sideways, outward: %s" % (g, -1.9365 - g, abs(flow(np.zeros(1), np.array([g]))[1][0]), flow(np.array([.05]), np.array([g]))[0][0] > 0))


if __name__ == "__main__":
    main()
