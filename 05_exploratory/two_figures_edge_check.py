#!/usr/bin/env python3
"""
two_figures_edge_check.py -- EXPLORATORY. Added AFTER two_figures_test.py had run (post hoc): at 14 and 16 apart in 3 directions the late movement
changed sign. Suspect: the things spread until they reach the edge of the box and come back in on the other side, which drags the measured
middle inward. Check: one thing ALONE, at the same off-centre place. If it "moves" too, the late numbers there are the edge, not the other thing.
usage: python3 two_figures_edge_check.py
"""
from multiprocessing import Pool
import numpy as np
import two_figures_test as T


def one(a):
    dim, sep, k, alone = a
    return T.run(dim, sep, 1., k, alone=alone)


def main():
    J = [(3, d, k, al) for k in (0., T.KSTAR) for d in (6, 10, 12, 14, 16) for al in (True, False)]
    with Pool(4) as p: R = dict(zip(J, p.map(one, J, chunksize=1)))
    print("3 directions. movement at six equal times: alone at that place / with the other, less alone")
    for k in (0., T.KSTAR):
        print("  held turn off" if k == 0 else "  held turn kappa*")
        for d in (6, 10, 12, 14, 16):
            a, b = R[3, d, k, True], R[3, d, k, False]; print("    %2d apart: alone %s\n              net   %s" % (d, " ".join("%+.1e" % x for x in a), " ".join("%+.1e" % x for x in b - a)))


if __name__ == "__main__":
    main()
