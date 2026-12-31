#!/usr/bin/env python3
"""
full_ghost_check.py -- EXPLORATORY, not part of the model. The owner (2026-12-31): "The ghost can't be fainter otherwise there's no need to double. It ends."
Same rule, with and without dividing by sqrt2 at each step:
    shares:  next = (old + inversion l) / sqrt2          full:  next = old + inversion l
usage: python3 full_ghost_check.py        No marks were written: algebra, checked.
"""
import numpy as np
from triad_chain_checks import conj


def main():
    a = b = np.array([1.]); print("parts | shares: first self, whole | full: first self, whole, amount (size squared), size of every part | same state up to size")
    for n in range(1, 8):
        a = np.r_[a, conj(a)] / np.sqrt(2); b = np.r_[b, conj(b)]
        print("%5d | %.3f  %.3f | %.3f  %7.3f = sqrt2^%d  %4.0f  %s | %s" % (len(b), abs(a[0]), np.linalg.norm(a), abs(b[0]), np.linalg.norm(b), n, (b ** 2).sum(), "all 1" if np.allclose(abs(b), 1) else "not alike", np.allclose(b / np.linalg.norm(b), a)))


if __name__ == "__main__":
    main()
