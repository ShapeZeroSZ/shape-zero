#!/usr/bin/env python3
"""
zero_alone_test.py -- EXPLORATORY, not part of the model. The owner (2027-01-01): "I think the 0 is enough. It causes both the order and the noise and it should
compute them both." Marks: ZERO_ALONE_PREDICTIONS.md, committed before any run.
From one 0, the owner's rule: the whole, then its inversion:  0, 01, 0110, 01101001, ...   (known: the Thue-Morse sequence.)
Read straight: order.  Read only at the square places 0, 1, 4, 9, 16, ...: proved to hold every pattern equally often (Drmota, Mauduit, Rivat 2019).
usage: python3 zero_alone_test.py
"""
import sys
import zlib
from multiprocessing import Pool
import numpy as np
import emerge_test as E

B = np.array([bin(i).count("1") & 1 for i in range(65536)], np.uint8)


def t(n): n = n.astype(np.uint64); m = np.uint64(65535); return B[n & m] ^ B[(n >> np.uint64(16)) & m] ^ B[(n >> np.uint64(32)) & m] ^ B[(n >> np.uint64(48)) & m]


class FromZero:
    """Stands in for the random numbers: 16 digits at a time, read from the sequence at the square places, from place `at` on."""
    def __init__(self, at): self.at = at
    def random(self, shape): k = int(np.prod(shape)); n = np.arange(self.at, self.at + 16 * k, dtype=np.uint64); self.at += 16 * k; return (t(n * n).reshape(k, 16) @ (.5 ** np.arange(1, 17))).reshape(shape)


def grow(i):
    real = np.random.default_rng; np.random.default_rng = lambda s: FromZero(s)
    try: return E.emerge((i * 200_000_000, 40, E.J, 5000))
    finally: np.random.default_rng = real


def main():
    w = np.zeros(1, np.uint8)
    for _ in range(20): w = np.r_[w, 1 - w]
    n = np.arange(len(w), dtype=np.uint64); sq = t(n * n); rnd = np.random.default_rng(0).integers(0, 2, len(w)).astype(np.uint8); assert np.array_equal(w, t(n))
    for nm, x in (("read straight", w), ("read at the squares", sq), ("ordinary random numbers", rnd)):
        c = np.bincount(np.convolve(x, 1 << np.arange(8))[7:len(x)], minlength=256); print("%-24s ones %.4f;  squeezes to %.1f%% of its size;  of the 256 patterns of eight, %d occur, rarest to commonest %.2f" % (nm, x.mean(), 100 * len(zlib.compress(np.packbits(x).tobytes(), 9)) / (len(x) / 8), (c > 0).sum(), c.min() / c.max()))
    with Pool(4) as p:
        for nm, R in (("noise from the 0 alone", p.map(grow, range(16), chunksize=1)), ("ordinary random numbers", p.map(E.emerge, [(500 + i, 40, E.J, 5000) for i in range(16)], chunksize=1))): R = np.array(R); ok = R[:, 1] > 0; print("structure grows, fed by %-24s: %d of 16, waiting: median %.0f" % (nm, ok.sum(), np.median(R[:, 0])))


if __name__ == "__main__":
    main()
