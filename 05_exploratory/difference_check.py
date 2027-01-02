#!/usr/bin/env python3
"""
difference_check.py -- EXPLORATORY, not part of the model. The owner (2026-12-31): "what is, what isn't, and the difference between them".
Each doubling asks one more is / isn't question, so every key gets a label of answers (1 = is, 0 = isn't). Is the product of two keys the key
labelled by where the two differ?        usage: python3 difference_check.py        No marks were written: known algebra, checked.
"""
import numpy as np
from triad_chain_checks import table


def main():
    print("questions  parts  products that land on the key of the difference   sets of three, each the difference of the other two")
    for q in (1, 2, 3, 4, 5):
        n = 2 ** q; T = table(n); hit = sum(int(np.flatnonzero(T[i, j]).tolist() == [i ^ j]) for i in range(n) for j in range(n))
        print("%6d %8d   %d of %d %47d" % (q, n, hit, n * n, sum(1 for i in range(1, n) for j in range(i + 1, n) if (i ^ j) > j)))
    f = lambda i: format(i, "03b"); print("the seven at 8 parts:", ", ".join("%s %s %s" % (f(i), f(j), f(i ^ j)) for i in range(1, 8) for j in range(i + 1, 8) if (i ^ j) > j))
    print("one question alone: is = 1, isn't = 0, difference = %d (is, again); is against itself: %d (isn't)" % (1 ^ 0, 1 ^ 1))


if __name__ == "__main__":
    main()
