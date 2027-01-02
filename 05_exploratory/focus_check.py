#!/usr/bin/env python3
"""
focus_check.py -- EXPLORATORY, not part of the model. The owner (2027-01-01): "Every one can change to an inversion too by focusing on what something isn't 0
rather than what it is 1, or focusing on what they are together 0,2,1 or what they are apart 1,2,0".
A three: labels i, j, k with each the difference of the other two. Switching focus: swap is and isn't on some questions, in one, two or all three members.
usage: python3 focus_check.py        No marks were written: known algebra, counted.
"""
import itertools


def main():
    n = 8; T = [(i, j, i ^ j) for i in range(n) for j in range(n)]; ok = lambda t: t[0] ^ t[1] == t[2]
    print("order does not matter: all six orders of every three still hold:", all(ok([t[p] for p in o]) for t in T for o in itertools.permutations(range(3))))
    for m in (1, 2, 3):
        R = [ok([v ^ (f if q in w else 0) for q, v in enumerate(t)]) for t in T for f in range(1, n) for w in itertools.combinations(range(3), m)]
        print("switch is / isn't in %d of the three: still a three in %d of %d" % (m, sum(R), len(R)))
    print("on any one question, the three can answer:", sorted({tuple((v >> q) & 1 for v in t) for t in T for q in range(3)}), " (1 = is)")
    print("0,2,1 read from the other end is", (0, 2, 1)[::-1])


if __name__ == "__main__":
    main()
