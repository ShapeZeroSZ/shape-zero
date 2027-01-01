#!/usr/bin/env python3
"""
smooth_turn_test.py -- EXPLORATORY, not part of the model. Asked "Want me to test whether your smooth wheel makes four tries in a row certain?", the owner (2027-01-01):
"Yes".

THE SEARCH of crossed_machine_test.py for one thing hidden in 32 drawers: four rounds, each a try (look out, turn the page that says yes, look back) and the same for "all no".
In the plain search both turns are half a turn, 180 degrees, two quarter clicks. Long (2001, arXiv quant-ph/0106071) showed that if every turn is the same smooth turn, the
right one makes the search sure. For 32 drawers and four rounds it is 2 asin(sqrt 32 sin 10 degrees) = 158.41 degrees: from his formula, on paper, not from the machine.

PREDICTIONS, committed before any run:
  SMOOTH   in the machine, all eight turns 158.41 degrees: 100.00 for all 32 places, short of sure by less than 1e-12; every working page blank after.
           The plain search, for comparison: 99.92.
  THREE    three rounds can never be sure: the best over all turns, smooth or clicked, is 89.69, the plain search (known: Zalka, quant-ph/9711070).
  CLICKS   four rounds, each of the eight turns a whole number of clicks, every combination:
             quarter clicks (90 degrees, 65,536 combinations): guess, nothing beats the plain 99.92
             eighth clicks (45 degrees, 16,777,216 combinations): never sure, every one short by more than 1e-12 (rounding is about 1e-15);
             the best is not predicted (guess: within 1 in 10,000 of sure)
           The best combination found, run in the machine: the same number.
  EXACT    the smooth turn can never be made exactly from eighth clicks, however many: its cosine, 32 cos 20 - 31, is a root of a cubic equation with no rational root,
           and everything eighth clicks make exactly is written with sqrt 2 and i (Giles and Selinger, arXiv 1212.0506). More clicks can come as close as wanted.
usage: python3 smooth_turn_test.py
"""
import itertools
from fractions import Fraction as Fr
from multiprocessing import Pool
import numpy as np
from scipy.optimize import minimize
from crossed_machine_test import A_BACK, A_ON, ALL_NO, DRAWERS, N, W, job, only, run

B = np.arcsin(N ** -.5); S = np.array([np.sin(B), np.cos(B)]); TURN = 2 * np.arcsin(np.sqrt(N) * np.sin(np.radians(10)))      # sizes: the hidden drawer; all the rest


def rnd(a, g): return (np.eye(2) + (np.exp(1j * g) - 1) * np.outer(S, S)) @ np.diag([np.exp(1j * a), 1])    # one round: the try turns the hidden drawer by a, "all no" by g


def found(turns):
    v = S.astype(complex)
    for a, g in turns: v = rnd(a, g) @ v
    return abs(v[0]) ** 2


def turned(h, clicks):
    """mark() of crossed_machine_test.py, with the turn of the joined page set to any number of quarter clicks: a smooth turn if not a whole number."""
    ends = {1: only(*h[0:3]), 3: only(*h[2:5])}; joined = only(1, None, 1); t = (0, float(clicks)) + (0,) * 6
    return [{i: job(1, 0, m) for i, m in ends.items()}, {2: job(2, 1, joined)}, {2: job(2, 1, inner=t)}, {2: job(2, 1, joined, 1)}, {i: job(1, 0, m, 1) for i, m in ends.items()}]


def search(h, turns):
    every = lambda t: [{i: job(0, inner=t) for i in range(W)}]; p = every(A_ON)
    for a, g in turns: p += turned(h, a / (np.pi / 2)) + every(A_BACK) + turned(ALL_NO, g / (np.pi / 2)) + every(A_ON)
    return p


def machine(a): x, turns, seed = a; o = run(search(DRAWERS[x], turns), seed); return float(o["chance"][x]), bool(o["blank"] and o["done"])


def clicks(n, rounds):
    """Every combination of whole clicks, n to a full turn, for every turn: the nearest any comes to sure, and which. Half the rounds from the start, the rest back from the end."""
    ang = 2 * np.pi * np.arange(n) / n; pairs = list(itertools.product(ang, ang)); M = [rnd(a, g) for a, g in pairs]; h = rounds // 2; F, T = [S.astype(complex)], [np.array([1, 0], complex)]
    for _ in range(h): F = [m @ v for v in F for m in M]
    for _ in range(rounds - h): T = [m.conj().T @ w for w in T for m in M]
    F, T = np.array(F), np.array(T); best, at = -1.0, (0, 0)
    for i in range(0, len(T), 256):
        P = np.abs(T[i:i + 256].conj() @ F.T) ** 2; k = int(P.argmax())
        if P.flat[k] > best: best, at = float(P.flat[k]), (i + k // len(F), k % len(F))
    digits = lambda z, m: [(z // len(M) ** (m - 1 - j)) % len(M) for j in range(m)]
    return best, [pairs[c] for c in digits(at[1], h) + digits(at[0], rounds - h)[::-1]]


def smooth_best(rounds, starts=300):
    r = np.random.default_rng(rounds); return max(-minimize(lambda t: -found(list(zip(t[::2], t[1::2]))), r.uniform(0, 2 * np.pi, 2 * rounds)).fun for _ in range(starts))


def main():
    deg = lambda t: "/".join("%g" % round(np.degrees(v) % 360, 2) for v in t)
    with Pool(4) as pool:
        for nm, turns in (("plain, 180 degrees", [(np.pi, np.pi)] * 4), ("SMOOTH, %.2f degrees" % np.degrees(TURN), [(TURN, TURN)] * 4)):
            R = pool.map(machine, [(x, turns, 10 * x) for x in range(N)]); c = [r[0] for r in R]
            print("%-22s four rounds in the machine: %.6f to %.6f in a hundred, short of sure by %.1e at most; working pages blank %d of 32" % (nm, 100 * min(c), 100 * max(c), 1 - min(c), sum(r[1] for r in R)), flush=True)
        print("  after each round, drawer 20, plain: %s; smooth: %s" % ([round(100 * pool.apply(machine, ((20, [(np.pi, np.pi)] * k, 1),))[0], 2) for k in range(1, 5)], [round(100 * pool.apply(machine, ((20, [(TURN, TURN)] * k, 1),))[0], 2) for k in range(1, 5)]))
        for n, nm in ((4, "quarter"), (8, "eighth")):
            for rounds in (3, 4):
                best, turns = clicks(n, rounds); print("CLICKS %-7s %d rounds: best %.8f in a hundred, short of sure by %.2e; turns (try/all no) %s" % (nm, rounds, 100 * best, 1 - best, ", ".join(deg(t) for t in turns)), flush=True)
            R = pool.map(machine, [(x, turns, 10 * x) for x in range(N)]); c = [r[0] for r in R]
            print("       that combination in the machine: %.8f to %.8f; working pages blank %d of 32" % (100 * min(c), 100 * max(c), sum(r[1] for r in R)), flush=True)
    print("THREE  best over all smooth turns, 300 starts: %.4f; four rounds: %.10f" % (100 * smooth_best(3), 100 * smooth_best(4)))
    roots = [r for r in (Fr(s * 1, d) for s in (1, -1) for d in (1, 2, 4, 8)) if 8 * r ** 3 - 6 * r - 1 == 0]
    print("EXACT  cos(turn) %.15f, 32 cos 20 - 31 = %.15f; 8x^3 - 6x - 1 at cos 20: %.0e; its rational roots: %s" % (np.cos(TURN), 32 * np.cos(np.radians(20)) - 31, 8 * np.cos(np.radians(20)) ** 3 - 6 * np.cos(np.radians(20)) - 1, roots or "none"))


if __name__ == "__main__":
    main()
