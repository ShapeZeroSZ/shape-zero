#!/usr/bin/env python3
"""
four_wheels_test.py -- EXPLORATORY, not part of the model. The owner (2027-01-01): "Hm, the Ezekiel symbol has four of those. And they all have opposite qualities making me
wonder if they're wheels attached to the four directions or just what four of these machines working together would look like automatically. I feel like it should only take 1
try to answer your problem."

"Your problem" was that a parted pair being one thing was still put in by hand. READING, on this side: two pages, each yes or no, have four directions: no-no, no-yes, yes-no,
yes-yes; opposite ones differ in both. Each direction carries a size and a turn: a wheel. Four wheels are 8 plain numbers, as many as the owner's third doubling has parts.
So take ONE number of 8 parts, a + b l, hold its newest key l still, and turn it only by the owner's multiplication, from the left, two keys at a time:
    partner one turns with two keys of the whole (i, j, k);     partner two with two keys of its inversion (il, jl, kl);
    both turn together with one key from each;                  l alone turns all four wheels at once.

PREDICTIONS, committed before any run (worked out on paper):
  WHEELS   the 8 parts fall into exactly four wheels of 2 parts, and l turns each of them within itself.
  MOVES    the 15 pairs of the six keys, 3 for one partner, 3 for the other and 9 joint, with l itself, are all 16 moves that two pages held as one thing can make.
  ONE      the plain number 1 is a perfectly joined pair: half on no-yes and half on yes-no, which are opposite wheels, nothing on the other two. Each partner alone is even.
           Asked the same question, whatever it is, they always answer the opposite. Score 2.8284, the most quantum physics allows.
  SPLITS   hold any of the 7 keys and share the other six between two partners in any of the 10 ways, 70 in all: the 1 is perfectly joined in 28, fully parted in 42.
           Joined exactly when one partner has a closed three (a whole) and the other its inversion.
  PARTING  how joined any number is: | |a|^2 - |b|^2 + 2 i <a, mirror of b> |. So for cos(angle) a + sin(angle) b l: with b the mirror of a they stay joined at every angle;
           with that mirror at right angles to a, joined = |cos(2 angle)|, and they part completely at the equal split.
  SHARED   the machine of two_wheels_score.py with one wheel, and one page that all workers reach and nobody can read, is this same number: that page is the held key.
  ONE TRY  something hidden in one of the four directions is found with one look, 100 in 100, inside a single number of 8 parts. The look is three quarter turns, each forward or
           back: by what is asked of partner one, by what is asked of partner two, and by whether those two differ. Parted before the look, joined after it, parted at the end.
           Settled right after the look instead: 25, a bare guess.
  STOPS    at 16 parts not all keys turn against each other any more, so this way of making partners ends with the pair.
KNOWN: six keys taken two at a time with the seventh held make the group of two pages, Spin(6) = SU(4) (e.g. Krasnov, arXiv 2209.05088). One look for one of four: Grover 1996.
usage: python3 four_wheels_test.py
"""
import itertools
import numpy as np
import two_wheels_score as tw
from triad_chain_checks import conj, mul

E = np.eye(8); ONE, TWO, Q = (1, 2, 3), (5, 6, 7), np.pi / 2; X, Y, Z = 0, 1, 2
lefts = lambda n: [np.array([mul(a, x) for x in np.eye(n)]).T for a in np.eye(n)]
L = lefts(8)


def partners(held, one, two):
    side = lambda t: np.array([-L[held] @ L[t[(m + 1) % 3]] @ L[t[(m + 2) % 3]] for m in range(3)]); return L[held], side(one), side(two)


J, S1, S2 = partners(4, ONE, TWO)
SIGN = np.round([[np.trace((J @ S1[m] @ S2[n]).T @ L[ONE[m]] @ L[TWO[n]]) / 8 for n in range(3)] for m in range(3)])
only = lambda p, q: (np.eye(8) + p * S1[Z]) @ (np.eye(8) + q * S2[Z]) / 4; WHEELS = {(p, q): only(p, q) for p in (1, -1) for q in (1, -1)}      # 1 is no, -1 is yes
START = WHEELS[1, 1] @ E[1]; START /= np.linalg.norm(START)
BASE = {(1, 1): START, (-1, 1): S1[X] @ START, (1, -1): S2[X] @ START, (-1, -1): S1[X] @ S2[X] @ START}
amount = lambda x, w: float(x @ WHEELS[w] @ x)
joined = lambda x, S=S1: float(np.sqrt(max(0, 1 - sum((x @ s @ x) ** 2 for s in S))))


def keys(x, a, b, angle):
    """A turn, by the owner's multiplication only: two unit numbers, each from the left."""
    return mul(E[a], mul(-np.cos(angle / 2) * E[a] + np.sin(angle / 2) * E[b], x))


def turn(x, who, axis, angle): t = ONE if who == 1 else TWO; return keys(x, t[(axis + 1) % 3], t[(axis + 2) % 3], angle)
def both(x, m, n, angle): return keys(x, ONE[m], TWO[n], SIGN[m, n] * angle)
def select(x, p):
    x = both(x, *((Z, X) if p == 1 else (X, Z)), -Q); x = turn(turn(x, p, Z, Q), 3 - p, X, Q); return mul(np.cos(Q / 2) * E[0] - np.sin(Q / 2) * E[4], x)
def spread(x, way=1): return turn(turn(x, 1, Y, way * Q), 2, Y, way * Q)
def look(x, u, v): return both(turn(turn(x, 1, Z, u * Q), 2, Z, v * Q), Z, Z, u * v * Q)
def finish(x): return spread(look(spread(x, -1), 1, 1))
def hands(x): return {w: complex(b @ x, -(J @ b) @ x) for w, b in BASE.items()}


def main():
    r = np.random.default_rng(0); unit = lambda n: (lambda v: v / np.linalg.norm(v))(r.normal(size=n)); far = lambda a, b: float(np.abs(a - b).max())
    print("WHEELS: parts in each: %s; l keeps each to itself: %s" % ([round(float(np.trace(P))) for P in WHEELS.values()], all(far(J @ P, P @ J) < 1e-12 for P in WHEELS.values())))
    six = ONE + TWO; G = [L[a] @ L[b] for a, b in itertools.combinations(six, 2)]; B = [np.outer(E[a], E[b]) - np.outer(E[b], E[a]) for a, b in itertools.combinations(range(8), 2)]
    free = 28 - np.linalg.matrix_rank(np.array([(b @ J - J @ b).ravel() for b in B])); print("MOVES: pairs of keys %d, all keeping l: %s; with l itself %d independent; turnings that keep l %d; the partners' own turns never disturb each other: %s" % (len(G), all(far(g @ J, J @ g) < 1e-12 for g in G), np.linalg.matrix_rank(np.array([m.ravel() for m in G + [J]])), free, all(far(a @ b, b @ a) < 1e-12 for a in S1 for b in S2)))
    x = E[0]; at = lambda S, n: np.einsum("m,mab->ab", n, S); D = [unit(3) for _ in range(1000)]
    print("ONE: the number 1 on no-no, no-yes, yes-no, yes-yes: %s; each partner alone, farthest from even: %.0e; same question, opposite answers: %d of 1,000" % ([round(amount(x, w), 4) for w in ((1, 1), (1, -1), (-1, 1), (-1, -1))], max(abs(x @ at(S, n) @ x) for S in (S1, S2) for n in D), sum(abs(x @ at(S1, n) @ at(S2, n) @ x + 1) < 1e-9 for n in D)))
    z, h = np.eye(3)[Z], np.eye(3)[X]; ask = lambda m, n: x @ at(S1, m) @ at(S2, n) @ x; a, b = -(z + h) / 2 ** .5, -(z - h) / 2 ** .5; print("     score %.4f" % (ask(z, a) + ask(z, b) + ask(h, a) - ask(h, b)))
    closed = lambda t: abs(mul(E[t[0]], E[t[1]])[t[2]]) > .5; C = [(joined(x, partners(c, t, o)[1]), closed(t) or closed(o)) for c in range(1, 8) for rest in [[k for k in range(1, 8) if k != c]] for t in itertools.combinations(rest, 3) for o in [tuple(k for k in rest if k not in t)] if t[0] == rest[0]]
    print("SPLITS: %d; the 1 joined %d, parted %d; joined exactly when one three is closed: %s" % (len(C), sum(c > .999999 for c, _ in C), sum(c < 1e-6 for c, _ in C), all((c > .5) == k for c, k in C)))
    ok = same = part = 0
    for _ in range(1000):
        v = unit(8); p, q = v[:4], v[4:]; ok += abs(abs(complex(p @ p - q @ q, 2 * p @ conj(q))) - joined(v)) < 1e-6 and abs(joined(v) - joined(v, S2)) < 1e-6
        t = r.uniform(0, np.pi); p = unit(4); m = unit(4); m -= (m @ p) * p; m /= np.linalg.norm(m); same += joined(np.concatenate([np.cos(t) * p, np.sin(t) * conj(p)])) > 1 - 1e-6; part += abs(joined(np.concatenate([np.cos(t) * p, np.sin(t) * conj(m)])) - abs(np.cos(2 * t))) < 1e-6
    print("PARTING: the rule for any number %d of 1,000; mirror as inversion stays joined %d; at right angles |cos(2 angle)| %d" % (ok, same, part))
    def number(s): return sum(s[i, k, 0] * BASE[1 - 2 * i, 1 - 2 * k] - s[i, k, 1] * J @ BASE[1 - 2 * i, 1 - 2 * k] for i in (0, 1) for k in (0, 1))
    good = 0
    for _ in range(1000):
        s = unit(8).reshape(2, 2, 2); v = number(s)
        for _ in range(8):
            p, t = int(r.integers(2)), r.uniform(-7, 7); k = r.integers(3)
            if k == 2: s, v = tw.select(s, p, 1 - p), select(v, p + 1)
            else: s, v = tw.turn(s, p, "AB"[k], t, True), turn(v, p + 1, (Y, Z)[k], t)
        good += far(number(s), v) < 1e-9
    print("SHARED: two pages with one wheel and the unreadable page = one number of 8 parts, eight random steps each: %d of 1,000" % good)
    print("no-no is the number", " ".join("%+.4f %s" % (c, n) for c, n in zip(START, "1 i j k l il jl kl".split()) if abs(c) > 1e-9))
    for w in WHEELS:
        o = spread(START); k = look(o, *w); f = finish(k); early = sum(amount(k, e) * amount(finish(WHEELS[e] @ k / np.sqrt(amount(k, e))), w) for e in WHEELS)
        print("ONE TRY, hidden in %-3s-%-3s: found %.2f in a hundred; joined before, after the look, at the end: %.4f %.4f %.4f; settled right after the look: %.2f" % (("no", "yes")[w[0] < 0], ("no", "yes")[w[1] < 0], 100 * amount(f, w), joined(o), joined(k), joined(f), 100 * early))
    for n in (4, 8, 16): M = lefts(n)[1:]; print("STOPS: at %2d parts, pairs of keys that turn against each other everywhere: %d of %d" % (n, sum(far(a @ b, -b @ a) < 1e-12 for a, b in itertools.combinations(M, 2)), len(M) * (len(M) - 1) // 2))


if __name__ == "__main__":
    main()
