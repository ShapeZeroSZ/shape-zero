#!/usr/bin/env python3
"""
twelve_test.py -- EXPLORATORY, not part of the model. The owner (2027-01-01): "I'd say 3 workers, one for each of the 12 points and each carrying the information of
their point of origin". Question: does the starting figure show up again at larger sizes without being put there?
START  the 12 points of two interlocked triangles (6 tips, 6 crossings) on a triangular grid; the middle is empty.
RULE   at each step three workers leave every filled place, one in each of three directions 120 degrees apart, carrying what is there. What arrives at a place is combined.
  OWN    each point has its own mark; the same mark arriving twice cancels (a thing met again is undone).
  SIX    tips carry the six arrangements (one triangle the even ones, the other the odd), a crossing the swap between its two tips; combining is one after another, in a fixed order.
The three directions, and how marks combine, are this side's choices.
ON PAPER FIRST (known: counting odd and even): for OWN, after 2^k steps, 2^k >= 8, there are exactly three whole copies of the figure; after m * 2^k steps, 3^(ones in m written in twos).
PREDICTIONS, committed before any run.
  OWN      steps 8, 16, 32, 64, 128: three copies, every point's own mark right, nothing else. Steps 16, 48, 112: 3, 9, 27 whole figures.
  SIX      which triangle a place belongs to (even/odd) is copied just as exactly; the arrangement itself is not.
  CONTROL  12 points thrown down at random are copied just as well. So it is the rule and not the 12 that does it.
usage: python3 twelve_test.py [picture.png]
"""
import sys
import numpy as np
from workers_write_test import arrangements

CROSS = [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)]; TIPS = [(1, 1), (-1, 2), (-2, 1), (-1, -1), (1, -2), (2, -1)]; WAYS = [(1, 0), (-1, 1), (0, -1)]; C = 140
P, M, I = arrangements(3, False); ODD = np.array([0, 1, 1, 0, 0, 1])


def grow(start, steps, join):
    g = np.zeros((2 * C + 1, 2 * C + 1), int)
    for (x, y), v in start.items(): g[x + C, y + C] = v
    out = {0: g}
    for t in range(1, steps + 1): a, b, c = (np.roll(g, w, (0, 1)) for w in WAYS); g = join(join(a, b), c); out[t] = g
    return out


def copies(start, t, parts):
    """The figure set down whole at each of the places that `parts` gives, t apart."""
    g = np.zeros((2 * C + 1, 2 * C + 1), int)
    for (x, y), v in start.items():
        for i, j in parts: g[x + i * t + C, y + j * t + C] = v
    return g


def centres(m):
    s = {(0, 0)}
    for _ in range(m):
        n = {}
        for x, y in s:
            for i, j in WAYS: n[x + i, y + j] = n.get((x + i, y + j), 0) ^ 1
        s = {q for q, v in n.items() if v}
    return s


def main():
    xor = np.bitwise_xor; own = {q: 1 << i for i, q in enumerate(CROSS + TIPS)}; G = grow(own, 128, xor)
    print("OWN: three whole copies and nothing else, steps 8 16 32 64 128:", [bool(np.array_equal(G[t], copies(own, t, WAYS))) for t in (8, 16, 32, 64, 128)], "; steps 2 4:", [bool(np.array_equal(G[t], copies(own, t, WAYS))) for t in (2, 4)])
    print("     whole figures at steps 16 48 112:", [(len(centres(m)), bool(np.array_equal(G[16 * m], copies(own, 16, centres(m))))) for m in (1, 3, 7)])
    ev = [i for i in range(6) if not ODD[i]]; od = [i for i in range(6) if ODD[i]]; six = {q: (ev if i % 2 == 0 else od)[i // 2] for i, q in enumerate(TIPS)}
    for q in CROSS:
        near = [t for t in TIPS if (t[0] - q[0], t[1] - q[1]) in CROSS]; six[q] = int(M[I[six[near[0]]], six[near[1]]])
    S = grow(six, 128, lambda a, b: M[a, b]); odd = {q: int(ODD[v]) for q, v in six.items()}
    for t in (8, 16, 32, 64, 128): want = copies(six, t, WAYS); at = copies({q: 1 for q in six}, t, WAYS) > 0; print("SIX, step %3d: even/odd copied exactly %s; arrangement right at %d of 36 places; other places filled: %d" % (t, np.array_equal(ODD[S[t]], copies(odd, t, WAYS)), (S[t] == want)[at].sum(), (S[t][~at] > 0).sum()))
    r = np.random.default_rng(0); ok = []
    for _ in range(20): p = r.choice(25, 12, replace=False); f = {(int(v) // 5 - 2, int(v) % 5 - 2): 1 << i for i, v in enumerate(p)}; ok.append(all(np.array_equal(x, copies(f, t, WAYS)) for t, x in grow(f, 64, xor).items() if t in (8, 16, 32, 64)))
    print("CONTROL: random figures of 12 copied exactly: %d of 20" % sum(ok)); return G, S


if __name__ == "__main__":
    G, S = main()
    if len(sys.argv) > 1:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 4, figsize=(15, 5)); hue = plt.cm.hsv(np.linspace(0, .93, 12)) * [.85, .85, .85, 1]
        for a, t, n in zip(ax, (0, 16, 48, 112), (1, 3, 9, 27)):
            x, y = np.nonzero(G[t]); k = np.log2(G[t][x, y]).round().astype(int); X = x - C + (y - C) / 2; Y = (y - C) * 3 ** .5 / 2
            a.scatter(X, Y, c=hue[k], s={0: 170, 16: 26, 48: 10, 112: 5}[t], lw=0); a.set_aspect("equal"); a.axis("off"); a.margins(.06); a.set_title("start" if t == 0 else "after %d steps: %d" % (t, n), fontsize=13)
        fig.suptitle("Twelve points, three workers from each. Colour: the point each one came from.", fontsize=14); fig.tight_layout(rect=(0, 0, 1, .96)); fig.savefig(sys.argv[1], dpi=130)
