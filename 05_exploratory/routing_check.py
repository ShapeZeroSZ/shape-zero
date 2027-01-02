#!/usr/bin/env python3
"""
routing_check.py -- EXPLORATORY, not part of the model. The owner (2027-01-01): "I think it would decide where to send it if that makes sense, imagine it to be a
human mind".
An arrangement p of 0,1,2 read as a junction of three roads: what comes in by road r leaves by road p[r].
  1  routing alone: a signal sets a junction to 0,1,2 (straight on) or 0,2,1 (swap the last two). What can be computed by that and nothing else?
  2  a web of junctions and one travelling signal, itself an arrangement. At each junction: it is sent by the junction's state, is turned by it, and leaves the
     junction changed:   out = h(r),  g' = h g h^-1,  h' = g' h.       (this side's rule, chosen so that nothing is lost)
Known: routing by a control is the Fredkin gate. These are checks, not a blind test.
usage: python3 routing_check.py [picture.png]
"""
import itertools
import sys
import numpy as np

P = list(itertools.permutations(range(3))); ix = {p: i for i, p in enumerate(P)}
mul = lambda p, q: tuple(p[q[i]] for i in range(3)); inv = lambda p: tuple(p.index(i) for i in range(3))


def send(ctrl, x, y):
    """Junction set by ctrl; the plain 'isn't' on road 0, x on road 1, y on road 2. What leaves by roads 1 and 2."""
    p = (0, 2, 1) if ctrl else (0, 1, 2); out = [0, 0, 0]
    for r, v in enumerate((0, x, y)): out[p[r]] = v
    return out[1], out[2]


def reach():
    I = list(itertools.product((0, 1), repeat=3)); S = {tuple(r[q] for r in I) for q in range(3)} | {(0,) * 8, (1,) * 8}; new = set(S)
    while new:
        add = set()
        for c, x, y in itertools.product(S, repeat=3):
            if c in new or x in new or y in new: add.add(tuple(send(a, b, d)[0] for a, b, d in zip(c, x, y)))
        new = add - S; S |= new
        if len(S) == 256: break
    return len(S)


def web(n, rng):
    ends = [(v, r) for v in range(n) for r in range(3)]; rng.shuffle(ends); L = {}
    for a, b in zip(ends[::2], ends[1::2]): a, b = tuple(a), tuple(b); L[a] = b; L[b] = a
    return L


def walk(L, H, at, g, steps, back=False):
    H = dict(H); path = []
    for _ in range(steps):
        if not back: v, r = at; h = H[v]; g = mul(mul(h, g), inv(h)); H[v] = mul(g, h); at = L[v, h[r]]; path.append((v, h[r]))
        else: v, q = L[at]; h = mul(inv(g), H[v]); g = mul(mul(inv(h), g), h); H[v] = h; at = (v, h.index(q))
    return H, at, g, path


def main():
    print("1. by routing alone, rules of three questions that can be built: %d of 256" % reach())
    rng = np.random.default_rng(0); same = back = hist = 0; used = set(); M = 40
    for _ in range(M):
        n = 40; L = web(n, rng); H0 = {v: P[rng.integers(6)] for v in range(n)}; s, g = (int(rng.integers(n)), int(rng.integers(3))), P[rng.integers(1, 6)]
        H, at, k, path = walk(L, H0, s, g, 2000); used |= set(H.values()); Z, a0, g0, _ = walk(L, H, at, k, 2000, True); back += (Z, a0, g0) == (H0, s, g)
        again = walk(L, H, s, g, 50)[3]; same += again == path[:50]
        g2 = P[1 + (ix[g] % 5)]; Ha = walk(L, H0, s, g, 300)[0]; Hb = walk(L, H0, s, g2, 300)[0]; hist += walk(L, Ha, s, g, 50)[3] != walk(L, Hb, s, g, 50)[3]
    print("2. %d webs of 40 junctions, 2000 steps each: states used %d of 6" % (M, len(used))); print("   can be run backward to the start exactly: %d of %d" % (back, M)); print("   the same signal sent in again takes the same road: %d of %d" % (same, M)); print("   two different pasts, then the same signal: it goes a different way: %d of %d" % (hist, M))


def picture(fn):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    col = ["#222222", "#2b5c8a", "#c98a1b"]; fig, ax = plt.subplots(1, 6, figsize=(14, 3.2)); t = np.linspace(0, 1, 60); e = 3 * t ** 2 - 2 * t ** 3
    for a, p in zip(ax, P):
        for r in range(3): a.plot(t, -(r + (p[r] - r) * e), color=col[r], lw=6, solid_capstyle="round"); a.text(-.1, -r, r, ha="right", va="center", fontsize=14, color=col[r]); a.text(1.1, -r, r, va="center", fontsize=14, color="gray")
        a.set_title(",".join(map(str, p)), fontsize=15); a.axis("off"); a.set_xlim(-.3, 1.3); a.set_ylim(-2.4, .4)
    fig.suptitle("The six arrangements as six ways to send things on", fontsize=14); fig.tight_layout(); fig.savefig(fn, dpi=115)


if __name__ == "__main__":
    main()
    if len(sys.argv) > 1: picture(sys.argv[1])
