#!/usr/bin/env python3
"""
pair_test.py -- EXPLORATORY, not part of the model. The owner (2027-01-01): "set it up and score the machine".
THE SCORE (Clauser, Horne, Shimony, Holt 1969). Two places share something prepared together, then are apart. Each is freely asked one of two questions and answers
yes or no. E = how often they agree minus how often they differ. Score = E(0,0) + E(0,1) + E(1,0) - E(1,1).  Ordinary machines: at most 2 (Bell).  Quantum: at most 2 sqrt 2.
  WHEEL   the machine as it is. Each side runs any of the 256 jobs of the wheel; the pages it looks at are two shared pages and its own question.
  SHARES  a page is split between no and yes, a worker is selected by it to write the partner page, each side then mixes its own page by an angle and settles
          by chance according to the shares.
  TURN    the same steps, but the mixing is the owner's equation:  cos(angle) whole + sin(angle) l,  where l turns no into yes and yes into MINUS no, so l l = -1.
          Settling goes by the square of the size. That last rule is taken from quantum physics; the construction does not supply it.
PREDICTIONS, committed before any run (on paper these are known results).
  WHEEL   best of all 65,536 pairs of jobs: exactly 2.
  SHARES  best over all angles: 2, not more.
  TURN    best over all angles: 2.828, never more; 400,000 played rounds within 0.02 of it; neither side can tell from its own answers what the other was asked.
Corrected after the first run: the table SIGN had no-yes as agreeing (+1). First output kept as pair_output_first.txt. Questions are numbered so that the
subtracted pair in the played rounds is (1, 0).
usage: python3 pair_test.py [picture.png]
"""
import itertools
import sys
import numpy as np
from select_test import NO, YES
from whole_machine_test import G, IN, marks

L = np.array([[0., -1.], [1., 0.]]); ONE = np.eye(2); SIGN = np.array([[1, -1], [-1, 1]])        # agree +1, differ -1


def wheel_answers():
    out = np.zeros((256, 8), int)
    for rule in range(256):
        m = marks(rule)
        for k, x in enumerate(IN):
            q = NO
            for j in range(36):
                if m[j]: q = G[0, j, x[j % 3], q]
            out[rule, k] = 1 if q == YES else -1
    return out


def best_wheel():
    A = wheel_answers(); E = np.zeros((2, 2, 256, 256)); ix = {x: k for k, x in enumerate(IN)}
    for s, t in itertools.product((0, 1), repeat=2): E[s, t] = sum(np.outer(A[:, ix[u, s, v]], A[:, ix[u, t, v]]) for u in (0, 1) for v in (0, 1)) / 4
    S = E[0, 0] + E[0, 1] + E[1, 0] - E[1, 1]; return np.abs(S).max(), int((np.abs(S) > 2).sum())


def chances(a, b, turn):
    """Chance of each pair of answers, rows: first side no/yes."""
    if turn: U = lambda t: np.cos(t) * ONE + np.sin(t) * L; split = U(np.pi / 4) @ [1, 0]; pair = np.diag(split); return (U(a) @ pair @ U(b).T) ** 2
    U = lambda t: np.cos(t) ** 2 * ONE + np.sin(t) ** 2 * np.abs(L); split = U(np.pi / 4) @ [1, 0]; pair = np.diag(split); return U(a) @ pair @ U(b).T


def best(turn, n=48):
    g = np.arange(n) * np.pi / n; E = np.array([[(chances(a, b, turn) * SIGN).sum() for b in g] for a in g])
    return max((np.abs(E[i] + E[j]).max() + np.abs(E[i] - E[j]).max()) for i in range(n) for j in range(n)), E


def main():
    print("WHEEL: best score of 65,536 pairs of jobs: %g; above 2: %d" % best_wheel()); print("SHARES: best score over angles: %.4f" % best(False)[0]); print("TURN: best score over angles: %.4f   (2 sqrt 2 = %.4f)" % (best(True)[0], 8 ** .5))
    r = np.random.default_rng(0); qa, qb = (0, np.pi / 4), (-np.pi / 8, np.pi / 8); n = 400000; s, t = r.integers(0, 2, (2, n)); S = 0; own = []
    for x, y in itertools.product((0, 1), repeat=2):
        k = int(((s == x) & (t == y)).sum()); d = r.choice(4, k, p=chances(qa[x], qb[y], True).ravel()); e = SIGN.ravel()[d].mean(); S += -e if (x, y) == (1, 0) else e
        own.append((x, y, round(float((d > 1).mean()), 3)))
    print("TURN, played 400,000 rounds: score %.3f; first side's share of yes, by (own question, other's question): %s" % (abs(S), own))


if __name__ == "__main__":
    main()
    if len(sys.argv) > 1:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        g = np.linspace(0, np.pi / 2, 200); fig, ax = plt.subplots(figsize=(9.5, 5)); f = lambda a, b, q: (chances(a, b, q) * SIGN).sum()
        sc = lambda d, q: abs(f(0, d, q) + f(2 * d, d, q) + f(2 * d, 3 * d, q) - f(0, 3 * d, q))
        ax.plot(np.degrees(g), [sc(d, False) for d in g], color="#c98a1b", lw=2.5); ax.plot(np.degrees(g), [sc(d, True) for d in g], color="#2b5c8a", lw=2.5); ax.axhline(2, color="#555", lw=1, ls="--"); ax.axhline(8 ** .5, color="#555", lw=1, ls=":")
        ax.text(89, 2.04, "most for any ordinary machine: 2", ha="right", fontsize=11); ax.text(89, 2.87, "most for quantum physics: 2 x √2", ha="right", fontsize=11); ax.text(24.5, 2.62, "with your turn", color="#2b5c8a", fontsize=12); ax.text(28, .55, "with plain shares", color="#a06c10", fontsize=12)
        ax.set_ylim(0, 3.1); ax.set_xlim(0, 90); ax.set_xlabel("angle between one question and the next (degrees)"); ax.set_ylabel("score"); ax.spines[["top", "right"]].set_visible(False); ax.set_title("How strongly two parted partners agree", fontsize=13); fig.tight_layout(); fig.savefig(sys.argv[1], dpi=130)
