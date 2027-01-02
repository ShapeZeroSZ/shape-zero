#!/usr/bin/env python3
"""
stretch_ceiling_check.py -- part of the base, not yet joined to the model. J2 of JOINING.md: the sqrt 2 for each doubling is the model's D16 stretch.
Asked "Want me to watch pull request #1 ... and go on to J2 (your sqrt 2 against the model's 16-part stretch)?", the owner (2027-01-02): "Yes please".

THE CLAIM (JOINING.md, J2). The owner predicted a stretch of sqrt 2 for each doubling past 8 parts, proved in ROOT_TWO_PROOF.md (known: Biss, Christensen,
Dugger and Isaksen 2009). That sqrt 2 is the ceiling of the model's D16 distortion: sigma_max of left multiplication L_a, sampled 1.128 to 1.411
(03_current/C1S2.md section 5b; 03_current/LADDER_TWO.md section 4). By J1 (same_tower_check.py) the model's D16 is the construction's, as written.
THE MODEL'S OWN PARTS, read and not changed (04_scripts/session/d16_spectrum_v2.py): the structure constants cd(k); L_a as its Lmat builds it; the four
invariants of invs, u = (Re a, Re q, |p|^2, p.q) with a = (p, q); the sampler of sample(), replayed point by point with seed 3, as the script's main() uses.
THE MODEL'S CLAIM ON THE SPLIT (LADDER_TWO.md section 6a, INPUT_LEDGER.md section 5; LADDER_TWO.md says no script in the repository produces those numbers):
L_a^T L_a is exactly the identity on the invariant gradient span, eigenvalues (1, 1, 1, 1), 4.4e-16 at every sampled point, while ranging 0.086 to 1.914
on the eleven orbit directions. Here the orbit directions are those at right angles to the four gradients and to a itself.
THE PROOF'S ELEMENTS: ROOT_TWO_PROOF.md Part 2, by the recipe of root_two_proof.py. At 16 parts x = A/|A| with partner C'/|C'|, and D/|D| with B/|B|.
THE CLIMB: |x y| raised by turns from a random start, x and y of size 1: y the best for x, then x the best for y, until it stops rising.

WORKED OUT ON PAPER HERE (2027-01-02), before any run. Write a = (p, q) and y = (c, d), p, q, c, d octonions, |a| = 1. Since octonions compose, the rule
gives |a y|^2 = |y|^2 + 2 B(c, d) with B(c, d) = <d p, q c*> - <p c, d* q>. B changes sign with d, so the 16 eigenvalues of L_a^T L_a pair as lambda and
2 - lambda. When Im p and Im q are not parallel, p and q lie in a four-part subalgebra H' spanned by 1, p, q and pq, and a lies in the eight-part
subalgebra H' + H'l. Writing the octonions as H' + H'm (m of size 1, at right angles to H'): B is 0 when c or d lies in H', and for c = c'm, d = d'm it
is <d', c'(pq - qp)>. So, with t = |Im p x Im q| = |pq - qp| / 2:
  - the eigenvalues of L_a^T L_a are 1 - 2t four times, 1 eight times (on H' + H'l) and 1 + 2t four times: sigma_max^2 = 1 + 2t, sigma_min^2 = 1 - 2t;
  - |det L_a| = (1 - 4t^2)^2, and in the model's invariants t^2 = (u3 - u1^2)(1 - u3 - u2^2) - (u4 - u1 u2)^2;
  - t is at most 1/2, and reaches it only at u = (0, 0, 1/2, 0): no plain parts, |p| = |q|, Im p at right angles to Im q. That is the proof's equal
    split, and the point LADDER_TWO.md section 5 calls the zero-divisor point.
Known: the [4, 8, 4] pattern (Biss, Christensen, Dugger and Isaksen 2009) and a closed form for det L_a (Koebisu, arXiv 2512.13002), as LADDER_TWO.md
section 7 records them; not compared here. The formula for t is this side's working and may well be in those papers.

PREDICTIONS, committed before any run. Most follow from the working above; the one guess is marked.
  P1  THE PROOF'S ELEMENTS, in the model's D16: sigma_max(L_x) = sqrt 2 to 1e-12 for both, and |x y| = sqrt 2 with their partners. Their invariants are
      (0, 0, 1/2, 0).
  P2  THE CLIMB, 300 random starts at 16 parts: none ends above sqrt 2 + 1e-12 (the proof). Every start ends at sqrt 2, to 1e-9: the formula for t leaves
      no lower top for the climb to stop on.
  P3  THE FORMULA, at the model's 12,000 points, each to 1e-12: the 16 eigenvalues of L_a^T L_a are 1 - 2t (four), 1 (eight) and 1 + 2t (four), with t from
      the model's invariants; L_a^T L_a v = v for each of (1,0), (p,0), (q,0), (pq,0), (0,1), (0,p), (0,q), (0,pq); and |det L_a| = (1 - 4t^2)^2.
  P4  THE MODEL'S 12,000 POINTS: |det L_a| from 0.0000 to 0.9344, as d16_spectrum_v2.py prints it, and every sigma_max below sqrt 2. By the formula that range
      fixes the extremes: smallest sigma_max 1.0875 and largest sigma_min 0.904; largest sigma_max above 1.4129 and smallest sigma_min below 0.06. So the
      recorded ranges (sigma_min 0.102-0.853, sigma_max 1.128-1.411; LADDER_TWO.md section 4, no script) are passed at both ends.
  P5  THE SPLIT, at the 12,000 points and at the proof's elements, each to 1e-12:
      - the model's claim: on the span of the four gradients L_a^T L_a has eigenvalues 1, 1, 1, 1;
      - stronger, by the formula: each gradient, and a itself, is carried with no stretch (L_a^T L_a v = v), since all five lie in H' + H'l. Of the eleven
        orbit directions, three are unstretched too, four carry 1 - 2t and four 1 + 2t. Over the 12,000 points the range on the orbit directions passes
        the recorded 0.086-1.914 at both ends (by P4: below 0.0036 and above 1.9964);
      - at the proof's elements the four sqrt 2 directions lie wholly in the orbit directions, and the y with x y = 0 fill four dimensions (1 - 2t = 0, four
        times: the zero divisors, known from Moreno 1998).
  CONTROLS
      8 parts (the model's octonions, cd(3)): every start ends at 1, to 1e-12. Composition: no stretch, and the climb finds none.
      32 parts (cd(5), the same code one doubling further): the proof's elements give 2 = sqrt 2 squared, to 1e-12. Guess: the best of 300 starts reaches
      2, to 1e-9. The pairing fails there, since the halves no longer compose: at 200 random points the largest |lambda + lambda' - 2| is above 0.01.
      Four random directions in place of the four gradients: stretched, the largest departure from 1 over the 12,000 points above 0.1.
      The formula with the angle left out (t = |Im p| |Im q|): off by more than 0.01 somewhere among the 12,000 points.
  A MISS: a stretch above sqrt 2 anywhere at 16 parts, the proof's elements short of it, a gradient stretched, or any prediction or guess above not met.
usage: python3 stretch_ceiling_check.py        (about 2 seconds)
"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "04_scripts" / "session"))
import d16_spectrum_v2 as d16                         # noqa: E402  the model's D16 spectrum
from triad_chain_checks import mul                    # noqa: E402  the construction, for the proof's start at 8 parts

R2 = np.sqrt(2.0)
E8 = d16.cd(3)


def lmat(E, a): return np.einsum("ijk,...i->...kj", E, a)             # L_a, column j = a e_j, as d16_spectrum_v2.Lmat builds it
def rmat(E, y): return np.einsum("ijk,j->ki", E, y)                   # R_y, column i = e_i y
def omul(x, y): return np.einsum("ijk,...i,...j->...k", E8, x, y)     # the model's octonion product
def tr(X): return np.swapaxes(X, -1, -2)


def proof(k):
    """ROOT_TWO_PROOF.md Part 2, the recipe of root_two_proof.py: a, b, c, d at 2^k parts with a c = d b and d a = c b, each pair stretched fully."""
    e = np.eye(8); a, c, b = e[1], e[2], e[4]; d = -mul(mul(a, c), b)
    for _ in range(k - 3): a, b, c, d = np.r_[a, b], np.r_[b, -a], np.r_[c, d], np.r_[d, -c]
    u = lambda v: v / np.linalg.norm(v)
    return [(u(a), u(c)), (u(d), u(b))]


def climb(E, rng, starts, most=5000):
    """|x y| raised by turns from random starts. Returns where each start ended, the most steps taken, and how many starts the cap stopped."""
    n = len(E); ends, steps, capped = [], 0, 0
    for _ in range(starts):
        x = rng.normal(size=n); x /= np.linalg.norm(x); last = -1.0
        for t in range(most):
            y = np.linalg.svd(lmat(E, x))[2][0]                          # the best y for this x
            _, s, vt = np.linalg.svd(rmat(E, y)); x = vt[0]              # the best x for this y; s[0] = |x y|
            if s[0] - last < 1e-16: break
            last = s[0]
        else:
            capped += 1
        ends.append(s[0]); steps = max(steps, t + 1)
    return np.array(ends), steps, capped


def model_points(n=12000, seed=3):
    """d16_spectrum_v2.sample(n, seed), replayed: one normal(16) draw per point, made size 1."""
    rng = np.random.default_rng(seed); A = []
    for _ in range(n):
        a = rng.normal(size=16); A.append(a / np.linalg.norm(a))
    return np.array(A)


def invariants(a):
    """d16_spectrum_v2.invs for many points at once: Re a, Re q, |p|^2, p.q."""
    p, q = a[..., :8], a[..., 8:]
    return a[..., 0], a[..., 8], (p * p).sum(-1), (p * q).sum(-1)


def tee(a, angle=True):
    """t = |Im p x Im q| from the model's invariants: t^2 = (u3 - u1^2)(1 - u3 - u2^2) - (u4 - u1 u2)^2. angle=False leaves out the last term (a control)."""
    u1, u2, u3, u4 = invariants(a)
    return np.sqrt(np.clip((u3 - u1 ** 2) * (1 - u3 - u2 ** 2) - angle * (u4 - u1 * u2) ** 2, 0, None))


def shape(t, ones=8):
    """The predicted eigenvalues, lowest first: 1 - 2t four times, 1 `ones` times, 1 + 2t four times."""
    t = np.asarray(t)[..., None]
    return np.concatenate([np.repeat(1 - 2 * t, 4, -1), np.ones(t.shape[:-1] + (ones,)), np.repeat(1 + 2 * t, 4, -1)], -1)


def eight(a):
    """(1,0), (p,0), (q,0), (pq,0), (0,1), (0,p), (0,q), (0,pq) as columns of size 1: the eight-part subalgebra H' + H'l through a."""
    p, q = a[..., :8], a[..., 8:]; z = np.zeros_like(p); one = z.copy(); one[..., 0] = 1
    parts = [one, p, q, omul(p, q)]
    V = np.stack([np.concatenate([v, z], -1) for v in parts] + [np.concatenate([z, v], -1) for v in parts], -1)
    return V / np.linalg.norm(V, axis=-2, keepdims=True)


def gradients(a):
    """The gradients of d16_spectrum_v2.invs at a, as columns: of Re a, Re q, |p|^2 and p.q."""
    p, q = a[..., :8], a[..., 8:]; z = np.zeros_like(p); one = z.copy(); one[..., 0] = 1
    return np.stack([np.concatenate([one, z], -1), np.concatenate([z, one], -1), np.concatenate([2 * p, z], -1), np.concatenate([q, p], -1)], -1)


def split(LtL, a):
    """The gradient block's eigenvalues, the largest |L^T L v - v| over the gradients and a, the orbit block's eigenvalues, and the basis used."""
    G = gradients(a); Qg = np.linalg.qr(G)[0]; Q = np.linalg.qr(np.concatenate([G, a[..., None]], -1), mode="complete")[0]
    V = np.concatenate([G / np.linalg.norm(G, axis=-2, keepdims=True), a[..., None]], -1); O = Q[..., 5:]
    return np.linalg.eigvalsh(tr(Qg) @ LtL @ Qg), np.abs(LtL @ V - V).max(axis=(-2, -1)), np.linalg.eigvalsh(tr(O) @ LtL @ O), Q


def main():
    E16, E32 = d16.E16, d16.cd(5); rng = np.random.default_rng(2027)
    a0 = rng.normal(size=16); a0 /= np.linalg.norm(a0)
    assert np.abs(lmat(E16, a0) - d16.Lmat(a0)).max() < 1e-14 and np.allclose(invariants(a0), d16.invs(a0), rtol=0, atol=1e-15)
    name = lambda v: "".join("%se%d" % ("+" if v[i] > 0 else "-", i) for i in np.flatnonzero(np.abs(v) > 1e-12))

    P = proof(4)
    for x, y in P:
        s = np.linalg.svd(lmat(E16, x), compute_uv=False)
        print("PROOF'S ELEMENT  x = (%s)/sqrt 2, partner (%s)/sqrt 2: sigma_max - sqrt 2 = %.1e, |x y| - sqrt 2 = %.1e; invariants (%s); smallest sigma %.1e, "
              "directions y with x y = 0: %d" % (name(x), name(y), s[0] - R2, np.linalg.norm(lmat(E16, x) @ y) - R2,
                                                ", ".join("%.4f" % abs(v) for v in d16.invs(x)), s[-1], (s < 1e-12).sum()))

    ends, steps, capped = climb(E16, rng, 300)
    print("CLIMB, 16 parts, 300 starts: ends %.15f .. %.15f (sqrt 2 = %.15f); above sqrt 2 + 1e-12: %d; at sqrt 2 to 1e-9: %d of 300; steps at most %d, "
          "stopped by the cap: %d" % (ends.min(), ends.max(), R2, (ends > R2 + 1e-12).sum(), (np.abs(ends - R2) < 1e-9).sum(), steps, capped))

    A = model_points(); LA = lmat(E16, A); LtL = tr(LA) @ LA; w = np.linalg.eigvalsh(LtL); det = np.abs(np.linalg.det(LA)); t = tee(A)
    smin, smax = np.sqrt(np.clip(w[:, 0], 0, None)), np.sqrt(w[:, -1])
    print("MODEL'S POINTS, 12,000 (d16_spectrum_v2's sampler, seed 3): |det L_a| %.4f .. %.4f; sigma_max %.4f .. %.4f, above sqrt 2: %d; sigma_min %.4f .. %.4f"
          % (det.min(), det.max(), smax.min(), smax.max(), (smax > R2 + 1e-12).sum(), smin.min(), smin.max()))
    V8 = eight(A)
    print("FORMULA at the 12,000 points: eigenvalues against 1 - 2t (4), 1 (8), 1 + 2t (4), largest miss %.1e; the eight of H' + H'l, largest |L^T L v - v| "
          "%.1e; |det L_a| against (1 - 4t^2)^2, largest miss %.1e; t from %.4f to %.4f" % (np.abs(w - shape(t)).max(), np.abs(LtL @ V8 - V8).max(),
                                                                                      np.abs(det - (1 - 4 * t ** 2) ** 2).max(), t.min(), t.max()))

    block, moved, orbit, _ = split(LtL, A)
    print("SPLIT at the 12,000 points: gradient block, largest |eigenvalue - 1| %.1e; gradients and a, largest |L^T L v - v| %.1e; orbit directions against "
          "1 - 2t (4), 1 (3), 1 + 2t (4), largest miss %.1e; range on the orbit directions %.4f .. %.4f"
          % (np.abs(block - 1).max(), moved.max(), np.abs(orbit - shape(t, ones=3)).max(), orbit.min(), orbit.max()))
    for x, _ in P:
        M = lmat(E16, x).T @ lmat(E16, x); b, m, o, Q = split(M, x); ww, vv = np.linalg.eigh(M); top = vv[:, ww > 2 - 1e-9]
        near = lambda v: int((np.abs(o - v) < 1e-12).sum())
        print("SPLIT at x = (%s)/sqrt 2: gradient block %.1e; gradients and a %.1e; orbit directions: %d at 0, %d at 1, %d at 2; sqrt 2 directions: %d, "
              "the part outside the orbit directions %.1e" % (name(x), np.abs(b - 1).max(), m, near(0), near(1), near(2), top.shape[1],
                                                              np.linalg.norm(Q[:, :5].T @ top)))

    e8, _, _ = climb(E8, rng, 300); p32 = [np.linalg.norm(lmat(E32, x) @ y) for x, y in proof(5)]; e32, s32, c32 = climb(E32, rng, 300)
    print("CONTROLS  8 parts, 300 starts: ends %.15f .. %.15f;  32 parts: the proof's elements %.15f, %.15f; 300 starts: best %.15f, at 2 to 1e-9: %d, "
          "steps at most %d, stopped by the cap: %d" % (e8.min(), e8.max(), p32[0], p32[1], e32.max(), (np.abs(e32 - 2) < 1e-9).sum(), s32, c32))
    B = rng.normal(size=(200, 32)); B /= np.linalg.norm(B, axis=1, keepdims=True); L32 = lmat(E32, B); w32 = np.linalg.eigvalsh(tr(L32) @ L32)
    rq = np.linalg.qr(rng.normal(size=(len(A), 16, 4)))[0]; dev = np.abs(np.linalg.eigvalsh(tr(rq) @ LtL @ rq) - 1).max(axis=1)
    print("          32 parts, 200 random points: largest |lambda + lambda' - 2| %.3f;  four random directions for the gradients: largest departure from 1 "
          "%.3f;  the formula without the angle: largest miss %.3f" % (np.abs(w32 + w32[:, ::-1] - 2).max(), dev.max(), np.abs(w - shape(tee(A, angle=False))).max()))


if __name__ == "__main__":
    main()
