#!/usr/bin/env python3
"""
who_picks_rested_check.py -- part of the base, not yet joined to the model. J7 of JOINING.md, second run: the same question with the flaw of the first mended.
Run at the owner's word (2027-01-02): "Yes please, go on to J7". As before, the definitions and the way of meeting are this side's, and J7 stays in this folder.

WHY AGAIN. The first run (who_picks_check.py, predictions 156067e) read the lump too early: part of each observer was still leaking out of it, over a few
hundred units of time, and the whole question turns on about one thousandth per visit. So its chances at settings 1 to 3 are not to be used.
WHAT IS THE SAME. The code of the first run, read and not changed: the lump of three colours (the observed), the observers of one pure colour each, equally
likely and in random order (chance put in by hand), the amount, and "settled", one colour above 0.99. Settings 1, 2 and 3 are the first run's.
WHAT IS MENDED. One visit is read only after the lump has rested for 300, with what has left it cleared away. It is read again 150 later as the check.
WHAT IS NEW. Setting 4 is left out, because its observer broke the lump up. Setting 5 (lump 0.35, observer 0.2) is where the look below puts the crossing.
Setting 6 (lump 0.8, observer 0.3) is a stronger meeting than 3, with the observer still passing through.
WHAT WAS SEEN BEFORE THIS WAS WRITTEN. After the first run this side looked at single visits with a rest (post-hoc): settings 1, 2, 3 and 6, and lumps of 0.3 and
0.4 with the observer at 0.2, on each side of setting 5. So at 1, 2, 3 and 6 the predictions for the pull and for the chance are NOT blind: they say
that the look will be found again. Blind are setting 5, and every lump followed through the lattice here (R3).

THE POINT THAT DECIDES. If each colour's chance were its share, for every lump, then visits could not on average change a share: what the observer of a colour
gives, the observers of the others must take back (the fair game of the "gambler's ruin"). So a mean gain that is not zero, for even one lump, is enough to
show that the chance is not the share there. It is measured twice: by one visit from each of the three (R2), and by following lumps in the lattice (R3).
THE LUCK OF THE ORDER is taken out of the followed lumps so: the same observers in the same order are also put through the map, lump by lump, and only the
difference is averaged; the map's own mean, over 200,000 lumps, is then added back.

PREDICTIONS, committed before any run of this script.
  R1  THE PULL AT REST, from share 0.05 to share 0.95: 1: rises by a fifth or more; 2: rises by 3 to 12 in a hundred; 5: changes by less than 5 in a hundred;
      3: falls by 12 to 25 in a hundred; 6: falls by 35 in a hundred or more. At half share: 1: 0.093; 2: 0.256; 5: 0.283; 3: 0.249; 6: 0.593 (each within a
      twentieth).
  R2  THE MEAN GAIN per visit of the first colour, in a lump with shares 0.6, 0.3, 0.1: 1: +0.0007; 2: +0.0006; 3: -0.0017 (each within 0.0003); 6: -0.0096
      (within 0.002); 5: zero within 0.0003. Reading 150 later changes none of them by more than 0.00015 (at 6, by more than 0.0005).
  R3  IN THE LATTICE ITSELF: lumps with shares 0.6, 0.3, 0.1 followed through 20 observers, one after another. The first colour's gain, with the luck of the
      order taken out: 1: +0.014 (0.008 to 0.019); 2: +0.009 (0.002 to 0.015); 5: 0 (-0.008 to +0.008); 3: -0.028 (-0.040 to -0.016); 6: -0.106 (-0.14 to
      -0.07). If the chance were the share it would be 0 at every setting.
  R4  THE CHANCE, the pass line: J7 passes if at every setting each colour's chance is within 0.02 of its share. PREDICTED: it does not pass. From shares
      0.6, 0.3, 0.1 the first colour's chance is 1: 0.81; 2: 0.64; 5: 0.60; 3: 0.46; 6: 0.415 (each within 0.04). Only setting 5 is within 0.02, and that is an
      accident of size: the lower the lump, the more the largest colour wins; the taller, the less.
  R5  THE AMOUNT ALONE (assumption 1 of SQUARE_RULE.md): a share of 0.4, against one other colour and against two with 0.3 each: 1: 0.286 and 0.48; 2: 0.38 and
      0.41; 5: 0.395 and 0.405; 3: 0.447 and 0.361; 6: 0.452 and 0.347 (each within 0.04). So at 1 and 2 the same share is worth more when the rest is
      split; at 3 and 6 it is worth less.
  A MISS: any number outside its range. If the mean gain is zero at every setting, in R2 and in R3, this side is wrong and the chance is the share.
  BEFORE THE COMMIT the script was tried only with the time cut to 3 in 100, so that no observer came near a lump.
usage: python3 who_picks_rested_check.py        (about a minute on four cores)
"""
import who_picks_check as W                             # the first run's code, read and not changed; it also sets one thread to each worker
import os
from multiprocessing import Pool
import numpy as np

W.SETTINGS.update({5: (0.35, 0.2, 160, 48, 52, 24), 6: (0.8, 0.3, 160, 48, 52, 24)})      # in this script only
ORDER = (1, 2, 5, 3, 6)
SHARES = np.array([0, .02, .05, .1, .3, .5, .7, .9, .95, .98])
REST, MORE, MIX = 300.0, 150.0, (.6, .3, .1)
PULL = {1: (.093, 1.2, 9), 2: (.256, 1.03, 1.12), 5: (.283, .95, 1.05), 3: (.249, .75, .88), 6: (.593, 0, .65)}                  # half share; .95 over .05
MEAN = {1: (.0007, .0003), 2: (.0006, .0003), 5: (0, .0003), 3: (-.0017, .0003), 6: (-.0096, .002)}
GAIN = {1: (.008, .019), 2: (.002, .015), 5: (-.008, .008), 3: (-.040, -.016), 6: (-.14, -.07)}
CHANCE = {1: (.81, .286, .48), 2: (.64, .38, .41), 5: (.60, .395, .405), 3: (.46, .447, .361), 6: (.415, .452, .347)}


def clear(u, v, half):
    """Move each lump to the middle and clear away everything further than `half` from it."""
    N = u.shape[-1]; idx = ((W.centre(u)[:, None] + np.arange(-half, half + 1)) % N)[None, None]; keep = slice(N // 2 - half, N // 2 + half + 1)
    for z in (u, v): w = np.take_along_axis(z, idx, 3); z[...] = 0; z[..., keep] = w


def rested(job):
    """One observer of the first colour through lumps of the given mixes, then a rest. Returns shares after the rest and 150 later, charge kept, one-mix."""
    setting, mixes, phases = job; A, b, N, D, away, half = W.SETTINGS[setting]; f, Om = W.lump(A, N); ps, dps = W.observer(b, N, D)
    c = np.array(mixes, complex).T; o = np.zeros_like(c); o[0] = np.exp(1j * np.array(phases)); mid = np.full(c.shape[1], N // 2)
    u = W.real(c[..., None] * f + o[..., None] * ps[0]); v = W.real(-1j * Om * c[..., None] * f + o[..., None] * dps[0])
    S = W.Stepper(u.shape, W.H); S.run(u, v, W.steps(D, away)); out = []
    for wait in (REST / 2, REST / 2, MORE): clear(u, v, half); S.run(u, v, int(W.CUT * wait / W.H)); out.append(W.charge(u, v, W.centre(u), half))
    return W.share(out[1]), W.share(out[2]), W.whole(out[1]) / ((Om + W.KAP / 2) * (f ** 2).sum()), W.onemix(out[1])


def mapmean(job):
    """The map's own mean of the first colour after n observers, over 200,000 lumps."""
    table, start, n, seed = job; rng = np.random.default_rng(seed); P = np.tile(start, (200000, 1))
    for _ in range(n): P = W.pulled(P, rng.integers(0, len(start), len(P)), lambda p: np.interp(p, *table))
    return P[:, 0].mean()


def meangain(table):
    k = lambda p: np.interp(p, *table); a, b, c = MIX; return (k(a) * a * (1 - a) - (k(b) * b + k(c) * c) * a) / 3


def main():
    turn = np.pi / 2 * np.arange(4); mixes = [(np.sqrt(p), np.sqrt(1 - p)) for p in SHARES for _ in turn]; phases = list(turn) * len(SHARES); cut = 10
    with Pool(min(4, os.cpu_count() or 1)) as pool:
        J = lambda f, *a: pool.apply_async(f, a)
        seq = {q: [J(W.sequence, (q, MIX, 6, 20, "pure", 100 + k)) for k in range({1: 1, 2: 4, 5: 2, 3: 2, 6: 2}[q])] for q in ORDER}
        one = {q: [J(rested, (q, mixes[i:i + cut], phases[i:i + cut])) for i in range(0, len(mixes), cut)] for q in ORDER}
        table = {}; s = SHARES[1:]; ok = True
        for q in ORDER:
            p1, p2, kept, mix = (np.concatenate(x) for x in zip(*(j.get() for j in one[q]))); p1, p2 = (x[:, 0].reshape(len(SHARES), 4) for x in (p1, p2))
            t1, t2 = ((s, (x[1:].mean(1) - s) / (s * (1 - s))) for x in (p1, p2)); table[q] = t1; at = lambda p: np.interp(p, *t1); half, lo, hi = PULL[q]; m, tol = MEAN[q]
            print("SETTING %d  lump %.2f, observer %.1f.  PULL AT REST at shares .02 .05 .1 .3 .5 .7 .9 .95 .98:  %s;  at half %.3f (%s);  at .95 over at .05: %.3f (%s)" %
                  (q, *W.SETTINGS[q][:2], W.row(t1[1]), at(.5), W.within(at(.5), .95 * half, 1.05 * half), at(.95) / at(.05), W.within(at(.95) / at(.05), lo, hi)))
            print("   MEAN GAIN per visit of the first colour at .6 .3 .1: %+.5f (%s);  read 150 later: %+.5f (%s).  An absent colour brought in: %.4f;  one mix holds at least %.3f;  charge "
                  "kept %.3f to %.3f" % (meangain(t1), W.within(meangain(t1), m - tol, m + tol), meangain(t2), W.within(abs(meangain(t2) - meangain(t1)), 0, .0005 if q == 6 else .00015),
                                         p1[0].max(), mix.min(), kept.min(), kept.max()))
        print("IN THE LATTICE ITSELF: lumps from .6 .3 .1 through 20 observers; the first colour's gain with the luck of the order taken out (by its share: 0)")
        for q in ORDER:
            order, S, kept, mix = (np.concatenate(x, 1) for x in zip(*(j.get() for j in seq[q]))); P = np.tile(MIX, (order.shape[1], 1))
            for j in order: P = W.pulled(P, j, lambda p: np.interp(p, *table[q]))
            d = S[-1, :, 0] - P[:, 0]; base = mapmean((table[q], MIX, 20, 50 + q)) - MIX[0]; n = len(d); g = base + d.mean()
            print("   setting %d: %d lumps:  %+.4f, give or take %.4f (%s);  the map's own %+.4f, and lattice less map %+.4f;  charge at the end %.2f to %.2f, one mix holds at least %.3f" %
                  (q, n, g, d.std(ddof=1) / np.sqrt(n), W.within(g, *GAIN[q]), base, d.mean(), kept[-1].min(), kept[-1].max(), mix[-1].min()))
        starts = [MIX, (.4, .6), (.4, .3, .3)]; ends = {(q, st): J(W.chances, (table[q], st, 1000 + 10 * q + i)) for q in ORDER for i, st in enumerate(starts)}
        print("THE CHANCE, from the map at rest (20,000 lumps each)")
        for q in ORDER:
            (a, la, na), (b, lb, _), (c, lc, _) = (ends[q, st].get() for st in starts); near = abs(a - MIX).max() < .02; ok &= near; x, y, z = CHANCE[q]; k = lambda p: np.interp(p, *table[q])
            print("   setting %d  shares .6 .3 .1 end in %s (first: %s);  within .02 of the shares: %s;  visits, middle value %d;  not settled %d;  a share of .4 against one other %.3f (%s), "
                  "against two %.3f (%s);  a colour nearly gone goes on %s" % (q, W.row(a), W.within(a[0], x - .04, x + .04), near, na, la + lb + lc, b[0], W.within(b[0], y - .04, y + .04), c[0],
                                                                            W.within(c[0], z - .04, z + .04), "shrinking" if (1 + k(0)) * (1 - k(1)) < 1 else "coming back"))
        print("   THE PASS LINE: every colour's chance within .02 of its share at every setting: %s  (predicted: False)" % ok)


if __name__ == "__main__":
    main()
