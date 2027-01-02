#!/usr/bin/env python3
"""
lattice_try_check.py -- part of the base, not yet joined to the model. J6 of JOINING.md: the model's lattice carries one try.
Run at the owner's word (2027-01-02): "Yes please, go on to J6". What the look is, below, is this side's definition, labelled as such. Like the other joins,
J6 stays in this folder whatever its result.

THE CLAIM (JOINING.md, J6). The double wheel finds one place in four in one try, for sure (one_try_test.py). The model's node at D8 has four complex parts
(J7's colours, now four). So the model's lattice should carry the same try, if the look can be made from the model's own terms. A link set by hand would test
the links, not the look.
HOW THE TRY GOES, in the machine and here. A searcher starts as an even mix of the four parts. THE LOOK turns the hidden part half round against the rest. THE
TURN BACK does the same to the even mix itself. Then the whole searcher is in the hidden part.
THE LOOK, this side's definition: it is the meeting of J7. A small packet passes through a standing lump that is all of one part. The well at a node feels one
size only, |psi| over all the parts together. A little more in the lump's own part changes that size at once; a little in another part stands at right angles
to the lump, and does not. So the lump turns its own part of the packet further than the rest, though the well treats all parts alike. No link is used.
  THE OBSERVED (the owner's 2): a row of four lumps, all in the hidden part.
  THE OBSERVER (the owner's 0): the model's own packet (width 8, K0 = pi/2), an even mix of the four parts.
  THE OBSERVATION (the owner's 1): the observer passes through that row, once. Placing the owner's names so is this side's reading, as in J7.
  THE TURN BACK: a second row like the first, all in the observer's own even mix. It is the same wherever the hidden part is.
ONE LOOK is one passage through the hidden row. One lump gives only an eighth of a turn, so whoever counts each lump as a look counts four. One tall lump will
not do: by the formulas below it throws the packet back before it has turned it half round.
SET BY HAND: the two rows, what they are made of, and that they stand there; the even start; the height and the number of the lumps (0.4, and four), which bring
the turn near a half. Each lump's clock is random, and so is its place, by up to two nodes.
FOUND BY READING THE MODEL (00_START_HERE/MODEL_SPEC.md sec 1a). The look needs a well that feels the whole node, form (A'), the one adopted. In the earlier
form (A) every part had a well of its own, so lumps could never have moved anything from one part to another. But another well on the whole size should do as
well; nothing here is special to the golden ratio.
KNOWN. The search is Grover's (1996), and four is the only number for which its one try is sure (Diao, arXiv 1010.3652). Plain waves carry it: it has been done
with light for 32 places (Bhattacharya and others, arXiv quant-ph/0110034). With a smaller turn it is sure for fewer places (Long, arXiv quant-ph/0106071). So
the search is not news. What is tested is whether the model's own well makes the look, and cleanly enough.
WORKED OUT ON PAPER (2027-01-02), with a calculator that holds only formulas, before any run. For a searcher small beside the lumps, what a lump does to it
follows exactly from the model's force (the known theory of a wave passing an obstacle). One lump 0.4 high turns its own part 46 degrees against the rest, and
throws back less than a millionth; four turn it 184. The find is not delicate: any turn from 140 to 220 degrees puts 0.99 in the hidden part. For stronger
searchers there is only a rough theory (stiff lumps whose mix can turn), used for P7 and P8.

PREDICTIONS, committed before any run.
  P1  THE TRY, the pass line of JOINING.md. The searcher is 0.001 high. J6 passes if, at each of the four hiding places, at least 0.99 of all the energy sent
      in comes out in the hidden part. PREDICTED: it passes, with 0.999 or more every time (three lattices for each place, each with its own random clocks and
      places). An ordinary machine with one look and one guess: 0.50.
  P2  THE LOOK ALONE, with no second row: every part still has 0.25 (within 0.001), and the hidden part is turned 184 degrees against the rest (182 to 187). So
      the amounts do not show it yet. THE TURN BACK ALONE, with no hidden row: 0.25 each (within 0.001).
  P3  A WRONG TURN BACK, the second row in one of the three other even mixes (signs + - + -, + + - -, + - - +): the hidden part comes out empty (below 0.001),
      and 0.99 or more is in one wrong part.
  P4  A HIDDEN MIX: the hidden row in a random mix of the four parts that holds a quarter of the searcher: 0.999 or more comes out in that very mix.
  P5  THE LUMPS. Rows of 1, 2, 3, 5, 6 lumps: 0.462, 0.827, 0.988, 0.975, 0.766. Other heights: 0.3 and 0.5 with four lumps, 0.999 and 0.997; 0.6 with three,
      1.000; 0.2 with six, 1.000. Each within 0.005. So the height needs no fine setting.
  P6  HOW MANY PLACES, rows of four: 2: 0.504; 3: 0.927; 5: 0.968; 6: 0.907; 8: 0.780; 16: 0.472 (each within 0.005). The machine has 0.7813 for 8 and 0.4727
      for 16. So four is the only one that is sure. With a smaller turn, fewer places are sure too: two places with a quarter of a turn (rows of two), and
      three places with a third of a turn (rows of two, 0.62 high): 0.999 each (at least 0.995).
  P7  A STRONGER SEARCHER, the hidden part's share of what comes out: 0.01 and 0.03 high, 0.999 or more; 0.05: 0.9997 (at least 0.998); 0.1: 0.997 (0.985 to
      1). Above 0.1 it is not asked: see the trial, below.
  P8  WHAT THE LOOK LEAVES BEHIND: after the searcher of 0.001 no lump holds more than a hundred-thousandth outside its own mix. After 0.05 the hidden lumps
      hold 0.0001 outside theirs (0.00003 to 0.0005); after 0.1, 0.002 (0.0005 to 0.006).
  CONTROLS: the model's own class, force and step (0.02) give the first lattice of P1 the same, within 0.0005. Read again 20 nodes further on, every find of P1
      is the same within 0.0005. In P1 what comes out is what went in, within 0.001.
  A MISS: any number outside its range. If at any of the four places less than 0.99 comes out in the hidden part, J6 fails.
  BEFORE THE COMMIT the script was tried with the time cut to 2 in 100, so that no packet came near a lump. The packets were also sent at full length with no
  lumps at all, to see whether they are where they are read. The small one is. A packet 0.1 high trails behind itself, and from 0.2 up it does not hold
  together over this length, lumps or no lumps. So P7 stops at 0.1, and is read later and in a wider window.
usage: python3 lattice_try_check.py        (about half a minute on four cores)
"""
import who_picks_check as W                             # J7's code, read and not changed: the model's force and RK4 for many lattices at once; the standing lump
import os
from multiprocessing import Pool
import numpy as np

M = W.M
START, FIRST, GAP, TAIL = 50, 110, 30, 50               # nodes: the packet's start; the first lump; from lump to lump; from the packet at the reading to the end
CUT = 1.0                                               # below 1 only in the trial before the commit
LUMPS = {}


def even(k, n=None): return np.r_[np.ones(k), np.zeros((n or k) - k)] / np.sqrt(k)
def part(n, j=0): return np.eye(n)[j]


def lump(A, N):
    if (A, N) not in LUMPS: LUMPS[A, N] = W.lump(A, N)
    return LUMPS[A, N]


def lay(cases, slots, after, seed):
    """Lattices at the start, side by side. A case: height and mix of the searcher, height of the lumps, number and mix of row 1, number and mix of row 2."""
    rng = np.random.default_rng(seed); n, N = len(cases[0][1]), FIRST + GAP * (2 * slots - 1) + after + TAIL; p, q = M.Lattice(1, N=N).packet(amp=1.0, n0=START, width=8.0, per_mode=True)
    b = np.array([c[0] * np.array(c[1]) for c in cases]).T[..., None]; psi, dpsi = b * (p[:, 0] + 1j * p[:, 1]), b * (q[:, 0] + 1j * q[:, 1]); sent = energy(W.real(psi), W.real(dpsi), START, 45); rows = []
    for i, (_, _, A, m1, h, m2, g) in enumerate(cases):
        for slot, mix in [(slots - m1 + k, h) for k in range(m1)] + [(slots + k, g) for k in range(m2)]:
            f, Om = lump(A, N); at = FIRST + GAP * slot + int(rng.integers(-2, 3)); one = np.outer(np.array(mix) * np.exp(2j * np.pi * rng.random()), np.roll(f, at - N // 2))
            psi[:, i] += one; dpsi[:, i] += -1j * Om * one; rows.append((i, at, np.array(mix), slot < slots))
    return W.real(psi), W.real(dpsi), np.einsum("bjj->b", sent).real, rows


def energy(u, v, mid, half):
    """The energy within `half` nodes of `mid`, as a matrix over the parts (lattices, parts, parts): a mix z holds z* E z of it. Its trace is the model's energy."""
    P, D = W.cplx(u), W.cplx(v); r = np.sqrt((abs(P) ** 2).sum(0)); at = (mid + np.arange(-half, half + 1)) % P.shape[-1]; dP = np.roll(P, -1, -1) - P
    s = lambda a, b: np.einsum("jbx,kbx->bjk", a[..., at], b[..., at].conj()); return s(D, D) / 2 + s(P * (M.SQ5 / 2 + r / 3), P) + M.C * s(dP, dP) / 2


def held(E, z): z = np.array(z); return float((z.conj() @ E @ z).real)
def travel(N): return CUT * (N - TAIL - START) / W.SPEED
def window(after): return -TAIL - (after - 80) // 2, 45 + (after - 80) // 2       # from 35 nodes past the last lump to 5 before the end: its middle and half its width


def passage(job):
    """Sends the searchers through. For every lattice: the energy matrix at the reading and 20 nodes later, over the energy sent in; and what each lump then holds outside its mix."""
    u, v, sent, rows = lay(*job); S = W.Stepper(u.shape, W.H); S.run(u, v, int(round(travel(u.shape[-1]) / W.H))); mid, half = window(job[2]); E = energy(u, v, mid, half); left = []
    for i, x, z, first in rows: Q = W.charge(u[:, :, [i]], v[:, :, [i]], np.array([x]), 8)[0]; left.append((i, first, 1 - held(Q, z) / np.trace(Q).real))
    S.run(u, v, int(round(CUT * 20 / W.SPEED / W.H))); return E / sent[:, None, None], energy(u, v, mid + 20, half) / sent[:, None, None], left


def own_code(job):
    """The first lattice of a job again, with the model's own class, force and step."""
    u, v, sent, _ = lay(job[0][:1], *job[1:]); n, N = u.shape[1], u.shape[-1]; lat = M.Lattice(n, N=N); flat = lambda z: np.stack([z[0, :, 0], z[1, :, 0]], 1).reshape(2 * n, N).T; u, v = flat(u), flat(v)
    for _ in range(int(round(travel(N) / M.DT))): u, v = lat.step_rk4(u, v, None, None)
    u, v = (np.stack([z[:, 0::2].T, z[:, 1::2].T])[:, :, None] for z in (u, v)); return energy(u, v, *window(job[2]))[0] / sent[0]


def share(E, z): return held(E, z) / np.trace(E).real
def near(x, want, by): return W.within(x, want - by, want + by)


def main():
    s, t, rng = even(4), .001, np.random.default_rng(7); z = rng.normal(size=(2, 4)) + 1j * rng.normal(size=(2, 4)); z -= np.outer(z @ s, s); odd = s / 2 + np.sqrt(.75) * z / np.linalg.norm(z, axis=1)[:, None]
    signs = ((1, -1, 1, -1), (1, 1, -1, -1), (1, -1, -1, 1)); rows = ((.4, 1, .462), (.4, 2, .827), (.4, 3, .988), (.3, 4, .999), (.5, 4, .997), (.6, 3, 1.)); long = ((.4, 5, .975), (.4, 6, .766), (.2, 6, 1.))
    few = ((2, .4, 4, .504), (3, .4, 4, .927), (2, .4, 2, None), (3, .62, 2, None)); many = ((5, .968), (6, .907), (8, .780)); strong = (.01, .03, .05, .1)
    jobs = {"try": ([(t, s, .4, 4, part(4, j), 4, s) for j in range(4) for _ in range(3)], 4, 80, 1),
            "controls": ([(t, s, .4, 4, part(4), 0, s), (t, s, .4, 0, s, 4, s)] + [(t, s, .4, 4, part(4), 4, np.array(g) / 2) for g in signs] + [(t, s, .4, 4, h, 4, s) for h in odd], 4, 80, 2),
            "strong": ([(b, s, .4, 4, part(4), 4, s) for b in strong], 4, 180, 3), "rows": ([(t, s, A, m, part(4), m, s) for A, m, _ in rows], 4, 80, 4), "long": ([(t, s, A, m, part(4), m, s) for A, m, _ in long], 6, 80, 5),
            "few": ([(t, even(k, 3), A, m, part(3), m, even(k, 3)) for k, A, m, _ in few], 4, 80, 6), "many": ([(t, even(k, 8), .4, 4, part(8), 4, even(k, 8)) for k, _ in many], 4, 80, 7),
            "most": ([(t, even(16), .4, 4, part(16), 4, even(16))], 4, 80, 8)}
    with Pool(min(4, os.cpu_count() or 1)) as pool: own = pool.apply_async(own_code, (jobs["try"],)); R = {k: pool.apply_async(passage, (j,)) for k, j in jobs.items()}; R = {k: r.get() for k, r in R.items()}; own = own.get()
    E, E2, left = R["try"]; got = np.array([[held(E[3 * j + k], part(4, j)) for k in range(3)] for j in range(4)]); again = np.array([[held(E2[3 * j + k], part(4, j)) for k in range(3)] for j in range(4)]); out = np.einsum("bjj->b", E).real
    print("THE TRY  searcher 0.001 high, two rows of four lumps 0.4 high. Of all the energy sent in, in the hidden part (three lattices each):")
    for j in range(4): print("   hidden in part %d: %s   (%s);  the other three parts hold at most %.5f" % (j + 1, W.row(got[j], 5), W.within(got[j].min(), .999, 1.001), max(held(E[3 * j + k], part(4, i)) for k in range(3) for i in range(4) if i != j)))
    print("   THE PASS LINE, at least 0.99 at each of the four: %s  (predicted: True)" % bool((got >= .99).all()))
    print("   what comes out over what went in: %.5f to %.5f (%s);  read again 20 nodes on: differs by at most %.6f (%s)" % (out.min(), out.max(), near(out.min(), 1, .001), abs(again - got).max(), W.within(abs(again - got).max(), 0, .0005)))
    print("   the model's own class and step, first lattice: %.5f;  this script's stepper %.5f (%s)" % (held(own, part(4)), got[0, 0], near(held(own, part(4)), got[0, 0], .0005)))
    print("   the most any of the %d lumps holds outside its own mix afterwards: %.1e (%s)" % (len(left), max(x[2] for x in left), W.within(max(x[2] for x in left), -1, 1e-5)))

    E = R["controls"][0]; d = [np.array([share(e, part(4, j)) for j in range(4)]) for e in E]; turn = [-np.degrees(np.angle(E[0][0, j])) % 360 for j in (1, 2, 3)]
    print("THE LOOK ALONE: parts %s (%s);  the hidden part turned %s degrees against the other three (%s)" % (W.row(d[0], 4), W.within(abs(d[0] - .25).max(), 0, .001), W.row(turn, 1), W.within(min(turn), 182, 187) if max(turn) <= 187 else "OUT OF RANGE"))
    print("THE TURN BACK ALONE: parts %s (%s)" % (W.row(d[1], 4), W.within(abs(d[1] - .25).max(), 0, .001)))
    for g, x in zip(signs, d[2:5]): print("A WRONG TURN BACK, signs %s: parts %s;  the hidden part %.5f (%s), one wrong part %.4f (%s)" % (" ".join("+" if q > 0 else "-" for q in g), W.row(x, 4), x[0], W.within(x[0], -1, .001), x[1:].max(), W.within(x[1:].max(), .99, 1)))
    for h, e in zip(odd, E[5:7]): print("A HIDDEN MIX with %s in the four parts, a quarter of the searcher (%.4f): %.5f comes out in that mix (%s);  the parts then hold %s" % (W.row(abs(h) ** 2), abs(h @ s) ** 2, share(e, h), W.within(share(e, h), .999, 1.001), W.row([share(e, part(4, j)) for j in range(4)])))

    print("THE LUMPS  " + ";  ".join("%d a row, %.1f high: %.4f (%s)" % (m, A, x, near(x, want, .005)) for (A, m, want), x in sorted(((c, share(e, part(4))) for k, cs in (("rows", rows), ("long", long)) for c, e in zip(cs, R[k][0])), key=lambda q: (q[0][0] != .4, q[0][1], q[0][0]))))
    few_ = [share(e, part(3)) for e in R["few"][0]]; many_ = [share(e, part(8)) for e in R["many"][0]]; most = share(R["most"][0][0], part(16))
    print("HOW MANY PLACES, rows of four, 0.4 high: 2: %.4f (%s);  3: %.4f (%s);  %s;  16: %.4f (%s)" % (few_[0], near(few_[0], .504, .005), few_[1], near(few_[1], .927, .005), ";  ".join("%d: %.4f (%s)" % (k, x, near(x, want, .005)) for (k, want), x in zip(many, many_)), most, near(most, .472, .005)))
    print("   a smaller turn: two places, rows of two 0.4 high: %.4f (%s);  three places, rows of two 0.62 high: %.4f (%s)" % (few_[2], W.within(few_[2], .995, 1.001), few_[3], W.within(few_[3], .995, 1.001)))

    E, _, left = R["strong"]; low, rest = (.999, .999, .998, .985), (None, None, (.00003, .0005), (.0005, .006)); print("A STRONGER SEARCHER, lumps 0.4 high")
    for i, b in enumerate(strong):
        x, y = share(E[i], part(4)), np.mean([q[2] for q in left if q[0] == i and q[1]])
        print("   %.2f high: the hidden part has %.5f of what comes out (%s);  out over in %.4f;  the hidden lumps hold %.5f outside their part%s" % (b, x, W.within(x, low[i], 1), np.trace(E[i]).real, y, " (%s)" % W.within(y, *rest[i]) if rest[i] else ""))


if __name__ == "__main__":
    main()
