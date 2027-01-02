#!/usr/bin/env python3
"""
three_roles_check.py -- part of the base, not yet joined to the model. J3 of JOINING.md: the owner's three and the model's three roles.
Asked whether the three at 8 parts is "a set of three keys that multiply into one another, with 0, 1 and 2 as their roles", the owner (2027-01-02):
"I would say I don't know and that's why I'm using AI for this." Then (2027-01-02): "Yes please, open the pull request and go on to J3".
So the definition below is this side's, labelled as such. Like J2, J4 and J5, J3 stays in this folder whatever its result.

THE CLAIM (JOINING.md, J3). The machine is built from the six arrangements of 0, 1 and 2: what is, what isn't, and the difference. The model has three
roles, observer, observed and observation (03_current/PREMISE_LEDGER.md, P7: "every point takes every role"). With a role colouring the model's triads are
the Fano plane (C10). Its census (04_scripts/rungs/z1_d8_census.py, read and not changed) finds 48 proper role colourings, 3 to 1 onto the 16 valid
orientations of 128.
THE DEFINITION, this side's.
  The owner's three at 8 parts is a clock: three keys, each the difference of the other two (both_ways_check.py's seven clocks; difference_check.py).
  Naming a clock's three keys 0, 1 and 2 is one of the owner's six arrangements. Forward is the base's own reading at 4 parts (six_orders_check.py): key 0
  times key 1 gives key 2. So a naming of all seven clocks sets each clock forward or back, one of the 128 settings (both_ways_check.py).
  The model's roles sit in the same places, one to a key on each triad. A role colouring is a naming in which every key is named 0 once, 1 once and 2 once
  over its three clocks. This side reads that as the owner's "All six matter as they all are perspectives".
  NOT TESTED: which of 0, 1 and 2 is observer, observed or observation. Every pairing gives the same counts. This side's reading: 2, the difference, is
  observation, the relation between the other two.
WORKED OUT ON PAPER HERE (2027-01-02), before any run.
  Turning every name by a third (0 -> 1 -> 2 -> 0) keeps each clock's order read round, so it keeps the setting. Swapping two names reverses every clock.
  So the namings set the clocks at least 3 to 1, and a naming and its swap set opposite settings. Each clock has three forward namings and three backward,
  so with no rule every setting is reached 3^7 = 2,187 times. With only the 2s placed, every key named 2 once (the cross, where the 2 is special), the 2s
  pick one key for each clock: a perfect matching of keys to clocks, of which there are 24 (the permanent of the Fano plane's table). The 0 and 1 then set
  each clock freely: 24 x 128 namings, every setting reached 24 times.

PREDICTIONS, committed before any run.
  P1  THE CLOCKS: the construction's own table at 8 parts (triad_chain_checks.table) has exactly the seven clocks of both_ways_check.py. They are a Fano
      plane: every two keys lie in exactly one clock, and every two clocks share exactly one key. The model's triads, (i, i+1, i+3) mod 7, are the same plane
      renamed: exactly 168 renamings of the seven keys carry the model's triads onto the clocks.
  P2  THE NAMINGS: exactly 48 namings give every key each name once. Carried over by each of the 168 renamings, the model's own 48 role colourings are
      exactly these 48, and the model's reading of each sets the clocks as the base's reading does. They are 8 patterns, each named in the 6 ways.
  P3  SETTING THE CLOCKS, the pass line: each of the 48 sets the clocks in one of the 16 settings that keep the clock in every combination
      (both_ways_check.py's own test), and all 16 are reached, 3 to 1.
  P4  THE THREE: the three namings that set the clocks alike are one naming and its turns by a third; no other namings set them alike.
  P5  BACKWARDS: swapping 0 and 1 on every clock (the owner's "Backwards would be 1,0,2") sets every clock the other way, and so do swapping 0 and 2 and
      swapping 1 and 2. Each of the 16 run fully backwards is among the 16.
  P6  THE CONSTRUCTION'S OWN: the owner's doubling at 8 parts is one of the 16 (its table is exactly that setting's table), and exactly 3 namings give it.
  P7  THE MODEL'S TEST: the model's normed-product test (z1_d8_census.valid) accepts exactly the same 16, carried over by a renaming. The census, run as it
      stands, prints 16/128 and 48/48.
  CONTROLS
      No rule: of all 6^7 = 279,936 namings, 34,992 (one in eight) set the clocks well.
      The cross's rule (every key named 2 once, 0 and 1 free): 3,072 namings, of which 384 (one in eight) set the clocks well. So what keeps the clock every
      time is the almond's rule, all three names alike, and not the 2 alone.
      The other reading of forward (key 1 times key 0 gives key 2): the same counts, with every setting reversed.
  A MISS: any count other than these; a set of three that is not a naming and its turns; or the model's 48 not the base's 48.
usage: python3 three_roles_check.py        (a few seconds)
"""
import contextlib
import io
import itertools
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from triad_chain_checks import table                   # the construction's tables, read and not changed
import both_ways_check as B                            # the base's seven clocks, its settings and its test, read and not changed

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "04_scripts" / "rungs"))
with contextlib.redirect_stdout(io.StringIO()) as _printed:
    import z1_d8_census as Z                           # noqa: E402  the model's census; it runs on import, as it stands, and its printout is kept
CENSUS = _printed.getvalue().splitlines()
ARR = list(itertools.permutations(range(3)))           # the owner's six arrangements of 0, 1, 2, listed as six_orders_check.py lists them
CLOCKS = B.LINES                                       # the seven clocks (a, b, a ^ b), a < b < a ^ b
CYC = lambda a, b, c: {(a, b, c), (b, c, a), (c, a, b)}


def setting(naming, first=0, second=1):
    """The seven clocks as a naming sets them: forward where key `first` times key `second` gives the key of the third name."""
    way = []
    for (a, b, c), arr in zip(CLOCKS, naming):
        k = dict(zip(arr, (a, b, c)))
        way.append(1 if (k[first], k[second], k[3 - first - second]) in CYC(a, b, c) else -1)
    return tuple(way)


def names_of(naming):
    got = defaultdict(list)
    for (a, b, c), arr in zip(CLOCKS, naming):
        for key, name in zip((a, b, c), arr): got[key].append(name)
    return got


def complete(naming): return all(sorted(v) == [0, 1, 2] for v in names_of(naming).values())
def cross(naming): return all(v.count(2) == 1 for v in names_of(naming).values())
def rename(naming, f): return tuple(tuple(f[x] for x in arr) for arr in naming)


def good_settings():
    """both_ways_check.py's own test, line for line: 40 random pairs x, y at right angles; the clock is kept if yz = x and zx = y, with z = xy."""
    rng = np.random.default_rng(2); X, Y = rng.normal(size=(2, 40, 8)); X[:, 0] = 0; X /= np.linalg.norm(X, axis=1)[:, None]
    Y[:, 0] = 0; Y -= (X * Y).sum(1)[:, None] * X; Y /= np.linalg.norm(Y, axis=1)[:, None]
    good = set()
    for way in itertools.product((1, -1), repeat=7):
        P = lambda x, y, T=B.build(way): np.einsum("ai,ijk,aj->ak", x, T, y); W = P(X, Y)
        if np.allclose(P(Y, W), X) and np.allclose(P(W, X), Y): good.add(way)
    return good


def renamings():
    """Every renaming of the seven keys that carries the model's triads onto the base's clocks."""
    target = {frozenset(c) for c in CLOCKS}
    maps = (dict(zip(range(1, 8), p)) for p in itertools.permutations(range(1, 8)))
    return [m for m in maps if {frozenset(m[x] for x in L) for L in Z.LINES} == target]


def carry(A, m):
    """A model role colouring (the census's dict: triad -> roles of its sorted points), carried over to a naming of the base's clocks."""
    inv = {v: k for k, v in m.items()}; naming = []
    for (a, b, c) in CLOCKS:
        L = tuple(sorted(inv[x] for x in (a, b, c))); naming.append(tuple(A[L][L.index(inv[x])] for x in (a, b, c)))
    return tuple(naming)


def model_setting(A, m):
    """The census's own reading of a colouring (triad ordered by role 0, 1, 2; eps_from), carried over to the base's clocks."""
    tri = [tuple(m[L[A[L].index(r)]] for r in (0, 1, 2)) for L in Z.LINES]
    return tuple(1 if next(t for t in tri if set(t) == {a, b, c}) in CYC(a, b, c) else -1 for (a, b, c) in CLOCKS)


def model_accepts(way, m):
    """The census's own test (valid: |xy| = |x||y| on random x, y) on a base setting carried over to the model's labels."""
    inv = {v: k for k, v in m.items()}
    return Z.valid(Z.eps_from([tuple(inv[x] for x in ((a, b, c) if w > 0 else (a, c, b))) for (a, b, c), w in zip(CLOCKS, way)]))


def main():
    T8 = table(8); keys = range(1, 8)
    own_clocks = {frozenset((i, j, int(np.flatnonzero(T8[i, j])[0]))) for i in keys for j in keys if i != j}
    pairs_keys = all(sum({i, j} <= set(c) for c in CLOCKS) == 1 for i, j in itertools.combinations(keys, 2))
    pairs_clocks = all(len(set(c) & set(d)) == 1 for c, d in itertools.combinations(CLOCKS, 2))
    maps = renamings(); m = maps[0]
    print("THE CLOCKS: the construction's table at 8 parts has both_ways_check's seven clocks: %s;  every two keys in exactly one clock: %s;  every two "
          "clocks share exactly one key: %s;  renamings carrying the model's triads onto the clocks: %d" %
          (own_clocks == {frozenset(c) for c in CLOCKS}, pairs_keys, pairs_clocks, len(maps)))

    every = list(itertools.product(ARR, repeat=7)); named = [n for n in every if complete(n)]; base48 = set(named)
    same = sum({carry(A, mm) for A in Z.sols} == base48 for mm in maps)
    reads = sum(model_setting(A, m) == setting(carry(A, m)) for A in Z.sols)
    patterns = Counter(frozenset(rename(n, dict(zip(range(3), p))) for p in ARR) for n in named)
    print("THE NAMINGS: every key named 0, 1 and 2 once: %d of %d;  the model's %d role colourings carried over are the same set under %d of %d renamings;  "
          "the model's reading sets the clocks as the base's: %d of %d;  patterns: %d, each named in %s ways" %
          (len(named), len(every), len(Z.sols), same, len(maps), reads, len(Z.sols), len(patterns), sorted({len(p) for p in patterns})))

    good = good_settings(); fibre = defaultdict(set)
    for n in named: fibre[setting(n)].add(n)
    print("SETTING THE CLOCKS: settings reached %d;  all among both_ways_check's %d that keep the clock: %s;  the same 16: %s;  namings per setting: %s" %
          (len(fibre), len(good), set(fibre) <= good, set(fibre) == good, sorted(Counter(len(v) for v in fibre.values()).items())))

    turn = {0: 1, 1: 2, 2: 0}
    three = sum(fibre[setting(n)] == {n, rename(n, turn), rename(rename(n, turn), turn)} for n in named)
    print("THE THREE: namings whose set of three is the naming and its turns by a third: %d of %d" % (three, len(named)))
    swaps = {"0 and 1": {0: 1, 1: 0, 2: 2}, "0 and 2": {0: 2, 1: 1, 2: 0}, "1 and 2": {0: 0, 1: 2, 2: 1}}
    print("BACKWARDS: every clock set the other way after swapping  %s;  each of the 16 run fully backwards is among them: %d of %d" %
          (",  ".join("%s: %d of %d" % (s, sum(setting(rename(n, f)) == tuple(-w for w in setting(n)) for n in named), len(named)) for s, f in swaps.items()),
           sum(tuple(-w for w in g) in good for g in good), len(good)))

    own = tuple(int(np.sign(T8[a, b, c])) for (a, b, c) in CLOCKS)
    print("THE CONSTRUCTION'S OWN: the doubling at 8 parts sets the clocks %s;  its table is exactly that setting's: %s;  among the 16: %s;  namings giving "
          "it: %d" % (own, np.array_equal(T8, B.build(own)), own in good, len(fibre.get(own, ()))))

    accepted = {w for w in itertools.product((1, -1), repeat=7) if model_accepts(w, m)}
    print("THE MODEL'S TEST: z1_d8_census.valid accepts %d of 128 settings, carried over;  the same as both_ways_check's 16: %s;  the census as it stands "
          "printed: %s" % (len(accepted), accepted == good, " / ".join(repr(s) for s in CENSUS if s.startswith("P5"))))

    norule = Counter(setting(n) for n in every); crossed = [n for n in every if cross(n)]; cset = Counter(setting(n) for n in crossed)
    other = defaultdict(set)
    for n in named: other[setting(n, 1, 0)].add(n)
    print("CONTROLS  no rule: %d of %d set the clocks well (each setting reached %s times);  the cross's rule: %d namings, %d set the clocks well (each "
          "setting %s times);  the other reading of forward: %d settings, each the reverse of the first reading's: %s, namings per setting %s" %
          (sum(v for w, v in norule.items() if w in good), len(every), sorted(set(norule.values())), len(crossed),
           sum(v for w, v in cset.items() if w in good), sorted(set(cset.values())), len(other),
           all(setting(n, 1, 0) == tuple(-w for w in setting(n)) for n in named), sorted({len(v) for v in other.values()})))


if __name__ == "__main__":
    main()
