#!/usr/bin/env python3
"""
changed_equation_check.py -- EXPLORATORY, not part of the model. The owner (2027-01-01): "So how would the equation have to change for them to be equal".
Building is unchanged:  next = whole + inversion l.    Combining changes from  x y  to   x * y = t(x') t(t(y'))
(both inverted, the clock t one step on the first and two on the second: three in all, a full round).
usage: python3 changed_equation_check.py        No marks were written: known algebra (symmetric composition algebras), checked.
"""
import numpy as np
from triad_chain_checks import table
from two_meets_three import clock3, okubo


def main():
    O = table(8); t = clock3(); C = np.diag([1] + [-1] * 7); N = np.einsum("ijk,ia,jb->abk", O, t @ C, t @ t @ C); r = np.random.default_rng(0); x, y, z = r.normal(size=(3, 500, 8))
    for nm, T in (("before: x y", O), ("after: x * y", N), ("3 x 3 tables", okubo())):
        P = lambda a, b: np.einsum("ai,ijk,aj->ak", a, T, b); n = (x * x).sum(1)[:, None]; near = lambda a, b: bool(np.allclose(a, b))
        A = np.concatenate([T.transpose(1, 2, 0).reshape(64, 8), T.transpose(0, 2, 1).reshape(64, 8)]); b = np.tile(np.eye(8).ravel(), 2); u = np.linalg.lstsq(A, b, rcond=None); has1 = bool(np.linalg.norm(A @ u[0] - b) < 1e-9)
        print("%-13s sizes multiply %s; a plain 1 that changes nothing %s; through y and back, (x y) x = y: %s; three alike, <x y, z> = <x, y z>: %s" % (nm, near(np.linalg.norm(P(x, y), axis=1), np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)), has1, near(P(P(x, y), x), n * y) and near(P(x, P(y, x)), n * y), near((P(x, y) * z).sum(1), (x * P(y, z)).sum(1))))


if __name__ == "__main__":
    main()
