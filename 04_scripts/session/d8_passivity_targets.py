#!/usr/bin/env python3
"""
d8_passivity_targets.py -- Phase 2.1 (BUILD_CHECKLIST): what passivity forces at D8, by target.

Octonions from the lines (1,2,4),(2,3,5),(3,4,6),(4,5,7),(5,6,1),(6,7,2),(7,1,3), with
e_a e_b = e_c cyclically on each line. Node space R^8 = span{1, e1..e7}; J = L_e1 (left
multiplication by e1).

Prints:
  1. dim of the symmetric 8x8 matrices (passivity alone, Theorem 6.1(a))            -> 36
  2. dim of the symmetric matrices commuting with J (passivity + J-compatibility)    -> 16
  3. dim additionally commuting with the projector onto span{1, e1}                  -> 10
  4. |[R_e1, L_e1]| and |[R_e1, L_e2]| (Frobenius): the second generator             -> 0, 4.0
  5. dim u(4) = antisymmetric matrices commuting with J (the transport algebra)      -> 16
     dim g2 = nullspace of the derivation condition D(xy) = D(x)y + xD(y)            -> 14
     dim of their intersection, from the rank of the stacked bases                   -> 8
     and the check that the intersection is the stabiliser of e1 in g2 (D e1 = 0).
  6. scope: the same intersection for J = R_e1 and for model.py's block J written in this basis.

usage: python3 d8_passivity_targets.py
"""
import numpy as np

LINES = [(1, 2, 4), (2, 3, 5), (3, 4, 6), (4, 5, 7), (5, 6, 1), (6, 7, 2), (7, 1, 3)]
TOL = 1e-10


def structure_constants():
    """C[a, b, c]: e_a e_b = sum_c C[a, b, c] e_c, with e_0 = 1."""
    C = np.zeros((8, 8, 8))
    for a in range(8):
        C[0, a, a] = 1.0
        C[a, 0, a] = 1.0
    for a in range(1, 8):
        C[a, a, 0] = -1.0
    for a, b, c in LINES:
        for x, y, z in ((a, b, c), (b, c, a), (c, a, b)):
            C[x, y, z] = 1.0
            C[y, x, z] = -1.0
    return C


C = structure_constants()
L = [C[a].T.copy() for a in range(8)]              # L_a x = e_a x:  (L_a)[c, b] = C[a, b, c]
R = [C[:, a, :].T.copy() for a in range(8)]        # R_a x = x e_a:  (R_a)[c, b] = C[b, a, c]
J = L[1]


def nullspace(A):
    _, s, vt = np.linalg.svd(A)
    rank = int((s > TOL * max(1.0, s[0])).sum())
    return vt[rank:]


def basis_of(constraints):
    """Basis (rows, flattened 8x8) of the matrices M with every linear map in constraints zero."""
    E = np.eye(64)
    rows = [np.array([f(E[i].reshape(8, 8)).ravel() for i in range(64)]).T for f in constraints]
    return nullspace(np.vstack(rows))


def comm(A, B):
    return A @ B - B @ A


def main():
    # sanity: the algebra is a normed (hence alternative) algebra with J^2 = -1
    x, y = np.random.default_rng(0).normal(size=(2, 8))
    xy = np.einsum("a,b,abc->c", x, y, C)
    print("checks: |xy| - |x||y| = %.1e;  |J^2 + 1| = %.1e;  |J + J^T| = %.1e"
          % (abs(np.linalg.norm(xy) - np.linalg.norm(x) * np.linalg.norm(y)),
             np.linalg.norm(J @ J + np.eye(8)), np.linalg.norm(J + J.T)))

    sym = basis_of([lambda M: M - M.T])
    symJ = basis_of([lambda M: M - M.T, lambda M: comm(M, J)])
    P = np.zeros((8, 8)); P[0, 0] = P[1, 1] = 1.0
    symJP = basis_of([lambda M: M - M.T, lambda M: comm(M, J), lambda M: comm(M, P)])
    print("1. symmetric 8x8 (passivity alone):                        dim %d" % len(sym))
    print("2. symmetric, commuting with J = L_e1:                     dim %d" % len(symJ))
    print("3. ... and commuting with the projector onto span{1, e1}:  dim %d" % len(symJP))

    print("4. |[R_e1, L_e1]| = %.4f   |[R_e1, L_e2]| = %.4f   (Frobenius)"
          % (np.linalg.norm(comm(R[1], L[1])), np.linalg.norm(comm(R[1], L[2]))))
    worst = min(np.linalg.norm(comm(R[1], L[b])) for b in range(2, 8))
    print("   min over b = 2..7 of |[R_e1, L_eb]| = %.4f   (zero only for b parallel to e1 or 1)" % worst)

    u4 = basis_of([lambda M: M + M.T, lambda M: comm(M, J)])
    # derivations: D(e_a e_b) = D(e_a) e_b + e_a D(e_b) for all a, b
    def deriv(M):
        out = np.einsum("abc,dc->abd", C, M)                  # D(e_a e_b)
        out = out - np.einsum("ca,cbd->abd", M, C)            # D(e_a) e_b
        out = out - np.einsum("cb,acd->abd", M, C)            # e_a D(e_b)
        return out
    g2 = basis_of([deriv])
    stacked = np.vstack([u4, g2])
    s = np.linalg.svd(stacked, compute_uv=False)
    rank = int((s > TOL).sum())
    inter = len(u4) + len(g2) - rank
    print("5. u(4) = antisymmetric, commuting with J:                 dim %d" % len(u4))
    print("   g2 = Der(O), nullspace of D(xy) = D(x)y + xD(y):        dim %d" % len(g2))
    print("   max |D + D^T| over the g2 basis: %.1e (derivations are antisymmetric)"
          % max(np.linalg.norm(d.reshape(8, 8) + d.reshape(8, 8).T) for d in g2))
    print("   rank of the stacked bases %d  ->  dim (u(4) ∩ g2) = %d" % (rank, inter))

    # the intersection is the stabiliser of e1: [D, L_e1] = L_{D e1}
    stab = basis_of([deriv, lambda M: M[:, 1].copy()])
    in_u4 = max(np.linalg.norm(comm(d.reshape(8, 8), J)) for d in stab)
    print("   stabiliser of e1 in g2 (D e1 = 0): dim %d;  max |[D, J]| on it %.1e" % (len(stab), in_u4))
    # it is su(3): acts on span{e2..e7} = C^3 (complex structure J), traceless anti-Hermitian
    idx = [2, 3, 4, 5, 6, 7]
    tr = max(abs(np.trace((J @ d.reshape(8, 8))[np.ix_(idx, idx)])) for d in stab)
    kills = max(np.linalg.norm(d.reshape(8, 8)[:, :2]) for d in stab)
    print("   on it: max |D restricted to span{1, e1}| %.1e;  max |tr(J D)| on C^3 %.1e  ->  su(3), dim 8"
          % (kills, tr))

    # scope: the same count for other complex structures (not asked for; reported as a scope check)
    Jblock = np.zeros((8, 8))
    for j in range(4):
        Jblock[2 * j + 1, 2 * j], Jblock[2 * j, 2 * j + 1] = 1.0, -1.0
    print("6. scope -- dim (u(4)_J ∩ g2) for other complex structures J:")
    for name, JJ in (("R_e1 (right multiplication)", R[1]),
                     ("model.py's block J (pairs (0,1),(2,3),(4,5),(6,7)) in this basis", Jblock)):
        uJ = basis_of([lambda M: M + M.T, lambda M, JJ=JJ: comm(M, JJ)])
        sv = np.linalg.svd(np.vstack([uJ, g2]), compute_uv=False)
        print("   J = %s: dim u(4)_J %d, intersection %d"
              % (name, len(uJ), len(uJ) + len(g2) - int((sv > TOL).sum())))


if __name__ == "__main__":
    main()
