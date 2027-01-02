#!/usr/bin/env python3
"""
second_generator_test.py -- EXPLORATORY, NOT PART OF THE MODEL. The first test of the model with the construction; the choice of test is this side's (2027-01-01).

The model's open D8 item (00_START_HERE/README.md §9, 03_current/BUILD_CHECKLIST.md 2.1, MODEL_SPEC.md §9): the D8 rung's flow psi' = psi a + b psi, generator
M = R_a + L_b, "fails: exact J-compatibility forbids the second generator, [R_a, L_b] = 0 only for b ∥ a". That argument takes J to be one held key, J = L_x or R_x.
The construction's reading: on the whole H = span{1, a, b, ab} the two generators commute (one wheel); on its inversion V they act from the same side, as two
crossed wheels at the angle theta between a and b. A J made of L_b on the whole and a turn from the other side on the inversion holds no single key, yet commutes
with both. Octonions, u(4) and g2 are the model's own (04_scripts/session/d8_passivity_targets.py). The lattice is the model's own (04_scripts/session/model.py:
n = 4, kappa*, the node well, DT, RK4); the rung flow enters through the model's velocity-form on-site slot (C_r with a tower), which does no work.
Nothing in the model is changed. Here a = e1, b = cos(theta) e1 + sin(theta) e2, so H = span{1, e1, e2, e4}.

PREDICTIONS, committed before any run.
 A. Algebra, at theta = 30, 60, 90, 120, 150 degrees (controls at 0 and 180):
  A1 COMMUTANT  the 8x8 matrices commuting with both R_a and L_b: dimension 8 (C + C + H) at every theta; 20 at 0 and 180 degrees.
  A2 J'S        its antisymmetric part: dimension 5, split 2 on H + 3 on V (10 at 0 and 180). The orthogonal complex structures in it are exactly four 2-spheres:
                (+L_b, -L_b, +R_a or -R_a on H) + (a unit of the 3-dimensional part, on V). 200 random starts of Newton's iteration X -> (X - 1/X)/2 all end
                in these four families, and all four are reached.
  A3 NO KEY     none is a held key. Distance, relative to |J'|, from the span of the L_x, from the span of the R_x, and from the span of all L_x and R_y together:
                0.866 (sqrt 3/2), 1.000, 0.816 (sqrt 2/3) for the L_b families; 1.000, 0.866, 0.816 for the R_a families (to 1e-6).
                Control, the recorded "fails": for J = L_x or R_x, |[J, R_a]|^2 + |[J, L_b]|^2 stays above 0 over all units x, at every theta; 0 at theta = 0.
  A4 BOTH       for every such J': the links -J'R_a and -J'L_b are symmetric and commute with J' (to 1e-12), so M = R_a + L_b lies in u(4) for J'.
  A5 COST       dim (u(4)_J' ∩ g2) = 4 for every J' and theta tested: a u(2) (centre 1, derived part 3) -- the derivations that fix J'(1) and one complex line.
                Calibration, the model's record: 8 for J = L_e1 and for R_e1, 3 for model.py's block J.
  A6 TRADE      the complex structures commuting with a whole su(3) (the stabiliser of e1 in g2) are exactly +-L_e1 and +-R_e1 (commutant 6, its antisymmetric
                part 2): keeping all of su(3) means holding one key, and then there is no second generator. With both generators, at most u(2) is kept.
  A7 CLASS      Pfaffian +1 for the L_b families and -1 for the R_a families. Calibration, the model's record: +1 for its lattice J, -1 for L_e, +1 for R_e.
                So the L_b families are in the class of the model's J: an orientation-preserving relabelling of the node components (determinant +1) takes the
                model's J to one of them (constructed); written in node coordinates, the rung flow then commutes with the model's own J.
  A8 SILENCED   |eigenvalues| of the part of M that J allows: with J', 0, 2 and 2 sin(theta/2), the whole rung law; with the held key J = R_a or J = L_b,
                0, 2 and 1 - cos(theta). At 90 degrees, 1 in place of sqrt 2.
 B. In the model's lattice (N = 24, wavenumber K0 = pi/2, rung coupling g = 0.02, T = 100), at theta = 90 and 60 degrees:
  B0 CALIBRATE  without the rung term, a chi-branch wave of amplitude 1e-3 runs at the model's branch frequency shifted by the node well,
                w = (-kappa + sqrt(kappa^2 + 4(Q + amp)))/2 with Q = sqrt5 + 2c(1 - cos k), to 1e-6.
  B1 SPLIT      rung flow relabelled by J': each of the four chi-branch waves runs at w = (x + sqrt(x^2 + 4(Q + amp)))/2, x = -kappa + g lam, to 1e-6,
                with lam = 0, -2, +2 sin(theta/2), -2 sin(theta/2). Held key (J = R_a, only the part J allows): lam = 0, -2, and -(1 - cos theta) twice.
  B2 STAYS      a chi-branch wave of random polarisation (amplitude 1e-8) keeps its handedness with J': the part of it in the model's other J eigenspace stays below 1e-6.
  B3 LEAKS      with the held key and the whole rung flow (which the premise forbids), the same wave leaks: at least 1e-3 at some time.
  B4 ENERGY     in both runs the model's energy drifts less than 1e-6 (relative), gate 2's bar. The term does no work either way, so what the held key
                breaks is J-compatibility, not passivity.
What a pass would mean: the recorded "fails" holds when J holds one key. Admitting the second generator needs neither a derivation nor a weakening of
J-compatibility, only another relabelling, of the kind the model already weighed for J = R_a; the price is su(3) down to u(2). What it would not settle: which
labelling is right, or why J-compatibility at all. No model document is changed; the result goes to the owner first.
usage: python3 second_generator_test.py [picture.png]
"""
import importlib.util, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("d8", ROOT / "04_scripts/session/d8_passivity_targets.py"); d8 = importlib.util.module_from_spec(spec); spec.loader.exec_module(d8)
sys.path.insert(0, str(ROOT / "04_scripts/session")); import model as MD
L, R, CST, comm, basis_of = d8.L, d8.R, d8.C, d8.comm, d8.basis_of
E8, I8 = np.eye(8), np.eye(8)
PH = np.diag([1, 1, 1, 0, 1, 0, 0, 0.]); PV = I8 - PH                      # the whole H = span{1, e1, e2, e4 = e1 e2} and its inversion V
JJ = MD.rho(1j * np.eye(4))                                                # model.py's lattice J (n = 4)
THETAS = (30, 60, 90, 120, 150); CONTROLS = (0, 180); LATTICE_THETAS = (90, 60)
NN, G, T, K = 24, 0.02, 100.0, MD.K0
OK = {}


def verdict(key, ok, line):
    OK.setdefault(key, True); OK[key] &= bool(ok); print(("   " if ok else "   MISS ") + line)


def deriv(M):                                                              # as in d8_passivity_targets.py
    out = np.einsum("abc,dc->abd", CST, M); out = out - np.einsum("ca,cbd->abd", M, CST); return out - np.einsum("cb,acd->abd", M, CST)


G2 = basis_of([deriv])
Lv = lambda x: sum(x[i] * L[i] for i in range(8)); Rv = lambda x: sum(x[i] * R[i] for i in range(8))
mats = lambda B: [b.reshape(8, 8) for b in B]


def gens(th):
    t = np.radians(th); return Rv(E8[1]), Lv(np.cos(t) * E8[1] + np.sin(t) * E8[2])


def dist(X, span):                                                         # relative distance of X from the span of the given matrices
    A = np.array([s.ravel() for s in span]).T; c, *_ = np.linalg.lstsq(A, X.ravel(), rcond=None); return np.linalg.norm(X.ravel() - A @ c) / np.linalg.norm(X)


def distinct(v, tol=1e-7):
    out = []
    for x in sorted(v):
        if not out or x - out[-1] > tol: out.append(float(x))
    return out


same = lambda a, b: len(a) == len(b) and np.allclose(a, b, atol=1e-7)


def newton(X):
    for _ in range(200):
        Xn = 0.5 * (X - np.linalg.inv(X))
        if np.abs(Xn - X).max() < 1e-14: return Xn
        X = Xn
    return X


def pf(A):                                                                 # Pfaffian, expansion along the first row, as in shape_zero_tests/d8_lattice_scoping.py
    n = A.shape[0]
    if n == 0: return 1.0
    s = 0.0
    for j in range(1, n):
        if abs(A[0, j]) < 1e-14: continue
        idx = [k for k in range(n) if k not in (0, j)]; s += (-1) ** (j + 1) * A[0, j] * pf(A[np.ix_(idx, idx)])
    return s


def g2_cut(J):                                                             # u(4)_J ∩ g2: dimension, centre, derived part
    U = basis_of([lambda M: M + M.T, lambda M: comm(M, J)]); N = d8.nullspace(np.hstack([U.T, -G2.T]))
    X = mats([U.T @ n[:len(U)] for n in N]); d = len(X)
    if d == 0: return 0, 0, 0
    Z = d8.nullspace(np.vstack([np.array([comm(Xi, Xj).ravel() for Xi in X]).T for Xj in X])); D = np.array([comm(Xi, Xj).ravel() for Xi in X for Xj in X])
    return d, len(Z), int((np.linalg.svd(D, compute_uv=False) > 1e-9).sum())


def families(Ra, Lb):
    AS = basis_of([lambda X: comm(X, Ra), lambda X: comm(X, Lb), lambda X: X + X.T])
    AV = mats(basis_of([lambda X: comm(X, Ra), lambda X: comm(X, Lb), lambda X: X + X.T, lambda X: X - PV @ X @ PV]))
    unit = lambda Y: Y / np.sqrt(-np.trace(Y @ Y) / 4)
    heads = {"+L_b": Lb @ PH, "-L_b": -Lb @ PH, "+R_a": Ra @ PH, "-R_a": -Ra @ PH}
    return AS, AV, unit, heads


def adapted(J):                                                            # columns f0, J f0, f1, J f1, ...: then adapted(J).T @ J @ adapted(J) = the model's block J
    F = []
    for i in range(8):
        w = E8[i].copy()
        for f in F: w = w - (f @ w) * f
        if np.linalg.norm(w) > 1e-8: w = w / np.linalg.norm(w); F += [w, J @ w]
    return np.array(F[:8]).T


def part_A():
    rng = np.random.default_rng(1)
    print("A. ALGEBRA (the model's octonions; a = e1, b = cos(theta) e1 + sin(theta) e2)")
    print("   calibration: |[R_e1, L_e2]| = %.4f (record 4.0); dim u(4) ∩ g2 for L_e1, R_e1, model's block J: %d, %d, %d (record 8, 8, 3); Pf of model's J, L_e1, R_e1: %+.0f, %+.0f, %+.0f (record +1, -1, +1)"
          % (np.linalg.norm(comm(R[1], L[2])), g2_cut(L[1])[0], g2_cut(R[1])[0], g2_cut(JJ)[0], pf(JJ), pf(L[1]), pf(R[1])))
    OK["calibration"] = abs(np.linalg.norm(comm(R[1], L[2])) - 4) < 1e-9 and (g2_cut(L[1])[0], g2_cut(R[1])[0], g2_cut(JJ)[0]) == (8, 8, 3) and (round(pf(JJ)), round(pf(L[1])), round(pf(R[1]))) == (1, -1, 1)
    keep = {}
    for th in CONTROLS + THETAS:
        Ra, Lb = gens(th); ctrl = th in CONTROLS
        com = len(basis_of([lambda X: comm(X, Ra), lambda X: comm(X, Lb)])); AS, AV, unit, heads = families(Ra, Lb)
        kmin = min(np.linalg.norm(comm(F(np.cos(p) * E8[1] + np.sin(p) * E8[2]), Ra)) ** 2 + np.linalg.norm(comm(F(np.cos(p) * E8[1] + np.sin(p) * E8[2]), Lb)) ** 2
                   for F in (Lv, Rv) for p in np.linspace(0, 2 * np.pi, 1441))
        xs = rng.normal(size=(1000, 7)); xs /= np.linalg.norm(xs, axis=1, keepdims=True)
        kmin = min(kmin, min(np.linalg.norm(comm(F(np.r_[0, x]), Ra)) ** 2 + np.linalg.norm(comm(F(np.r_[0, x]), Lb)) ** 2 for F in (Lv, Rv) for x in xs))
        print("theta %3d: commutant %2d, antisymmetric %2d%s; held keys: smallest |[J,R_a]|^2 + |[J,L_b]|^2 = %.4f"
              % (th, com, len(AS), "" if ctrl else " (%d on V)" % len(AV), kmin))
        if ctrl:
            verdict("A1", com == 20, "A1 control: 20"); verdict("A2", len(AS) == 10, "A2 control: 10"); verdict("A3", kmin < 1e-12, "A3 control: a held key works when b ∥ a"); continue
        verdict("A1", com == 8, "A1: 8"); verdict("A2", len(AS) == 5 and len(AV) == 3, "A2: 5 = 2 + 3"); verdict("A3", kmin > 1e-6, "A3 control: no held key works")
        seen, bad = set(), 0
        for _ in range(200):
            X = newton(sum(c * s.reshape(8, 8) for c, s in zip(rng.normal(size=len(AS)), AS))); Y = PV @ X @ PV
            name = min(heads, key=lambda h: np.linalg.norm(PH @ X @ PH - heads[h]))
            good = (np.linalg.norm(X @ X + I8) < 1e-9 and np.linalg.norm(PH @ X @ PH - heads[name]) < 1e-9 and np.linalg.norm(X - PH @ X @ PH - Y) < 1e-9
                    and np.linalg.norm(Y @ Y + PV) < 1e-9 and dist(Y, AV) < 1e-9)
            seen.add(name); bad += not good
        verdict("A2", bad == 0 and len(seen) == 4, "A2: Newton, 200 starts: %d outside the four families; families reached: %s" % (bad, " ".join(sorted(seen))))
        rows = []
        for name, head in heads.items():
            for _ in range(3):
                Jp = head + unit(sum(c * Y for c, Y in zip(rng.normal(size=3), AV)))
                Wa, Wb = -Jp @ Ra, -Jp @ Lb
                both = max(np.linalg.norm(W - W.T) + np.linalg.norm(comm(W, Jp)) for W in (Wa, Wb)) + np.linalg.norm(Jp @ (Wa + Wb) - (Ra + Lb))
                d, zc, dv = g2_cut(Jp)
                rows.append((name, dist(Jp, L[1:]), dist(Jp, R[1:]), dist(Jp, L[1:] + R[1:]), both, d, zc, dv, pf(Jp), np.linalg.norm(Jp @ Jp + I8), np.linalg.norm(Jp + Jp.T)))
        for name in heads:
            r = [x for x in rows if x[0] == name]; Lfam = "L" in name; want = (np.sqrt(.75), 1.0) if Lfam else (1.0, np.sqrt(.75))
            dl, dr, dlr = (max(abs(x[i] - (want + (np.sqrt(2 / 3),))[i - 1]) for x in r) for i in (1, 2, 3))
            print("   %s: J'^2 = -1 to %.0e, antisymmetric to %.0e; distance from L, R, L+R spans %.4f %.4f %.4f; links symmetric and J'-commuting to %.0e; u(4)∩g2 %d (centre %d, derived %d); Pf %+.0f"
                  % (name, max(x[9] for x in r), max(x[10] for x in r), r[0][1], r[0][2], r[0][3], max(x[4] for x in r), r[0][5], r[0][6], r[0][7], r[0][8]))
            verdict("A3", max(dl, dr, dlr) < 1e-6, "A3: distances as predicted")
            verdict("A4", max(x[4] for x in r) < 1e-12, "A4: both generators admitted")
            verdict("A5", all((x[5], x[6], x[7]) == (4, 1, 3) for x in r), "A5: u(2)")
            verdict("A7", all(round(x[8]) == (1 if Lfam else -1) for x in r), "A7: Pfaffian %+d" % (1 if Lfam else -1))
        s = np.sin(np.radians(th) / 2); c = np.cos(np.radians(th)); Mr = Ra + Lb
        full = distinct(np.abs(np.linalg.eigvals(Mr))); key = {nm: distinct(np.abs(np.linalg.eigvals((Mr - Jk @ Mr @ Jk) / 2))) for nm, Jk in (("R_a", Ra), ("L_b", Lb))}
        print("   frequencies of the part J allows: J' %s; held key R_a %s, L_b %s" % (np.round(full, 6).tolist(), np.round(key["R_a"], 6).tolist(), np.round(key["L_b"], 6).tolist()))
        verdict("A8", same(full, sorted([0, 2, 2 * s])) and all(same(key[k], sorted([0, 2, 1 - c])) for k in key), "A8: 0, 2, 2 sin(theta/2) against 0, 2, 1 - cos(theta)")
        if th in LATTICE_THETAS:
            Jp = heads["+L_b"] + unit(AV[0]); phi = adapted(Jp); phr = adapted(Ra)
            keep[th] = dict(Mt=phi.T @ Mr @ phi, Mk=phr.T @ Mr @ phr)
            print("   relabelling for the lattice: J' (+L_b family) -> model's J: det %+.0f, orthogonal to %.0e, J' -> block J to %.0e, |[rung flow, model's J]| %.0e; held key R_a: det %+.0f, |[rung flow, model's J]| %.4f (4 sin theta = %.4f)"
                  % (np.linalg.det(phi), np.linalg.norm(phi.T @ phi - I8), np.linalg.norm(phi.T @ Jp @ phi - JJ), np.linalg.norm(comm(keep[th]["Mt"], JJ)),
                     np.linalg.det(phr), np.linalg.norm(comm(keep[th]["Mk"], JJ)), 4 * np.sin(np.radians(th))))
            verdict("A7", np.linalg.det(phi) > 0 and np.linalg.norm(phi.T @ Jp @ phi - JJ) < 1e-9 and np.linalg.norm(comm(keep[th]["Mt"], JJ)) < 1e-9, "A7: orientation-preserving relabelling found")
    su3 = mats(basis_of([deriv, lambda M: M[:, 1].copy()])); cm = basis_of([lambda X, S=S: comm(X, S) for S in su3]); ca = basis_of([lambda X, S=S: comm(X, S) for S in su3] + [lambda X: X + X.T])
    ends = set()
    for _ in range(100):
        X = newton(sum(c * s.reshape(8, 8) for c, s in zip(rng.normal(size=len(ca)), ca)))
        ends.add(min((("+L_e1", L[1]), ("-L_e1", -L[1]), ("+R_e1", R[1]), ("-R_e1", -R[1])), key=lambda p: np.linalg.norm(X - p[1]))[0] if min(np.linalg.norm(X - s * Q) for s in (1, -1) for Q in (L[1], R[1])) < 1e-9 else "other")
    print("A6. commuting with the whole su(3) fixing e1 (dim %d): commutant %d, antisymmetric %d; complex structures found from 100 starts: %s" % (len(su3), len(cm), len(ca), " ".join(sorted(ends))))
    verdict("A6", (len(su3), len(cm), len(ca)) == (8, 6, 2) and ends == {"+L_e1", "-L_e1", "+R_e1", "-R_e1"}, "A6: one key or u(2)")
    return keep


def chi_modes(Mt):                                                         # the model's chi branch (J = -i) and the rung flow's eigenvalues i*lam on it
    w, B = np.linalg.eigh((I8 + 1j * JJ) / 2); B = B[:, w > 0.5]; lam, C = np.linalg.eigh(-1j * (B.conj().T @ Mt @ B))
    return lam, [np.sqrt(2) * (B @ C[:, j]) / np.linalg.norm(B @ C[:, j]) for j in range(4)], B


def w_pred(lam, g, amp):
    Q = MD.SQ5 + amp + 2 * MD.C * (1 - np.cos(K)); x = -MD.KAPPA + g * lam; return 0.5 * (x + np.sqrt(x * x + 4 * Q))


def wave(job):
    name, Mt, xi, amp, w0, g = job
    lat = MD.Lattice(4, N=NN, kappa=MD.KAPPA, C_r=g, tower=(Mt.T[None].copy(), np.array([1.0])) if g else None, q=1)
    ph = np.exp(1j * K * np.arange(NN))[:, None]; u = amp * (xi[None, :] * ph).real; v = amp * (1j * w0 * xi[None, :] * ph).real
    E0 = lat.energy(u, v); P = (I8 - 1j * JJ) / 2; ts, zs, lk, dE = [], [], [], 0.0; steps = int(round(T / MD.DT))
    for s in range(steps + 1):
        if s % 5 == 0:
            uk = (u * ph.conj()).sum(axis=0); ts.append(s * MD.DT); zs.append(np.vdot(xi, uk)); lk.append(np.linalg.norm(P @ uk) / np.linalg.norm(uk))
            dE = max(dE, abs(lat.energy(u, v) - E0) / E0)
        if s < steps: u, v = lat.step_rk4(u, v, None, None)
    t = np.array(ts); p = np.unwrap(np.angle(zs)); (wm, c0), *_ = np.linalg.lstsq(np.vstack([t, np.ones_like(t)]).T, p, rcond=None)
    return name, wm, np.abs(p - wm * t - c0).max(), max(lk), dE, t, np.array(lk)


def part_B(keep):
    print("B. THE MODEL'S LATTICE (model.py: n = 4, N = %d, kappa* = %.6f, node well, DT = %.2f, RK4; wavenumber %.4f, g = %.2f, T = %.0f)" % (NN, MD.KAPPA, MD.DT, K, G, T))
    rng = np.random.default_rng(2); jobs = []; want = {}
    lam0, xs0, B = chi_modes(np.zeros((8, 8))); jobs.append(("B0", np.zeros((8, 8)), xs0[0], 1e-3, w_pred(0, 0, 1e-3), 0.0)); want["B0"] = w_pred(0, 0, 1e-3)
    for th in LATTICE_THETAS:
        s, c = np.sin(np.radians(th) / 2), np.cos(np.radians(th)); Mt, Mk = keep[th]["Mt"], keep[th]["Mk"]; Mkc = (Mk - JJ @ Mk @ JJ) / 2
        for case, Mx, lams in (("J'", Mt, sorted([0, -2, 2 * s, -2 * s])), ("key", Mkc, sorted([0, -2, -(1 - c), -(1 - c)]))):
            lam, xs, _ = chi_modes(Mx)
            verdict("B1", np.allclose(lam, lams, atol=1e-9), "B1 theta %d %s: rung eigenvalues on the chi branch %s (predicted %s)" % (th, case, np.round(lam, 6), np.round(lams, 6)))
            for j in range(4):
                key = "%d %s %d lam %+.4f" % (th, case, j, lams[j]); want[key] = w_pred(lams[j], G, 1e-3); jobs.append((key, Mx, xs[j], 1e-3, want[key], G))
        w = rng.normal(size=4) + 1j * rng.normal(size=4); xi = B @ w; xi = np.sqrt(2) * xi / np.linalg.norm(xi)
        jobs += [("%d leak J'" % th, Mt, xi, 1e-8, w_pred(0, 0, 0), G), ("%d leak key, whole flow" % th, Mk, xi, 1e-8, w_pred(0, 0, 0), G)]
    with Pool(4) as pool: out = {r[0]: r for r in pool.map(wave, jobs)}
    for key in want:
        _, wm, wob, lk, dE, *_ = out[key]; ok = abs(wm - want[key]) < 1e-6
        verdict("B0" if key == "B0" else "B1", ok, "%-22s measured w %.9f, predicted %.9f, difference %.1e (phase off a straight line by %.0e; handedness leak %.0e; energy drift %.0e)" % (key, wm, want[key], wm - want[key], wob, lk, dE))
    for th in LATTICE_THETAS:
        a, b = out["%d leak J'" % th], out["%d leak key, whole flow" % th]
        verdict("B2", a[3] < 1e-6, "B2 theta %d, J': largest handedness leak %.1e" % (th, a[3])); verdict("B3", b[3] > 1e-3, "B3 theta %d, held key with the whole flow: largest handedness leak %.1e" % (th, b[3]))
        verdict("B4", a[4] < 1e-6 and b[4] < 1e-6, "B4 theta %d: energy drift %.1e (J'), %.1e (held key)" % (th, a[4], b[4]))
    return out, want


def picture(path, out, want):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    INK, MUTED, GRID, BLUE, ORANGE, GRAY = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230", "#a3a3a3"
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw=dict(width_ratios=[1.25, 1]))
    w0, lab = out["B0"][1], lambda l: "λ = 0" if abs(l) < 1e-9 else "λ = " + ("%+.2f" % l).rstrip("0").rstrip(".")
    cols = ((0.0, None, GRAY, "no rung term"), (1.55, "J'", BLUE, "J' holds no single key:\nboth generators"), (3.1, "key", ORANGE, "held key, J = R_a:\nonly the part J allows"))
    for x0, case, col, title in cols:
        ax.text(x0, 0.0215, title, ha="center", va="bottom", fontsize=9, color=INK)
        if case is None:
            ax.plot([x0 - 0.38, x0 + 0.38], [0, 0], color=col, lw=2.4, solid_capstyle="round"); ax.text(x0, -0.0012, "four waves,\none frequency", ha="center", va="top", fontsize=8.5, color=MUTED); continue
        keys = [k for k in want if k.startswith("90 %s " % case)]; lams = sorted({round(float(k.split("lam")[1]), 4) for k in keys})
        for k in keys: y = out[k][1] - w0; ax.plot([x0 - 0.38, x0 + 0.38], [y, y], color=col, lw=2.4, solid_capstyle="round")
        for l in lams:
            ks = [k for k in keys if abs(float(k.split("lam")[1]) - l) < 1e-9]
            ax.text(x0 + 0.44, out[ks[0]][1] - w0, lab(l) + ("  (two waves)" if len(ks) > 1 else ""), va="center", fontsize=8.5, color=MUTED)
    ax.axhline(0, color=GRID, lw=0.8, zorder=0); ax.set_xlim(-0.55, 4.55); ax.set_ylim(-0.02, 0.0285); ax.set_xticks([])
    ax.set_ylabel("frequency shift of the wave, measured in the lattice", color=MUTED)
    ax.set_title("The rung's frequencies in the model's lattice (θ = 90°)", fontsize=10.5, color=INK, loc="left")
    ax.text(-0.5, -0.0192, "each measured frequency within 2e-8 of its prediction (RK4's own lag)", fontsize=7.5, color=MUTED)
    for k, col, name in (("90 leak J'", BLUE, "J' (no single key)"), ("90 leak key, whole flow", ORANGE, "held key with the whole rung flow")):
        t, lk = out[k][5], np.maximum(out[k][6], 1e-17); y = 10 ** np.log10(lk[-60:]).mean()
        bx.semilogy(t, lk, color=col, lw=1.6); bx.plot([t[-1] + 2], [y], marker="s", color=col, ms=5, clip_on=False); bx.text(t[-1] + 5, y, name, color=INK, fontsize=9, va="center")
    bx.set_xlim(0, T * 1.6); bx.set_ylim(1e-17, 1); bx.grid(True, color=GRID, lw=0.6); bx.set_xlabel("time", color=MUTED)
    bx.set_ylabel("part of the wave in the model's other J eigenspace", color=MUTED)
    bx.set_title("Does the wave keep its handedness? (θ = 90°, amplitude 1e-8)", fontsize=10.5, color=INK, loc="left")
    for a in (ax, bx):
        for sp in a.spines.values(): sp.set_color(GRID)
        a.tick_params(colors=MUTED, labelsize=8.5)
    fig.text(0.01, 0.01, "Exploratory, not part of the model. second_generator_test.py; the model's lattice, octonions and integrator, unchanged.", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(path, dpi=200, facecolor="white"); print("picture: %s" % path)


def main():
    keep = part_A(); out, want = part_B(keep)
    print("RESULT  " + "  ".join("%s %s" % (k, "hit" if OK[k] else "MISS") for k in ["calibration"] + sorted(k for k in OK if k != "calibration")))
    if len(sys.argv) > 1: picture(sys.argv[1], out, want)


if __name__ == "__main__":
    main()
