#!/usr/bin/env python3
"""
two_key_moves_check.py -- EXPLORATORY, for CHECK_IN.md; not a test of the model and no prediction. Known algebra (Spin(6) = SU(4)), checked.

In four_wheels_test.py, with one key of the 8-part numbers held, the moves are that key alone and moves by two of the other keys at a time. Are these the model's J-compatible
turnings at D8? The octonions, J = L_e1 and u(4) are taken from the model's own script, 04_scripts/session/d8_passivity_targets.py.
usage: python3 two_key_moves_check.py
"""
import importlib.util, itertools
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location("d8", Path(__file__).resolve().parent.parent / "04_scripts/session/d8_passivity_targets.py"); d8 = importlib.util.module_from_spec(spec); spec.loader.exec_module(d8)
L, J, OTHER = d8.L, d8.J, range(2, 8)                                           # e1 is the held key
two = [L[a] @ L[b] for a, b in itertools.combinations(OTHER, 2)]
print("moves by two keys other than the held one: %d; each turns without stretching (antisymmetric) to %.0e; each commutes with J to %.0e" % (len(two), max(np.abs(m + m.T).max() for m in two), max(np.abs(m @ J - J @ m).max() for m in two)))
print("a single other key commutes with J? smallest |[L_a, J]| = %.2f, so no" % min(np.linalg.norm(L[a] @ J - J @ L[a]) for a in OTHER))
u4 = d8.basis_of([lambda M: M + M.T, lambda M: d8.comm(M, J)]); moves = np.array([m.ravel() for m in two] + [J.ravel()])
print("the %d two-key moves and the held key together span %d dimensions; the model's J-compatible turnings, u(4): %d; together: %d, so they are the same space"
      % (len(two), np.linalg.matrix_rank(moves, 1e-10), len(u4), np.linalg.matrix_rank(np.vstack([moves, u4]), 1e-10)))
