# -*- coding: utf-8 -*-
"""Smoke test of modelfactorize.weak_directions and model_weak_directions (needs pypardiso).
FRB/US MCE (modeltest/data/frbusmcetest.pcim, SuperLU) was checked by hand: 2 s, direction 0 is ZEH.

A near-duplicate equation and a near-duplicate variable are planted in a random sparse matrix; the smallest
singular value must agree with a dense SVD and the planted entries must carry the weight. Then a small
forward-looking model with two nearly equal equations is solved with newtonstack_ng and factorizer 'normal'.

Run from the modelflow folder:  python modeltest/weak_directions_test.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sps

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import modelfactorize as mf                                          # noqa: E402
from modelclass import model                                         # noqa: E402

results = {}


def check(name, ok, detail=''):
    results[name] = ok
    print(f"{'ok  ' if ok else 'FAIL'} {name:55} {detail}", flush=True)


NPER, NVAR = 20, 100
N = NPER * NVAR
ROWS = [(p, f'E{i}') for p in range(NPER) for i in range(NVAR)]
COLS = [(p, f'V{i}') for p in range(NPER) for i in range(NVAR)]


def base():
    rng = np.random.default_rng(1)
    A = sps.random(N, N, density=5 / N, random_state=2, format='lil')
    A.setdiag(-1.0 - rng.random(N))
    return A


def run(A):
    A = A.tocsr()
    solve = mf.make_solver(A, 'normal')
    wd = mf.weak_directions(solve, k=2, rows=ROWS, cols=COLS)
    o = solve.__self__
    dense = np.sort(np.linalg.svd((sps.diags(o.dr) @ A @ sps.diags(o.dc)).toarray(), compute_uv=False))
    return wd, dense


#%% equation E42 in period 5 is 3 x E17 plus a little noise
A = base()
r1, r2 = 5 * NVAR + 17, 5 * NVAR + 42
A[r2, :] = A[r1, :] * 3.0
for j in (11, 742, 1333):
    A[r2, j] += 1e-5
A[100, r2] = 0.7                       # column 542 keeps entries in other rows
A[1700, r2] = -0.4
wd, dense = run(A)
top = wd.table(0, 'equations', by=None, top=2)
check('row defect: sigma as dense SVD', np.allclose(wd.sigma, dense[:2], rtol=1e-5), f'{wd.sigma} {dense[:2]}')
check('row defect: E17 and E42 in period 5', set(zip(top.per, top.name)) == {(5, 'E17'), (5, 'E42')}
      and top.weight.sum() > 0.99, str(top[['per', 'name', 'weight']].values.tolist()))

#%% variable V60 in period 12 enters as 2 x V9
A = base().tocsc().tolil()
c1, c2 = 12 * NVAR + 9, 12 * NVAR + 60
A[:, c2] = A[:, c1] * 2.0
for i in (13, 777, 1444):
    A[i, c2] += 1e-5
wd, dense = run(A)
top = wd.table(0, 'variables', by=None, top=2)
check('column defect: sigma as dense SVD', np.allclose(wd.sigma, dense[:2], rtol=1e-5), f'{wd.sigma} {dense[:2]}')
check('column defect: V9 and V60 in period 12', set(zip(top.per, top.name)) == {(12, 'V9'), (12, 'V60')}
      and top.weight.sum() > 0.99, str(top[['per', 'name', 'weight']].values.tolist()))

#%% a matrix and a pardiso solve function are accepted too, and a SuperLU (LU of J, no new factorization)
import scipy.sparse.linalg as spl                                    # noqa: E402
wd2 = mf.weak_directions(A.tocsr(), k=1)
wd3 = mf.weak_directions(mf.make_solver(A.tocsr(), 'pardiso'), k=1)
check('matrix and pardiso input', np.allclose([wd2.sigma[0], wd3.sigma[0]], dense[0], rtol=1e-5))
lu = spl.splu(A.tocsc())
wd4 = mf.weak_directions(A.tocsr(), k=2, rows=ROWS, cols=COLS, lu=lu)
top = wd4.table(0, 'variables', by=None, top=2)
check('SuperLU: sigma as dense SVD, same variables', np.allclose(wd4.sigma, dense[:2], rtol=1e-5)
      and set(zip(top.per, top.name)) == {(12, 'V9'), (12, 'V60')} and wd4.residual.max() < 1e-4,
      f'{wd4.sigma} {wd4.method}')
wd5 = mf.weak_directions(A.tocsr(), k=1, lu=lu.solve)
check('SuperLU given as its solve method', np.allclose(wd5.sigma[0], dense[0], rtol=1e-5))

#%% a stacked model: AA and BB are nearly the same equation
m = model('''
FRML <> C = 0.5*C(+1) + 0.4*Y $
FRML <> Y = C + I + G $
FRML <> I = 0.2*Y(-1) + 0.1*Y $
FRML <> AA = BB + 1 $
FRML <> BB = (AA - 1)/(1 - 1e-6) + 0.1*G $
''')
df = pd.DataFrame({'C': 1.0, 'Y': 3.0, 'I': 0.5, 'G': 1.0, 'AA': 1.0, 'BB': 0.0}, index=range(2000, 2031))
m(df, 2001, 2029, solver='newtonstack_ng', silent=1, ljit=False, factorizer={'method': 'normal'},
  max_iterations=20, reset_options=True)
wd = mf.model_weak_directions(m, k=1)
eq = wd.table(0, 'equations')
var = wd.table(0, 'variables')
check('model: AA and BB carry direction 0', set(eq.index[:2]) == {'AA', 'BB'} and eq.weight.iloc[:2].sum() > 0.99
      and set(var.index[:2]) == {'AA', 'BB'}, str(eq.weight.head(3).round(4).to_dict()))
check('model: labels are (period, name)', wd.equations.per.between(2001, 2029).all())
print(wd)

#%% the same model with the default factorizer (SuperLU): the LU the solver keeps is used
m(df, 2001, 2029, solver='newtonstack_ng', silent=1, ljit=False, factorizer=None, max_iterations=20,
  reset_options=True, newton_reset=1)
wd_lu = mf.model_weak_directions(m, k=1)
check('model, SuperLU: same direction and sigma', wd_lu.method.startswith('LU')
      and set(wd_lu.table(0, 'equations').index[:2]) == {'AA', 'BB'}
      and np.isclose(wd_lu.sigma[0], wd.sigma[0], rtol=1e-4), f'{wd_lu.sigma[0]:.4g} {wd.sigma[0]:.4g}')

print(f'\n{sum(results.values())} of {len(results)} checks ok')
if not all(results.values()):
    sys.exit(1)
