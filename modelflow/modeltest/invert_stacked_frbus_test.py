"""
model.invert with stacked=True (modelinvert.targets_instruments_stacked) on FRB/US MCE
(modeltest/data/frbusmcetest.pcim, solved 2020q1-2120q4 with newtonstack_ng).

For each case the instruments found are put into the baseline and the model is solved again over the whole
span: the targets must be met in that fresh solve. The period-by-period search (stacked=False) is run for
comparison; it ignores that instruments in later periods are anticipated, so its fresh solve misses.

A  RFF +1 in 2021-2022 with the policy rule add-factor RFFINTAY_AERR
B  LUR -0.2 in 2022 with RFFINTAY_AERR 4 quarters before (delay=4)
C  RFF +0.5 and EGFE +2% in 2021 with RFFINTAY_AERR and EGFE_AERR (two targets, two instruments)
D  EGFE +2% in 2021 with EGFE_AERR, the last change carried to the later periods (varimpulse=False)
"""
#%% setup
import time
from pathlib import Path

import pandas as pd

try:
    MODELTEST = Path(__file__).resolve().parent
except NameError:
    MODELTEST = Path(r"C:\modelflow2\modelflow\modeltest")

from modelclass import model

TOL = 1e-3
opts = dict(nonlin=15, max_iterations=300, nljit=0, chunk=30, stringjit=True, diff_ng=1, ljit=False, silent=1)
solveopt = dict(solver='newtonstack_ng', **opts)

m, basedf = model.modelload(str(MODELTEST / 'data' / 'frbusmcetest.pcim'), run=0)
base = m(basedf, **solveopt)
P = lambda start, end: base.loc[start:end].index

cases = {
    'A': (pd.DataFrame({'RFF': base.loc[P('2021q1', '2022q4'), 'RFF'] + 1}),
          [('RFFINTAY_AERR', 0.1)], dict(varimpulse=True)),
    'B': (pd.DataFrame({'LUR': base.loc[P('2022q1', '2022q4'), 'LUR'] - 0.2}),
          [('RFFINTAY_AERR', 0.1)], dict(varimpulse=True, delay=4)),
    'C': (pd.DataFrame({'RFF': base.loc[P('2021q1', '2021q4'), 'RFF'] + 0.5,
                        'EGFE': base.loc[P('2021q1', '2021q4'), 'EGFE'] * 1.02}),
          [('RFFINTAY_AERR', 0.1), ('EGFE_AERR', 0.01)], dict(varimpulse=True)),
    'D': (pd.DataFrame({'EGFE': base.loc[P('2021q1', '2021q4'), 'EGFE'] * 1.02}),
          [('EGFE_AERR', 0.01)], dict(varimpulse=False)),
}

#%% run
rows = []
for name, (targets, instruments, kw) in cases.items():
    tv = list(targets.columns)
    ivars = [v for v, _ in instruments]
    for stacked in (True, False):
        t0 = time.perf_counter()
        res = m.invert(base, targets, instruments, stacked=stacked, defaultconv=1e-4, maxiter=30,
                       progressbar=False, solveopt=solveopt, **kw)
        seconds = time.perf_counter() - t0
        fresh = base.copy()
        fresh[ivars] = res[ivars]
        again = m(fresh, **solveopt)
        rows.append(dict(case=name, stacked=stacked, seconds=seconds,
                         miss=(targets[tv] - res.loc[targets.index, tv]).abs().max().max(),
                         miss_fresh=(targets[tv] - again.loc[targets.index, tv]).abs().max().max(),
                         cond=m.t_i.cond if stacked else float('nan')))
        print(rows[-1])

table = pd.DataFrame(rows).set_index(['case', 'stacked'])
print(table)
bad = table.xs(True, level='stacked').query('miss_fresh > @TOL')
assert bad.empty, f'stacked invert misses the targets in a fresh solve:\n{bad}'
print('OK: the stacked search meets the targets in a fresh full solve in all cases')
