# -*- coding: utf-8 -*-
"""
Test of modelgrabexcel.grab_excel, the time-aware Excel grab.

Builds a small workbook with openpyxl, grabs it and solves it. The workbook has
- a header row made as a =C1+1 chain
- lags (GDP), a parameter in a non-period column (GROWTH), a reference to another
  sheet (_PARAMS_B2) and a defined name (DEPR)
- an absolute reference to the base year, $C$2 -> GDP(2020)
- typed-in history in 2021 for GDP while the formulas start in 2022 -> <EXO>
- a summary column, =AVERAGE(C2:H2), which is left out

openpyxl does not calculate, so formula cells have no saved values; the test only
relies on typed-in numbers. Run with python excel_time_test.py or cell by cell.
"""
#%% build the workbook
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1]))

import numpy as np
from openpyxl import Workbook
from openpyxl.workbook.defined_name import DefinedName

import modelgrabexcel as me

xl = here / 'time_test.xlsx'
cols = 'CDEFGH'
years = list(range(2020, 2026))

wb = Workbook()
ws = wb.active
ws.title = 'Macro'
ws['A1'] = 'Variable'
ws['C1'] = 2020
for prev, c in zip(cols, cols[1:]):
    ws[f'{c}1'] = f'={prev}1+1'
ws['A2'] = 'GDP';         ws['C2'] = 100; ws['D2'] = 101      # 2021 typed in
ws['A3'] = 'Consumption'
ws['A4'] = 'Capital';     ws['C4'] = 50
ws['A5'] = 'growth';      ws['B5'] = 0.02
ws['A6'] = 'Tax rate'
ws['A7'] = 'Tax'
ws['A8'] = 'Index'
ws['A9'] = 'Depreciation'
for prev, c in zip(' ' + cols, cols):
    ws[f'{c}3'] = f'=0.6*{c}2'
    ws[f'{c}6'] = 0.3
    ws[f'{c}7'] = f'={c}6*{c}2'
    ws[f'{c}8'] = f'={c}2/$C$2*100'
    ws[f'{c}9'] = f'=depr*{c}2'
    if c != 'C':
        ws[f'{c}4'] = f'={prev}4*Params!$B$2+{prev}2*0.1'
    if c not in 'CD':
        ws[f'{c}2'] = f'={prev}2*(1+$B$5)'
ws['I1'] = 'Average'
ws['I2'] = '=AVERAGE(C2:H2)'

p = wb.create_sheet('Params')
p['A2'] = 'retention'; p['B2'] = 0.9
p['A3'] = 'depreciation rate'; p['B3'] = 0.05
wb.defined_names['depr'] = DefinedName('depr', attr_text='Params!$B$3')
wb.save(xl)

#%% grab and solve
g = me.grab_excel(xl)
print(g.frml)
print('\n'.join(g.issues))
mmodel = g.model()
res = mmodel(g.df, g.start, g.end, silent=1)
print(res.loc[:, ['GDP', 'CONSUMPTION', 'CAPITAL', 'TAX', 'INDEX', 'DEPRECIATION']])

#%% check against the numbers computed by hand
gdp = {2020: 100.0, 2021: 101.0}
for y in years[2:]:
    gdp[y] = gdp[y - 1] * 1.02
cap = {2020: 50.0}
for y in years[1:]:
    cap[y] = cap[y - 1] * 0.9 + gdp[y - 1] * 0.1
solve = years[1:]                                    # start is 2021 (one lag)

assert g.start == 2021 and g.end == 2025, (g.start, g.end)
assert 'FRML <EXO> GDP' in g.frml
assert 'GDP(2020)' in g.equations['INDEX']
assert 'AVERAGE' not in g.frml and any(i.startswith('Macro!I2') and 'left out' in i for i in g.issues)
assert 'DEPR' in g.df.columns and g.df.loc[2020, 'DEPR'] == 0.05
assert not any('differs' in i for i in g.issues), g.issues

expect = {'GDP': gdp,
          'CONSUMPTION': {y: 0.6 * gdp[y] for y in solve},
          'CAPITAL': cap,
          'TAX': {y: 0.3 * gdp[y] for y in solve},
          'INDEX': {y: gdp[y] / 100 * 100 for y in solve},
          'DEPRECIATION': {y: 0.05 * gdp[y] for y in solve}}
for var, values in expect.items():
    for y in solve:
        assert np.isclose(res.loc[y, var], values[y]), (var, y, res.loc[y, var], values[y])
print('excel_time_test passed')
