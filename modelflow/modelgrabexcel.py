# -*- coding: utf-8 -*-
"""
Created on Fri Feb 12 07:04:02 2016

@author: ibh

Onboarding of Excel workbooks (formerly model_Excel, which is kept as a stub).

Takes all formula's  from a excel work book and translates each to the equivalent expression.
Openpyxl reads the formulas, also repeated (shared) formulas.
Array formulas and data tables are not handled, findequations raises an error if it meets one.

:any:`grab_excel` is the time-aware version. It classifies each sheet:

**Time-based sheet**
    A header row holds consecutive periods (2020, 2021, ..., annual dates, or 2020Q1, 2020Q2, ...).
    Each row below is one variable, named by its label cell (left of the periods).
    A reference to a cell in a period column becomes ``VAR`` or ``VAR(-k)``/``VAR(+k)``,
    the lag being the period distance to the cell being defined. An absolute column
    (``$C$2``) becomes the variable at a fixed period, ``VAR(2020)``. Identical formulas
    across periods collapse to one ``FRML``; rows whose formulas differ between
    periods are reported in ``issues``. Numbers typed into a row inside the solve
    periods (history before the formulas start, or overrides) are kept with
    ``FRML <EXO>``: ``VAR_D`` is 1 in those periods and ``VAR_X`` holds the numbers.

**Non-time sheet**
    Handled cell by cell as in :any:`findequations`:
    cell ``C5`` on sheet ``Params`` becomes the variable ``_PARAMS_C5``.

A reference from a time sheet to a non-period cell (a parameter in column B, say)
becomes a scalar. It is named by the row label when the row has no period values,
otherwise ``<label>_<column>``, a defined name if the workbook has one,
or ``_<SHEET>_<cell>``. Formulas outside the period columns that refer to single
periods (a total or average column) are left out and reported.

Usage::

    g = grab_excel('model.xlsx')
    print(g.frml)          # ModelFlow business language
    g.issues               # formulas that differ across periods, unsupported functions ...
    mmodel = g.model()     # a modelclass.model instance
    res = mmodel(g.df, g.start, g.end)

Override the classification per sheet with ``sheets=``::

    grab_excel('model.xlsx', sheets={'Data': False,                      # force non-time
                                     'Macro': dict(header_row=3, label_col='A')})

The data are the values Excel saved with the workbook, so save it from Excel first.
An empty cell is NaN, not 0 as in Excel.

Also defines function used when using xlwings to automate excel.

These are used in :any:`modeldump_excel` and :any:`modelload_excel`  

Some of the docstring are not very informative, to be improved. 



"""
import datetime
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import pandas as pd
from openpyxl import load_workbook
from openpyxl.formula import Tokenizer
from openpyxl.formula.tokenizer import Token
from openpyxl.utils import get_column_letter
from openpyxl.utils import cols_from_range,rows_from_range
from openpyxl.utils import column_index_from_string, range_boundaries
from openpyxl.worksheet.formula import ArrayFormula, DataTableFormula

from pathlib import Path

import modelclass as mc

DEBUG = 0

def findequations(name):
    '''Takes all formula's  from a excel work book and translates each to the equivalent expression. 
    
        Multicell ranges are expanded to a comma separated list. \n
        The ordinary operators and the SUM function can be handled. If you need more functions. You have to impelent them in the modelclass. 
        
        In the model each cell reference is prefixed by <sheet name>_
        
        Openpyxl is the fastest library and it has a tokenizer.
        It also expands repeated (shared) formulas.

        Array formulas and data tables are not implemented, a NotImplementedError is raised.

    input:
        :name: Location of a excel sheeet
    
         
        Returns:
             :modeldic: A dictionary with formulars keyed by cell reference   
         
    '''
    outdic={}
    wb = load_workbook(name, read_only=True,data_only=False) # to read the spresdsheet first save as xml then write it again

    allsheets = wb.sheetnames
    for wsname in allsheets:
        ws=wb[wsname]

        formulacell = [c for row in ws.rows for c in row if c.value != None and c.data_type == 'f']
        for cell in formulacell:
            cellref=get_column_letter(cell.column)+str(cell.row)
            if DEBUG : print('This cell:',cellref,cell.data_type,cell.value)
            frml = cell.value
            if isinstance(frml, (ArrayFormula, DataTableFormula)):
                raise NotImplementedError(f'{wsname}!{cellref}: array formulas and data tables are not handled by modelgrabexcel')
            if frml == '=':
                raise NotImplementedError(f'{wsname}!{cellref}: openpyxl could not expand this repeated formula')
            tok=Tokenizer(frml)
            if DEBUG and False : print("\n".join("%19s%15s%9s" % (t.value, t.type, t.subtype) for t in tok.items))
            # left hand term is <worksheet>!<column><row>= 
            lhs=wstrans(wsname) + get_column_letter(cell.column)+str(cell.row)
            out=[lhs+'=']
            for t in tok.items:            
                if t.subtype == "RANGE":
                    #Find or create the sheetname  
                    sheet0 = t.value.split('!')[0] if '!' in t.value else wsname
                    sheet  =  wstrans(sheet0)
                    # print(t.value,'---->')
                    # Get all the cells in the range columwize 
                    # the nested list comprehension makes the list works for square ranges. 
                    # the split construct drops the sheet name from the range name if any 
                    thisrange=[sheet+i for subtupler in cols_from_range((t.value.split('!')[-1])) for i in subtupler]

                    # put a ',' between each element i the list 
                    thistext=','.join(thisrange)
                    #print(thisrange)
                    out=out + [thistext]
                else:
                    out.append(t.value)
            #create the equation and get rid of the !
            equation=''.join(out).replace('!','_')
            outdic[lhs]=equation
            #print(equation)
    return outdic
    
def showcells(name):
    '''Finds values in a excel workbook with a value different from 0 
    '''
    wb = load_workbook(name, read_only=True,data_only=False) # to read the spresdsheet first save as xml then write it again 
    allsheets = wb.sheetnames
    for wsname in allsheets:
        ws=wb[wsname]
        for row in ws.rows:
            for c in row:
                if c.value != None:
                    print(wsname,get_column_letter(c.column ),c.row,c.data_type,c.value)


def findvalues(name):
    '''Finds numerical values in a excel workbook with a value different from 0 
    '''
    wb = load_workbook(name, read_only=True,data_only=True) # to read the spresdsheet first save as xml then write it again 
    allsheets = wb.sheetnames
    values=[]
    for wsname in allsheets:
        ws=wb[wsname]
        twsname = wstrans(wsname)
        values+=[(twsname+get_column_letter(c.column )+str(c.row),c.value) 
           for row in ws.rows for c in row 
             if c.value != None and c.data_type == 'n' ]  
    return values 
    
def wstrans(wsname):
    'Translates workspace names'
    res = '_'+wsname.replace("'","").replace(' - ','_').replace(' ','_').replace('-','_')+'_'
    return res.upper() 

def findcoordinates(name):
    '''Finds the cell references matching the codes in a LCR workbook from EBA 
    
    This is needed for the mapping of the raw data to the excel cell refereces. 
    
    input:
        :name: Location of a excel sheeet
    
    returns:
        :coldf: Dataframe with mapping between excel column and EBA columns_code
        :rowdf: Dataframe with row with mapping between excel row and EBS data row_code
    '''
    wb = load_workbook(name, read_only=True,data_only=True) # to read the spresdsheet first save as xml then write it again 
    allsheets = wb.sheetnames
    
    colcodes=[]
    rowcodes=[]
    
    for wsname in allsheets:
        ws=wb[wsname]
        try:
        #find the anchor for the row and columns id, the first 
            cell = [c for row in ws.rows for c in row if c.value and c.data_type == 's' and 'Row'== c.value][0]  
            # find the numeric values in the column below the anchor, only the digits and remenber python index starts with 0 while excels index starts with 1 
     
            rowcodes += [(wsname , c.value , c.row ) for r in ws.rows for c in r  
                        if c.value and c.column == cell.column and c.row > cell.row and 
                              ( c.data_type == 'n' or (c.data_type == 's' and c.value.isdigit()) )]
            
    #         finds the numeric values in the row at the right of the anchor. 
            # c.rows returns a generator (probably because te potential for a huge number) therefor the list(c.rows)
            colcodes += [(wsname , c.value , get_column_letter(c.column ) )  for c in list(ws.rows)[cell.row-1] 
                        if c.value and c.column > cell.column and (c.data_type == 'n' or (c.data_type == 's' and c.value.isdigit()))] 
        except:  # Ok this ws did not have an ancor cell 
            pass
    coldf = pd.DataFrame(colcodes,columns=['sheet','colcode','col'])
    rowdf = pd.DataFrame(rowcodes,columns=['sheet','rowcode','row'])
    return coldf,rowdf

def getexcelmodel(name):
    ''' Creates a model instance from a excel sheet
    SUM is replaced by SUM_EXCEL which is a function in the modelclass 
    
    In the excel formulars this function accepts ordinary operators and SUM in excel sheets 
    
    input:
        :name: Location of a excel sheeet
    
    returns:
        :model: A model instance with the formulars of the excel sheet
        :para: A list of values in the sheet which matches exogeneous variables in the model 

    '''
    modelname = Path(name).stem
    eqdic   = findequations(name)
    eqdic2  = {i : eq.replace('SUM(','SUM_EXCEL(')  for i,eq in eqdic.items()}                
    fdic    = {i : 'Frml xx '+eqdic2[i] + r' $ ' for i,eq in eqdic2.items()}                
    f       = '\n'.join([eq for i,eq in fdic.items()])                
    _mmodel=mc.model(f,modelname=modelname)               
    zz = findvalues(name)
    para = [z for z in zz if z[0] in _mmodel.exogene]   # find all values which match a exogeneous variable in model
    return _mmodel,para

#%% time-aware grab: one variable per row, period columns become lags

# Excel function -> ModelFlow function. Anything not listed is passed through and
# reported in issues unless it is in KNOWN_FUNCS.
FUNCMAP = {'SUM': 'SUM_EXCEL', 'LN': 'LOG'}
KNOWN_FUNCS = {'SUM_EXCEL', 'LOG', 'EXP', 'ABS', 'MIN', 'MAX', 'SQRT'}

_PERIOD_RE = re.compile(r'^(\d{4})(?:([QqMm])(\d{1,2}))?$')
_NEXT_RE = re.compile(r'^=\s*\$?([A-Z]{1,3})\$?(\d+)\s*\+\s*1\s*$')


def _as_period(v):
    """Return a normalised period (int year or 'YYYYQn'/'YYYYMn') or None. A date is its year."""
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, datetime.date):
        return v.year
    if isinstance(v, (int, float)):
        return int(v) if float(v).is_integer() and 1800 <= v <= 2200 else None
    if isinstance(v, str):
        m = _PERIOD_RE.match(v.strip())
        if m:
            return int(m[1]) if not m[2] else f'{m[1]}{m[2].upper()}{int(m[3])}'
    return None


def _ordinal(p):
    """Integer position of a period so that lag = ordinal difference."""
    if isinstance(p, int):
        return p
    m = _PERIOD_RE.match(p)
    year, freq, sub = int(m[1]), m[2], int(m[3])
    return year * (4 if freq == 'Q' else 12) + sub - 1


def _freq(p):
    return 'A' if isinstance(p, int) else p[4]


def _period_index(periods):
    if all(isinstance(p, int) for p in periods):
        return pd.Index(periods)
    return pd.PeriodIndex([p.replace('M', '-') if 'M' in p else p for p in periods],
                          freq='Q' if 'Q' in periods[0] else 'M')


def _fixed_text(p):
    """A period as written in a fixed-period reference: X(2020), X('2020Q1'), X('2020-01')"""
    return str(p) if isinstance(p, int) else f"'{_period_index([p])[0]}'"


@dataclass
class TimeLayout:
    sheet: str
    header_row: int
    periods: dict            # column index -> period
    label_col: int
    labels: dict = field(default_factory=dict)   # row -> variable name


def _header_periods(ws_v, ws_f, row, maxcol):
    """Periods in one row: cached values first, then '=prev+1' chains."""
    out = {}
    for col in range(1, maxcol + 1):
        p = _as_period(ws_v.cell(row, col).value)
        if p is None:
            p = _as_period(ws_f.cell(row, col).value)
        if p is None:
            f = ws_f.cell(row, col).value
            m = _NEXT_RE.match(f) if isinstance(f, str) else None
            if m and int(m[2]) == row:
                prev = out.get(column_index_from_string(m[1]))
                if isinstance(prev, int):
                    p = prev + 1
        if p is not None:
            out[col] = p
    return out


def _longest_run(periods, min_periods):
    """Longest run of adjacent columns with consecutive periods."""
    best, run = [], []
    for col in sorted(periods):
        p = periods[col]
        if run and col == run[-1][0] + 1 and _freq(p) == _freq(run[-1][1]) \
                and _ordinal(p) == _ordinal(run[-1][1]) + 1:
            run.append((col, p))
        else:
            run = [(col, p)]
        if len(run) > len(best):
            best = list(run)
    return dict(best) if len(best) >= min_periods else None


def _clean_name(s):
    name = re.sub(r'[^A-Za-z0-9_]+', '_', str(s).strip()).strip('_').upper()
    return f'_{name}' if name[:1].isdigit() else name


def detect_time_layout(ws_v, ws_f, header_row=None, label_col=None, min_periods=3, scan_rows=30):
    """Return a TimeLayout for a time-based sheet, or None."""
    maxcol = ws_f.max_column
    rows = [header_row] if header_row else range(1, min(ws_f.max_row, scan_rows) + 1)
    for r in rows:
        run = _longest_run(_header_periods(ws_v, ws_f, r, maxcol), min_periods)
        if run:
            break
    else:
        return None
    first = min(run)

    # label column: the column left of the periods with most strings below the header
    if label_col is None:
        if first == 1:
            return None                      # no room for labels left of the periods
        counts = Counter(c.column for row in ws_f.iter_rows(min_row=r + 1, max_col=first - 1)
                         for c in row if isinstance(c.value, str) and not c.value.startswith('='))
        if not counts:
            return None
        label_col = counts.most_common(1)[0][0]
    elif isinstance(label_col, str):
        label_col = column_index_from_string(label_col)

    lay = TimeLayout(ws_f.title, r, run, label_col)
    seen = Counter()
    for row in range(r + 1, ws_f.max_row + 1):
        lab = ws_f.cell(row, label_col).value
        if isinstance(lab, str) and lab.strip() and not lab.startswith('='):
            name = _clean_name(lab)
            seen[name] += 1
            lay.labels[row] = name if seen[name] == 1 else f'{name}_{row}'
    return lay


@dataclass
class GrabbedExcel:
    frml: str
    df: pd.DataFrame
    layouts: dict
    issues: list
    start: object = None
    end: object = None
    equations: dict = field(default_factory=dict)   # lhs -> rhs (before <EXO>)

    def model(self, modelname='excel', **kwargs):
        '''kwargs go to modelclass.model, e.g. funks=[log10] for user functions'''
        return mc.model(self.frml, modelname=modelname, **kwargs)


def grab_excel(name, sheets=None, min_periods=3, prefix_clash=True):
    """Grab formulas and data from a workbook. See the module docstring.

    Args:
        name: the workbook (.xlsx)
        sheets: per sheet False (not a time sheet) or a dict with header_row= and label_col=
        min_periods: the fewest consecutive periods in a header row
        prefix_clash: a label used on several time sheets is prefixed by the sheet name

    Returns:
        GrabbedExcel with frml, df, start, end, issues, layouts and equations
    """
    sheets = sheets or {}
    wb_f = load_workbook(name, data_only=False)
    wb_v = load_workbook(name, data_only=True)
    issues = []

    # ---- classify sheets
    layouts = {}
    for ws in wb_f.worksheets:
        opt = sheets.get(ws.title, {})
        if opt is False:
            continue
        opt = opt if isinstance(opt, dict) else {}
        lay = detect_time_layout(wb_v[ws.title], ws, min_periods=min_periods, **opt)
        if lay:
            layouts[ws.title] = lay
    freqs = {lay.sheet: _freq(next(iter(lay.periods.values()))) for lay in layouts.values()}
    if len(set(freqs.values())) > 1:
        raise ValueError(f'The time sheets have different frequencies {freqs}; grab one frequency '
                         'at a time, leave the others out with sheets={name: False}')

    # same label on two sheets -> prefix with sheet name
    if prefix_clash:
        owners = defaultdict(set)
        for lay in layouts.values():
            for n in lay.labels.values():
                owners[n].add(lay.sheet)
        for lay in layouts.values():
            lay.labels = {r: (wstrans(lay.sheet) + n if len(owners[n]) > 1 else n)
                          for r, n in lay.labels.items()}

    # single-cell defined names
    defnames, namedest = {}, {}
    try:
        for dname, dn in wb_f.defined_names.items():
            for s, coord in dn.destinations:
                if ':' not in coord:
                    col, row = range_boundaries(coord.replace('$', ''))[:2]
                    defnames[(s, col, row)] = _clean_name(dname)
                    namedest[_clean_name(dname)] = (s, col, row)
    except Exception:
        pass

    def has_period_values(lay, row):
        ws = wb_f[lay.sheet]
        return any(ws.cell(row, c).value is not None for c in lay.periods)

    scalars = {}   # name -> (sheet, col, row)
    maxlag = [0]
    fixed = set()  # periods referred to as fixed periods

    def cells(value, sheet, where):
        '''The cells of a range token as (sheet, col, row, absolute column), None for a defined
        name which is not a single cell'''
        if '!' in value:
            s, rng = value.rsplit('!', 1)
            s = s.strip("'")
        else:
            s, rng = sheet, value
        try:
            c1, r1, c2, r2 = range_boundaries(rng.replace('$', ''))
        except ValueError:                       # a defined name
            dest = namedest.get(_clean_name(rng))
            return [dest + (True,)] if dest else None
        if None in (c1, r1, c2, r2):
            raise NotImplementedError(f'{where}: whole column or row references like {value} are not handled')
        absolute = c1 == c2 and all(p.startswith('$') for p in rng.split(':'))
        return [(s, c, r, absolute) for c in range(c1, c2 + 1) for r in range(r1, r2 + 1)]

    def ref_name(sheet, col, row, lhs_ord, absolute=False):
        lay = layouts.get(sheet)
        if lay and col in lay.periods and row in lay.labels and lhs_ord is not None:
            per = lay.periods[col]
            if absolute:
                fixed.add(per)
                return f'{lay.labels[row]}({_fixed_text(per)})'
            lag = _ordinal(per) - lhs_ord
            maxlag[0] = max(maxlag[0], -lag)
            return lay.labels[row] if lag == 0 else f'{lay.labels[row]}({lag:+d})'
        if (sheet, col, row) in defnames:
            n = defnames[(sheet, col, row)]
        elif lay and row in lay.labels:
            n = lay.labels[row] if not has_period_values(lay, row) \
                else f'{lay.labels[row]}_{get_column_letter(col)}'
        else:
            n = wstrans(sheet) + get_column_letter(col) + str(row)
        scalars[n] = (sheet, col, row)
        return n

    def translate(frml, sheet, lhs_ord, where):
        out = []
        for t in Tokenizer(frml).items:
            if t.type == Token.OPERAND and t.subtype == Token.RANGE:
                refs = cells(t.value, sheet, where)
                if refs is None:
                    issues.append(f'{where}: the defined name {t.value} is not a single cell, it has no data')
                    out.append(_clean_name(t.value))
                else:
                    out.append(','.join(ref_name(s, c, r, lhs_ord, a) for s, c, r, a in refs))
            elif t.type == Token.FUNC and t.subtype == Token.OPEN:
                f = t.value[:-1].upper()
                if f in ('LOG', 'LOG10'):
                    issues.append(f'{where}: Excel {f} is base 10, ModelFlow LOG is natural; rewrite with LN')
                f = FUNCMAP.get(f, f)
                if f not in KNOWN_FUNCS:
                    issues.append(f'{where}: {f} is not a ModelFlow function, supply it with model(funks=[...])')
                out.append(f + '(')
            elif t.type == Token.OP_IN and t.value == '^':
                out.append('**')
            elif t.type == Token.OP_POST and t.value == '%':
                out.append('/100')
            elif t.type == Token.WSPACE:
                continue
            else:
                out.append(t.value)
        return ''.join(out)

    def formula_of(cell, where):
        v = cell.value
        if isinstance(v, (ArrayFormula, DataTableFormula)):
            raise NotImplementedError(f'{where}: array formulas and data tables are not handled')
        if v == '=':
            raise NotImplementedError(f'{where}: openpyxl could not expand this repeated formula')
        return v if cell.data_type == 'f' else None

    def scalar_equation(cell, sheet):
        '''A formula outside the period columns. One refering to single periods of a time
        sheet (a total or average column) is left out, a reference to its cell is data.'''
        where = f'{sheet}!{cell.coordinate}'
        f = formula_of(cell, where)
        if not f:
            return
        for t in Tokenizer(f).items:
            if t.type == Token.OPERAND and t.subtype == Token.RANGE:
                for s, c, r, _ in cells(t.value, sheet, where) or []:
                    lay = layouts.get(s)
                    if lay and c in lay.periods and r in lay.labels:
                        issues.append(f'{where}: refers to single periods of {lay.labels[r]} '
                                      '(a total or average?), left out of the model')
                        return
        lhs = ref_name(sheet, cell.column, cell.row, None)
        equations[lhs] = translate(f, sheet, None, where)

    # ---- equations
    equations = {}
    typed = {}                    # time variable -> periods with a number typed in
    first_formula_period = []
    for ws in wb_f.worksheets:
        lay = layouts.get(ws.title)
        if lay:
            for row, var in lay.labels.items():
                rhs_by_period = {}
                for col, per in lay.periods.items():
                    where = f'{ws.title}!{get_column_letter(col)}{row}'
                    cell = ws.cell(row, col)
                    f = formula_of(cell, where)
                    if f:
                        rhs_by_period[per] = translate(f, ws.title, _ordinal(per), where)
                    elif cell.data_type == 'n' and cell.value is not None:
                        typed.setdefault(var, []).append(per)
                if not rhs_by_period:
                    continue                                    # exogenous row
                variants = Counter(rhs_by_period.values())
                rhs = variants.most_common(1)[0][0]
                if len(variants) > 1:
                    differ = [p for p, r in rhs_by_period.items() if r != rhs]
                    issues.append(f'{ws.title} row {row} ({var}): formula differs in periods {differ}; '
                                  f'used {var} = {rhs}')
                equations[var] = rhs
                first_formula_period.append(min(rhs_by_period, key=_ordinal))
            for row in ws.iter_rows(min_row=lay.header_row + 1):
                for c in row:
                    if c.column not in lay.periods and c.column != lay.label_col:
                        scalar_equation(c, ws.title)
        else:
            for row in ws.iter_rows():
                for c in row:
                    scalar_equation(c, ws.title)

    # ---- periods: the first period where formulas exist and all lags are inside the data
    allper = sorted({p for lay in layouts.values() for p in lay.periods.values()}, key=_ordinal)
    if allper:
        index = _period_index(allper)
        pos = {p: i for i, p in enumerate(allper)}
    else:
        index, pos = pd.Index([0]), {}
    start = start_ord = None
    if first_formula_period:
        start_ord = max(_ordinal(min(first_formula_period, key=_ordinal)), _ordinal(allper[0]) + maxlag[0])
        ordinals = [_ordinal(p) for p in allper]
        if start_ord not in ordinals:
            raise ValueError(f'The longest lag ({maxlag[0]} periods) leaves no period to solve in {allper[0]} to {allper[-1]}')
        start = index[ordinals.index(start_ord)]
    end = index[-1] if allper else None
    inside = sorted((p for p in fixed if start_ord is not None and _ordinal(p) >= start_ord), key=_ordinal)
    if inside:
        issues.append(f'Fixed periods {inside} are inside the solve periods; only the stacked solvers '
                      "accept that, solve with solver='newtonstack_ng' or start after them")

    # numbers typed in the solve periods of a row with formulas are kept with <EXO>
    exo = {var: [p for p in pers if _ordinal(p) >= start_ord]
           for var, pers in typed.items() if var in equations}
    exo = {var: pers for var, pers in exo.items() if pers}
    if exo:
        issues.append(f'Numbers typed in the solve periods are kept with <EXO> (_D=1, _X=number) for: {", ".join(exo)}')

    frml = '\n'.join(f'FRML <EXO> {lhs} = ({rhs})*(1-{lhs}_D)+{lhs}_X*{lhs}_D $' if lhs in exo
                     else f'FRML <> {lhs} = {rhs} $' for lhs, rhs in equations.items())

    # ---- data
    def number(v):
        return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    data = {}
    for lay in layouts.values():
        ws = wb_v[lay.sheet]
        for row, var in lay.labels.items():
            vals = [None] * len(index)
            for col, per in lay.periods.items():
                vals[pos[per]] = number(ws.cell(row, col).value)
            if any(v is not None for v in vals):
                data[var] = vals
            if var in exo:
                data[var + '_X'] = [0.0 if v is None else v for v in vals]   # NaN*0 is NaN
                data[var + '_D'] = [1.0 if p in exo[var] else 0.0 for p in allper]
    for n, (s, col, row) in scalars.items():
        v = wb_v[s].cell(row, col).value
        if v is None:                             # no cached value: take the constant if any
            v = wb_f[s].cell(row, col).value
        data[n] = [number(v)] * len(index)
    df = pd.DataFrame(data, index=index, dtype=float)

    return GrabbedExcel(frml, df, layouts, list(dict.fromkeys(issues)), start, end, equations)

#%% now functions related to running xlsheets


def indextrans(index):
    '''
    Transforms a period index to excel acceptable datatype 
    
    
    '''    
    out = [i.year if type(index) == pd.core.indexes.period.PeriodIndex 
                     else int(i) for i in index]
    return out 

def df_to_sheet(name,df,wb,after=None):
    '''
    Dataframe to sheet 

    Args:
        name (TYPE): DESCRIPTION.
        df (TYPE): DESCRIPTION.
        wb (TYPE): DESCRIPTION.
        after (TYPE, optional): DESCRIPTION. Defaults to None.

    Returns:
        sht (TYPE): DESCRIPTION.

    '''
    try:
        wb.sheets[name].delete()
    except:
        pass  
    
    try:
        sht = wb.sheets.add(name,after=after)
    except Exception as e :
        print('no sheet added',str(e))
    df_ = df.copy()
    df_.index = indextrans(df.index)
    sht.range('A1').value = df_.T
    active_window = wb.app.api.ActiveWindow
    active_window.FreezePanes = False
    active_window.SplitColumn = 1
    active_window.SplitRow = 1
    active_window.FreezePanes = True
    sht.autofit(axis="columns")
    sht[(2,25)].select()
    return sht

def obj_to_sheet(name,obj,wb,after=None):
    '''
    An python object to sheet

    Args:
        name (TYPE): DESCRIPTION.
        obj (TYPE): DESCRIPTION.
        wb (TYPE): DESCRIPTION.
        after (TYPE, optional): DESCRIPTION. Defaults to None.

    Returns:
        None.

    '''
    # breakpoint()
    try:
        wb.sheets[name].delete()
    except:
        pass
    
    try:
        sht = wb.sheets.add(name,after=after)
    except Exception as e:
        print(str(e))
        print('no sheet added ')
    sht.range('A1').value=obj
    

def sheet_to_df(wb,name):
    '''
    Sheet to df

    Args:
        wb (TYPE): DESCRIPTION.
        name (TYPE): DESCRIPTION.

    Returns:
        df (TYPE): DESCRIPTION.

    '''
    df = wb.sheets[name].range('A1').options(pd.DataFrame, expand='table').value.T
    df.index = indextrans(df.index)
    return df 

def sheet_to_dict(wb,name,integers=None):
    ''' transform the named sheet to a python dict. If we need a integer it has to be in the integer set'''
    
    integers_ = {'max_iterations'} if isinstance(None,type(None)) else integers 
    try:
        out = wb.sheets[name].range('A1').options(dict,expand='table').value
        out2 = {k : int(v) if k in integers_ else v for k,v in out.items()}
    except:
        out2={}
    return out2
         



    
if __name__ == '__main__':
    # the workbook is made by modeltest/excel/excel_time_test.py
    testxls = Path(__file__).parent / 'modeltest' / 'excel' / 'time_test.xlsx'
    g = grab_excel(testxls)
    print(g.frml)
    print('\n'.join(g.issues))
    mmodel = g.model()
    res = mmodel(g.df, g.start, g.end, silent=1)
    print(res.loc[:, list(g.equations)])
