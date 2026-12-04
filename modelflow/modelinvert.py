# -*- coding: utf-8 -*-
"""
Created on Thu Sep 21 12:41:10 2017

@author: IBH

    Class to handle general target/instrument problems. 
    
    Number of targets should be equal to number of instruments 
    
    An instrument can comprice of severeral variables 
    instruments are inputtet as a list of instruments

"""

import pandas as pd
import numpy as np 
from tqdm.auto import tqdm


from modelhelp import update_var


class targets_instruments():
    ''' Class to handle general target/instrument problems. 
    Where the response is delayed specify this with delay.
    
    Number of targets should be equal to number of instruments 
    
    An instrument can comprice of severeral variables
    
    **Instruments** are inputtet as a list of instruments
    
    To calculate the jacobian each instrument variable has a impuls, 
    which is used as delta when evaluating the jacobi matrix:: 
        
      [ 'QO_J','TG']   Simple list each variable are shocked by the default impulse 
      [ ('QO_J',0.5), 'TG']  Here QO_J is getting its own impuls (0.5)
      [ [('QO_J',0.5),('ORLOV',1.)] , ('TG',0.01)] here an impuls is given for each variable, and the first instrument consiste of two variables 
    
    **Targets** are list of variables
    
    Convergence is achieved when all targets are within convergens distance from the target value
    
    Convergencedistance can be set individual for a target variable by setting a value in <modelinstance>.targetconv 
    
    Targets and target values are provided by a dataframe. 
    
    '''
    
    def __init__(self,databank,targets,instruments,model,defaultimpuls=0.01,defaultconv=0.01, delay=0, 
                 nonlin=False,silent = True, maxiter=30,solveopt={},varimpulse=False,progressbar= True):
        '''
        

        Parameters
        ----------
        databank : TYPE
            values to run on .
        targets : TYPE
            dataframe with a column for each target.
        instruments : TYPE
            list of instruments .
        model : TYPE
            the model to use .
        defaultimpuls : TYPE, optional
            default delta . The default is 0.01.
        defaultconv : TYPE, optional
            default convergence . The default is 0.01.
        delay : TYPE, optional
            delay in effects . The default is 0.
        nonlin : TYPE, optional
            if a number the number of iterations to trigger recalculation of jacobi. The default is False.
        silent : TYPE, optional
            show iterations if false. The default is True.
        maxiter : TYPE, optional
            max newton iteration. The default is 30.
        solveopt : TYPE, optional
            options to bring to the solver. The default is {}.
        varimpulse : TYPE, optional
            if True only update the current period, else update into the future. The default is False.

        Returns
        -------
        None.

        '''
        self.model = model
        self.df = model.lastdf
        self.targetvars = targets if isinstance(targets,list) else targets.columns
        self.targetconv  = {t: defaultconv for t in self.targetvars} # make sure there is a convergence criteria ]
        self.targets    = targets
        self.instruments = {}
        self.solveopt = {**solveopt, **{'keep':''}}
        self.silent = silent 
        self.debug=False
        self.maxiter = maxiter
        self.nonlin=nonlin
        self.databank = databank.copy()
        self.varimpulse = varimpulse 
        self.progressbar = progressbar
        self.savesolvearg = model.oldkwargs if hasattr(model,'oldkwargs') else {}
        for inumber,i in enumerate(instruments): 
            vars =  i if isinstance(i,list) else [i] # make it a list even if one variable
            xx =   [v if isinstance(v,tuple) else (v,defaultimpuls) for v in vars] # make sure there is a impuls 
            name = ','.join(n for n,i in xx)
            name = f'Instrument_{inumber}' if len(name)>500 else name 
            self.instruments[inumber] = {'name':name , 'vars': xx,  }
        self.defaultimpuls = defaultimpuls
        # breakpoint()

        
    def jacobi(self,per,delay=0):
        ''' Calculates a jecobi matrix of derivatives based on the instruments and targets 
        
        returns a dataframe '''
        # breakpoint()
        
        iper = self.df.index.get_loc(per)
        iper_delayed = iper-delay
        per_delayed = self.df.index[iper_delayed]
        
        
        self.jac = jac=pd.DataFrame(0.000,index=self.targetvars, columns=[v['name'] for v in self.instruments.values()])
        oldsave = self.model.save
        oldkwargs = getattr(self.model, 'oldkwargs', {}).copy()
        try:   # restore the solve options and save also when a solve fails
            with self.model.set_smpl(per_delayed,per):
                mul = self.model(self.df,setlast=False, **self.solveopt)           # start point for this quarter
            basis = mul.copy(deep=True)  # make a reference point for the calculation the derivatives.
            if not self.silent: print(f'Update jacobi: {per} effects from {per_delayed}')
            for instrument in self.instruments.values():
         #       print('instrument: ',instrument['name'])
    # set the instrument
                for var,impuls in instrument['vars']:
                    if self.varimpulse:
                        mul.loc[per_delayed,var]    =     mul.loc[per_delayed,var] + impuls                      # increase loan growth
                    else:
                        mul.loc[per_delayed:,var]    =     mul.loc[per_delayed:,var] + impuls                      # increase loan growth
    # calculate the effect
                with self.model.set_smpl(per_delayed,per):

                    res = self.model(mul,save=False,**self.solveopt) #antal=600,first_test=20,ljit=1)        # solve model

                # breakpoint()
                jac.loc[self.targetvars,instrument['name']] = res.loc[per,self.targetvars]-basis.loc[per,self.targetvars] # store difference in original bank
    # reset the instrument
                for var,impuls in instrument['vars']:
                    mul.loc[per_delayed:,var]=basis.loc[per_delayed:,var]
        finally:
            self.model.oldkwargs = oldkwargs
            self.model.save = oldsave

        return jac
    
    def invjacobi(self,per,diag=False,delay=0):
        ''' Calculates the inverted jacobi matrix
        
        returns a dataframe '''
        
        x = self.jacobi(per,delay=delay)
#        print(x)
        if diag:
            out = pd.DataFrame(np.diag(1.0/x.values.diagonal()),x.columns,x.index)
        else:    
            out= pd.DataFrame(np.linalg.inv(x),x.columns,x.index)
        return out
    
    def targetseek(self,databank=None,shortfall=False,ti_damp=1.0,delay=0,**kwargs):
        ''' Calculates the instruments as a function of targets '''
        silent =  kwargs.get('silent',self.silent)
        self.maxiter = kwargs.get('maxiter',self.maxiter)
        self.nonlin = kwargs.get('nonlin',self.nonlin)
        progressbar = kwargs.get('progressbar',self.progressbar)
 
        tindex = self.model.current_per.copy()
        oldsave = self.model.save
        oldkwargs = getattr(self.model, 'oldkwargs', {}).copy()
        res    = self.databank.copy()
        try:   # restore the solve options, save and the sample also when the target search fails
    #        self.inv  = inv  = self.invjacobi(self.targets.index[0])
            self.inv  = inv  = self.invjacobi(self.targets.index[0],diag=shortfall,delay=delay)

            self.conv = pd.Series([self.targetconv[v] for v in self.targetvars],self.targetvars)
    #        print(inv)
            bars = '{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt}'

            with tqdm(total=len(self.targets.index),disable = not progressbar,desc=f'Finding instruments ',bar_format=bars) as pbar:

                for per in self.targets.index:

                    iper = self.df.index.get_loc(per)
                    iper_delayed = iper-delay
                    per_delayed = self.df.index[iper_delayed]


                    if not silent or self.debug:
                        print('Period:',per)
                    res = self.model(res,per_delayed ,per ,save=False, **self.solveopt)
                    orgdistance = self.targets.loc[per,self.targetvars] - res.loc[per,self.targetvars]
                    shortfallvar = (shortfall * orgdistance) >= 0
                    for iterations in range(self.maxiter):
                        startdistance = self.targets.loc[per,self.targetvars] - res.loc[per,self.targetvars]
                        self.distance = distance = startdistance*shortfallvar if shortfall else startdistance
                        if not silent: print('Period:',per,' Target instrument iteration:',iterations,
                                                f' Max distance: {distance.abs().max():.3f}')
                        if self.debug:
                            print(f'\nTarget instrument {per},  iteration {iterations}')
                            print(f'Distance to target   :\n{startdistance}\n')
                            if shortfall:
                                print(f'Distance to shortfall target    :\n{distance}\n')

                        if (distance.abs()>=self.conv).any():
                            if self.nonlin:
                                if type(self.nonlin) == int:
                                    if iterations >= self.nonlin:
                                        if not iterations%self.nonlin:
                                            self.inv  = inv  = self.invjacobi(per,diag=shortfall,delay=delay)
                                else:
                                    self.inv  = inv  = self.invjacobi(per,diag=shortfall,delay=delay)

                            update = inv.dot(distance) * ti_damp
                            if self.debug :
                                print('Update instruments:')
                                print(update)
                            for instrument in self.instruments.values():
                                for var,impuls in instrument['vars']:
                                    if self.varimpulse:
                                        res.loc[per_delayed,var]    =   res.loc[per_delayed,var] + update[instrument['name']] * impuls  # increase loan growth
                                    else:
                                        res.loc[per_delayed:,var]    =   res.loc[per_delayed:,var] + update[instrument['name']] * impuls  # increase loan growth

                            res = self.model(res,per_delayed ,per ,setlast=False,**self.solveopt)
                        else:
                            break
                    else:
                            print(f'No convergense in target instrument in {per}, maxiter={self.maxiter}')
                            raise Exception('No convergence ')
                    pbar.update()
            self.model.lastdf = res
        finally:
            self.model.oldkwargs = oldkwargs
            self.model.save = oldsave
            self.model.current_per = tindex

        return res
    
   
    def __call__(self, *args, **kwargs ):
        '''Uses :any:`targetseek`   '''
        return self.targetseek( *args, **kwargs)
        
            


COND_WARN = 1e5        # a warning when the sensitivity matrix is worse conditioned than this
MAX_HALVINGS = 5       # halvings of the instrument change when the model can not be solved with it


class targets_instruments_stacked(targets_instruments):
    """Target/instrument search for models solved with stacked Newton (``newtonstack_ng``), where the
    targets in one period depend on the instruments in later periods (forward-looking models).

    All target periods are solved together. The unknowns are the instruments in every instrument period
    (``target period - delay``), the conditions the targets in every target period. Each iteration:

    * the model is solved over the whole span (the model's sample when the object is made), not period by
      period, so leads are solved for and anticipated instrument changes are included;
    * the change of the instruments comes from the sensitivity matrix of the targets to the instruments,
      calculated from the linearized stacked model, ``d targets / d instruments = -S J^-1 B``:

      - J is the stacked Jacobian of the whole model (``newton_diff`` without the pro/core/epi split) at the
        current solution, factorized once per sensitivity matrix;
      - B is the change of the equations from a change of each instrument in each period by its impulse,
        found by evaluating the equations (``res_ng``, no solve). Instrument periods further apart than the
        lag/lead reach of the instrument are perturbed in the same evaluation;
      - S selects the target variables in the target periods.

      So one sensitivity matrix costs one factorization, a few equation evaluations and one back-solve per
      instrument and instrument period, no model solves.

    ``nonlin``: False (default) the sensitivity matrix is calculated once, at the start; an integer N
    recalculates it every N iterations; True every iteration.

    ``varimpulse``: False (default) the change of an instrument in the last instrument period is carried
    to all later periods, as in the period-by-period search; True: only the instrument periods are changed.

    ``shortfall``: targets which are already met on the right side at the start are not pursued.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.span = self.model.current_per.copy()

    # -- the parts of the sensitivity matrix --------------------------------------------------------
    def _solve(self, df):
        with self.model.set_smpl(self.span[0], self.span[-1]):
            return self.model(df, save=False, setlast=False, **self.solveopt)

    def _evaluate(self, df):
        """The equations evaluated once against df (no solve) over the span: rows of the span, columns
        in the order of the stacked Jacobian's equations."""
        m = self.model
        lastdf = getattr(m, 'lastdf', None)
        try:
            out = m.res_ng(df, self.span[0], self.span[-1], silent=1, ljit=False)
        finally:
            m.lastdf = lastdf
        return out.loc[self.span, self.diff.endovar].to_numpy(dtype=float)

    def _get_diff(self, df):
        """The newton_diff of the whole model. The stacked solver's own is used when it was made for the
        whole model (split=0), else one is made and kept as model.ng_invert_diff."""
        from modelnewton import newton_diff
        m = self.model
        if getattr(m, 'ng_newton_diff_stack_key', None) == 'full':
            return m.ng_newton_diff_stack
        if getattr(m, 'ng_invert_diff', None) is None:
            if not self.silent:
                print('Making the derivatives of the whole model for the stacked target/instrument search')
            m.ng_invert_diff = newton_diff(m, forcenum=True, df=df, ng=1, silent=1)
        return m.ng_invert_diff

    def _instrument_reach(self, instrument):
        """(minlag, maxlag) over the equations reading the variables of an instrument, None when one of
        them is read at a fixed period."""
        import modelpattern as pt
        m = self.model
        names = {var for var, _ in instrument['vars']}
        lags = set()
        for v in m.endogene:
            for t in m.allvar[v]['terms'][m.allvar[v]['assigpos']:]:
                if t.var in names:
                    lag = pt.lag_value(t.lag)
                    if pt.is_fixed_lag(lag):
                        return None
                    lags.add(lag)
        if not lags:
            raise ValueError(f"Instrument {instrument['name']} is not used in any equation")
        return min(lags), max(lags)

    def _hold(self, k):
        """True for the last instrument period when its change is carried to the later periods"""
        return k == len(self.inst_per) - 1 and not self.varimpulse

    def _add(self, df, k, instrument, size):
        """Add size times the impulses of an instrument in instrument period number k"""
        s = self.inst_per[k]
        for var, impuls in instrument['vars']:
            if self._hold(k):
                df.loc[s:, var] = df.loc[s:, var] + size * impuls
            else:
                df.loc[s, var] = df.loc[s, var] + size * impuls

    def sensitivity(self, df):
        """The matrix of the changes of the targets (rows: target period, then target) from the instruments
        changed by their impulse (columns: instrument period, then instrument), at the solution df."""
        import scipy.sparse.linalg as spla
        import modelfactorize
        m = self.model
        diff = self.diff = self._get_diff(df)
        nper, nvar = len(self.span), len(diff.endovar)
        mask = np.array([v.endswith('___RES') for v in diff.endovar], dtype=bool)
        with m.set_smpl(self.span[0], self.span[-1]):
            J = diff.get_diff_mat_tot(df=df, is_residual_eq=mask).tocsc()

        # B: one column per (instrument period, instrument)
        nins = len(self.instruments)
        ncol = len(self.inst_per) * nins
        B = np.zeros((nper * nvar, ncol))
        base = self._evaluate(df)
        pos = [self.span.get_loc(s) for s in self.inst_per]
        for i, instrument in self.instruments.items():
            reach = self._instrument_reach(instrument)
            if reach is None:                              # read at a fixed period: one period at a time
                groups = [[k] for k in range(len(pos))]
            else:
                # x(s) is read by the equations of periods s-maxlag .. s-minlag, so periods at least
                # maxlag-minlag+1 apart change different equation rows and are perturbed together
                every = reach[1] - reach[0] + 1
                groups = [[k for k in range(len(pos)) if pos[k] % every == g and not self._hold(k)]
                          for g in range(every)] + [[k] for k in range(len(pos)) if self._hold(k)]
                groups = [g for g in groups if g]
            for group in groups:
                dfp = df.copy()
                for k in group:
                    self._add(dfp, k, instrument, 1.0)
                delta = self._evaluate(dfp) - base
                for k in group:
                    if reach is None:
                        rows = slice(0, nper)
                    elif self._hold(k):
                        rows = slice(max(pos[k] - reach[1], 0), nper)
                    else:
                        rows = slice(max(pos[k] - reach[1], 0), max(min(pos[k] - reach[0] + 1, nper), 0))
                    column = np.zeros((nper, nvar))
                    column[rows] = delta[rows]
                    B[:, k * nins + i] = column.ravel()

        # -J^-1 B, rows of the targets
        option = lambda name: self.solveopt.get(name, self.savesolvearg.get(name, None))
        factorizer = option('factorizer')
        if factorizer in (None, 'superlu'):
            # the ordering of the stacked solver: NATURAL keeps the band of the stacked Jacobian,
            # COLAMD (SuperLU's default) is more than ten times slower on FRB/US
            X = spla.splu(J, permc_spec=option('permc_spec') or 'NATURAL').solve(B)
        else:
            solve = modelfactorize.make_solver(J, factorizer)
            X = np.column_stack([solve(B[:, c]) for c in range(ncol)])
            modelfactorize.release(solve)
        endo = set(m.endogene)
        place = {v: diff.placdic[v + '___RES' if v + '___RES' in endo else v] for v in self.targetvars}
        rows = [self.span.get_loc(t) * nvar + place[v] for t in self.targets.index for v in self.targetvars]
        return -X[rows, :]

    # -- the search -----------------------------------------------------------------------------------
    def targetseek(self, databank=None, shortfall=False, ti_damp=1.0, delay=0, **kwargs):
        """Finds the instruments in all instrument periods together (see the class)"""
        silent = kwargs.get('silent', self.silent)
        self.maxiter = kwargs.get('maxiter', self.maxiter)
        self.nonlin = kwargs.get('nonlin', self.nonlin)
        m = self.model
        tindex = m.current_per.copy()
        oldsave = m.save
        oldkwargs = getattr(m, 'oldkwargs', {}).copy()
        index = self.databank.index
        tper = pd.Index(self.targets.index)
        missing = [p for p in tper if p not in self.span]
        if missing:
            raise ValueError(f'Target periods {missing} are outside the solve span {self.span[0]} - {self.span[-1]}')
        self.inst_per = index[[index.get_loc(p) - delay for p in tper]]
        if not all(p in self.span for p in self.inst_per):
            raise ValueError(f'With delay={delay} instrument periods fall before the solve span')
        for instrument in self.instruments.values():
            for var, _ in instrument['vars']:
                if var not in m.exogene:
                    raise ValueError(f'Instrument variable {var} is not exogenous')
        self.conv = np.array([self.targetconv[v] for _ in tper for v in self.targetvars])
        target = self.targets.loc[tper, self.targetvars].to_numpy(dtype=float).ravel()
        get = lambda r: r.loc[tper, self.targetvars].to_numpy(dtype=float).ravel()
        try:
            res = self._solve(self.databank.copy())
            active = (shortfall * (target - get(res))) >= 0 if shortfall else np.ones(len(target), bool)
            sens = None
            for iteration in range(self.maxiter + 1):
                self.distance = distance = (target - get(res)) * active
                if not silent:
                    print(f'Stacked target instrument iteration {iteration}: '
                          f'max distance {np.abs(distance).max():.6g}')
                if (np.abs(distance) < self.conv).all():
                    break
                if iteration == self.maxiter:
                    raise Exception(f'No convergence in the stacked target instrument search, maxiter={self.maxiter}')
                if (sens is None or self.nonlin is True
                        or (type(self.nonlin) == int and self.nonlin > 0 and iteration % self.nonlin == 0)):
                    self.sens = sens = self.sensitivity(res)
                    self.cond = np.linalg.cond(sens)
                    if self.cond > COND_WARN:
                        print(f'Stacked target instrument search: the sensitivity of the targets to the instruments '
                              f'is badly conditioned (condition number {self.cond:.2g}). The targets can not be '
                              f'set independently with these instruments; expect large instrument changes')
                update = np.linalg.solve(sens, distance) * ti_damp
                start = res
                for halving in range(MAX_HALVINGS + 1):
                    self.update = pd.DataFrame(update.reshape(len(tper), -1), index=self.inst_per,
                                               columns=[i['name'] for i in self.instruments.values()])
                    if self.debug:
                        print(f'Update instruments:\n{self.update}')
                    trial = start.copy()
                    for k in range(len(self.inst_per)):
                        for i, instrument in self.instruments.items():
                            self._add(trial, k, instrument, self.update.iloc[k, i])
                    try:
                        res = self._solve(trial)
                        break
                    except Exception:
                        if halving == MAX_HALVINGS:
                            raise
                        print('Stacked target instrument search: the model can not be solved with the new '
                              'instruments, the change is halved')
                        update = update / 2
            self.iterations = iteration
            m.lastdf = res
        finally:
            m.oldkwargs = oldkwargs
            m.save = oldsave
            m.current_per = tindex
        return res

#%% running
if __name__ == '__main__':
    pass