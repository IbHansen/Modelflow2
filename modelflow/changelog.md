>model.update now consider # to line end as comment 27/3 
>model.update now accept global start and end as parameter 27/3 
>model.update time can be set at start of line with <>  29/3
>model.update time can now be set global with --set_smpl 
>ModelBLfunk inverse_logit is changed to avoid math overflow when input is extreme (for instance -800)
>Modelgrab GrapWbModel replace('@PCY','PCT_GROWTH') to take care of this in some wb models 
>Modelgrab GrapWbModel replace('@PMAX','MAX') used in a model  
>Modelgrab GrapWbModel replace('@LOGIT','logit_inverse') Now put inside the class instead of county specific as it is the eview standard
>Modelgrab GrapWbModel new parameter  do_add_factor_calc     : bool = True to control if addfactors are calculated, to help debugging 
>Modelgrab GrapWbModel new parameter  mfmsa, path to specification of wb_MFMSA to dump now implemented inside grapwbmodel 
>Modelgrab GrapWbModel new new properties mfmsa_options grap the options from the path 
>Modelgrab GrapWbModel new properti   mfmsa_start_end returns the solve start and end from mfmsa, used for model specific start and end when calculating add factors 
>Modelgrab GrapWbModel now raise an exception if there are @ in the modelflow model, and displays the offending equations 
>modelgrabwf2 wf1_to_wf2 now generates a series eviews_trend for smpl @all 
>Modelgrab GrapWbModel replace('@TREND','EVIEWS_TREND') 
>modelgrabwf2 wf1_to_wf2 now accept a list of eviews statement in the parameter eviews_run_lines,  they can be used to generate series or scalars which else wont work and are introduced to the modelflow model with model_trans 
model.update --set_smpl is dropped, now time persists when set in <> 
model.update time can only be set in <> at start of line
model.update only legal options is --keep_growth and --no_keep_growth 
model. read_wb_xml_var_des .languages_wb_xml_var_des  .set_wb_xml_var_description to read xmlfiles from wb
model.enrich_var_description to creaate variable descriptions for _X,_D,_X and _FITTED variables   
model.update is wrapped in @pd.api.extensions.register_dataframe_accessor to make a dataframe method when modelclass is imported 
vis.plot new format for y axis to make it more nice. but without thousand separator 
model.ibsstyle styles a dataframe to jupyter notebook with tooltiops 
modelmf.mfcalc keyword showeq=False, if True will display the equations 
mfmodel.mfcalc time can be set by starting equations with <start end> 
modelclass get_totgraph make sure that orphaned endogeneous also are includes as nodes. 
todo modelclass makedotnew dows not draw orphans, only nodes connected to edges. 
modelwidget fig_to_image returns a html render of a matplotlib figure
modelwidget htmlwidget_df widget to display ibsstyle'ed dataframe in widgets 
modelwidget htmlwidget_fig  widget to display figure in widgets 
modelwidget.visshow shows all from a [] operator in jupyter tabbed widget notebook 
modelwidget.visshow shows used for _repr_html_ of class vis used in [] operator 
modelnormalize.normal add_factor was wrongly computet ad subtract_factor fixed (but result the same)
modelnormalize.Normalized_frml has implemented _repl_html_ to display automatecly in notebooks 
dataframe.upd --keep_growth = --kg --non_keep_growth = --nkg
Fix model_parse in modelpattern to take into acount lags of -0 or +0 
@jit on inverse_logit to facilitate ljit=True on modelrun for WB/PAK model
protected import of excel import for linux uses 
Fix udtryk_parse  in modelpattern to take care of lags of -0 or +0
modelnewton made error when a variable was called P, fixed 
modelnewton warning when using set (model.endogene) in dataframe.loc fixed by using sorted(model.endogene)
modelnewton get_eigen_vectors can not handle NaN in Jacobi it can be set to 0 
do loops allow opset to lists with integer values 
fix a problem with  dataframe.at[ ] which now only allows single arguments 
create modelwidgets_shiny to make web interface through shiny 
modelgrabwf2 can now also import wf2 files 
modelnormalize Normalized_frml __repl__ deleted else we think the frml is empty when dispplaying 
modelGrabwf2 suppressing of pandas performance warnng when calculating @ELEM values 
modelGrabwf2 estimation coiefficents are now automaticly replacing the <equattion>.coef(?) so less need for eviews run lines and country trans. 
release 1.45 in conda 
new modelwidget_input with both opdate widget and display widget 
now both support of colab and binder in jupytyer book 
changed jupyterbook location to modelflow manual
if modelload fails with filename it will try to download from a common .pcim model repo (name of which can be changed)
modelload can load a .pcim file from github or other url 
modelload will - in case a .pcim file is not found - load from githuib repo 
modelwidget_input.keep_plot_widget is now impemented , 
.group_dict is saved whem model is dumped. Used as grouping in keep_plot_widget 
changed keep_plot_widdget to keep_show  (1.52)
modelwidget_input.keep_plot_widget (keep_show) can handle zero length exodif
modelflow_lates \tau and \sigma
model_latex_class coonditions in sum, and funk expand 
now \max means max of list and max means max of values 
matplotlib figure.autolayout set to true, in ordder to not to cut chart legends 
 - STOC for stocastic variables 
 - DAMP for dampable equations
 - IDENT for identit
 - QUASIIDENT for variables which match either 
    - a name in the quasiident or 
    - {modelname}name 
        - where the name's are listed in the  quasiIdentities section in the MFMSA variable in the wf1/2 eviews file. 
 
 A stocastic variable will have the frmlname <DAMP,STOC> 
  - `var_with_frmlname(string)` returns a set of variable names 
 - `frml_with_frmlname(string)` returns a dict with equations
 - `model_exogene` returns a set of variable names 
 - `model_endogene` returns a set of variable names 

now __getatt wraps var_with_frmlname and frml_with_frmlname 
now var_description uses a setter som no more use for set_var_description
var_description_add adds a dictionaryu with var discriptions to the var_description
var_groups is stored as a dict 
.endo can be used in [] to select the endogenous variables 
.exo can be used in [] to select the exogenous  variables 
when onboarding a eviews model the default wb variable describtion is also added 
when onborarind a eviews model a default var_groups is added 
in [] if first character is ! the patterns will match variable descriptions not variabble names 
when onboarding an eviews model the eviews frmls will be contained in the model instance and carried on in .pcim files
eviews_dict is used in .varvis and var so model.variable.eviews will display eviews
rcparam setting max open figures to 50
plt.close(all) inserted several places to prevent cluttering of figures and less memory 
slut has been replaced with end 
1.64 
if index is a integer x axis in keepplot and vis are shown without decimals
showfig is default on in keep_plot
now vis.endo and vis.exo works with visshow 
in keep_plot showfig is False as default (again)
modifyeq fixed
invert fixed and docstring
model.<variable>.dash implemented. 
modeldash now default jupyter=True 
<var>.dash 
reworked dekomp 
get_att will find attribution dir
errormessge when graph is empty 
magic latexgrabmodel dont repeat lists for every cell, it was anoying 
magic latexgrabmodel braces the latex in a pre- and postample so it works with a latex editor 
in all uses of graph this is now changed: 
   - now showdata|sd=string or True will show data in graphs if possible. 
   - growthshow|gs will also show difference in gfrowth 
   - attshow|ats woorks (as is a reserved word)
when creating a graph with data some more try except for missing data 
Stability_Mixin introduces direct call of
get_df_eigen_dict()
get_eigenvectors()
  creates an object: .stability_newton which holds the newton_diff instance for the stability 
 now get_eigen_vectors can be called from model
compstyle will style a dataframe of complex numbers or floats 
modelmf is importet in modelclass so a seperate import is not needed. 
attribution -> decomposition in modelclass 
modeinvert jac set to 0.0 instead of 0 for future pandas 
model_widget_input spacing between diff and legend widget
modeldump number of digits increased from 10 to 15, increase stability in some models 
df_show shows .basedf and lastdf in interactive plot
use fb_min (default = true) will use a minimum feedback vertex aproximation to order core into a fblist and daglist variables , improves gauss solving for difficult models. 
the .fblist set is orders using networkx hits algoritme to find the most important variables. 
better errormessages with __getattr__ and __getitem__ when no match
eigenvalues jackknive now returnde as tall dataframe. 
2.13 released 
.vlist_names same as .list_names but allows match # (FOR  vargroups) and ! for .vardiscriptions for use in keep_plot 
df_plot works like keep_plot but for basedf and lastdf. to match the interactive wrappers show_keep and show_df 
.modelload now accept start and end when ruun=True, before it trow an error (problem if the dumped model was simulated for a short period.)
kind = in keep_plot 
2.15  released
keep_plot_multi decaptiated, use samefig=True in keep_plot
keep_plot revised 
figsave revised 
.pcim is default extension of dumped files 
dumped file are default to zipped content
get_eigenvectors to get_eigenvalues
eqdelete fixed a problem when deleting in eviews frml 
.jack_largest_reduction_plot and .jack_largest_reduction
.several eigenvalue and vector routines 
vlist for descriptions handels blanks 
reg ex expressions to capture scientivif format corrected 
eviews including abs 
bool to switch off checking fittet value  in grapwbmodel 
model_description in grapwbmodel
Don' show full file name (.resolve) when loading and getting from github 
.Worldbank_Models will downlaod world bank models 
df_plot matching keep_plot, 
fix two displays of fig in notebook at first use of keep_plot
get_github_repo and worldbankmodels overwrite of existing models is optional, 
2.23 release
get_github_repo and worldbankmodels overwrite of existing models is the feature is deletet for security reasons 
tabledef is made, 
vis now have pct dublicate growth, difpct dublicate difgrowth,year_pct and year_growth
vis now have qoq_ar quarter on quarter anualized rate 
modelload also reports model_description 
ncol same as colrow in vis.plot to be compabiteble with keep_plot 
for display in [] new css for more clear datadisplay 
modelload will also set .current_per
modeldump handels an error in pandas 2.2 for dataframes with periode index 
modelload and dumo also handels reports
new report module 
keep_dim -> by_var
in keepswitch base_last is the same as switch for using basedf,lastdf 
set_smpl will revert to original smpl if an exception is raised
set_relativ_smpl the same 
savefig dont return the full path only the relative 
keepswitch also handles exceptions in context without deleting all keep_solution. 
.plot also handels base_last and scenario 
2.30 releasee
fix 
moreblanks in .eviews 
fix qoq_ar in reports 
download_github_repo nov can open in colab 
display_toc_github for colab 
2.35 released
plot,table,text
[].rplot 
[].rtable 
.vis.endo_nofit  
defered text substitution in vlist and reports title, and text
fixes 3.12 in modelGrabwf2
model.substitution set in modelgrabwf2
suppress performance warning in modelgrabwf2
var_groups can be set in modelgrabwf2
cty is taken from mfmsa in modelgrabwf2
.mfmsa_options_dict returns a dict of the mfmsa 
print_frml in modelGrabwf2
incorporate @between in modelgrabwf2
__deepcopy__ is implemented 
in modelreport catch error if no latex driver for pdf production
small changes in attribution 
new conda and pypi packaging, uploaded version 2.51 
modelwidget_input can handle string substitution 
dekomp of growth rates are fixed
in modelgrabwf2 .replace('@PMAX(','MAX(') .replace('@CNORM(','NORMCDF(') to croatia model 
Version 2.53 uploaded 
in normalize PCY to percent on 4 lags 
in modelclass check for current periode endogenous variable on right hand side. 
Version 2.54 uploaded 
vars to _vars in modelclass  get keep 
check_endo_rhs was to restrictive fixed
  Version 2.55 uploaded 
fix in build process
Version 2.56 uploaded 
delete staticmethod in class defsub
create def is_running_in_colab and use it in load worldbank
Version 2.57 uploaded ver
...readme.ipynb in display_toc_github will be forcet to lewer case  

Version 2.58 uploaded (the pinned as modelflow_book)

astype('float') in dekomp, as it triggers a future warning 
use_fbmin set to False as order can be different in different runs if True 
Version 2.59 uploaded 
some r' ' in model_latex_class
sort when finding pre and epi variables to make the order deterministic 

Version 2.59 uploaded 
Version 2.60 uploaded 
app.run_serve to app.run 
warning when pdf is not generated in report 

Version 2.61 uploaded 
download_github_repo now accept a subfolder, so models and other stuf can be in one repo 
used in Worldbank_Models
Version 2.61 uploaded 
Differentiation of log and exp now symbolic in modelnewton 
mv_opt in model_cvx can both maximizee and minimize 
revised magic with mdmodel and output to latex 
models with both implicit and normalized frml can be handled 
Version 2.63 uploaded 
Handle py2eviews in modelGrabwf2
use abc based modelwidget_input
fix ibsstyle for tooltips 
fix var_description and cty in modelgrabwf2 
no substitution in report writing latex as {} is latex teritory
more explanation if no substitution 
wf2_to_clean works even if no model in wf2 file 
oldkwargs= {} as default in modelload (if no model but data)
sheetwidget has been remade to make sheets scrollable and use dfferent operators =,+,*,% 
Version 2.63 uploaded 
Version 2.64 uploaded 
in modelhelp these for use in debt simulations build_sorted_rate_desc_dict and build_sorted_bond_desc_dict
Version 2.65 uploaded 
modelwidget_input  Colab version of tab container 
Version 2.67 uploaded 
modelwidget_input cleaned up 
Version 2.67 uploaded 
Version 2.68 uploaded 
in modelmf mfquery can handle column names of float type 
Version 2.69 uploaded 
in modelreport __radd__ handels int in order to use sum on array of figs 
in modelclass in_notebook improvd
packageifymodelflow_main a script to make modelflow to a package (but not used in production yet)
syntax errors now reports errorlocation for all errors in model 
errfunk works in xgenr
errfunk now displays more information including all arguments to log 
errfunk will report function calls to unknown functions 
Version 2.70 uploaded 
mfcalc rewritten to work in pandas version 3
better error message when variable name and operator is not seperated in upd 
if pattern prefixed with @ it will do regex selection not fnmatch (for search on variable naame and description)
in modelhelp colab_link vil provide a link/badge to open a jupyter notebook in colab
fix modelwidget_input to start quick when many variables 
model_parquet_mixin.py to make modelload and modeldump fast using .pcimx
modelgrabgdx.py to load GAMS gdx files into dataframes and a dummy model to alow reporting 
if no data in a model instance structural information can still be shown
speedup of modelwidget_input keep_plot_widget for large models > 100,000 variables. 
modelconstruct improved list processing 
modelpattern new list_extract with add_auto_sublists default to True
modelpattern rebuild_list to rebuild list as string from list_dict 
Version 2.71 uploaded 
widescreen and scroll on off prepared for notebook version 7 
modelconstruct now incorporates syntaf for the whole model 
modelmf created as_df_method decorator for construction dataframe methods (very smart but not used yet)Version 2.72 uploaded 
Version 2.72 uploaded 
Make plotting in objext space
in report use new test to test for non numeric dataframe 
fix pandas 3 error in groupby dekomp 
next generation solvers including a new fbmin based solver
newton_fbmin_ng jacobian='gauss' for use where n_fbmin is large.
newtonstack_fbmin_ng new stacked fbmin solver: stacked dependency graph built from the stacked jacobian structure (networkx SCC condensation + minimal feedback set per block), topological sweeps across periods (handles leads, forced fb for ___RES and self-referencing equations), newton only on the stacked feedback unknowns. jacobian='stack' (schur complement of stacked jacobian, default) / 'fd' / 'gauss'. 
Version 2.73 uploaded 
Version 2.74 uploaded 
Version 2.75 uploaded 
Version 2.75 uploaded 
fix error in markdown with estimation 
fix issue with smpl in Makemodel 
wanring for several eq for same var 
Version 2.76 uploaded 
equpdate now accept a Makemodel instance instead of an equation
in normalize PCT fix, a generalized  reserved-name error guard, 
modelclass flipendo kwarg fix missing add in add_factorVersion 
2.77 uploaded 
Fix continuation lines in html report 
calculate t values in estimation 
syntax check before estimation 
check for variables not in df or in parameters before estimation 
Version 2.78 uploaded 
Fix __dir__ to make tab completion in jupyter work as intended and including mixins 
Better markdown display 
check smpl in estimation so missing lags or leads wond cause fault 
identify build in estimators 
modeldump can dump a model without data (data=False or no lastdf) as a structure only .pcims file 
modelload reads structure only .pcims files, they must be loaded with run=False 
modeldump with large=True falls back to the json format when there is no dataframe 
clearer message when the feedback variables are not directly connected in fbmin 
modeldekom_fast_xgenr.py experimental faster dekomp using the ng xgenr evaluator (dekomp_fast, compare_dekomp) 
clear error message when the model text has no FRML statements 
numba is only imported in the generated solver code when ljit=True, so models also solve where numba is missing (e.g. in the browser) 
modeldashsidebar redraws the graph after 1.5 and 3 seconds, as it may not draw on slow page loads (e.g. GitHub Codespaces) 
Version 2.79 uploaded 
get_alllinks returns the links which draw draws, so they can be rendered by others than graphviz 
alllinks_to_nx makes a networkx graph of the links, with color, description, formula, attribution, width and layer on the nodes and edges 
draw_nx draws the same graph as draw with networkx and matplotlib, so no graphviz is needed (works in jupyterlite in the browser) 
nx_layout places the nodes in columns by their distance to the drawn variable, and sorts each column to reduce crossing edges 
draw falls back to draw_nx if graphviz fails, model.no_graphviz = True forces it, to test the drawing where graphviz works 
display_graph raises an exception if the graphviz dot program can not be found 
display_nx is now only a dispatcher, each drawing engine is the method display_nx_<engine>, so a new engine is a new method 
display_nx_mpl draws with matplotlib as before, the figure is kept in model.last_fig 
display_nx_svg new engine which writes the drawing as a svg, so it stays sharp when zooming and shows the tooltips when hovering over a node or an edge 
display_nx_svg options width, fontsize, saveas and browser=True which opens the svg in a separate browser window. The svg is kept in model.last_svg 
draw takes engine= : dot (default) draws with graphviz, mpl or svg draws with networkx 
draw with dot=True always uses graphviz, also when no_graphviz is set, so the dash apps still get their dot source 
drawmodel, drawendo and drawendo_lag_lead draw with networkx too, if graphviz fails 
in a browser (jupyterlite) svg is the default drawing engine 
the whole model graphs are layered by the logical order when networkx draws them 
browser=True no longer fails in a browser, where no window can be opened 
Version 2.80 uploaded 
scroll_off now really shows the whole output cell, it styled the wrong elements in notebook 7, jupyterlab and jupyterlite 
pyproject: the dependencies which can not exist in a browser (numba, cvxopt, numexpr, bottleneck, dash, dash-bootstrap-components, dash-interactive-graphviz, plotly, jupyter) are marked sys_platform != 'emscripten', so pip installs them as before while micropip in jupyterlite leaves them out, and a notebook there needs no package list of its own 
pyproject now also requires ipython, jinja2, statsmodels and plotly, which are imported unguarded but were only installed by accident through jupyter and dash 
modelclass sets tqdm.monitor_interval = 0 in a browser, which can not start the monitor thread 
Version 2.81 uploaded 
draw with the networkx engines now shows the links back over the periods, like gdp -> gdp(-1), which were hidden 
Version 2.82 uploaded 
modelcausality: model.causality(var) is an interactive causality graph in the notebook (anywidget), which works in jupyterlab, vs code and jupyterlite without graphviz or dash; a click on a variable moves the graph to it, and the boxes are placed by graphviz dot, grandalf or the nx_layout columns (engine= or the Layout menu) 
modelestimator_new Estimate_ols: terms without a coefficient are now moved to the left-hand side before the fit, so equations mixing imposed and estimated coefficients are estimated correctly; a nonlinear equation is rejected with a hint to use nls_lmfit 
modelclass display_toc no longer shows the name of the root folder as a header, showroot=True brings it back 
modelclass modelflow_auto no longer autoruns the notebook (it only worked in classic notebook 6), it now only makes the notebook wider 
modelwidget_input slidewidget new operators %of and +%of (and %of_impulse, +%of_impulse for the first period only), the slider value is in percent of a divisor variable (typically gdp) which sets or adds to the variable 
modelwidget_input slidewidget.update_df uses match instead of a long if/elif to make the operators easier to read 
pyproject requires-python is now >=3.12 (modelflow already uses match, which needs 3.10) 
Version 2.83 uploaded 
modelwidget_core: new module with the ui independent part of the input widgets (definitions, values, update_df operators, scenario runner, result figures), modelwidget_input now only draws them with ipywidgets, so the same widgets can later be drawn with shiny 
modelinput_shiny: new module, make_app(widgetdef, ...) makes a standalone Shiny web app from the same widget definitions as the notebook input widgets (slide, radio, check, base, tab), runs scenarios and charts the kept solutions; also works in the browser with shinylive 
modelinput_shiny: all input widgets in shiny (sumslide with slack, sheet as editable table), inputs above results, a result viewer with the keep_plot_widget options and download of the charts, and a shiny only columns key for slide and radio 
modelinput_shiny and modelwidget_input use the same names: ViewerOptions in modelwidget_core is shared, updatewidget takes all viewer options (keep_plot_widget selected now works), make_app accepts a make_widget widget and updatewidget arguments, show_app shows a shiny app in a notebook 
Version 2.84 uploaded 
pyproject: pyarrow is also marked sys_platform != 'emscripten': it is only used for .pcimz (large=True) models, and an older Pyodide (0.27, used by the live code in Jupyter Books) has no pyarrow, so micropip install modelflowib failed there 
Version 2.85 uploaded 
pyproject and conda recipe: jupyterlab-myst is a dependency (not in a browser), so MyST markdown such as {mermaid} directives renders in notebook cells 
model.plain_html = True shows the result viewer (mpak['...']) and rplot as plain html tabs and collapsible sections instead of ipywidgets, so they also display where ipywidgets containers don't, like RISE slides 
model.display_toc, display_toc_this and Worldbank_Models write notebook links with / instead of \ so they open in JupyterLab on Windows 
model.modelload finds the file when the name only differs in upper/lower case (data/BOL finds data/bol.pcim), as Linux and JupyterLite are case sensitive 
Version 2.86 uploaded 
model.table(scenarios=...) shows tables for saved scenarios (keep_solutions): each scenario gets a headline row ('Carbon tax vs Baseline' for impacts) above its rows; scenario_layout='suffix' instead appends the scenario to the row labels 
newtonstack_ng and newtonstack_fbmin_ng skip the scheduled nonlin Jacobian rebuild when the residuals are already within newton_absconv, so a solve that converges on a rebuild iteration no longer pays for a Jacobian it never uses; stats=True now reports the total Jacobian/solver build time including these rebuilds
model.newton_implicit solves normalized and hybrid models correctly: on a normalized model the recursive prolog/epilog are now evaluated in place around the core Newton iterations (their results were discarded before, giving wrong solutions), and implicit/hybrid models use the whole model as the Newton system so implicit equations outside the graph core are solved too
newtonstack_ng split=1 solves hybrid models correctly: variables between core equations (downstream and upstream of the core, e.g. identities between residual-form equations) are now part of the Newton core instead of the epilog, where core equations iterated against their stale values
model.is_newdata no longer reports new data when the frame only lacks model variables that are added anyway (e.g. the X___RES columns of an implicit model), so repeated solves of implicit/hybrid models no longer regenerate (and with ljit recompile) the solver code on every call
model() picks a unified Newton solver for hybrid models (normalized and ___RES equations mixed): newton_ng without leads, newtonstack_ng with leads; the _un_normalized solvers stay the choice for fully implicit models
model.table no longer fails with 'setting an array element with a sequence' on one-column tables (e.g. transpose=True with a single variable) under pandas 3 without pyarrow, as in JupyterLite
Version 2.87 uploaded 
Newton solvers (legacy and ng) always report non-convergence, also with silent=1; newton, newton_un_normalized, newtonstack_un_normalized and newtonstack_implicit no longer say "Solved" when max_iterations is reached 
sim1d, sim1d_ng, base_sim and base_res raise an exception on models with leads instead of reading the lead from another variable's slot 
LOGIT(expression) is expanded with the argument in parentheses, so LOGIT(1-S) or LOGIT(A+B) no longer gives a wrong result 
model() options keep, keep_variables, setbase and setlast apply to that call only and are no longer carried over to later calls (a later run, e.g. from attribution, overwrote the kept scenario) 
targets_instruments restores the model's solve options, save setting and sample also when the target search fails, and restores the options from before the search instead of those from when the object was created 
model_parse raises an exception when a function name is written with a lag, EXP(-1), as it was silently read as the function instead of a variable with that name; the function names no longer include the modules, lists and jit decorator imported in modelBLfunk and modeluserfunk (INSPECT, JIT, CLASSFUNK can be variable names) 
model.dekomp works with basedf= or altdf= (uncached, they raised unhashable DataFrame), and the cached results are keyed on the actual start and end, so a changed smpl gives a new attribution; it no longer fails with "before all lags are available" when the sample starts at the first period with lags (e.g. after a default solve) 
explode/normalize in modelmanipulation no longer take a lagged variable whose name ends in a function name for the function: CONSUM(-1) is not SUM, RDIFF(-1) is not DIFF (new has_funk, find_arg respects name boundaries) 
fair_max_iterations works as a solve option and in fairopt; the key had a trailing blank, 'fair_max_iterations ', so the option was ignored 
model.test_model(df, ref_df=) checks a model against known results: the one-pass check from GrabWfModel (skips _FITTED, showinput, display settings only for the call, ref_df actually used); the old version is kept as model.test_model_old 
legacy jit solvers (makelos, ljit without stringjit) rewrite and reload the transpiled file when the generated code changes, like the ng solvers (shared import_transpiled); an outdated modelsource file was reused with wrong column positions, a changed data layout could raise UnboundLocalError, and a debug print checked PAK's file for every model 
modelgrabgekkobank (new): read_gbk reads a Gekko 2.x databank (.gbk) into a DataFrame with upper-case names and year index, so Gekko model data can be used in ModelFlow without Gekko 
model.explain respects start= and end=: the value table in each box covers only that window, and '% Explained by' uses the attribution just computed instead of a leftover from an earlier draw; model.dekomp (and dekomp_fast) prints the growth tables with 3 decimals instead of 1, so small shocks don't show as 0.0% 
modelgrabexcel (renamed from model_Excel, which is kept as a stub that warns): Excel onboarding without the broken xlwings fallback (openpyxl expands repeated formulas itself); array formulas and data tables raise a clear NotImplementedError instead of failing in the tokenizer
Version 2.88 uploaded 
model.get_histmodel and find_hist_model take tags= (a string or a list of strings) to make a model of the frmls with other tags than IDENT/I, e.g. tags='HIST'; the default is unchanged 
get_minimal_feedback_set is deterministic (sorted graph, ties broken by name, lexicographical topological sort, sorted hits order), so the feedback set and the solution are the same in every Python session; use_fbmin=True is the default 
model_parse no longer raises on a function name followed by a signed number or a quoted period, LOG(+25), EXP(-1): a function name is always the function, never a variable (the 2.88 check stopped FRB/US MCE models from loading) 
newtonstack_ng split=1 runs the prolog, core and epilog as compiled period loops like the other solvers (jitted with ljit; the per-equation Python sweeps made split=1 ignore jit); the split is classified from the equation terms, and a variable reading a lead of its own group goes to the core. split=1 is now the default for newtonstack_ng (split=0 turns it off) 
newtonstack_fbmin_ng reports the feedback residual at the solution when it finishes (it printed the residual from before the last Newton step, so "Solved" could show a large residual); keep_residual also stores this final residual 
model option ng=True (model(..., ng=True), modelload(..., ng=True) or mmodel.ng = True) makes a call without solver= dispatch to the ng solvers: xgenr_ng, sim_ng, newton_ng, newtonstack_ng; a normalized simultaneous model gets sim_ng, Newton must be selected with solver=; ng=False (default) keeps the current selection 
model.fix works when the _X/_D columns are read as integers (all zero): they are made float before the values are set; with pandas 3 it raised TypeError: Invalid value 
the add-factor model (CALC_ADD_FACTOR equations) follows the model's ng option, also when it is changed later with mmodel.ng = ...
dekomp evaluates the equation with xgenr_ng when the model has ng=True (as it already did for fixed-period references)
Version 2.89 uploaded 
Makemodel can extract equations from non-markdown text: eq_start, eq_end, comment_start and transform (extract_equations), with type_input gekko and eviews presets (gekko_to_modelflow, eviews_to_modelflow); non-markdown input (also type_input modelflow) is brought to one statement per line without $ (to_line_mode), so list_defs ending in $ no longer stop tofrml from adding FRML 
newtonstack_ng and newtonstack_fbmin_ng solve a model with an endogenous variable at a fixed period inside the solve span, Z = Y/Y(2006)*100 solved 2003-2010 (they solve every period at once, so it is exact); the per-period solvers still refuse it and the message points to the stacked solvers 
newtonstack_ng split=1 solves without split when no core equation reads a core variable (the core only holds variables reading a lead or a fixed period of the prolog, like Z = Y(+1) in a recursive model); it raised AttributeError "allvar" from an empty derivative model 
model.run_on_load = True is saved by modeldump (.pcim and .pcimz), and modelload then simulates the model with the saved period and options when it is loaded (run=None is the new default; run=True/False still decides) 
Version 2.90 uploaded 
model.stack_info() prints the size of the last stacked Newton system (newtonstack_ng): periods solved together, core/prolog/epilog split, the stacked Jacobian and its nonzeros, and the nonzeros and memory of the SuperLU factorization 
Version 2.91 uploaded 
Makemodel type_input='eviews' (eviews_to_modelflow) failed with ImportError: it imported GrabWf2Model, the class in modelgrabwf2 is GrabWfModel 
model.test_model now reports equations whose calculated value is NaN (before, NaN slipped through the tolerance test), with the number of NaN periods and the first one 
Version 2.92 uploaded 
ng solvers no longer report a solution with NaN or inf as converged (the relconv test skipped NaN); sim_ng stops iterating on NaN and names the NaN variables, also NaN in prolog/epilog 
model.sim, sim1d and base_sim no longer report a solution with NaN or inf as converged; sim and sim1d stop iterating on NaN and name the NaN variables, also NaN in prolog/epilog 
model.causality shows "Interactive causality viewer for VAR, run the notebook to use it" where the widget is not run, as in a static book (it showed <modelcausality.CausalityViewer object at 0x...>) 
model.draw and tracepre/tracedep no longer fail with a graphviz syntax error when a variable description contains a double quote (html_replace now escapes " as &quot;) 
ng solvers keep the iteration dump (model.dumpdf) when an equation raises, as model.sim does; newton_fbmin_ng names the failing period when the error comes in its first-period Jacobian (errfunk raised AttributeError on .periode and hid the real error) 
newton_old_ng and newtonstack_ng no longer print "Houston, we have a problem" or overwrite .errdump when a failed line-search step is backed off; the dump comes only if the solver gives up 
modelode: new module for ODE models - laws of motion written as <ODE> equations (or Euler steps) are turned into one-step Runge-Kutta equations (euler, heun, midpoint, ralston, rk4) solved by the ordinary sweep, with ode_makemodel on top of Makemodel, NO{list} for "all the other elements", and N-body helpers (nbody_template, nbody_makemodel, make_df, energy) 
newton_ng and newtonstack_ng: factorizer= now also takes 'pardiso' (MKL PARDISO LU), 'normal' (the Newton step through the normal equations J'J with a PARDISO Cholesky factorization, refined against J), 'mumps' (MUMPS, in this process or in a helper process named by MODELFLOW_MUMPS_PYTHON) or a function f(J) returning solve(b) - for stacked systems too large for SuperLU; the methods are in the new module modelfactorize, and these methods raise when their linear solve is inaccurate instead of giving Newton a wrong step 
modeldump stores straight, and modelload uses it: a model made or loaded with straight=True loads like that again (no sorting, no pre/core/epi split - on a model with a large simultaneous core the search for feedback variables is most of the load time); modelload(..., straight=False) overrides. modeldump(large=True) no longer fails on a model that was never solved 
Newton solvers keep the expressions for the derivatives on the model (model.diff_expressions) and reuse them when the equations and options are the same; modeldump(derivatives=True) stores them in the pcim/pcimz file and modelload brings them back, so a later session skips the symbolic differentiation (2 minutes of the first stacked solve of a 20 000 equation model) 
factorizer='pardiso' and 'normal' free PARDISO's memory: the factors live in MKL and were never given back, so every new factorization (a new solve, newton_reset, nonlin refreshes) added its full size until the Python process ended; the stacked solver now frees the old factorization before it makes the new one, so the peak is one factorization 
Version 2.93 uploaded 
newtonstack_ng no longer runs the feedback-set search (model.coreorder) for its convergence list, which it does not use: the first stacked solve of MAKRO was 2 minutes faster (30 years 185 -> 57 s) 
newtonstack_ng and newtonstack_fbmin_ng fill the stacked Jacobian from a fill plan: the sparsity pattern is made once and a rebuild only places the new values of the derivatives; stackfill='melt' gives the former fill (default stackfill='plan') 
Estimation reports: when the left-hand side is a transformation such as DLOG(CON), the report also shows actual, fitted and residuals of the variable itself (CON, one-step fit); the numbers are in estimator.af_level_df and for a whole model in Makemodel.actual_fitted() / Listmodels.actual_fitted(); plot_actual_vs_fitted(est, level=True) 
estimator.af_level_df columns are prefixed with the variable name and __ (CON__Actual, CON__Fitted, CON__Residuals), so the frames of several equations can be joined side by side; Makemodel.actual_fitted() keeps its (CON, Actual) columns 
Makemodel type_input='single' joins the lines with a space, so a tag on its own line (<stoc,est=ls> then the equation on the next line) no longer gives 'FRML does not match required pattern' 
Version 2.94 uploaded 
factorizer=modelfactorize.pardiso(iparm={...}, krylov=...) / modelfactorize.normal(...) set PARDISO options (0-based iparm, unset entries keep MKL defaults; iparm={1: 13} = the aggressive factorization of oneMKL 2026, MAKRO 100-year factorization 54 -> 37 s) and krylov=True solves with GMRES preconditioned by the factorization instead of repeated correction; refine_tol= sets the accuracy of the linear solve (default 1e-11; 1e-9 gave the same MAKRO solution, 3.3 -> 2.65 min with iparm 13) 
factorizer='pardiso', 'normal', 'mumps': the refinement of a linear solve stops when the residual has stopped falling (the rounding floor of b - J x) instead of running to the step limit, and returns the best solution seen (a safeguard: real MAKRO Newton steps need 2-8 refinements, a random right-hand side ran all 40) 
modeldump leaves out solve options that can not be stored as JSON (a function as factorizer=) with a printed note, instead of failing 
New module modelestimator_r: R as estimation engine - Estimate_r_lm (lm, hac Newey-West, ivreg 2SLS), Estimate_r_nls (nls, nlsLM), factory Estimate_r(eq, method=...), and <estimator=r_lm> / <estimator=r_nls> in Makemodel; runs R through Rscript.exe or rpy2 and checks that R's residuals match ModelFlow's equation 
rplot with model.plain_html = True shows the charts as plain html sections again (the 2026-10-07 scenario-table change had dropped it), so books and RISE show them 
modelfactorize: with factorizer=modelfactorize.normal(...)/pardiso(...) the factorization line and refinement counts are printed again (verbose was not passed on), and the 'not accurate' warning follows refine_tol (above 10 x refine_tol or 1e-8) so a looser refine_tol such as 1e-6 does not warn at every solve (MAKRO experiment 50 -> 27 s, same Newton iterations)
ng solvers with ljit: the numba compile progress bars follow silent and only show when the code is really compiled, not when the compiled code is loaded from the cache (switched at run time, so the generated text and the numba cache stay valid); import_transpiled now gets silent from the ng solvers
modeldump(savebase=True) stores the basedf instead of the lastdf (.pcim and .pcimz; for instance the baseline after an experiment has been run) - one dataframe, so the file stays small; keep=True adds the kept solutions as before
factorizer= also takes a dict, e.g. {'method': 'normal', 'iparm': {1: 13}, 'refine_tol': 1e-6}: plain JSON, so modeldump saves it with the solve options and a loaded model solves the same way; an equal dict keeps the cached factorization (no need for one object per session); modelfactorize.normal()/pardiso() functions carry the same dict as .spec, which modeldump stores instead of dropping them; iparm[1] >= 10 (oneMKL 2026) is reduced to its last digit with a note on an older MKL
modelgrabgdx reads GDX files without a GAMS installation: gams_dir=None (new default, was C:/GAMS/47) uses the GDX library of the PyPI package gamspy-base (pip install "gamsapi[transfer]" gamspy-base); an explicit gams_dir= works as before; clear error messages with the right pip command (it said gams[transfer])
Version 2.95 uploaded 
Makemodel.tvalues and Makemodel.actual_fitted leave out equations tagged <DROP> (they are estimated but not in the model); before, a dropped alternative for the same variable replaced the equation in the model, as the results are keyed by variable. The estimation output shows the samples as (2001, 2020) instead of (np.int64(2001), np.int64(2020)) 

modelode (experimental): implicit methods for stiff systems (backward_euler, trapezoid, implicit_midpoint, radau3, or an own tableau) and auxiliaries that are simultaneous among themselves; each time step then holds a simultaneous block, solved with solver='newton_ng' (ode_transform says so); unknown methods and misshaped tableaux are refused. Test modeltest/odetest/ode_implicit_test.py
mpak.plot with by_var=False and no scenarios= shows the legend again; it was removed for all base/last plots, though there each chart has one line per variable
Version 2.96 uploaded 
modelnewton: sympy now knows RECODE, so the derivative of an equation with recode is an expression, recode(c,a,b) gives recode(c,da,db), and not a numerical difference, which was wrong when a variable was within the step of the switch point. The condition can be a comparison or a 0/1 variable; conditions with == or != still get the numerical derivative. Fixed: when sympy could not read an equation, the derivatives were taken from the previous equation
modelnewton: class Diff_function for functions sympy does not know: a subclass named as the function gives the partial derivatives (partials), sympy does the chain rule, so the equation gets an expression as derivative and not a numerical difference. Implemented for MAX, MIN, ABS, LOGIT, LOGIT_INVERSE, ERF, NORMCDF (and RECODE); SQRT, TANH and SUM_EXCEL are handed to sympy's own. Before one such function made all derivatives of the equation numerical. A user function (funks=) gets its derivative the same way. Test modeltest/derivatives/diff_function_test.py
modelsolver_ng import_transpiled loads the generated jit file by its path, so another modelsource folder earlier on sys.path (e.g. in the modelflow folder on PYTHONPATH) can not shadow the one in the working folder (ModuleNotFoundError with ljit=True) 24/11

model.dekomp_plot and dekomp_plot_per with rename=True now also show the description for lagged variables: X(-1) gets the description of X followed by (-1). Before the lagged rows kept their variable name 24/11
modelreport pdf(show=True) now shows the pdf in Jupyter Notebook 7: it is embedded as a data url, because Chrome/Edge do not show a pdf served from /files/ (sandbox header) in a frame. DisplayContainerDef.pdf now returns the pdf, so combined reports are shown too 25/11
modelreport pdf: when xelatex reports LaTeX errors but still writes the pdf, the pdf is now shown/opened and the first errors from the log are printed; before nothing was shown. model.text(...) now replaces {key} from model.substitution also in the LaTeX/pdf output, as in the html (other braces are left for LaTeX) 25/11
Tables (model.ibsstyle and modelreport html tables) are readable in dark themes: the sticky row and column headings use the theme background (var(--jp-layout-color0, var(--vscode-editor-background, white))) instead of white 25/11
Version 2.97 uploaded 
recode(condition,yes,no) only evaluates the chosen branch: the generated code is ((yes) if (condition) else (no)) and not a function call, so recode(x>0, log(x), 0) works when x<=0, also in the derivatives. Before both branches were evaluated and the solve failed. modelpattern.inline_recode makes allvar[v]['recodeterms'] when the model is parsed, the code writers read it, allvar[v]['terms'] is unchanged. A recode in funks= is still called as a function. Test modeltest/recode/recode_inline_test.py 25/11
modelsolver_ng import_transpiled: fixed UnboundLocalError (importlib) when a jit file in modelsource was rewritten 25/11
model.reportdump(path, names=None) saves report definitions (json, no numbers) to a file (default extension .rsim, the content is json) and model.reportload(path, names=None, replace=True) loads them into model.reports (replace=True: the file wins on equal names, False: the model wins, 'all': the model gets exactly the reports in the file), so a report made on one model can be used on another with the same variable names. A report restored with get_report keeps its name (was Report_test), also after set_scenarios. model.modeldump(..., reports=True): with reports=False the report definitions are not stored in the .pcim/.pcimz file 26/11
newtonstack_ng / newtonstack_fbmin_ng: fixed a one-period stacked solve with no derivatives inside the span (Y = 0.6*Y(+1) + E solved for the last period only, as the surprise runs of modelmontecarlo do) - the fill plan's numbers came out as integers (np.bincount of an empty array) and the solve failed with UFuncTypeError 26/11
Version 2.98 uploaded 
modelgrabexcel.grab_excel(path): time-aware Excel onboarding - a sheet with a header row of periods (years, annual dates, 2020Q1, 2020M1) becomes one variable per row, references to other period columns become lags, an absolute column ($C$2) a fixed period GDP(2020), named cells get their data, numbers typed into the solve periods are kept with <EXO>, total/average columns are left out and reported; returns frml, df, start, end and issues. Test modeltest/excel/excel_time_test.py 27/11
