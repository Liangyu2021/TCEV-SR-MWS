import argparse,sys
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'tcev_benchmark_v4'))
from estimators import rvs,ppf
from hybrid_sr_mws import fit_hybrid_sr_mws
import tcev_revision_simulation as sim
p=argparse.ArgumentParser();p.add_argument('--start',type=int,default=0);p.add_argument('--B',type=int,default=10);p.add_argument('--weighting',choices=('linear','quadratic','exponential'),default='quadratic');p.add_argument('--lambda-value',type=float,default=.5);p.add_argument('--max-function-evaluations',type=int,default=500);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
if not 0 <= a.lambda_value <= 1: p.error('--lambda-value must be between 0 and 1')
if a.max_function_evaluations < 1: p.error('--max-function-evaluations must be positive')
rows=[]
for si,(name,t) in enumerate(sim.SCENARIO_SETS['method_independent_factorial_v1'].items()):
 for n in (30,50,100,200):
  qtrue=ppf(np.array([.9,.95,.98,.99,.995]),t)
  for r in range(a.start,a.start+a.B):
   x=rvs(t,n,np.random.default_rng(np.random.SeedSequence([20261129,si,n,r])))
   try:
    fit,ok,ev,_=fit_hybrid_sr_mws(x,a.lambda_value,weighting=a.weighting,maxiter=a.max_function_evaluations,maxfun=a.max_function_evaluations); q=ppf(np.array([.9,.95,.98,.99,.995]),fit)
    rows.append(dict(scenario=name,n=n,replicate=r,weighting=a.weighting,lambda_value=a.lambda_value,max_function_evaluations=a.max_function_evaluations,usable=ok,evaluations=ev,alpha1_hat=fit[0],beta1_hat=fit[1],alpha2_hat=fit[2],beta2_hat=fit[3],**{f'Q{T}_error':(v-z)/z for T,v,z in zip([10,20,50,100,200],q,qtrue)}))
   except Exception: rows.append(dict(scenario=name,n=n,replicate=r,usable=False,evaluations=np.nan))
a.out.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(a.out,index=False,encoding='utf-8-sig')
