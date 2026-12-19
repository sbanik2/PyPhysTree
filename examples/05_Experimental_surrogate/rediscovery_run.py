#!/usr/bin/env python3
"""Blind rediscovery: optimize a frozen 11D experimental surrogate.

IMPORTANT: Does NOT read heldout_top5.csv or any held-out experimental labels.
Results contain complete optimizer proposal trajectories for offline, blind scoring.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(k,'1')
import sys, json, time, logging, random, argparse, contextlib, io, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, yaml
from surrogate_objective import ExperimentalSurrogateObjective
ROOT=Path(__file__).resolve().parent
REPO=next((p for p in ROOT.parents if (p/'lgtree'/'MCTS.py').exists()),None)
if REPO is None: raise RuntimeError('Place example inside PyPhysTree, with the lgtree/ directory at repository root')
sys.path.insert(0,str(REPO))
try: import pyDOE
except ImportError:
    try:
        import pydoe
        sys.modules['pyDOE']=pydoe
    except ImportError:
        raise ImportError('Install pyDOE or pydoe for the repository Latin-hypercube initializer')
from lgtree import utils as U
from lgtree.lgtree import MCTSBatch,run_global_tree_batch,run_local_tree_batch
class BudgetReached(Exception): pass
class Counted:
    def __init__(self, obj, budget):
        self.obj=obj;self.budget=budget;self.n=0;self.best=np.inf;self.best_x=None;self.trajectory=[]
    def __call__(self,x):
        if self.n>=self.budget: raise BudgetReached()
        x=np.asarray(x,float)
        # Local MCTS proposals can slightly leave the empirical domain; project
        # onto the training-supported bounding box and return the evaluated x.
        x=np.clip(x,self.obj.lb,self.obj.ub)
        v=float(self.obj(x));self.n+=1
        if v<self.best:self.best=v;self.best_x=x.copy()
        self.trajectory.append({'evaluation':self.n,'x':x.tolist(),'predicted_efficiency':-v,'best_predicted_efficiency':-self.best})
        return x,v

def one(task):
    method,seed,budget,settings,model_path,model_sha=task
    random.seed(seed);np.random.seed(seed)
    oracle=ExperimentalSurrogateObjective(model_path,material_id=settings.get("material_id"))
    lb,ub=oracle.bounds;f=Counted(oracle,budget)
    start=time.perf_counter()
    if method=='random':
        rng=np.random.default_rng(seed)
        for _ in range(budget):
            f(lb+rng.random(11)*(ub-lb))
    else:
        logger=logging.getLogger('exp');logger.handlers[:]=[logging.NullHandler()];logger.propagate=False
        logger.setLevel(logging.CRITICAL)
        ntrees=int(settings['ntrees']);top_k=int(settings['top_k'])
        roots=U._latin(ntrees,lb,ub)
        conf={i:dict(a=float(a),b=0.5,root_data=roots[i],head_data=None,lower_bounds=lb,upper_bounds=ub)
              for i,a in enumerate(np.linspace(0.008,0.08,ntrees))}
        common=dict(objfunc=f,logger=logger,nexpand=2,nsimulate=1,nplayouts=10,verbose=False,
                    sampling_mode=method,logistic_kwargs=settings['logistic_kwargs'] if method=='logistic' else None,niterations=5)
        gkw=dict(common,explore_constant_min=float(settings['explore_constant_min']),explore_constant_max=1e300,max_depth=12,patience=4,score_threshold_iterations=2)
        lkw=dict(common,max_depth=int(1e6),patience=1,score_threshold_iterations=int(1e6),explore_constant_min=0.,explore_constant_max=0.)
        loc=dict(stagnation_threshold=2,alpha=float(settings['alpha']),target=-1e12,aggressive_drop_factor=float(settings['drop_factor']),epsilon=1e-30,n_iterations=10**9)
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                top,tot=run_global_tree_batch(MCTSBatch(config_dict=conf,**gkw),top_k=top_k)
                lconf={i:dict(a=r['a'],b=r['b'],root_data=r['parameter'],head_data=None,lower_bounds=r['lb'],upper_bounds=r['ub']) for i,r in top.items()}
                run_local_tree_batch(MCTSBatch(config_dict=lconf,**lkw),top,f,logger,total_evals_sofar=tot,**loc)
            except BudgetReached:pass
    if f.n!=budget: raise RuntimeError(f'{method} seed {seed}: expected {budget} calls, got {f.n}')
    return dict(method=method,seed=seed,budget=budget,evals=f.n,best_predicted_efficiency=-f.best,
                best_x=f.best_x.tolist(),material_id=oracle.material_id,model_sha256=model_sha,model_path=str(model_path),
                elapsed_s=time.perf_counter()-start,trajectory=f.trajectory)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--settings',default='paper_settings.yaml');ap.add_argument('--jobs',type=int);ap.add_argument('--seeds',type=int);ap.add_argument('--budget',type=int);ap.add_argument('--out',default='rediscovery_results.jsonl');a=ap.parse_args()
    cfg=yaml.safe_load((ROOT/a.settings).read_text());rc=cfg['rediscovery']
    model=ROOT/cfg['paths']['model'];
    if not model.exists(): raise FileNotFoundError('Train model first: '+str(model))
    oracle=ExperimentalSurrogateObjective(model,material_id=rc.get("material_id"))
    if not oracle.report.get('meets_quality_gate',False):raise RuntimeError('Surrogate failed predefined quality gate')
    budget=a.budget or int(rc['budget']);seeds=a.seeds or int(rc['seeds']);jobs=a.jobs or int(rc['jobs'])
    methods=rc['methods'];out=ROOT/a.out
    model_sha=hashlib.sha256(model.read_bytes()).hexdigest()
    done=set()
    if out.exists():
        for line in out.read_text().splitlines():
            try:
                r=json.loads(line)
                if r.get('evals')==budget and r.get('budget')==budget and r.get('model_sha256')==model_sha:done.add((r['method'],r['seed']))
            except (ValueError,KeyError):pass
    tasks=[(m,s,budget,rc,str(model),model_sha) for m in methods for s in range(seeds) if (m,s) not in done]
    print('Surrogate:',model,'material:',oracle.material_id,'tasks pending:',len(tasks),'workers:',jobs,flush=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool,open(out,'a',buffering=1) as fp:
        for future in as_completed([pool.submit(one,t) for t in tasks]):
            r=future.result();fp.write(json.dumps(r)+'\n');print(r['method'],r['seed'],'best prediction',round(r['best_predicted_efficiency'],6),'evals',r['evals'],flush=True)
if __name__=='__main__':main()
