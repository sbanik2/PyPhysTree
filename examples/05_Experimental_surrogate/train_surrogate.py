"""Automated experimental efficiency surrogate selection using Optuna and sklearn/CatBoost.

Run from this directory: python -u train_surrogate.py
The experimental CSV is provided under data/.
"""
from __future__ import annotations
import argparse, hashlib, json, math, warnings
from pathlib import Path
import joblib, numpy as np, pandas as pd, yaml
import optuna
from optuna.samplers import TPESampler
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from catboost import CatBoostRegressor

ROOT = Path(__file__).resolve().parent

def load_config(path):
    with open(path) as f: return yaml.safe_load(f)

def load_dataset(cfg):
    dc=cfg['data'];path=ROOT/dc['path']
    if not path.is_file():raise FileNotFoundError(f'Missing experimental CSV: {path}')
    raw=pd.read_csv(path,low_memory=False)
    if dc.get('skip_metadata_rows',0):raw=raw.iloc[int(dc['skip_metadata_rows']):].copy()
    geometry=list(dc['geometry_features'])
    expected=['TargetHeight','WallThickness','AveragePerimeter']+[f'x{i}' for i in range(1,9)]
    if geometry!=expected:raise ValueError(f'This benchmark requires the paper-defined 11D design vector in exact order: {expected}')
    material=list(dc.get('material_features',[]))
    features=geometry+material
    required=features+[dc['target'],dc['valid_column'],dc['material_id_column']]
    missing=[name for name in required if name not in raw.columns]
    if missing:raise ValueError(f'Missing expected CSV fields: {missing}; available: {raw.columns.tolist()}')
    valid=pd.to_numeric(raw[dc['valid_column']],errors='coerce')>0
    raw=raw.loc[valid].copy()
    n_valid=len(raw)
    material_col=dc.get('material_column');material_value=dc.get('material_value')
    if material_col:
        if material_col not in raw:raise ValueError(f'Missing material filter column: {material_col}')
        if material_value is None:raise ValueError('material_value is required with material_column')
        raw=raw.loc[raw[material_col].astype(str)==str(material_value)].copy()
    frame=raw[features+[dc['target']]].apply(pd.to_numeric,errors='coerce')
    mid=pd.to_numeric(raw[dc['material_id_column']],errors='coerce')
    keep=np.isfinite(frame.to_numpy()).all(axis=1)&np.isfinite(mid.to_numpy())
    clean=frame.loc[keep].copy();clean['__material_id__']=mid.loc[keep].astype(int)
    indices=raw.index[keep].tolist()
    # BLIND HOLDOUT: top 5% unique geometries by measured mean efficiency.
    # All replicates and all material instances of each held-out geometry are removed.
    # Ranking at the geometry level avoids leaking the same geometry into training.
    precision=int(dc['group_precision'])
    group_rows=np.round(clean[geometry].to_numpy(dtype=float), precision)
    group_keys, inverse=np.unique(group_rows, axis=0, return_inverse=True)
    means=np.bincount(inverse,weights=clean[dc['target']].to_numpy(dtype=float))/np.bincount(inverse)
    count=max(1,int(np.ceil(float(dc.get('top_holdout_fraction',0.05))*len(group_keys))))
    # Deterministic tie-break by canonical group-index order.
    selected=np.argsort(-means,kind='stable')[:count]
    heldmask=np.isin(inverse,selected)
    held=clean.loc[heldmask].copy()
    held.insert(0,'source_row_index',np.asarray(indices)[heldmask])
    holdfile=ROOT/dc.get('top_holdout_file','heldout_top5.csv')
    held.to_csv(holdfile,index=False)
    clean=clean.loc[~heldmask].copy()
    indices=np.asarray(indices)[~heldmask].tolist()
    print(f'Blind high-efficiency holdout: {count}/{len(group_keys)} unique geometries ({count/len(group_keys):.2%}); {int(heldmask.sum())} records held out; saved {holdfile.name}')
    if len(clean)<100:raise ValueError(f'Only {len(clean)} eligible complete experimental rows')
    print(f'CSV valid rows (Valid > 0): {n_valid}; rows after optional material filter and complete-case check: {len(clean)}')
    return clean,geometry,material,indices,path,n_valid,count,int(heldmask.sum()),holdfile.name

def make_model(trial,seed,n_jobs):
    typ=trial.suggest_categorical('model',['ExtraTrees','RandomForest','HistGradientBoosting','CatBoost'])
    depth=trial.suggest_int('max_depth',4,18)
    leaf=trial.suggest_int('min_samples_leaf',1,8)
    if typ=='ExtraTrees':
        return ExtraTreesRegressor(n_estimators=trial.suggest_int('n_estimators',100,400,step=100),max_depth=depth,min_samples_leaf=leaf,max_features=trial.suggest_float('max_features',0.65,1.0),n_jobs=n_jobs,random_state=seed)
    if typ=='RandomForest':
        return RandomForestRegressor(n_estimators=trial.suggest_int('n_estimators',100,400,step=100),max_depth=depth,min_samples_leaf=leaf,max_features=trial.suggest_float('max_features',0.65,1.0),n_jobs=n_jobs,random_state=seed)
    if typ=='HistGradientBoosting':
        return HistGradientBoostingRegressor(max_iter=trial.suggest_int('max_iter',120,420,step=100),max_depth=depth,min_samples_leaf=max(leaf*2,10),learning_rate=trial.suggest_float('learning_rate',0.015,0.14,log=True),l2_regularization=trial.suggest_float('l2_regularization',1e-5,1.0,log=True),random_state=seed)
    return CatBoostRegressor(iterations=trial.suggest_int('iterations',200,600,step=200),depth=min(depth,10),learning_rate=trial.suggest_float('learning_rate',0.02,0.15,log=True),l2_leaf_reg=trial.suggest_float('l2_leaf_reg',1,8),loss_function='RMSE',verbose=False,thread_count=n_jobs,random_seed=seed,allow_writing_files=False)

def build_model_from_params(params,seed,n_jobs):
    class FrozenTrial:
        def __init__(self,p): self.p=p
        def suggest_categorical(self,n,choices): return self.p[n]
        def suggest_int(self,n,a,b,step=1): return self.p[n]
        def suggest_float(self,n,a,b,log=False): return self.p[n]
    return make_model(FrozenTrial(params),seed,n_jobs)

def metrics(y,p):
    return {'mae':float(mean_absolute_error(y,p)), 'rmse':float(np.sqrt(mean_squared_error(y,p))), 'r2':float(r2_score(y,p))}

def run(cfg):
    data,geometry,material,source_indices,source_path,n_valid,count,n_held,holdfile=load_dataset(cfg)
    tc=cfg['training'];seed=int(tc['seed']);n_jobs=int(tc['n_jobs'])
    features=geometry+material
    X=data[features].to_numpy(dtype=float)
    y=data[cfg['data']['target']].to_numpy(dtype=float)
    filament=data['__material_id__'].to_numpy(dtype=int)
    # Group repeated geometries together even if tested on several different filaments.
    precision=int(cfg['data']['group_precision'])
    _,groups=np.unique(np.round(data[geometry].to_numpy(dtype=float),precision),axis=0,return_inverse=True)
    splitter=GroupShuffleSplit(n_splits=1,test_size=float(tc['test_fraction']),random_state=seed)
    fit_test,test=next(splitter.split(X,y,groups))
    vrel=float(tc['validation_fraction'])/(1.-float(tc['test_fraction']))
    ta,va=next(GroupShuffleSplit(n_splits=1,test_size=vrel,random_state=seed+1).split(X[fit_test],y[fit_test],groups[fit_test]))
    train,validation=fit_test[ta],fit_test[va]
    if min(len(train),len(validation),len(test))<20:raise RuntimeError('Insufficient rows in split')
    nfold=min(int(tc['cv_folds']),len(np.unique(groups[train])))
    if nfold<3:raise ValueError('At least three unique geometry groups required')
    print(f'Loaded {len(X)} rows, {len(np.unique(groups))} unique geometries, {len(geometry)} controllable geometric inputs and {len(material)} fixed material descriptors')
    print('Geometry:',geometry,'; material descriptors:',material)
    print(f'Train={len(train)}, validation={len(validation)}, test={len(test)}; test is sealed until final evaluation')
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cv=GroupKFold(n_splits=nfold)
    def objective(trial):
        scores=[]
        for f,(tr,va) in enumerate(cv.split(X[train],y[train],groups[train])):
            model=make_model(trial,seed+f,n_jobs)
            model.fit(X[train][tr],y[train][tr])
            scores.append(float(mean_absolute_error(y[train][va],model.predict(X[train][va]))))
        return float(np.mean(scores))
    study=optuna.create_study(direction='minimize',sampler=TPESampler(seed=seed))
    study.optimize(objective,n_trials=int(tc['trials']),n_jobs=1,show_progress_bar=False)
    trials=[{'trial':t.number,'cv_mae':t.value,'state':str(t.state),**t.params} for t in study.trials]
    pd.DataFrame(trials).sort_values('cv_mae').to_csv(ROOT/cfg['paths']['leaderboard'],index=False)
    candidates=[]
    for t in sorted([t for t in study.trials if t.value is not None and math.isfinite(t.value)],key=lambda t:t.value)[:min(5,len(study.trials))]:
        model=build_model_from_params(t.params,seed,n_jobs);model.fit(X[train],y[train])
        candidates.append((float(mean_absolute_error(y[validation],model.predict(X[validation]))),t))
    if not candidates:raise RuntimeError('No successful AutoML candidate')
    val_score,best=min(candidates,key=lambda z:z[0])
    print('Best model:',best.params['model'],'CV MAE:',best.value,'validation MAE:',val_score)
    # Refit using train+validation data ONLY. Test data have never been used in fitting or tuning.
    fit=np.sort(np.r_[train,validation])
    final=build_model_from_params(best.params,seed,n_jobs)
    final.fit(X[fit],y[fit])
    p=final.predict(X[test]);test_metrics=metrics(y[test],p)
    baseline=float(mean_absolute_error(y[test],np.full(len(test),np.median(y[fit]))))
    improved=1-test_metrics['mae']/max(baseline,1e-12)
    trustworthy=test_metrics['r2']>=float(tc['min_test_r2']) and improved>=float(tc['min_mae_improvement_vs_median'])
    material_lookup={}
    # Only use fitting-set information for defining material choices for later optimization.
    if material:
        for m in np.unique(filament[fit]):
            ids=fit[filament[fit]==m]
            material_lookup[str(int(m))]={'descriptors':np.median(X[ids,len(geometry):],axis=0).tolist(),'n_fit':int(len(ids))}
        default_mat=max(material_lookup,key=lambda k:material_lookup[k]['n_fit'])
    else: default_mat=None
    report={'source_url':'https://open.bu.edu/items/871d47cb-a12c-4ebb-8623-92df97353ea9',
        'dataset_sha256':hashlib.sha256(source_path.read_bytes()).hexdigest(),
        'n_valid_before_material_filter':n_valid,'blind_holdout_unique_geometries':count,'blind_holdout_records':n_held,'blind_holdout_file':holdfile,'blind_holdout_rule':'top 5% unique geometries ranked by mean experimental efficiency across available filament measurements; all records of those geometries removed before splitting','n_total':len(X),'n_train':len(train),'n_validation':len(validation),'n_test':len(test),
        'n_unique_geometries':int(len(np.unique(groups))),'geometry_features':geometry,'material_features':material,
        'feature_order':features,'target':cfg['data']['target'],'model':best.params,'cv_mae':best.value,
        'validation_mae':val_score,'test':test_metrics,'test_median_baseline_mae':baseline,
        'test_improvement_fraction':float(improved),'meets_quality_gate':bool(trustworthy),
        'n_training_unique_geometries':int(len(np.unique(groups[fit]))),
        'material_filter':{'column':cfg['data'].get('material_column'),'value':cfg['data'].get('material_value')},
        'default_optimization_filament_id':default_mat,
        'note':'11 geometry variables following Snapp et al. (2024); extra material descriptors are fixed during geometry optimization. Surrogate predictions are not experimental confirmation of new designs.'}
    artifact={'model':final,'features':features,'geometry_features':geometry,'material_features':material,
        'lower_bounds':np.min(X[fit,:len(geometry)],axis=0),
        'upper_bounds':np.max(X[fit,:len(geometry)],axis=0),
        'material_lookup':material_lookup,'default_material_id':default_mat,'report':report}
    joblib.dump(artifact,ROOT/cfg['paths']['model'],compress=3)
    (ROOT/cfg['paths']['report']).write_text(json.dumps(report,indent=2))
    (ROOT/cfg['paths']['splits']).write_text(json.dumps({'source_row_positions':{'train':train.tolist(),'validation':validation.tolist(),'test':test.tolist()},
       'source_dataframe_indices':[int(i) if isinstance(i,(int,np.integer)) else str(i) for i in source_indices]},indent=2))
    print('TEST:',test_metrics,'median baseline MAE:',baseline,'quality gate:',trustworthy)
    print('Fixed-material choices:',len(material_lookup),'default filament:',default_mat)
    print('Saved model:',ROOT/cfg['paths']['model'])
    if not trustworthy:print('WARNING: surrogate failed quality gate; DO NOT claim accurate experimental prediction')
    return report

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--settings',default='paper_settings.yaml');args=ap.parse_args()
    run(load_config(ROOT/args.settings))
