"""Predeclared robustness checks; these never replace the frozen primary strategy."""
import json
from collections import defaultdict
from datetime import date
from pathlib import Path
import numpy as np
from sklearn.linear_model import PoissonRegressor
from threadpoolctl import threadpool_limits
import research_data as rd
import experiment_runner as ex
import strength_features as strength
import ensemble_search as ens

ROOT=Path(__file__).resolve().parent.parent

def xg_lag_predictions(meta,lag_days):
    games=meta['games'];xg=rd.read(rd.PROJECT/'Data/Expected Goals/premier_league_xg.json');lookup={r['fixture_id']:r for r in xg['match_xg']}
    targets=np.asarray([[lookup[g['id']]['home_xg'],lookup[g['id']]['away_xg']] if g['id'] in lookup else [np.nan,np.nan] for g in games])
    teams=sorted({g[s] for g in games for s in ('home','away')});team_index={t:i for i,t in enumerate(teams)};n=len(teams)
    days=np.asarray([date.fromisoformat(g['date']).toordinal() for g in games]);months=np.asarray([g['date'][:7] for g in games])
    designs=[]
    for home in (True,False):
        x=np.zeros((len(games),2*n+1))
        for i,g in enumerate(games):
            a,b=('home','away') if home else ('away','home')
            x[i,team_index[g[a]]]=1;x[i,n+team_index[g[b]]]=1;x[i,-1]=float(home)
        designs.append(x)
    probabilities=np.full((len(games),3),np.nan);audit=[]
    for month in sorted(set(months)):
        ti=np.flatnonzero(months==month);cutoff=date.fromisoformat(month+'-01').toordinal()
        train=np.flatnonzero((days<cutoff-lag_days)&(days>=cutoff-1095)&np.isfinite(targets).all(axis=1))
        if len(train)>=80:
            x=np.vstack([designs[0][train],designs[1][train]]);y=np.concatenate([targets[train,0],targets[train,1]])
            w=2.**(-(cutoff-days[train])/365);w=np.concatenate([w,w]);w/=w.mean()
            model=PoissonRegressor(alpha=.005,max_iter=700,tol=1e-7)
            with threadpool_limits(limits=2):model.fit(x,y,sample_weight=w)
            means=np.clip(np.column_stack([model.predict(d[ti]) for d in designs]),.03,8)
        else:means=np.tile([1.5,1.2],(len(ti),1))
        probabilities[ti]=strength.probabilities(means)
        audit.append(dict(month=month,availability_lag_days=lag_days,max_training_date=date.fromordinal(int(days[train].max())).isoformat() if len(train) else None,
            model_cutoff=date.fromordinal(cutoff).isoformat(),required_result_cutoff=date.fromordinal(cutoff-lag_days).isoformat()))
    return probabilities,audit

def run():
    meta,data=rd.load();frozen=rd.read(ROOT/'frozen_finalists.json');primary=frozen['primary_strategy']['rule'];seasons=[f'{year}-{str(year+1)[-2:]}' for year in range(2020,2026)]
    output=ROOT/'runs/robustness';output.mkdir(exist_ok=True)
    protocol=dict(started_at=ex.stamp(),fixed_after_primary=True,
        scope='Sensitivity checks only. No result is used to replace or retune the frozen primary strategy.',
        xg_lags=[0,1,7],fifa_ablation='Same monthly logistic settings, remove the eight FIFA inputs; preserve current form and prior quality.')
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    summaries={}
    for lag in (0,1,7):
        probs,audit=xg_lag_predictions(meta,lag);ps=[];ys=[];folds=[]
        for season in seasons:
            _,vi,ti=ex.indices(meta,season,{})
            # Preserve the original component order and validation-based weight rule exactly.
            other=next(k for k in primary['models'] if k.startswith('online_'))
            cached=dict(np.load(ROOT/'runs/evaluation_online'/other/(season+'.npz'),allow_pickle=False))
            source_key=next(k for k in primary['models'] if k!=other)
            inputs={other:cached,source_key:dict(val_prob=probs[vi],test_prob=probs[ti])}
            p,choice=ens.apply(primary,inputs,data['y'][vi]);ps.append(p);ys.append(data['y'][ti])
            folds.append(dict(season=season,metrics=ex.metric(p,data['y'][ti]),mixture_weights=choice))
        result=dict(xg_lag_days=lag,metrics=ex.metric(np.concatenate(ps),np.concatenate(ys)),folds=folds,audit=audit)
        summaries['xg_lag_'+str(lag)]=result
        np.savez_compressed(output/('xg_lag_'+str(lag)+'.npz'),probabilities=np.concatenate(ps),indices=np.concatenate([ex.indices(meta,s,{})[2] for s in seasons]))
        print('xG availability lag',lag,'days:',result['metrics']['accuracy'],flush=True)
    (output/'xg_lag_results.json').write_text(json.dumps(summaries,indent=2)+'\n')

if __name__=='__main__':run()
