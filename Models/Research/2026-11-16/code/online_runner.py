"""Monthly-refitted chronological trials; no target-month results in weight fitting."""
import argparse,json,time
from pathlib import Path
from datetime import date
import numpy as np
from threadpoolctl import threadpool_limits
import research_data as rd
import experiment_runner as ex

def run(schedule,stage,first,last,deadline=None):
    meta,data=rd.load();games=meta['games'];years=np.asarray([int(g['season'][:4]) for g in games]);days=np.asarray([g['date'] for g in games]);months=np.asarray([g['date'][:7] for g in games]);y=data['y']
    goals=np.asarray([[g['home_goals'],g['away_goals']] for g in games]);configs=json.loads(Path(schedule).read_text())
    folder=ex.RUNS/stage;folder.mkdir(exist_ok=True)
    protocol=dict(stage=stage,first=first,last=last,schedule_sha256=rd.sha(Path(schedule)),
        feature_sha256=rd.sha(rd.CACHE/'features.npz'),auxiliary_feature_sha256=meta.get('auxiliary_hashes',{}),
        source_sha256=rd.sha(Path(__file__)),started_at=ex.stamp(),policy='Refit on strictly earlier calendar months; select on prior validation-season accuracy, then log loss.')
    (folder/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    for number,config in enumerate(configs,1):
        if deadline and time.time()>=deadline:break
        ident='online_'+ex.config_id(config);target=folder/ident;target.mkdir(exist_ok=True)
        started=time.time();predictions=np.full((len(games),3),np.nan);audit=[]
        needed=np.asarray([int(first[:4])-1<=year<=int(last[:4]) for year in years])
        x=data[config['features']]
        for month in sorted(set(months[needed])):
            idx=np.flatnonzero((months==month)&needed)
            cutoff=month+'-01';train_idx=np.flatnonzero(days<cutoff)
            if config.get('window'):
                min_year=int(month[:4])-config['window'];train_idx=train_idx[years[train_idx]>=min_year]
            if len(train_idx)<100:raise ValueError('Too little earlier training history')
            signature=ex.digest(dict(config=config,month=month,features=protocol['feature_sha256'],auxiliary=protocol['auxiliary_feature_sha256']))
            cache=target/(month+'.npz')
            if cache.exists():
                cached=np.load(cache,allow_pickle=False)
                if str(cached['signature'])==signature:predictions[idx]=cached['probabilities'];continue
            model=ex.make_model(config)
            with threadpool_limits(limits=2):
                ex.train(model,x[train_idx],y[train_idx],ex.weights(meta,train_idx,config),config,goals[train_idx])
                p=ex.predict(model,x[idx])
            predictions[idx]=p
            np.savez_compressed(cache,indices=idx,probabilities=p,signature=np.asarray(signature),training_max_date=np.asarray(max(days[train_idx])),cutoff=np.asarray(cutoff))
            audit.append(dict(month=month,training_matches=len(train_idx),max_training_date=str(max(days[train_idx])),cutoff=cutoff))
        folds=[];pooled=[];truth=[]
        for year in range(int(first[:4]),int(last[:4])+1):
            s=f'{year}-{str(year+1)[-2:]}';_,vi,ti=ex.indices(meta,s,config)
            vp,tp=predictions[vi],predictions[ti]
            folds.append(dict(test_season=s,validation=ex.metric(vp,y[vi]),test=ex.metric(tp,y[ti])))
            np.savez_compressed(target/(s+'.npz'),val_prob=vp,test_prob=tp,val_idx=vi,test_idx=ti,signature=np.asarray(ident))
            pooled.append(tp);truth.append(y[ti])
        summary=dict(id=ident,config=config,stage=stage,status='complete',folds=folds,
            pooled=ex.metric(np.concatenate(pooled),np.concatenate(truth)),duration_seconds=time.time()-started,
            completed_at=ex.stamp(),monthly_fit=True,monthly_audit=audit)
        (target/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        with (folder/'attempts.jsonl').open('a') as f:f.write(json.dumps(summary,separators=(',',':'))+'\n')
        print(f'[{number}/{len(configs)}] {ident} accuracy={summary["pooled"]["accuracy"]:.4f} loss={summary["pooled"]["log_loss"]:.4f} seconds={summary["duration_seconds"]:.1f}',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--schedule',required=True);p.add_argument('--stage',default='development_online')
    p.add_argument('--first',default='2016-17');p.add_argument('--last',default='2019-20');p.add_argument('--deadline',type=float);a=p.parse_args()
    run(a.schedule,a.stage,a.first,a.last,a.deadline)
