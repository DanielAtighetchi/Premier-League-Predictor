import json
from pathlib import Path
import numpy as np
import research_data as rd
import experiment_runner as ex
import ensemble_search as ens
ROOT=Path(__file__).resolve().parent.parent

def main():
    meta,data=rd.load();frozen=rd.read(ROOT/'frozen_finalists.json');rule=frozen['primary_strategy']['rule']
    source=next(k for k in rule['models'] if k.startswith('direct_'));other=next(k for k in rule['models'] if k.startswith('online_'))
    configs=json.loads((ROOT/'schedule_no_fifa_ablation.json').read_text());ablation='online_'+ex.config_id(configs[0])
    ps=[];ys=[];folds=[];all_idx=[]
    for year in range(2020,2026):
        s=f'{year}-{str(year+1)[-2:]}'
        a=dict(np.load(ROOT/'runs/robustness_no_fifa'/ablation/(s+'.npz'),allow_pickle=False))
        b=dict(np.load(ROOT/'runs/evaluation'/source/(s+'.npz'),allow_pickle=False))
        p,choice=ens.apply(rule,{source:b,other:a},data['y'][a['val_idx']])
        ps.append(p);ys.append(data['y'][a['test_idx']]);all_idx.append(a['test_idx'])
        folds.append(dict(season=s,metrics=ex.metric(p,data['y'][a['test_idx']]),mixture_weights=choice))
    result=dict(label='Frozen mixture with FIFA removed from the monthly logistic component',
        same_classifier_settings=configs[0],metrics=ex.metric(np.concatenate(ps),np.concatenate(ys)),folds=folds,
        scope='Post-primary fixed ablation. Not used to replace the primary or choose new parameters.')
    (ROOT/'runs/robustness/no_fifa_results.json').write_text(json.dumps(result,indent=2)+'\n')
    np.savez_compressed(ROOT/'runs/robustness/no_fifa.npz',probabilities=np.concatenate(ps),indices=np.concatenate(all_idx))
    print(json.dumps(result['metrics'],indent=2))

if __name__=='__main__':main()
