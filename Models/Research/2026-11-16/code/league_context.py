"""Earlier-date league-wide home advantage and outcome-rate context."""
import itertools,json
from pathlib import Path
import numpy as np
import research_data as rd

def make():
    meta,data=rd.load();history=[];rows=[];audit=[];names=[]
    for day,group in itertools.groupby(meta['games'],key=lambda g:g['date']):
        batch=list(group);row=[];row_names=[]
        for n in (60,150,380):
            prior=history[-n:];size=len(prior)
            vals=[np.mean([g['home_goals']>g['away_goals'] for g in prior]) if size else np.nan,
                  np.mean([g['home_goals']==g['away_goals'] for g in prior]) if size else np.nan,
                  np.mean([g['home_goals'] for g in prior]) if size else np.nan,
                  np.mean([g['away_goals'] for g in prior]) if size else np.nan,size/n]
            row.extend(vals);row_names.extend(f'league_last{n}_'+f for f in ('home_win_rate','draw_rate','home_goals','away_goals','coverage'))
        rows.extend([row]*len(batch));names=row_names
        audit.append(dict(target_date=day,max_source_date=history[-1]['date'] if history else None,prior_matches=len(history)))
        history.extend(batch)
    context=np.asarray(rows);arrays={'league_context':context};schemas={'league_context':names}
    for base in ('ratings','main','main_prior','goal_strength365','ratings_goal_strength365'):
        key=base+'_context';arrays[key]=np.column_stack([data[base],context]);schemas[key]=meta['feature_names'][base]+names
    np.savez_compressed(rd.CACHE/'league_context.npz',**arrays)
    (rd.CACHE/'league_context_metadata.json').write_text(json.dumps(dict(feature_names=schemas,audit=audit,source_code_sha256=rd.sha(Path(__file__))),indent=2)+'\n')
    configs=[]
    for feature in ('ratings_context','main_context','main_prior_context','goal_strength365_context','ratings_goal_strength365_context'):
        for c in (.001,.01):configs.append(dict(family='logistic',features=feature,params=dict(C=c),half_life=2,refit=True,window=5))
    (rd.HERE.parent/'schedule_context.json').write_text(json.dumps(configs,indent=2)+'\n')
    print('League-context features and',len(configs),'configurations prepared',flush=True)

if __name__=='__main__':make()
