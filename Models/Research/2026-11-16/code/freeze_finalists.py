import json
from pathlib import Path
import experiment_runner as ex
ROOT=Path(__file__).resolve().parent.parent

def no_fifa(feature):
    return feature.startswith(('goal_strength','xg_strength','results','form_','prior_quality','league_context'))

def main():
    rows=[]
    for path in (ROOT/'runs').glob('development*/*/summary.json'):
        r=json.loads(path.read_text())
        if r['status']=='complete':r['folder']=str(path.parent);rows.append(r)
    independent=[r for r in rows if 'market' not in r['config']['features']]
    independent.sort(key=lambda r:(-r['pooled']['accuracy'],r['pooled']['log_loss']))
    ensemble=json.loads((ROOT/'ensemble_development.json').read_text())
    rules=ensemble['results'][:5]
    for kind in ('fixed','stack'):
        candidate=next(r for r in ensemble['results'] if r['rule']['kind']==kind)
        if candidate not in rules:rules.append(candidate)
    lookup={r['id']:r for r in rows};lookup.update({r['id']:r for r in ensemble['base_candidates']})
    chosen={}
    for rule in rules:
        for ident in rule['rule']['models']:chosen[ident]=lookup[ident]
    for family in sorted({r['config']['family'] for r in independent}):
        r=next(r for r in independent if r['config']['family']==family);chosen[r['id']]=r
    for predicate in [lambda r:r.get('monthly_fit'),lambda r:no_fifa(r['config']['features']),
                      lambda r:r['config']['features'].startswith('goal_strength'),
                      lambda r:r['config']['family']=='legacy' and r['config']['params'].get('kind')=='logistic']:
        r=next(r for r in independent if predicate(r));chosen[r['id']]=r
    market=sorted((r for r in rows if 'market' in r['config']['features']),key=lambda r:(-r['pooled']['accuracy'],r['pooled']['log_loss']))
    for r in [market[0],next(r for r in market if r['config']['family']=='direct')]:chosen[r['id']]=r
    controls=[dict(family='legacy',features='form_only',params=dict(kind='logistic',epochs=400)),
              dict(family='legacy',features='ratings',params=dict(kind='frequency',epochs=400))]
    for config in controls:
        ident=ex.config_id(config);chosen[ident]=dict(id=ident,config=config,status='predefined_control',monthly_fit=False)
    models=[dict(id=r['id'],config=r['config'],monthly_fit=r.get('monthly_fit',False),
                 development_metrics=r.get('pooled'),development_source=r.get('folder'),
                 market_assisted='market' in r['config']['features'],no_fifa=no_fifa(r['config']['features'])) for r in chosen.values()]
    winner=rules[0]
    frozen=dict(frozen_at=ex.stamp(),evaluation_first='2020-21',evaluation_last='2025-26',
        development_first='2016-17',development_last='2019-20',
        primary_strategy=winner,models=models,ensemble_rules=rules,
        development_base_configurations=len(rows),development_ensemble_rules_this_pass=ensemble['rules_tested'],
        choice='Highest pooled development accuracy, then lower development log loss. Never selected using evaluation-season scores.',
        historical_limit='The six evaluation seasons were already inspected in earlier sessions. They are retrospective, not newly untouched prospective tests.')
    (ROOT/'frozen_finalists.json').write_text(json.dumps(frozen,indent=2)+'\n')
    (ROOT/'schedule_evaluation.json').write_text(json.dumps([r['config'] for r in models if not r['monthly_fit']],indent=2)+'\n')
    (ROOT/'schedule_evaluation_online.json').write_text(json.dumps([r['config'] for r in models if r['monthly_fit']],indent=2)+'\n')
    print('FROZEN',len(models),'base candidates,',len(rules),'ensemble strategies; primary',winner['id'],flush=True)
    print('Primary development accuracy',winner['pooled']['accuracy'],flush=True)

if __name__=='__main__':main()
