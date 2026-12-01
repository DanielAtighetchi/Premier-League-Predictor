import json
from pathlib import Path
HERE=Path(__file__).resolve().parent.parent
configs=[]
def add(family,features,params=None,**kwargs):configs.append(dict(family=family,features=features,params=params or {},**kwargs))
for kind in ('logistic','neural'):add('legacy','main',dict(kind=kind,epochs=400))
for strength in ('goal_strength365','goal_strength180','goal_strength730','xg_strength365'):
    add('direct',strength)
    for base in ('ratings','main'):
        for c in (.01,.1):add('logistic',base+'_'+strength,dict(C=c),half_life=3)
for features in ('ratings','main','compact','rich','xg','full','results_full','main_identity'):
    for window in (3,5,10):
        add('logistic',features,dict(C=.01),window=window)
    add('logistic',features,dict(C=.003),half_life=2)
for features in ('rich','full','differences','results_full'):
    for c in (.0001,.001):add('logistic',features,dict(C=c))
for features in ('ratings','main','contrasts','compact'):
    for c in (.1,1.):add('svc',features,dict(C=c,gamma='scale'))
    for k in (100,300):add('knn',features,dict(n_neighbors=k,weights='distance'))
    add('lda',features)
for features in ('rich','full','results_full'):
    for k in (20,50):add('logistic',features,dict(C=.01),feature_k=k,half_life=3)
for features in ('main','compact','ratings_goal_strength365','main_goal_strength365'):
    for alpha in (.01,1.):add('mlp',features,dict(hidden_layer_sizes=(24,12),alpha=alpha,learning_rate_init=.001))
(HERE/'schedule_followup.json').write_text(json.dumps(configs,indent=2)+'\n')
print(len(configs),'follow-up configurations')
