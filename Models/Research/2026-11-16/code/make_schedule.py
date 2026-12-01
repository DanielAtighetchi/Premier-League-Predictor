import json
from pathlib import Path

HERE=Path(__file__).resolve().parent.parent
configs=[]
def add(family,features,params,**kwargs):
    configs.append(dict(family=family,features=features,params=params,**kwargs))

# Broad, deliberately regularized first pass. Development outcomes only.
for features in ('ratings','main','contrasts','compact','rich','stats','xg','full','results_full','differences','main_identity','rich_identity'):
    for c in (.01,.1,1.):add('logistic',features,dict(C=c))
for features in ('main','compact','rich','stats','xg','full','results_full','rich_identity'):
    for leaves,reg in [(7,10.),(15,10.),(7,30.)]:
        add('hgb',features,dict(max_iter=220,learning_rate=.04,max_leaf_nodes=leaves,min_samples_leaf=60,l2_regularization=reg))
for features in ('main','compact','rich','stats','xg','full','results_full','rich_identity'):
    for depth in (3,5):add('cat',features,dict(iterations=400,depth=depth,learning_rate=.04,l2_leaf_reg=10))
for features in ('main','rich','full','results_full'):
    add('extra',features,dict(max_depth=8,min_samples_leaf=25,max_features=.7))
for features in ('ratings','compact','rich','xg','full','main_identity','rich_identity','results_identity'):
    add('poisson',features,dict(alpha=.5))

(HERE/'schedule_initial.json').write_text(json.dumps(configs,indent=2)+'\n')
print(len(configs),'initial configurations')
