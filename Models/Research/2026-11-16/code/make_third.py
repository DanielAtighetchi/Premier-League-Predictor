import json
from pathlib import Path
root=Path(__file__).resolve().parent.parent
configs=[]
def add(family,features,params=None,**kw):configs.append(dict(family=family,features=features,params=params or {},**kw))
for feature in ('ratings_prior','main_prior','goal_strength365_prior','xg_strength365_prior','results_prior'):
    for c in (.001,.01,.1):add('logistic',feature,dict(C=c),half_life=2)
    add('cat',feature,dict(iterations=350,depth=3,learning_rate=.035,l2_leaf_reg=20),half_life=2)
for feature in ('goal_strength365','goal_strength180','goal_strength730','xg_strength365'):
    for half in (None,2):add('dixon',feature,half_life=half)
for feature in ('goal_strength365_prior','xg_strength365_prior'):
    for half in (None,2):add('dixon',feature,dict(promoted_effect=True),half_life=half)
for feature in ('ratings','compact','main','ratings_goal_strength365','main_goal_strength365','ratings_prior'):
    for depth in (2,3):
        add('cat',feature,dict(iterations=600,depth=depth,learning_rate=.025,l2_leaf_reg=30,boosting_type='Ordered'),half_life=2)
    add('hgb',feature,dict(max_iter=160,learning_rate=.035,max_leaf_nodes=3,min_samples_leaf=100,l2_regularization=50),half_life=2)
for feature in ('main','rich','xg','full'):
    add('hgb',feature,dict(max_iter=100,learning_rate=.04,max_leaf_nodes=7,min_samples_leaf=100,l2_regularization=50),window=5)
(root/'schedule_third.json').write_text(json.dumps(configs,indent=2)+'\n')
print(len(configs),'additional configurations')
