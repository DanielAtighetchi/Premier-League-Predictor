import json
from pathlib import Path
root=Path(__file__).resolve().parent.parent
configs=[]
for features in ('ratings','main','compact','main_prior','ratings_goal_strength365','ratings_prior','goal_strength365_prior'):
    for c in (.003,.03):
        configs.append(dict(family='logistic',features=features,params=dict(C=c),window=6,half_life=2))
for features in ('main','main_prior','ratings_goal_strength365'):
    configs.append(dict(family='cat',features=features,params=dict(iterations=250,depth=3,learning_rate=.04,l2_leaf_reg=20),window=6,half_life=2))
(root/'schedule_online.json').write_text(json.dumps(configs,indent=2)+'\n')
print(len(configs),'monthly refit configurations')
