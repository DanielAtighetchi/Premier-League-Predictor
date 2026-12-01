import json
from pathlib import Path
root=Path(__file__).resolve().parent.parent
configs=[dict(family='direct',features='market_only',params=dict(columns=[0,1,2]))]
for features in ('market_log','market_log_ratings','market_log_main','market_log_goal_strength365','market_log_xg_strength365'):
    for c in (.001,.01,.1):configs.append(dict(family='logistic',features=features,params=dict(C=c),half_life=2))
(root/'schedule_market.json').write_text(json.dumps(configs,indent=2)+'\n')
print(len(configs),'separate market-assisted/reference configurations')
