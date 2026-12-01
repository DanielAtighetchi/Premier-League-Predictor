"""Search development-only convex ensembles and validation-trained stackers."""
import itertools,json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import experiment_runner as ex
import research_data as rd

ROOT=Path(__file__).resolve().parent.parent

def candidates():
    rows=[]
    for path in (ROOT/'runs').glob('development*/*/summary.json'):
        s=json.loads(path.read_text())
        if s['status']!='complete' or 'market' in s['config']['features']:continue
        if len(s['folds'])!=4:continue
        s['folder']=str(path.parent);rows.append(s)
    selected={}
    ordered=sorted(rows,key=lambda s:(-s['pooled']['accuracy'],s['pooled']['log_loss']))
    for s in ordered[:8]:selected[s['id']]=s
    for family in sorted({s['config']['family'] for s in rows}):
        eligible=[s for s in ordered if s['config']['family']==family]
        for s in eligible[:1]:selected[s['id']]=s
    for term in ('goal_strength365','xg_strength365','prior'):
        eligible=[s for s in ordered if term in s['config']['features']]
        for s in eligible[:2]:selected[s['id']]=s
    previous=ROOT/'ensemble_development_pass1.json'
    if previous.exists():
        old=json.loads(previous.read_text());lookup={s['id']:s for s in old['base_candidates']}
        for result in old['results'][:5]:
            for key in result['rule']['models']:selected.setdefault(key,lookup[key])
    return list(selected.values())

def apply(rule,fold_data,yval):
    ids=rule['models'];vp=[fold_data[k]['val_prob'] for k in ids];tp=[fold_data[k]['test_prob'] for k in ids]
    chosen=None
    if rule['kind']=='fixed':
        chosen=rule['weights'];p=sum(w*v for w,v in zip(chosen,tp))
    elif rule['kind']=='validation_mix':
        options=[]
        for w in (0,.25,.5,.75,1):
            pval=w*vp[0]+(1-w)*vp[1];score=ex.metric(pval,yval)
            options.append((score['accuracy'],-score['log_loss'],w))
        w=max(options)[2];chosen=[w,1-w];p=w*tp[0]+(1-w)*tp[1]
    elif rule['kind']=='stack':
        valx=np.column_stack([np.log(np.clip(p,1e-8,1)) for p in vp]);testx=np.column_stack([np.log(np.clip(p,1e-8,1)) for p in tp])
        scaler=StandardScaler().fit(valx);model=LogisticRegression(C=rule['C'],max_iter=1500,random_state=42)
        model.fit(scaler.transform(valx),yval);p=model.predict_proba(scaler.transform(testx))
        chosen=dict(coefficients=model.coef_.tolist(),intercepts=model.intercept_.tolist(),validation_samples=len(yval),
                    scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist(),classes=model.classes_.tolist())
    else:raise ValueError('Unknown ensemble kind')
    return p/p.sum(axis=1,keepdims=True),chosen

def main():
    meta,data=rd.load();selected=candidates();ids=[s['id'] for s in selected]
    source={s['id']:s for s in selected};folds={}
    for year in range(2016,2020):
        season=f'{year}-{str(year+1)[-2:]}'
        folds[season]={key:dict(np.load(Path(source[key]['folder'])/(season+'.npz'),allow_pickle=False)) for key in ids}
    rules=[]
    for a,b in itertools.combinations(ids,2):
        for w in (.2,.4,.5,.6,.8):rules.append(dict(kind='fixed',models=[a,b],weights=[w,1-w]))
        rules.append(dict(kind='validation_mix',models=[a,b]))
    rng=np.random.default_rng(42)
    for _ in range(min(300,len(ids)**2)):
        chosen=sorted(rng.choice(ids,size=3,replace=False).tolist());rules.append(dict(kind='fixed',models=chosen,weights=[1/3]*3))
    for n in (2,4,8,len(ids)):
        for c in (.001,.01,.1,1.):rules.append(dict(kind='stack',models=ids[:n],C=c))
    results=[]
    for number,rule in enumerate(rules):
        ps=[];ys=[];per_season=[]
        for season,inputs in folds.items():
            sample=next(iter(inputs.values()));vi=sample['val_idx'];ti=sample['test_idx']
            p,choice=apply(rule,inputs,data['y'][vi]);ps.append(p);ys.append(data['y'][ti])
            per_season.append(dict(season=season,metrics=ex.metric(p,data['y'][ti]),choice=choice))
        result=dict(id='ensemble_'+ex.digest(rule),rule=rule,pooled=ex.metric(np.concatenate(ps),np.concatenate(ys)),folds=per_season)
        results.append(result)
    results.sort(key=lambda r:(-r['pooled']['accuracy'],r['pooled']['log_loss']))
    output=dict(base_candidates=selected,rules_tested=len(results),results=results,scope='Development seasons 2016-17 through 2019-20 only. No 2020-26 evaluation labels used for ensemble search.')
    (ROOT/'ensemble_development.json').write_text(json.dumps(output,indent=2)+'\n')
    print('Ensemble rules tested:',len(results),'base models:',len(ids),flush=True)
    for result in results[:10]:print(result['id'],result['pooled']['accuracy'],result['pooled']['log_loss'],result['rule'],flush=True)

if __name__=='__main__':main()
