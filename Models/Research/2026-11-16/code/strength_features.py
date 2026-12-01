"""Monthly, causal attack/defence estimates from earlier goals or historical xG."""
import json
import time
from collections import Counter
from pathlib import Path
from datetime import date
import numpy as np
from scipy.stats import poisson
from sklearn.linear_model import PoissonRegressor
from threadpoolctl import threadpool_limits
import research_data as rd

def probabilities(means):
    support=np.arange(24)
    home=poisson.pmf(support[None,:],means[:,0,None]);away=poisson.pmf(support[None,:],means[:,1,None])
    joint=home[:,:,None]*away[:,None,:]
    p=np.column_stack([np.tril(joint,-1).sum(axis=(1,2)),np.trace(joint,axis1=1,axis2=2),np.triu(joint,1).sum(axis=(1,2))])
    return p/p.sum(axis=1,keepdims=True)

def make():
    meta,data=rd.load();games=meta['games'];teams=sorted({g[s] for g in games for s in ('home','away')});lookup={t:i for i,t in enumerate(teams)}
    days=np.asarray([date.fromisoformat(g['date']).toordinal() for g in games]);months=np.asarray([g['date'][:7] for g in games]);n=len(teams)
    designs=[]
    for home in (True,False):
        design=np.zeros((len(games),2*n+1))
        for i,g in enumerate(games):
            side,other=('home','away') if home else ('away','home')
            design[i,lookup[g[side]]]=1;design[i,n+lookup[g[other]]]=1;design[i,-1]=float(home)
        designs.append(design)
    targets={'goals':np.asarray([[g['home_goals'],g['away_goals']] for g in games],dtype=float)}
    xg=rd.read(rd.PROJECT/'Data/Expected Goals/premier_league_xg.json')
    xindex={r['fixture_id']:r for r in xg['match_xg']}
    targets['xg']=np.asarray([[xindex[g['id']]['home_xg'],xindex[g['id']]['away_xg']] if g['id'] in xindex else [np.nan,np.nan] for g in games])
    configs=[('goal_strength365','goals',365,.002,1460),('goal_strength180','goals',180,.002,1095),
             ('goal_strength730','goals',730,.005,2190),('xg_strength365','xg',365,.005,1095)]
    arrays={};names={};audits=[]
    for name,target,half,alpha,lookback in configs:
        started=time.time();values=np.zeros((len(games),13));last_model=None
        for month in sorted(set(months)):
            target_idx=np.flatnonzero(months==month)
            cutoff=date.fromisoformat(month+'-01').toordinal()
            prior=np.flatnonzero((days<cutoff)&(days>=cutoff-lookback)&np.isfinite(targets[target]).all(axis=1))
            if len(prior)>=80:
                x=np.vstack([designs[0][prior],designs[1][prior]])
                y=np.concatenate([targets[target][prior,0],targets[target][prior,1]])
                weights=2.**(-(cutoff-days[prior])/half);weights=np.concatenate([weights,weights]);weights/=weights.mean()
                model=PoissonRegressor(alpha=alpha,max_iter=700,tol=1e-7)
                with threadpool_limits(limits=2):model.fit(x,y,sample_weight=weights)
                means=np.column_stack([model.predict(d[target_idx]) for d in designs]);means=np.clip(means,.03,8)
                coefs=model.coef_;intercept=model.intercept_
                counts=Counter(games[i][s] for i in prior for s in ('home','away'))
            else:
                means=np.tile([1.5,1.2],(len(target_idx),1));coefs=np.zeros(2*n+1);intercept=np.log(1.35);counts=Counter()
            probs=probabilities(means)
            for j,i in enumerate(target_idx):
                h,a=lookup[games[i]['home']],lookup[games[i]['away']]
                values[i]=[*means[j],*probs[j],coefs[h],coefs[a],coefs[n+h],coefs[n+a],
                           intercept,coefs[-1],counts[games[i]['home']],counts[games[i]['away']]]
            audits.append(dict(feature_set=name,month=month,cutoff_date=date.fromordinal(cutoff).isoformat(),
                max_training_date=date.fromordinal(int(days[prior].max())).isoformat() if len(prior) else None,
                training_matches=len(prior),first_target_date=games[target_idx[0]]['date'],
                model_target=target,half_life_days=half,alpha=alpha))
        arrays[name]=values;names[name]=[name+'_'+k for k in ['expected_home_goals','expected_away_goals','p_home','p_draw','p_away',
            'home_attack','away_attack','home_defence','away_defence','goal_intercept','home_advantage','home_history','away_history']]
        print(name,'computed in',round(time.time()-started,1),'seconds',flush=True)
    # Rating-based and no-FIFA inputs remain separately identifiable.
    for strength in list(arrays):
        for base in ('ratings','main','results'):
            key=base+'_'+strength;arrays[key]=np.column_stack([data[base],arrays[strength]])
            names[key]=meta['feature_names'][base]+names[strength]
    np.savez_compressed(rd.CACHE/'strength.npz',**arrays)
    (rd.CACHE/'strength_metadata.json').write_text(json.dumps(dict(feature_names=names,audit=audits,
        description='Monthly attack/defence Poisson models use results strictly before month start, including earlier results from a target season. The final classifier can remain frozen while these causal features update.',
        source_code_sha256=rd.sha(Path(__file__))),indent=2)+'\n')

if __name__=='__main__':make()
