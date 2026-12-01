"""Chronological model search. Development and evaluation are saved separately."""
import argparse
import hashlib
import json
import time
import sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from scipy.stats import poisson
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor,ExtraTreesClassifier,RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression,PoissonRegressor
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis,QuadraticDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest,f_classif
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import joblib
import research_data
import learner

HERE=Path(__file__).resolve().parent;WORK=HERE.parent;RUNS=WORK/'runs'
if __name__=='__main__':sys.modules['experiment_runner']=sys.modules[__name__]

def stamp():return datetime.now(timezone.utc).isoformat()
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()[:12]
def config_id(config):return config['family']+'_'+config['features']+'_'+digest(config)

def metric(p,y):
    p=np.asarray(p);y=np.asarray(y)
    if p.shape!=(len(y),3) or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(axis=1),1):raise ValueError('Invalid three-way probabilities')
    picks=p.argmax(axis=1);loss=-np.log(np.clip(p[np.arange(len(y)),y],1e-12,1))
    return dict(matches=len(y),accuracy=float(np.mean(picks==y)),log_loss=float(loss.mean()),
        brier=float(np.mean(np.sum((p-np.eye(3)[y])**2,axis=1))),correct=int(np.sum(picks==y)),
        draw_picks=int(np.sum(picks==1)),draw_recall=float(np.sum((picks==1)&(y==1))/max(1,np.sum(y==1))))

def indices(meta,test_season,config):
    seasons=np.asarray([g['season'] for g in meta['games']]);year=int(test_season[:4]);validation=f'{year-1}-{str(year)[-2:]}'
    train=seasons<validation
    window=config.get('window')
    if window:train &= np.asarray([int(s[:4])>=year-1-window for s in seasons])
    val=seasons==validation;test=seasons==test_season
    if min(train.sum(),val.sum(),test.sum())<100 or val.sum()!=380 or test.sum()!=380:raise ValueError('Invalid chronological split')
    return np.flatnonzero(train),np.flatnonzero(val),np.flatnonzero(test)

def weights(meta,idx,config):
    half=config.get('half_life')
    if not half:return np.ones(len(idx))
    years=np.asarray([int(meta['games'][i]['season'][:4]) for i in idx]);w=2.**(-(years.max()-years)/half)
    return w/w.mean()

def preprocess(model):
    return Pipeline([('imputer',SimpleImputer(strategy='mean',add_indicator=True,keep_empty_features=True)),
                     ('scale',StandardScaler()),('model',model)])

class DirectProbabilities:
    def __init__(self,columns=(2,3,4)):self.columns=columns;self.classes_=np.arange(3)
    def fit(self,x,y,sample_weight=None):return self
    def predict_proba(self,x):
        p=x[:,self.columns]
        return p/p.sum(axis=1,keepdims=True)

class LegacyClassifier:
    def __init__(self,kind='logistic',epochs=400):self.kind=kind;self.epochs=epochs;self.classes_=np.arange(3)
    def fit(self,x,y,sample_weight=None):
        if sample_weight is not None and not np.allclose(sample_weight,1):raise ValueError('Legacy control requires unweighted fitting')
        observed=np.isfinite(x);counts=observed.sum(axis=0)
        self.means=np.divide(np.where(observed,x,0).sum(axis=0),counts,out=np.zeros(x.shape[1]),where=counts>0)
        self.model=learner.fit_model(self.kind,np.where(np.isnan(x),self.means,x),y,self.epochs)
        return self
    def predict_proba(self,x):return learner.probabilities(self.model,np.where(np.isnan(x),self.means,x))

class DixonColes:
    def __init__(self,promoted_effect=False,ridge=.01):
        self.promoted_effect=promoted_effect;self.ridge=ridge;self.classes_=np.arange(3)
    def means(self,x,theta):
        log_rates=np.log(np.clip(x[:,:2],.03,8))+theta[:2]
        if self.promoted_effect:
            home,away=x[:,-14],x[:,-7]
            log_rates[:,0]+=theta[3]*home+theta[4]*away
            log_rates[:,1]+=theta[3]*away+theta[4]*home
        return np.clip(np.exp(log_rates),.03,8)
    def fit(self,x,goals,sample_weight=None):
        weights=np.ones(len(x)) if sample_weight is None else sample_weight
        def objective(theta):
            means=self.means(x,theta);h,a=means[:,0],means[:,1];rho=theta[2]
            gh,ga=goals[:,0],goals[:,1];tau=np.ones(len(x))
            tau[(gh==0)&(ga==0)]=1-h[(gh==0)&(ga==0)]*a[(gh==0)&(ga==0)]*rho
            tau[(gh==0)&(ga==1)]=1+h[(gh==0)&(ga==1)]*rho
            tau[(gh==1)&(ga==0)]=1+a[(gh==1)&(ga==0)]*rho
            tau[(gh==1)&(ga==1)]=1-rho
            ll=poisson.logpmf(gh,h)+poisson.logpmf(ga,a)+np.log(tau)
            return -np.average(ll,weights=weights)+self.ridge*np.sum(theta**2)
        initial=np.zeros(5 if self.promoted_effect else 3);initial[2]=-.05
        bounds=[(-.4,.4),(-.4,.4),(-.1,.01)]+([(-.5,.5),(-.5,.5)] if self.promoted_effect else [])
        result=minimize(objective,initial,bounds=bounds,method='L-BFGS-B')
        if not result.success and not np.isfinite(result.fun):raise ValueError('Dixon-Coles optimization failed')
        self.theta=result.x;return self
    def predict_proba(self,x):
        means=self.means(x,self.theta);h,a=means[:,0],means[:,1];rho=self.theta[2];support=np.arange(24)
        joint=poisson.pmf(support[None,:],h[:,None])[:,:,None]*poisson.pmf(support[None,:],a[:,None])[:,None,:]
        joint[:,0,0]*=1-h*a*rho;joint[:,0,1]*=1+h*rho;joint[:,1,0]*=1+a*rho;joint[:,1,1]*=1-rho
        p=np.column_stack([np.tril(joint,-1).sum(axis=(1,2)),np.trace(joint,axis1=1,axis2=2),np.triu(joint,1).sum(axis=(1,2))])
        return p/p.sum(axis=1,keepdims=True)

def estimator(config,seed=42):
    family=config['family'];p=dict(config.get('params',{}))
    if family=='direct':return DirectProbabilities(**p)
    if family=='legacy':return LegacyClassifier(**p)
    if family=='dixon':return DixonColes(**p)
    if family=='logistic':return preprocess(LogisticRegression(max_iter=2000,random_state=seed,**p))
    if family=='hgb':return HistGradientBoostingClassifier(early_stopping=False,random_state=seed,**p)
    if family=='cat':
        from catboost import CatBoostClassifier
        return CatBoostClassifier(loss_function='MultiClass',random_seed=seed,thread_count=2,verbose=False,
                                  allow_writing_files=False,**p)
    if family=='extra':return ExtraTreesClassifier(n_estimators=300,n_jobs=2,random_state=seed,**p)
    if family=='forest':return RandomForestClassifier(n_estimators=300,n_jobs=2,random_state=seed,**p)
    if family=='mlp':return preprocess(MLPClassifier(max_iter=500,early_stopping=False,random_state=seed,**p))
    if family=='svc':return preprocess(SVC(probability=True,random_state=seed,**p))
    if family=='knn':return preprocess(KNeighborsClassifier(n_jobs=2,**p))
    if family=='lda':return preprocess(LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto',**p))
    if family=='qda':return preprocess(QuadraticDiscriminantAnalysis(**p))
    if family=='poisson':return [preprocess(PoissonRegressor(max_iter=700,**p)) for _ in range(2)]
    if family=='hgb_poisson':return [HistGradientBoostingRegressor(loss='poisson',early_stopping=False,random_state=seed,**p) for _ in range(2)]
    raise ValueError('Unknown family '+family)

def make_model(config):
    model=estimator(config)
    if config.get('feature_k'):
        if isinstance(model,list):raise ValueError('Classification feature selection requires a classifier')
        if isinstance(model,Pipeline):model.steps.insert(1,('select',SelectKBest(f_classif,k=config['feature_k'])))
        else:model=Pipeline([('imputer',SimpleImputer(strategy='mean',add_indicator=True,keep_empty_features=True)),
            ('select',SelectKBest(f_classif,k=config['feature_k'])),('model',model)])
    return model

def train(model,x,y,w,config,goals):
    def fit_one(m,target):
        kwargs={'model__sample_weight':w} if isinstance(m,Pipeline) else {'sample_weight':w}
        if config['family'] in ('knn','lda','qda'):
            if not np.allclose(w,1):raise ValueError('This learner does not support recency sample weights')
            kwargs={}
        m.fit(x,target,**kwargs)
    if isinstance(model,list):
        for i,m in enumerate(model):fit_one(m,goals[:,i])
    elif config['family']=='dixon':fit_one(model,goals)
    else:fit_one(model,y)
    return model

def predict(model,x):
    if isinstance(model,list):
        means=np.column_stack([m.predict(x) for m in model]);means=np.clip(means,.03,8)
        values=np.arange(24)
        h=poisson.pmf(values[None,:],means[:,0,None]);a=poisson.pmf(values[None,:],means[:,1,None])
        joint=h[:,:,None]*a[:,None,:]
        p=np.column_stack([np.tril(joint,-1).sum(axis=(1,2)),np.trace(joint,axis1=1,axis2=2),np.triu(joint,1).sum(axis=(1,2))])
        return p/p.sum(axis=1,keepdims=True)
    p=np.asarray(model.predict_proba(x))
    order=np.asarray(model.classes_).astype(int)
    if set(order)!={0,1,2}:raise ValueError('Model omitted an outcome')
    return p[:,np.argsort(order)]

def fit_fold(meta,data,config,test_season,folder,signature,save_model=False):
    path=folder/(test_season+'.npz')
    if path.exists():
        previous=np.load(path,allow_pickle=False)
        if str(previous['signature'])==signature and (not save_model or (folder/(test_season+'.joblib')).exists()):
            return {k:previous[k] for k in previous.files}
    train_idx,val_idx,test_idx=indices(meta,test_season,config)
    x=data[config['features']];y=data['y'];goals=np.asarray([[g['home_goals'],g['away_goals']] for g in meta['games']])
    model=make_model(config)
    fit_idx=train_idx
    with threadpool_limits(limits=2):
        train(model,x[train_idx],y[train_idx],weights(meta,train_idx,config),config,goals[train_idx])
        vp=predict(model,x[val_idx])
        if config.get('refit'):
            fit_idx=np.concatenate([train_idx,val_idx])
            if config.get('window'):
                minimum=int(test_season[:4])-config['window']
                fit_idx=np.asarray([i for i in fit_idx if int(meta['games'][i]['season'][:4])>=minimum])
            model=make_model(config)
            train(model,x[fit_idx],y[fit_idx],weights(meta,fit_idx,config),config,goals[fit_idx])
        tp=predict(model,x[test_idx])
    payload=dict(val_prob=vp,test_prob=tp,val_idx=val_idx,test_idx=test_idx,signature=np.asarray(signature))
    np.savez_compressed(path,**payload)
    if save_model:
        joblib.dump(dict(model=model,config=config,train_indices=fit_idx,selection_train_indices=train_idx,validation_indices=val_idx,
            test_season=test_season,refit_with_validation=config.get('refit',False),
            features=meta['feature_names'][config['features']],signature=signature),folder/(test_season+'.joblib'),compress=3)
    return payload

def run(schedule,stage,first,last,deadline=None,save_models=False):
    meta,data=research_data.load();configs=json.loads(Path(schedule).read_text())
    stage_folder=RUNS/stage;stage_folder.mkdir(parents=True,exist_ok=True)
    protocol=dict(stage=stage,first=first,last=last,schedule_sha256=research_data.sha(Path(schedule)),
        feature_sha256=research_data.sha(research_data.CACHE/'features.npz'),
        feature_code_sha256=research_data.sha(Path(research_data.__file__)),
        auxiliary_feature_sha256=meta.get('auxiliary_hashes',{}),
        runner_sha256=research_data.sha(Path(__file__)),started_at=stamp(),selection='Validation accuracy, then validation log loss. No target-test outcomes used for choices.')
    (stage_folder/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    completed=[]
    for i,config in enumerate(configs,1):
        if deadline and time.time()>=deadline:print('Deadline reached between experiments',flush=True);break
        ident=config_id(config);folder=stage_folder/ident;folder.mkdir(exist_ok=True)
        started=time.time();folds=[];ps=[];ys=[]
        signature=digest(dict(config=config,features=protocol['feature_sha256'],auxiliary=protocol['auxiliary_feature_sha256'],version=1))
        try:
            for year in range(int(first[:4]),int(last[:4])+1):
                season=f'{year}-{str(year+1)[-2:]}'
                result=fit_fold(meta,data,config,season,folder,signature,save_models)
                vi=result['val_idx'];ti=result['test_idx']
                folds.append(dict(test_season=season,validation=metric(result['val_prob'],data['y'][vi]),
                    test=metric(result['test_prob'],data['y'][ti])))
                ps.append(result['test_prob']);ys.append(data['y'][ti])
            summary=dict(id=ident,config=config,stage=stage,status='complete',folds=folds,
                pooled=metric(np.concatenate(ps),np.concatenate(ys)),duration_seconds=time.time()-started,
                completed_at=stamp(),signature=signature)
        except Exception as error:
            summary=dict(id=ident,config=config,stage=stage,status='error',error=repr(error),duration_seconds=time.time()-started,completed_at=stamp())
        (folder/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        with (stage_folder/'attempts.jsonl').open('a') as f:f.write(json.dumps(summary,separators=(',',':'))+'\n')
        completed.append(summary)
        score=summary.get('pooled',{})
        print(f'[{i}/{len(configs)}] {ident} accuracy={score.get("accuracy",0):.4f} loss={score.get("log_loss",0):.4f} seconds={summary["duration_seconds"]:.1f} '+summary.get('error',''),flush=True)
    return completed

def main():
    p=argparse.ArgumentParser();p.add_argument('--schedule',required=True);p.add_argument('--stage',default='development')
    p.add_argument('--first',default='2016-17');p.add_argument('--last',default='2019-20');p.add_argument('--deadline',type=float)
    p.add_argument('--save-models',action='store_true');args=p.parse_args()
    run(args.schedule,args.stage,args.first,args.last,args.deadline,args.save_models)

for _exported_class in (DirectProbabilities,LegacyClassifier,DixonColes):
    _exported_class.__module__='experiment_runner'

if __name__=='__main__':main()
