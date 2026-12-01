#!/usr/bin/env python3
"""Test xG feature additions and bookmaker probability benchmarks on shared seasons."""
import argparse
import csv
import hashlib
import html
import json
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
import compare as core
import learner

ROOT=Path(__file__).resolve().parent
BASE=('ratings','main','backup')
VARIANTS=BASE+tuple(v+'_xg' for v in BASE)
LABELS={'ratings':'Ratings only','main':'Ratings + main form','backup':'Ratings + preseason form',
 'ratings_xg':'Ratings + xG','main_xg':'Ratings + main form + xG','backup_xg':'Ratings + preseason form + xG'}
MARKETS={'bet365_pre':'Bet365 pre-closing (time unknown)',
 'bet365_close':'Bet365 closing (later reference)',
 'market_avg_pre':'Market average pre-closing (time unknown)',
 'market_avg_close':'Market average closing (later reference)'}

def xg_features(game,index):
    values=[];names=[]
    for side in ('home','away'):
        key=(game['id'],game[side])
        if key not in index:raise ValueError('Missing pre-match xG row: '+str(key))
        r=index[key]
        if (r['season'],r['date'],r['opponent'])!=(game['season'],game['date'],game['away' if side=='home' else 'home']):
            raise ValueError('xG/fixture mismatch: '+str(key))
        for n in (3,5,10):
            w=r[f'last{n}'];available=w['data_complete'] is True
            if available:
                gf,ga,count=w['mean_xg_for'],w['mean_xg_against'],w['games_with_xg']
                if gf is None or ga is None or count is None or not count>0 or min(gf,ga)<0:
                    raise ValueError('Invalid completed xG window')
            values.extend([float(w['mean_xg_for']) if available else np.nan,
                float(w['mean_xg_against']) if available else np.nan,
                w['games_with_xg']/n if w['games_with_xg'] is not None else np.nan,
                float(not available)])
            names.extend(f'{side}_last{n}_xg_{k}' for k in ('for_per_game','against_per_game','games_used_fraction','missing'))
    return values,names

def load_data(project,first,validation,test):
    games,base,y,_,names,manifest=core.load_data(project,validation,test)
    keep=np.array([g['season']>=first for g in games]);games=[g for g,m in zip(games,keep) if m]
    y=y[keep];base={k:v[keep] for k,v in base.items()}
    xp=project/'Data/Expected Goals/premier_league_xg.json'
    op=project/'Data/Betting Odds/premier_league_odds.json'
    xg=core.read(xp);odds=core.read(op)
    xg_index=core.unique_index(xg['form'],lambda r:(r['fixture_id'],r['team']),'xG form')
    league_index=core.unique_index(xg['league_matches'],lambda g:g['id'],'xG league match')
    observed=core.unique_index(xg['match_xg'],lambda g:g['fixture_id'],'recorded xG')
    odds_index=core.unique_index(odds['matches'],lambda r:r['fixture_id'],'odds fixture')
    features=[]
    for game in games:
        if game['id'] not in observed:raise ValueError('Target fixture has no xG source: '+game['id'])
        source=observed[game['id']]
        if source['provider']!='Understat (community archive)':
            raise ValueError('This experiment requires the single historical Understat provider; do not mix the unspecified current-season model.')
        if any(source[k]!=game[k] for k in ('season','date','home','away','home_goals','away_goals')):
            raise ValueError('xG source fixture mismatch')
        quote=odds_index.get(game['id'])
        if quote is None or any(quote[k]!=game[k] for k in ('season','date','home','away','home_goals','away_goals')):
            raise ValueError('Odds fixture mismatch')
        for side in ('home','away'):
            r=xg_index[(game['id'],game[side])];core.check_history(r,league_index)
            if r['team_season_match_number']<=3 and any(v is not None for n in (3,5,10) for v in r[f'last{n}'].values()):
                raise ValueError('Opening xG must remain withheld')
        values,xnames=xg_features(game,xg_index);features.append(values)
    features=np.asarray(features)
    arrays=dict(base);names=dict(names)
    for variant in BASE:
        arrays[variant+'_xg']=np.concatenate((base[variant],features),axis=1)
        names[variant+'_xg']=names[variant]+xnames
    seasons=np.array([g['season'] for g in games]);counts=Counter(seasons)
    if not first<validation<test:raise ValueError('Need first season < validation < test')
    for season,count in counts.items():
        if count!=380:raise ValueError(f'Incomplete season {season}: {count} fixtures')
    masks={'train':seasons<validation,'validation':seasons==validation,'test':seasons==test}
    if any(int(m.sum())<100 for m in masks.values()) or int(masks['train'].sum())<760:raise ValueError('Insufficient split coverage')
    market_inputs={}
    for series in MARKETS:
        probabilities=[];complete=[]
        for game in games:
            r=odds_index[game['id']];quotes=[r[f'{series}_{s}'] for s in ('home','draw','away')]
            valid=all(q is not None and np.isfinite(q) and q>1 for q in quotes)
            if valid:
                p=1/np.asarray(quotes,dtype=float);p/=p.sum()
                stored=[r[f'{series}_estimated_p_{s}'] for s in ('home','draw','away')]
                if not np.allclose(p,stored,atol=1e-12,rtol=0):raise ValueError('Stored market probability disagrees with prices')
            probabilities.append(p if valid else [np.nan]*3);complete.append(valid)
        market_inputs[series]=(np.array(probabilities),np.array(complete))
    for path in (xp,op):manifest[str(path.relative_to(project))]=hashlib.sha256(path.read_bytes()).hexdigest()
    return games,arrays,y,masks,names,manifest,market_inputs

def score(p,y):
    p=np.asarray(p,dtype=float);y=np.asarray(y)
    if len(p)!=len(y) or not len(y) or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(axis=1),1):
        raise ValueError('Invalid probability evaluation')
    predicted=p.argmax(axis=1)
    confusion=np.zeros((3,3),dtype=int);np.add.at(confusion,(y,predicted),1)
    return {'log_loss':float(-np.log(np.clip(p[np.arange(len(y)),y],1e-12,1)).mean()),
        'accuracy':float((predicted==y).mean()),'brier_multiclass':float(((p-np.eye(3)[y])**2).sum(axis=1).mean()),
        'matches':len(y),'predicted_outcome_counts':{label:int((predicted==i).sum()) for i,label in enumerate(learner.OUTCOMES)},
        'confusion_actual_rows_predicted_columns':confusion.tolist(),
        'draw_recall':float(confusion[1,1]/confusion[1].sum()) if confusion[1].sum() else None}

def paired_interval(base_p,xg_p,y,days,repetitions=2000):
    """Positive values mean xG lowered log loss. Approximate weekly-cluster interval."""
    base_loss=-np.log(np.clip(base_p[np.arange(len(y)),y],1e-12,1))
    xg_loss=-np.log(np.clip(xg_p[np.arange(len(y)),y],1e-12,1))
    delta=base_loss-xg_loss
    weeks=[tuple(date.fromisoformat(d).isocalendar()[:2]) for d in days]
    unique=sorted(set(weeks));lookup={w:i for i,w in enumerate(unique)}
    ids=np.array([lookup[w] for w in weeks]);sums=np.bincount(ids,weights=delta,minlength=len(unique));counts=np.bincount(ids,minlength=len(unique))
    draws=np.random.default_rng(42).integers(0,len(unique),size=(repetitions,len(unique)))
    estimates=sums[draws].sum(axis=1)/counts[draws].sum(axis=1)
    lo,hi=np.quantile(estimates,[0.025,0.975])
    return {'test_log_loss_improvement':float(delta.mean()),'approximate_week_cluster_95_interval':[float(lo),float(hi)],
        'calendar_week_clusters':len(unique),'resamples':repetitions,'seed':42,
        'interpretation':'Positive favors xG. Exploratory interval conditions on these fitted models and this one test season; it does not resolve training uncertainty or data leakage.'}

def table(headers,rows):
    return ['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rows]

def write_report(report,out):
    model_rows=[]
    for variant in VARIANTS:
        for kind in ('logistic','neural'):
            r=report['models'][variant+'_'+kind]
            model_rows.append([LABELS[variant],kind,f'{r["validation"]["log_loss"]:.4f}',f'{r["test"]["log_loss"]:.4f}',f'{r["test"]["accuracy"]:.1%}',r['test']['predicted_outcome_counts']['Draw']])
    market_rows=[]
    frequency=report['frequency_baseline']
    market_rows.append(['Frequency baseline',f'{frequency["validation"]["log_loss"]:.4f}',f'{frequency["test"]["log_loss"]:.4f}',f'{frequency["test"]["accuracy"]:.1%}',frequency['test']['matches']])
    for name,r in report['market_benchmarks'].items():
        v,t=r['validation'],r['test']
        market_rows.append([MARKETS[name],f'{v["log_loss"]:.4f}' if v else 'Unavailable',f'{t["log_loss"]:.4f}' if t else 'Unavailable',f'{t["accuracy"]:.1%}' if t else 'Unavailable',t['matches'] if t else 0])
    additions=[]
    for label,r in report['paired_xg_test_comparisons'].items():
        lo,hi=r['approximate_week_cluster_95_interval']
        additions.append([LABELS[report['models'][label]['variant']],report['models'][label]['kind'],f'{r["test_log_loss_improvement"]:+.4f}',f'[{lo:+.4f}, {hi:+.4f}]'])
    selected=report['selected_using_validation_only'];s=report['models'][selected]
    selected_name=LABELS[s['variant']]+' / '+s['kind']
    lines=['# xG and market benchmark tests','',
        '**Exploratory retrospective results. FIFA rating dates and source publication times are unverified.**','',
        f'Training: {report["first_season"]} through {report["training_last_season"]} ({report["counts"]["train"]:,} matches).',
        f'Validation: {report["validation_season"]} ({report["counts"]["validation"]} matches). Test: {report["test_season"]} ({report["counts"]["test"]} matches).',
        'Every learned model uses identical fixtures and training years. These controls are retrained on the shorter xG-era history; do not compare them directly with the older 2004-onward training run.','',
        '## Learned models',*table(['Inputs','Learner','Validation log loss','Test log loss','Test accuracy','Draw top picks'],model_rows),'',
        f'Selected using validation log loss before test scoring: **{selected_name}**.',
        'Home win, draw and away win are included throughout. Draw top picks counts how often draw had the highest probability.','',
        '## Frequency and bookmaker benchmarks',*table(['Benchmark','Validation log loss','Test log loss','Test accuracy','Test matches'],market_rows),'',
        'Market probabilities are calculated separately for each series as (1 / price) divided by the sum of all three inverse prices. This proportional overround adjustment is an estimate, not a claim about true probabilities.',
        'Pre-closing capture timestamps are unknown. Closing odds are a later-information reference and are not assumed to have been available at the models’ start-of-day cutoff. Market-average prices are not an executable quote at one bookmaker. No Pinnacle series is used because the source warns of stale prices from July 2025.',
        'Odds are benchmarks only in this experiment. They are not model inputs, model-selection criteria, or proof that a bet could have been placed at a particular time. No staking strategy or profit simulation is produced.','',
        '## Did adding xG help?',*table(['xG input set','Learner','Test loss improvement','Approximate 95% interval'],additions),'',
        'Each xG model is paired with its same-learner counterpart without xG. Positive improvement means lower log loss with xG; negative means worse. Intervals resample calendar weeks 2,000 times with seed 42. An interval spanning zero leaves the direction uncertain in this test.',
        'These are exploratory intervals conditional on the fitted models and one already-inspected season. They do not measure all training uncertainty, establish general performance, or correct the unverified rating/source timing.','',
        '## Inputs and missing values',
        'Ratings: the same eight home/away overall, attack, midfield and defence inputs as before. Main form uses last 3/5/10 results; preseason form uses the saved last 5/10 backup.',
        'xG adds each team’s last-3/5/10 average xG for, average xG against, games-used fraction and missing flag. The xG features come only from prior league games in the same season. Each team’s first three games have missing xG, matching the main form rule. Earlier target-match xG values are never directly supplied as inputs for that target.',
        'All matches remain in every learned-model split. Missing numeric values use training-only column means plus the existing missing flags. Standardization is fitted on training matches only. Genuine zero xG is preserved.',
        f'All candidates use {report["epochs"]} gradient steps, seed 42 and the same learner/regularization. Neural hidden layers contain 12 and 8 units. No calibration was fitted separately, and no model is refitted on validation or test matches.',
        'The calibration CSV groups the validation-selected model’s test predictions into ten fixed probability bins for each outcome. Sparse bins need caution; this diagnostic does not alter predictions.','',
        '## Source limits',
        'The 2014–25 xG inputs use the one archived Understat community copy. The different, unidentified 2026–27 xG model is excluded. Fixtures, dates and scores are checked; archived xG values and their publication timestamps are not independently verified against the live provider.',
        'FIFA edition-default rating snapshots can contain changes made after a match. The 2025–26 test has already been examined. These results cannot establish leakage-safe future forecasting or a profitable betting advantage.',
        'The existing Starter, Advanced and original ratings/form comparison results are unchanged.','',
        '## Run again',
        'Use Start.command option **13** to rerun these xG and market tests, or **14** to open the saved report.',
        'Terminal: `./Start.command compare-xg`. All inputs are the saved local JSON files; no download or betting-account access is performed.']
    markdown='\n'.join(lines)+'\n';(out/'READ_RESULTS.md').write_text(markdown)
    html_lines=[];in_table=False
    for line in lines:
        if line.startswith('|'):
            if set(line.replace('|','').replace('-','').strip())==set():continue
            if not in_table:html_lines.append('<table>');in_table=True;tag='th'
            else:tag='td'
            html_lines.append('<tr>'+''.join(f'<{tag}>{html.escape(c.strip())}</{tag}>' for c in line.strip('|').split('|'))+'</tr>');continue
        if in_table:html_lines.append('</table>');in_table=False
        if not line:continue
        if line.startswith('# '):html_lines.append('<h1>'+html.escape(line[2:])+'</h1>');continue
        if line.startswith('## '):html_lines.append('<h2>'+html.escape(line[3:])+'</h2>');continue
        import re
        content=re.sub(r'\*\*(.*?)\*\*',r'<strong>\1</strong>',html.escape(line))
        content=re.sub(r'`(.*?)`',r'<code>\1</code>',content);html_lines.append('<p>'+content+'</p>')
    if in_table:html_lines.append('</table>')
    (out/'READ_RESULTS.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>xG and market tests</title><style>body{font:16px/1.6 system-ui,sans-serif;color:#17324d;max-width:1250px;margin:36px auto;padding:0 24px}table{border-collapse:collapse;width:100%;margin:24px 0}th,td{padding:10px;text-align:left;border-bottom:1px solid #d6dee8}th{background:#17324d;color:white}tr:nth-child(even){background:#eef4f8}p{max-width:105ch}h2{margin-top:36px}</style>'+''.join(html_lines)+'</html>')
    with (out/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['inputs','learner','validation_log_loss','test_log_loss','test_accuracy','draw_top_picks']);w.writerows(model_rows)
    print('\n'+markdown)

def run(project,out,first='2014-15',validation='2024-25',test='2025-26',epochs=400):
    games,arrays,y,masks,names,manifest,markets=load_data(project,first,validation,test)
    report={'first_season':first,'validation_season':validation,'test_season':test,
        'training_last_season':max(g['season'] for g,m in zip(games,masks['train']) if m),
        'counts':{k:int(v.sum()) for k,v in masks.items()},'epochs':epochs,'seed':42,
        'data_manifest_sha256':manifest,'code_manifest_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),ROOT/'compare.py',ROOT/'learner.py')},
        'features':names,'models':{},'missing_data':{},'market_benchmarks':{},
        'rating_availability_verified':False,'xg_source':'Understat (community archive)',
        'odds_usage':'Benchmark only; no odds as model features. Capture times unverified. Closing series are later-information references.'}
    fitted={};prepared={};imputers={}
    frequency=learner.fit_model('frequency',arrays['ratings'][masks['train']],y[masks['train']],epochs)
    report['frequency_baseline']={'validation':score(learner.probabilities(frequency,arrays['ratings'][masks['validation']]),y[masks['validation']])}
    for variant in VARIANTS:
        raw=arrays[variant];means,missing=core.fit_imputer(raw,masks['train']);x=core.impute(raw,means)
        prepared[variant]=x;imputers[variant]=means.tolist()
        report['missing_data'][variant]={'never_observed_training_features':[names[variant][i] for i in missing],
            'fixtures_with_missing_numeric_features':{split:int(np.isnan(raw[mask]).any(axis=1).sum()) for split,mask in masks.items()}}
        for kind in ('logistic','neural'):
            label=variant+'_'+kind;print('Training '+LABELS[variant]+' / '+kind+' ...',flush=True)
            model=learner.fit_model(kind,x[masks['train']],y[masks['train']],epochs);fitted[label]=model
            report['models'][label]={'variant':variant,'kind':kind,'feature_count':x.shape[1],
                'validation':score(learner.probabilities(model,x[masks['validation']]),y[masks['validation']])}
    report['selected_using_validation_only']=min(fitted,key=lambda label:report['models'][label]['validation']['log_loss'])
    probabilities={}
    # Selection is now fixed. Test results have not been used to fit or choose models.
    test_y=y[masks['test']];test_games=[g for g,m in zip(games,masks['test']) if m]
    probabilities['frequency']=learner.probabilities(frequency,arrays['ratings'][masks['test']])
    report['frequency_baseline']['test']=score(probabilities['frequency'],test_y)
    for label,model in fitted.items():
        variant=report['models'][label]['variant'];p=learner.probabilities(model,prepared[variant][masks['test']])
        probabilities[label]=p;report['models'][label]['test']=score(p,test_y)
    for series,(p,complete) in markets.items():
        result={}
        for split in ('validation','test'):
            mask=masks[split]&complete;result[split]=score(p[mask],y[mask]) if mask.any() else None
        result['quote_timestamp_verified']=False;result['price_context']='Closing; later than start-of-day predictions' if series.endswith('close') else 'Pre-closing; capture time unknown'
        report['market_benchmarks'][series]=result
        probabilities[series]=p[masks['test']]
    report['paired_xg_test_comparisons']={}
    for variant in BASE:
        for kind in ('logistic','neural'):
            label=variant+'_xg_'+kind
            report['paired_xg_test_comparisons'][label]=paired_interval(probabilities[variant+'_'+kind],probabilities[label],test_y,[g['date'] for g in test_games])
    out.mkdir(parents=True,exist_ok=True)
    (out/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'evaluation_models.json').write_text(json.dumps({'fit_scope':'Training seasons only; no deployment refit.','models':fitted,'frequency_baseline':frequency,'training_only_imputation_means':imputers,'features':names},separators=(',',':'))+'\n')
    with (out/'test_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);labels=list(probabilities)
        w.writerow(['fixture_id','season','date','home','away','actual']+[label+'_'+s for label in labels for s in ('home_win','draw','away_win')])
        for i,g in enumerate(test_games):
            w.writerow([g['id'],g['season'],g['date'],g['home'],g['away'],learner.OUTCOMES[test_y[i]]]+[float(v) if np.isfinite(v) else '' for label in labels for v in probabilities[label][i]])
    with (out/'calibration.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['model','outcome','bin_low','bin_high','matches','mean_predicted_probability','observed_frequency'])
        p=probabilities[report['selected_using_validation_only']]
        for k,outcome in enumerate(learner.OUTCOMES):
            bins=np.minimum((p[:,k]*10).astype(int),9)
            for j in range(10):
                mask=bins==j;w.writerow([report['selected_using_validation_only'],outcome,j/10,(j+1)/10,int(mask.sum()),float(p[mask,k].mean()) if mask.any() else '',float((test_y[mask]==k).mean()) if mask.any() else ''])
    write_report(report,out);return report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=ROOT.parents[1]);parser.add_argument('--output',type=Path)
    parser.add_argument('--first-season',default='2014-15');parser.add_argument('--validation-season',default='2024-25');parser.add_argument('--test-season',default='2025-26');parser.add_argument('--epochs',type=int,default=400)
    args=parser.parse_args()
    if args.epochs<1:parser.error('--epochs must be positive')
    try:run(args.project.resolve(),args.output or args.project/'Results/XG Comparison',args.first_season,args.validation_season,args.test_season,args.epochs)
    except (OSError,ValueError,KeyError,TypeError) as error:parser.exit(1,'Could not run xG comparison: '+str(error)+'\n')

if __name__=='__main__':main()
