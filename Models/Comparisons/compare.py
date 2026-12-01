#!/usr/bin/env python3
"""Compare FIFA ratings alone, ratings + main form, and ratings + preseason form."""
import argparse
import csv
import hashlib
import html
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import learner

ROOT=Path(__file__).resolve().parent
LABELS={'ratings':'Ratings only','main':'Ratings + main form (7)','backup':'Ratings + preseason backup (8)'}
RATING_FIELDS=('overall','attack','midfield','defence')
VARIANTS=('ratings','main','backup')

def read(path):return json.loads(path.read_text())

def unique_index(rows,key,label):
    result={}
    for row in rows:
        k=key(row)
        if k in result:raise ValueError(f'Duplicate {label}: {k}')
        result[k]=row
    return result

def rating_features(game,ratings):
    values=[];names=[]
    for side in ('home','away'):
        key=(game['season'],game[side])
        if key not in ratings:raise ValueError(f'Missing FIFA rating: {key}')
        r=ratings[key]
        for field in RATING_FIELDS:
            value=r[field]
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value) or not 0<=value<=100:
                raise ValueError(f'Invalid rating: {key}, {field}')
            values.append(float(value));names.append(f'{side}_{field}')
    return values,names

def form_features(game,index,windows):
    values=[];names=[]
    for side in ('home','away'):
        key=(game['id'],game[side])
        if key not in index:raise ValueError(f'Missing form row: {key}')
        row=index[key]
        if (row['date'],row['season'],row['opponent'])!=(game['date'],game['season'],game['away' if side=='home' else 'home']):
            raise ValueError(f'Form/fixture mismatch: {key}')
        for n in windows:
            w=row[f'last{n}'];count=w['games']
            available=count is not None and count>0 and all(w[k] is not None for k in ('points_fraction','goals_for','goals_against'))
            numeric=[w['points_fraction'],w['goals_for']/count,w['goals_against']/count] if available else [np.nan]*3
            numeric+=[count/n if count is not None else np.nan,float(not available)]
            values.extend(numeric)
            names.extend(f'{side}_last{n}_{field}' for field in ('point_share','goals_for_per_game','goals_against_per_game','games_used_fraction','missing'))
    return values,names

def check_history(row,matches):
    for ident in row['previous_game_ids']:
        if ident not in matches:raise ValueError('Unknown prior match '+ident)
        g=matches[ident]
        if g['date']>=row['date'] or ident==row['fixture_id'] or g['season']!=row['season'] or row['team'] not in (g['home'],g['away']):
            raise ValueError('Invalid or future history for '+row['fixture_id'])

def load_data(project,validation,test):
    paths={'ratings':project/'Data/FIFA Ratings/premier_league_fifa_ratings.json',
        'main':project/'Data/Team Form/premier_league_team_form.json',
        'backup':project/'Data/Team Form/Backup - With Preseason/premier_league_team_form.json'}
    documents={k:read(v) for k,v in paths.items()}
    ratings=unique_index(documents['ratings']['ratings'],lambda r:(r['season'],r['team']),'team-season rating')
    main,backup=documents['main'],documents['backup']
    league=unique_index(main['source_matches'],lambda g:g['id'],'league fixture')
    backup_league={g['id']:g for g in backup['source_matches'] if g['kind']=='league'}
    if set(league)!=set(backup_league):raise ValueError('Main and backup league fixture sets differ.')
    for ident,g in league.items():
        if g['kind']!='league':raise ValueError('Main result source includes a non-league game.')
        other=backup_league[ident]
        if any(g[k]!=other[k] for k in ('season','date','home','away','home_goals','away_goals')):
            raise ValueError('Main/backup score or date disagreement: '+ident)
    games=sorted((g for g in league.values() if g['season']<=test),key=lambda g:(g['date'],g['id']))
    counts=Counter(g['season'] for g in games)
    for season in (validation,test):
        if counts[season]!=380:raise ValueError(f'Need 380 matches for {season}; found {counts[season]}.')
    indices={k:unique_index(documents[k]['form'],lambda r:(r['fixture_id'],r['team']),k+' form row') for k in ('main','backup')}
    source_indices={k:unique_index(documents[k]['source_matches'],lambda g:g['id'],k+' source match') for k in ('main','backup')}
    arrays={k:[] for k in VARIANTS};feature_names={};y=[];seasons=[]
    for g in games:
        rv,rn=rating_features(g,ratings)
        arrays['ratings'].append(rv);feature_names['ratings']=rn
        for variant,windows in (('main',(3,5,10)),('backup',(5,10))):
            for side in ('home','away'):check_history(indices[variant][(g['id'],g[side])],source_indices[variant])
            fv,fn=form_features(g,indices[variant],windows)
            arrays[variant].append(rv+fv);feature_names[variant]=rn+fn
        y.append(0 if g['home_goals']>g['away_goals'] else 1 if g['home_goals']==g['away_goals'] else 2)
        seasons.append(g['season'])
    seasons=np.array(seasons)
    masks={'train':seasons<validation,'validation':seasons==validation,'test':seasons==test}
    if int(masks['train'].sum())<760:raise ValueError('Need at least two complete training seasons.')
    arrays={k:np.array(v,dtype=float) for k,v in arrays.items()}
    if np.isnan(arrays['ratings']).any():raise ValueError('Ratings may not be imputed.')
    manifest={str(v.relative_to(project)):hashlib.sha256(v.read_bytes()).hexdigest() for v in paths.values()}
    return games,arrays,np.array(y),masks,feature_names,manifest

def fit_imputer(x,train_mask):
    train=x[train_mask]
    observed=np.isfinite(train);counts=observed.sum(axis=0)
    means=np.divide(np.where(observed,train,0).sum(axis=0),counts,out=np.zeros(x.shape[1]),where=counts>0)
    # Fixed training-only values; validation/test results never change the fill.
    return means,np.flatnonzero(counts==0).tolist()

def impute(x,means):
    if np.isinf(x).any():raise ValueError('Infinite feature value')
    result=np.where(np.isnan(x),means,x)
    if not np.isfinite(result).all():raise ValueError('Non-finite model input after missing-value handling')
    return result

def metrics(model,x,y):
    p=learner.probabilities(model,x)
    if not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(axis=1),1):raise ValueError('Invalid outcome probabilities')
    return learner.evaluate(model,x,y)

def write_report(report,out):
    models=report['models'];selected=report['selected_using_validation_only'];baseline=report['baseline']
    lines=['# Ratings and form comparison','',
        '**Exploratory retrospective test. FIFA rating snapshot dates are unverified.**','',
        f'Training: {report["training_first_season"]} through {report["training_last_season"]} ({report["counts"]["train"]:,} matches).',
        f'Validation: {report["validation_season"]} ({report["counts"]["validation"]} matches). Test: {report["test_season"]} ({report["counts"]["test"]} matches).',
        'Every row below uses exactly the same fixtures within each split. Lower log loss is better.','',
        '| Inputs | Learner | Validation log loss | Test log loss | Test accuracy |',
        '|---|---|---:|---:|---:|',
        f'| Frequency baseline | frequency | {baseline["validation"]["log_loss"]:.3f} | {baseline["test"]["log_loss"]:.3f} | {baseline["test"]["accuracy"]:.1%} |']
    table_rows=[['Frequency baseline','frequency',baseline['validation']['log_loss'],baseline['test']['log_loss'],baseline['test']['accuracy']]]
    for variant in VARIANTS:
        for kind in ('logistic','neural'):
            r=models[f'{variant}_{kind}'];val=r['validation'];test=r['test']
            lines.append(f'| {LABELS[variant]} | {kind} | {val["log_loss"]:.3f} | {test["log_loss"]:.3f} | {test["accuracy"]:.1%} |')
            table_rows.append([LABELS[variant],kind,val['log_loss'],test['log_loss'],test['accuracy']])
    lines+=['',f'Selected among the six trained candidates using **validation only**: **{selected}**.',
        'Compare logistic rows with logistic rows, or neural rows with neural rows, to assess the change in inputs.','',
        '## What was fed to each model',
        '- Ratings only: the home and away overall, attack, midfield and defence ratings (8 inputs).',
        '- Ratings + main form (7): those ratings plus last-3, last-5 and last-10 form. Each team’s first three league matches have missing form.',
        '- Ratings + preseason backup (8): those ratings plus the saved last-5 and last-10 preseason-seeded form.',
        '- Each form window supplies point share, goals for/against per game, games used as a fraction of the window, and a missing-data flag, separately for each team.',
        '- No calculated Elo, head-to-head, rest, weather, lineup, team-name encoding or other legacy Advanced features are used.',
        '- Home/away input positions and the learned intercept allow home advantage to be learned. Form weights are learned, not fixed to 75/25.','',
        '## Missing form and fair comparison',
        'All 380 validation and all 380 test matches are retained for every candidate. Missing form values are internally filled with that feature’s TRAINING-set mean, accompanied by an explicit missing-data flag. A feature never observed during training uses 0 as a neutral internal fill and is listed in evaluation.json. The source sheets stay unchanged.',
        'Counts and partial windows remain inputs; a genuine 0% point share stays 0%, not missing.',
        'The main and backup differ in both season-opening treatment AND available windows (3/5/10 versus 5/10). This is a comparison of the requested files, not an experiment isolating preseason alone.','',
        '## What the numbers can establish',
        'FIFA edition archives may include rating changes made after the historical match. Their availability before each kickoff is not established. These scores therefore cannot establish leakage-safe future forecasting performance.',
        'The 2025–26 results have already been examined in earlier experiments. This is a retrospective comparison, not a new untouched test. One validation season and one test season provide limited evidence.',
        'Standardization and missing-value fills are fitted using training matches only. Model choice is fixed using validation log loss before test metrics are calculated. Weights remain frozen during testing; form uses earlier completed results as they become available.',
        f'All candidates use the same {report["epochs"]} gradient steps, regularization and random seed 42. The neural network has hidden layers of 12 and 8 units. No separate probability calibration is fitted.',
        'A small difference on this one test season is not proof that an input set is better in general. The baseline is an additional reference, not one of the six trained candidates.',
        'These evaluation models were fitted on the training seasons only. Existing Starter/Advanced models and their saved results were not replaced.','',
        '## Run again',
        'Double-click Desktop → Premier League Predictor → Start.command, then choose **9**.',
        'To reopen the saved comparison without retraining, choose **10**.',
        'In Terminal: `./Start.command compare` from the Premier League Predictor folder. Training is local and uses the saved JSON snapshots; it does not download new results.']
    text='\n'.join(lines)+'\n';(out/'READ_RESULTS.md').write_text(text)
    body=''.join('<tr>'+''.join(f'<td>{html.escape(str(v))}</td>' for v in [r[0],r[1],f'{r[2]:.3f}',f'{r[3]:.3f}',f'{r[4]:.1%}'])+'</tr>' for r in table_rows)
    notes=[]
    for line in lines[1:]:
        if not line or line.startswith('|'):continue
        if line.startswith('## '):notes.append('<h2>'+html.escape(line[3:])+'</h2>');continue
        content=re.sub(r'\*\*(.*?)\*\*',r'<strong>\1</strong>',html.escape(line))
        content=re.sub(r'`(.*?)`',r'<code>\1</code>',content)
        notes.append('<p>'+content+'</p>')
    notes=''.join(notes)
    (out/'READ_RESULTS.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Ratings and form comparison</title><style>body{font:16px/1.6 system-ui,sans-serif;max-width:1100px;margin:40px auto;padding:0 24px;color:#17324d}table{border-collapse:collapse;width:100%;margin:24px 0}th,td{padding:12px;text-align:left;border-bottom:1px solid #d6dee8}th{background:#17324d;color:white}td:nth-child(n+3){text-align:right}tr:nth-child(even){background:#eef4f8}p{max-width:95ch}</style><h1>Ratings and form comparison</h1><p>Exploratory retrospective comparison. FIFA rating dates are unverified.</p><table><thead><tr><th>Inputs</th><th>Learner</th><th>Validation log loss</th><th>Test log loss</th><th>Test accuracy</th></tr></thead><tbody>'+body+'</tbody></table>'+notes+'</html>')
    with (out/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['inputs','learner','validation_log_loss','test_log_loss','test_accuracy']);w.writerows(table_rows)
    print('\n'+text)

def run(project,out,validation='2024-25',test='2025-26',epochs=400):
    if not validation<test:raise ValueError('Validation season must precede test season.')
    games,arrays,y,masks,names,manifest=load_data(project,validation,test)
    report={'validation_season':validation,'test_season':test,'epochs':epochs,'seed':42,
        'training_first_season':min(g['season'] for g,m in zip(games,masks['train']) if m),
        'training_last_season':max(g['season'] for g,m in zip(games,masks['train']) if m),
        'counts':{k:int(v.sum()) for k,v in masks.items()},'data_manifest_sha256':manifest,
        'code_manifest_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),ROOT/'learner.py')},
        'rating_dates_verified_before_matches':False,'features':names,'models':{},'missing_data':{},
        'comparison_scope':'Exact requested files: main has 3/5/10 windows; backup has 5/10 windows.',
        'missing_policy':'Training-column means plus explicit per-team/window missing flags; no fixtures dropped.'}
    fitted={};prepared={};imputers={}
    baseline=learner.fit_model('frequency',arrays['ratings'][masks['train']],y[masks['train']],epochs)
    report['baseline']={'validation':metrics(baseline,arrays['ratings'][masks['validation']],y[masks['validation']])}
    for variant in VARIANTS:
        raw=arrays[variant];means,never_observed=fit_imputer(raw,masks['train']);x=impute(raw,means)
        prepared[variant]=x;imputers[variant]=means.tolist()
        report['missing_data'][variant]={'all_missing_training_features':[names[variant][i] for i in never_observed],
            'fixtures_with_missing_numeric_form':{split:int(np.isnan(raw[mask]).any(axis=1).sum()) for split,mask in masks.items()}}
        for kind in ('logistic','neural'):
            label=f'{variant}_{kind}';print(f'Training {LABELS[variant]} / {kind} ...',flush=True)
            model=learner.fit_model(kind,x[masks['train']],y[masks['train']],epochs);fitted[label]=model
            report['models'][label]={'variant':variant,'kind':kind,'feature_count':x.shape[1],
                'validation':metrics(model,x[masks['validation']],y[masks['validation']])}
    report['selected_using_validation_only']=min(fitted,key=lambda k:report['models'][k]['validation']['log_loss'])
    # The selection is fixed before any test metric is evaluated.
    report['baseline']['test']=metrics(baseline,arrays['ratings'][masks['test']],y[masks['test']])
    probabilities={}
    for label,model in fitted.items():
        x=prepared[report['models'][label]['variant']][masks['test']]
        report['models'][label]['test']=metrics(model,x,y[masks['test']])
        probabilities[label]=learner.probabilities(model,x)
    out.mkdir(parents=True,exist_ok=True)
    (out/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'evaluation_models.json').write_text(json.dumps({'fit_scope':'Training seasons only; not refitted on validation or test.','models':fitted,'training_only_imputation_means':imputers,'features':names,'frequency_baseline':baseline},separators=(',',':'))+'\n')
    with (out/'test_predictions.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);labels=list(probabilities)
        w.writerow(['fixture_id','season','date','home','away','actual']+[label+'_'+suffix for label in labels for suffix in ('home_win','draw','away_win')])
        for j,i in enumerate(np.flatnonzero(masks['test'])):
            g=games[i];w.writerow([g['id'],g['season'],g['date'],g['home'],g['away'],learner.OUTCOMES[y[i]]]+[float(v) for label in labels for v in probabilities[label][j]])
    write_report(report,out);return report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=ROOT.parents[1]);parser.add_argument('--output',type=Path)
    parser.add_argument('--validation-season',default='2024-25');parser.add_argument('--test-season',default='2025-26')
    parser.add_argument('--epochs',type=int,default=400)
    args=parser.parse_args()
    if args.epochs<1:parser.error('--epochs must be positive')
    try:run(args.project.resolve(),args.output or args.project/'Results/Comparisons',args.validation_season,args.test_season,args.epochs)
    except (OSError,ValueError,KeyError,TypeError) as error:parser.exit(1,f'Could not run comparison: {error}\nSee Models/Comparisons/README.md.\n')

if __name__=='__main__':main()
