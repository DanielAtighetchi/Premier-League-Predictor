#!/usr/bin/env python3
"""Compare FIFA ratings and main form with/without pre-match league positions."""
import argparse
import csv
import hashlib
import html
import json
from datetime import date
from pathlib import Path

import numpy as np
import compare as core
import learner

ROOT = Path(__file__).resolve().parent
VARIANTS = ('ratings', 'ratings_positions', 'main', 'main_positions')
LABELS = {'ratings':'Ratings only', 'ratings_positions':'Ratings + positions',
          'main':'Ratings + form', 'main_positions':'Ratings + form + positions'}
POSITION_NAMES = ['home_league_position', 'away_league_position', 'league_positions_missing']

def position_features(game, row):
    if any(row[k] != game[k] for k in ('season','date','home','away')) or row['fixture_id'] != game['id']:
        raise ValueError('Position/fixture mismatch: ' + game['id'])
    if row['cutoff_date'] != game['date']:
        raise ValueError('Position cutoff must be the actual fixture date')
    if row['last_included_result_date'] is not None and row['last_included_result_date'] >= game['date']:
        raise ValueError('Same-day or future results in position features')
    h, a = row['home_position'], row['away_position']
    if row['position_status'] == 'opening_matchweek_blank':
        if h is not None or a is not None:
            raise ValueError('Opening-week positions must be missing')
        return [np.nan, np.nan, 1.]
    if row['position_status'] != 'available' or any(type(v) is not int or not 1 <= v <= 20 for v in (h,a)):
        raise ValueError('Expected competitive positions from 1 to 20')
    return [float(h), float(a), 0.]

def load_data(project, validation='2024-25', test='2025-26'):
    games, base, y, masks, base_names, manifest = core.load_data(project,validation,test)
    path = project / 'Data/League Positions/premier_league_positions.json'
    document = core.read(path)
    positions = core.unique_index(document['matches'],lambda r:r['fixture_id'],'position fixture')
    snapshots = core.unique_index(document['snapshots'],lambda s:s['snapshot_id'],'position snapshot')
    fixtures = {g['id']:g for g in games}
    # Build the required histories independently from model fixtures. No 2026–27 row is selected.
    by_season = {s:[g for g in games if g['season']==s] for s in {g['season'] for g in games}}
    checked, extra = set(), []
    for game in games:
        row = positions.get(game['id'])
        if row is None:
            raise ValueError('Missing position row: ' + game['id'])
        values = position_features(game,row)
        snapshot = snapshots.get(row['snapshot_id'])
        if snapshot is None or (snapshot['season'],snapshot['cutoff_date']) != (game['season'],game['date']):
            raise ValueError('Missing or mismatched day-start table')
        if row['snapshot_id'] not in checked:
            expected = {g['id'] for g in by_season[game['season']] if g['date'] < game['date']}
            ids = snapshot['prior_fixture_ids']
            if len(ids)!=len(set(ids)) or set(ids)!=expected or snapshot['prior_match_count']!=len(expected):
                raise ValueError('Table history differs from exact earlier-date results')
            if any(i not in fixtures or fixtures[i]['date'] >= game['date'] for i in ids):
                raise ValueError('Invalid history in league table')
            table = core.unique_index(snapshot['table'],lambda r:r['team'],'table club')
            if len(table)!=20:
                raise ValueError('Need all 20 clubs in day-start table')
            checked.add(row['snapshot_id'])
        table = {r['team']:r for r in snapshot['table']}
        if not values[-1] and any(row[side+'_position']!=table[game[side]]['position'] for side in ('home','away')):
            raise ValueError('Match position differs from its audit table')
        extra.append(values)
    extra = np.asarray(extra,dtype=float)
    arrays = {k:base[k] for k in ('ratings','main')}
    names = {k:base_names[k] for k in arrays}
    for k in ('ratings','main'):
        arrays[k+'_positions'] = np.concatenate((base[k],extra),axis=1)
        names[k+'_positions'] = base_names[k]+POSITION_NAMES
    manifest[str(path.relative_to(project))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return games, arrays, y, masks, names, manifest

def score(p,y):
    p=np.asarray(p,dtype=float);y=np.asarray(y)
    if p.shape!=(len(y),3) or not len(y) or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(axis=1),1):
        raise ValueError('Invalid home/draw/away probabilities')
    predicted=p.argmax(axis=1)
    return dict(log_loss=float(-np.log(np.clip(p[np.arange(len(y)),y],1e-12,1)).mean()),
                accuracy=float((predicted==y).mean()),
                brier_multiclass=float(((p-np.eye(3)[y])**2).sum(axis=1).mean()), matches=len(y),
                predicted_outcome_counts={name:int((predicted==i).sum()) for i,name in enumerate(learner.OUTCOMES)})

def paired_interval(base,added,y,days,repetitions=2000):
    losses=lambda p:-np.log(np.clip(p[np.arange(len(y)),y],1e-12,1))
    delta=losses(base)-losses(added)
    weeks=[tuple(date.fromisoformat(d).isocalendar()[:2]) for d in days]
    unique=sorted(set(weeks));lookup={w:i for i,w in enumerate(unique)}
    ids=np.array([lookup[w] for w in weeks])
    sums=np.bincount(ids,weights=delta);counts=np.bincount(ids)
    draws=np.random.default_rng(42).integers(0,len(unique),size=(repetitions,len(unique)))
    estimates=sums[draws].sum(axis=1)/counts[draws].sum(axis=1)
    return dict(test_log_loss_improvement=float(delta.mean()),
                approximate_week_cluster_95_interval=np.quantile(estimates,[.025,.975]).tolist(),
                calendar_week_clusters=len(unique), resamples=repetitions, seed=42,
                interpretation='Positive means adding positions helped. Exploratory interval conditional on these fitted models and this already-inspected test season.')

def table(headers, rows):
    return ['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+[
        '| '+' | '.join(map(str,r))+' |' for r in rows]

def write_report(report,out):
    baseline=report['frequency_baseline']
    rows=[['Frequency baseline','frequency',f'{baseline["validation"]["log_loss"]:.4f}',
           f'{baseline["test"]["log_loss"]:.4f}',f'{baseline["test"]["accuracy"]:.1%}',baseline['test']['predicted_outcome_counts']['Draw']]]
    for variant in VARIANTS:
        for kind in ('logistic','neural'):
            r=report['models'][variant+'_'+kind]
            rows.append([LABELS[variant],kind,f'{r["validation"]["log_loss"]:.4f}',
                         f'{r["test"]["log_loss"]:.4f}',f'{r["test"]["accuracy"]:.1%}',r['test']['predicted_outcome_counts']['Draw']])
    deltas=[]
    for key,stats in report['paired_position_test_comparisons'].items():
        lo,hi=stats['approximate_week_cluster_95_interval']
        r=report['models'][key]
        deltas.append([LABELS[r['variant']],r['kind'],f'{stats["test_log_loss_improvement"]:+.4f}',f'[{lo:+.4f}, {hi:+.4f}]'])
    selected=report['selected_using_validation_only'];winner=report['models'][selected]
    lines=['# League-position model comparison','',
        f'Training: {report["training_first_season"]} through {report["training_last_season"]} ({report["counts"]["train"]:,} matches).',
        f'Validation: {report["validation_season"]} ({report["counts"]["validation"]} matches). Test: {report["test_season"]} ({report["counts"]["test"]} matches).',
        'All eight trained candidates use exactly the same fixtures, seed, training steps and learner settings. Lower log loss is better.','',
        *table(['Inputs','Learner','Validation log loss','Test log loss','Test accuracy','Draw top picks'],rows),'',
        f'Selected using validation log loss before test scoring: **{LABELS[winner["variant"]]} / {winner["kind"]}**.',
        'Home win, draw and away win are modelled throughout. Accuracy takes the highest-probability outcome; draw top picks shows how often that was a draw.','',
        '## Effect of adding positions',
        *table(['Inputs with positions','Learner','Test loss improvement','Approximate 95% interval'],deltas),'',
        'Each row compares the model with its same-learner, same-input counterpart without positions. Positive improvement means lower log loss; negative means worse.',
        'Intervals resample calendar weeks 2,000 times with seed 42. An interval spanning zero leaves the direction uncertain. These intervals condition on the fitted models and one already-inspected season; they do not establish general future performance.','',
        '## What changed',
        'Ratings are the same eight home/away overall, attack, midfield and defence inputs used previously. Main form is the same last-3/5/10 league-only input set.',
        'Positions add exactly three inputs: the home competitive position, the away competitive position, and one missing-position indicator shared by the two teams. Points, games played, goal difference, alphabetic display order and final-season standings are not additional model inputs.',
        'The two ranks come from the table before any matches on the actual London calendar date. Prior dates within the same nominal round are included. Exact point/GD/goals-scored ties share a rank. Opening-week positions remain missing; delayed round-1 fixtures retain their actual-date positions.',
        'Missing ranks use the TRAINING-set mean internally plus the explicit missing indicator. Missing form uses the unchanged training-only imputation. Every fixture is retained, including opening games. Means and standardization never use validation or test data.',
        f'All candidates use {report["epochs"]} gradient steps, random seed 42, learning rate 0.04 and L2 coefficient 0.003. Neural hidden layers have 12 and 8 units. These settings match the original ratings/form comparison; no tuning against this test was performed.',
        f'Weights remain frozen after {report["training_last_season"]}. Form and league position use earlier completed results as the validation/test seasons progress. Validation is used for model choice. Seasons after {report["test_season"]} are excluded from fitting, selection and scoring.',
        'Saved evaluation_models.json contains the training-only fitted models, imputation means and feature names. test_predictions.csv stores every model’s home/draw/away probabilities for all 380 test matches.','',
        '## Limits of this test',
        'The default 2025–26 test season has already been inspected in previous experiments. This is another retrospective comparison, not a fresh untouched test.',
        'FIFA rating snapshot dates are unverified and may include updates made after a historical fixture. This issue remains even when the new standings feature uses only earlier results. The table snapshots are reconstructed from archived results, rather than individually verified against every published daily table.',
        'The original comparison reports and betting replay remain separate. This experiment does not simulate betting returns or establish a betting advantage. No separate probability calibration is fitted.','',
        '## Run again',
        'Use Start.command option **17** to rerun this comparison and **18** to view the saved report.',
        'Terminal: `./Start.command compare-positions`. All training uses saved local JSON files.']
    text='\n'.join(lines)+'\n';(out/'READ_RESULTS.md').write_text(text)
    rendered=[];in_table=False
    for line in lines:
        if line.startswith('|'):
            if not line.replace('|','').replace('-','').strip():continue
            tag='td' if in_table else 'th'
            if not in_table:rendered.append('<table>');in_table=True
            rendered.append('<tr>'+''.join(f'<{tag}>{html.escape(v.strip())}</{tag}>' for v in line.strip('|').split('|'))+'</tr>')
            continue
        if in_table:rendered.append('</table>');in_table=False
        if not line:continue
        if line.startswith('# '):rendered.append('<h1>'+html.escape(line[2:])+'</h1>')
        elif line.startswith('## '):rendered.append('<h2>'+html.escape(line[3:])+'</h2>')
        else:rendered.append('<p>'+html.escape(line).replace('**','')+'</p>')
    if in_table:rendered.append('</table>')
    (out/'READ_RESULTS.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>League-position comparison</title><style>body{font:16px/1.6 system-ui,sans-serif;color:#17324d;max-width:1200px;margin:36px auto;padding:0 24px}table{border-collapse:collapse;width:100%;margin:24px 0}th,td{padding:11px;text-align:left;border-bottom:1px solid #d6dee8}th{background:#17324d;color:white}tr:nth-child(even){background:#eef4f8}td:nth-child(n+3){text-align:right}p{max-width:100ch}h2{margin-top:32px}</style>'+''.join(rendered)+'</html>')
    with (out/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f);writer.writerow(['inputs','learner','validation_log_loss','test_log_loss','test_accuracy','draw_top_picks']);writer.writerows(rows)
    print('\n'.join(lines[:25]),flush=True)

def run(project,out,validation='2024-25',test='2025-26',epochs=400):
    if not validation<test:raise ValueError('Validation must precede test')
    games,arrays,y,masks,names,manifest=load_data(project,validation,test)
    report=dict(validation_season=validation,test_season=test,epochs=epochs,seed=42,
                counts={k:int(v.sum()) for k,v in masks.items()},
                training_first_season=min(g['season'] for g,m in zip(games,masks['train']) if m),
                training_last_season=max(g['season'] for g,m in zip(games,masks['train']) if m),
                data_manifest_sha256=manifest,features=names,models={},missing_data={},
                code_manifest_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'compare.py',ROOT/'learner.py']},
                position_fields=POSITION_NAMES,rating_dates_verified=False,
                model_choice='Minimum validation log loss among eight trained candidates, fixed before test scoring.')
    fitted,prepared,imputers={},{},{}
    frequency=learner.fit_model('frequency',arrays['ratings'][masks['train']],y[masks['train']],epochs)
    report['frequency_baseline']={'validation':score(learner.probabilities(frequency,arrays['ratings'][masks['validation']]),y[masks['validation']])}
    for variant in VARIANTS:
        raw=arrays[variant];means,unobserved=core.fit_imputer(raw,masks['train']);x=core.impute(raw,means)
        prepared[variant]=x;imputers[variant]=means.tolist()
        report['missing_data'][variant]=dict(never_observed_training_features=[names[variant][i] for i in unobserved],
            matches_with_missing_inputs={split:int(np.isnan(raw[mask]).any(axis=1).sum()) for split,mask in masks.items()})
        for kind in ('logistic','neural'):
            key=variant+'_'+kind;print('Training '+LABELS[variant]+' / '+kind+' ...',flush=True)
            model=learner.fit_model(kind,x[masks['train']],y[masks['train']],epochs);fitted[key]=model
            report['models'][key]=dict(variant=variant,kind=kind,feature_count=x.shape[1],
                validation=score(learner.probabilities(model,x[masks['validation']]),y[masks['validation']]))
    selected=min(fitted,key=lambda k:report['models'][k]['validation']['log_loss'])
    report['selected_using_validation_only']=selected
    # Test outcomes are evaluated only after the selection above is fixed.
    probabilities={};report['frequency_baseline']['test']=score(learner.probabilities(frequency,arrays['ratings'][masks['test']]),y[masks['test']])
    for key,model in fitted.items():
        x=prepared[report['models'][key]['variant']][masks['test']]
        probabilities[key]=learner.probabilities(model,x)
        report['models'][key]['test']=score(probabilities[key],y[masks['test']])
    days=[g['date'] for g,m in zip(games,masks['test']) if m]
    report['paired_position_test_comparisons']={}
    for variant in ('ratings','main'):
        for kind in ('logistic','neural'):
            base=variant+'_'+kind;key=variant+'_positions_'+kind
            report['paired_position_test_comparisons'][key]=paired_interval(probabilities[base],probabilities[key],y[masks['test']],days)
    out.mkdir(parents=True,exist_ok=True)
    (out/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'evaluation_models.json').write_text(json.dumps(dict(fit_scope='Training seasons only; no refit on validation or test',
        models=fitted,training_only_imputation_means=imputers,features=names,frequency_baseline=frequency),separators=(',',':'))+'\n')
    with (out/'test_predictions.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f);labels=list(probabilities)
        writer.writerow(['fixture_id','season','date','home','away','actual']+[k+'_'+o for k in labels for o in ('home_win','draw','away_win')])
        for j,i in enumerate(np.flatnonzero(masks['test'])):
            g=games[i];writer.writerow([g['id'],g['season'],g['date'],g['home'],g['away'],learner.OUTCOMES[y[i]]]+[float(v) for k in labels for v in probabilities[k][j]])
    write_report(report,out)
    return report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=ROOT.parents[1]);parser.add_argument('--output',type=Path)
    parser.add_argument('--validation-season',default='2024-25');parser.add_argument('--test-season',default='2025-26')
    parser.add_argument('--epochs',type=int,default=400)
    args=parser.parse_args()
    if args.epochs<1:parser.error('--epochs must be positive')
    run(args.project.resolve(),args.output or args.project/'Results/League Position Comparison',args.validation_season,args.test_season,args.epochs)

if __name__=='__main__':main()
