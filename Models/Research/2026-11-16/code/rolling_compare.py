#!/usr/bin/env python3
"""Evaluate the existing learners on successive, complete Premier League seasons."""
import argparse
import csv
import hashlib
import html
import json
from pathlib import Path

import numpy as np
import compare as core
import learner
import positions_compare as positions

ROOT=Path(__file__).resolve().parent
VARIANTS=positions.VARIANTS+('form_only','form_positions')
LABELS={**positions.LABELS,'form_only':'Form only (no FIFA)',
        'form_positions':'Form + positions (no FIFA)'}
KINDS=('logistic','neural')
ORIGINAL=tuple(v+'_'+k for v in positions.VARIANTS for k in KINDS)
NO_FIFA=tuple(v+'_'+k for v in ('form_only','form_positions') for k in KINDS)
POLICIES=('selected_original','selected_no_fifa')
POLICY_LABELS={'selected_original':'Validation-selected original model',
               'selected_no_fifa':'Validation-selected no-FIFA model',
               'frequency':'Frequency baseline'}
RESEARCH={
 'checked_date':'2026-11-13',
 'league_pages_checked':[
  'https://fifaindex.com/leagues/13-england-premier-league-1/fifa20',
  'https://fifaindex.com/leagues/13-england-premier-league-1/fc25'],
 'example_season':'2019-20','season_opened':'2019-08-09','game_worldwide_release':'2019-09-27',
 'season_opening_source':'https://www.premierleague.com/en/news/1300970',
 'game_release_source':'https://news.ea.com/press-releases/press-releases-details/2019/EA-SPORTS-FIFA-20-Returns-to-the-Streets-With-All-New-VOLTA-FOOTBALL-Mode-Available-Worldwide-Today/default.aspx',
 'conclusion':'Edition labels and game release dates do not establish the publication date of these exact archived team ratings. No verified pre-match dates are added to the dataset.',
 'release_date_limit':'Ratings can be announced before a game release; the release date is not used as a rating-availability cutoff.'}

def season(year):return f'{year}-{str(year+1)[-2:]}'

def fold_masks(games,test_season):
    year=int(test_season[:4]);validation=season(year-1)
    seasons=np.asarray([g['season'] for g in games])
    masks={'train':seasons<validation,'validation':seasons==validation,'test':seasons==test_season}
    for key in ('validation','test'):
        if int(masks[key].sum())!=380:raise ValueError('Need a complete '+key+' season for '+test_season)
    if int(masks['train'].sum())<760:raise ValueError('At least two training seasons required')
    return validation,masks

def all_arrays(project,last):
    validation=season(int(last[:4])-1)
    games,arrays,y,_,names,manifest=positions.load_data(project,validation,last)
    arrays['form_only']=arrays['main'][:,8:]
    arrays['form_positions']=arrays['main_positions'][:,8:]
    names['form_only']=names['main'][8:]
    names['form_positions']=names['main_positions'][8:]
    return games,arrays,y,names,manifest

def audit_ratings(project,last):
    doc=core.read(project/'Data/FIFA Ratings/premier_league_fifa_ratings.json')
    rows=doc['ratings'];relevant=[r for r in rows if r['season']<=last]
    dated=[r for r in relevant if r.get('snapshot_date') and r.get('snapshot_date_known') is True]
    verified=[r for r in relevant if r.get('prematch_date_verified') is True]
    by_season=[]
    for s in sorted({r['season'] for r in relevant}):
        current=[r for r in relevant if r['season']==s]
        by_season.append(dict(season=s,records=len(current),
            documented_snapshot_dates=sum(bool(r.get('snapshot_date')) for r in current),
            flagged_prematch_verified=sum(r.get('prematch_date_verified') is True for r in current),
            source_url=current[0]['source_url']))
    return dict(source_records=len(rows),records_in_used_seasons=len(relevant),
                documented_snapshot_dates=len(dated),flagged_prematch_verified=len(verified),
                checked_source_pages=RESEARCH['league_pages_checked'],
                source_check_scope='Saved metadata checked for every relevant record. Two live league archive pages spot-checked; no date supplied on those pages.',
                verified_for_all_historical_matches=False,seasons=by_season,research=RESEARCH,
                finding='Pre-match availability remains unverified. Form-only controls avoid this specific rating-timing issue, but still use retrospectively downloaded result data.')

def fit_fold(games,arrays,y,names,test_season,epochs,out):
    validation,masks=fold_masks(games,test_season)
    fitted,prepared,imputers,stats={},{},{},{}
    for variant in VARIANTS:
        means,missing=core.fit_imputer(arrays[variant],masks['train'])
        x=core.impute(arrays[variant],means);prepared[variant]=x;imputers[variant]=means.tolist()
        for kind in KINDS:
            key=variant+'_'+kind
            model=learner.fit_model(kind,x[masks['train']],y[masks['train']],epochs)
            fitted[key]=model
            stats[key]=dict(variant=variant,kind=kind,feature_count=x.shape[1],
                validation=positions.score(learner.probabilities(model,x[masks['validation']]),y[masks['validation']]))
    # Selections depend only on the prior validation season, before any test scores are computed.
    selected={policy:min(candidates,key=lambda k:stats[k]['validation']['log_loss'])
              for policy,candidates in [('selected_original',ORIGINAL),('selected_no_fifa',NO_FIFA)]}
    frequency=learner.fit_model('frequency',arrays['ratings'][masks['train']],y[masks['train']],epochs)
    probabilities={key:learner.probabilities(model,prepared[stats[key]['variant']][masks['test']]) for key,model in fitted.items()}
    probabilities['frequency']=learner.probabilities(frequency,arrays['ratings'][masks['test']])
    for key in stats:stats[key]['test']=positions.score(probabilities[key],y[masks['test']])
    for policy,key in selected.items():probabilities[policy]=probabilities[key]
    fold=dict(test_season=test_season,validation_season=validation,
        training_first_season=min(g['season'] for g,m in zip(games,masks['train']) if m),
        training_last_season=max(g['season'] for g,m in zip(games,masks['train']) if m),
        counts={k:int(v.sum()) for k,v in masks.items()},selected_using_validation_only=selected,
        models=stats,frequency_baseline=positions.score(probabilities['frequency'],y[masks['test']]),
        selected_policy_metrics={policy:positions.score(probabilities[policy],y[masks['test']]) for policy in POLICIES},
        missing_input_counts={v:{s:int(np.isnan(arrays[v][m]).any(axis=1).sum()) for s,m in masks.items()} for v in VARIANTS})
    folder=out/'folds'/test_season;folder.mkdir(parents=True,exist_ok=True)
    bundle=dict(fit_scope='Training seasons only; no validation/test refit',
        training_last_season=fold['training_last_season'],validation_season=validation,test_season=test_season,
        models=fitted,frequency_baseline=frequency,training_only_imputation_means=imputers,features=names,
        selected_using_validation_only=selected)
    (folder/'evaluation_models.json').write_text(json.dumps(bundle,separators=(',',':'))+'\n')
    return fold,probabilities,np.flatnonzero(masks['test'])

def model_label(key):
    if key in POLICY_LABELS:return POLICY_LABELS[key]
    variant,kind=key.rsplit('_',1)
    return LABELS[variant]+' / '+kind

def table(headers,rows):
    return ['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rows]

def write_report(report,out):
    aggregate=report['aggregate'];rows=[]
    for key in report['prediction_keys']:
        r=aggregate[key]
        rows.append([model_label(key),f'{r["accuracy"]:.1%}',f'{r["log_loss"]:.4f}',
            f'{r["season_accuracy_min"]:.1%}–{r["season_accuracy_max"]:.1%}',f'{r["seasons_at_least_60_percent"]}/{len(report["folds"])}'])
    season_rows=[]
    for fold in report['folds']:
        main=fold['models']['main_logistic']['test'];base=fold['frequency_baseline']
        chosen=fold['selected_policy_metrics']['selected_original'];no_fifa=fold['selected_policy_metrics']['selected_no_fifa']
        season_rows.append([fold['test_season'],fold['training_last_season'],fold['validation_season'],
            f'{main["accuracy"]:.1%}',f'{main["log_loss"]:.4f}',f'{chosen["accuracy"]:.1%}',
            f'{no_fifa["accuracy"]:.1%}',f'{base["accuracy"]:.1%}'])
    changes=[]
    for key,stats in report['feature_comparisons'].items():
        changes.append([stats['description'],f'{stats["pooled_log_loss_improvement"]:+.4f}',
            f'{stats["seasons_with_lower_log_loss"]}/{len(report["folds"])}',
            f'{stats["pooled_accuracy_change_percentage_points"]:+.2f}'])
    main=aggregate['main_logistic'];selected=aggregate['selected_original'];audit=report['rating_availability_audit']
    lines=['# Rolling-season model comparison','',
        f'{len(report["folds"])} complete test seasons: {report["first_test_season"]} through {report["last_test_season"]}. {main["matches"]:,} unique test matches.',
        f'Existing ratings + form logistic model: **{main["accuracy"]:.1%} accuracy**, **{main["log_loss"]:.4f} log loss** across all test matches.',
        f'The policy selecting among the original eight models using only the previous validation season achieved **{selected["accuracy"]:.1%} accuracy** and **{selected["log_loss"]:.4f} log loss**.',
        'This experiment measures consistency. It does not add a new learner or tune settings to increase accuracy. Lower log loss is better.','',
        '## All fixed models and selection policies',
        *table(['Model or policy','Pooled accuracy','Pooled log loss','Season accuracy range','Seasons at 60%+'],rows),'',
        'Pooled scores use every test match once for each model. The 60% column is descriptive; seasons and models were not selected for reaching that threshold.','',
        '## Season-by-season results',
        *table(['Test season','Train through','Validation','Ratings + form accuracy','Ratings + form loss','Selected-original accuracy','Selected-no-FIFA accuracy','Frequency accuracy'],season_rows),'',
        'The fixed ratings + form row is the logistic model that previously achieved 49.7% in 2025–26. Selection-policy rows can choose a different model each year using only the preceding validation season.',
        'For example, the 2018–19 test trains through 2016–17 and selects on 2017–18. The 2025–26 test trains through 2023–24 and selects on 2024–25.',
        'A result from an earlier test season may enter training or validation in a later fold, once that season has occurred. A test season never enters its own model fit, imputation or selection.','',
        '## Do feature additions help repeatedly?',
        *table(['Change, same learner','Pooled loss improvement','Seasons with lower loss','Accuracy change (points)'],changes),'',
        'Positive loss improvement favours the added feature. Accuracy changes are percentage points. Per-season direction counts are descriptive and do not prove statistical significance.','',
        '## FIFA rating availability audit',
        f'The source dataset has {audit["source_records"]} club-season rows. {audit["records_in_used_seasons"]} belong to seasons used here. Of those, **{audit["documented_snapshot_dates"]} have documented snapshot dates** and **{audit["flagged_prematch_verified"]} are marked as verified pre-match**.',
        'The saved metadata was checked for every relevant row. Live FIFA 20 and FC 25 league archive pages were spot-checked and did not document the exact rating snapshot date. The remaining live pages were not individually re-audited.',
        'An edition label is not a publication timestamp. FIFA 20 launched worldwide on 27 September 2019, whereas the 2019–20 Premier League opened on 9 August. Ratings may have been announced before launch; the game release date does not establish when these exact archived values became available.',
        'Therefore the rating-based scores remain retrospective. No dates are guessed, no release date is substituted for a snapshot date, and the rating files are unchanged.',
        'The four no-FIFA controls use only the existing same-season form, optionally with positions. They avoid this particular rating-availability issue. They do not prove that every archived input was published at the historical prediction time.',
        'Audit sources: '+RESEARCH['league_pages_checked'][0]+' and '+RESEARCH['league_pages_checked'][1],
        'Release source: '+RESEARCH['game_release_source'],
        'Season-opening source: '+RESEARCH['season_opening_source'],'',
        '## Fixed experiment rules',
        'Six input sets are tested with both logistic regression and the existing 12/8-unit neural network. Eight rating-based candidates reproduce the previous comparison; four no-FIFA controls omit the first eight rating inputs.',
        f'All fits use {report["epochs"]} gradient steps, seed 42, learning rate 0.04 and L2 coefficient 0.003. These settings are unchanged. No hyperparameter search or separate calibration is performed.',
        'Training expands from the 2004–05 season. Each test uses an earlier training period and one intervening validation season. Training-only imputation and standardization are fitted again for each fold.',
        'Original-model selection minimises validation log loss among the original eight candidates. No-FIFA selection minimises validation log loss among the four no-FIFA candidates. Both choices are fixed before scoring that fold’s test. Frequency is a reference, not a selection candidate.',
        'Weights remain fixed throughout each test season. Form and positions can update from strictly earlier match dates in that season. The first three team league games retain missing form, and opening-week positions remain missing.',
        'All models predict home win, draw and away win. Accuracy uses the largest of those three probabilities. Every model and policy is scored on all 380 games per season. No confidence filter or games dropped.',
        '2026–27 examples are excluded. Earlier reports, models and betting replays are not overwritten. This comparison does not refit a deployment model or simulate bets.','',
        '## What this establishes',
        'These are repeated historical simulations using today’s archived data and a previously developed pipeline. Some of these seasons were used in earlier model development. They are not eight newly untouched prospective tests.',
        'The already-inspected 2025–26 result is included for continuity and as a reproducibility check. Later folds use larger training sets and different historical conditions, so differences between seasons do not isolate a single cause.',
        'A future test requires fixing the data cutoff, model and prediction procedure before new matches are played, then recording predictions before their outcomes. No future matches or scheduled predictions were created in this task.','',
        '## Files and rerunning',
        'Use Start.command **19** to rerun and **20** to view these saved results. Terminal: `./Start.command compare-rolling`.',
        'evaluation.json contains the full metrics, fold definitions, selections, feature names and source/code hashes. test_predictions.csv contains all 15 model/policy probability triplets for every test match. model_summary.csv and season_results.csv provide numeric summaries. rating_availability_audit.json records the audit. folds/ retains the training-only fitted models and imputation values.']
    markdown='\n'.join(lines)+'\n';(out/'READ_RESULTS.md').write_text(markdown)
    rendered=[];in_table=False
    import re
    for line in lines:
        if line.startswith('|'):
            if not line.replace('|','').replace('-','').strip():continue
            tag='td' if in_table else 'th'
            if not in_table:rendered.append('<div class="table"><table>');in_table=True
            rendered.append('<tr>'+''.join(f'<{tag}>{html.escape(v.strip())}</{tag}>' for v in line.strip('|').split('|'))+'</tr>');continue
        if in_table:rendered.append('</table></div>');in_table=False
        if not line:continue
        if line.startswith('## '):rendered.append('<h2>'+html.escape(line[3:])+'</h2>')
        elif line.startswith('# '):rendered.append('<h1>'+html.escape(line[2:])+'</h1>')
        else:
            content=re.sub(r'\*\*(.*?)\*\*',r'<strong>\1</strong>',html.escape(line))
            content=re.sub(r'https://[^\s<]+',lambda m:'<a href="'+m[0]+'">'+m[0]+'</a>',content)
            rendered.append('<p>'+content+'</p>')
    (out/'READ_RESULTS.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Rolling-season comparison</title><style>body{font:16px/1.6 system-ui,sans-serif;color:#17324d;max-width:1250px;margin:36px auto;padding:0 24px}.table{overflow-x:auto}table{border-collapse:collapse;width:100%;margin:24px 0}th,td{padding:10px;text-align:left;border-bottom:1px solid #d6dee8}th{background:#17324d;color:white}tr:nth-child(even){background:#eef4f8}p{max-width:105ch;overflow-wrap:anywhere}h2{margin-top:34px}</style>'+''.join(rendered)+'</html>')
    print('\n'.join(lines[:24]),flush=True)

def run(project,out,first='2018-19',last='2025-26',epochs=400):
    years=range(int(first[:4]),int(last[:4])+1)
    if first!=season(int(first[:4])) or last!=season(int(last[:4])) or first>last:raise ValueError('Invalid season range')
    games,arrays,y,names,manifest=all_arrays(project,last)
    out.mkdir(parents=True,exist_ok=True)
    keys=tuple(v+'_'+k for v in VARIANTS for k in KINDS)+('frequency',)+POLICIES
    folds=[];collected={k:[] for k in keys};all_y=[];test_games=[]
    with (out/'test_predictions.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f);writer.writerow(['test_season','validation_season','training_last_season','fixture_id','date','home','away','actual','selected_original','selected_no_fifa']+[k+'_'+o for k in keys for o in ('home_win','draw','away_win')])
        for year in years:
            s=season(year);print('Training and evaluating fold '+s+' ...',flush=True)
            fold,probabilities,indices=fit_fold(games,arrays,y,names,s,epochs,out);folds.append(fold)
            for key in keys:collected[key].append(probabilities[key])
            all_y.append(y[indices]);test_games.extend(games[i] for i in indices)
            for j,i in enumerate(indices):
                g=games[i];writer.writerow([s,fold['validation_season'],fold['training_last_season'],g['id'],g['date'],g['home'],g['away'],learner.OUTCOMES[y[i]],fold['selected_using_validation_only']['selected_original'],fold['selected_using_validation_only']['selected_no_fifa']]+[float(v) for k in keys for v in probabilities[k][j]])
            print(s+': ratings + form logistic '+str(round(fold['models']['main_logistic']['test']['accuracy']*100,2))+'%',flush=True)
    pooled_y=np.concatenate(all_y);aggregate={}
    for key in keys:
        metrics=positions.score(np.concatenate(collected[key]),pooled_y)
        seasons=[fold['frequency_baseline'] if key=='frequency' else fold['selected_policy_metrics'][key] if key in POLICIES else fold['models'][key]['test'] for fold in folds]
        metrics.update(season_accuracy_min=min(r['accuracy'] for r in seasons),season_accuracy_max=max(r['accuracy'] for r in seasons),
            seasons_at_least_60_percent=sum(r['accuracy']>=.6 for r in seasons))
        aggregate[key]=metrics
    feature_comparisons={}
    for base,added,description in [('ratings','main','Add form to ratings'),('ratings','ratings_positions','Add positions to ratings'),
        ('main','main_positions','Add positions to ratings + form'),('form_only','form_positions','Add positions to form without FIFA')]:
        for kind in KINDS:
            a,b=base+'_'+kind,added+'_'+kind
            feature_comparisons[b]=dict(description=description+' / '+kind,
                pooled_log_loss_improvement=aggregate[a]['log_loss']-aggregate[b]['log_loss'],
                pooled_accuracy_change_percentage_points=100*(aggregate[b]['accuracy']-aggregate[a]['accuracy']),
                seasons_with_lower_log_loss=sum(fold['models'][b]['test']['log_loss']<fold['models'][a]['test']['log_loss'] for fold in folds))
    audit=audit_ratings(project,last)
    report=dict(first_test_season=first,last_test_season=last,epochs=epochs,seed=42,prediction_keys=keys,
        unique_test_matches=len({g['id'] for g in test_games}),folds=folds,aggregate=aggregate,
        feature_comparisons=feature_comparisons,features=names,data_manifest_sha256=manifest,
        code_manifest_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'positions_compare.py',ROOT/'compare.py',ROOT/'learner.py']},
        rating_availability_audit=audit,prospective_test=False,
        original_selection_candidates=ORIGINAL,no_fifa_selection_candidates=NO_FIFA)
    (out/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'rating_availability_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    with (out/'model_summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=['model','label','matches','accuracy','log_loss','brier_multiclass','season_accuracy_min','season_accuracy_max','seasons_at_least_60_percent']);writer.writeheader()
        for key,r in aggregate.items():writer.writerow(dict(model=key,label=model_label(key),**{k:r[k] for k in writer.fieldnames if k not in ('model','label')}))
    with (out/'season_results.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f);writer.writerow(['test_season','validation_season','training_last_season','training_matches','model','selected_model','accuracy','log_loss','matches'])
        for fold in folds:
            for key in keys:
                r=fold['frequency_baseline'] if key=='frequency' else fold['selected_policy_metrics'][key] if key in POLICIES else fold['models'][key]['test']
                writer.writerow([fold['test_season'],fold['validation_season'],fold['training_last_season'],fold['counts']['train'],key,fold['selected_using_validation_only'].get(key,''),r['accuracy'],r['log_loss'],r['matches']])
    write_report(report,out);return report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=ROOT.parents[1]);parser.add_argument('--output',type=Path)
    parser.add_argument('--first-test-season',default='2018-19');parser.add_argument('--last-test-season',default='2025-26')
    parser.add_argument('--epochs',type=int,default=400);args=parser.parse_args()
    if args.epochs<1:parser.error('--epochs must be positive')
    run(args.project.resolve(),args.output or args.project/'Results/Rolling Season Comparison',args.first_test_season,args.last_test_season,args.epochs)

if __name__=='__main__':main()
