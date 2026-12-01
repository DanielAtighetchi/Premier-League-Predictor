#!/usr/bin/env python3
"""Premier League Advanced: richer pre-match features with explicit data coverage."""
import argparse
import copy
import hashlib
import itertools
import json
from datetime import date, datetime, timezone
from pathlib import Path

import features as f
import learning

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
RESULTS=ROOT/'results'


def read_optional(path):
    return json.loads(path.read_text()) if path.exists() else []


def load_contexts(path=None):
    rows=read_optional(path or DATA/'context.json')
    if not isinstance(rows,list):
        raise ValueError('context.json must be a list of match context objects.')
    result={}
    for row in rows:
        key=f.match_key(row)
        if key in result:
            raise ValueError('Duplicate match context: '+key)
        result[key]=row
    return result


def load_workload():
    rows=read_optional(DATA/'additional_matches.json')
    seen=set()
    for row in rows:
        date.fromisoformat(row['date'])
        if not row.get('team') or not row.get('competition') or not row.get('source'):
            raise ValueError('Each additional club match requires team, date, competition and source.')
        key=(row['team'],row['date'])
        if key in seen:
            raise ValueError('Duplicate additional club match: '+str(key))
        seen.add(key)
    return rows


def context_for(game,contexts,profile):
    record=contexts.get(f.match_key(game))
    if not record:
        return None
    try:
        f.validate_context(record,profile)
    except (ValueError,KeyError,TypeError) as error:
        raise ValueError(f'Invalid context for {f.match_key(game)}: {error}') from error
    return record


def examples(matches,contexts,workload,profile):
    state=f.new_state()
    rows=[]
    for _,group in itertools.groupby(matches,key=lambda m:m['date']):
        games=list(group)
        f.start_season(state,games[0]['season'])
        for game in games:
            core=f.core_features(game,state,workload)
            record=context_for(game,contexts,profile) if profile!='core' else None
            values=core if profile=='core' else core+f.context_features(record,core,profile) if record else None
            gh,ga=game['goals']
            rows.append({'game':game,'x':values,'y':0 if gh>ga else 1 if gh==ga else 2})
        f.update_day(games,state)
    return rows,state


def file_manifest():
    paths=sorted((DATA/'raw').glob('*.json'))+[DATA/'context.json',DATA/'additional_matches.json']
    return {str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths if path.exists()}


def status(as_of):
    matches=learning.load_matches(as_of)
    contexts=load_contexts()
    weather,full,errors=0,0,[]
    for game in matches:
        record=contexts.get(f.match_key(game))
        if not record:
            continue
        for profile in ('weather','full'):
            try:
                f.validate_context(record,profile)
                if profile=='weather':weather+=1
                else:full+=1
            except (ValueError,KeyError,TypeError) as error:
                errors.append(f'{profile}: {f.match_key(game)}: {error}')
    result={'completed_PL_matches':len(matches),'latest_result':matches[-1]['date'],
        'valid_weather_records':weather,'valid_full_XI_and_weather_records':full,
        'additional_club_match_records':len(load_workload()),'context_errors':errors}
    print(json.dumps(result,indent=2))
    return result


def train(as_of,profile='core',epochs=400):
    import numpy as np
    matches=learning.load_matches(as_of)
    contexts=load_contexts()
    workload=[r for r in load_workload() if r['date']<as_of.isoformat()]
    rows,state=examples(matches,contexts,workload,profile)
    val=learning.season_name(learning.current_season(as_of)-2)
    test=learning.season_name(learning.current_season(as_of)-1)
    for season in (val,test):
        count=sum(m['season']==season for m in matches)
        if count!=380:
            raise ValueError(f'Need all 380 PL results for {season}, found {count}.')
    available=np.array([r['x'] is not None for r in rows])
    seasons=np.array([r['game']['season'] for r in rows])
    original_masks={'train':seasons<val,'validation':seasons==val,'test':seasons==test}
    masks={k:v&available for k,v in original_masks.items()}
    counts={k:{'eligible':int(masks[k].sum()),'total':int(v.sum())} for k,v in original_masks.items()}
    for split,minimum in [('train',760),('validation',100),('test',100)]:
        if counts[split]['eligible']<minimum:
            raise ValueError(f'{profile} is not trainable: {split} has {counts[split]["eligible"]} complete records; '
                f'need at least {minimum}. Missing starting-XI/weather inputs are never fabricated. '
                'Use status for coverage, or train --profile core for the available-data model.')
    x=np.array([r['x'] if r['x'] is not None else [0.]*len(f.names(profile)) for r in rows])
    y=np.array([r['y'] for r in rows])
    original_x,_,_=learning.make_examples(matches)
    original_x=np.array(original_x)
    model_defs=[('frequency','frequency',original_x),('original_logistic','logistic',original_x),
                ('advanced_logistic','logistic',x),('advanced_neural','neural',x)]
    models={}
    report={'profile':profile,'as_of_exclusive':as_of.isoformat(),'validation_season':val,
        'test_season':test,'counts':counts,'features':f.names(profile),'form_recent_weight':f.FORM_WEIGHT,
        'form_older_weight':1-f.FORM_WEIGHT,'models':{},'epochs':epochs,'seed':42,
        'data_manifest':file_manifest(),'workload_scope':'PL plus supplied club matches' if workload else 'Premier League only',
        'limitations':['2025–26 was already inspected in the original experiment; this comparison is retrospective.',
            'No separately fitted probability calibration; one validation season and one test season.',
            'Core excludes starting XIs and weather. Full requires complete timestamped context.',
            'Rest and congestion are club-fixture proxies, not individual-player fatigue.']}
    for label,kind,inputs in model_defs:
        print(f'Training {label} ({profile}) ...',flush=True)
        model=learning.fit_model(kind,inputs[masks['train']],y[masks['train']],epochs)
        models[label]=(model,inputs)
        report['models'][label]={'validation':learning.evaluate(model,inputs[masks['validation']],y[masks['validation']])}
    selected=min(('advanced_logistic','advanced_neural'),key=lambda k:report['models'][k]['validation']['log_loss'])
    report['selected_using_validation_only']=selected
    # Freeze the choice before reporting test scores.
    for label,(model,inputs) in models.items():
        report['models'][label]['test']=learning.evaluate(model,inputs[masks['test']],y[masks['test']])
    out=RESULTS/profile
    out.mkdir(parents=True,exist_ok=True)
    (out/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
    lines=['# Advanced model comparison','',f'Profile: **{profile}**. Validation: {val}. Test: {test}.',
        f'Latest result in the cached data: **{matches[-1]["date"]}**. Refresh before current predictions.',
        f'Selected new model using validation log loss: **{selected}**.','',
        '| Model | Validation log loss | Test log loss | Test accuracy |',
        '|---|---:|---:|---:|']
    for label,result in report['models'].items():
        lines.append(f'| {label} | {result["validation"]["log_loss"]:.3f} | {result["test"]["log_loss"]:.3f} | {result["test"]["accuracy"]:.1%} |')
    lines+=['',f'Coverage: {json.dumps(counts)}.',
        'All models above use the same eligible fixtures within each split.',
        'Incomplete context can cause selection bias in weather/full profiles; scores are not automatically comparable with the core full-season scores.',
        'Lower log loss is better. Matching accuracy does not imply matching probability quality.','',
        '## What is active',
        '- Elo strength, learned home advantage, last five head-to-head meetings (within five years).',
        '- Team and venue form: most recent five games get 75% of the blend; games six to ten get 25%.',
        '- Rest days and fixture counts over 7, 14 and 28 days.',
        f'- Workload scope: {report["workload_scope"]}.']
    if profile=='core':
        lines+=['- Starting-XI matchups and weather: **NOT ACTIVE — historical inputs are missing.**']
    else:
        lines+=['- Weather forecast: active.']
        lines+=['- Starting-XI positional rating matchups: active.'] if profile=='full' else ['- Starting-XI matchups: not active in weather-only profile.']
    lines+=['','## Interpretation',*report['limitations'],
        'Test features update with earlier known results; model weights are frozen during evaluation.',
        'The deployed model below is refitted on all eligible completed matches and has not itself been independently tested.',
        'Inspect feature weights and results rather than assuming that adding more variables improves performance.']
    (out/'READ_RESULTS.md').write_text('\n'.join(lines)+'\n')
    kind='logistic' if selected=='advanced_logistic' else 'neural'
    final=learning.fit_model(kind,x[available],y[available],epochs)
    bundle={'profile':profile,'model':final,'state':state,'as_of_exclusive':as_of.isoformat(),
        'last_result':matches[-1]['date'],'last_fit_example':max(r['game']['date'] for r in rows if r['x'] is not None),
        'features':f.names(profile),'additional_games':workload,'data_manifest':report['data_manifest'],
        'teams':sorted({m[t] for m in matches if m['season']==max(seasons) for t in ('home','away')})}
    (out/'model.json').write_text(json.dumps(bundle)+'\n')
    test_ids=np.flatnonzero(masks['test'])
    test_probs={label:learning.probabilities(model,inputs[masks['test']]).tolist()
                for label,(model,inputs) in models.items()}
    predictions=[{'date':rows[i]['game']['date'],'home':rows[i]['game']['home'],'away':rows[i]['game']['away'],
        'actual':learning.OUTCOMES[rows[i]['y']],
        'probabilities':{label:p[j] for label,p in test_probs.items()}} for j,i in enumerate(test_ids)]
    (out/'test_predictions.json').write_text(json.dumps(predictions,indent=2)+'\n')
    print('\n'+'\n'.join(lines))
    print(f'\nSaved results in {out}. Latest known result: {bundle["last_result"]}.')
    return report


def predict(profile,home,away,day,fixture_path=None):
    bundle=json.loads((RESULTS/profile/'model.json').read_text())
    record=json.loads(fixture_path.read_text()) if fixture_path else None
    if record:
        home,away,day=record['home'],record['away'],date.fromisoformat(record['date'])
    if not home or not away or not day:
        raise ValueError('Supply --home, --away, --date, or a --fixture JSON file.')
    if day<date.fromisoformat(bundle['as_of_exclusive']):
        raise ValueError('Prediction date is before the model training cutoff.')
    if home==away or any(name not in bundle['state']['teams'] for name in (home,away)):
        raise ValueError('Select two different known teams. Run teams for the names.')
    if profile=='core' and record:
        raise ValueError('The core model does not use lineup/weather context; choose a trained weather/full profile.')
    if profile!='core' and not record:
        raise ValueError('This profile requires --fixture with timestamped pre-match context.')
    if record and f.stamp(record['cutoff_utc'])>datetime.now(timezone.utc):
        raise ValueError('The fixture prediction cutoff has not arrived yet; confirmed-XI inputs cannot be verified in advance.')
    game={'date':day.isoformat(),'home':home,'away':away}
    state=copy.deepcopy(bundle['state'])
    f.start_season(state,learning.season_name(learning.current_season(day)))
    core=f.core_features(game,state,bundle['additional_games'])
    values=core+(f.context_features(record,core,profile) if profile!='core' else [])
    p=learning.probabilities(bundle['model'],[values])[0]
    print(f'\n{home} vs {away} on {day} — hypothetical fixture unless verified separately')
    print(f'Profile: {profile}. Latest known result: {bundle["last_result"]}.')
    for label,value in zip(learning.OUTCOMES,p):
        print(f'{label:10} {value:6.1%}')
    if profile=='core':
        print('Starting XI and weather are NOT used in this prediction.')
    if (day-date.fromisoformat(bundle['last_result'])).days>14:
        print('Data is over 14 days old for this prediction date. Refresh results and retrain.')
    print('Intervening future games are not simulated; rest increases until the requested date.')
    return p


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['train','predict','status','teams','download','validate-context'])
    parser.add_argument('--profile',choices=['core','weather','full'],default='core')
    parser.add_argument('--as-of',type=date.fromisoformat,default=date.today())
    parser.add_argument('--epochs',type=int,default=400)
    parser.add_argument('--home')
    parser.add_argument('--away')
    parser.add_argument('--date',type=date.fromisoformat)
    parser.add_argument('--fixture',type=Path)
    args=parser.parse_args()
    try:
        if args.command=='download':learning.download(args.as_of)
        elif args.command=='status':status(args.as_of)
        elif args.command=='train':
            if args.epochs<1:raise ValueError('--epochs must be positive.')
            train(args.as_of,args.profile,args.epochs)
        elif args.command=='teams':
            bundle=json.loads((RESULTS/args.profile/'model.json').read_text())
            print('\n'.join(bundle['teams']))
        elif args.command=='validate-context':
            if not args.fixture:raise ValueError('Provide --fixture path/to/fixture.json.')
            f.validate_context(json.loads(args.fixture.read_text()),args.profile if args.profile!='core' else 'full')
            print('Context passed structural and declared-time checks. Verify source timestamps independently.')
        else:predict(args.profile,args.home,args.away,args.date,args.fixture)
    except (OSError,ValueError,KeyError,TypeError,ImportError) as error:
        parser.exit(1,f'Could not finish: {error}\nSee README.md for input requirements.\n')


if __name__=='__main__':main()
