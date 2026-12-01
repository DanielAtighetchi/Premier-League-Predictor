#!/usr/bin/env python3
"""Flat-stake accounting replay of a specified model from the rolling-season tests."""
import argparse
import csv
import html
import json
from collections import Counter
from datetime import datetime
from decimal import Decimal
from pathlib import Path

import numpy as np
import betting_replay as accounting
import compare as core
import learner
import rolling_compare as rolling

ROOT=Path(__file__).resolve().parent
ALIASES={'Man City':'Manchester City','Man United':'Manchester United','Newcastle':'Newcastle United',
 'Tottenham':'Tottenham Hotspur','Brighton':'Brighton & Hove Albion','Wolves':'Wolverhampton Wanderers',
 'Bournemouth':'AFC Bournemouth','Cardiff':'Cardiff City','Huddersfield':'Huddersfield Town',
 'Leicester':'Leicester City','West Ham':'West Ham United'}

def run(project,out,season='2018-19',model_key='main_logistic',stake=Decimal('100.00')):
    stake=Decimal(str(stake));accounting.settle(stake,2,False)
    folder=project/'Results/Rolling Season Comparison'
    report=core.read(folder/'evaluation.json')
    fold=next((f for f in report['folds'] if f['test_season']==season),None)
    if fold is None or model_key not in fold['models']:raise ValueError('Season/model not in the saved rolling evaluation')
    for relative,digest in report['data_manifest_sha256'].items():
        if accounting.sha(project/relative)!=digest:raise ValueError('Evaluation input changed: '+relative)
    bundle_path=folder/'folds'/season/'evaluation_models.json'
    bundle=core.read(bundle_path)
    if bundle['training_last_season']>=bundle['validation_season'] or bundle['validation_season']>=season:
        raise ValueError('Model training/validation/test dates are not chronological')
    games,arrays,y,names,_=rolling.all_arrays(project,season)
    _,masks=rolling.fold_masks(games,season)
    variant=fold['models'][model_key]['variant']
    x=core.impute(arrays[variant],np.asarray(bundle['training_only_imputation_means'][variant]))
    probabilities=learner.probabilities(bundle['models'][model_key],x[masks['test']])
    test_games=[g for g,m in zip(games,masks['test']) if m]
    with (folder/'test_predictions.csv').open(encoding='utf-8-sig',newline='') as f:
        saved=[r for r in csv.DictReader(f) if r['test_season']==season]
    saved_probs=np.asarray([[float(r[model_key+'_'+s]) for s in ('home_win','draw','away_win')] for r in saved])
    if len(test_games)!=380 or len(saved)!=380 or not np.allclose(probabilities,saved_probs,rtol=0,atol=1e-12):
        raise ValueError('Need all 380 predictions reproduced from the frozen evaluation weights')
    score=rolling.positions.score(probabilities,y[masks['test']])
    if score!=fold['models'][model_key]['test']:raise ValueError('Model scores do not reproduce the reported season')
    odds_path=project/'Data/Betting Odds/premier_league_odds.json'
    odds=core.unique_index([r for r in core.read(odds_path)['matches'] if r['season']==season],lambda r:r['fixture_id'],'odds')
    if set(odds)!={g['id'] for g in test_games}:raise ValueError('Odds and model fixture sets differ')
    raw_path=project/'Data/Betting Odds/Sources'/f'{season}.csv'
    raw={}
    with raw_path.open(encoding='utf-8-sig',newline='') as f:
        for line,r in enumerate(csv.DictReader(f),2):
            key=(datetime.strptime(r['Date'],'%d/%m/%Y').date().isoformat(),
                 ALIASES.get(r['HomeTeam'],r['HomeTeam']),ALIASES.get(r['AwayTeam'],r['AwayTeam']))
            if key in raw:raise ValueError('Duplicate raw fixture')
            raw[key]=(line,r)
    ledger=[];cumulative=Decimal('0.00')
    for game,p,saved_row in zip(test_games,probabilities,saved):
        if saved_row['fixture_id']!=game['id']:raise ValueError('Saved prediction fixture order mismatch')
        quote=odds[game['id']]
        if any(quote[k]!=game[k] for k in ('season','date','home','away','home_goals','away_goals')):
            raise ValueError('Odds fixture differs from model result source')
        line,original=raw[(game['date'],game['home'],game['away'])]
        if (int(original['FTHG']),int(original['FTAG']))!=(game['home_goals'],game['away_goals']):
            raise ValueError('Raw odds file score differs from result source')
        for side,column in zip(accounting.SIDES,('B365H','B365D','B365A')):
            price=quote['bet365_pre_'+side]
            if price is None or Decimal(str(price))!=Decimal(original[column]):
                raise ValueError('Bet365 pre-closing price missing or disagrees with original CSV')
        pick=int(np.argmax(p));actual=0 if game['home_goals']>game['away_goals'] else 1 if game['home_goals']==game['away_goals'] else 2
        if saved_row['actual']!=accounting.OUTCOMES[actual]:raise ValueError('Stored outcome differs from score')
        win=pick==actual;price=Decimal(str(quote['bet365_pre_'+accounting.SIDES[pick]]))
        returned,profit=accounting.settle(stake,price,win);cumulative+=profit
        ledger.append(dict(fixture_id=game['id'],season=season,date=game['date'],home=game['home'],away=game['away'],
            pick=accounting.OUTCOMES[pick],predicted_probability=float(p[pick]),prob_home=float(p[0]),prob_draw=float(p[1]),prob_away=float(p[2]),
            actual=accounting.OUTCOMES[actual],score=f'{game["home_goals"]}-{game["away_goals"]}',won=win,
            bookmaker='Bet365',quote_series='pre-closing',decimal_odds=str(price),stake=str(stake),
            gross_return=str(returned),net_profit=str(profit),cumulative_profit=str(cumulative),
            source_csv_line=line,source_url=quote['source_url'],quote_capture_timestamp=quote['quote_capture_timestamp']))
    staked=stake*len(ledger);gross=sum((Decimal(r['gross_return']) for r in ledger),Decimal('0.00'))
    summary=dict(season=season,model_key=model_key,model_label=rolling.model_label(model_key),
        accuracy=score['accuracy'],log_loss=score['log_loss'],bets=len(ledger),wins=sum(r['won'] for r in ledger),losses=sum(not r['won'] for r in ledger),
        stake_per_match=str(stake),total_staked=str(staked),gross_return_including_returned_stakes=str(gross),
        net_profit=str(gross-staked),return_on_stakes=float((gross-staked)/staked),pick_counts=dict(Counter(r['pick'] for r in ledger)),
        training_first_season=fold['training_first_season'],training_last_season=fold['training_last_season'],
        training_matches=fold['counts']['train'],validation_season=fold['validation_season'],
        rule='One flat-stake bet on the highest-probability home/draw/away outcome for every match. No skipping, value filter, accumulators or compounding.',
        selection='User-requested ratings + form logistic model in the already-observed 60.3% season. Season choice uses hindsight; no model or odds are selected by realised profit.',
        bookmaker='Bet365',quote_series='pre-closing',quote_capture_times_verified=False,
        prices_cross_checked_against_raw_csv=True,predictions_reproduced_from_frozen_weights=True,
        bet365_closing_triplets_available=sum(all(r['bet365_close_'+s] is not None for s in accounting.SIDES) for r in odds.values()),
        limitations=['The season was selected after its accuracy was observed. This is a retrospective accounting replay.',
          'FIFA snapshot availability before the historical fixtures remains unverified.',
          'Bet365 pre-closing quotes have no verified exact capture timestamps or executable availability at the model cutoff.',
          'This is before any additional taxes or fees. Total staked is turnover, not an assumed starting bankroll.',
          'No later-season or deployment-refitted weights are used. No real bets are placed.'],
        source_hashes=dict(odds_json=accounting.sha(odds_path),original_odds_csv=accounting.sha(raw_path),
          rolling_evaluation=accounting.sha(folder/'evaluation.json'),evaluation_models=accounting.sha(bundle_path),
          held_out_predictions=accounting.sha(folder/'test_predictions.csv'),replay_code=accounting.sha(Path(__file__)),settlement_code=accounting.sha(ROOT/'betting_replay.py')))
    out.mkdir(parents=True,exist_ok=True)
    with (out/'match_ledger.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(ledger[0]));writer.writeheader();writer.writerows(ledger)
    payload=dict(summary=summary,ledger=ledger)
    (out/'replay.json').write_text(json.dumps(payload,indent=2)+'\n');write_report(payload,out)
    print(json.dumps(summary,indent=2));return payload

def write_report(payload,out):
    s=payload['summary'];cash=lambda v:f'${Decimal(v):,.2f}'
    lines=[f'# {s["season"]} hypothetical betting replay','',
        f'Model: **{s["model_label"]}**. Accuracy: **{s["accuracy"]:.1%}**.','',
        f'- Bets: **{s["bets"]}**, one per match, at **{cash(s["stake_per_match"])}** each.',
        f'- Wins: **{s["wins"]}**. Losses: **{s["losses"]}**.',
        f'- Total staked: **{cash(s["total_staked"])}**.',
        f'- Total returned, including returned winning stakes: **{cash(s["gross_return_including_returned_stakes"])}**.',
        f'- Net profit/loss: **{cash(s["net_profit"])}**. Return on stakes: **{s["return_on_stakes"]:.2%}**.','',
        '## Rules and verification',s['rule'],
        'Prices are the archived Bet365 B365H/B365D/B365A decimal odds for the model’s selected outcome. All 380 home/draw/away price triplets were checked against the original Football-Data season CSV, with fixture dates, teams and scores.',
        'A winning bet returns stake multiplied by decimal odds, including the returned stake. A losing bet returns zero. Each settlement is rounded to cents, half up. The bookmaker margin is already reflected in the quoted prices and is not deducted again.',
        f'The stored predictions were reproduced from weights fitted on {s["training_first_season"]} through {s["training_last_season"]} ({s["training_matches"]:,} games). Validation was {s["validation_season"]}. Weights stayed frozen during the replay; form uses earlier completed results.',
        f'The original table’s 60.3% model is replayed exactly. The original validation-selected model for this fold was different; it is not substituted here. Bet365 closing triplets available in this archive: {s["bet365_closing_triplets_available"]}/380. No other bookmaker is substituted.','',
        '## Limits',s['selection'],*s['limitations'],'',
        '## Files and rerunning',
        'match_ledger.csv contains all 380 picks, three model probabilities, odds, results, settlements and cumulative profit. replay.json includes the summary, full ledger and source hashes.',
        'From Models/Comparisons, run with a NumPy-capable Python: `python3 season_betting_replay.py --season 2018-19 --model main_logistic --stake 100`.',
        'Source: https://www.football-data.co.uk/mmz4281/1819/E0.csv',
        'Quote definitions and historic pre-closing coverage: https://football-data.co.uk/data.php']
    (out/'READ_RESULTS.md').write_text('\n'.join(lines)+'\n')
    import re
    body=[]
    for line in lines:
        if not line:continue
        if line.startswith('## '):body.append('<h2>'+html.escape(line[3:])+'</h2>')
        elif line.startswith('# '):body.append('<h1>'+html.escape(line[2:])+'</h1>')
        else:body.append('<p>'+re.sub(r'\*\*(.*?)\*\*',r'<strong>\1</strong>',html.escape(line))+'</p>')
    rows=''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [r['date'],r['home']+' vs '+r['away'],r['pick'],r['decimal_odds'],r['actual'],cash(r['net_profit']),cash(r['cumulative_profit'])])+'</tr>' for r in payload['ledger'])
    (out/'READ_RESULTS.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+s['season']+' betting replay</title><style>body{font:16px/1.6 system-ui,sans-serif;color:#17324d;max-width:1150px;margin:36px auto;padding:0 24px}p{max-width:100ch;overflow-wrap:anywhere}table{border-collapse:collapse;width:100%}th,td{padding:10px;text-align:left;border-bottom:1px solid #d6dee8}th{background:#17324d;color:white}tr:nth-child(even){background:#eef4f8}.table{overflow-x:auto}h2{margin-top:32px}</style>'+''.join(body)+'<h2>Every match</h2><div class="table"><table><tr><th>Date</th><th>Match</th><th>Pick</th><th>Odds</th><th>Actual</th><th>Net P/L</th><th>Cumulative P/L</th></tr>'+rows+'</table></div></html>')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=ROOT.parents[1]);parser.add_argument('--output',type=Path)
    parser.add_argument('--season',default='2018-19');parser.add_argument('--model',default='main_logistic')
    parser.add_argument('--stake',type=Decimal,default=Decimal('100.00'));args=parser.parse_args()
    run(args.project.resolve(),args.output or args.project/'Results/Betting Replay'/args.season,args.season,args.model,args.stake)

if __name__=='__main__':main()
