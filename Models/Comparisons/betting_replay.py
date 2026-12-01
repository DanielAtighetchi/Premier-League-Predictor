#!/usr/bin/env python3
"""Retrospective 2025-26 flat-stake replay using the best recorded test-log-loss model."""
import argparse
import csv
import hashlib
import html
import json
from collections import Counter,defaultdict
from datetime import datetime
from decimal import Decimal,ROUND_HALF_UP
from pathlib import Path

import numpy as np
import compare as core
import learner

ROOT=Path(__file__).resolve().parent
SEASON='2025-26'
OUTCOMES=('Home win','Draw','Away win')
SIDES=('home','draw','away')
CENT=Decimal('0.01')

def money(value):return Decimal(str(value)).quantize(CENT,rounding=ROUND_HALF_UP)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def candidates(project):
    sources=[('Starter',project/'Results/Starter/evaluation.json'),
        ('Advanced core',project/'Results/Advanced/core/evaluation.json'),
        ('Ratings/form comparison',project/'Results/Comparisons/evaluation.json'),
        ('xG comparison',project/'Results/XG Comparison/evaluation.json')]
    rows=[]
    for family,path in sources:
        report=core.read(path)
        if report['test_season']!=SEASON or report['validation_season']!='2024-25':raise ValueError('Model report seasons differ: '+str(path))
        for key,entry in report['models'].items():
            if key=='frequency':continue
            rows.append({'family':family,'model_key':key,'validation_log_loss':entry['validation']['log_loss'],
                'test_log_loss':entry['test']['log_loss'],'test_accuracy':entry['test']['accuracy'],
                'report_relative_path':str(path.relative_to(project))})
    return sorted(rows,key=lambda r:(r['test_log_loss'],r['validation_log_loss'],r['family'],r['model_key']))

def settle(stake,odds,win):
    stake=Decimal(str(stake));odds=Decimal(str(odds))
    if not stake.is_finite() or stake<=0 or stake!=money(stake):raise ValueError('Stake must be a positive dollar amount with at most two decimals')
    if not odds.is_finite() or odds<=1:raise ValueError('Missing/invalid decimal price')
    returned=money(stake*odds) if win else Decimal('0.00')
    return returned,returned-stake

def winner_probabilities(project,winner):
    if winner['family']=='Ratings/form comparison':
        folder=project/'Results/Comparisons'
        games,arrays,y,masks,names,_=core.load_data(project,'2024-25',SEASON)
    elif winner['family']=='xG comparison':
        import xg_compare
        folder=project/'Results/XG Comparison'
        games,arrays,y,masks,names,_,_=xg_compare.load_data(project,'2014-15','2024-25',SEASON)
    else:
        raise ValueError('The winning legacy model has no preserved training-only bundle in this runner; do not use its deployment-refitted weights.')
    report=core.read(folder/'evaluation.json');bundle=core.read(folder/'evaluation_models.json')
    if 'Training seasons only' not in bundle['fit_scope']:raise ValueError('Need the preserved training-only evaluation models')
    for name,digest in report['data_manifest_sha256'].items():
        if sha(project/name)!=digest:raise ValueError('Input snapshot changed since model evaluation: '+name)
    key=winner['model_key'];variant=report['models'][key]['variant']
    x=core.impute(arrays[variant],np.array(bundle['training_only_imputation_means'][variant]))
    probabilities=learner.probabilities(bundle['models'][key],x[masks['test']])
    with (folder/'test_predictions.csv').open(encoding='utf-8-sig',newline='') as f:saved=list(csv.DictReader(f))
    test_games=[g for g,m in zip(games,masks['test']) if m]
    if len(test_games)!=380 or len(saved)!=380:raise ValueError('Need all 380 completed test fixtures')
    for i,(g,row) in enumerate(zip(test_games,saved)):
        if g['season']!=SEASON or row['fixture_id']!=g['id']:raise ValueError('Wrong-season or shifted predictions')
        prior=[float(row[key+'_'+s]) for s in ('home_win','draw','away_win')]
        if not np.allclose(probabilities[i],prior,rtol=0,atol=1e-12):raise ValueError('Saved predictions do not reproduce from frozen weights')
        actual=0 if g['home_goals']>g['away_goals'] else 1 if g['home_goals']==g['away_goals'] else 2
        if row['actual']!=OUTCOMES[actual]:raise ValueError('Stored target outcome disagrees with match score')
    evaluated=learner.evaluate(bundle['models'][key],x[masks['test']],y[masks['test']])
    if abs(evaluated['log_loss']-winner['test_log_loss'])>1e-12:raise ValueError('Reproduced model score differs from ranking')
    train_games=[g for g,m in zip(games,masks['train']) if m]
    timing={'training_first_season':min(g['season'] for g in train_games),
        'training_last_season':max(g['season'] for g in train_games),'training_matches':len(train_games),
        'validation_season':'2024-25','test_season':SEASON,'fit_scope':bundle['fit_scope'],
        'current_2026_27_examples_used':0,'test_season_used_for_model_choice_in_hindsight':True,
        'test_season_used_for_weight_fitting':False}
    return test_games,probabilities,timing,folder

def run(project,out,stake=Decimal('100.00')):
    stake=Decimal(str(stake));settle(stake,Decimal('2'),False)
    ranking=candidates(project);winner=ranking[0]
    games,probabilities,timing,model_folder=winner_probabilities(project,winner)
    odds_path=project/'Data/Betting Odds/premier_league_odds.json';document=core.read(odds_path)
    prices=core.unique_index([r for r in document['matches'] if r['season']==SEASON],lambda r:r['fixture_id'],'season odds')
    if set(prices)!={g['id'] for g in games}:raise ValueError('Odds and prediction fixture sets differ')
    raw_path=project/'Data/Betting Odds/Sources/2025-26.csv'
    with raw_path.open(encoding='utf-8-sig',newline='') as f:raw_quotes=list(csv.DictReader(f))
    # Cross-check the structured prices against the original season CSV by date and score.
    raw_index=defaultdict(list)
    for i,r in enumerate(raw_quotes,2):
        day=datetime.strptime(r['Date'],'%d/%m/%Y').date().isoformat()
        raw_index[(day,int(r['FTHG']),int(r['FTAG']))].append((i,r))
    aliases=core.read(project/'Data/FIFA Ratings/premier_league_fifa_ratings.json')['team_name_aliases']
    aliases={**aliases,'Man City':'Manchester City','Man United':'Manchester United','Newcastle':'Newcastle United',
        'Tottenham':'Tottenham Hotspur','Brighton':'Brighton & Hove Albion','Wolves':'Wolverhampton Wanderers',
        'Leeds':'Leeds United','Sunderland':'Sunderland','Burnley':'Burnley','Nott\'m Forest':'Nottingham Forest'}
    canon=lambda s:aliases.get(s,s)
    ledger=[];cumulative=Decimal('0.00');close_cumulative=Decimal('0.00');monthly={}
    for g,p in zip(games,probabilities):
        q=prices[g['id']]
        if any(q[k]!=g[k] for k in ('season','date','home','away','home_goals','away_goals')):raise ValueError('Odds fixture/date/score mismatch')
        raw_matches=[(i,r) for i,r in raw_index[(g['date'],g['home_goals'],g['away_goals'])]
            if canon(r['HomeTeam'])==g['home'] and canon(r['AwayTeam'])==g['away']]
        if len(raw_matches)!=1:raise ValueError('Could not uniquely verify original bookmaker record')
        source_line,original=raw_matches[0]
        for series,columns in [('bet365_pre',('B365H','B365D','B365A')),('bet365_close',('B365CH','B365CD','B365CA'))]:
            for side,column in zip(SIDES,columns):
                value=q[series+'_'+side]
                if value is None or Decimal(str(value))!=Decimal(original[column]):raise ValueError('Price differs from original source field')
        pick=int(np.argmax(p));actual=0 if g['home_goals']>g['away_goals'] else 1 if g['home_goals']==g['away_goals'] else 2
        win=pick==actual
        odd=Decimal(str(q['bet365_pre_'+SIDES[pick]]));close=Decimal(str(q['bet365_close_'+SIDES[pick]]))
        returned,profit=settle(stake,odd,win);close_return,close_profit=settle(stake,close,win)
        cumulative+=profit;close_cumulative+=close_profit
        row={'fixture_id':g['id'],'season':SEASON,'date':g['date'],'home':g['home'],'away':g['away'],
            'pick':OUTCOMES[pick],'predicted_probability':float(p[pick]),'prob_home':float(p[0]),'prob_draw':float(p[1]),'prob_away':float(p[2]),
            'decimal_odds':str(odd),'actual':OUTCOMES[actual],'score':f'{g["home_goals"]}-{g["away_goals"]}',
            'won':win,'stake':str(stake),'gross_return':str(returned),'net_profit':str(profit),'cumulative_profit':str(cumulative),
            'closing_odds':str(close),'closing_gross_return':str(close_return),'closing_net_profit':str(close_profit),'closing_cumulative_profit':str(close_cumulative),
            'bookmaker':'Bet365','primary_quote_series':'pre-closing','source_csv_line':source_line,'source_url':q['source_url'],
            'quote_capture_timestamp':q['quote_capture_timestamp'],'quote_time_verified':q['available_at_prediction_cutoff_verified']}
        ledger.append(row)
        month=g['date'][:7]
        if month not in monthly:monthly[month]={'month':month,'bets':0,'wins':0,'stake':Decimal('0'),'returned':Decimal('0'),'profit':Decimal('0')}
        m=monthly[month];m['bets']+=1;m['wins']+=win;m['stake']+=stake;m['returned']+=returned;m['profit']+=profit
    staked=stake*len(ledger);total=sum((Decimal(r['gross_return']) for r in ledger),Decimal('0'))
    close_total=sum((Decimal(r['closing_gross_return']) for r in ledger),Decimal('0'))
    summary={'season':SEASON,'model':winner,'model_label':'FIFA ratings + main league-only form, logistic regression' if winner['family']=='Ratings/form comparison' and winner['model_key']=='main_logistic' else winner['family']+' / '+winner['model_key'],
        'selection_rule':'Lowest recorded 2025-26 test log loss among trained candidates; retrospective hindsight selection, not selected by betting profit.',
        'candidates_compared':len(ranking),'stake_per_match':str(stake),'bets':len(ledger),'wins':sum(r['won'] for r in ledger),
        'losses':sum(not r['won'] for r in ledger),'total_staked':str(staked),'gross_return_including_returned_stakes':str(total),
        'net_profit':str(total-staked),'return_on_stakes':float((total-staked)/staked),
        'closing_price_sensitivity':{'gross_return':str(close_total),'net_profit':str(close_total-staked),'return_on_stakes':float((close_total-staked)/staked)},
        'pick_counts':dict(Counter(r['pick'] for r in ledger)),'weight_training':timing,
        'bet_rule':'Exactly one flat-stake bet per match on the highest-probability home/draw/away outcome; no value filter, skipping, accumulator or compounding.',
        'settlement':'Winning bet returns stake times decimal odds, including returned stake; losing bet returns zero. Round each settlement to cents, half up. No voids in these 380 completed fixtures.',
        'costs':'Gross hypothetical result before any additional taxes or fees; bookmaker overround is already in the quoted odds and is not deducted twice.',
        'limitations':['The model is chosen with hindsight using the same 2025-26 test season being replayed.',
            'FIFA archive rating availability before individual kickoffs is unverified.',
            'The archive calls the primary quotes pre-closing; exact capture timestamps and actual executable availability are unverified.',
            'Frozen evaluation weights were trained through 2023-24, not the deployment-refitted model. No 2026-27 examples enter the replay.',
            'Cumulative profit starts at zero for accounting only; no starting bankroll, funding limits or reinvestment policy is assumed.'],
        'source_hashes':{'odds_json':sha(odds_path),'original_2025_26_odds_csv':sha(raw_path),
            'model_evaluation':sha(model_folder/'evaluation.json'),'evaluation_models':sha(model_folder/'evaluation_models.json'),
            'held_out_predictions':sha(model_folder/'test_predictions.csv'),'replay_code':sha(Path(__file__))}}
    out.mkdir(parents=True,exist_ok=True)
    with (out/'match_ledger.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(ledger[0]));w.writeheader();w.writerows(ledger)
    with (out/'model_ranking.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(ranking[0]));w.writeheader();w.writerows(ranking)
    payload={'summary':summary,'ledger':ledger,'model_ranking':ranking,
        'monthly':[dict(m,stake=str(m['stake']),returned=str(m['returned']),profit=str(m['profit'])) for m in monthly.values()]}
    (out/'replay.json').write_text(json.dumps(payload,indent=2)+'\n')
    write_report(payload,out)
    print(json.dumps(summary,indent=2));return payload

def write_report(payload,out):
    s=payload['summary'];cash=lambda v:f'${Decimal(v):,.2f}'
    lines=['# 2025–26 hypothetical betting replay','',
        f'Model: **{s["model_label"]}**. Selected using the lowest recorded test log loss ({s["model"]["test_log_loss"]:.6f}).',
        '**This selection uses hindsight. The result is an accounting replay, not an untouched betting backtest.**','',
        f'- Bets: **{s["bets"]}**, one per completed Premier League match in 2025–26.',
        f'- Stake: **{cash(s["stake_per_match"])} per match**; total turnover **{cash(s["total_staked"])}**.',
        f'- Winning bets: **{s["wins"]}**. Losing bets: **{s["losses"]}**.',
        f'- Gross returned, including winning stakes: **{cash(s["gross_return_including_returned_stakes"])}**.',
        f'- Net profit/loss: **{cash(s["net_profit"])}**. Return on stakes: **{s["return_on_stakes"]:.2%}**.','',
        '## Bet selection and prices',s['bet_rule'],
        'The primary prices are Bet365 B365H/B365D/B365A, recorded by Football-Data as pre-closing prices. One bookmaker is used consistently; no best-price shopping is performed. A draw pick uses the draw price.',
        'Decimal-price returns include the returned stake. For example, a winning $100 bet at 2.50 returns $250, which is $150 net profit. A losing $100 bet loses $100.',
        s['costs'],'',
        '## Closing-price sensitivity',
        f'Using the same picks and stakes with Bet365 closing quotes instead gives **{cash(s["closing_price_sensitivity"]["gross_return"])} returned**, or **{cash(s["closing_price_sensitivity"]["net_profit"])} net** ({s["closing_price_sensitivity"]["return_on_stakes"]:.2%}). This is a separate price scenario, not a change in picks.',
        'Neither quote series supplies an exact historical capture timestamp. The source labels these as pre-closing and closing, but availability at the intended betting time is not independently proven.','',
        '## Model choice and timing',
        f'{s["candidates_compared"]} saved trained candidates were compared by test log loss. Bookmaker probability benchmarks and the frequency baseline are not trained-model candidates. No betting returns were used to pick the winner.',
        f'The chosen weights were fitted on {s["weight_training"]["training_first_season"]} through {s["weight_training"]["training_last_season"]} ({s["weight_training"]["training_matches"]:,} matches). They were frozen during 2025–26. Earlier 2025–26 results update form as they become known. The source sheets retain the first-three-games missing-form rule.',
        'The stored held-out probabilities were reproduced from the preserved evaluation weights. The live/deployment models refitted on later seasons were not used. No 2026–27 examples are used.',
        *s['limitations'],'',
        '## Files',
        '- match_ledger.csv: every prediction, price, result, settlement and cumulative profit.',
        '- betting_replay.xlsx: the ledger with native settlement formulas. The editable stake cell applies to this workbook only; the other report files remain the saved replay snapshot.',
        '- model_ranking.csv: model selection audit, including validation/test scores.',
        '- replay.json: full precision, both price scenarios, monthly totals and source hashes.','',
        'Source definitions: https://www.football-data.co.uk/notes.txt']
    (out/'READ_RESULTS.md').write_text('\n'.join(lines)+'\n')
    monthly=''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [m['month'],m['bets'],m['wins'],cash(m['stake']),cash(m['returned']),cash(m['profit'])])+'</tr>' for m in payload['monthly'])
    selected_rows=''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [r['date'],r['home']+' vs '+r['away'],r['pick'],r['decimal_odds'],r['actual'],cash(r['net_profit']),cash(r['cumulative_profit'])])+'</tr>' for r in payload['ledger'])
    paragraphs=[]
    import re
    for line in lines[1:]:
        if not line:continue
        if line.startswith('## '):paragraphs.append('<h2>'+html.escape(line[3:])+'</h2>');continue
        content=re.sub(r'\*\*(.*?)\*\*',r'<strong>\1</strong>',html.escape(line));paragraphs.append('<p>'+content+'</p>')
    (out/'READ_RESULTS.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>2025–26 betting replay</title><style>body{font:16px/1.6 system-ui,sans-serif;color:#17324d;max-width:1150px;margin:36px auto;padding:0 24px}table{border-collapse:collapse;width:100%;margin:24px 0}td,th{padding:10px;text-align:left;border-bottom:1px solid #d6dee8}th{background:#17324d;color:white}tr:nth-child(even){background:#eef4f8}h2{margin-top:36px}p{max-width:100ch}</style><h1>2025–26 hypothetical betting replay</h1>'+''.join(paragraphs)+'<h2>Monthly settlements</h2><table><tr><th>Month</th><th>Bets</th><th>Wins</th><th>Staked</th><th>Returned</th><th>Net P/L</th></tr>'+monthly+'</table><h2>Every match</h2><table><tr><th>Date</th><th>Match</th><th>Pick</th><th>Odds</th><th>Actual</th><th>Net P/L</th><th>Cumulative P/L</th></tr>'+selected_rows+'</table></html>')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=ROOT.parents[1]);p.add_argument('--output',type=Path);p.add_argument('--stake',type=Decimal,default=Decimal('100.00'))
    args=p.parse_args()
    try:run(args.project.resolve(),args.output or args.project/'Results/Betting Replay',args.stake)
    except (OSError,ValueError,KeyError,TypeError) as e:p.exit(1,'Could not replay: '+str(e)+'\n')

if __name__=='__main__':main()
