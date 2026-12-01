"""Freeze strictly earlier-date feature matrices for the research campaign."""
import csv
import hashlib
import itertools
import io
import json
from collections import defaultdict
from datetime import date,datetime
from pathlib import Path
import numpy as np
import rolling_compare as rolling
import compare as core

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[3]
CACHE=HERE.parent/'cache'
ALIASES={'Blackburn':'Blackburn Rovers','Wigan':'Wigan Athletic','Birmingham':'Birmingham City',
 'Wolves':'Wolverhampton Wanderers','Man United':'Manchester United','Man City':'Manchester City',
 'Newcastle':'Newcastle United','Tottenham':'Tottenham Hotspur','Swansea':'Swansea City',
 'Stoke':'Stoke City','Hull':'Hull City','Cardiff':'Cardiff City','Leicester':'Leicester City',
 'Norwich':'Norwich City','Brighton':'Brighton & Hove Albion','Huddersfield':'Huddersfield Town',
 'Leeds':'Leeds United','Ipswich':'Ipswich Town','Luton':'Luton Town',"Nott'm Forest":'Nottingham Forest',
 'Nottm Forest':'Nottingham Forest','Sheffield Utd':'Sheffield United','Sheff Utd':'Sheffield United',
 'Coventry':'Coventry City','Charlton':'Charlton Athletic','Derby':'Derby County'}

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text())

def load_stats(project,games):
    ratings=read(project/'Data/FIFA Ratings/premier_league_fifa_ratings.json')
    aliases={**ratings['team_name_aliases'],**ALIASES}
    required={(g['season'],g['home'],g['away']):g for g in games};stats={};manifest={}
    for path in sorted((project/'Data/Betting Odds/Sources').glob('????-??.csv')):
        if path.stem>'2025-26':continue
        manifest[str(path.relative_to(project))]=sha(path)
        raw_bytes=path.read_bytes()
        try:text=raw_bytes.decode('utf-8-sig')
        except UnicodeDecodeError:text=raw_bytes.decode('cp1252')
        with io.StringIO(text,newline='') as f:
            for r in csv.DictReader(f):
                if not r.get('HomeTeam') or not r.get('FTHG'):continue
                key=(path.stem,aliases.get(r['HomeTeam'],r['HomeTeam']),aliases.get(r['AwayTeam'],r['AwayTeam']))
                g=required.get(key)
                if g is None:continue
                day=None
                for fmt in ('%d/%m/%Y','%d/%m/%y'):
                    try:day=datetime.strptime(r['Date'],fmt).date().isoformat();break
                    except ValueError:pass
                if day!=g['date'] or (int(r['FTHG']),int(r['FTAG']))!=(g['home_goals'],g['away_goals']):
                    raise ValueError('Statistics fixture/date/score mismatch: '+str(key))
                if g['id'] in stats:raise ValueError('Duplicate raw statistics')
                stats[g['id']]={field:float(r[field]) if r.get(field) not in ('',None) else np.nan
                    for field in ('HS','AS','HST','AST','HC','AC','HY','AY','HR','AR')}
    if len(stats)!=len(games):raise ValueError('Not all model fixtures have a raw statistics record')
    return stats,manifest

def temporal_features(games,stats,xg):
    output=[];histories=defaultdict(list);all_histories=defaultdict(list);names=None
    for day,group in itertools.groupby(games,key=lambda g:g['date']):
        batch=list(group);pending=[]
        for g in batch:
            row={};opponent_context={}
            for side,other in [('home','away'),('away','home')]:
                team=g[side];opponent=g[other];prior=histories[(g['season'],team)]
                opp=histories[(g['season'],opponent)]
                opp_ppg=(sum(r['points'] for r in opp)+3*1.35)/(len(opp)+3)
                opp_gf=(sum(r['gf'] for r in opp)+3*1.4)/(len(opp)+3)
                opp_ga=(sum(r['ga'] for r in opp)+3*1.4)/(len(opp)+3)
                opponent_context[side]=(opp_ppg,opp_gf,opp_ga)
                gate=len(prior)<3
                row[side+'_form_withheld']=float(gate)
                row[side+'_season_games']=len(prior)
                row[side+'_season_progress']=len(prior)/38
                all_prior=all_histories[team]
                rest=(date.fromisoformat(day)-date.fromisoformat(all_prior[-1]['date'])).days if all_prior else 60
                row[side+'_rest_days']=min(rest,60)
                row[side+'_prior_result_known']=float(bool(all_prior))
                for window in (7,14,28):
                    row[f'{side}_league_games_{window}d']=sum(0<(date.fromisoformat(day)-date.fromisoformat(r['date'])).days<=window for r in all_prior[-12:])
                for n in (3,5,10,20):
                    recent=prior[-n:]
                    for field in ('gf','ga','points','shots_for','shots_against','sot_for','sot_against','corners_for','corners_against','xgf','xga'):
                        vals=np.asarray([r[field] for r in recent],dtype=float)
                        complete=bool(len(vals)) and np.isfinite(vals).all()
                        row[f'{side}_recent{n}_{field}']=float(vals.mean()) if not gate and complete else np.nan
                    row[f'{side}_recent{n}_count']=len(recent) if not gate else np.nan
                    for kind in ('xg','shots'):
                        field='xgf' if kind=='xg' else 'shots_for'
                        row[f'{side}_recent{n}_{kind}_count']=sum(np.isfinite(r[field]) for r in recent) if not gate else np.nan
                    if recent and not gate:
                        row[f'{side}_recent{n}_opponent_ppg']=float(np.mean([r['opp_ppg'] for r in recent]))
                        row[f'{side}_recent{n}_weighted_points']=float(np.mean([r['points']*r['opp_ppg']/1.35 for r in recent]))
                        row[f'{side}_recent{n}_attack_residual']=float(np.mean([r['gf']-r['opp_ga'] for r in recent]))
                        row[f'{side}_recent{n}_defence_residual']=float(np.mean([r['ga']-r['opp_gf'] for r in recent]))
                    else:
                        for field in ('opponent_ppg','weighted_points','attack_residual','defence_residual'):row[f'{side}_recent{n}_{field}']=np.nan
                venue='H' if side=='home' else 'A'
                venue_prior=[r for r in prior if r['venue']==venue]
                for n in (5,10):
                    recent=venue_prior[-n:]
                    for field in ('gf','ga','points','shots_for','sot_for','xgf','xga'):
                        vals=[r[field] for r in recent]
                        row[f'{side}_venue{n}_{field}']=float(np.mean(vals)) if vals and not gate and np.isfinite(vals).all() else np.nan
                    row[f'{side}_venue{n}_count']=len(recent) if not gate else np.nan
                for half in (3,7):
                    recent=prior[-20:]
                    weights=np.exp(-np.log(2)*np.arange(len(recent)-1,-1,-1)/half)
                    for field in ('gf','ga','points','shots_for','sot_for','xgf','xga'):
                        vals=np.asarray([r[field] for r in recent],dtype=float)
                        row[f'{side}_ewma{half}_{field}']=float(np.average(vals,weights=weights)) if len(vals) and not gate and np.isfinite(vals).all() else np.nan
            if names is None:names=list(row)
            if list(row)!=names:raise ValueError('Temporal feature schema drift')
            output.append([row[name] for name in names])
            pending.append((g,opponent_context))
        # No outcome or final-match statistic enters any feature on its own calendar day.
        for g,contexts in pending:
            raw=stats[g['id']];record=xg.get(g['id'])
            for side,other in [('home','away'),('away','home')]:
                home=side=='home';gf=g[side+'_goals'];ga=g[other+'_goals']
                opp_ppg,opp_gf,opp_ga=contexts[side]
                r=dict(id=g['id'],date=day,season=g['season'],venue='H' if home else 'A',
                    gf=gf,ga=ga,points=3 if gf>ga else 1 if gf==ga else 0,
                    shots_for=raw['HS' if home else 'AS'],shots_against=raw['AS' if home else 'HS'],
                    sot_for=raw['HST' if home else 'AST'],sot_against=raw['AST' if home else 'HST'],
                    corners_for=raw['HC' if home else 'AC'],corners_against=raw['AC' if home else 'HC'],
                    xgf=record['home_xg' if home else 'away_xg'] if record else np.nan,
                    xga=record['away_xg' if home else 'home_xg'] if record else np.nan,
                    opp_ppg=opp_ppg,opp_gf=opp_gf,opp_ga=opp_ga)
                histories[(g['season'],g[side])].append(r);all_histories[g[side]].append(r)
    return np.asarray(output),names

def build(project=PROJECT):
    games,base,y,base_names,manifest=rolling.all_arrays(project,'2025-26')
    stats,stats_manifest=load_stats(project,games);manifest.update(stats_manifest)
    xg_path=project/'Data/Expected Goals/premier_league_xg.json'
    xp=read(xg_path);xg={r['fixture_id']:r for r in xp['match_xg'] if r['season']<='2025-26'}
    manifest[str(xg_path.relative_to(project))]=sha(xg_path)
    for g in games:
        r=xg.get(g['id'])
        if r and any(r[k]!=g[k] for k in ('season','date','home','away','home_goals','away_goals')):raise ValueError('xG fixture mismatch')
    temporal,tn=temporal_features(games,stats,xg)
    contrasts=base['ratings'][:,:4]-base['ratings'][:,4:8]
    cn=['rating_gap_'+s for s in core.RATING_FIELDS]
    contrasts=np.column_stack([contrasts,base['ratings'][:,1]-base['ratings'][:,7],base['ratings'][:,5]-base['ratings'][:,3]])
    cn+=['home_attack_vs_away_defence','away_attack_vs_home_defence']
    position_path=project/'Data/League Positions/premier_league_positions.json'
    pi={r['fixture_id']:r for r in read(position_path)['matches']}
    table=[];table_names=[]
    for g in games:
        row=pi[g['id']];values=[];names=[]
        for side in ('home','away'):
            gp=row[side+'_played']
            for field in ('points','goals_for','goals_against','goal_difference','wins','draws','losses'):
                values.append(row[side+'_'+field]/gp if gp else np.nan);names.append(side+'_table_'+field+'_per_game')
        table.append(values);table_names=names
    table=np.asarray(table)
    indexes=lambda predicate:[i for i,name in enumerate(tn) if predicate(name)]
    is_xg=lambda name:name.endswith('_xgf') or name.endswith('_xga') or name.endswith('_xg_count')
    is_stats=lambda name:any(s in name for s in ('shots','sot_','corners'))
    basics=indexes(lambda n:not is_xg(n) and not is_stats(n))
    stat_idx=indexes(lambda n:is_stats(n));xg_idx=indexes(is_xg)
    arrays={};names={}
    def add(key,blocks,schemas):arrays[key]=np.column_stack(blocks);names[key]=sum(schemas,[])
    for key in ('ratings','main','main_positions','form_only','form_positions'):
        arrays[key]=base[key];names[key]=base_names[key]
    add('contrasts',[contrasts],[cn])
    add('compact',[base['main'],contrasts],[base_names['main'],cn])
    add('rich',[base['main_positions'],contrasts,table,temporal[:,basics]],[base_names['main_positions'],cn,table_names,[tn[i] for i in basics]])
    add('stats',[arrays['rich'],temporal[:,stat_idx]],[names['rich'],[tn[i] for i in stat_idx]])
    add('xg',[arrays['rich'],temporal[:,xg_idx]],[names['rich'],[tn[i] for i in xg_idx]])
    add('full',[arrays['stats'],temporal[:,xg_idx]],[names['stats'],[tn[i] for i in xg_idx]])
    add('results',[base['form_positions'],table,temporal[:,basics]],[base_names['form_positions'],table_names,[tn[i] for i in basics]])
    add('results_full',[arrays['results'],temporal[:,stat_idx],temporal[:,xg_idx]],[names['results'],[tn[i] for i in stat_idx],[tn[i] for i in xg_idx]])
    # Home/away feature differences are a compact alternative to many overlapping columns.
    tlookup={name:i for i,name in enumerate(tn)}
    paired=[n for n in tn if n.startswith('home_') and 'away_'+n[5:] in tlookup]
    temporal_diffs=np.column_stack([temporal[:,tlookup[n]]-temporal[:,tlookup['away_'+n[5:]]] for n in paired])
    add('differences',[contrasts,temporal_diffs],[cn,['difference_'+n[5:] for n in paired]])
    teams=sorted({g[side] for g in games for side in ('home','away')})
    identity=np.asarray([[float(g[side]==team) for side in ('home','away') for team in teams] for g in games])
    identity_names=[side+'_club_'+team for side in ('home','away') for team in teams]
    for base_name in ('main','rich','results'):
        add(base_name+'_identity',[arrays[base_name],identity],[names[base_name],identity_names])
    odds_path=project/'Data/Betting Odds/premier_league_odds.json';odds={r['fixture_id']:r for r in read(odds_path)['matches']}
    market=[]
    for g in games:
        prices=[odds[g['id']]['bet365_pre_'+s] for s in ('home','draw','away')]
        if any(p is None or p<=1 for p in prices):raise ValueError('Missing Bet365 market quote')
        inverse=1/np.asarray(prices);market.append(inverse/inverse.sum())
    manifest[str(odds_path.relative_to(project))]=sha(odds_path)
    arrays['market_only']=np.asarray(market);names['market_only']=['market_home','market_draw','market_away']
    add('market_main',[arrays['main'],arrays['market_only']],[names['main'],names['market_only']])
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(CACHE/'features.npz',y=y,temporal=temporal,**arrays,market=np.asarray(market))
    metadata=dict(games=games,feature_names=names,temporal_names=tn,manifest_sha256=manifest,
        policies={'history':'Strictly earlier London calendar dates; no target/same-day outcomes or final-match statistics in inputs.',
          'form':'Same-season histories; first three team league matches withheld for all new form windows.',
          'rest':'Earlier Premier League matches only, including previous season; no complete cup-workload claim.',
          'xg':'Prior-match archived Understat xG only; publication timestamps unverified.',
          'fifa':'Exact historical snapshot dates unverified. Results/no-FIFA feature sets omit all FIFA values.',
          'market':'Bet365 pre-closing normalized probabilities, quote timestamps unknown; separate market reference.'})
    (CACHE/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps({k:v.shape for k,v in arrays.items()}),flush=True)
    return metadata

def load():
    meta=read(CACHE/'metadata.json');data=np.load(CACHE/'features.npz')
    arrays={k:data[k] for k in data.files}
    if (CACHE/'strength.npz').exists():
        extra=np.load(CACHE/'strength.npz');arrays.update({k:extra[k] for k in extra.files})
        additional=read(CACHE/'strength_metadata.json')
        meta['feature_names'].update(additional['feature_names'])
        meta['auxiliary_hashes']={'strength.npz':sha(CACHE/'strength.npz'),'strength_metadata.json':sha(CACHE/'strength_metadata.json')}
    if (CACHE/'prior_quality.npz').exists():
        extra=np.load(CACHE/'prior_quality.npz');arrays.update({k:extra[k] for k in extra.files})
        additional=read(CACHE/'prior_quality_metadata.json');meta['feature_names'].update(additional['feature_names'])
        meta.setdefault('auxiliary_hashes',{}).update({'prior_quality.npz':sha(CACHE/'prior_quality.npz'),'prior_quality_metadata.json':sha(CACHE/'prior_quality_metadata.json')})
        arrays['form_prior']=arrays['main_prior'][:,8:]
        meta['feature_names']['form_prior']=meta['feature_names']['main_prior'][8:]
    arrays['market_log']=np.log(np.clip(arrays['market_only'],1e-8,1))
    if (CACHE/'league_context.npz').exists():
        extra=np.load(CACHE/'league_context.npz');arrays.update({k:extra[k] for k in extra.files})
        additional=read(CACHE/'league_context_metadata.json');meta['feature_names'].update(additional['feature_names'])
        meta.setdefault('auxiliary_hashes',{}).update({'league_context.npz':sha(CACHE/'league_context.npz'),'league_context_metadata.json':sha(CACHE/'league_context_metadata.json')})
    meta['feature_names']['market_log']=['log_market_home','log_market_draw','log_market_away']
    for key in ('ratings','main','goal_strength365','xg_strength365'):
        if key in arrays:
            arrays['market_log_'+key]=np.column_stack([arrays['market_log'],arrays[key]])
            meta['feature_names']['market_log_'+key]=meta['feature_names']['market_log']+meta['feature_names'][key]
    return meta,arrays

if __name__=='__main__':build()
