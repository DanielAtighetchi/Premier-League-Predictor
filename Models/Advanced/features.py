"""Pregame features. Nothing in this module learns from the target match result."""
import math
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from statistics import mean
from zoneinfo import ZoneInfo

FORM_WEIGHT = 0.75  # Matches 1–5 receive 75%; matches 6–10 receive 25%.
CORE_NAMES = [
    'elo_home', 'elo_away', 'elo_difference', 'league_home_advantage',
    'home_form_points', 'away_form_points', 'form_points_difference',
    'home_form_goals_for', 'away_form_goals_for',
    'home_form_goals_against', 'away_form_goals_against',
    'home_venue_points', 'away_venue_points',
    'home_history_count', 'away_history_count',
    'h2h_home_points', 'h2h_goal_difference', 'h2h_draw_rate', 'h2h_count',
    'home_rest_days', 'away_rest_days', 'rest_days_difference',
    'home_prior_game_known', 'away_prior_game_known',
    'home_games_7d', 'away_games_7d', 'home_games_14d', 'away_games_14d',
    'home_games_28d', 'away_games_28d']
WEATHER_NAMES = ['temperature_c', 'precipitation_mm', 'wind_kph', 'humidity_pct',
                 'wind_x_elo_difference', 'rain_x_form_difference']
LINEUP_NAMES = ['xi_mean_difference', 'xi_weakest_difference',
    'home_left_attack_vs_away_right_defence', 'home_right_attack_vs_away_left_defence',
    'home_centre_attack_vs_away_centre_defence',
    'away_left_attack_vs_home_right_defence', 'away_right_attack_vs_home_left_defence',
    'away_centre_attack_vs_home_centre_defence',
    'home_best_wide_mismatch', 'away_best_wide_mismatch', 'wide_mismatch_difference',
    'home_weak_defender_exposure', 'away_weak_defender_exposure',
    'home_left_duel_present', 'home_right_duel_present', 'home_centre_duel_present',
    'away_left_duel_present', 'away_right_duel_present', 'away_centre_duel_present']
ROLES = {'GK','LB','LWB','LCB','CB','RCB','RB','RWB','DM','LDM','RDM',
         'CM','LCM','RCM','AM','LAM','RAM','LM','RM','LW','RW','ST','CF','LST','RST'}
LEFT_ATTACK = {'LW','LM','LAM','LWB'}
RIGHT_ATTACK = {'RW','RM','RAM','RWB'}
CENTRE_ATTACK = {'ST','CF','LST','RST','AM'}
LEFT_DEFENCE = {'LB','LWB','LCB'}
RIGHT_DEFENCE = {'RB','RWB','RCB'}
CENTRE_DEFENCE = {'CB','LCB','RCB','DM','LDM','RDM'}


def stamp(value):
    if not isinstance(value,str) or not value:
        raise ValueError('A nonempty ISO timestamp with timezone is required.')
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if parsed.tzinfo is None:
        raise ValueError('Timestamps require UTC Z or an explicit timezone offset.')
    return parsed.astimezone(timezone.utc)


def match_key(game):
    return '|'.join([game['date'], game['home'], game['away']])


def names(profile):
    return CORE_NAMES + (WEATHER_NAMES if profile in ('weather','full') else []) + (LINEUP_NAMES if profile == 'full' else [])


def new_state():
    return {'teams': {}, 'h2h': {}, 'league_home_points': 4.5,
            'league_away_points': 3.6, 'league_games': 3, 'season': None}


def team(state, name):
    return state['teams'].get(name, {'elo':1500., 'history':[]})


def blended(history, field, prior):
    """Shrink short histories, then apply fixed weights to non-overlapping windows."""
    def average(games):
        return (sum(g[field] for g in games) + 2 * prior) / (len(games) + 2)
    return FORM_WEIGHT * average(history[-5:]) + (1 - FORM_WEIGHT) * average(history[-10:-5])


def start_season(state, season):
    if state['season'] and state['season'] != season:
        # Regress towards average to limit stale strength after summer or relegation.
        for entry in state['teams'].values():
            entry['elo'] = 1500 + 0.75 * (entry['elo'] - 1500)
    state['season'] = season


def core_features(game, state, additional_games):
    day = date.fromisoformat(game['date'])
    h, a = team(state,game['home']), team(state,game['away'])
    def history(entry, venue=None):
        rows = [r for r in entry['history'] if 0 < (day-date.fromisoformat(r['date'])).days <= 365]
        return [r for r in rows if venue is None or r['venue'] == venue]
    hh, ah = history(h), history(a)
    hp, ap = blended(hh,'points',1.35), blended(ah,'points',1.35)
    pair = sorted([game['home'],game['away']])
    h2h = [r for r in state['h2h'].get('|'.join(pair), [])
           if 0 < (day-date.fromisoformat(r['date'])).days <= 5*365][-5:]
    oriented = [(r['first_goals'],r['second_goals']) if game['home']==pair[0]
                else (r['second_goals'],r['first_goals']) for r in h2h]
    # Only supplied club matches are added to the PL history. Deduplicate by date;
    # multiple games for the same club on one calendar date are not supported.
    def workload(name, entry):
        dates = {r['date'] for r in entry['history'] if r['date'] < game['date']}
        dates.update(r['date'] for r in additional_games if r['team']==name and r['date'] < game['date'])
        deltas = sorted((day-date.fromisoformat(d)).days for d in dates)
        return [min(deltas[0],30) if deltas else 30, int(bool(deltas)),
                *[sum(0 < d <= window for d in deltas) for window in (7,14,28)]]
    wh, wa = workload(game['home'],h), workload(game['away'],a)
    result = [h['elo']/400, a['elo']/400, (h['elo']-a['elo'])/400,
        (state['league_home_points']-state['league_away_points'])/(3*state['league_games']),
        hp, ap, hp-ap, blended(hh,'gf',1.4), blended(ah,'gf',1.4),
        blended(hh,'ga',1.4), blended(ah,'ga',1.4),
        blended(history(h,'home'),'points',1.5), blended(history(a,'away'),'points',1.2),
        min(len(hh),10), min(len(ah),10),
        (sum(3 if gf>ga else 1 if gf==ga else 0 for gf,ga in oriented)+2*1.35)/(len(oriented)+2),
        sum(gf-ga for gf,ga in oriented)/(len(oriented)+2),
        (sum(gf==ga for gf,ga in oriented)+2*0.26)/(len(oriented)+2), len(oriented),
        wh[0],wa[0],wh[0]-wa[0],wh[1],wa[1],wh[2],wa[2],wh[3],wa[3],wh[4],wa[4]]
    assert len(result)==len(CORE_NAMES)
    return result


def update_day(games, state):
    changes = defaultdict(float)
    for game in games:
        home,away = game['home'],game['away']
        gh,ga = game['goals']
        h = state['teams'].setdefault(home, {'elo':1500.,'history':[]})
        a = state['teams'].setdefault(away, {'elo':1500.,'history':[]})
        expected = 1/(1+10**((a['elo']-h['elo']-60)/400))
        delta = 20*((1 if gh>ga else .5 if gh==ga else 0)-expected)
        changes[home]+=delta
        changes[away]-=delta
        for name,gf,gc,venue in [(home,gh,ga,'home'),(away,ga,gh,'away')]:
            state['teams'][name]['history'].append({'date':game['date'], 'gf':gf, 'ga':gc,
                'points':3 if gf>gc else 1 if gf==gc else 0,'venue':venue})
        first,second=sorted([home,away])
        pair=first+'|'+second
        fg,sg=(gh,ga) if home==first else (ga,gh)
        state['h2h'].setdefault(pair,[]).append({'date':game['date'],'first_goals':fg,'second_goals':sg})
        state['h2h'][pair]=state['h2h'][pair][-5:]
        state['league_home_points']+=3 if gh>ga else 1 if gh==ga else 0
        state['league_away_points']+=3 if ga>gh else 1 if gh==ga else 0
        state['league_games']+=1
    for name,delta in changes.items():
        state['teams'][name]['elo']+=delta


def number(value, low, high, label):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not low<=value<=high:
        raise ValueError(f'{label} must be a finite number in [{low}, {high}].')
    return value


def require_before(value, cutoff, label):
    if stamp(value)>cutoff:
        raise ValueError(f'{label} was available after the prediction cutoff (future-information leakage).')


def validate_context(record, profile='full'):
    if not record.get('source'):
        raise ValueError('Context requires source/provenance.')
    kickoff, cutoff = stamp(record['kickoff_utc']),stamp(record['cutoff_utc'])
    if kickoff-cutoff != timedelta(minutes=15):
        raise ValueError('This model uses a fixed prediction cutoff 15 minutes before kickoff.')
    if kickoff.astimezone(ZoneInfo('Europe/London')).date().isoformat()!=record['date']:
        raise ValueError('Context date must equal the London calendar date of kickoff.')
    if record['home']==record['away']:
        raise ValueError('A team cannot play itself.')
    weather=record.get('weather')
    if weather is None:
        raise ValueError('Missing historical weather forecast.')
    if weather.get('kind')!='forecast':
        raise ValueError('Weather must be a pre-match forecast, not observed/reanalysis weather.')
    if not weather.get('source'):
        raise ValueError('Weather source is required.')
    require_before(weather['available_at'],cutoff,'Weather forecast')
    if 'run_initialized_at' in weather and stamp(weather['run_initialized_at'])>stamp(weather['available_at']):
        raise ValueError('Forecast availability precedes its run initialization.')
    if abs((stamp(weather['valid_at'])-kickoff).total_seconds())>3600:
        raise ValueError('Forecast valid_at must be within one hour of kickoff.')
    for name,lo,hi in [('temperature_c',-40,60),('precipitation_mm',0,300),('wind_kph',0,300),('humidity_pct',0,100)]:
        number(weather[name],lo,hi,name)
    if profile != 'full':
        return
    if not record.get('rating_system'):
        raise ValueError('Declare a single consistent rating system, scaled 0–100 for both teams.')
    all_ids=[]
    for side in ('home','away'):
        lineup=record.get(side+'_lineup')
        if not lineup or lineup.get('confirmed') is not True:
            raise ValueError(f'{side} requires a confirmed starting XI.')
        require_before(lineup['available_at'],cutoff,side+' lineup')
        players=lineup['players']
        if len(players)!=11:
            raise ValueError(f'{side} lineup must have exactly 11 starters.')
        if sum(p['role']=='GK' for p in players)!=1:
            raise ValueError(f'{side} lineup must contain exactly one goalkeeper.')
        for p in players:
            if p['role'] not in ROLES or not p.get('player_id') or not p.get('name'):
                raise ValueError('Every starter needs a player_id, name and supported positional role.')
            number(p['rating'],0,100,'Player rating')
            require_before(p['rating_available_at'],cutoff,p['name']+' rating')
            if p.get('rating_basis') not in ('prior_matches','dated_external_rating','manual_pre_match'):
                raise ValueError('Rating basis must use prior matches, a dated external rating, or a recorded pre-match manual rating.')
            if not p.get('rating_source'):
                raise ValueError('Every rating requires source/provenance.')
            all_ids.append(str(p['player_id']))
    if len(all_ids)!=len(set(all_ids)):
        raise ValueError('A player is listed more than once across the starting XIs.')


def lineup_features(record):
    h=record['home_lineup']['players']
    a=record['away_lineup']['players']
    def ratings(players,roles):
        return [p['rating'] for p in players if p['role'] in roles]
    def duel(attackers,defenders,attack_roles,defence_roles):
        attack,defence=ratings(attackers,attack_roles),ratings(defenders,defence_roles)
        # No player in an assigned channel means no asserted duel, not a made-up role.
        return (mean(attack)-mean(defence),max(attack)-min(defence),1) if attack and defence else (0.,0.,0)
    hl=duel(h,a,LEFT_ATTACK,RIGHT_DEFENCE)
    hr=duel(h,a,RIGHT_ATTACK,LEFT_DEFENCE)
    hc=duel(h,a,CENTRE_ATTACK,CENTRE_DEFENCE)
    al=duel(a,h,LEFT_ATTACK,RIGHT_DEFENCE)
    ar=duel(a,h,RIGHT_ATTACK,LEFT_DEFENCE)
    ac=duel(a,h,CENTRE_ATTACK,CENTRE_DEFENCE)
    hbest,abest=max(hl[1],hr[1]),max(al[1],ar[1])
    return [(mean(p['rating'] for p in h)-mean(p['rating'] for p in a))/100,
        (min(p['rating'] for p in h)-min(p['rating'] for p in a))/100,
        *[v/100 for v in [hl[0],hr[0],hc[0],al[0],ar[0],ac[0],hbest,abest,hbest-abest]],
        max(0,al[1],ar[1],ac[1])/100,max(0,hl[1],hr[1],hc[1])/100,
        hl[2],hr[2],hc[2],al[2],ar[2],ac[2]]


def context_features(record, core, profile):
    validate_context(record,profile)
    w=record['weather']
    result=[w['temperature_c'],w['precipitation_mm'],w['wind_kph'],w['humidity_pct'],
        w['wind_kph']*core[2],w['precipitation_mm']*core[6]]
    if profile=='full':
        result+=lineup_features(record)
    assert len(result)==len(names(profile))-len(CORE_NAMES)
    return result
