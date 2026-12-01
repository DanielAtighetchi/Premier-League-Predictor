"""Reconstruct league tables before each fixture's London calendar date.

Offline, standard-library only. Regenerates CSV/JSON from frozen Sources.
It does not fetch new results, rebuild the Excel view or change model weights.
"""
import argparse
import csv
import itertools
import json
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

STATS = ['played', 'wins', 'draws', 'losses', 'goals_for', 'goals_against', 'earned_points']

def rank_table(state, season, cutoff, adjustments, withheld=False):
    """Adjustments announced on cutoff day are excluded from a day-start table."""
    deltas = Counter()
    for event in adjustments:
        if event['season'] == season and event['announced_date'] < cutoff:
            deltas[event['team']] += event['points_delta']
    rows = [dict(team=team, **stats, points_adjustment=deltas[team],
                 points=stats['earned_points'] + deltas[team],
                 goal_difference=stats['goals_for'] - stats['goals_against'])
            for team, stats in state.items()]
    def key(r):
        return (-r['points'], -r['goal_difference'], -r['goals_for'])
    rows.sort(key=lambda r: (*key(r), r['team'].casefold()))
    sizes = Counter(key(r) for r in rows)
    ranks = {}
    for i, row in enumerate(rows, 1):
        ranks.setdefault(key(row), i)
        row['position'] = None if withheld else ranks[key(row)]
        row['display_position'] = None if withheld else i
        row['tied_teams'] = sizes[key(row)]
    return rows

def apply_result(state, game):
    for side, opp in [('home','away'), ('away','home')]:
        stats = state[game[side]]
        gf, ga = game[side + '_goals'], game[opp + '_goals']
        stats['played'] += 1
        stats['goals_for'] += gf
        stats['goals_against'] += ga
        stats['wins'] += gf > ga
        stats['draws'] += gf == ga
        stats['losses'] += gf < ga
        stats['earned_points'] += 3 if gf > ga else 1 if gf == ga else 0

def reconstruct(source, adjustments):
    fixtures, snapshots, coverage, final_tables = [], [], [], []
    by_season = defaultdict(list)
    for game in source['matches']:
        by_season[game['season']].append(game)
    for season in sorted(by_season):
        games = sorted(by_season[season], key=lambda g: (g['date'],g['home'],g['away']))
        teams = source['rosters'][season]
        if len(teams) != 20 or len(set(teams)) != 20:
            raise ValueError('Expected 20 distinct clubs: ' + season)
        keys = {(g['home'],g['away']) for g in games}
        if len(keys) != len(games) or any(g['home'] == g['away'] for g in games):
            raise ValueError('Duplicate or invalid fixture: ' + season)
        # Actual opening period, not all fixtures still labelled R1 after postponement.
        opening_end = min(g['date'] for g in games if g['matchweek'] == 2)
        state = {t: dict.fromkeys(STATS, 0) for t in teams}
        prior_ids, prior_dates, season_rows = [], [], []
        for day, day_games in itertools.groupby(games, key=lambda g: g['date']):
            batch = list(day_games)
            opening_period = day < opening_end
            table = rank_table(state, season, day, adjustments)
            table_by_team = {r['team']: r for r in table}
            snapshot_id = season + '_' + day
            snapshots.append(dict(snapshot_id=snapshot_id, season=season,
                                  cutoff_date=day, cutoff_timezone='Europe/London',
                                  opening_period=opening_period, prior_match_count=len(prior_ids),
                                  last_included_result_date=max(prior_dates, default=None),
                                  prior_fixture_ids=list(prior_ids), table=table))
            for game in batch:
                opening = game['matchweek'] == 1 and opening_period
                row = dict(fixture_id=game['id'], season=season, date=day,
                           matchweek=game['matchweek'], home=game['home'], away=game['away'],
                           snapshot_id=snapshot_id, cutoff_date=day,
                           opening_matchweek=opening, position_status='opening_matchweek_blank' if opening else 'available',
                           postponed_round1=game['matchweek'] == 1 and not opening,
                           prior_league_matches=len(prior_ids),
                           last_included_result_date=max(prior_dates, default=None),
                           source_url=game['source_url'], round_source_url=game['round_source_url'])
                for side in ['home','away']:
                    row.update({side + '_' + k: v for k,v in table_by_team[game[side]].items() if k != 'team'})
                    if opening:
                        row[side + '_position'] = None
                        row[side + '_display_position'] = None
                row['position_advantage_home'] = (row['away_position'] - row['home_position']) if not opening else None
                fixtures.append(row)
                season_rows.append(row)
            # All features for the entire calendar day are fixed before any result is added.
            for game in batch:
                apply_result(state, game)
                prior_ids.append(game['id'])
                prior_dates.append(day)
        final_cutoff = (date.fromisoformat(games[-1]['date']) + timedelta(days=1)).isoformat()
        final_tables.append(dict(season=season, cutoff_date=final_cutoff,
                                 table=rank_table(state, season, final_cutoff, adjustments)))
        coverage.append(dict(season=season, matches=len(games), clubs=len(teams),
                             positions_available=sum(not r['opening_matchweek'] for r in season_rows),
                             opening_blank=sum(r['opening_matchweek'] for r in season_rows),
                             first_match_date=games[0]['date'], last_match_date=games[-1]['date'],
                             first_matchweek2_date=opening_end,
                             delayed_round1=sum(r['postponed_round1'] for r in season_rows),
                             complete_season=len(games)==380))
    metadata = dict(as_of=source['as_of'], first_season=min(by_season), last_season=max(by_season),
                    matches=len(fixtures), seasons=len(by_season), snapshots=len(snapshots),
                    positions_available=sum(not r['opening_matchweek'] for r in fixtures),
                    opening_blank=sum(r['opening_matchweek'] for r in fixtures),
                    latest_result_date=max(g['date'] for g in source['matches']),
                    time_policy='Start of actual match date in Europe/London. Strictly earlier calendar dates only. No two-day lag.',
                    opening_policy='Positions blank for round-1 fixtures played before matchweek 2 starts. Delayed round-1 fixtures use their actual date table. Early fixtures from later rounds retain positions.',
                    ranking_policy='Points, goal difference, goals scored. Exact ties share competition rank. Unique alphabetical display position is a separate field.',
                    points_adjustment_policy='Dated announcements apply from the next calendar date. No retroactive use of appeal outcomes.',
                    provenance='Reconstructed from frozen completed-match results; not archived published standings.',
                    model_status='Separate input dataset. Existing models and historical test results do not yet use this parameter.')
    return dict(metadata=metadata, matches=fixtures, snapshots=snapshots,
                coverage=coverage, final_tables=final_tables, points_adjustments=adjustments)

def write_csv(path, rows, columns=None):
    columns = columns or list(rows[0])
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows({k: r[k] for k in columns} for r in rows)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-folder', type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    folder = args.data_folder
    source = json.loads((folder / 'Sources/normalized_matches.json').read_text())
    adjustments = json.loads((folder / 'Sources/points_adjustments.json').read_text())
    result = reconstruct(source, adjustments)
    (folder / 'premier_league_positions.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    columns = ['date','season','matchweek','home','away','home_position','away_position','position_advantage_home',
               'home_points','away_points','home_played','away_played','home_goal_difference','away_goal_difference',
               'home_goals_for','away_goals_for','home_points_adjustment','away_points_adjustment',
               'home_tied_teams','away_tied_teams','home_display_position','away_display_position',
               'position_status','postponed_round1','cutoff_date','snapshot_id','prior_league_matches',
               'last_included_result_date','fixture_id','source_url','round_source_url']
    write_csv(folder / 'premier_league_positions.csv', sorted(result['matches'], key=lambda r: (r['date'],r['home']), reverse=True), columns)
    write_csv(folder / 'season_coverage.csv', result['coverage'])
    snapshot_rows = [dict(snapshot_id=s['snapshot_id'],season=s['season'],cutoff_date=s['cutoff_date'],
                          opening_period=s['opening_period'], **r)
                     for s in result['snapshots'] for r in s['table']]
    write_csv(folder / 'Sources/standings_snapshots.csv', snapshot_rows)
    print(json.dumps(result['metadata'], indent=2))

if __name__ == '__main__':
    main()
