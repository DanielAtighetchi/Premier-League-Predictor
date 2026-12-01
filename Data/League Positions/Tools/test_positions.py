"""Check time cutoffs, official sanctions, ties and dataset reconciliation."""
import copy
import json
import unittest
from pathlib import Path
from build_positions import reconstruct, rank_table, STATS

FOLDER = Path(__file__).resolve().parent.parent
SOURCE = json.loads((FOLDER / 'Sources/normalized_matches.json').read_text())
ADJUSTMENTS = json.loads((FOLDER / 'Sources/points_adjustments.json').read_text())
DATA = json.loads((FOLDER / 'premier_league_positions.json').read_text())

class PositionsTests(unittest.TestCase):
    def test_coverage_unique_ids_and_model_join(self):
        self.assertEqual(len(DATA['matches']), 8460)
        self.assertEqual(len(DATA['coverage']), 23)
        self.assertEqual(sum(c['complete_season'] for c in DATA['coverage']), 22)
        self.assertEqual({r['fixture_id'] for r in DATA['matches']}, {g['id'] for g in SOURCE['matches']})
        self.assertEqual(len({r['fixture_id'] for r in DATA['matches']}), 8460)
        self.assertTrue(all(c['clubs'] == 20 for c in DATA['coverage']))

    def test_every_snapshot_uses_exactly_prior_dates(self):
        by_season = {s: [g for g in SOURCE['matches'] if g['season'] == s] for s in SOURCE['rosters']}
        for s in DATA['snapshots']:
            expected = {g['id'] for g in by_season[s['season']] if g['date'] < s['cutoff_date']}
            self.assertEqual(set(s['prior_fixture_ids']), expected)
            self.assertEqual(s['prior_match_count'], len(expected))
            self.assertEqual(sum(r['played'] for r in s['table']), 2 * len(expected))
            self.assertEqual(sum(r['goal_difference'] for r in s['table']), 0)
            self.assertEqual(sum(r['goals_for'] for r in s['table']), sum(r['goals_against'] for r in s['table']))

    def test_independent_table_totals(self):
        # Derive totals directly from individual fixture records, independent of the rolling updater.
        by_id = {g['id']: g for g in SOURCE['matches']}
        for snapshot in DATA['snapshots'][::11]:
            games = [by_id[i] for i in snapshot['prior_fixture_ids']]
            for row in snapshot['table']:
                team = row['team']
                scores = [(g['home_goals'],g['away_goals']) if team == g['home'] else
                          (g['away_goals'],g['home_goals']) for g in games if team in [g['home'],g['away']]]
                self.assertEqual(row['played'], len(scores))
                self.assertEqual(row['goals_for'], sum(a for a,b in scores))
                self.assertEqual(row['goals_against'], sum(b for a,b in scores))
                self.assertEqual(row['earned_points'], sum(3 if a>b else int(a==b) for a,b in scores))

    def test_opening_week_and_postponed_fixtures(self):
        coverage = {c['season']: c for c in DATA['coverage']}
        blanks = 0
        for row in DATA['matches']:
            excluded = row['matchweek'] == 1 and row['date'] < coverage[row['season']]['first_matchweek2_date']
            self.assertEqual(row['home_position'] is None, excluded)
            self.assertEqual(row['away_position'] is None, excluded)
            if excluded:
                blanks += 1
                self.assertIsNone(row['position_advantage_home'])
            else:
                self.assertTrue(1 <= row['home_position'] <= 20)
                self.assertTrue(1 <= row['away_position'] <= 20)
        self.assertEqual(blanks, 227)
        delayed = [r for r in DATA['matches'] if r['postponed_round1']]
        self.assertEqual(len(delayed), 3)
        self.assertTrue(all(r['home_position'] is not None for r in delayed))
        early = next(r for r in DATA['matches'] if r['date']=='2012-08-22' and r['home']=='Chelsea')
        self.assertIsNotNone(early['home_position'])

    def test_same_day_snapshot_and_no_current_result_leak(self):
        original = copy.deepcopy(SOURCE)
        target = next(g for g in original['matches'] if g['date']=='2025-10-04')
        target['home_goals'] = 18
        target['away_goals'] = 0
        rebuilt = reconstruct(original, ADJUSTMENTS)
        before = {r['fixture_id']: r for r in DATA['matches']}
        for row in rebuilt['matches']:
            if row['date'] <= target['date']:
                self.assertEqual(row, before[row['fixture_id']])
        self.assertTrue(any(r != before[r['fixture_id']] for r in rebuilt['matches'] if r['date'] > target['date']))
        for season in SOURCE['rosters']:
            first = next(s for s in DATA['snapshots'] if s['season'] == season)
            self.assertEqual(first['prior_match_count'], 0)
            self.assertTrue(all(r['points'] == r['played'] == 0 for r in first['table']))

    def test_points_deductions_and_appeal_as_of(self):
        state = {t: dict.fromkeys(STATS,0) for t in ['Everton','Nottingham Forest']}
        expected = [('2023-11-17',0,0),('2023-11-18',-10,0),('2024-02-26',-10,0),
                    ('2024-02-27',-6,0),('2024-03-18',-6,0),('2024-03-19',-6,-4),
                    ('2024-04-08',-6,-4),('2024-04-09',-8,-4)]
        for day, everton, forest in expected:
            table = {r['team']:r for r in rank_table(state,'2023-24',day,ADJUSTMENTS)}
            self.assertEqual(table['Everton']['points_adjustment'], everton)
            self.assertEqual(table['Nottingham Forest']['points_adjustment'], forest)
        p = {'Portsmouth':dict.fromkeys(STATS,0)}
        self.assertEqual(rank_table(p,'2009-10','2010-03-17',ADJUSTMENTS)[0]['points'],0)
        self.assertEqual(rank_table(p,'2009-10','2010-03-18',ADJUSTMENTS)[0]['points'],-9)

    def test_ranking_and_true_ties(self):
        state = {t:dict.fromkeys(STATS,0) for t in ['Alpha','Beta','Gamma','Delta']}
        for t in state:
            state[t].update(earned_points=10, goals_for=5, goals_against=3)
        state['Gamma']['goals_for'] = 6
        state['Gamma']['goals_against'] = 4
        state['Delta']['goals_against'] = 1
        table = {r['team']:r for r in rank_table(state,'2025-26','2025-10-01',[])}
        self.assertEqual([table[t]['position'] for t in ['Delta','Gamma','Alpha','Beta']], [1,2,3,3])
        self.assertEqual(table['Beta']['display_position'],4)
        self.assertEqual(table['Alpha']['tied_teams'],2)
        s = next(s for s in DATA['snapshots'] if s['season']=='2021-22' and s['cutoff_date']=='2021-09-25')
        rows = {r['team']:r for r in s['table']}
        for team in ['Chelsea','Liverpool']:
            self.assertEqual((rows[team]['position'],rows[team]['points'],rows[team]['goal_difference'],rows[team]['goals_for']), (1,13,11,12))

    def test_final_totals_against_published_season_controls(self):
        tables = {s['season']:{r['team']:r for r in s['table']} for s in DATA['final_tables']}
        self.assertEqual((tables['2009-10']['Portsmouth']['points'],tables['2009-10']['Portsmouth']['position']), (19,20))
        self.assertEqual((tables['2023-24']['Everton']['points'],tables['2023-24']['Everton']['position']), (40,15))
        self.assertEqual((tables['2023-24']['Nottingham Forest']['points'],tables['2023-24']['Nottingham Forest']['position']), (32,17))
        for coverage in DATA['coverage']:
            if coverage['complete_season']:
                self.assertTrue(all(r['played'] == 38 for r in tables[coverage['season']].values()))

if __name__ == '__main__':
    unittest.main()
