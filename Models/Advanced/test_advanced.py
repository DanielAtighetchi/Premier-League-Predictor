"""Offline safety and feature checks. All fixtures created here are synthetic."""
import contextlib
import copy
import io
import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import advanced
import features as f
import learning


def fixture(day='2025-08-01', home='Synthetic A', away='Synthetic B'):
    return {'date':day,'home':home,'away':away,'season':day[:4]+'-'+str(int(day[:4])+1)[-2:],'goals':[2,0]}


def context(game):
    roles=['GK','LB','LCB','RCB','RB','DM','LCM','RCM','LW','ST','RW']
    result={k:game[k] for k in ('date','home','away')}
    result.update(source='Synthetic test only',rating_system='Synthetic 0–100 test scale',
        kickoff_utc=game['date']+'T15:00:00Z',cutoff_utc=game['date']+'T14:45:00Z')
    result['weather']={'kind':'forecast','source':'Synthetic test forecast',
        'available_at':game['date']+'T10:00:00Z','valid_at':game['date']+'T15:00:00Z',
        'temperature_c':12,'precipitation_mm':0.3,'wind_kph':14,'humidity_pct':70}
    for side in ('home','away'):
        result[side+'_lineup']={'confirmed':True,'available_at':game['date']+'T14:00:00Z',
            'players':[{'player_id':game[side]+' '+str(i),'name':'Synthetic '+role,'role':role,'rating':70,
                'rating_available_at':game['date']+'T09:00:00Z','rating_basis':'prior_matches',
                'rating_source':'Synthetic test'} for i,role in enumerate(roles)]}
    return result


class FeaturesTests(unittest.TestCase):
    def test_same_day_and_future_results_do_not_change_inputs(self):
        matches=[fixture(),fixture(home='Synthetic C',away='Synthetic D'),fixture('2025-08-08')]
        a,_=advanced.examples(matches,{},[],'core')
        changed=copy.deepcopy(matches)
        changed[0]['goals']=[0,8]
        b,_=advanced.examples(changed,{},[],'core')
        self.assertEqual(a[0]['x'],b[0]['x'])
        self.assertEqual(a[1]['x'],b[1]['x'])
        self.assertNotEqual(a[2]['x'],b[2]['x'])
        self.assertEqual(len(a[0]['x']),len(f.CORE_NAMES))

    def test_recent_five_receive_more_weight_than_older_five(self):
        strong_recent=[{'points':0}]*5+[{'points':3}]*5
        strong_old=[{'points':3}]*5+[{'points':0}]*5
        self.assertGreater(f.blended(strong_recent,'points',1.35),f.blended(strong_old,'points',1.35))
        self.assertAlmostEqual(f.blended(strong_recent,'points',1.35),
            .75*(15+2*1.35)/7+.25*(2*1.35)/7)

    def test_head_to_head_orientation_and_cap(self):
        state=f.new_state()
        for i in range(7):
            f.update_day([fixture((date(2025,1,1)+timedelta(days=i*7)).isoformat())],state)
        g=fixture('2025-04-01')
        forward=dict(zip(f.CORE_NAMES,f.core_features(g,state,[])))
        reverse=fixture('2025-04-01',home=g['away'],away=g['home'])
        backward=dict(zip(f.CORE_NAMES,f.core_features(reverse,state,[])))
        self.assertEqual(forward['h2h_count'],5)
        self.assertAlmostEqual(forward['h2h_goal_difference'],-backward['h2h_goal_difference'])
        self.assertGreater(forward['h2h_home_points'],backward['h2h_home_points'])

    def test_rest_and_extra_competitions_without_future_games(self):
        state=f.new_state()
        f.update_day([fixture('2025-08-01')],state)
        game=fixture('2025-08-08')
        extra=[{'team':game['home'],'date':'2025-08-06'},
               {'team':game['home'],'date':'2025-08-09'}]
        row=dict(zip(f.CORE_NAMES,f.core_features(game,state,extra)))
        self.assertEqual(row['home_rest_days'],2)
        self.assertEqual(row['away_rest_days'],7)
        self.assertEqual(row['home_games_7d'],2)
        self.assertEqual(row['away_games_7d'],1)

    def test_season_shrink(self):
        state=f.new_state()
        state['teams']['Synthetic A']={'elo':1700.,'history':[]}
        f.start_season(state,'2024-25')
        f.start_season(state,'2025-26')
        self.assertEqual(state['teams']['Synthetic A']['elo'],1650)

    def test_positional_matchup_is_on_correct_side(self):
        c=context(fixture())
        f.validate_context(c)
        before=dict(zip(f.LINEUP_NAMES,f.lineup_features(c)))
        next(p for p in c['home_lineup']['players'] if p['role']=='LW')['rating']=90
        next(p for p in c['away_lineup']['players'] if p['role']=='RB')['rating']=40
        after=dict(zip(f.LINEUP_NAMES,f.lineup_features(c)))
        self.assertGreater(after['home_left_attack_vs_away_right_defence'],before['home_left_attack_vs_away_right_defence'])
        self.assertEqual(after['home_right_attack_vs_away_left_defence'],before['home_right_attack_vs_away_left_defence'])
        self.assertAlmostEqual(after['home_best_wide_mismatch'],.5)
        self.assertEqual(after['home_left_duel_present'],1)
        core=f.core_features(fixture(),f.new_state(),[])
        self.assertEqual(len(core+f.context_features(c,core,'full')),len(f.names('full')))

    def test_context_leakage_and_incomplete_inputs_rejected(self):
        original=context(fixture())
        mutations=[lambda c:c['home_lineup'].update(available_at='2025-08-01T15:01:00Z'),
            lambda c:c['home_lineup']['players'][0].update(rating_available_at='2025-08-01T16:00:00Z'),
            lambda c:c['weather'].update(available_at='2025-08-01T15:01:00Z'),
            lambda c:c['weather'].update(kind='observed'),
            lambda c:c['weather'].update(temperature_c=float('nan')),
            lambda c:c['home_lineup']['players'].pop(),
            lambda c:c['home_lineup']['players'][0].update(rating_basis='this_match'),
            lambda c:c['home_lineup']['players'][0].update(rating_available_at='2025-08-01T09:00:00'),
            lambda c:c['home_lineup']['players'][0].update(rating_available_at=None),
            lambda c:c['away_lineup']['players'][0].update(player_id=c['home_lineup']['players'][0]['player_id'])]
        for mutation in mutations:
            modified=copy.deepcopy(original)
            mutation(modified)
            with self.assertRaises(ValueError):f.validate_context(modified)

    def test_missing_full_context_stays_missing(self):
        rows,_=advanced.examples([fixture()],{},[],'full')
        self.assertIsNone(rows[0]['x'])

    def test_full_training_end_to_end_with_synthetic_data(self):
        rng=np.random.default_rng(8)
        matches=[]
        for year in range(2022,2026):
            teams=[f'Synthetic {i:02}' for i in range(20)]
            rounds=[]
            for _ in range(19):
                rounds.append(list(zip(teams[:10],reversed(teams[10:]))))
                teams=[teams[0],teams[-1],*teams[1:-1]]
            rounds += [[(a,h) for h,a in games] for games in rounds.copy()]
            for week,games in enumerate(rounds):
                day=date(year,8,1)+timedelta(days=7*week)
                for h,a in games:
                    g=fixture(day.isoformat(),h,a)
                    g['season']=learning.season_name(year)
                    g['goals']=[int(v) for v in rng.poisson([1.5,1.1])]
                    matches.append(g)
        matches.sort(key=lambda m:(m['date'],m['home']))
        contexts={f.match_key(g):context(g) for g in matches}
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(learning,'load_matches',return_value=matches), \
             patch.object(advanced,'load_contexts',return_value=contexts), \
             patch.object(advanced,'load_workload',return_value=[]), \
             patch.object(advanced,'RESULTS',Path(temp)), \
             contextlib.redirect_stdout(io.StringIO()):
            report=advanced.train(date(2026,7,1),'full',epochs=2)
            self.assertEqual(report['counts']['train']['eligible'],760)
            self.assertEqual(report['counts']['test']['eligible'],380)
            best=min(('advanced_logistic','advanced_neural'),key=lambda k:report['models'][k]['validation']['log_loss'])
            self.assertEqual(report['selected_using_validation_only'],best)
            bundle=json.loads((Path(temp)/'full/model.json').read_text())
            self.assertEqual(len(bundle['features']),len(f.names('full')))
            c=context(fixture('2026-07-02','Synthetic 00','Synthetic 01'))
            path=Path(temp)/'fixture.json'
            path.write_text(json.dumps(c))
            p=advanced.predict('full',None,None,None,path)
            self.assertTrue(np.all(p>0))
            self.assertAlmostEqual(sum(p),1.)
            with self.assertRaises(ValueError):advanced.predict('full',None,None,None,None)


if __name__=='__main__':unittest.main()
