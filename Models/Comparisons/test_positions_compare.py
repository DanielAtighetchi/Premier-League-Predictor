import copy
import csv
import json
import os
import unittest
from pathlib import Path
import numpy as np
import positions_compare as p

PROJECT=Path(os.environ.get('PLP_TEST_PROJECT',Path(__file__).resolve().parents[2]))
RESULTS=Path(os.environ.get('PLP_POSITION_RESULTS',PROJECT/'Results/League Position Comparison'))

class PositionComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.games,cls.arrays,cls.y,cls.masks,cls.names,_=p.load_data(PROJECT)

    def test_exact_features_and_season_splits(self):
        self.assertEqual({k:int(v.sum()) for k,v in self.masks.items()},dict(train=7600,validation=380,test=380))
        self.assertEqual({k:x.shape for k,x in self.arrays.items()},
            {'ratings':(8360,8),'ratings_positions':(8360,11),'main':(8360,38),'main_positions':(8360,41)})
        self.assertEqual(max(g['season'] for g in self.games),'2025-26')
        for variant in ('ratings','main'):
            base=self.arrays[variant];added=self.arrays[variant+'_positions']
            np.testing.assert_equal(added[:,:base.shape[1]],base)
            self.assertEqual(self.names[variant+'_positions'][-3:],p.POSITION_NAMES)
        extra=self.arrays['ratings_positions'][:,-3:]
        self.assertEqual(set(extra[:,-1]),{0.,1.})
        missing=extra[:,-1]==1
        self.assertTrue(np.isnan(extra[missing,:2]).all())
        self.assertTrue(np.isfinite(extra[~missing,:2]).all())
        self.assertEqual({k:int(missing[v].sum()) for k,v in self.masks.items()},dict(train=197,validation=10,test=10))

    def test_invalid_ranks_and_future_or_mismatched_cutoffs_rejected(self):
        game=dict(id='test',season='2025-26',date='2025-10-01',home='A',away='B',home_goals=1,away_goals=0)
        row=dict(fixture_id='test',season=game['season'],date=game['date'],home='A',away='B',cutoff_date=game['date'],
                 last_included_result_date='2025-09-30',home_position=3,away_position=18,position_status='available')
        self.assertEqual(p.position_features(game,row),[3.,18.,0.])
        self.assertEqual(p.position_features({**game,'home_goals':99,'away_goals':88},row),[3.,18.,0.])
        for update in [dict(home_position=0),dict(away_position=21),dict(home_position=None),dict(home_position=True),
                       dict(home_position=3.5),dict(last_included_result_date=game['date']),
                       dict(last_included_result_date='2025-10-02'),dict(cutoff_date='2025-10-02'),dict(home='C')]:
            with self.assertRaises(ValueError):p.position_features(game,{**row,**update})
        blank={**row,'home_position':None,'away_position':None,'position_status':'opening_matchweek_blank'}
        values=p.position_features(game,blank)
        self.assertTrue(np.isnan(values[:2]).all());self.assertEqual(values[2],1.)
        with self.assertRaises(ValueError):p.position_features(game,{**blank,'home_position':1})

    def test_training_only_rank_imputation(self):
        raw=self.arrays['ratings_positions'];means,_=p.core.fit_imputer(raw,self.masks['train'])
        altered=copy.deepcopy(raw);altered[~self.masks['train']]=1e9
        changed,_=p.core.fit_imputer(altered,self.masks['train'])
        np.testing.assert_equal(means,changed)
        clean=p.core.impute(raw,means)
        self.assertTrue(np.isfinite(clean).all())
        missing=raw[:,-1]==1
        np.testing.assert_allclose(clean[missing,-3:-1],np.tile(means[-3:-1],(int(missing.sum()),1)))
        np.testing.assert_equal(clean[:,-1],raw[:,-1])

    def test_saved_probabilities_metrics_and_model_replay(self):
        report=p.core.read(RESULTS/'evaluation.json');bundle=p.core.read(RESULTS/'evaluation_models.json')
        with (RESULTS/'test_predictions.csv').open(encoding='utf-8-sig',newline='') as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),380);self.assertEqual(len({r['fixture_id'] for r in rows}),380)
        self.assertEqual([r['fixture_id'] for r in rows],[g['id'] for g,m in zip(self.games,self.masks['test']) if m])
        y=np.array([p.learner.OUTCOMES.index(r['actual']) for r in rows])
        np.testing.assert_equal(y,self.y[self.masks['test']])
        self.assertEqual(len(report['models']),8)
        self.assertEqual(report['selected_using_validation_only'],min(report['models'],key=lambda k:report['models'][k]['validation']['log_loss']))
        for key,stats in report['models'].items():
            probs=np.array([[float(r[key+'_'+o]) for o in ('home_win','draw','away_win')] for r in rows])
            score=p.score(probs,y)
            self.assertEqual(score,stats['test'])
            variant=stats['variant'];x=p.core.impute(self.arrays[variant],np.array(bundle['training_only_imputation_means'][variant]))
            replay=p.learner.probabilities(bundle['models'][key],x[self.masks['test']])
            np.testing.assert_allclose(replay,probs,atol=1e-13,rtol=0)

    def test_control_models_reproduce_previous_results(self):
        previous=p.core.read(PROJECT/'Results/Comparisons/evaluation.json')
        current=p.core.read(RESULTS/'evaluation.json')
        for variant in ('ratings','main'):
            for kind in ('logistic','neural'):
                key=variant+'_'+kind
                for split in ('validation','test'):
                    for metric in ('log_loss','accuracy','brier_multiclass'):
                        self.assertAlmostEqual(previous['models'][key][split][metric],current['models'][key][split][metric],places=12)

    def test_paired_intervals_and_zero_difference(self):
        probs=np.array([[.6,.2,.2],[.2,.5,.3],[.1,.2,.7]])
        result=p.paired_interval(probs,probs,np.array([0,1,2]),['2025-08-01','2025-08-02','2025-08-10'])
        self.assertEqual(result['test_log_loss_improvement'],0.)
        self.assertEqual(result['approximate_week_cluster_95_interval'],[0.,0.])
        report=p.core.read(RESULTS/'evaluation.json')
        for key,stats in report['paired_position_test_comparisons'].items():
            base=key.replace('_positions','')
            expected=report['models'][base]['test']['log_loss']-report['models'][key]['test']['log_loss']
            self.assertAlmostEqual(stats['test_log_loss_improvement'],expected,places=12)

if __name__=='__main__':unittest.main()
