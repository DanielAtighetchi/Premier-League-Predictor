import copy
import csv
import hashlib
import json
import os
import unittest
from pathlib import Path

import numpy as np
import xg_compare as x

ROOT=Path(__file__).resolve().parent
PROJECT=Path(os.environ.get('PLP_TEST_PROJECT',ROOT.parents[1]))
OUT=ROOT.parents[1]/'Results/XG Comparison'

class XGTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=x.load_data(PROJECT,'2014-15','2024-25','2025-26')

    def test_shared_cohort_and_exact_feature_prefix(self):
        games,arrays,y,masks,names,_,markets=self.data
        self.assertEqual(len(games),4560);self.assertEqual(len({g['id'] for g in games}),4560)
        self.assertEqual({k:int(v.sum()) for k,v in masks.items()},{'train':3800,'validation':380,'test':380})
        self.assertEqual({k:v.shape[1] for k,v in arrays.items()},
            {'ratings':8,'main':38,'backup':28,'ratings_xg':32,'main_xg':62,'backup_xg':52})
        self.assertTrue(all('2014-15'<=g['season']<='2025-26' for g in games))
        for base in x.BASE:
            np.testing.assert_equal(arrays[base+'_xg'][:,:arrays[base].shape[1]],arrays[base])
            self.assertEqual(names[base+'_xg'][:len(names[base])],names[base])
        for p,complete in markets.values():
            for split in ('validation','test'):
                self.assertEqual(int((masks[split]&complete).sum()),380)
                np.testing.assert_allclose(p[masks[split]].sum(axis=1),1)

    def test_current_match_xg_not_a_feature_and_zero_is_observed(self):
        game={'id':'fixture','date':'2025-10-01','season':'2025-26','home':'A','away':'B','home_xg':99.,'away_xg':99.}
        window={'data_complete':True,'mean_xg_for':0.,'mean_xg_against':0.,'games_with_xg':3}
        index={('fixture',team):{'season':game['season'],'date':game['date'],'opponent':other,
            **{f'last{n}':copy.deepcopy(window) for n in (3,5,10)}} for team,other in [('A','B'),('B','A')]}
        before,names=x.xg_features(game,index)
        np.testing.assert_equal(before,x.xg_features({**game,'home_xg':0.,'away_xg':50.},index)[0])
        self.assertEqual(before[:4],[0.,0.,1.,0.])
        for r in index.values():
            for n in (3,5,10):r[f'last{n}']={k:None for k in window}
        missing,_=x.xg_features(game,index);self.assertTrue(np.isnan(missing[0]));self.assertEqual(missing[3],1.)

    def test_imputation_uses_only_training_rows(self):
        _,arrays,_,masks,_,_,_=self.data
        for key,raw in arrays.items():
            original=x.core.fit_imputer(raw,masks['train'])[0]
            changed=raw.copy();changed[~masks['train']]=1e9
            np.testing.assert_equal(x.core.fit_imputer(changed,masks['train'])[0],original)
            self.assertTrue(np.isfinite(x.core.impute(raw,original)).all())

    def test_bootstrap_sign_and_no_change_boundary(self):
        p=np.tile([.6,.2,.2],(8,1));y=np.zeros(8,dtype=int);days=['2025-08-01','2025-08-02','2025-08-08','2025-08-09','2025-08-15','2025-08-16','2025-08-22','2025-08-23']
        same=x.paired_interval(p,p,y,days,200)
        self.assertEqual(same['test_log_loss_improvement'],0.)
        self.assertEqual(same['approximate_week_cluster_95_interval'],[0.,0.])
        better=x.paired_interval(p,np.tile([.8,.1,.1],(8,1)),y,days,200)
        self.assertGreater(better['test_log_loss_improvement'],0)
        self.assertGreater(better['approximate_week_cluster_95_interval'][0],0)

    def test_saved_predictions_reproduce_all_scores(self):
        report=x.core.read(OUT/'evaluation.json')
        self.assertEqual(len(report['models']),12)
        best=min(report['models'],key=lambda k:report['models'][k]['validation']['log_loss'])
        self.assertEqual(best,report['selected_using_validation_only'])
        with (OUT/'test_predictions.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),380);self.assertEqual(len({r['fixture_id'] for r in rows}),380)
        labels={label:i for i,label in enumerate(x.learner.OUTCOMES)}
        y=np.array([labels[r['actual']] for r in rows])
        for label in list(report['models'])+['frequency']+list(x.MARKETS):
            p=np.array([[float(r[label+'_'+s]) for s in ('home_win','draw','away_win')] for r in rows])
            actual=x.score(p,y)
            expected=report['models'][label]['test'] if label in report['models'] else report['frequency_baseline']['test'] if label=='frequency' else report['market_benchmarks'][label]['test']
            self.assertAlmostEqual(actual['log_loss'],expected['log_loss']);self.assertEqual(actual['accuracy'],expected['accuracy'])
            self.assertEqual(actual['predicted_outcome_counts'],expected['predicted_outcome_counts'])
        for base in x.BASE:
            for kind in ('logistic','neural'):
                label=base+'_xg_'+kind
                difference=report['models'][base+'_'+kind]['test']['log_loss']-report['models'][label]['test']['log_loss']
                self.assertAlmostEqual(difference,report['paired_xg_test_comparisons'][label]['test_log_loss_improvement'])

    def test_models_can_reproduce_saved_predictions_without_refitting(self):
        _,arrays,_,masks,names,_,_=self.data
        bundle=x.core.read(OUT/'evaluation_models.json')
        with (OUT/'test_predictions.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
        for variant in x.VARIANTS:
            means=np.array(bundle['training_only_imputation_means'][variant]);features=x.core.impute(arrays[variant],means)[masks['test']]
            for kind in ('logistic','neural'):
                label=variant+'_'+kind
                actual=x.learner.probabilities(bundle['models'][label],features)
                saved=np.array([[float(r[label+'_'+s]) for s in ('home_win','draw','away_win')] for r in rows])
                np.testing.assert_allclose(actual,saved,rtol=0,atol=1e-12)

    def test_input_and_code_manifests_match(self):
        r=x.core.read(OUT/'evaluation.json')
        for name,digest in r['data_manifest_sha256'].items():self.assertEqual(hashlib.sha256((PROJECT/name).read_bytes()).hexdigest(),digest)
        for name,digest in r['code_manifest_sha256'].items():self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),digest)

if __name__=='__main__':unittest.main()
