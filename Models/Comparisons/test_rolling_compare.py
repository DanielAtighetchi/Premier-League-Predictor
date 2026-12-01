import csv
import hashlib
import json
import os
import unittest
from pathlib import Path
import numpy as np
import rolling_compare as r

PROJECT=Path(os.environ.get('PLP_TEST_PROJECT',Path(__file__).resolve().parents[2]))
OUT=Path(os.environ.get('PLP_ROLLING_RESULTS',PROJECT/'Results/Rolling Season Comparison'))

class RollingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.games,cls.arrays,cls.y,cls.names,_=r.all_arrays(PROJECT,'2025-26')
        cls.report=r.core.read(OUT/'evaluation.json')
        with (OUT/'test_predictions.csv').open(encoding='utf-8-sig',newline='') as f:
            cls.rows=list(csv.DictReader(f))

    def test_chronological_nonoverlapping_complete_tests(self):
        self.assertEqual(len(self.report['folds']),8)
        self.assertEqual(len(self.rows),3040)
        self.assertEqual(len({x['fixture_id'] for x in self.rows}),3040)
        self.assertTrue(all(g['season']<'2026-27' for g in self.games))
        counts=[]
        for fold in self.report['folds']:
            validation,masks=r.fold_masks(self.games,fold['test_season'])
            self.assertEqual(fold['validation_season'],validation)
            self.assertTrue(fold['training_last_season']<validation<fold['test_season'])
            self.assertEqual(int(masks['validation'].sum()),380)
            self.assertEqual(int(masks['test'].sum()),380)
            self.assertFalse((masks['train'] & masks['validation']).any())
            self.assertFalse((masks['train'] & masks['test']).any())
            self.assertEqual(sum(row['test_season']==fold['test_season'] for row in self.rows),380)
            counts.append(int(masks['train'].sum()))
        self.assertEqual(counts,list(range(4940,7601,380)))

    def test_no_fifa_controls_have_no_rating_columns(self):
        self.assertEqual(self.arrays['form_only'].shape,(8360,30))
        self.assertEqual(self.arrays['form_positions'].shape,(8360,33))
        np.testing.assert_equal(self.arrays['form_only'],self.arrays['main'][:,8:])
        np.testing.assert_equal(self.arrays['form_positions'],self.arrays['main_positions'][:,8:])
        rating_names=set(self.names['ratings'])
        self.assertFalse(rating_names.intersection(self.names['form_only']))
        self.assertFalse(rating_names.intersection(self.names['form_positions']))

    def test_fold_imputation_and_standardization_use_training_only(self):
        for fold in self.report['folds']:
            _,masks=r.fold_masks(self.games,fold['test_season'])
            bundle=r.core.read(OUT/'folds'/fold['test_season']/'evaluation_models.json')
            for variant,raw in self.arrays.items():
                means,_=r.core.fit_imputer(raw,masks['train'])
                np.testing.assert_allclose(means,bundle['training_only_imputation_means'][variant],rtol=0,atol=1e-13)
                changed=raw.copy();changed[~masks['train']]=1e9
                np.testing.assert_equal(means,r.core.fit_imputer(changed,masks['train'])[0])
                x=r.core.impute(raw,means)[masks['train']]
                expected_mean=x.mean(axis=0);scale=x.std(axis=0);scale[scale<1e-8]=1
                for kind in r.KINDS:
                    model=bundle['models'][variant+'_'+kind]
                    np.testing.assert_allclose(model['mean'],expected_mean,rtol=0,atol=1e-13)
                    np.testing.assert_allclose(model['scale'],scale,rtol=0,atol=1e-13)

    def test_selection_and_saved_model_predictions_for_every_fold(self):
        for fold in self.report['folds']:
            selected=fold['selected_using_validation_only']
            for policy,candidates in [('selected_original',r.ORIGINAL),('selected_no_fifa',r.NO_FIFA)]:
                self.assertEqual(selected[policy],min(candidates,key=lambda key:fold['models'][key]['validation']['log_loss']))
            _,masks=r.fold_masks(self.games,fold['test_season'])
            bundle=r.core.read(OUT/'folds'/fold['test_season']/'evaluation_models.json')
            rows=[row for row in self.rows if row['test_season']==fold['test_season']]
            self.assertEqual([row['fixture_id'] for row in rows],[g['id'] for g,m in zip(self.games,masks['test']) if m])
            y=np.array([r.learner.OUTCOMES.index(row['actual']) for row in rows])
            np.testing.assert_equal(y,self.y[masks['test']])
            for key,model in bundle['models'].items():
                variant=fold['models'][key]['variant']
                x=r.core.impute(self.arrays[variant],np.asarray(bundle['training_only_imputation_means'][variant]))
                replay=r.learner.probabilities(model,x[masks['test']])
                saved=np.array([[float(row[key+'_'+o]) for o in ('home_win','draw','away_win')] for row in rows])
                np.testing.assert_allclose(replay,saved,rtol=0,atol=1e-13)
                self.assertEqual(r.positions.score(saved,y),fold['models'][key]['test'])
            for policy in r.POLICIES:
                self.assertTrue(all(row[policy]==selected[policy] for row in rows))
                for row in rows:
                    self.assertEqual([row[policy+'_'+o] for o in ('home_win','draw','away_win')],
                                     [row[selected[policy]+'_'+o] for o in ('home_win','draw','away_win')])

    def test_pooled_scores_and_latest_fold_reproduce_previous_test(self):
        y=np.array([r.learner.OUTCOMES.index(row['actual']) for row in self.rows])
        for key in self.report['prediction_keys']:
            p=np.array([[float(row[key+'_'+o]) for o in ('home_win','draw','away_win')] for row in self.rows])
            score=r.positions.score(p,y)
            for metric,value in score.items():self.assertEqual(value,self.report['aggregate'][key][metric])
        previous=r.core.read(PROJECT/'Results/League Position Comparison/evaluation.json')
        latest=self.report['folds'][-1]
        for key in r.ORIGINAL:
            self.assertEqual(latest['models'][key]['validation'],previous['models'][key]['validation'])
            self.assertEqual(latest['models'][key]['test'],previous['models'][key]['test'])
        self.assertEqual(latest['selected_using_validation_only']['selected_original'],previous['selected_using_validation_only'])

    def test_rating_audit_and_provenance(self):
        audit=self.report['rating_availability_audit']
        self.assertEqual(audit['source_records'],460)
        self.assertEqual(audit['records_in_used_seasons'],440)
        self.assertEqual(audit['documented_snapshot_dates'],0)
        self.assertEqual(audit['flagged_prematch_verified'],0)
        self.assertFalse(audit['verified_for_all_historical_matches'])
        digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
        for relative,expected in self.report['data_manifest_sha256'].items():
            self.assertEqual(digest(PROJECT/relative),expected)
        for name,expected in self.report['code_manifest_sha256'].items():
            self.assertEqual(digest(Path(r.__file__).parent/name),expected)

if __name__=='__main__':unittest.main()
