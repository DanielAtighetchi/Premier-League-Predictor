import copy
import csv
import json
import os
import unittest
from pathlib import Path
import numpy as np
import compare as c

PROJECT=Path(os.environ.get('PLP_TEST_PROJECT',Path(__file__).resolve().parents[2]))

class ComparisonTests(unittest.TestCase):
    def test_imputation_fits_training_only_and_keeps_real_zero(self):
        x=np.array([[2.,0.,np.nan],[4.,0.,np.nan],[999.,np.nan,900.],[np.nan,4.,800.]])
        train=np.array([True,True,False,False])
        means,missing=c.fit_imputer(x,train)
        np.testing.assert_equal(means,[3.,0.,0.]);self.assertEqual(missing,[2])
        changed=x.copy();changed[~train]=1e9
        np.testing.assert_equal(c.fit_imputer(changed,train)[0],means)
        filled=c.impute(x,means);self.assertEqual(filled[0,1],0.)
        self.assertEqual(filled[3,0],3.);self.assertTrue(np.isfinite(filled).all())

    def test_ratings_join_by_exact_season_and_team(self):
        g={'season':'2025-26','home':'A','away':'B'}
        rows={(s,t):dict(zip(c.RATING_FIELDS,[v]*4)) for s,v in [('2024-25',99),('2025-26',70)] for t in ('A','B')}
        values,names=c.rating_features(g,rows)
        self.assertEqual(values,[70.]*8);self.assertEqual(len(names),8)
        with self.assertRaises(ValueError):c.rating_features({**g,'home':'Unknown'},rows)
        rows[('2025-26','A')]['overall']=101
        with self.assertRaises(ValueError):c.rating_features(g,rows)

    def test_zero_form_and_missing_form_are_distinct(self):
        game={'id':'match','season':'2025-26','date':'2025-09-01','home':'A','away':'B'}
        w={'games':3,'points_fraction':0.,'goals_for':0,'goals_against':3}
        index={('match',team):{'date':game['date'],'season':game['season'],'opponent':other,'last3':copy.deepcopy(w)} for team,other in [('A','B'),('B','A')]}
        values,names=c.form_features(game,index,(3,))
        self.assertEqual(values[:5],[0.,0.,1.,1.,0.])
        for r in index.values():r['last3']=dict.fromkeys(w)
        values,_=c.form_features(game,index,(3,))
        self.assertTrue(np.isnan(values[0]));self.assertEqual(values[4],1.)

    def test_target_result_not_a_feature_and_future_history_rejected(self):
        game={'id':'target','season':'2025-26','date':'2025-09-01','home':'A','away':'B','home_goals':0,'away_goals':1}
        ratings={(game['season'],t):dict.fromkeys(c.RATING_FIELDS,75) for t in ('A','B')}
        before=c.rating_features(game,ratings)
        self.assertEqual(before,c.rating_features({**game,'home_goals':99,'away_goals':0},ratings))
        row={'fixture_id':'target','previous_game_ids':['future'],'date':game['date'],'season':game['season'],'team':'A'}
        with self.assertRaises(ValueError):c.check_history(row,{'future':{**game,'date':'2025-09-02'}})
        with self.assertRaises(ValueError):c.unique_index([{'id':'same'},{'id':'same'}],lambda r:r['id'],'fixture')

    def test_real_data_same_fixture_order_and_fixed_splits(self):
        games,arrays,y,masks,names,_=c.load_data(PROJECT,'2024-25','2025-26')
        self.assertEqual({k:int(v.sum()) for k,v in masks.items()},{'train':7600,'validation':380,'test':380})
        self.assertEqual({k:x.shape for k,x in arrays.items()},{'ratings':(8360,8),'main':(8360,38),'backup':(8360,28)})
        self.assertEqual(len(games),len({g['id'] for g in games}))
        self.assertFalse(np.isnan(arrays['ratings']).any())
        for variant in ('main','backup'):np.testing.assert_equal(arrays[variant][:,:8],arrays['ratings'])
        for key,mask in masks.items():self.assertEqual(set(y[mask]),{0,1,2})
        self.assertTrue(all(g['season']<'2024-25' for g,m in zip(games,masks['train']) if m))

    def test_saved_predictions_and_metrics(self):
        out=Path(__file__).resolve().parents[2]/'Results/Comparisons'
        report=c.read(out/'evaluation.json')
        self.assertEqual(len(report['models']),6)
        expected=min(report['models'],key=lambda k:report['models'][k]['validation']['log_loss'])
        self.assertEqual(expected,report['selected_using_validation_only'])
        with (out/'test_predictions.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),380);self.assertEqual(len({r['fixture_id'] for r in rows}),380)
        labels={label:i for i,label in enumerate(c.learner.OUTCOMES)}
        y=np.array([labels[r['actual']] for r in rows])
        for model in report['models']:
            probs=np.array([[float(r[model+'_'+o]) for o in ('home_win','draw','away_win')] for r in rows])
            self.assertTrue(np.isfinite(probs).all());np.testing.assert_allclose(probs.sum(axis=1),1)
            loss=float(-np.log(np.clip(probs[np.arange(380),y],1e-12,1)).mean())
            accuracy=float((probs.argmax(axis=1)==y).mean())
            self.assertAlmostEqual(loss,report['models'][model]['test']['log_loss'])
            self.assertEqual(accuracy,report['models'][model]['test']['accuracy'])

if __name__=='__main__':unittest.main()
