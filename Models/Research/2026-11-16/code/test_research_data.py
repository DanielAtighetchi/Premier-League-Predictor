import copy
import unittest
import numpy as np
import research_data as rd
import experiment_runner as runner

class ResearchDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.meta,cls.data=rd.load()

    def test_baseline_columns_and_no_fifa_feature_sets(self):
        _,old,_,names,_=rd.rolling.all_arrays(rd.PROJECT,'2025-26')
        for name in ('ratings','main','main_positions','form_only','form_positions'):
            np.testing.assert_equal(self.data[name],old[name])
        self.assertEqual(self.data['main'].shape,(8360,38))
        self.assertFalse(any('rating' in n or 'overall' in n or 'attack_vs_' in n for n in self.meta['feature_names']['results_full']))
        for key,names in self.meta['feature_names'].items():
            self.assertEqual(len(names),self.data[key].shape[1])
            self.assertTrue(np.isfinite(self.data[key]) .all() or not np.isinf(self.data[key]).any())

    def test_target_and_same_date_statistics_cannot_change_own_features(self):
        # A complete early-season slice includes enough history to exercise the first-three-games gate.
        games=copy.deepcopy(self.meta['games'][:100]);stats,_=rd.load_stats(rd.PROJECT,games)
        before,names=rd.temporal_features(games,stats,{})
        target=games[55];cutoff=target['date']
        target['home_goals']=25;target['away_goals']=0
        altered=copy.deepcopy(stats);altered[target['id']]['HS']=999;altered[target['id']]['HST']=999
        after,_=rd.temporal_features(games,altered,{})
        keep=np.asarray([g['date']<=cutoff for g in games])
        np.testing.assert_equal(before[keep],after[keep])
        self.assertTrue(np.any(np.nan_to_num(before[~keep])!=np.nan_to_num(after[~keep])))

    def test_first_three_games_keep_all_new_form_windows_missing(self):
        names=self.meta['temporal_names'];x=self.data['temporal']
        total=0
        for side in ('home','away'):
            withheld=x[:,names.index(side+'_form_withheld')]==1
            fields=[i for i,n in enumerate(names) if n.startswith(side+'_recent') or n.startswith(side+'_venue') or n.startswith(side+'_ewma')]
            self.assertTrue(np.isnan(x[withheld][:,fields]).all())
            total+=int(withheld.sum())
        self.assertEqual(total,22*20*3)

    def test_every_development_and_evaluation_split_is_chronological(self):
        for year in range(2016,2026):
            season=f'{year}-{str(year+1)[-2:]}'
            for window in (None,3,5):
                train,val,test=runner.indices(self.meta,season,dict(window=window))
                self.assertEqual(len(val),380);self.assertEqual(len(test),380)
                train_seasons={self.meta['games'][i]['season'] for i in train}
                val_seasons={self.meta['games'][i]['season'] for i in val}
                self.assertTrue(max(train_seasons)<min(val_seasons)<season)
                self.assertFalse(set(train)&set(val));self.assertFalse(set(train)&set(test))
                self.assertTrue(all(self.meta['games'][i]['season']==season for i in test))

if __name__=='__main__':unittest.main()
