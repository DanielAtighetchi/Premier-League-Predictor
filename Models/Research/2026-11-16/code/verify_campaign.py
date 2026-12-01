import csv,json,unittest
from datetime import datetime
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import research_data as rd
import experiment_runner as ex
import saved_models
import ensemble_search as ens
import final_report

ROOT=Path(__file__).resolve().parent.parent
OUT=final_report.OUT

class CampaignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta,cls.data=rd.load();cls.frozen=rd.read(ROOT/'frozen_finalists.json');cls.report=rd.read(OUT/'evaluation.json')
        with (OUT/'predictions.csv').open(encoding='utf-8-sig',newline='') as f:cls.rows=list(csv.DictReader(f))

    def test_shortlist_was_frozen_before_both_evaluations(self):
        when=datetime.fromisoformat(self.frozen['frozen_at'])
        for stage in ('evaluation','evaluation_online'):
            protocol=rd.read(ROOT/'runs'/stage/'protocol.json')
            self.assertLessEqual(when,datetime.fromisoformat(protocol['started_at']))
        self.assertEqual(rd.sha(ROOT/'frozen_finalists.json'),self.report['frozen_protocol_sha256'])
        self.assertEqual(self.report['primary_strategy'],self.frozen['primary_strategy']['id'])

    def test_all_matches_three_outcomes_and_pooled_metrics(self):
        self.assertEqual(len(self.rows),2280);self.assertEqual(len({r['fixture_id'] for r in self.rows}),2280)
        y=np.asarray([int(r['actual']) for r in self.rows]);self.assertEqual(set(y),{0,1,2})
        for key,m in self.report['metrics'].items():
            p=np.asarray([[float(r[key+'_'+side]) for side in ('home','draw','away')] for r in self.rows])
            actual=ex.metric(p,y)
            for field,value in actual.items():self.assertEqual(value,m[field])
            # A nearest-neighbour model can legitimately assign zero draw mass to an
            # individual neighbourhood. Verify the three-way output, not positivity per row.
            self.assertEqual(p.shape,(2280,3));self.assertTrue((p[:,1]>0).any())
            for season in self.report['evaluation_seasons']:
                mask=np.asarray([r['season']==season for r in self.rows]);self.assertEqual(int(mask.sum()),380)
                self.assertEqual(ex.metric(p[mask],y[mask]),m['per_season'][season])

    def test_every_saved_frozen_model_replays_its_predictions(self):
        for item in self.frozen['models']:
            if item['monthly_fit']:continue
            for season in self.report['evaluation_seasons']:
                folder=ROOT/'runs/evaluation'/item['id'];cached=dict(np.load(folder/(season+'.npz'),allow_pickle=False))
                bundle=saved_models.load(folder/(season+'.joblib'))
                fit=bundle['train_indices'];selection_fit=bundle.get('selection_train_indices',fit);vi=bundle['validation_indices']
                test=cached['test_idx'];days=[g['date'] for g in self.meta['games']]
                self.assertLess(max(days[i] for i in fit),min(days[i] for i in test))
                self.assertLess(max(days[i] for i in selection_fit),min(days[i] for i in vi))
                with threadpool_limits(limits=2):p=ex.predict(bundle['model'],self.data[item['config']['features']][test])
                np.testing.assert_allclose(p,cached['test_prob'],rtol=0,atol=1e-12)

    def test_monthly_training_cutoffs_and_sampled_model_replays(self):
        days=np.asarray([g['date'] for g in self.meta['games']]);years=np.asarray([int(g['season'][:4]) for g in self.meta['games']])
        goals=np.asarray([[g['home_goals'],g['away_goals']] for g in self.meta['games']])
        for item in self.frozen['models']:
            if not item['monthly_fit']:continue
            folder=ROOT/'runs/evaluation_online'/item['id'];monthly=[]
            for path in folder.glob('*.npz'):
                cache=np.load(path,allow_pickle=False)
                if 'cutoff' not in cache.files:continue
                cutoff=str(cache['cutoff']);maxday=str(cache['training_max_date'])
                self.assertLess(maxday,cutoff);self.assertTrue(all(days[i]>=cutoff for i in cache['indices']))
                monthly.append(path)
            monthly.sort();self.assertGreater(len(monthly),60)
            for path in [monthly[0],monthly[len(monthly)//2],monthly[-1]]:
                cache=np.load(path,allow_pickle=False);cutoff=str(cache['cutoff']);config=item['config']
                train=np.flatnonzero(days<cutoff)
                if config.get('window'):train=train[years[train]>=int(cutoff[:4])-config['window']]
                x=self.data[config['features']];model=ex.make_model(config)
                with threadpool_limits(limits=2):
                    ex.train(model,x[train],self.data['y'][train],ex.weights(self.meta,train,config),config,goals[train])
                    p=ex.predict(model,x[cache['indices']])
                np.testing.assert_allclose(p,cache['probabilities'],rtol=0,atol=1e-12)

    def test_frozen_ensemble_replays_and_uses_only_prior_validation(self):
        for entry in self.frozen['ensemble_rules']:
            for season in self.report['evaluation_seasons']:
                inputs={}
                for key in entry['rule']['models']:
                    item=next(m for m in self.frozen['models'] if m['id']==key)
                    stage='evaluation_online' if item['monthly_fit'] else 'evaluation'
                    inputs[key]=dict(np.load(ROOT/'runs'/stage/key/(season+'.npz'),allow_pickle=False))
                sample=next(iter(inputs.values()));vi=sample['val_idx'];ti=sample['test_idx']
                for v in inputs.values():np.testing.assert_equal(v['val_idx'],vi);np.testing.assert_equal(v['test_idx'],ti)
                p,choice=ens.apply(entry['rule'],inputs,self.data['y'][vi])
                saved=np.asarray([[float(r[entry['id']+'_'+s]) for s in ('home','draw','away')] for r in self.rows if r['season']==season])
                np.testing.assert_allclose(p,saved,rtol=0,atol=1e-12)
                if entry['rule']['kind']=='validation_mix':
                    self.assertAlmostEqual(sum(choice),1);self.assertTrue(all(w in (0,.25,.5,.75,1) for w in choice))

    def test_monthly_strength_and_league_context_never_use_current_date(self):
        strength=rd.read(rd.CACHE/'strength_metadata.json')
        for row in strength['audit']:
            if row['max_training_date']:self.assertLess(row['max_training_date'],row['cutoff_date'])
            self.assertLessEqual(row['cutoff_date'],row['first_target_date'])
        context=rd.read(rd.CACHE/'league_context_metadata.json')
        for row in context['audit']:
            if row['max_source_date']:self.assertLess(row['max_source_date'],row['target_date'])
        for i in (200,2000,5000,8359):
            game=self.meta['games'][i];prior=[g for g in self.meta['games'] if g['date']<game['date']][-60:]
            expected=np.mean([g['home_goals']>g['away_goals'] for g in prior])
            self.assertAlmostEqual(expected,self.data['league_context'][i,0])

    def test_prior_quality_sources_are_complete_and_known_before_targets(self):
        prior=rd.read(rd.CACHE/'prior_quality_metadata.json')
        self.assertEqual(len(prior['source_manifest']),22)
        for row in prior['source_manifest']:
            self.assertEqual(row['matches'],552)
            path=ROOT/'sources/championship'/(row['season']+'.csv')
            self.assertEqual(rd.sha(path),row['sha256'])
        for row in prior['audit']:
            if row['last_source_date']:self.assertLess(row['last_source_date'],row['first_target_date'])

    def test_original_baseline_and_source_hashes_remain_unchanged(self):
        old=rd.read(rd.PROJECT/'Results/Rolling Season Comparison/evaluation.json')
        baseline=self.report['metrics'][self.report['baseline']]
        for fold in old['folds']:
            if fold['test_season'] in baseline['per_season']:
                now=baseline['per_season'][fold['test_season']];previous=fold['models']['main_logistic']['test']
                self.assertAlmostEqual(now['accuracy'],previous['accuracy'],places=12)
                self.assertAlmostEqual(now['log_loss'],previous['log_loss'],places=12)
        for path,expected in self.meta['manifest_sha256'].items():self.assertEqual(rd.sha(rd.PROJECT/path),expected)
        self.assertFalse(any(g['season']>'2025-26' for g in self.meta['games']))

if __name__=='__main__':unittest.main()
