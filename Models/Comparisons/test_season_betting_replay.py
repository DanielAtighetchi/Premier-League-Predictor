import csv
import json
import os
import unittest
from decimal import Decimal
from pathlib import Path
import season_betting_replay as replay

PROJECT=Path(os.environ.get('PLP_TEST_PROJECT',Path(__file__).resolve().parents[2]))
OUT=Path(os.environ.get('PLP_REPLAY_RESULTS',PROJECT/'Results/Betting Replay/2018-19'))

class ReplayTests(unittest.TestCase):
    def test_settlement_and_invalid_stakes(self):
        self.assertEqual(replay.accounting.settle(100,'2.50',True),(Decimal('250.00'),Decimal('150.00')))
        self.assertEqual(replay.accounting.settle(100,'2.50',False),(Decimal('0.00'),Decimal('-100.00')))
        for stake in ('0','-100','100.001','NaN'):
            with self.assertRaises(ValueError):replay.accounting.settle(stake,'2.5',True)

    def test_all_picks_prices_results_and_cash_reconcile_independently(self):
        payload=json.loads((OUT/'replay.json').read_text());summary=payload['summary'];ledger=payload['ledger']
        with (PROJECT/'Data/Betting Odds/Sources/2018-19.csv').open(encoding='utf-8-sig',newline='') as f:
            raw=list(csv.DictReader(f))
        self.assertEqual(len(ledger),380);self.assertEqual(len({r['fixture_id'] for r in ledger}),380)
        balance=Decimal('0');gross=Decimal('0');wins=0
        for row in ledger:
            quote=raw[row['source_csv_line']-2]
            self.assertEqual(replay.ALIASES.get(quote['HomeTeam'],quote['HomeTeam']),row['home'])
            self.assertEqual(replay.ALIASES.get(quote['AwayTeam'],quote['AwayTeam']),row['away'])
            probabilities=[row['prob_home'],row['prob_draw'],row['prob_away']]
            self.assertAlmostEqual(sum(probabilities),1)
            pick=max(range(3),key=probabilities.__getitem__)
            self.assertEqual(row['pick'],replay.accounting.OUTCOMES[pick])
            price=Decimal(quote[('B365H','B365D','B365A')[pick]])
            self.assertEqual(price,Decimal(row['decimal_odds']))
            hg,ag=int(quote['FTHG']),int(quote['FTAG'])
            actual=0 if hg>ag else 1 if hg==ag else 2
            self.assertEqual(row['actual'],replay.accounting.OUTCOMES[actual])
            win=pick==actual;self.assertEqual(row['won'],win)
            returned=(Decimal('100')*price).quantize(Decimal('.01')) if win else Decimal('0')
            net=returned-Decimal('100');balance+=net;gross+=returned;wins+=win
            self.assertEqual(Decimal(row['gross_return']),returned)
            self.assertEqual(Decimal(row['net_profit']),net)
            self.assertEqual(Decimal(row['cumulative_profit']),balance)
        self.assertEqual(wins,229);self.assertEqual(summary['losses'],151)
        self.assertEqual(gross,Decimal('40811.00'));self.assertEqual(balance,Decimal('2811.00'))
        self.assertEqual(Decimal(summary['total_staked']),Decimal('38000.00'))
        self.assertEqual(float(balance/Decimal('38000')),summary['return_on_stakes'])
        self.assertEqual(summary['bet365_closing_triplets_available'],0)

    def test_matches_exact_requested_model_and_earlier_training(self):
        payload=json.loads((OUT/'replay.json').read_text());s=payload['summary']
        report=replay.core.read(PROJECT/'Results/Rolling Season Comparison/evaluation.json')
        fold=next(f for f in report['folds'] if f['test_season']=='2018-19')
        self.assertEqual(s['model_key'],'main_logistic')
        self.assertEqual(s['accuracy'],fold['models']['main_logistic']['test']['accuracy'])
        self.assertEqual(s['training_last_season'],'2016-17')
        self.assertEqual(s['validation_season'],'2017-18')
        self.assertEqual(s['training_matches'],4940)
        self.assertTrue(s['predictions_reproduced_from_frozen_weights'])
        self.assertFalse(s['quote_capture_times_verified'])
        with (OUT/'match_ledger.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
        self.assertEqual([r['fixture_id'] for r in rows],[r['fixture_id'] for r in payload['ledger']])
        self.assertEqual(rows[-1]['cumulative_profit'],'2811.00')

if __name__=='__main__':unittest.main()
