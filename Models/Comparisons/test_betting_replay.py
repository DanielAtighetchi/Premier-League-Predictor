import csv
import json
import os
import unittest
from decimal import Decimal
from pathlib import Path
import betting_replay as r

ROOT=Path(__file__).resolve().parent
PROJECT=Path(os.environ.get('PLP_TEST_PROJECT',ROOT.parents[1]))
OUT=Path(os.environ.get('PLP_REPLAY_OUTPUT',ROOT.parents[1]/'Results/Betting Replay'))

class ReplayTests(unittest.TestCase):
    def test_settlement_includes_stake_once(self):
        self.assertEqual(r.settle('100','2.50',True),(Decimal('250.00'),Decimal('150.00')))
        self.assertEqual(r.settle('100','2.50',False),(Decimal('0.00'),Decimal('-100.00')))
        self.assertEqual(r.settle('0.01','1.50',True),(Decimal('0.02'),Decimal('0.01')))
        for stake,odds in [('0','2'),('-1','2'),('100.001','2'),('100','1'),('100','NaN')]:
            with self.assertRaises(ValueError):r.settle(stake,odds,True)

    def test_choice_is_lowest_test_loss_not_profit_or_accuracy(self):
        rankings=r.candidates(PROJECT)
        self.assertEqual(rankings[0]['family'],'Ratings/form comparison')
        self.assertEqual(rankings[0]['model_key'],'main_logistic')
        self.assertEqual(len(rankings),23)
        self.assertTrue(all('net_profit' not in row for row in rankings))

    def test_each_settlement_against_original_source(self):
        payload=json.loads((OUT/'replay.json').read_text());ledger=payload['ledger']
        with (PROJECT/'Data/Betting Odds/Sources/2025-26.csv').open(encoding='utf-8-sig',newline='') as f:source=list(csv.DictReader(f))
        self.assertEqual(len(ledger),380);self.assertEqual(len({row['fixture_id'] for row in ledger}),380)
        for row in ledger:
            original=source[row['source_csv_line']-2]
            column={'Home win':'B365H','Draw':'B365D','Away win':'B365A'}[row['pick']]
            self.assertEqual(Decimal(row['decimal_odds']),Decimal(original[column]))
            actual={'H':'Home win','D':'Draw','A':'Away win'}[original['FTR']]
            self.assertEqual(row['actual'],actual)
            self.assertEqual(row['pick'],max(zip(r.OUTCOMES,[row['prob_home'],row['prob_draw'],row['prob_away']]),key=lambda pair:pair[1])[0])
            expected_return=Decimal('100')*Decimal(original[column]) if row['pick']==actual else Decimal('0')
            self.assertEqual(Decimal(row['gross_return']),expected_return)
            self.assertEqual(Decimal(row['net_profit']),expected_return-Decimal('100'))
            self.assertEqual(row['season'],'2025-26')

    def test_totals_reconcile_exactly(self):
        p=json.loads((OUT/'replay.json').read_text());s=p['summary'];rows=p['ledger']
        stake=sum(Decimal(r['stake']) for r in rows);returned=sum(Decimal(r['gross_return']) for r in rows)
        net=sum(Decimal(r['net_profit']) for r in rows)
        self.assertEqual(stake,Decimal(s['total_staked']));self.assertEqual(returned,Decimal(s['gross_return_including_returned_stakes']))
        self.assertEqual(net,returned-stake);self.assertEqual(net,Decimal(s['net_profit']))
        self.assertEqual(net,Decimal(rows[-1]['cumulative_profit']))
        self.assertEqual(sum(r['won'] for r in rows),s['wins']);self.assertEqual(s['wins']+s['losses'],380)
        self.assertEqual(sum(Decimal(m['profit']) for m in p['monthly']),net)
        self.assertEqual(s['weight_training']['current_2026_27_examples_used'],0)
        self.assertFalse(s['weight_training']['test_season_used_for_weight_fitting'])

if __name__=='__main__':unittest.main()
