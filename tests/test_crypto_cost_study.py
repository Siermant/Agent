import unittest
from unittest.mock import patch
from datetime import date,timedelta
from decimal import Decimal as D
from global_agent.crypto_cost_study import study,SPREADS
from global_agent.paper_live import ALL_UNIVERSE,UNIVERSE

class CryptoCostStudyTests(unittest.TestCase):
    def bars(self):
        return [(date(2026,1,1)+timedelta(days=i),{s:(D(100),D(100)) for s in ALL_UNIVERSE}) for i in range(24)]
    def test_six_scenarios_continuous(self):
        with patch('global_agent.crypto_cost_study.run',return_value={'assumptions':{},'profiles':{'A':{'fills':0,'history':[]}}}) as r:
            out=list(study(self.bars()))
            self.assertEqual(len(out),6)
            self.assertTrue(all(x['test_days']==4 and not x['real_trading'] for x in out))
            self.assertEqual(set(r.call_args_list[1].kwargs['spread_by_symbol']),set(UNIVERSE))
            self.assertEqual(r.call_args_list[5].kwargs['spread_by_symbol']['AVAX-EUR'],str(D(SPREADS['AVAX-EUR'])*2))
    def test_reject_gap_and_missing_pair(self):
        bars=self.bars()
        with self.assertRaises(ValueError):list(study(bars[:2]+bars[3:]))
        del bars[0][1]['BTC-EUR']
        with self.assertRaises(ValueError):list(study(bars))
