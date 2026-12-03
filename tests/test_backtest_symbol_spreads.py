import unittest
from decimal import Decimal as D
from global_agent.backtest import run
from test_backtest import sample

class SymbolSpreadTests(unittest.TestCase):
    def test_equivalent_and_costly(self):
        bars=sample()
        baseline=run(bars,'crypto','TEST',spread='0.002')
        same=run(bars,'crypto','TEST',spread_by_symbol={'TEST':'0.002'})
        self.assertEqual(baseline['profiles'],same['profiles'])
        costly=run(bars,'crypto','TEST',spread_by_symbol={'TEST':'0.006'})
        self.assertGreater(D(same['profiles']['E']['equity_pln']),D(costly['profiles']['E']['equity_pln']))
        self.assertEqual(costly['assumptions']['spread_by_symbol'],{'TEST':'0.006'})
    def test_invalid_assumptions(self):
        for spreads in ({},{'TEST':'NaN'},{'TEST':'-0.01'},{'TEST':'1'},{'TEST':'.002','EXTRA':'.002'}):
            with self.assertRaises(ValueError):
                run(sample(),'crypto','TEST',spread_by_symbol=spreads)
