import unittest
from uuid import UUID
from decimal import Decimal as D
import test_etf_reference as fixtures
from global_agent.commodity_reference import CATALOG,qualify

class CommodityReferenceTests(unittest.TestCase):
    def assets(self,s):
        return dict(symbol=s,id=str(UUID(int=list(CATALOG).index(s)+1)),
                    exchange='ARCA',status='active',**{'class':'us_equity'})
    def run_reference(self,asset=None,calendar=None,bars=None):
        f=fixtures.ETFReferenceTests()
        return qualify(asset or self.assets,calendar or f.calendar,f.general,
                       bars or f.bars,f.fx,fixtures.NOW)
    def test_reference_only(self):
        r=self.run_reference()
        self.assertEqual(r['qualified_count'],4)
        self.assertEqual(r['sessions'],len(fixtures.DAYS))
        self.assertFalse(r['spot_prices'])
        self.assertFalse(r['real_trading'])
        self.assertFalse(r['direct_futures_trading'])
        self.assertFalse(r['eligible_for_orders'])
        by={a['ticker']:a for a in r['references']}
        self.assertEqual(by['GLD']['structure'],'physical_bullion_trust')
        self.assertEqual(by['USO']['structure'],'futures_based_etp')
        for a in by.values():
            self.assertGreater(D(a['return_60_pln_pct']),0)
            self.assertEqual(D(a['max_close_drawdown_60_pct']),0)
    def test_missing_bars_and_identity(self):
        f=fixtures.ETFReferenceTests()
        def bad_asset(s):
            a=self.assets(s)
            if s=='CPER':a['exchange']='NASDAQ'
            return a
        def bad_bars(p):
            r=f.bars(p)
            if p['symbols']=='USO':r['bars']['USO'].pop()
            return r
        r=self.run_reference(asset=bad_asset,bars=bad_bars)
        self.assertEqual(r['qualified_count'],2)
        by={a['ticker']:a for a in r['references']}
        self.assertEqual(by['CPER']['reason'],'inactive_or_venue_mismatch')
        self.assertEqual(by['USO']['reason'],'qualification_failed')
        self.assertNotIn('return_60_pln_pct',by['USO'])
    def test_reject_calendar_disagreement(self):
        f=fixtures.ETFReferenceTests()
        def wrong(mic,start,end):
            r=f.calendar(mic,start,end)
            r['calendar'].pop(1)
            return r
        with self.assertRaises(ValueError):self.run_reference(calendar=wrong)
