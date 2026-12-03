import tempfile
import unittest
from pathlib import Path
from datetime import datetime,timezone,timedelta
from decimal import Decimal as D
from unittest.mock import patch
from global_agent.crypto_shadow import initialize,tick,STATE,COHORTS
from global_agent.paper_live import UNIVERSE,ALL_UNIVERSE

class ShadowTests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup)
        self.root=Path(t.name)
        self.now=datetime(2026,12,3,12,tzinfo=timezone.utc)
        self.symbols=ALL_UNIVERSE
        self.closes={s:[D(100+i) for i in range(20)] for s in ALL_UNIVERSE}
        self.closes['BTC-EUR']=[D(200-i) for i in range(20)]
        self.clock=lambda:self.now
    def context(self,day):
        return day-timedelta(days=1),D(4),self.closes,[]
    def quotes(self):
        return [(s,self.now.isoformat(),'99','100','99.5') for s in self.symbols]
    def step(self):
        return tick(self.root,clock=self.clock,context_source=self.context,quote_source=self.quotes)
    def test_explicit_init_and_gate(self):
        with self.assertRaises(ValueError):self.step()
        initialize(self.root,self.now-timedelta(minutes=1))
        with self.assertRaises(FileExistsError):initialize(self.root,self.now)
        out=self.step()
        self.assertFalse(out['btc_trend'])
        c=out['cohorts']
        self.assertIn('ETH-EUR',c['core_baseline']['accounts'][0]['positions'])
        self.assertEqual(c['core_btc_gate']['accounts'][0]['positions'],{})
        self.assertEqual(c['core_btc_gate']['accounts'][4]['fills'],1)
        self.assertEqual(c['core_baseline']['accounts'][4],c['core_btc_gate']['accounts'][4])
        self.assertFalse(out['risk_limits_changed'])
        self.assertEqual((self.root/STATE).stat().st_mode&0o777,0o600)
        self.assertEqual(c,self.step()['cohorts'])
    def test_missing_optional_does_not_block_core(self):
        initialize(self.root,self.now-timedelta(minutes=1))
        self.symbols=UNIVERSE
        out=self.step()
        c=out['cohorts']
        self.assertEqual(c['core_baseline']['state'],'ok')
        self.assertEqual(c['core_btc_gate']['state'],'ok')
        self.assertEqual(c['expanded_btc_gate']['state'],'incomplete_inputs')
        self.assertEqual(len(c['expanded_btc_gate']['missing_symbols']),6)
        self.assertTrue(all(x['fills']==0 for x in c['expanded_btc_gate']['accounts']))
        before=(self.root/STATE).read_bytes()
        self.symbols=('BTC-EUR',)
        with self.assertRaises(ValueError):self.step()
        self.assertEqual(before,(self.root/STATE).read_bytes())
    def test_failed_later_cohort_does_not_commit_earlier_changes(self):
        initialize(self.root,self.now-timedelta(minutes=1))
        before=(self.root/STATE).read_bytes()
        from global_agent.paper_live import PaperRunner
        original=PaperRunner.tick
        def fail(runner):
            if runner.entry_gate=='btc_trend':raise RuntimeError('fixture failure')
            return original(runner)
        with patch.object(PaperRunner,'tick',fail):
            with self.assertRaises(RuntimeError):self.step()
        self.assertEqual(before,(self.root/STATE).read_bytes())
    def test_gate_does_not_prevent_sales(self):
        initialize(self.root,self.now-timedelta(minutes=1))
        self.closes['BTC-EUR']=[D(100+i) for i in range(20)]
        out=self.step()
        self.assertTrue(out['cohorts']['core_btc_gate']['accounts'][0]['positions'])
        self.now+=timedelta(days=1)
        self.closes={s:[D(200-i) for i in range(20)] for s in ALL_UNIVERSE}
        out=self.step()
        self.assertFalse(out['btc_trend'])
        self.assertEqual(out['cohorts']['core_btc_gate']['accounts'][0]['positions'],{})
