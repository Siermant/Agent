import tempfile
import unittest
from pathlib import Path
from datetime import timedelta
from decimal import Decimal as D
from global_agent.dividend_risk import rehearse
from global_agent.dividend_register import record as register
from global_agent.dividend_verified import verified
from global_agent.corporate_audit import record
from global_agent.rebalance_preview import read_audit
from test_dividend_verified import opening,feed,declaration,AT,NOW
from test_global_paper_initial import snapshot

class DividendRiskTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.receipt=opening(self.root)
        self.source=self.root/"global-paper.db"
        self.original=self.source.read_bytes()
        self.due=NOW+timedelta(days=18)
        self.calls=[]
    def report(self,at,source=None):
        source=feed(declaration()) if source is None else source
        record(self.root,source,at)
        return register(self.root,verified(self.receipt,source,
                        read_audit(self.root/"corporate-audit.db",at),at))
    def quote(self,at,bid="400",ask="401"):
        s=snapshot()
        s.update(checked_utc=at.isoformat(),session_close_utc=(at+timedelta(hours=2)).isoformat(),
                 fx_date=(at.date()-timedelta(days=1)).isoformat())
        s["quotes"]={"KO":dict(s["quotes"]["KO"],observed_at=at.isoformat(),
                              bid_pln_reference=bid,ask_pln_reference=ask)}
        return s
    def fx(self,url):
        self.calls.append(url)
        return {"table":"A","code":"USD","rates":[{"effectiveDate":"2026-12-14","mid":"4.00"}]}
    def run_steps(self,steps):
        return rehearse(self.source,steps,scenario="pl-us-ordinary",request=self.fx)
    def test_paired_multiday_risk_and_cash(self):
        later=self.due+timedelta(days=1)
        out=self.run_steps([(self.report(AT),AT,self.quote(AT)),
                            (self.report(self.due),self.due,self.quote(self.due)),
                            (self.report(later),later,self.quote(later))])
        self.assertEqual(out["new_snapshots"],15)
        self.assertEqual([x["new_cash_events"] for x in out["cycles"]],[0,4,0])
        self.assertEqual(len(self.calls),1)
        for a in out["cycles"][-1]["accounts"]:
            self.assertEqual(D(a["dividend_aware_equity_pln"])-D(a["price_only_equity_pln"]),
                             D(0) if a["account"]=="E:global" else D("8.59"))
            self.assertFalse(a["effective_rebalance_allowed"])
        self.assertFalse(out["production_migration"])
        self.assertTrue(out["risk_recalculated"])
        self.assertEqual(self.source.read_bytes(),self.original)
    def test_risk_limit_stays_active(self):
        later=self.due+timedelta(days=1)
        out=self.run_steps([(self.report(self.due),self.due,self.quote(self.due)),
                            (self.report(later),later,self.quote(later,"100","100.5"))])
        for a in out["cycles"][-1]["accounts"]:
            self.assertEqual(a["modeled_risk_blocked"],a["account"]!="E:global")
            self.assertFalse(a["effective_rebalance_allowed"])
    def test_pending_mark_no_fx(self):
        out=self.run_steps([(self.report(AT),AT,self.quote(AT))])
        self.assertEqual(out["new_snapshots"],5)
        self.assertEqual(self.calls,[])
        for a in out["cycles"][0]["accounts"]:
            self.assertEqual(D(a["dividend_aware_equity_pln"]),D(a["price_only_equity_pln"]))
    def test_stale_quote_blocks_before_fx(self):
        s=self.quote(self.due)
        s["quotes"]["KO"]["observed_at"]=(self.due-timedelta(minutes=2)).isoformat()
        with self.assertRaises(ValueError):
            self.run_steps([(self.report(self.due),self.due,s)])
        self.assertEqual(self.calls,[])
    def test_duplicate_mark_refused(self):
        r=self.report(self.due)
        step=(r,self.due,self.quote(self.due))
        with self.assertRaises(ValueError):
            self.run_steps([step,step])
        self.assertEqual(self.source.read_bytes(),self.original)
    def test_frozen_credit_blocks_next_cycle(self):
        later=self.due+timedelta(days=1)
        with self.assertRaises(ValueError):
            self.run_steps([(self.report(self.due),self.due,self.quote(self.due)),
                            (self.report(later,feed()),later,self.quote(later))])
        self.assertEqual(self.source.read_bytes(),self.original)
