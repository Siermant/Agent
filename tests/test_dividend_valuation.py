import copy
import tempfile
import unittest
from pathlib import Path
from datetime import timedelta
from decimal import Decimal as D
from global_agent.alpaca_data import NY
from global_agent.dividend_persistence import PersistentSandboxJournal
from global_agent.dividend_valuation import compare
from global_agent.dividend_register import record as register
from global_agent.dividend_verified import verified
from global_agent.corporate_audit import record
from global_agent.rebalance_preview import read_audit
from global_agent.global_paper_mark import mark
from global_agent.global_panel import export_panel
from test_dividend_verified import declaration,feed,opening,AT,NOW
from test_global_paper_initial import snapshot

class DividendValuationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.receipt=opening(self.root)
        self.due=NOW+timedelta(days=18)
        self.journal=PersistentSandboxJournal.create(self.root)
        self.addCleanup(self.journal.close)

    def report(self,at,source=None):
        source=feed(declaration()) if source is None else source
        record(self.root,source,at)
        return register(self.root,verified(self.receipt,source,
                        read_audit(self.root/"corporate-audit.db",at),at))

    def credit(self,report,at):
        d=at.astimezone(NY).date()-timedelta(days=1)
        return self.journal.apply(report,at,fx_date=d.isoformat(),
                                  fx_available_at=(at-timedelta(days=1)).isoformat(),
                                  pln_per_usd="4",withholding_fraction="0.15")

    def valuation(self,at):
        s=snapshot()
        s.update(checked_utc=at.isoformat(),session_close_utc=(at+timedelta(hours=2)).isoformat(),
                 fx_date=(at.date()-timedelta(days=1)).isoformat())
        s["quotes"]={"KO":dict(s["quotes"]["KO"],observed_at=at.isoformat())}
        result=mark(self.root,lambda _:s,lambda:at)
        self.assertEqual(result["state"],"valued")
        export_panel(self.root,result,result)
        return result

    def test_pending_no_credit(self):
        r=self.report(AT)
        self.credit(r,AT)
        self.valuation(AT)
        p=compare(self.root,r,self.journal,AT)
        self.assertEqual(p["modeled_dividend_pln"],"0.00")
        self.assertEqual(p["modeled_credit_count"],0)

    def test_due_comparison_no_writes(self):
        r=self.report(self.due)
        self.credit(r,self.due)
        self.valuation(self.due)
        files=[self.root/"global-paper.db",self.root/"global.json",self.journal.path]
        before=[p.read_bytes() for p in files]
        p=compare(self.root,r,self.journal,self.due)
        self.assertEqual(p["modeled_dividend_pln"],"36.00")
        self.assertEqual(p["modeled_credit_count"],4)
        self.assertFalse(p["rebalance_unlock_allowed"])
        for a in p["accounts"]:
            self.assertEqual(D(a["modeled_equity_pln"])-D(a["price_only_equity_pln"]),
                             D(0) if a["account"]=="E:global" else D(9))
        self.assertEqual([p.read_bytes() for p in files],before)

    def test_future_credit_not_included(self):
        r=self.report(self.due)
        self.valuation(self.due)
        self.credit(r,self.due+timedelta(minutes=1))
        p=compare(self.root,r,self.journal,self.due)
        self.assertEqual(p["modeled_credit_count"],0)

    def test_stale_mark_rejected(self):
        r=self.report(self.due)
        self.valuation(self.due)
        with self.assertRaises(ValueError):
            compare(self.root,r,self.journal,self.due+timedelta(minutes=11))

    def test_future_register_rejected(self):
        self.valuation(self.due)
        r=self.report(self.due+timedelta(minutes=1))
        with self.assertRaises(ValueError):
            compare(self.root,r,self.journal,self.due+timedelta(minutes=1))

    def test_frozen_credit_rejected(self):
        r=self.report(self.due)
        self.credit(r,self.due)
        later=self.due+timedelta(minutes=1)
        frozen=self.report(later,feed())
        self.valuation(later)
        with self.assertRaises(ValueError):
            compare(self.root,frozen,self.journal,later)

    def test_wrong_held_quantity(self):
        r=self.report(self.due)
        self.valuation(self.due)
        wrong=copy.deepcopy(r)
        wrong["events"][0].update(quantity="10",gross_usd="5.30")
        a=wrong["events"][0]["account"]
        wrong["accounts"][a]["due_unreconciled_gross_usd"]="5.30"
        with self.assertRaises(ValueError):
            compare(self.root,wrong,self.journal,self.due)
