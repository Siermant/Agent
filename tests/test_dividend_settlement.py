import copy
import tempfile
import unittest
from pathlib import Path
from datetime import timedelta
from global_agent.dividend_settlement import plan
from global_agent.dividend_register import record as register
from global_agent.dividend_verified import verified
from global_agent.corporate_audit import record
from global_agent.rebalance_preview import read_audit
from test_dividend_verified import declaration,feed,opening,AT,NOW

class DividendSettlementTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.receipt=opening(self.root)
        self.feed=feed(declaration())
        self.before=(self.root/"global-paper.db").read_bytes()
    def report(self,at,source=None):
        source=self.feed if source is None else source
        record(self.root,source,at)
        return register(self.root,verified(self.receipt,source,
                        read_audit(self.root/"corporate-audit.db",at),at))
    def test_pending(self):
        p=plan(self.report(AT),AT)
        self.assertEqual(p["gross_usd"],"10.60")
        self.assertEqual(len(p["events"]),4)
        self.assertTrue(all(r["state"]=="waiting_payable_date" for r in p["events"]))
        self.assertFalse(p["cash_posting_allowed"])
    def test_due_stable_identity_no_cash(self):
        a=plan(self.report(AT),AT)
        due=NOW+timedelta(days=18)
        b=plan(self.report(due),due)
        self.assertEqual([r["settlement_id"] for r in a["events"]],
                         [r["settlement_id"] for r in b["events"]])
        self.assertTrue(all(r["state"]=="awaiting_payment_evidence_or_approved_simulation_policy"
                            for r in b["events"]))
        self.assertFalse(b["rebalance_unlock_allowed"])
        self.assertEqual((self.root/"global-paper.db").read_bytes(),self.before)
    def test_frozen(self):
        self.report(AT)
        later=AT+timedelta(minutes=1)
        p=plan(self.report(later,feed()),later)
        self.assertTrue(all(r["state"]=="frozen_review" for r in p["events"]))
    def test_stale(self):
        with self.assertRaises(ValueError):
            plan(self.report(AT),AT+timedelta(hours=37))
    def test_tampered(self):
        r=self.report(AT)
        for field,value in (("gross_usd","999"),("event_id","unknown"),("payable_date","2026-12-01")):
            changed=copy.deepcopy(r)
            changed["events"][0][field]=value
            with self.assertRaises(ValueError):
                plan(changed,AT)
    def test_duplicate(self):
        r=self.report(AT)
        r["events"][1]=copy.deepcopy(r["events"][0])
        with self.assertRaises(ValueError):
            plan(r,AT)
    def test_unsafe_flags(self):
        r=self.report(AT)
        r["accounting_enabled"]=True
        with self.assertRaises(ValueError):
            plan(r,AT)
    def test_bad_totals(self):
        r=self.report(AT)
        r["accounts"]["A:global"]["pending_gross_usd"]="0"
        with self.assertRaises(ValueError):
            plan(r,AT)
