import json
import tempfile
import unittest
from pathlib import Path
from datetime import timedelta
from global_agent.dividend_panel import summary,render_dividends
from global_agent.dividend_register import record as register
from global_agent.dividend_verified import verified
from global_agent.corporate_audit import record
from global_agent.rebalance_preview import read_audit
from ops.dividend_job import export
from test_dividend_verified import opening,feed,declaration,AT,NOW

class DividendPanelTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.receipt=opening(self.root)
    def report(self,at):
        r=feed(declaration())
        record(self.root,r,at)
        out=register(self.root,verified(self.receipt,r,read_audit(self.root/"corporate-audit.db",at),at))
        export(self.root,out)
        return out
    def test_pending_render_and_no_payment_claim(self):
        self.report(AT)
        out=summary(self.root,AT)
        self.assertEqual(out["state"],"entitlement_register")
        self.assertEqual(out["events"][0]["settlement_state"],"waiting_payable_date")
        self.assertFalse(out["cash_posting_allowed"])
        self.assertFalse(out["tax_return_ready"])
        html=render_dividends(out)
        self.assertIn("KO",html)
        self.assertIn("2026-12-15",html)
        self.assertIn("2.65",html)
        self.assertIn("nie rozliczono",html)
    def test_due_requires_payment_evidence(self):
        due=NOW+timedelta(days=18)
        self.report(due)
        out=summary(self.root,due)
        self.assertEqual(out["events"][0]["settlement_state"],"awaiting_payment_evidence")
        self.assertFalse(out["payment_confirmed"])
        self.assertIn("brak potwierdzenia",render_dividends(out))
    def test_stale_hides_values(self):
        self.report(AT)
        out=summary(self.root,AT+timedelta(hours=37))
        self.assertEqual(out["state"],"stale")
        self.assertNotIn("2.65",render_dividends(out))
    def test_invalid_export_hidden(self):
        out=self.report(AT)
        out["events"][0]["ticker"]="<script>"
        export(self.root,out)
        result=summary(self.root,AT)
        self.assertEqual(result["state"],"unavailable")
        self.assertNotIn("<script>",render_dividends(result))
    def test_unconnected(self):
        self.assertEqual(summary(None)["state"],"not_connected")
        self.assertIn("niepodłączony",render_dividends(summary(None)))
    def test_source_unchanged(self):
        self.report(AT)
        p=self.root/"dividends.json"
        before=p.read_bytes()
        render_dividends(summary(self.root,AT))
        self.assertEqual(p.read_bytes(),before)
    def test_due_date_crossing_requires_refresh(self):
        from datetime import datetime,timezone
        at=datetime(2026,12,14,20,tzinfo=timezone.utc)
        self.report(at)
        later=at+timedelta(hours=16)
        out=summary(self.root,later)
        self.assertEqual(out["events"][0]["settlement_state"],"refresh_register_required")
        self.assertIn("odświeżenie",render_dividends(out))
