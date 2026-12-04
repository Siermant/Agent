import json
import tempfile
import unittest
from pathlib import Path
from datetime import timedelta
from decimal import Decimal as D
from global_agent.dividend_workflow import run,SCENARIO
from global_agent.dividend_register import record as register
from global_agent.dividend_verified import verified
from global_agent.corporate_audit import record
from global_agent.rebalance_preview import read_audit
from global_agent.global_paper_mark import mark
from global_agent.global_panel import export_panel
from test_dividend_verified import declaration,feed,opening,AT,NOW
from test_global_paper_initial import snapshot

class DividendWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.receipt=opening(self.root)
        self.due=NOW+timedelta(days=18)
        self.report_path=self.root/"dividends.json"
        self.calls=[]
    def report(self,at,source=None):
        source=feed(declaration()) if source is None else source
        record(self.root,source,at)
        r=register(self.root,verified(self.receipt,source,
                   read_audit(self.root/"corporate-audit.db",at),at))
        self.report_path.write_text(json.dumps(r))
    def valuation(self,at):
        s=snapshot()
        s.update(checked_utc=at.isoformat(),session_close_utc=(at+timedelta(hours=2)).isoformat(),
                 fx_date=(at.date()-timedelta(days=1)).isoformat())
        s["quotes"]={"KO":dict(s["quotes"]["KO"],observed_at=at.isoformat())}
        result=mark(self.root,lambda _:s,lambda:at)
        self.assertEqual(result["state"],"valued")
        export_panel(self.root,result,result)
    def fetch(self,url):
        self.calls.append(url)
        return {"table":"A","code":"USD","rates":[{"effectiveDate":"2026-12-14","mid":"4.00"}]}
    def workflow(self,at,request=None,scenario=SCENARIO):
        return run(self.report_path,self.root,at,scenario=scenario,request=request or self.fetch)
    def test_pending_no_fx_or_credits(self):
        self.report(AT);self.valuation(AT)
        r=self.workflow(AT)
        self.assertEqual(r["state"],"waiting_payable_date")
        self.assertEqual(r["sandbox_entry_count"],0)
        self.assertEqual(self.calls,[])
    def test_due_end_to_end_and_no_source_writes(self):
        self.report(self.due);self.valuation(self.due)
        paths=[self.root/"global-paper.db",self.root/"global.json",self.report_path]
        before=[p.read_bytes() for p in paths]
        r=self.workflow(self.due)
        self.assertEqual(r["state"],"rehearsal_completed")
        self.assertEqual(r["sandbox_inserted"],4)
        self.assertEqual(r["replay_inserted"],0)
        self.assertEqual(r["sandbox_entry_count"],4)
        self.assertEqual(r["modeled_dividend_pln"],"36.00")
        self.assertEqual(r["modeled_polish_tax_reserve_pln"],"1.64")
        self.assertEqual(len(self.calls),1)
        for a in r["accounts"]:
            self.assertEqual(D(a["modeled_equity_after_reserve_pln"])-D(a["price_only_equity_pln"]),
                             D(0) if a["account"]=="E:global" else D("8.59"))
        for flag in ("cash_posting_allowed","rebalance_unlock_allowed","payment_confirmed","accounting_enabled"):
            self.assertFalse(r[flag])
        self.assertEqual([p.read_bytes() for p in paths],before)
    def test_frozen_no_fx(self):
        self.report(AT)
        self.report(self.due,feed());self.valuation(self.due)
        r=self.workflow(self.due)
        self.assertEqual(r["state"],"review_required")
        self.assertEqual(self.calls,[])
        self.assertEqual(r["sandbox_entry_count"],0)
    def test_missing_fx_blocks(self):
        self.report(self.due);self.valuation(self.due)
        with self.assertRaises(ValueError):
            self.workflow(self.due,lambda _:{"table":"A","code":"USD","rates":[]})
    def test_stale_mark_blocks_before_fx(self):
        self.report(self.due);self.valuation(self.due)
        with self.assertRaises(ValueError):
            self.workflow(self.due+timedelta(minutes=11))
        self.assertEqual(self.calls,[])
    def test_explicit_scenario_required(self):
        self.report(self.due);self.valuation(self.due)
        with self.assertRaises(ValueError):
            self.workflow(self.due,scenario="ike")
        self.assertEqual(self.calls,[])
    def test_quantity_mismatch_blocks_before_fx(self):
        self.report(self.due);self.valuation(self.due)
        r=json.loads(self.report_path.read_text())
        e=r["events"][0]
        e.update(quantity="10",gross_usd="5.30")
        r["accounts"][e["account"]]["due_unreconciled_gross_usd"]="5.30"
        self.report_path.write_text(json.dumps(r))
        with self.assertRaises(ValueError):
            self.workflow(self.due)
        self.assertEqual(self.calls,[])
