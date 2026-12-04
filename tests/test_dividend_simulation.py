import tempfile
import unittest
from pathlib import Path
from datetime import timedelta
from global_agent.alpaca_data import NY
from global_agent.dividend_simulation import SimulationJournal
from global_agent.dividend_register import record as register
from global_agent.dividend_verified import verified
from global_agent.corporate_audit import record
from global_agent.rebalance_preview import read_audit
from test_dividend_verified import declaration,feed,opening,AT,NOW

class DividendSimulationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.receipt=opening(self.root)
        self.before=(self.root/"global-paper.db").read_bytes()
        self.feed=feed(declaration())
        self.due=NOW+timedelta(days=18)
        self.journal=SimulationJournal()
        self.addCleanup(self.journal.close)

    def report(self,at,source=None):
        source=self.feed if source is None else source
        record(self.root,source,at)
        return register(self.root,verified(self.receipt,source,
                        read_audit(self.root/"corporate-audit.db",at),at))

    def inputs(self,at):
        d=at.astimezone(NY).date()-timedelta(days=1)
        return dict(fx_date=d.isoformat(),fx_available_at=(at-timedelta(days=1)).isoformat(),
                    pln_per_usd="4.00",withholding_fraction="0.15")

    def test_pending_not_credited(self):
        result=self.journal.apply(self.report(AT),AT,**self.inputs(AT))
        self.assertEqual(result["total_entries"],0)

    def test_due_and_repeat(self):
        report=self.report(self.due)
        result=self.journal.apply(report,self.due,**self.inputs(self.due))
        self.assertEqual(result["inserted"],4)
        self.assertEqual(result["modeled_net_pln"],"36.00")
        self.assertEqual(result["entries"][0]["modeled_withholding_usd"],"0.40")
        self.assertEqual(result["entries"][0]["net_usd"],"2.25")
        again=self.journal.apply(report,self.due,**self.inputs(self.due))
        self.assertEqual(again["inserted"],0)
        self.assertEqual(again["total_entries"],4)
        self.assertFalse(again["cash_posting_allowed"])
        self.assertFalse(again["payment_confirmed"])
        self.assertFalse(again["rebalance_unlock_allowed"])
        self.assertEqual((self.root/"global-paper.db").read_bytes(),self.before)

    def test_conflicting_policy(self):
        report=self.report(self.due)
        args=self.inputs(self.due)
        self.journal.apply(report,self.due,**args)
        args["withholding_fraction"]="0.10"
        with self.assertRaises(ValueError):
            self.journal.apply(report,self.due,**args)
        self.assertEqual(len(self.journal.rows()),4)

    def test_future_fx(self):
        report=self.report(self.due)
        args=self.inputs(self.due)
        args["fx_available_at"]=(self.due+timedelta(seconds=1)).isoformat()
        with self.assertRaises(ValueError):
            self.journal.apply(report,self.due,**args)
        self.assertEqual(self.journal.rows(),[])

    def test_same_day_fx(self):
        report=self.report(self.due)
        args=self.inputs(self.due)
        args["fx_date"]=self.due.astimezone(NY).date().isoformat()
        with self.assertRaises(ValueError):
            self.journal.apply(report,self.due,**args)

    def test_invalid_tax(self):
        report=self.report(self.due)
        args=self.inputs(self.due)
        args["withholding_fraction"]="1.01"
        with self.assertRaises(ValueError):
            self.journal.apply(report,self.due,**args)

    def test_frozen_never_credited(self):
        self.report(AT)
        later=self.due
        report=self.report(later,feed())
        result=self.journal.apply(report,later,**self.inputs(later))
        self.assertEqual(result["total_entries"],0)

    def test_existing_credit_then_frozen(self):
        report=self.report(self.due)
        self.journal.apply(report,self.due,**self.inputs(self.due))
        later=self.due+timedelta(minutes=1)
        report=self.report(later,feed())
        with self.assertRaises(ValueError):
            self.journal.apply(report,later,**self.inputs(later))
        self.assertEqual(len(self.journal.rows()),4)
