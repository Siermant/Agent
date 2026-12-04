import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import timedelta
from pathlib import Path
from global_agent.dividend_multiday import rehearse_sequence,cycle
from global_agent.dividend_migration import create_cash_schema,fingerprint
from global_agent.dividend_register import record as register
from global_agent.dividend_verified import verified
from global_agent.corporate_audit import record
from global_agent.rebalance_preview import read_audit
from test_dividend_verified import opening,feed,declaration,AT,NOW

class DividendMultidayTests(unittest.TestCase):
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
    def fx(self,url):
        self.calls.append(url)
        return {"table":"A","code":"USD","rates":[{"effectiveDate":"2026-12-14","mid":"4.00"}]}
    def run_sequence(self,steps,request=None):
        return rehearse_sequence(self.source,steps,scenario="pl-us-ordinary",request=request or self.fx)
    def test_pending_due_next_day_restart(self):
        tomorrow=self.due+timedelta(days=1)
        steps=[(self.report(AT),AT),(self.report(self.due),self.due),
               (self.report(tomorrow),tomorrow)]
        r=self.run_sequence(steps)
        self.assertEqual([x["new_cash_events"] for x in r["cycles"]],[0,4,0])
        self.assertEqual([x["modeled_credit_pln"] for x in r["cycles"]],["0.00","34.36","34.36"])
        self.assertEqual([x["fx_requested"] for x in r["cycles"]],[False,True,False])
        self.assertEqual(len(self.calls),1)
        self.assertEqual(self.source.read_bytes(),self.original)
    def test_next_day_fx_unavailable_does_not_reprice(self):
        def once(url):
            if self.calls:
                self.fail("Historical credit must not request FX")
            return self.fx(url)
        later=self.due+timedelta(days=2)
        r=self.run_sequence([(self.report(self.due),self.due),(self.report(later),later)],once)
        self.assertEqual(r["cycles"][-1]["total_cash_events"],4)
        self.assertEqual(r["cycles"][-1]["modeled_credit_pln"],"34.36")
    def test_frozen_after_post_blocks(self):
        later=self.due+timedelta(minutes=1)
        with self.assertRaises(ValueError):
            self.run_sequence([(self.report(self.due),self.due),(self.report(later,feed()),later)])
        self.assertEqual(self.source.read_bytes(),self.original)
    def test_backwards_clock(self):
        r=self.report(self.due)
        with self.assertRaises(ValueError):
            self.run_sequence([(r,self.due),(r,self.due-timedelta(seconds=1))])
    def test_stale_report(self):
        r=self.report(self.due)
        with self.assertRaises(ValueError):
            self.run_sequence([(r,self.due),(r,self.due+timedelta(hours=37))])
    def prepared(self):
        db=sqlite3.connect(self.source,isolation_level=None)
        self.addCleanup(db.close)
        original=fingerprint(db)
        noncash=db.execute("SELECT id,initial,peak,day,day_equity,week,week_equity FROM accounts ORDER BY id").fetchall()
        create_cash_schema(db)
        cycle(db,self.report(self.due),self.due,original,noncash,request=self.fx)
        return db,original,noncash
    def test_tampered_balance(self):
        db,original,noncash=self.prepared()
        db.execute("UPDATE accounts SET cash='1' WHERE id='A:global'")
        later=self.due+timedelta(days=1)
        with self.assertRaises(ValueError):
            cycle(db,self.report(later),later,original,noncash,request=self.fx)
        self.assertEqual(len(self.calls),1)
    def test_tampered_payload(self):
        db,original,noncash=self.prepared()
        db.execute("DROP TRIGGER dividend_cash_events_no_update")
        db.execute("UPDATE dividend_cash_events SET payload='{}' WHERE account='A:global'")
        later=self.due+timedelta(days=1)
        with self.assertRaises(ValueError):
            cycle(db,self.report(later),later,original,noncash,request=self.fx)
        self.assertEqual(len(self.calls),1)
