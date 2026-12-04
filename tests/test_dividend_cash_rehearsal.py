import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch
from global_agent.dividend_cash_rehearsal import rehearse,post_batch,modeled_batch
from global_agent.dividend_migration import create_cash_schema,fingerprint
from global_agent.dividend_register import record as register
from global_agent.dividend_verified import verified
from global_agent.corporate_audit import record
from global_agent.rebalance_preview import read_audit
from test_dividend_verified import opening,feed,declaration,AT,NOW

class CashRehearsalTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.receipt=opening(self.root)
        self.source=self.root/"global-paper.db"
        self.original=self.source.read_bytes()
        self.due=NOW+timedelta(days=18)
    def report(self,at,source=None):
        source=feed(declaration()) if source is None else source
        record(self.root,source,at)
        return register(self.root,verified(self.receipt,source,
                        read_audit(self.root/"corporate-audit.db",at),at))
    def fx(self,url):
        return {"table":"A","code":"USD","rates":[{"effectiveDate":"2026-12-14","mid":"4.00"}]}
    def run_copy(self,r,at,request=None):
        return rehearse(self.source,r,at,scenario="pl-us-ordinary",request=request or self.fx)
    def test_due_replay_and_original_unchanged(self):
        out=self.run_copy(self.report(self.due),self.due)
        self.assertEqual(out["new_cash_events"],4)
        self.assertEqual(out["replay_inserted"],0)
        self.assertEqual(out["modeled_credit_pln"],"34.36")
        self.assertEqual(out["fills"],4)
        self.assertFalse(out["production_migration"])
        self.assertEqual(self.source.read_bytes(),self.original)
    def test_pending_no_fx(self):
        out=self.run_copy(self.report(AT),AT,lambda _:self.fail("Unexpected FX"))
        self.assertEqual(out["new_cash_events"],0)
        self.assertEqual(out["modeled_credit_pln"],"0.00")
        self.assertEqual(self.source.read_bytes(),self.original)
    def test_frozen_refused(self):
        self.report(AT)
        with self.assertRaises(ValueError):
            self.run_copy(self.report(self.due,feed()),self.due)
    def test_bad_quantity_refused(self):
        r=self.report(self.due)
        e=r["events"][0]
        e.update(quantity="10",gross_usd="5.30")
        r["accounts"][e["account"]]["due_unreconciled_gross_usd"]="5.30"
        with self.assertRaises(ValueError):
            self.run_copy(r,self.due,lambda _:self.fail("Unexpected FX"))
    def test_no_fx_no_credit(self):
        with self.assertRaises(ValueError):
            self.run_copy(self.report(self.due),self.due,lambda _:{"table":"A","code":"USD","rates":[]})
        self.assertEqual(self.source.read_bytes(),self.original)
    def test_atomic_rollback_on_second_insert(self):
        r=self.report(self.due)
        inputs=dict(fx_date="2026-12-14",fx_available_at="2026-12-14T23:00:00+00:00",pln_per_usd="4")
        expected=modeled_batch(r,self.due,inputs)
        # Entirely synthetic fixture, not an installed ledger.
        with closing(sqlite3.connect(self.source,isolation_level=None)) as db:
            original=fingerprint(db)
            noncash=db.execute("SELECT id,initial,peak,day,day_equity,week,week_equity FROM accounts ORDER BY id").fetchall()
            create_cash_schema(db)
            db.execute("CREATE TEMP TRIGGER fail_second BEFORE INSERT ON dividend_cash_events WHEN (SELECT count(*) FROM dividend_cash_events)>0 BEGIN SELECT RAISE(ABORT,'fixture'); END")
            with self.assertRaises(sqlite3.IntegrityError):
                post_batch(db,expected,self.due,original,noncash)
            self.assertEqual(fingerprint(db),original)
            self.assertEqual(db.execute("SELECT count(*) FROM dividend_cash_events").fetchone()[0],0)
    def test_tampered_balance_blocks_replay(self):
        r=self.report(self.due)
        expected=modeled_batch(r,self.due,dict(fx_date="2026-12-14",fx_available_at="2026-12-14T23:00:00+00:00",pln_per_usd="4"))
        with closing(sqlite3.connect(self.source,isolation_level=None)) as db:
            original=fingerprint(db)
            noncash=db.execute("SELECT id,initial,peak,day,day_equity,week,week_equity FROM accounts ORDER BY id").fetchall()
            create_cash_schema(db)
            post_batch(db,expected,self.due,original,noncash)
            db.execute("UPDATE accounts SET cash='1' WHERE id='A:global'")
            with self.assertRaises(ValueError):
                post_batch(db,expected,self.due,original,noncash)
            self.assertEqual(db.execute("SELECT count(*) FROM dividend_cash_events").fetchone()[0],4)
