import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch
from global_agent.dividend_risk import atomic_cycle
from global_agent.dividend_migration import create_cash_schema,fingerprint
from global_agent.global_paper_mark import mark
from global_agent.ledger import Ledger
from global_agent.dividend_register import record as register
from global_agent.dividend_verified import verified
from global_agent.corporate_audit import record
from global_agent.rebalance_preview import read_audit
from test_dividend_verified import opening,feed,declaration,NOW
from test_global_paper_initial import snapshot

class DividendAtomicTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.receipt=opening(self.root)
        self.at=NOW+timedelta(days=18)
        source=feed(declaration())
        record(self.root,source,self.at)
        self.report=register(self.root,verified(self.receipt,source,
                    read_audit(self.root/"corporate-audit.db",self.at),self.at))
        base=self.root/"baseline"
        base.mkdir()
        (base/"global-paper.db").write_bytes((self.root/"global-paper.db").read_bytes())
        s=snapshot()
        s.update(checked_utc=self.at.isoformat(),session_close_utc=(self.at+timedelta(hours=2)).isoformat(),
                 fx_date=(self.at.date()-timedelta(days=1)).isoformat())
        s["quotes"]={"KO":dict(s["quotes"]["KO"],observed_at=self.at.isoformat())}
        self.baseline=mark(base,lambda _:s,lambda:self.at)
        self.db=sqlite3.connect(self.root/"global-paper.db",isolation_level=None)
        self.addCleanup(self.db.close)
        self.db.execute("PRAGMA foreign_keys=ON")
        create_cash_schema(self.db)
        self.before=fingerprint(self.db)

    def fx(self,url):
        return {"table":"A","code":"USD","rates":[{"effectiveDate":"2026-12-14","mid":"4.00"}]}

    def run_cycle(self):
        return atomic_cycle(self.db,self.report,self.at,self.baseline,request=self.fx)

    def test_atomic_success(self):
        cash,rows=self.run_cycle()
        self.assertEqual(cash["new_cash_events"],4)
        self.assertEqual(len(rows),5)
        self.assertEqual(self.db.execute("SELECT count(*) FROM dividend_cash_events").fetchone()[0],4)
        self.assertEqual(fingerprint(self.db)["snapshots"]["rows"],self.before["snapshots"]["rows"]+5)
        self.assertFalse(self.db.in_transaction)

    def test_failure_after_cash_and_first_risk_mark_rolls_back(self):
        original=Ledger._snapshot
        def fail(self,db,row,equity,now):
            if row["id"]=="B:global":
                raise RuntimeError("Injected failure after first risk mark")
            return original(self,db,row,equity,now)
        with patch.object(Ledger,"_snapshot",fail):
            with self.assertRaises(RuntimeError):
                self.run_cycle()
        self.assertEqual(fingerprint(self.db),self.before)
        self.assertEqual(self.db.execute("SELECT count(*) FROM dividend_cash_events").fetchone()[0],0)
        self.assertFalse(self.db.in_transaction)
        self.assertEqual(self.run_cycle()[0]["new_cash_events"],4)

    def test_failure_in_last_snapshot_rolls_back(self):
        self.db.execute("CREATE TEMP TRIGGER fail_last BEFORE INSERT ON snapshots WHEN NEW.account='E:global' BEGIN SELECT RAISE(ABORT,'fixture'); END")
        with self.assertRaises(sqlite3.IntegrityError):
            self.run_cycle()
        self.assertEqual(fingerprint(self.db),self.before)
        self.assertEqual(self.db.execute("SELECT count(*) FROM dividend_cash_events").fetchone()[0],0)

    def test_duplicate_mark_preserves_committed_state(self):
        self.run_cycle()
        before=fingerprint(self.db)
        with self.assertRaises(ValueError):
            self.run_cycle()
        self.assertEqual(fingerprint(self.db),before)
        self.assertEqual(self.db.execute("SELECT count(*) FROM dividend_cash_events").fetchone()[0],4)

    def test_fx_without_writer_lock(self):
        def fetch(url):
            self.assertFalse(self.db.in_transaction)
            with closing(sqlite3.connect(self.root/"global-paper.db",timeout=0,isolation_level=None)) as other:
                other.execute("BEGIN IMMEDIATE")
                other.rollback()
            return self.fx(url)
        cash,rows=atomic_cycle(self.db,self.report,self.at,self.baseline,request=fetch)
        self.assertEqual(cash["new_cash_events"],4)

    def test_concurrent_change_requires_fresh_preflight(self):
        def fetch(url):
            with closing(sqlite3.connect(self.root/"global-paper.db",timeout=0,isolation_level=None)) as other:
                other.execute("UPDATE accounts SET cash='1' WHERE id='A:global'")
            return self.fx(url)
        with self.assertRaisesRegex(ValueError,"State changed"):
            atomic_cycle(self.db,self.report,self.at,self.baseline,request=fetch)
        self.assertEqual(self.db.execute("SELECT count(*) FROM dividend_cash_events").fetchone()[0],0)
        self.assertEqual(self.db.execute("SELECT cash FROM accounts WHERE id='A:global'").fetchone()[0],"1")
        self.assertEqual(fingerprint(self.db)["snapshots"],self.before["snapshots"])
        self.assertFalse(self.db.in_transaction)

    def test_network_failure_leaves_candidate_unchanged(self):
        def fetch(url):
            self.assertFalse(self.db.in_transaction)
            raise TimeoutError("fixture")
        with self.assertRaises(TimeoutError):
            atomic_cycle(self.db,self.report,self.at,self.baseline,request=fetch)
        self.assertEqual(fingerprint(self.db),self.before)
        self.assertEqual(self.db.execute("SELECT count(*) FROM dividend_cash_events").fetchone()[0],0)
        self.assertFalse(self.db.in_transaction)

    def test_report_changed_during_fetch_rejected(self):
        def fetch(url):
            self.report["review_required"]=99
            return self.fx(url)
        with self.assertRaisesRegex(ValueError,"State changed"):
            atomic_cycle(self.db,self.report,self.at,self.baseline,request=fetch)
        self.assertEqual(fingerprint(self.db),self.before)
        self.assertEqual(self.db.execute("SELECT count(*) FROM dividend_cash_events").fetchone()[0],0)
