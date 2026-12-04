import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from datetime import timedelta
from global_agent.alpaca_data import NY
from global_agent.dividend_persistence import PersistentSandboxJournal
from global_agent.dividend_register import record as register
from global_agent.dividend_verified import verified
from global_agent.corporate_audit import record
from global_agent.rebalance_preview import read_audit
from test_dividend_verified import declaration,feed,opening,AT,NOW

class DividendPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.receipt=opening(self.root)
        self.before=(self.root/"global-paper.db").read_bytes()
        self.due=NOW+timedelta(days=18)
        r=feed(declaration())
        record(self.root,r,self.due)
        self.report=register(self.root,verified(self.receipt,r,
                        read_audit(self.root/"corporate-audit.db",self.due),self.due))
        self.inputs=dict(fx_date=(self.due.astimezone(NY).date()-timedelta(days=1)).isoformat(),
                         fx_available_at=(self.due-timedelta(days=1)).isoformat(),
                         pln_per_usd="4",withholding_fraction="0.15")

    def test_restart_and_idempotency(self):
        j=PersistentSandboxJournal.create(self.root)
        try:
            self.assertEqual(j.apply(self.report,self.due,**self.inputs)["inserted"],4)
            path=j.path
        finally:
            j.close()
        j=PersistentSandboxJournal.reopen(path)
        try:
            r=j.apply(self.report,self.due,**self.inputs)
            self.assertEqual(r["inserted"],0)
            self.assertEqual(r["total_entries"],4)
            self.assertEqual(r["modeled_net_pln"],"36.00")
            self.assertFalse(r["cash_posting_allowed"])
        finally:
            j.close()
        self.assertEqual((self.root/"global-paper.db").read_bytes(),self.before)

    def test_append_only(self):
        j=PersistentSandboxJournal.create(self.root)
        self.addCleanup(j.close)
        j.apply(self.report,self.due,**self.inputs)
        for query in ("DELETE FROM credits","UPDATE credits SET payload='bad'"):
            with self.assertRaises(sqlite3.IntegrityError):
                with j.db:
                    j.db.execute(query)
        self.assertEqual(len(j.rows()),4)

    def test_conflict_after_reopen(self):
        j=PersistentSandboxJournal.create(self.root)
        path=j.path
        try:
            j.apply(self.report,self.due,**self.inputs)
        finally:
            j.close()
        j=PersistentSandboxJournal.reopen(path)
        self.addCleanup(j.close)
        with self.assertRaises(ValueError):
            j.apply(self.report,self.due,**dict(self.inputs,withholding_fraction="0.10"))
        self.assertEqual(len(j.rows()),4)

    def test_atomic_batch(self):
        j=PersistentSandboxJournal.create(self.root)
        self.addCleanup(j.close)
        j.db.execute("CREATE TEMP TRIGGER fail_second BEFORE INSERT ON credits WHEN (SELECT count(*) FROM credits)>0 BEGIN SELECT RAISE(ABORT,'Test failure'); END")
        with self.assertRaises(sqlite3.IntegrityError):
            j.apply(self.report,self.due,**self.inputs)
        self.assertEqual(j.rows(),[])
        j.db.execute("DROP TRIGGER fail_second")
        self.assertEqual(j.apply(self.report,self.due,**self.inputs)["inserted"],4)

    def test_reject_live_ledger(self):
        with self.assertRaises(ValueError):
            PersistentSandboxJournal.reopen(self.root/"global-paper.db")
        self.assertEqual((self.root/"global-paper.db").read_bytes(),self.before)

    def test_reject_incorrect_permissions(self):
        j=PersistentSandboxJournal.create(self.root)
        path=j.path
        j.close()
        path.chmod(0o644)
        with self.assertRaises(ValueError):
            PersistentSandboxJournal.reopen(path)

    def test_reject_wrong_database_identity(self):
        root=Path(tempfile.mkdtemp(prefix="gta-dividend-sandbox-",dir=self.root))
        path=root/"simulated-dividends.db"
        db=sqlite3.connect(path)
        db.execute("CREATE TABLE unrelated(id INTEGER)")
        db.close()
        path.chmod(0o600)
        with self.assertRaises(ValueError):
            PersistentSandboxJournal.reopen(path)
