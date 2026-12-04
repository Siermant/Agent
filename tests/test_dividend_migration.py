import sqlite3
import tempfile
import unittest
from pathlib import Path
from contextlib import closing
from global_agent.dividend_migration import rehearse
from test_dividend_verified import opening

class DividendMigrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        opening(self.root)
        self.source=self.root/"global-paper.db"

    def change(self,sql):
        with closing(sqlite3.connect(self.source)) as db:
            db.execute(sql)
            db.commit()

    def test_full_rehearsal_and_source_unchanged(self):
        before=self.source.read_bytes()
        out=rehearse(self.source)
        self.assertEqual(out["state"],"migration_rehearsal_ok")
        self.assertEqual(out["fills"],4)
        self.assertEqual(out["accounts"],5)
        self.assertEqual(out["original_tables_preserved"],5)
        self.assertEqual(out["new_cash_events"],0)
        self.assertFalse(out["production_migration"])
        self.assertEqual(self.source.read_bytes(),before)

    def test_cash_mismatch(self):
        self.change("UPDATE accounts SET cash='49999' WHERE id='A:global'")
        with self.assertRaises(ValueError):
            rehearse(self.source)

    def test_fill_mismatch(self):
        self.change("UPDATE fills SET fee='99' WHERE account='A:global'")
        with self.assertRaises(ValueError):
            rehearse(self.source)

    def test_position_mismatch(self):
        self.change("UPDATE positions SET qty='9' WHERE account='A:global'")
        with self.assertRaises(ValueError):
            rehearse(self.source)

    def test_unexpected_schema(self):
        self.change("CREATE TABLE unrelated(id INTEGER)")
        with self.assertRaises(ValueError):
            rehearse(self.source)

    def test_non_global_balance_mismatch(self):
        self.change("UPDATE accounts SET cash='1' WHERE id='A:crypto'")
        with self.assertRaises(ValueError):
            rehearse(self.source)
