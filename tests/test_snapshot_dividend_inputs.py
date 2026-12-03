import sqlite3
import tempfile
import unittest
from pathlib import Path
from contextlib import closing
from ops.snapshot_dividend_inputs import copy_one

class SnapshotDividendInputsTests(unittest.TestCase):
    def test_backup_copies_committed_wal_and_preserves_source(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);src=root/'source.db';dst=root/'snapshot.db'
            with closing(sqlite3.connect(src)) as db:
                db.execute('PRAGMA journal_mode=WAL')
                db.execute('PRAGMA wal_autocheckpoint=0')
                db.execute('CREATE TABLE t(v INTEGER)')
                db.execute('INSERT INTO t VALUES(3)')
                db.commit()
                copy_one(src,dst)
                with closing(sqlite3.connect(dst)) as read:
                    self.assertEqual(read.execute('SELECT v FROM t').fetchall(),[(3,)])
                    self.assertEqual(read.execute('PRAGMA journal_mode').fetchone()[0],'delete')
                self.assertEqual(dst.stat().st_mode&0o777,0o600)
                self.assertEqual(db.execute('SELECT v FROM t').fetchall(),[(3,)])
                with self.assertRaises(FileExistsError):copy_one(src,dst)
    def test_missing_source_does_not_create_empty_db(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            with self.assertRaises(FileNotFoundError):copy_one(root/'missing',root/'snapshot')
            self.assertFalse((root/'snapshot').exists())
