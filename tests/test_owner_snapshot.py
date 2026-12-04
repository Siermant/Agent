import json,os,sqlite3,tempfile,time,unittest
from contextlib import closing
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch
from ops.owner_snapshot import snapshot
from ops.snapshot_dividend_inputs import copy_published
from global_agent.global_paper_mark import mark,failure_report
from global_agent.global_paper_initial import open_initial
from global_agent.global_panel import summary
from test_global_paper_initial import plan,snapshot as quote_snapshot,NOW
from test_global_paper_mark import new_snapshot

class OwnerSnapshotTests(unittest.TestCase):
    def test_owner_export_copies_wal_and_is_standalone(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);source=root/'source.db';pub=root/'published';pub.mkdir()
            dest=root/'reader.db'
            with closing(sqlite3.connect(source)) as db:
                db.execute('PRAGMA journal_mode=WAL')
                db.execute('PRAGMA wal_autocheckpoint=0')
                db.execute('CREATE TABLE t(v INTEGER)')
                db.execute('INSERT INTO t VALUES(42)')
                db.commit()
                snapshot(source,pub)
                published=pub/source.name
                self.assertEqual(published.stat().st_mode&0o777,0o600)
                self.assertEqual(published.read_bytes()[18:20],b'\x01\x01')
                with patch('ops.snapshot_dividend_inputs.sqlite3.connect',wraps=sqlite3.connect) as c:
                    copy_published(published,dest)
                    self.assertEqual(c.call_count,1)
                    self.assertIn('reader.db?',c.call_args.args[0])
                with closing(sqlite3.connect(dest)) as read:
                    self.assertEqual(read.execute('SELECT v FROM t').fetchall(),[(42,)])
                self.assertFalse(Path(str(published)+'-wal').exists())
                self.assertFalse(Path(str(published)+'-shm').exists())
                self.assertEqual(db.execute('SELECT v FROM t').fetchall(),[(42,)])
    def test_stale_wal_header_and_existing_destination(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);source=root/'source.db';pub=root/'published';pub.mkdir()
            with closing(sqlite3.connect(source)) as db:
                db.execute('PRAGMA journal_mode=WAL')
                db.execute('CREATE TABLE t(v INTEGER)')
                db.commit()
                with self.assertRaises(ValueError):copy_published(source,root/'out.db')
                snapshot(source,pub)
                p=pub/source.name
                dest=root/'out.db';dest.write_bytes(b'keep')
                with self.assertRaises(FileExistsError):copy_published(p,dest)
                self.assertEqual(dest.read_bytes(),b'keep')
                os.utime(p,(time.time()-601,time.time()-601))
                with self.assertRaises(ValueError):copy_published(p,root/'fresh.db')
                self.assertFalse((root/'fresh.db').exists())
    def test_error_retains_previous_mark_and_sqlite_code(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);cache=root/'cache';cache.mkdir()
            open_initial(root,plan(),quote_snapshot(),lambda:NOW)
            at=NOW+timedelta(minutes=5)
            r=mark(root,lambda _:new_snapshot(),lambda:at)
            (root/'valuation.json').write_text(json.dumps(r))
            err=sqlite3.OperationalError('private exception detail')
            err.sqlite_errorname='SQLITE_READONLY_CANTLOCK'
            err.sqlite_errorcode=520
            later=at+timedelta(minutes=5)
            e=failure_report(root,cache,err,'mark',later)
            self.assertEqual(e['sqlite_errorcode'],520)
            self.assertEqual(e['sqlite_errorname'],'SQLITE_READONLY_CANTLOCK')
            self.assertNotIn('private exception detail',json.dumps(e))
            s=summary(cache,later)
            self.assertEqual(s['state'],'failed')
            self.assertFalse(s['fresh'])
            self.assertEqual(s['valued_at'],at.isoformat())
            self.assertEqual(len(s['accounts']),5)
