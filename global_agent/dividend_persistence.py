"""Persistent test-only dividend journal in a private, dedicated sandbox.

No production ledger path, network, CLI, actual payment or risk release.
"""
import os
import sqlite3
import stat
import tempfile
from pathlib import Path
from .dividend_simulation import SimulationJournal

APP_ID = 0x47544456
VERSION = 1
PREFIX = "gta-dividend-sandbox-"
FILENAME = "simulated-dividends.db"

class PersistentSandboxJournal(SimulationJournal):
    """Reuse the tested settlement model, adding persistence and write locking."""

    @classmethod
    def create(cls, parent=None):
        root = Path(tempfile.mkdtemp(prefix=PREFIX, dir=parent)).resolve()
        path = root / FILENAME
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
        obj = cls.__new__(cls)
        obj.path = path
        obj.db = sqlite3.connect(path.as_uri()+"?mode=rw", uri=True, timeout=5)
        try:
            obj.db.execute("PRAGMA journal_mode=DELETE")
            obj.db.execute("PRAGMA synchronous=FULL")
            obj.db.execute("PRAGMA application_id="+str(APP_ID))
            obj.db.execute("PRAGMA user_version="+str(VERSION))
            obj.db.execute("CREATE TABLE credits(id TEXT PRIMARY KEY, payload TEXT NOT NULL, recorded_at TEXT NOT NULL)")
            obj.db.execute("CREATE TRIGGER credits_no_update BEFORE UPDATE ON credits BEGIN SELECT RAISE(ABORT,'Append only'); END")
            obj.db.execute("CREATE TRIGGER credits_no_delete BEFORE DELETE ON credits BEGIN SELECT RAISE(ABORT,'Append only'); END")
            obj.db.commit()
            return obj
        except BaseException:
            obj.db.close()
            raise

    def __init__(self):
        raise TypeError("Use create() or reopen() for a dedicated sandbox")

    @classmethod
    def reopen(cls, path):
        path = Path(path).absolute()
        if (path.name != FILENAME or not path.parent.name.startswith(PREFIX)
                or path != path.resolve(strict=True)):
            raise ValueError("Dedicated sandbox path required")
        for p,mode,kind in ((path.parent,0o700,stat.S_ISDIR),(path,0o600,stat.S_ISREG)):
            s = p.stat()
            if (not kind(s.st_mode) or stat.S_IMODE(s.st_mode)!=mode
                    or s.st_uid!=os.geteuid()):
                raise ValueError("Unexpected sandbox ownership or mode")
        with path.open("rb") as f:
            header=f.read(100)
        if (len(header)!=100 or header[:16]!=b"SQLite format 3\x00"
                or int.from_bytes(header[68:72],"big")!=APP_ID):
            raise ValueError("Not a dividend sandbox database")
        obj=cls.__new__(cls)
        obj.path=path
        obj.db=sqlite3.connect(path.as_uri()+"?mode=rw",uri=True,timeout=5)
        try:
            if (obj.db.execute("PRAGMA application_id").fetchone()[0]!=APP_ID
                    or obj.db.execute("PRAGMA user_version").fetchone()[0]!=VERSION
                    or obj.db.execute("PRAGMA quick_check").fetchall()!=[("ok",)]
                    or obj.db.execute("PRAGMA journal_mode").fetchone()[0]!="delete"):
                raise ValueError("Invalid sandbox database")
            objects=set(obj.db.execute("SELECT type,name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'"))
            if objects!={("table","credits"),("trigger","credits_no_update"),("trigger","credits_no_delete")}:
                raise ValueError("Unexpected sandbox schema")
            obj.db.execute("PRAGMA synchronous=FULL")
            return obj
        except BaseException:
            obj.db.close()
            raise

    def apply(self, report, now, **inputs):
        # Serialize reading existing credits and adding the entire batch.
        self.db.execute("BEGIN IMMEDIATE")
        try:
            return super().apply(report,now,**inputs)
        except BaseException:
            self.db.rollback()
            raise
