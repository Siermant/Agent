"""Prepare private SQLite backup snapshots for sandboxed entitlement analysis."""
import argparse
import os
import sqlite3
from contextlib import closing
from pathlib import Path

SOURCES=(Path('/var/lib/gta-global-paper/global-paper.db'),
         Path('/var/lib/gta-corporate-audit/corporate-audit.db'))

def copy_one(source,destination):
    source=Path(source).resolve(strict=True)
    destination=Path(destination)
    if not source.is_file() or source==destination.resolve():
        raise ValueError('Invalid snapshot source or destination')
    fd=os.open(destination,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    os.close(fd)
    try:
        with closing(sqlite3.connect(source.as_uri()+'?mode=ro',uri=True,timeout=10)) as src:
            with closing(sqlite3.connect(destination)) as dst:
                src.backup(dst,pages=256,sleep=.1)
                if dst.execute('PRAGMA journal_mode=DELETE').fetchone()[0]!='delete':
                    raise RuntimeError('Snapshot journal mode')
                if dst.execute('PRAGMA quick_check').fetchall()!=[('ok',)]:
                    raise RuntimeError('Snapshot integrity check')
    except BaseException:
        destination.unlink(missing_ok=True)
        raise

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    root=a.output.resolve(strict=True)
    if os.geteuid()!=0 or not root.is_dir() or root.stat().st_uid!=0 or root.stat().st_mode&0o077:
        p.error('Root-owned private snapshot directory required')
    os.umask(0o077)
    for src in SOURCES:
        copy_one(src,root/src.name)
        print('Snapshot OK:',src.name)
if __name__=='__main__':
    main()
