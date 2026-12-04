"""Prepare private SQLite backup snapshots for sandboxed entitlement analysis."""
import argparse
import os
import sqlite3
import time
import shutil
from contextlib import closing
from pathlib import Path

SOURCES=(Path('/var/cache/private/gta-global-input/global-paper.db'),
         Path('/var/cache/private/gta-audit-input/corporate-audit.db'))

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

def copy_published(source,destination):
    """Copy an atomically published standalone DB without opening the source via SQLite."""
    source=Path(source);destination=Path(destination)
    limit=64*1024*1024
    if source.is_symlink() or source.resolve()==destination.resolve():
        raise ValueError('Invalid published source')
    created=False
    try:
        with source.open('rb') as f:
            st=os.fstat(f.fileno())
            if not 0<st.st_size<=limit or not -5<=time.time()-st.st_mtime<=600:
                raise ValueError('Missing fresh bounded owner snapshot')
            # SQLite header bytes 18 and 19 must be rollback-journal format.
            header=f.read(100)
            if not header.startswith(b'SQLite format 3\x00') or header[18:20]!=b'\x01\x01':
                raise ValueError('Expected standalone SQLite snapshot')
            f.seek(0)
            fd=os.open(destination,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
            created=True
            with os.fdopen(fd,'wb') as out:
                shutil.copyfileobj(f,out,length=1024*1024)
        if destination.stat().st_size!=st.st_size:
            raise ValueError('Snapshot size changed')
        with closing(sqlite3.connect(destination.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
            if db.execute('PRAGMA quick_check').fetchall()!=[('ok',)]:
                raise ValueError('Snapshot integrity check')
    except BaseException:
        if created:destination.unlink(missing_ok=True)
        raise

def copy_inputs(sources,root):
    for src in sources:
        if Path(src) in SOURCES:copy_published(src,root/Path(src).name)
        else:copy_one(src,root/Path(src).name)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    root=a.output.resolve(strict=True)
    if os.geteuid()!=0 or not root.is_dir() or root.stat().st_uid!=0 or root.stat().st_mode&0o077:
        p.error('Root-owned private snapshot directory required')
    os.umask(0o077)
    for src in SOURCES:
        copy_published(src,root/src.name)
        print('Snapshot OK:',src.name)
if __name__=='__main__':
    main()
