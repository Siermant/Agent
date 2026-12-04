"""Publish an atomic standalone SQLite copy from the owning systemd identity."""
import argparse,fcntl,os,sqlite3,tempfile
from contextlib import closing
from pathlib import Path
from .snapshot_dividend_inputs import copy_one

CONFIG={
 'global':('gta-global-paper','gta-global-input','global-paper.db'),
 'audit':('gta-corporate-audit','gta-audit-input','corporate-audit.db'),
}
MAX_BYTES=64*1024*1024

def snapshot(source,directory):
    source=Path(source);directory=Path(directory)
    if not source.is_file() or source.is_symlink():raise ValueError('Existing database required')
    if not 0<source.stat().st_size<=MAX_BYTES:raise ValueError('Unexpected database size')
    if Path(str(source)+'-wal').exists() and Path(str(source)+'-wal').stat().st_size>MAX_BYTES:
        raise ValueError('Oversized WAL')
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        dest=Path(tmp)/source.name
        copy_one(source,dest)
        if not 0<dest.stat().st_size<=MAX_BYTES:raise ValueError('Oversized snapshot')
        with dest.open('rb') as f:os.fsync(f.fileno())
        os.replace(dest,directory/source.name)
        fd=os.open(directory,os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('kind',choices=CONFIG)
    a=p.parse_args()
    state,cache,name=CONFIG[a.kind]
    root=Path(os.environ['STATE_DIRECTORY'])
    output=Path(os.environ['CACHE_DIRECTORY'])
    if root!=Path('/var/lib')/state or output!=Path('/var/cache')/cache:
        raise SystemExit('Unexpected snapshot directories')
    try:
        # The global opening and marking modules share this same lock.
        if a.kind=='global':
            with (root/'initial.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                snapshot(root/name,output)
        else:snapshot(root/name,output)
        print('SQLite owner snapshot OK:',name)
    except Exception as exc:
        print('SQLite owner snapshot failed:',type(exc).__name__,getattr(exc,'sqlite_errorname',''))
        raise SystemExit(1)
if __name__=='__main__':main()
