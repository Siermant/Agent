"""Independent forward paper experiment. No production data, orders or secrets.
A single atomic archive commits all independent simulated ledgers together.
Core baseline and gated cohorts share the same actual quote snapshot and FX.
The optional expanded cohort is skipped if its own history/quotes are incomplete.
"""
import argparse
import fcntl
import json
import os
import sqlite3
import tempfile
import zipfile
from contextlib import closing,contextmanager
from datetime import datetime,timezone,timedelta
from decimal import Decimal as D
from pathlib import Path
from .ledger import Ledger,positive
from .market import fetch,MAX_AGE
from .paper_live import PaperRunner,UNIVERSE,ALL_UNIVERSE
from .history import fetch_fx,fetch_symbol,prior_rate
from .backtest import WARMUP,signal

COHORTS={'core_baseline':(UNIVERSE,'none'),'core_btc_gate':(UNIVERSE,'btc_trend'),
         'expanded_btc_gate':(ALL_UNIVERSE,'btc_trend')}
FLAGS={'real_trading':False,'research_only':True,'simulated':True,
       'eligible_for_orders':False,'risk_limits_changed':False,
       'separate_experimental_capital':True}
MAX_DB=16*1024*1024
MAX_REPORT=256*1024
STATE='shadow-state.zip'

@contextmanager
def lock(root):
    with (root/'shadow.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield

def snapshot_db(source,target):
    with closing(sqlite3.connect(source.as_uri()+'?mode=ro',uri=True)) as a:
        with closing(sqlite3.connect(target)) as b:
            a.backup(b)
            if b.execute('PRAGMA journal_mode=DELETE').fetchone()[0]!='delete':
                raise ValueError('Snapshot journal mode')
            if b.execute('PRAGMA quick_check').fetchall()!=[('ok',)]:
                raise ValueError('Snapshot integrity')
    if target.stat().st_size>MAX_DB:
        raise ValueError('Shadow ledger exceeds bound')

def read_state(root,tmp):
    archive=root/STATE
    if not archive.is_file() or archive.is_symlink():
        raise ValueError('Existing shadow state required; explicit initialization only')
    expected={'report.json',*(k+'.db' for k in COHORTS)}
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        if len(names)!=len(expected) or set(names)!=expected:
            raise ValueError('Unexpected shadow archive')
        for n in names:
            if z.getinfo(n).file_size>(MAX_REPORT if n=='report.json' else MAX_DB):
                raise ValueError('Oversized shadow member')
            data=z.read(n)
            (tmp/n).write_bytes(data)
    report=json.loads((tmp/'report.json').read_text())
    if report.get('schema')!=1 or any(report.get(k) is not v for k,v in FLAGS.items()):
        raise ValueError('Unexpected shadow state flags')
    for k in COHORTS:
        with closing(sqlite3.connect((tmp/(k+'.db')).as_uri()+'?mode=ro',uri=True)) as db:
            if db.execute('PRAGMA quick_check').fetchall()!=[('ok',)]:
                raise ValueError('Corrupt ledger')
            if db.execute("SELECT count(*) FROM accounts").fetchone()[0]!=15:
                raise ValueError('Unexpected account count')
    return report

def atomic_write(root,name,data,mode):
    tmp=None
    try:
        with tempfile.NamedTemporaryFile(dir=root,delete=False) as f:
            tmp=Path(f.name)
            f.write(data);f.flush();os.fchmod(f.fileno(),mode);os.fsync(f.fileno())
        os.replace(tmp,root/name)
        fd=os.open(root,os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)
    finally:
        if tmp is not None:tmp.unlink(missing_ok=True)

def commit(root,tmp,report):
    raw=json.dumps(report,allow_nan=False).encode()
    if len(raw)>MAX_REPORT:raise ValueError('Oversized shadow report')
    bundle=tmp/'next.zip'
    with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for k in COHORTS:
            target=tmp/(k+'.snapshot')
            snapshot_db(tmp/(k+'.db'),target)
            z.write(target,k+'.db')
        z.writestr('report.json',raw)
    atomic_write(root,STATE,bundle.read_bytes(),0o600)

def initialize(root,now):
    with lock(root):
        if (root/STATE).exists():raise FileExistsError('Shadow already initialized')
        with tempfile.TemporaryDirectory() as t:
            tmp=Path(t)
            for k in COHORTS:Ledger(tmp/(k+'.db'))
            report=dict(FLAGS,schema=1,state='initialized',started_utc=now.isoformat(),
                        checked_utc=now.isoformat(),cohorts={})
            commit(root,tmp,report)
            return report

def context(day):
    start=day-timedelta(days=WARMUP);end=day-timedelta(days=1)
    rates=fetch_fx(start,end);ordered=sorted(rates)
    fx_date,fx=prior_rate(day,rates,ordered)
    closes={};missing=[]
    for s in ALL_UNIVERSE:
        try:
            rows=fetch_symbol(s,start,end)
            values=[c*prior_rate(d,rates,ordered)[1] for d,(_,c) in sorted(rows.items())]
            if len(values)!=WARMUP:raise ValueError('Missing closed history')
            closes[s]=[positive(x) for x in values]
        except Exception:
            if s in UNIVERSE:raise
            missing.append(s)
    return fx_date,fx,closes,missing

class FrozenStore:
    def __init__(self,rows,now):
        self.items={}
        for s,stamp,bid,ask,last in rows:
            if s not in ALL_UNIVERSE or s in self.items:raise ValueError('Unexpected quote')
            t=datetime.fromisoformat(stamp)
            b,a=positive(bid),positive(ask)
            if not timedelta(0)<=now-t<=MAX_AGE or b>a:continue
            self.items[s]=dict(symbol=s,ts=stamp,bid=str(b),ask=str(a),fresh=True)
    def status(self,now):
        return dict(healthy=bool(self.items),quotes=list(self.items.values()))

def account_rows(ledger):
    rows=[]
    for a in ledger.status():
        if not a['account'].endswith(':crypto'):continue
        row=dict(a,positions={s:str(q) for s,q in a['positions'].items()})
        equity=D(a['last_equity_pln'] or a['initial_pln'])
        row['return_pct']=str((equity/D(a['initial_pln'])-1)*100)
        with ledger.tx() as db:
            r=db.execute('SELECT peak FROM accounts WHERE id=?',(a['account'],)).fetchone()
            peak=D(r[0]);row['current_drawdown_pct']=str((1-equity/peak)*100)
            row['peak_blocked']=equity<=peak*D('.90') and a['account'][0]!='E'
            row['cash_peak_lock']=row['peak_blocked'] and not a['positions']
            row['gate_skips']=db.execute("SELECT count(*) FROM paper_decisions WHERE account=? AND result='btc_trend_gate'",(a['account'],)).fetchone()[0] if db.execute("SELECT 1 FROM sqlite_master WHERE name='paper_decisions'").fetchone() else 0
        rows.append(row)
    return rows

def tick(root,*,clock=lambda:datetime.now(timezone.utc),context_source=context,quote_source=fetch):
    with lock(root),tempfile.TemporaryDirectory() as t:
        tmp=Path(t);previous=read_state(root,tmp)
        day=clock().date()
        fx_date,fx,closes,missing=context_source(day)
        raw=quote_source();now=clock()
        if now.date()!=day or not timedelta(0)<day-fx_date<=timedelta(days=7):
            raise ValueError('Invalid day or FX')
        if now<datetime.fromisoformat(previous['checked_utc']):
            raise ValueError('Clock moved backwards')
        store=FrozenStore(raw,now)
        if not set(UNIVERSE)<=set(store.items) or not set(UNIVERSE)<=set(closes):
            raise ValueError('Incomplete core inputs; no cohort changes')
        cohorts={}
        for name,(universe,gate) in COHORTS.items():
            ledger=Ledger(tmp/(name+'.db'),clock=lambda:now)
            absent=sorted(set(universe)-(set(closes)&set(store.items)))
            if absent:
                result='incomplete_inputs'
            else:
                ctx=lambda d,u=universe:(fx_date,fx,{s:closes[s] for s in u})
                result=PaperRunner(ledger,store,ctx,universe,entry_gate=gate).tick()
                if result!='ok':raise ValueError('Unexpected shadow run state')
            cohorts[name]=dict(state=result,universe=list(universe),entry_gate=gate,
                               missing_symbols=absent,accounts=account_rows(ledger))
        report=dict(FLAGS,schema=1,state='shadow_review',started_utc=previous['started_utc'],
                    checked_utc=now.isoformat(),fx_date=fx_date.isoformat(),quote_source='OKX EEA',
                    btc_trend=signal('A',closes['BTC-EUR'],False),
                    cohorts=cohorts)
        commit(root,tmp,report)
        return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--initialize',action='store_true')
    a=p.parse_args()
    os.umask(0o077)
    root=Path(os.environ['STATE_DIRECTORY'])
    cache=Path(os.environ['CACHE_DIRECTORY'])
    if root!=Path('/var/lib/gta-crypto-shadow') or cache!=Path('/var/cache/gta-crypto-shadow-export'):
        raise SystemExit('Unexpected dedicated directories')
    try:
        result=initialize(root,datetime.now(timezone.utc)) if a.initialize else tick(root)
        atomic_write(cache,'shadow.json',json.dumps(result,allow_nan=False).encode(),0o644)
        print(json.dumps(result,allow_nan=False,indent=2))
    except Exception as exc:
        # Keep the last committed archive intact. Failed observation is not a
        # fresh valuation, so expose failure separately rather than stale data.
        failure=dict(FLAGS,state='failed',checked_utc=datetime.now(timezone.utc).isoformat(),
                     error_type=type(exc).__name__)
        atomic_write(cache,'shadow.json',json.dumps(failure).encode(),0o644)
        print(json.dumps(failure))
        raise SystemExit(1)
if __name__=='__main__':main()
