"""Scheduled private snapshots, dividend register review, and atomic local report.
Scheduled readers use standalone owner-published copies; no trading or cash posting.
"""
import json
import os
import tempfile
from pathlib import Path
from datetime import datetime,timezone,timedelta
from global_agent.alpaca_data import NY
from global_agent.equity_job import credentials
from global_agent.equity_quotes import SYMBOLS
from global_agent.corporate_actions import scan,client
from global_agent.global_paper_initial import read_existing,IDS
from global_agent.global_paper_mark import read_holdings
from global_agent.rebalance_preview import read_audit
from global_agent.dividend_verified import verified
from global_agent.dividend_register import FLAGS,record
from global_agent.dividend_discovery import discover
from global_agent.equity_data import moment
from ops.snapshot_dividend_inputs import SOURCES,copy_inputs

MAX_REPORT=256*1024

def export(root,payload,filename='dividends.json'):
    root=Path(root).resolve(strict=True)
    if filename not in ('dividends.json','dividend-candidates.json'):
        raise ValueError('Unexpected dividend export filename')
    data=json.dumps(payload,allow_nan=False,ensure_ascii=True).encode()
    if len(data)>MAX_REPORT:
        raise ValueError('Dividend report exceeds limit')
    name=None
    try:
        with tempfile.NamedTemporaryFile(dir=root,delete=False) as f:
            name=Path(f.name)
            f.write(data)
            f.flush()
            os.fchmod(f.fileno(),0o644)
            os.fsync(f.fileno())
        os.replace(name,root/filename)
    finally:
        if name is not None:name.unlink(missing_ok=True)

def job(root,request,*,sources=SOURCES,clock=lambda:datetime.now(timezone.utc),candidate_directory=None):
    root=Path(root).resolve(strict=True)
    db=root/'dividend-register.db'
    if not db.is_file() or db.is_symlink():
        raise ValueError('Existing register required; never recreate a missing register')
    with tempfile.TemporaryDirectory(prefix='gta-dividend-inputs-') as tmp:
        tmp=Path(tmp)
        copy_inputs(sources,tmp)
        ledger=tmp/'global-paper.db'
        audit_path=tmp/'corporate-audit.db'
        receipt=read_existing(ledger)
        read_holdings(ledger)
        selected=sorted({IDS[f['instrument_id']] for f in receipt['fills']})
        if not selected:
            raise ValueError('No held Global symbols for dividend discovery')
        now=clock()
        audit=read_audit(audit_path,now)
        if not timedelta(0)<=now-moment(audit['checked_utc'])<=timedelta(hours=3):
            raise ValueError('Recent corporate audit required (3h)')
        today=now.astimezone(NY).date()
        report=scan(request,selected,today-timedelta(days=60),today+timedelta(days=30))
        now=clock()
        if now.astimezone(NY).date()!=today:
            raise ValueError('Date changed during scan')
        if not timedelta(0)<=now-moment(audit['checked_utc'])<=timedelta(hours=3):
            raise ValueError('Corporate audit expired during scan')
        verified_report=verified(receipt,report,audit,now)
        candidates=discover(receipt,report,audit,now,verified_report)
        result=record(root,verified_report)
        if candidate_directory is not None:
            export(candidate_directory,candidates,'dividend-candidates.json')
        return result

def main():
    os.umask(0o077)
    cache=None
    try:
        root=Path(os.environ['STATE_DIRECTORY'])
        cache=Path(os.environ['CACHE_DIRECTORY'])
        if root!=Path('/var/lib/gta-dividend-register') or cache!=Path('/var/cache/gta-dividend-export'):
            raise ValueError('Unexpected dedicated service directories')
        key,secret=credentials(os.environ['CREDENTIALS_DIRECTORY'])
        result=job(root,client(key,secret),candidate_directory=cache)
        export(cache,result)
        print(json.dumps({k:v for k,v in result.items() if k!='events'},indent=2,allow_nan=False))
    except Exception as exc:
        failure=dict(FLAGS,state='failed',checked_utc=datetime.now(timezone.utc).isoformat(),
                     error_type=type(exc).__name__)
        if cache==Path('/var/cache/gta-dividend-export'):
            try:
                export(cache,failure)
                export(cache,dict(research_only=True,real_trading=False,
                    accounting_enabled=False,cash_posting_allowed=False,
                    payment_confirmed=False,rebalance_unlock_allowed=False,
                    coverage_guaranteed=False,issuer_verification_automatic=False,
                    state='failed',checked_utc=datetime.now(timezone.utc).isoformat(),
                    error_type=type(exc).__name__),'dividend-candidates.json')
            except Exception:pass
        print(json.dumps(failure))
        raise SystemExit(1)

if __name__=='__main__':main()
