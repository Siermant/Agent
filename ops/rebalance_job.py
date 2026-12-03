"""Scheduled read-only rebalance proposals. No orders or ledger modifications."""
import json
import os
import tempfile
from pathlib import Path
from datetime import datetime,timezone,timedelta
from global_agent.alpaca_data import NY,client as bars_client
from global_agent.equity_data import moment
from global_agent.equity_job import credentials
from global_agent.equity_quotes import clients,qualify,SYMBOLS,quote_delay
from global_agent.equity_expand import asset_client
from global_agent.equity_preflight import calendar_client
from global_agent.corporate_actions import scan,client as corporate_client
from global_agent.global_preview import preview
from global_agent.global_paper_initial import validate
from global_agent.rebalance_preview import (FLAGS,COOLDOWN,read_state,read_audit,
    event_blocks,required_symbols,propose)
from ops.snapshot_dividend_inputs import SOURCES,copy_one

def export(root,payload):
    root=Path(root).resolve(strict=True)
    data=json.dumps(payload,allow_nan=False,ensure_ascii=True).encode()
    if len(data)>256*1024:raise ValueError('Oversized rebalance report')
    name=None
    try:
        with tempfile.NamedTemporaryFile(dir=root,delete=False) as f:
            name=Path(f.name);f.write(data);f.flush()
            os.fchmod(f.fileno(),0o644);os.fsync(f.fileno())
        os.replace(name,root/'rebalance.json')
    finally:
        if name is not None:name.unlink(missing_ok=True)

def job(key,secret,*,sources=SOURCES,clock=lambda:datetime.now(timezone.utc),
        audit_scan=None,plan_scan=None,quote_scan=None):
    with tempfile.TemporaryDirectory(prefix='gta-rebalance-inputs-') as tmp:
        tmp=Path(tmp)
        for src in sources:copy_one(src,tmp/src.name)
        receipt,h=read_state(tmp/'global-paper.db')
        if (receipt.get('one_time_initial_only') is not True or receipt.get('simulated') is not True
            or receipt.get('rebalance_enabled') is not False):
            raise ValueError('Expected initial-only simulation')
        now=clock()
        opened=moment(receipt['generated_utc'])
        if opened>now:raise ValueError('Invalid opening chronology')
        delay=quote_delay(receipt['quote_source'])
        if receipt.get('quote_delay_seconds',0)!=delay:
            raise ValueError('Invalid receipt delay')
        base=dict(FLAGS,checked_utc=now.isoformat(),earliest_review_utc=(opened+COOLDOWN).isoformat(),
                  quote_source=receipt['quote_source'],quote_delay_seconds=delay)
        if now<opened+COOLDOWN:
            return dict(base,state='cooldown')
        audit=read_audit(tmp/'corporate-audit.db',now)
        if now-moment(audit['checked_utc'])>timedelta(hours=6):
            return dict(base,state='audit_stale')
        today=now.astimezone(NY).date()
        if audit_scan is None:
            audit_scan=lambda:scan(corporate_client(key,secret),SYMBOLS,today-timedelta(days=60),today+timedelta(days=30))
        blocks=event_blocks(audit_scan(),audit,opened.astimezone(NY).date(),today)
        if plan_scan is None:
            plan_scan=lambda:preview(asset_client(key,secret),calendar_client(key,secret),bars_client(key,secret))
        plan=plan_scan()
        selected=required_symbols(h,validate(plan,clock()))
        feed='delayed_sip' if delay==900 else 'iex'
        if quote_scan is None:
            quote_scan=lambda symbols:qualify(*clients(key,secret,symbols=symbols,feed=feed),
                                      symbols=symbols,feed=feed,include_quotes=True)
        snapshot=quote_scan(selected)
        now=clock()
        if now.astimezone(NY).date()!=today:raise ValueError('Date changed during preview')
        if not timedelta(0)<=now-moment(audit['checked_utc'])<=timedelta(hours=6):
            return dict(base,state='audit_stale',checked_utc=now.isoformat())
        if not snapshot['ready']:
            return dict(base,state=snapshot['state'],checked_utc=now.isoformat(),corporate_blocks=blocks)
        result=propose(receipt,h,plan,snapshot,blocks,now)
        result.update(earliest_review_utc=base['earliest_review_utc'],audit_checked_utc=audit['checked_utc'])
        return result

def main():
    os.umask(0o077)
    cache=Path(os.environ['CACHE_DIRECTORY'])
    if cache!=Path('/var/cache/gta-rebalance-export'):
        raise SystemExit('Unexpected cache directory')
    try:
        key,secret=credentials(os.environ['CREDENTIALS_DIRECTORY'])
        result=job(key,secret)
        export(cache,result)
        print(json.dumps(result,indent=2,allow_nan=False))
    except Exception as exc:
        result=dict(FLAGS,state='failed',checked_utc=datetime.now(timezone.utc).isoformat(),error_type=type(exc).__name__)
        export(cache,result)
        print(json.dumps(result))
        raise SystemExit(1)
if __name__=='__main__':main()
