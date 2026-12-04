"""Publish only validated paper dividend summaries to private diagnostics.
No ledger access, broker credentials, or remote commands.
"""
import json
import os
import re
from datetime import datetime,timezone,timedelta,date
from decimal import Decimal
from pathlib import Path
from .remote_diag import GitHubSink
from .equity_data import moment
from .alpaca_data import NY

ACCOUNTS={p+':global' for p in 'ABCDE'}
FIELDS=('pending_gross_usd','due_unreconciled_gross_usd','frozen_gross_usd')
FLAGS={'research_only':True,'real_trading':False,'accounting_enabled':False,
       'eligible_for_orders':False,'coverage_guaranteed':False,
       'gross_before_tax':True,'totals_are_not_cash':True,'payment_confirmed':False}
STATES={'issuer_verified_pending_payment':FIELDS[0],
        'issuer_verified_payment_date_reached_unreconciled':FIELDS[1],
        'review_required':FIELDS[2]}

def money(value):
    v=Decimal(str(value))
    if not v.is_finite() or not 0<=v<=100000000:
        raise ValueError('Invalid gross amount')
    return v

def summarize(directory,now):
    base=dict(FLAGS,generated_utc=now.isoformat())
    try:
        p=Path(directory)/'dividends.json'
        with p.open('rb') as f:raw=f.read(262145)
        if len(raw)>262144:raise ValueError('Oversized report')
        r=json.loads(raw)
        if any(type(r.get(k)) is not type(v) or r[k]!=v for k,v in FLAGS.items()):
            raise ValueError('Unexpected safety flags')
        checked=moment(r['checked_utc'])
        if not timedelta(0)<=now-checked<=timedelta(hours=36):
            return dict(base,state='stale',checked_utc=checked.isoformat())
        if r['state']=='failed':
            return dict(base,state='failed',checked_utc=checked.isoformat())
        if r['state']!='entitlement_register':
            raise ValueError('Unexpected report state')
        audit=moment(r['audit_checked_utc'])
        if not timedelta(0)<=checked-audit<=timedelta(hours=3):
            raise ValueError('Invalid audit age')
        if set(r['accounts'])!=ACCOUNTS or not isinstance(r['events'],list) or len(r['events'])>200:
            raise ValueError('Invalid accounts or events')
        totals={a:{k:Decimal(0) for k in FIELDS} for a in ACCOUNTS}
        events=[];seen=set()
        for e in r['events']:
            a=e['account'];ticker=e['ticker'];ex=date.fromisoformat(e['ex_date']);pay=date.fromisoformat(e['payable_date'])
            key=(a,ticker,ex)
            if a not in ACCOUNTS or a=='E:global' or key in seen or not re.fullmatch('[A-Z][A-Z0-9.]{0,9}',ticker) or pay<ex:
                raise ValueError('Invalid entitlement identity')
            seen.add(key)
            state=e['state'];q=money(e['quantity']);rate=money(e['rate_usd']);gross=money(e['gross_usd'])
            if q<=0 or q!=q.to_integral_value() or rate<=0 or gross!=q*rate:
                raise ValueError('Invalid entitlement amount')
            field=STATES[state]
            totals[a][field]+=gross
            events.append(dict(account=a,ticker=ticker,ex_date=ex.isoformat(),payable_date=pay.isoformat(),
                               quantity=str(q),rate_usd=str(rate),gross_usd=str(gross),state=state))
        for a,t in totals.items():
            if {k:money(v) for k,v in r['accounts'][a].items()}!=t:
                raise ValueError('Totals mismatch')
        conflicts=sum(e['state']=='review_required' for e in events)
        if r['registered_entitlements']!=len(events) or r['review_required']!=conflicts:
            raise ValueError('Counts mismatch')
        today=now.astimezone(NY).date()
        for e in events:
            if e['state']=='review_required':
                e['settlement_state']='review_required'
            elif today<date.fromisoformat(e['payable_date']):
                if e['state']!= 'issuer_verified_pending_payment':raise ValueError('Premature due state')
                e['settlement_state']='waiting_payable_date'
            elif e['state']=='issuer_verified_pending_payment':
                e['settlement_state']='refresh_register_required'
            else:
                e['settlement_state']='awaiting_payment_evidence'
        return dict(base,state='entitlement_register',checked_utc=checked.isoformat(),audit_checked_utc=audit.isoformat(),
                    settlement_schema=1,simulation_date=today.isoformat(),cash_posting_allowed=False,
                    tax_return_ready=False,rebalance_unlock_allowed=False,
                    registered_entitlements=len(events),review_required=conflicts,
                    accounts={a:{k:str(v) for k,v in t.items()} for a,t in sorted(totals.items())},events=events)
    except (OSError,ValueError,TypeError,KeyError,ArithmeticError,AttributeError):
        return dict(base,state='unavailable')

def publish(directory,token_path,now=None,sink_factory=GitHubSink):
    # Reuse the existing private-target check, no extra privileges.
    from . import remote_diag
    report=summarize(directory,now or datetime.now(timezone.utc))
    token=Path(token_path).read_text().strip()
    if not token:raise ValueError('Missing token')
    # Only this fixed file is added for this one-shot process.
    remote_diag.FILES['dividends']='dividends.json'
    try:sink_factory(token).send('dividends',report)
    finally:remote_diag.FILES.pop('dividends',None)
    return report

def main():
    try:
        directory='/var/cache/gta-dividend-export'
        token_path=Path(os.environ['CREDENTIALS_DIRECTORY'])/'github-token'
        r=publish(directory,token_path)
        print(json.dumps({k:v for k,v in r.items() if k not in ('events','accounts')},indent=2))
    except Exception as exc:
        print(json.dumps(dict(FLAGS,state='publish_failed',error_type=type(exc).__name__)))
        raise SystemExit(1)
if __name__=='__main__':main()
