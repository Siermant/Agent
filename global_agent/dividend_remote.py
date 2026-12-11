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


CANDIDATE_FLAGS={'research_only':True,'real_trading':False,'accounting_enabled':False,
       'cash_posting_allowed':False,'payment_confirmed':False,
       'rebalance_unlock_allowed':False,'coverage_guaranteed':False,
       'issuer_verification_automatic':False}
CANDIDATE_STATES={'issuer_verified_pending_payment','issuer_verified_payment_date_reached_unreconciled',
                  'issuer_verified_forecast','issuer_evidence_required','review_required'}

def summarize_candidates(directory,now):
    base=dict(CANDIDATE_FLAGS,generated_utc=now.isoformat())
    try:
        p=Path(directory)/'dividend-candidates.json'
        with p.open('rb') as f:raw=f.read(524289)
        if len(raw)>524288:raise ValueError('Oversized candidate report')
        r=json.loads(raw)
        if any(type(r.get(k)) is not type(v) or r[k]!=v for k,v in CANDIDATE_FLAGS.items()):
            raise ValueError('Unexpected candidate safety flags')
        checked=moment(r['checked_utc'])
        if not timedelta(0)<=now-checked<=timedelta(hours=36):
            return dict(base,state='stale',checked_utc=checked.isoformat())
        if r.get('state')=='failed':
            return dict(base,state='failed',checked_utc=checked.isoformat())
        audit=moment(r['audit_checked_utc'])
        if not timedelta(0)<=checked-audit<=timedelta(hours=3):
            raise ValueError('Invalid candidate audit age')
        if r.get('state')!='candidate_review' or r.get('schema')!=1:
            raise ValueError('Unexpected candidate report')
        held=r.get('held_symbols')
        if (r.get('source')!='alpaca_corporate_actions' or not isinstance(held,list)
            or held!=sorted(set(held)) or any(not isinstance(s,str) or not re.fullmatch('[A-Z][A-Z0-9.]{0,9}',s) for s in held)):
            raise ValueError('Invalid candidate source or symbols')
        if not isinstance(r['events'],list) or len(r['events'])>500:
            raise ValueError('Invalid candidate list')
        events=[];seen=set();unique=set()
        for e in r['events']:
            a=e['account'];ticker=e['ticker'];state=e['verification_state']
            if a not in ACCOUNTS or a=='E:global' or not re.fullmatch('[A-Z][A-Z0-9.]{0,9}',ticker):
                raise ValueError('Invalid candidate identity')
            key=e['candidate_key']
            if not re.fullmatch('[a-f0-9]{64}',key) or (a,ticker,key) in seen:
                raise ValueError('Duplicate or invalid candidate key')
            seen.add((a,ticker,key));unique.add(key)
            q=money(e['quantity'])
            if q<=0 or q!=q.to_integral_value():raise ValueError('Invalid candidate quantity')
            dates={k:e.get(k) for k in ('ex_date','record_date','payable_date','process_date')}
            parsed={k:date.fromisoformat(v) for k,v in dates.items() if v is not None}
            if 'ex_date' in parsed and 'payable_date' in parsed and parsed['payable_date']<parsed['ex_date']:
                raise ValueError('Invalid candidate date order')
            currency=e['currency_status']
            if currency not in ('USD','missing','empty','other_or_invalid','not_applicable'):
                raise ValueError('Invalid provider currency status')
            reported=e.get('reported_rate')
            if reported is not None and (money(reported)<=0 or money(reported)>10000):
                raise ValueError('Invalid reported rate')
            if state not in CANDIDATE_STATES:raise ValueError('Invalid candidate state')
            reasons=e['reasons']
            if not isinstance(reasons,list) or len(reasons)>12 or any(not isinstance(x,str) or not re.fullmatch('[a-z0-9_]{1,64}',x) for x in reasons):
                raise ValueError('Invalid candidate reasons')
            item=dict(account=a,ticker=ticker,candidate_key=key,quantity=str(q),
                      ex_date=dates['ex_date'],record_date=dates['record_date'],
                      payable_date=dates['payable_date'],process_date=dates['process_date'],
                      currency_status=currency,reported_rate=str(reported) if reported is not None else None,
                      verification_state=state,reasons=reasons)
            if state in ('issuer_verified_pending_payment','issuer_verified_payment_date_reached_unreconciled'):
                rate=money(e['issuer_verified_rate_usd']);gross=money(e['gross_usd'])
                if rate<=0 or gross!=q*rate:raise ValueError('Invalid verified candidate amount')
                item.update(issuer_verified_rate_usd=str(rate),gross_usd=str(gross))
            elif state=='issuer_verified_forecast':
                rate=money(e['issuer_verified_rate_usd'])
                if rate<=0 or e.get('gross_usd') is not None:
                    raise ValueError('Invalid verified dividend forecast')
                item['issuer_verified_rate_usd']=str(rate)
            elif e.get('gross_usd') is not None or e.get('issuer_verified_rate_usd') is not None:
                raise ValueError('Unverified candidate carries a USD entitlement amount')
            events.append(item)
        counts={s:sum(e['verification_state']==s for e in events) for s in sorted(CANDIDATE_STATES)}
        if (r['candidate_count']!=len(events) or r['unique_event_count']!=len(unique)
            or r['counts']!=counts or r['issuer_evidence_required']!=counts['issuer_evidence_required']
            or r['review_required']!=counts['review_required']):
            raise ValueError('Candidate counts mismatch')
        return dict(base,state='candidate_review',checked_utc=checked.isoformat(),
                    audit_checked_utc=audit.isoformat(),candidate_count=len(events),
                    unique_event_count=len(unique),counts=counts,
                    issuer_evidence_required=counts['issuer_evidence_required'],
                    review_required=counts['review_required'],events=events)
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
    candidate_path=Path(directory)/'dividend-candidates.json'
    try:
        sink=sink_factory(token)
        sink.send('dividends',report)
        if candidate_path.is_file():
            candidate_report=summarize_candidates(directory,now or datetime.now(timezone.utc))
            remote_diag.FILES['dividend_candidates']='dividend-candidates.json'
            sink.send('dividend_candidates',candidate_report)
    finally:
        remote_diag.FILES.pop('dividends',None)
        remote_diag.FILES.pop('dividend_candidates',None)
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
