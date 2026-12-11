"""Issuer-verified dividend entitlement review, not cash accounting.
Only the reviewed issuer event is confirmed; missing currency is never
inferred for other events. An issuer declaration does not prove payment.
"""
import argparse
import json
import os
from datetime import datetime,timedelta,timezone,date
from decimal import Decimal as D
from pathlib import Path
from .alpaca_data import NY
from .equity_job import credentials
from .equity_quotes import SYMBOLS
from .corporate_actions import scan,client
from .corporate_audit import validate,digest
from .rebalance_preview import read_audit
from .global_paper_initial import ACCOUNTS,read_existing
from .global_paper_mark import read_holdings
from .dividend_preview import preview

# Evidence reviewed against issuer's 2026-10-15 announcement and 2026-10-28
# quarterly report (Form 10-Q). Not a general currency override.
EVIDENCE={
    '3eb664bd-d7c5-43b0-bf39-c2bc8e07b672':{
        'ticker':'KO','currency':'USD','rate':'0.53','ex_date':'2026-12-01',
        'record_date':'2026-12-01','payable_date':'2026-12-15',
        'process_date':'2026-12-15',
        'issuer_document_date':'2026-10-28',
        'issuer_document':'https://investors.coca-colacompany.com/filings-reports/all-sec-filings/content/0001628280-26-067844/ko-20261002.htm',
        'issuer_announcement':'https://www.coca-colacompany.com/media-center/coca-cola-declares-quarterly-dividend'
    },
    '1142920f-bf23-4709-8d99-bfaef32a83d4':{
        'ticker':'WMT','currency':'USD','rate':'0.2475','ex_date':'2026-12-11',
        'record_date':'2026-12-11','payable_date':'2027-01-04',
        'process_date':'2027-01-04',
        'issuer_document_date':'2026-11-30',
        'issuer_document':'https://stock.walmart.com/sec-filings/all-sec-filings/content/0000104169-26-000174/wmt-20261031.htm',
        'issuer_announcement':'https://corporate.walmart.com/news/2026/02/19/walmart-raises-annual-dividend-to-0-99-per-share-marking-53rd-consecutive-year-of-dividend-increases'
    },
    '4659b2eb-67c5-48de-9ec1-a26d68fd7f16':{
        'ticker':'PEP','currency':'USD','rate':'1.48','ex_date':'2026-12-04',
        'record_date':'2026-12-04','payable_date':'2027-01-06',
        'process_date':'2027-01-06',
        'issuer_document_date':'2026-11-18',
        'issuer_document':'https://www.pepsico.com/en/newsroom/press-releases/2026/pepsico-declares-quarterly-dividend-1126',
        'issuer_announcement':'https://www.pepsico.com/en/investors/dividend-information'
    }
}

def match_event(e,proof):
    return (e['type']=='cash_dividends' and e['symbols']==[proof['ticker']]
        and e['dates']=={k:proof[k] for k in ('ex_date','record_date','payable_date','process_date')}
        and e.get('currency_status') in ('USD','missing','empty')
        and e.get('foreign_status')=='false' and e.get('special_status')=='false'
        and e.get('sub_type_status')=='absent_or_empty' and e.get('rate_valid') is True
        and D(e['reported_rate'])==D(proof['rate'])
        and set(e.get('review_reasons',[]))<= {'currency_not_explicit_usd'})

def verified(receipt,report,audit,now):
    _,_,events=validate(report)
    result=preview(receipt,report,now)
    today=now.astimezone(NY).date()
    totals={a:{'verified_gross_usd':'0','pending_payment_usd':'0','payment_date_reached_unreconciled_usd':'0'} for a in ACCOUNTS}
    rows=[]
    # Audit is read from the validated revision history, not a mutable
    # last-seen flag. Any old conflicting revision or overlapping ID blocks.
    old=[e for versions in audit['unresolved'].values() for e in versions]
    for r in result['events']:
        if r['state']=='not_entitled_opened_on_or_after_ex_date':
            continue
        row=dict(r,verification_state='issuer_evidence_missing')
        rows.append(row)
        ident=r['event_id']
        proof=EVIDENCE.get(ident)
        if proof is None:
            continue
        e=events[ident]
        row['verification_state']='review_required'
        if ('gross_usd' not in r or not match_event(e,proof)
            or audit['hashes'].get(ident)!=digest(e)
            or any(r['ticker'] in x['symbols'] and
                   (x['id']==ident or x['type']!='cash_dividends'
                    or x['dates'].get('ex_date')==proof['ex_date']) for x in old)
            or any(r['ticker'] in x['symbols'] and x['id']!=ident and
                   (x['type']!='cash_dividends' or x['dates'].get('ex_date')==proof['ex_date'])
                   for x in audit['events'].values())):
            continue
        gross=D(r['quantity'])*D(proof['rate'])
        if D(r['gross_usd'])!=gross:
            continue
        ex=date.fromisoformat(proof['ex_date'])
        pay=date.fromisoformat(proof['payable_date'])
        if today<ex:
            row.update(verification_state='issuer_verified_forecast',evidence=proof)
            continue
        field='pending_payment_usd' if today<pay else 'payment_date_reached_unreconciled_usd'
        row.update(verification_state='issuer_verified_'+field.removesuffix('_usd'),
                   currency_basis='issuer_verified_usd',gross_usd=str(gross),evidence=proof)
        t=totals[r['account']]
        for k in ('verified_gross_usd',field):
            t[k]=str(D(t[k])+gross)
    return {'state':'verified_entitlement_review','research_only':True,'real_trading':False,
            'accounting_enabled':False,'eligible_for_orders':False,'coverage_guaranteed':False,
            'gross_before_tax':True,'totals_are_not_cash':True,'payment_confirmed':False,
            'checked_utc':now.isoformat(),'audit_checked_utc':audit['checked_utc'],
            'accounts':totals,'events':rows}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ledger',type=Path,required=True)
    p.add_argument('--audit',type=Path,required=True)
    a=p.parse_args()
    try:
        receipt=read_existing(a.ledger.resolve())
        read_holdings(a.ledger.resolve())
        key,secret=credentials(os.environ['CREDENTIALS_DIRECTORY'])
        now=datetime.now(timezone.utc)
        today=now.astimezone(NY).date()
        report=scan(client(key,secret),SYMBOLS,today-timedelta(days=60),today+timedelta(days=30))
        now=datetime.now(timezone.utc)
        audit=read_audit(a.audit,now)
        print(json.dumps(verified(receipt,report,audit,now),indent=2,allow_nan=False))
    except Exception as exc:
        print(json.dumps({'state':'failed','error_type':type(exc).__name__,'real_trading':False,'accounting_enabled':False}))
        raise SystemExit(1)
if __name__=='__main__':
    main()
