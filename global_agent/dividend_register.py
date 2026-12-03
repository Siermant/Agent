"""Persistent, gross-USD entitlement register for the initial paper portfolios.
No simulated or real payment is booked here. The register is not investable cash.
Previously verified events that disappear or conflict are retained and frozen.
"""
import argparse
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime,timezone,date
from decimal import Decimal as D
from pathlib import Path
from .alpaca_data import NY
from .corporate_audit import canonical,digest
from .corporate_actions import scan,client
from .dividend_verified import verified,EVIDENCE
from .equity_data import moment
from .equity_job import credentials
from .equity_quotes import SYMBOLS
from .global_paper_initial import ACCOUNTS,read_existing
from .global_paper_mark import read_holdings
from .rebalance_preview import read_audit
from datetime import timedelta

FLAGS={'research_only':True,'real_trading':False,'accounting_enabled':False,
       'eligible_for_orders':False,'coverage_guaranteed':False,
       'gross_before_tax':True,'totals_are_not_cash':True,'payment_confirmed':False}
PENDING='issuer_verified_pending_payment'
DUE='issuer_verified_payment_date_reached_unreconciled'
REVIEW='review_required'

def candidates(report):
    if (report.get('state')!='verified_entitlement_review'
        or any(type(report.get(k)) is not type(v) or report[k]!=v for k,v in FLAGS.items())
        or set(report['accounts'])!=set(ACCOUNTS)):
        raise ValueError('Expected verified initial-only entitlement review')
    now=moment(report['checked_utc'])
    today=now.astimezone(NY).date()
    if not timedelta(0)<=now-moment(report['audit_checked_utc'])<=timedelta(hours=36):
        raise ValueError('Stale audit')
    result={}
    totals={a:{'verified_gross_usd':D(0),'pending_payment_usd':D(0),
               'payment_date_reached_unreconciled_usd':D(0)} for a in ACCOUNTS}
    seen=set()
    for r in report['events']:
        a=r['account'];ident=r['event_id']
        if a not in ACCOUNTS or a=='E:global' or (a,ident) in seen:
            raise ValueError('Unexpected entitlement identity')
        seen.add((a,ident))
        state=r['verification_state']
        if state not in (PENDING,DUE):
            continue
        p=EVIDENCE[ident]
        q=D(r['quantity']);rate=D(p['rate']);gross=D(r['gross_usd'])
        if (r['evidence']!=p or r['ticker']!=p['ticker']
            or r['dates']!={k:p[k] for k in ('ex_date','record_date','payable_date','process_date')}
            or r.get('currency_basis')!='issuer_verified_usd' or not q.is_finite()
            or q<=0 or q!=q.to_integral_value() or gross!=q*rate
            or today<date.fromisoformat(p['ex_date'])
            or state!=(PENDING if today<date.fromisoformat(p['payable_date']) else DUE)):
            raise ValueError('Invalid verified entitlement')
        key=(a,r['ticker'],p['ex_date'])
        if key in result:
            raise ValueError('Duplicate economic entitlement')
        body=dict(account=a,ticker=r['ticker'],event_id=ident,ex_date=p['ex_date'],
                  payable_date=p['payable_date'],quantity=str(q),rate_usd=str(rate),
                  gross_usd=str(gross),evidence=p)
        result[key]=(body,state)
        totals[a]['verified_gross_usd']+=gross
        totals[a]['pending_payment_usd' if state==PENDING else 'payment_date_reached_unreconciled_usd']+=gross
    for a,values in totals.items():
        if {k:D(v) for k,v in report['accounts'][a].items()}!=values:
            raise ValueError('Entitlement totals do not reconcile')
    return now,result

def record(root,report):
    now,items=candidates(report)
    root=Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError('Register directory required')
    stamp=now.isoformat(timespec='microseconds')
    fingerprint=digest(report)
    with closing(sqlite3.connect(root/'dividend-register.db',timeout=10,isolation_level=None)) as db:
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('PRAGMA synchronous=FULL')
        db.execute('BEGIN IMMEDIATE')
        try:
            db.execute('CREATE TABLE IF NOT EXISTS reviews(at TEXT PRIMARY KEY, digest TEXT NOT NULL, payload TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS entitlements(account TEXT NOT NULL,ticker TEXT NOT NULL,ex_date TEXT NOT NULL,payload TEXT NOT NULL,digest TEXT NOT NULL,first_seen TEXT NOT NULL,last_seen TEXT NOT NULL,state TEXT NOT NULL,PRIMARY KEY(account,ticker,ex_date))')
            last=db.execute('SELECT at,digest FROM reviews ORDER BY at DESC LIMIT 1').fetchone()
            if last and (last[0]>stamp or (last[0]==stamp and last[1]!=fingerprint)):
                raise ValueError('Conflicting or backwards review')
            repeated=bool(last and last[0]==stamp)
            if not repeated:
                db.execute('INSERT INTO reviews VALUES(?,?,?)',(stamp,fingerprint,canonical(report)))
                existing={}
                for a,t,e,p,h,old in db.execute('SELECT account,ticker,ex_date,payload,digest,state FROM entitlements'):
                    body=json.loads(p)
                    if digest(body)!=h or (a,t,e)!=(body['account'],body['ticker'],body['ex_date']):
                        raise ValueError('Register payload mismatch')
                    existing[a,t,e]=(h,old)
                for key,(h,old) in existing.items():
                    if key not in items or digest(items[key][0])!=h:
                        db.execute('UPDATE entitlements SET state=? WHERE account=? AND ticker=? AND ex_date=?',(REVIEW,*key))
                for key,(body,state) in items.items():
                    h=digest(body)
                    if key in existing:
                        old_hash,old_state=existing[key]
                        if old_hash==h and old_state!=REVIEW:
                            db.execute('UPDATE entitlements SET last_seen=?,state=? WHERE account=? AND ticker=? AND ex_date=?',(stamp,state,*key))
                    else:
                        db.execute('INSERT INTO entitlements VALUES(?,?,?,?,?,?,?,?)',(*key,canonical(body),h,stamp,stamp,state))
            accounts={a:{'pending_gross_usd':D(0),'due_unreconciled_gross_usd':D(0),'frozen_gross_usd':D(0)} for a in ACCOUNTS}
            rows=[]
            for p,h,first,last_seen,state in db.execute('SELECT payload,digest,first_seen,last_seen,state FROM entitlements ORDER BY account,ticker,ex_date'):
                body=json.loads(p)
                if digest(body)!=h or state not in (PENDING,DUE,REVIEW):
                    raise ValueError('Invalid register row')
                field={PENDING:'pending_gross_usd',DUE:'due_unreconciled_gross_usd',REVIEW:'frozen_gross_usd'}[state]
                accounts[body['account']][field]+=D(body['gross_usd'])
                rows.append(dict(body,state=state,first_seen_utc=first,last_seen_utc=last_seen))
            db.commit()
        except BaseException:
            db.rollback()
            raise
    return dict(FLAGS,state='entitlement_register',checked_utc=stamp,
                audit_checked_utc=report['audit_checked_utc'],repeated_review=repeated,
                registered_entitlements=len(rows),review_required=sum(r['state']==REVIEW for r in rows),
                accounts={a:{k:str(v) for k,v in t.items()} for a,t in accounts.items()},events=rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ledger',type=Path,required=True)
    p.add_argument('--audit',type=Path,required=True)
    p.add_argument('--register',type=Path,required=True)
    p.add_argument('--apply-register',action='store_true',required=True)
    a=p.parse_args()
    try:
        # Only private, separately named register is writable. Existing
        # ledgers are read-only SQLite snapshots prepared by the operator.
        os.umask(0o077)
        root=a.register.resolve(strict=True)
        if root.name!='gta-dividend-register' or root in (a.ledger.resolve().parent,a.audit.resolve().parent):
            raise ValueError('Dedicated register directory required')
        receipt=read_existing(a.ledger.resolve())
        read_holdings(a.ledger.resolve())
        key,secret=credentials(os.environ['CREDENTIALS_DIRECTORY'])
        now=datetime.now(timezone.utc)
        today=now.astimezone(NY).date()
        report=scan(client(key,secret),SYMBOLS,today-timedelta(days=60),today+timedelta(days=30))
        now=datetime.now(timezone.utc)
        out=record(root,verified(receipt,report,read_audit(a.audit,now),now))
        print(json.dumps(out,indent=2,allow_nan=False))
    except Exception as exc:
        print(json.dumps(dict(FLAGS,state='failed',error_type=type(exc).__name__)))
        raise SystemExit(1)

if __name__=='__main__':
    main()
