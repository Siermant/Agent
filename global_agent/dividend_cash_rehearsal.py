"""Copy-only Global ledger cash-credit rehearsal; no live accounting."""
import argparse
import hashlib
import json
import sqlite3
import tempfile
from contextlib import closing
from datetime import datetime, timezone
from decimal import Decimal as D
from pathlib import Path
from .dividend_migration import FLAGS, TABLES, fingerprint, reconcile, create_cash_schema
from .dividend_settlement import plan, money, LIMIT
from .dividend_simulation import SimulationJournal, READY
from .dividend_tax import from_simulated_credit, US_TREATY_RATE
from .dividend_fx import reference
from .dividend_workflow import PROFILE, SCENARIO
from .global_paper_initial import ACCOUNTS, IDS
from .equity_data import moment
from .history import get_json
from ops.snapshot_dividend_inputs import copy_published, SOURCES

def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)

def digest(body):
    return hashlib.sha256(body.encode()).hexdigest()

def validate_holdings(db, report):
    positions={(a,IDS[s]):money(q) for a,s,q in
               db.execute("SELECT account,symbol,qty FROM positions")}
    for r in report["events"]:
        if positions.get((r["account"],r["ticker"]))!=money(r["quantity"]):
            raise ValueError("Dividend quantity differs from initial holdings")

def modeled_batch(report,now,inputs):
    # Reuse the tested calculator; the source of the values is explicitly
    # a simulation, never evidence of receipt or an actual tax payment.
    with closing(SimulationJournal()) as journal:
        result=journal.apply(report,now,**inputs,
                             withholding_fraction=str(US_TREATY_RATE))
        return {r["settlement_id"]:{"credit":r,"tax":from_simulated_credit(r,**PROFILE)}
                for r in result["entries"]}

def validate_events(db, expected, now):
    credits={}
    seen=set()
    for ident,a,stamp,payload,h in db.execute(
            "SELECT settlement_id,account,recorded_at,payload,payload_sha256 FROM dividend_cash_events"):
        event=expected.get(ident)
        if (event is None or canonical(event)!=payload or digest(payload)!=h
                or a!=event["credit"]["account"] or moment(stamp)!=now):
            raise ValueError("Conflicting cash event")
        credits[a]=credits.get(a,D(0))+money(event["tax"]["modeled_cash_after_reserve_pln"])
        seen.add(ident)
    return credits,seen

def unchanged(db, original, noncash):
    current=fingerprint(db)
    if any(current[t]!=original[t] for t in TABLES if t!="accounts"):
        raise ValueError("Original history changed")
    if db.execute("SELECT id,initial,peak,day,day_equity,week,week_equity FROM accounts ORDER BY id").fetchall()!=noncash:
        raise ValueError("Noncash account state changed")

def post_batch(db, expected, now, original, noncash):
    db.execute("BEGIN IMMEDIATE")
    try:
        credits,seen=validate_events(db,expected,now)
        reconcile(db,modeled_credits=credits)
        unchanged(db,original,noncash)
        inserted=0
        for ident,event in sorted(expected.items()):
            if ident in seen:
                continue
            a=event["credit"]["account"]
            amount=money(event["tax"]["modeled_cash_after_reserve_pln"])
            body=canonical(event)
            db.execute("INSERT INTO dividend_cash_events VALUES(?,?,?,?,?)",
                       (ident,a,now.isoformat(),body,digest(body)))
            cash=money(db.execute("SELECT cash FROM accounts WHERE id=?",(a,)).fetchone()[0])
            db.execute("UPDATE accounts SET cash=? WHERE id=?",(str(cash+amount),a))
            inserted+=1
        credits,seen=validate_events(db,expected,now)
        if seen!=set(expected):
            raise ValueError("Incomplete batch")
        reconcile(db,modeled_credits=credits)
        unchanged(db,original,noncash)
        db.commit()
        return inserted,credits
    except BaseException:
        db.rollback()
        raise

def rehearse(source,report,now,*,scenario,request=get_json):
    if scenario!=SCENARIO or now.utcoffset() is None:
        raise ValueError("Explicit supported simulation scenario required")
    qualified=plan(report,now)
    states={r["state"] for r in qualified["events"]}
    if "frozen_review" in states or "refresh_register_after_payable_date" in states:
        raise ValueError("Unresolved entitlement; no rehearsal credit")
    with tempfile.TemporaryDirectory(prefix="gta-cash-rehearsal-") as tmp:
        path=Path(tmp)/"candidate.db"
        copy_published(source,path)
        with closing(sqlite3.connect(path,isolation_level=None)) as db:
            db.execute("PRAGMA foreign_keys=ON")
            before=reconcile(db)
            validate_holdings(db,report)
            if moment(before["opened_utc"])>now:
                raise ValueError("Future opening")
            for (stamp,) in db.execute("SELECT at FROM snapshots"):
                if moment(stamp)>now:
                    raise ValueError("Future valuation in source")
            if {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}!=set(TABLES):
                raise ValueError("Unexpected original schema")
            original=fingerprint(db)
            noncash=db.execute("SELECT id,initial,peak,day,day_equity,week,week_equity FROM accounts ORDER BY id").fetchall()
            initial_cash=dict(db.execute("SELECT id,cash FROM accounts WHERE id LIKE '%:global'"))
            db.execute("BEGIN IMMEDIATE")
            try:
                create_cash_schema(db)
                db.commit()
            except BaseException:
                db.rollback()
                raise
            if READY in states:
                fx=reference(now,request=request,clock=lambda:now)
                expected=modeled_batch(report,now,{k:fx[k] for k in ("fx_date","fx_available_at","pln_per_usd")})
            else:
                fx=None
                expected={}
            inserted,credits=post_batch(db,expected,now,original,noncash)
        with closing(sqlite3.connect(path,isolation_level=None)) as db:
            db.execute("PRAGMA foreign_keys=ON")
            repeated,replayed=post_batch(db,expected,now,original,noncash)
            if repeated!=0 or replayed!=credits:
                raise ValueError("Replay mismatch")
            accounts=[]
            for a,cash in db.execute("SELECT id,cash FROM accounts WHERE id LIKE '%:global' ORDER BY id"):
                accounts.append({"account":a,"original_cash_pln":initial_cash[a],
                                 "candidate_cash_pln":cash,"modeled_credit_pln":str(credits.get(a,D("0.00")))})
        return dict(FLAGS,state="cash_rehearsal_ok",scenario=scenario,**before,
                    entitlement_count=len(qualified["events"]),new_cash_events=inserted,
                    replay_inserted=repeated,modeled_credit_pln=str(sum(credits.values(),D("0.00"))),
                    fx=fx,accounts_detail=accounts,snapshots=original["snapshots"]["rows"],
                    risk_recalculated=False,candidate_disposable=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario",choices=[SCENARIO],required=True)
    args=parser.parse_args()
    try:
        with Path("/var/cache/gta-dividend-export/dividends.json").open("rb") as f:
            raw=f.read(LIMIT+1)
        if len(raw)>LIMIT:
            raise ValueError("Oversized register")
        result=rehearse(SOURCES[0],json.loads(raw),datetime.now(timezone.utc),scenario=args.scenario)
        print(json.dumps(result,indent=2,allow_nan=False))
    except Exception as exc:
        print(json.dumps(dict(FLAGS,state="failed",error_type=type(exc).__name__)))
        return 1
    return 0

if __name__=="__main__":
    raise SystemExit(main())
