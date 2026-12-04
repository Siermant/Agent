"""Multi-day dividend replay in an isolated disposable candidate only.

Preserve each credit's original modeled FX and tax basis. No live posting,
actual payment confirmation, scheduler, or release of rebalancing blocks.
"""
import json
import sqlite3
import tempfile
from contextlib import closing
from datetime import date, timedelta
from decimal import Decimal as D
from pathlib import Path
from .alpaca_data import NY
from .equity_data import moment
from .dividend_migration import FLAGS,TABLES,reconcile,fingerprint,create_cash_schema
from .dividend_cash_rehearsal import canonical,digest,unchanged,validate_holdings,modeled_batch
from .dividend_settlement import plan,money
from .dividend_simulation import READY,cent
from .dividend_tax import US_TREATY_RATE,from_simulated_credit
from .dividend_workflow import PROFILE,SCENARIO
from .dividend_fx import reference
from .history import get_json
from ops.snapshot_dividend_inputs import copy_published

def historical(db, qualified, now):
    """Validate persisted arithmetic against current qualified entitlement;
    no re-fetching or repricing of historical modeled credits."""
    credits={}
    seen=set()
    expected={r["settlement_id"]:r for r in qualified["events"]}
    for ident,a,stamp,body,h in db.execute(
            "SELECT settlement_id,account,recorded_at,payload,payload_sha256 FROM dividend_cash_events"):
        booked=moment(stamp)
        r=expected.get(ident)
        if (r is None or r["state"]!=READY or booked>now or
                booked>moment(qualified["checked_utc"]) or digest(body)!=h):
            raise ValueError("Historical credit requires review")
        event=json.loads(body)
        c=event["credit"]
        day=booked.astimezone(NY).date()
        fx_day=date.fromisoformat(c["fx_date"])
        available=moment(c["fx_available_at"])
        gross=money(r["gross_usd"])
        rate=money(c["reference_pln_per_usd"])
        tax=cent(gross*US_TREATY_RATE)
        net=gross-tax
        if (a!=r["account"] or day<date.fromisoformat(r["payable_date"])
                or not timedelta(days=1)<=day-fx_day<=timedelta(days=7)
                or fx_day>available.date() or available>booked or not 0<rate<=100):
            raise ValueError("Historical credit chronology invalid")
        expected_credit=dict(settlement_id=ident,account=a,ticker=r["ticker"],
            ex_date=r["ex_date"],payable_date=r["payable_date"],simulation_date=day.isoformat(),
            gross_usd=str(gross),withholding_fraction=str(US_TREATY_RATE.normalize()),
            modeled_withholding_usd=str(tax),net_usd=str(net),
            fx_date=fx_day.isoformat(),fx_available_at=available.isoformat(),
            reference_pln_per_usd=str(rate.normalize()),modeled_net_pln=str(cent(net*rate)),
            payment_confirmed=False,simulation_only=True)
        expected_event=dict(credit=expected_credit,tax=from_simulated_credit(expected_credit,**PROFILE))
        if body!=canonical(expected_event):
            raise ValueError("Historical modeled credit changed")
        credits[a]=credits.get(a,D(0))+money(expected_event["tax"]["modeled_cash_after_reserve_pln"])
        seen.add(ident)
    return credits,seen

def validate_cycle(db,report,now,original,noncash):
    qualified=plan(report,now)
    states={r["state"] for r in qualified["events"]}
    if states & {"frozen_review","refresh_register_after_payable_date"}:
        raise ValueError("Unresolved entitlement; no credit")
    credits,seen=historical(db,qualified,now)
    reconcile(db,modeled_credits=credits)
    unchanged(db,original,noncash)
    validate_holdings(db,report)
    # Reject a source valuation later than this rehearsal cycle.
    if any(moment(stamp)>now for (stamp,) in db.execute("SELECT at FROM snapshots")):
        raise ValueError("Future snapshot in candidate")
    due={r["settlement_id"] for r in qualified["events"] if r["state"]==READY}
    missing=due-seen

    return qualified,due,missing

def state_token(db):
    return (fingerprint(db),db.execute("SELECT * FROM dividend_cash_events ORDER BY settlement_id").fetchall(),
            db.execute("SELECT type,name,sql FROM sqlite_master ORDER BY type,name").fetchall())

def prepare_cycle(db,report,now,original=None,noncash=None,*,request=get_json):
    """Read a consistent preflight snapshot, then release all locks before FX."""
    if db.in_transaction or db.row_factory is not None:
        raise ValueError("Expected standalone tuple-row connection")
    report_copy=json.loads(canonical(report))
    db.execute("BEGIN")
    try:
        token=state_token(db)
        original=token[0] if original is None else original
        if noncash is None:
            noncash=db.execute("SELECT id,initial,peak,day,day_equity,week,week_equity FROM accounts ORDER BY id").fetchall()
        _,due,missing=validate_cycle(db,report_copy,now,original,noncash)
        db.commit()
    except BaseException:
        db.rollback()
        raise
    fx=None
    batch={}
    if missing:
        fx=reference(now,request=request,clock=lambda:now)
        batch=modeled_batch(report_copy,now,{k:fx[k] for k in ("fx_date","fx_available_at","pln_per_usd")})
        if set(batch)!=due:
            raise ValueError("Incomplete modeled batch")
    return token,report_copy,original,noncash,fx,batch

def cycle_in_transaction(db,report,now,prepared):
    if not db.in_transaction:
        raise ValueError("Caller must own the write transaction")
    token,report_copy,original,noncash,fx,batch=prepared
    if state_token(db)!=token or canonical(report)!=canonical(report_copy):
        raise ValueError("State changed during FX preparation; retry with fresh inputs")
    qualified,due,missing=validate_cycle(db,report_copy,now,original,noncash)
    if bool(missing)!=(fx is not None) or (missing and set(batch)!=due):
        raise ValueError("Prepared batch does not match current state")
    if missing:
        for ident in sorted(missing):
            event=batch[ident]
            a=event["credit"]["account"]
            body=canonical(event)
            amount=money(event["tax"]["modeled_cash_after_reserve_pln"])
            db.execute("INSERT INTO dividend_cash_events VALUES(?,?,?,?,?)",
                       (ident,a,now.isoformat(),body,digest(body)))
            cash=money(db.execute("SELECT cash FROM accounts WHERE id=?",(a,)).fetchone()[0])
            db.execute("UPDATE accounts SET cash=? WHERE id=?",(str(cash+amount),a))
    credits,after=historical(db,qualified,now)
    if after!=due:
        raise ValueError("Incomplete cash history")
    reconcile(db,modeled_credits=credits)
    unchanged(db,original,noncash)
    return dict(FLAGS,state="cycle_ok",checked_utc=now.isoformat(),
                new_cash_events=len(missing),total_cash_events=len(after),
                modeled_credit_pln=str(sum(credits.values(),D("0.00"))),
                fx_requested=fx is not None,fx=fx)

def cycle(db,report,now,original,noncash,*,request=get_json):
    prepared=prepare_cycle(db,report,now,original,noncash,request=request)
    db.execute("BEGIN IMMEDIATE")
    try:
        result=cycle_in_transaction(db,report,now,prepared)
        db.commit()
        return result
    except BaseException:
        db.rollback()
        raise

def rehearse_sequence(source,steps,*,scenario,request=get_json):
    """Every cycle opens the same temporary candidate anew. No installed path
    is accepted as a writable target. Caller supplies a bounded test sequence."""
    if scenario!=SCENARIO or not 1<=len(steps)<=32:
        raise ValueError("Explicit bounded research sequence required")
    with tempfile.TemporaryDirectory(prefix="gta-dividend-multiday-") as tmp:
        path=Path(tmp)/"candidate.db"
        copy_published(source,path)
        with closing(sqlite3.connect(path,isolation_level=None)) as db:
            db.execute("PRAGMA foreign_keys=ON")
            before=reconcile(db)
            original=fingerprint(db)
            noncash=db.execute("SELECT id,initial,peak,day,day_equity,week,week_equity FROM accounts ORDER BY id").fetchall()
            if {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}!=set(TABLES):
                raise ValueError("Unexpected original schema")
            create_cash_schema(db)
        results=[]
        previous=None
        for report,at in steps:
            if at.utcoffset() is None or at<moment(before["opened_utc"]) or (previous is not None and at<previous):
                raise ValueError("Nonmonotonic rehearsal clock")
            with closing(sqlite3.connect(path,isolation_level=None)) as db:
                db.execute("PRAGMA foreign_keys=ON")
                results.append(cycle(db,report,at,original,noncash,request=request))
            previous=at
        return dict(FLAGS,state="multiday_rehearsal_ok",**before,
                    snapshots=original["snapshots"]["rows"],cycles=results,
                    candidate_disposable=True,risk_recalculated=False)
