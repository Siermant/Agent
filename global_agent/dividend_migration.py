"""Rehearse a dividend ledger schema on disposable owner-published copies only."""
import argparse
import hashlib
import json
import os
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from decimal import Decimal as D
from .global_paper_initial import ACCOUNTS, CAPITAL, IDS, number
from .ledger import CAPITALS
from .equity_data import moment
from ops.snapshot_dividend_inputs import copy_published, SOURCES

TABLES = ("accounts","positions","fills","snapshots","initial_receipt")
FLAGS = dict(research_only=True,real_trading=False,simulation_only=True,
             accounting_enabled=False,cash_posting_allowed=False,
             rebalance_unlock_allowed=False,production_migration=False)

def fingerprint(db):
    result={}
    for table in TABLES:
        schema=db.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?",(table,)).fetchone()
        if schema is None:
            raise ValueError("Missing original table")
        rows=db.execute("SELECT * FROM "+table).fetchall()
        canonical=sorted(json.dumps(r,separators=(",",":"),ensure_ascii=True) for r in rows)
        body=json.dumps([schema[0],canonical],separators=(",",":")).encode()
        result[table]={"rows":len(rows),"sha256":hashlib.sha256(body).hexdigest()}
    return result

def reconcile(db, *, modeled_credits=None):
    modeled_credits = {} if modeled_credits is None else modeled_credits
    if not set(modeled_credits)<=set(ACCOUNTS[:-1]):
        raise ValueError('Invalid modeled credit accounts')
    modeled_credits = {a:number(v) for a,v in modeled_credits.items()}
    if db.execute("PRAGMA quick_check").fetchall()!=[("ok",)] or db.execute("PRAGMA foreign_key_check").fetchone() is not None:
        raise ValueError("Database integrity failed")
    rr=db.execute("SELECT id,payload FROM initial_receipt").fetchall()
    if len(rr)!=1 or rr[0][0]!=1:
        raise ValueError("Missing or duplicate initial receipt")
    receipt=json.loads(rr[0][1])
    if (receipt.get("state")!="opened" or receipt.get("simulated") is not True
            or receipt.get("research_only") is not True
            or receipt.get("real_trading") is not False
            or receipt.get("eligible_for_orders") is not False
            or receipt.get("one_time_initial_only") is not True
            or receipt.get("rebalance_enabled") is not False):
        raise ValueError("Unexpected initial-only receipt")
    opened=moment(receipt["generated_utc"])
    expected={r["account"]:r for r in receipt["accounts"]}
    if len(receipt["accounts"])!=5 or set(expected)!=set(ACCOUNTS):
        raise ValueError("Invalid receipt accounts")
    rows={a:(number(initial),number(cash)) for a,initial,cash in db.execute("SELECT id,initial,cash FROM accounts")}
    if set(rows)!={p+":"+k for p in "ABCDE" for k in CAPITALS}:
        raise ValueError("Unexpected ledger accounts")
    cash={a:CAPITAL for a in ACCOUNTS}
    positions={a:{} for a in ACCOUNTS}
    receipt_fills={}
    for f in receipt["fills"]:
        key=(f["account"],f["order_id"])
        if key in receipt_fills or key[0] not in ACCOUNTS or f.get("simulated") is not True:
            raise ValueError("Invalid receipt fill")
        receipt_fills[key]=f
    fills=db.execute("SELECT account,order_id,symbol,side,qty,price,fee,at FROM fills").fetchall()
    if len(fills)!=len(receipt_fills):
        raise ValueError("Fill count mismatch")
    for a,order,symbol,side,qty,price,fee,stamp in fills:
        f=receipt_fills.pop((a,order),None)
        q,p,c=map(number,(qty,price,fee))
        if (f is None or a=="E:global" or symbol not in IDS or side!="buy"
                or order!="initial:"+symbol or symbol!=f["instrument_id"]
                or q<=0 or q!=q.to_integral_value() or p<=0
                or (q,p,c)!=(number(f["quantity"]),number(f["price_pln"]),number(f["fee_pln"]))
                or moment(stamp)>opened or symbol in positions[a]):
            raise ValueError("Fill does not match opening receipt")
        positions[a][symbol]=q
        cash[a]-=q*p+c
    actual={a:{} for a in ACCOUNTS}
    for a,s,q in db.execute("SELECT account,symbol,qty FROM positions"):
        if a not in actual or s not in IDS or number(q)<=0:
            raise ValueError("Unexpected position")
        actual[a][s]=number(q)
    for a,(initial,balance) in rows.items():
        if initial!=CAPITALS[a.split(":")[1]]:
            raise ValueError("Unexpected initial capital")
        if a not in expected:
            if balance!=initial:
                raise ValueError("Non-Global account changed")
            continue
        r=expected[a]
        if (number(r["initial_pln"])!=CAPITAL or balance!=cash[a]+modeled_credits.get(a,D(0)) or cash[a]!=number(r["cash_pln"])
                or actual[a]!=positions[a]
                or actual[a]!={k:number(v) for k,v in r["positions"].items()}
                or r["fills"]!=len(positions[a])):
            raise ValueError("Opening balance replay mismatch")
    return {"accounts":5,"fills":len(fills),"positions":sum(map(len,positions.values())),
            "opened_utc":opened.isoformat()}

def create_cash_schema(db):
    db.execute("""CREATE TABLE dividend_cash_events(
        settlement_id TEXT PRIMARY KEY NOT NULL,
        account TEXT NOT NULL REFERENCES accounts(id),
        recorded_at TEXT NOT NULL,
        payload TEXT NOT NULL,
        payload_sha256 TEXT NOT NULL CHECK(length(payload_sha256)=64))""")
    db.execute("CREATE TRIGGER dividend_cash_events_no_update BEFORE UPDATE ON dividend_cash_events BEGIN SELECT RAISE(ABORT,'Append only'); END")
    db.execute("CREATE TRIGGER dividend_cash_events_no_delete BEFORE DELETE ON dividend_cash_events BEGIN SELECT RAISE(ABORT,'Append only'); END")

def rehearse(source):
    # Source is a standalone owner snapshot, never the active WAL database.
    source=Path(source)
    with tempfile.TemporaryDirectory(prefix="gta-ledger-migration-") as tmp:
        candidate=Path(tmp)/"candidate.db"
        copy_published(source,candidate)
        with closing(sqlite3.connect(candidate,isolation_level=None)) as db:
            db.execute("PRAGMA foreign_keys=ON")
            before=reconcile(db)
            hashes=fingerprint(db)
            names={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
            if names!=set(TABLES):
                raise ValueError("Unexpected pre-migration schema")
            db.execute("BEGIN IMMEDIATE")
            try:
                create_cash_schema(db)
                if fingerprint(db)!=hashes or reconcile(db)!=before:
                    raise ValueError("Original data changed")
                db.commit()
            except BaseException:
                db.rollback()
                raise
        # Reopen the candidate as a read-only database to verify durable schema.
        with closing(sqlite3.connect(candidate.as_uri()+"?mode=ro",uri=True)) as db:
            if fingerprint(db)!=hashes or reconcile(db)!=before:
                raise ValueError("Original data changed after reopen")
            if db.execute("SELECT count(*) FROM dividend_cash_events").fetchone()[0]!=0:
                raise ValueError("Unexpected dividend credits")
        return dict(FLAGS,state="migration_rehearsal_ok",**before,
                    snapshots=hashes["snapshots"]["rows"],
                    original_tables_preserved=len(hashes),new_cash_events=0,
                    candidate_disposable=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        # Fixed source path, generated under the owning systemd service.
        print(json.dumps(rehearse(SOURCES[0]),indent=2,allow_nan=False))
    except Exception as exc:
        print(json.dumps(dict(FLAGS,state="failed",error_type=type(exc).__name__)))
        return 1
    return 0

if __name__=="__main__":
    raise SystemExit(main())
