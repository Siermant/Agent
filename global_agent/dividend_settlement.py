"""Read-only dividend settlement qualification for the initial Global experiment.

An issuer declaration is not proof of receipt. No journal entries, FX conversion,
tax assumptions, payment confirmation, position changes or release of risk blocks.
"""
import argparse
import hashlib
import json
from datetime import datetime, date, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from .alpaca_data import NY
from .dividend_register import FLAGS, PENDING, DUE, REVIEW
from .dividend_verified import EVIDENCE
from .global_paper_initial import ACCOUNTS
from .equity_data import moment

LIMIT = 262144
BUCKETS = {PENDING: "pending_gross_usd", DUE: "due_unreconciled_gross_usd",
           REVIEW: "frozen_gross_usd"}

def money(value):
    v = Decimal(str(value))
    if not v.is_finite() or not 0 <= v <= 100000000:
        raise ValueError("Invalid amount")
    return v

def plan(report, now):
    if (report.get("state") != "entitlement_register"
            or any(type(report.get(k)) is not type(v) or report[k] != v
                   for k,v in FLAGS.items())):
        raise ValueError("Expected validated entitlement register")
    checked = moment(report["checked_utc"])
    audit = moment(report["audit_checked_utc"])
    if not timedelta(0) <= now - checked <= timedelta(hours=36):
        raise ValueError("Stale register")
    if not timedelta(0) <= checked - audit <= timedelta(hours=3):
        raise ValueError("Stale audit at registration")
    today = now.astimezone(NY).date()
    report_day = checked.astimezone(NY).date()
    rows = report["events"]
    if not isinstance(rows,list) or len(rows) > 200 or report["registered_entitlements"] != len(rows):
        raise ValueError("Invalid entitlement count")
    totals = {a:{b:Decimal(0) for b in BUCKETS.values()} for a in ACCOUNTS}
    seen = set()
    out = []
    for row in rows:
        a = row["account"]
        ident = row["event_id"]
        p = EVIDENCE.get(ident)
        if p is None or row["evidence"] != p or row["ticker"] != p["ticker"]:
            raise ValueError("Missing or changed issuer evidence")
        ex = date.fromisoformat(row["ex_date"])
        pay = date.fromisoformat(row["payable_date"])
        if (ex.isoformat()!=p["ex_date"] or pay.isoformat()!=p["payable_date"]
                or not ex <= report_day or pay < ex):
            raise ValueError("Invalid entitlement chronology")
        key = (a, row["ticker"], ex.isoformat())
        if a not in ACCOUNTS or a == "E:global" or key in seen:
            raise ValueError("Invalid or duplicate entitlement")
        seen.add(key)
        q,rate,gross = (money(row[k]) for k in ("quantity","rate_usd","gross_usd"))
        if q <= 0 or q != q.to_integral_value() or rate != money(p["rate"]) or gross != q*rate:
            raise ValueError("Invalid entitlement arithmetic")
        state = row["state"]
        if state not in BUCKETS or (state != REVIEW and state != (PENDING if report_day < pay else DUE)):
            raise ValueError("Unexpected register state")
        totals[a][BUCKETS[state]] += gross
        # A stable economic key for later idempotent journal design.
        # It deliberately does not include amount or provider revision.
        settlement_id = hashlib.sha256(json.dumps(key,separators=(",",":")).encode()).hexdigest()
        if state == REVIEW:
            status = "frozen_review"
        elif today < pay:
            status = "waiting_payable_date"
        elif state != DUE:
            status = "refresh_register_after_payable_date"
        else:
            status = "awaiting_payment_evidence_or_approved_simulation_policy"
        out.append({"settlement_id":settlement_id,"account":a,"ticker":row["ticker"],
                    "ex_date":ex.isoformat(),"payable_date":pay.isoformat(),
                    "gross_usd":str(gross),"state":status,
                    "cash_posting_allowed":False,"payment_confirmed":False})
    if report["review_required"] != sum(r["state"] == "frozen_review" for r in out):
        raise ValueError("Review count mismatch")
    if set(report["accounts"]) != set(ACCOUNTS):
        raise ValueError("Invalid account totals")
    for a,t in totals.items():
        if {k:money(v) for k,v in report["accounts"][a].items()} != t:
            raise ValueError("Register totals mismatch")
    return {"schema":1,"state":"settlement_preview","checked_utc":now.isoformat(),
            "register_checked_utc":checked.isoformat(),"research_only":True,
            "real_trading":False,"accounting_enabled":False,"payment_confirmed":False,
            "rebalance_unlock_allowed":False,"gross_before_tax":True,
            "cash_posting_allowed":False,"gross_usd":str(sum(money(r["gross_usd"]) for r in out)),
            "events":out}

def read(path, now):
    with Path(path).open("rb") as f:
        raw = f.read(LIMIT+1)
    if len(raw)>LIMIT:
        raise ValueError("Oversized register report")
    return plan(json.loads(raw),now)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report",type=Path,required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(read(args.report,datetime.now(timezone.utc)),indent=2,allow_nan=False))
    except Exception as exc:
        print(json.dumps({"state":"failed","error_type":type(exc).__name__,
                          "cash_posting_allowed":False,"real_trading":False}))
        return 1
    return 0

if __name__=="__main__":
    raise SystemExit(main())
