"""Discover dividend candidates for every held Global ticker.

Provider events are discovery signals, not issuer proof. Unknown events are
queued for evidence review and never treated as USD cash or paid dividends.
"""
import hashlib
import json
from datetime import datetime, timezone
from .dividend_preview import preview
from .dividend_verified import verified
from .corporate_audit import digest
from .global_paper_initial import IDS

VERIFIED_STATES={
    "issuer_verified_pending_payment",
    "issuer_verified_payment_date_reached_unreconciled",
    "issuer_verified_forecast",
}
REVIEW_STATES={"review_required","issuer_evidence_required"}


def _key(ticker, dates, provider_id):
    identity={k:dates.get(k) for k in
              ("ex_date","record_date","payable_date","process_date")}
    if not identity.get("ex_date"):
        identity={"ticker":ticker,"provider_fallback":provider_id}
    else:
        identity={"ticker":ticker,**identity}
    raw=json.dumps(identity,sort_keys=True,separators=(",",":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _audit_conflict(event, audit, ticker):
    ident=event["id"]
    ex=event["dates"].get("ex_date")
    if audit.get("hashes",{}).get(ident)!=digest(event):
        return True
    old=[x for versions in audit.get("unresolved",{}).values() for x in versions]
    if any(ticker in x.get("symbols",[]) and
           (x.get("id")==ident or x.get("type")!="cash_dividends"
            or x.get("dates",{}).get("ex_date")==ex) for x in old):
        return True
    if any(x.get("id")!=ident and ticker in x.get("symbols",[]) and
           (x.get("type")!="cash_dividends" or
            x.get("dates",{}).get("ex_date")==ex)
           for x in audit.get("events",{}).values()):
        return True
    return False


def discover(receipt, report, audit, now=None, verified_report=None):
    """Return a bounded review queue for every held ticker and cash-dividend event."""
    now=now or datetime.now(timezone.utc)
    preview_report=preview(receipt,report,now)
    verified_report=verified_report or verified(receipt,report,audit,now)
    source={e["id"]:e for e in report["events"]}
    verified_rows={(e["account"],e["event_id"]):e
                   for e in verified_report["events"]}
    blocked=set(preview_report["blocked_symbols"])
    candidates=[]
    seen=set()

    for row in preview_report["events"]:
        if row["state"]=="not_entitled_opened_on_or_after_ex_date":
            continue
        ticker=row["ticker"]
        ident=row["event_id"]
        event=source.get(ident)
        if event is None or event["type"]!="cash_dividends":
            raise ValueError("Dividend candidate missing provider event")
        dates=event.get("dates",{})
        key=_key(ticker,dates,ident)
        if row.get("state")=="overlapping_events_review_required":
            key=hashlib.sha256((key+":"+ident).encode()).hexdigest()
        identity=(row["account"],ticker,key)
        if identity in seen:
            raise ValueError("Duplicate dividend candidate")
        seen.add(identity)

        v=verified_rows.get((row["account"],ident),{})
        state=v.get("verification_state","issuer_evidence_missing")
        reasons=list(event.get("review_reasons",[]))
        preview_state=row.get("state")

        if preview_state=="overlapping_events_review_required":
            candidate_state="review_required"
            reasons.append("overlapping_provider_events")
        elif ticker in blocked:
            candidate_state="review_required"
            reasons.append("non_cash_corporate_action_blocks_quantity")
        elif _audit_conflict(event,audit,ticker):
            candidate_state="review_required"
            reasons.append("corporate_action_revision_conflict")
        elif preview_state=="manual_review_required":
            candidate_state="review_required"
            if not reasons:
                reasons.append("provider_fields_incomplete")
        elif state in VERIFIED_STATES:
            candidate_state=state
        elif state=="review_required":
            candidate_state="review_required"
            reasons.append("issuer_evidence_mismatch")
        else:
            candidate_state="issuer_evidence_required"
            reasons.append("issuer_evidence_missing")

        proof=v.get("evidence")
        verified_rate=proof.get("rate") if proof else None
        gross=v.get("gross_usd") if candidate_state in {
            "issuer_verified_pending_payment",
            "issuer_verified_payment_date_reached_unreconciled"
        } else None
        reported=event.get("reported_rate") if event.get("rate_valid") else None
        item={
            "account":row["account"],
            "ticker":ticker,
            "candidate_key":key,
            "provider_event_id":ident,
            "quantity":row["quantity"],
            "ex_date":dates.get("ex_date"),
            "record_date":dates.get("record_date"),
            "payable_date":dates.get("payable_date"),
            "process_date":dates.get("process_date"),
            "currency_status":event.get("currency_status","not_applicable"),
            "reported_rate":reported,
            "issuer_verified_rate_usd":verified_rate,
            "gross_usd":gross,
            "verification_state":candidate_state,
            "reasons":sorted(set(reasons)),
            "requires_issuer_evidence":candidate_state=="issuer_evidence_required",
            "requires_manual_review":candidate_state=="review_required",
        }
        candidates.append(item)

    if len(candidates)>500:
        raise ValueError("Dividend candidate review queue exceeds limit")
    candidates.sort(key=lambda e:(e["ticker"],e["ex_date"] or "",e["account"]))
    counts={s:sum(e["verification_state"]==s for e in candidates)
            for s in sorted(VERIFIED_STATES|REVIEW_STATES)}
    return {
        "schema":1,
        "state":"candidate_review",
        "checked_utc":now.isoformat(),
        "audit_checked_utc":audit["checked_utc"],
        "research_only":True,
        "real_trading":False,
        "accounting_enabled":False,
        "cash_posting_allowed":False,
        "payment_confirmed":False,
        "rebalance_unlock_allowed":False,
        "coverage_guaranteed":False,
        "issuer_verification_automatic":False,
        "source":"alpaca_corporate_actions",
        "held_symbols":sorted({IDS[f["instrument_id"]] for f in receipt["fills"]}),
        "candidate_count":len(candidates),
        "unique_event_count":len({e["candidate_key"] for e in candidates}),
        "counts":counts,
        "issuer_evidence_required":counts["issuer_evidence_required"],
        "review_required":counts["review_required"],
        "events":candidates,
    }
