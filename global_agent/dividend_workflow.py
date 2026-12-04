"""End-to-end dividend research rehearsal. No live ledger or service writes."""
import argparse
import json
import tempfile
from datetime import datetime, timezone
from decimal import Decimal as D
from pathlib import Path
from .dividend_settlement import plan, money, LIMIT as REGISTER_LIMIT
from .dividend_simulation import READY
from .dividend_persistence import PersistentSandboxJournal
from .dividend_fx import reference
from .dividend_tax import from_simulated_credit, US_TREATY_RATE
from .dividend_valuation import compare
from .global_panel import summary, LIMIT as MARK_LIMIT
from .equity_data import moment
from .history import get_json

SCENARIO = "pl-us-ordinary"
PROFILE = dict(account_type="global_ordinary_pl_resident_us",
               treaty_eligible=True,same_day_withholding=True)
FLAGS = dict(research_only=True,real_trading=False,simulation_only=True,
             accounting_enabled=False,cash_posting_allowed=False,
             payment_confirmed=False,rebalance_unlock_allowed=False,
             tax_return_ready=False,risk_recalculated=False)

def bounded(path, limit):
    with Path(path).open("rb") as f:
        raw = f.read(limit+1)
    if len(raw)>limit:
        raise ValueError("Oversized input report")
    return raw

def run(report_path, valuation_dir, now, *, scenario, request=get_json):
    if scenario != SCENARIO or now.utcoffset() is None:
        raise ValueError("Explicit supported research scenario required")
    register = json.loads(bounded(report_path,REGISTER_LIMIT))
    # Pin a single immutable-in-practice file copy for the whole rehearsal.
    # The source producer may replace its report while we are running.
    mark_bytes = bounded(Path(valuation_dir)/"global.json", MARK_LIMIT)
    with tempfile.TemporaryDirectory(prefix="gta-dividend-rehearsal-") as tmp:
        root=Path(tmp)
        (root/"global.json").write_bytes(mark_bytes)
        base=summary(root,now)
        if base.get("state")!="valued" or base.get("fresh") is not True:
            raise ValueError("Fresh validated price-only mark required")
        at=moment(base["valued_at"])
        qualified=plan(register,at)
        states=[r["state"] for r in qualified["events"]]
        journal=PersistentSandboxJournal.create(root)
        try:
            # Validate holding quantities and both input reports before any FX call.
            comparison=compare(root,register,journal,now)
            if "frozen_review" in states:
                state="review_required"
            elif "refresh_register_after_payable_date" in states:
                state="refresh_register_required"
            elif READY not in states:
                state="waiting_payable_date" if states else "no_entitlements"
            else:
                state="rehearsal_completed"
            fx=None
            inserted=0
            repeat_inserted=0
            if state=="rehearsal_completed":
                fx=reference(at,request=request,clock=lambda:now)
                inputs={k:fx[k] for k in ("fx_date","fx_available_at","pln_per_usd")}
                inputs["withholding_fraction"]=str(US_TREATY_RATE)
                first=journal.apply(register,at,**inputs)
                inserted=first["inserted"]
                path=journal.path
                journal.close()
                journal=PersistentSandboxJournal.reopen(path)
                repeated=journal.apply(register,at,**inputs)
                repeat_inserted=repeated["inserted"]
                if repeat_inserted!=0 or repeated["entries"]!=first["entries"]:
                    raise ValueError("Sandbox journal replay mismatch")
                comparison=compare(root,register,journal,now)
            tax_rows=[from_simulated_credit(row,**PROFILE) for row in journal.rows()]
            reserves={a["account"]:D("0.00") for a in comparison["accounts"]}
            for row in tax_rows:
                reserves[row["account"]]+=money(row["modeled_polish_tax_reserve_pln"])
            accounts=[]
            for row in comparison["accounts"]:
                reserve=reserves[row["account"]]
                if reserve>money(row["modeled_dividend_pln"]):
                    raise ValueError("Inconsistent tax reserve")
                adjusted=money(row["modeled_equity_pln"])-reserve
                accounts.append(dict(row,modeled_polish_tax_reserve_pln=str(reserve),
                                     modeled_equity_after_reserve_pln=str(adjusted),
                                     modeled_return_after_reserve_pct=str(
                                         ((adjusted/D(50000)-1)*100).quantize(D(".0001")))))
            return dict(FLAGS,schema=1,state=state,scenario=scenario,
                        checked_utc=now.isoformat(),modeled_as_of=at.isoformat(),
                        entitlement_count=len(states),entitlements=qualified["events"],
                        fx=fx,sandbox_inserted=inserted,
                        replay_inserted=repeat_inserted,
                        sandbox_entry_count=comparison["modeled_credit_count"],
                        modeled_dividend_pln=comparison["modeled_dividend_pln"],
                        modeled_polish_tax_reserve_pln=str(sum(reserves.values(),D("0.00"))),
                        tax_details=tax_rows,accounts=accounts)
        finally:
            journal.close()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report",type=Path,required=True)
    parser.add_argument("--valuation-dir",type=Path,required=True)
    parser.add_argument("--scenario",choices=[SCENARIO],required=True)
    args=parser.parse_args()
    try:
        out=run(args.report,args.valuation_dir,datetime.now(timezone.utc),scenario=args.scenario)
        print(json.dumps(out,indent=2,allow_nan=False))
    except Exception as exc:
        print(json.dumps(dict(FLAGS,state="failed",error_type=type(exc).__name__)))
        return 1
    return 0

if __name__=="__main__":
    raise SystemExit(main())
