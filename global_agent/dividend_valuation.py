"""Read-only comparison of price-only marks and modeled dividend credits.

Test-only; does not change balances, risk snapshots, the production panel or
rebalance permissions. Only the initial-only experiment is supported.
"""
import json
from datetime import date, timedelta
from decimal import Decimal as D
from .alpaca_data import NY
from .dividend_persistence import PersistentSandboxJournal
from .dividend_settlement import plan, money
from .dividend_simulation import READY, cent
from .equity_data import moment
from .global_panel import summary, ACCOUNTS

def compare(directory, register, journal, now):
    if not isinstance(journal, PersistentSandboxJournal):
        raise ValueError("Dedicated sandbox journal required")
    base = summary(directory, now)
    if base.get("state") != "valued" or base.get("fresh") is not True:
        raise ValueError("Fresh validated price-only valuation required")
    at = moment(base["valued_at"])
    qualified = plan(register, at)
    expected = {r["settlement_id"]:r for r in qualified["events"]}
    positions = {a["account"]:{p["ticker"]:money(p["quantity"])
                               for p in a["positions"]} for a in base["accounts"]}
    for r in register["events"]:
        if positions[r["account"]].get(r["ticker"]) != money(r["quantity"]):
            raise ValueError("Entitlement and initial holdings mismatch")

    credits = {a:D("0.00") for a in ACCOUNTS}
    count = 0
    for ident,payload,stamp in journal.db.execute("SELECT id,payload,recorded_at FROM credits"):
        booked = moment(stamp)
        if booked > at:
            continue  # Never include a credit in a mark made before its recording.
        row = json.loads(payload)
        r = expected.get(ident)
        if (r is None or r["state"] != READY or row["settlement_id"] != ident
                or row.get("simulation_only") is not True or row.get("payment_confirmed") is not False
                or any(row[k]!=r[k] for k in ("account","ticker","ex_date","payable_date"))):
            raise ValueError("Credit requires entitlement review")
        gross = money(row["gross_usd"])
        rate = money(row["reference_pln_per_usd"])
        tax = money(row["withholding_fraction"])
        withheld = money(row["modeled_withholding_usd"])
        net = money(row["net_usd"])
        pln = money(row["modeled_net_pln"])
        day = booked.astimezone(NY).date()
        fx_day = date.fromisoformat(row["fx_date"])
        available = moment(row["fx_available_at"])
        if (gross!=money(r["gross_usd"]) or not 0<=tax<=1 or not 0<rate<=100
                or withheld!=cent(gross*tax) or net!=gross-withheld or pln!=cent(net*rate)
                or row["simulation_date"]!=day.isoformat()
                or day<date.fromisoformat(r["payable_date"])
                or not timedelta(days=1)<=day-fx_day<=timedelta(days=8)
                or fx_day>available.date() or available>booked):
            raise ValueError("Invalid credit calculation or chronology")
        credits[r["account"]] += pln
        count += 1

    rows=[]
    for a in base["accounts"]:
        equity=money(a["equity_pln"])
        capital=money(a["capital_pln"])
        if capital!=D(50000):
            raise ValueError("Unexpected initial capital")
        extra=credits[a["account"]]
        modeled=equity+extra
        rows.append({"account":a["account"],"price_only_equity_pln":str(equity),
                     "unchanged_cash_pln":a["cash_pln"],"modeled_dividend_pln":str(extra),
                     "modeled_equity_pln":str(modeled),"modeled_pnl_pln":str(modeled-capital),
                     "modeled_return_pct":str(((modeled/capital-1)*100).quantize(D(".0001"))),
                     "unchanged_risk_blocked":a["risk_blocked"],"unchanged_fills":a["fills"]})
    return {"schema":1,"state":"dividend_valuation_comparison","valued_at":at.isoformat(),
            "research_only":True,"real_trading":False,"simulation_only":True,
            "accounting_enabled":False,"cash_posting_allowed":False,"payment_confirmed":False,
            "rebalance_unlock_allowed":False,"risk_recalculated":False,
            "modeled_credit_count":count,
            "modeled_dividend_pln":str(sum(credits.values(),D("0.00"))),"accounts":rows}
