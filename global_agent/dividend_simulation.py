"""Sandbox-only dividend journal. No live ledger, network, CLI or payment confirmation."""
import json
import sqlite3
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from .alpaca_data import NY
from .dividend_settlement import plan, money
from .equity_data import moment

D = Decimal
CENT = D("0.01")
READY = "awaiting_payment_evidence_or_approved_simulation_policy"

def cent(value):
    return value.quantize(CENT, rounding=ROUND_HALF_UP)

class SimulationJournal:
    """An in-memory SQLite journal; cannot connect to a production path."""
    def __init__(self):
        self.db = sqlite3.connect(":memory:")
        self.db.execute("CREATE TABLE credits(id TEXT PRIMARY KEY, payload TEXT NOT NULL, recorded_at TEXT NOT NULL)")
        self.db.commit()

    def close(self):
        self.db.close()

    def rows(self):
        return [json.loads(p) for (p,) in self.db.execute("SELECT payload FROM credits ORDER BY id")]

    def apply(self, report, now, *, fx_date, fx_available_at, pln_per_usd,
              withholding_fraction):
        # Only explicitly supplied hypothetical parameters. No default tax rate,
        # no inference of actual receipt, and no retrospective cash posting.
        qualification = plan(report, now)
        today = now.astimezone(NY).date()
        fx_day = date.fromisoformat(fx_date)
        available = moment(fx_available_at)
        rate = money(pln_per_usd)
        withholding = money(withholding_fraction)
        if not (timedelta(days=1) <= today-fx_day <= timedelta(days=8)
                and fx_day <= available.date() and available <= now
                and 0 < rate <= 100 and 0 <= withholding <= 1):
            raise ValueError("Invalid simulation FX or withholding input")
        events = {r["settlement_id"]:r for r in qualification["events"]}
        inserted = 0
        with self.db:
            existing = {ident:json.loads(payload) for ident,payload in
                        self.db.execute("SELECT id,payload FROM credits")}
            # A later missing or disputed entitlement requires review rather
            # than silently deleting or treating the old credit as cleared.
            for ident, old in existing.items():
                current = events.get(ident)
                if (current is None or current["state"] != READY or
                        money(current["gross_usd"]) != money(old["gross_usd"])):
                    raise ValueError("Existing simulated credit requires review")
            for ident,r in events.items():
                if r["state"] != READY:
                    continue
                gross = money(r["gross_usd"])
                tax = cent(gross*withholding)
                net = gross-tax
                payload = {"settlement_id":ident, "account":r["account"],
                           "ticker":r["ticker"], "ex_date":r["ex_date"],
                           "payable_date":r["payable_date"],
                           "simulation_date":today.isoformat(),
                           "gross_usd":str(gross), "withholding_fraction":str(withholding.normalize()),
                           "modeled_withholding_usd":str(tax), "net_usd":str(net),
                           "fx_date":fx_day.isoformat(), "fx_available_at":available.isoformat(),
                           "reference_pln_per_usd":str(rate.normalize()),
                           "modeled_net_pln":str(cent(net*rate)),
                           "payment_confirmed":False,"simulation_only":True}
                if ident in existing:
                    if existing[ident] != payload:
                        raise ValueError("Conflicting simulated credit; no automatic overwrite")
                    continue
                self.db.execute("INSERT INTO credits VALUES(?,?,?)",
                                (ident,json.dumps(payload,sort_keys=True),now.isoformat()))
                inserted += 1
        rows = self.rows()
        return {"state":"sandbox_journal", "research_only":True,
                "real_trading":False,"payment_confirmed":False,
                "cash_posting_allowed":False,"rebalance_unlock_allowed":False,
                "simulation_only":True,"inserted":inserted,"total_entries":len(rows),
                "modeled_net_pln":str(sum((money(r["modeled_net_pln"]) for r in rows),D("0.00"))),
                "entries":rows}
