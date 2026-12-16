"""Research-only Polish tax reserve scenario for ordinary Global US dividends.

Not a tax return, actual withholding confirmation, or an IKE tax model.
No changes to cash, ledger, orders, or risk controls.
"""
from decimal import Decimal as D
from .dividend_simulation import cent
from .dividend_settlement import money
from .tax_rules import PIT_RATE as PL_RATE

US_TREATY_RATE = D("0.15")

def estimate(gross_usd, withholding_usd, pln_per_usd, *,
             account_type, treaty_eligible, same_day_withholding):
    """Model same-day USD withholding and PLN tax reserve, not actual tax due.

    Only an explicitly selected ordinary account of a Polish tax resident
    holding ordinary US corporate shares under the treaty is supported.
    Amounts are rounded per event for simulation, not annual PIT rounding.
    """
    if (account_type != "global_ordinary_pl_resident_us" or
            treaty_eligible is not True or same_day_withholding is not True):
        raise ValueError("Unsupported or unverified tax scenario")
    gross = money(gross_usd)
    foreign = money(withholding_usd)
    fx = money(pln_per_usd)
    if not 0 < gross or not 0 < fx <= 100 or foreign > gross:
        raise ValueError("Invalid dividend or reference FX")
    if gross != cent(gross) or foreign != cent(foreign):
        raise ValueError("Model expects USD cents")
    # Allow normal cent rounding of treaty withholding; never assume that
    # excess foreign withholding is recoverable or fully creditable.
    if foreign > cent(gross * US_TREATY_RATE):
        raise ValueError("Above modeled treaty withholding; separate review required")

    gross_pln = cent(gross * fx)
    foreign_pln = cent(foreign * fx)
    cash_pln = cent((gross-foreign)*fx)
    pl_tax = cent(gross_pln * PL_RATE)
    credit = min(pl_tax, foreign_pln)
    reserve = pl_tax-credit
    if reserve > cash_pln:
        raise ValueError("Tax reserve exceeds modeled cash")
    return {"state":"tax_reserve_preview",
            "account_type":account_type,"research_only":True,
            "real_trading":False,"simulation_only":True,
            "payment_confirmed":False,"foreign_tax_paid_confirmed":False,
            "accounting_enabled":False,"cash_posting_allowed":False,
            "rebalance_unlock_allowed":False,"tax_return_ready":False,
            "gross_usd":str(gross),"modeled_foreign_withholding_usd":str(foreign),
            "reference_pln_per_usd":str(fx),
            "gross_pln":str(gross_pln),"modeled_foreign_withholding_pln":str(foreign_pln),
            "modeled_cash_after_foreign_withholding_pln":str(cash_pln),
            "modeled_polish_tax_pln":str(pl_tax),
            "modeled_foreign_tax_credit_pln":str(credit),
            "modeled_polish_tax_reserve_pln":str(reserve),
            "modeled_cash_after_reserve_pln":str(cash_pln-reserve),
            "rounding_basis":"per_event_simulation_cents_not_annual_pit",
            "fx_basis":"same_reference_rate_for_simulated_same_day_withholding"}

def from_simulated_credit(row, *, account_type, treaty_eligible,
                          same_day_withholding):
    if (row.get("simulation_only") is not True or
            row.get("payment_confirmed") is not False or
            row.get("account") not in {"A:global","B:global","C:global","D:global"}):
        raise ValueError("Expected initial Global simulated credit")
    result = estimate(row["gross_usd"],row["modeled_withholding_usd"],
                      row["reference_pln_per_usd"],account_type=account_type,
                      treaty_eligible=treaty_eligible,
                      same_day_withholding=same_day_withholding)
    if money(row["net_usd"]) != money(row["gross_usd"])-money(row["modeled_withholding_usd"]):
        raise ValueError("Inconsistent simulated USD cash")
    if money(row["modeled_net_pln"]) != money(result["modeled_cash_after_foreign_withholding_pln"]):
        raise ValueError("Inconsistent simulated PLN cash")
    return dict(result,account=row["account"],settlement_id=row["settlement_id"])
