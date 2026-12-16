"""Versioned Polish tax rules for research inputs, with no ledger or I/O."""

from calendar import monthrange
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from enum import StrEnum

from .history import prior_rate


PIT_RATE = Decimal('0.19')
ZERO = Decimal(0)


class Eligibility(StrEnum):
    ELIGIBLE = 'eligible'
    INELIGIBLE = 'ineligible'
    REVIEW = 'requires_verification'


@dataclass(frozen=True)
class OkiRules:
    asset_tax_rate: Decimal
    savings_exemption_pln: Decimal
    total_exemption_pln: Decimal


@dataclass(frozen=True)
class TaxRules:
    year: int
    pit_rate: Decimal
    ike_limit_pln: Decimal
    oki: OkiRules | None = None


# Source dates, articles and official publications are recorded in ops/INVESTMENT_TAX.md.
_RULES = {
    2026: TaxRules(2026, PIT_RATE, Decimal('28260')),
    2027: TaxRules(2027, PIT_RATE, Decimal('30099'), OkiRules(
        Decimal('0.0085'), Decimal('25000'), Decimal('100000'),
    )),
}


def rules_for(year: int) -> TaxRules:
    if type(year) is not int or year not in _RULES:
        raise ValueError(f'No verified rules for tax year {year}')
    return _RULES[year]


def nonnegative_amount(value: Decimal) -> Decimal:
    if not isinstance(value, Decimal) or not value.is_finite() or value < ZERO:
        raise ValueError('Expected a finite nonnegative Decimal')
    return value


def whole_pln(value: Decimal) -> Decimal:
    """Ordynacja podatkowa, art. 63 § 1."""
    return value.quantize(Decimal(1), rounding=ROUND_HALF_UP)


def ike_contribution_room(year: int, direct_contributions_pln: Decimal, *,
                          minor_employment_income_pln: Decimal | None = None) -> Decimal:
    """Use direct deposits since January 1, excluding qualifying transfers."""
    limit = rules_for(year).ike_limit_pln
    if minor_employment_income_pln is not None:
        limit = min(limit, nonnegative_amount(minor_employment_income_pln))
    return max(ZERO, limit - nonnegative_amount(direct_contributions_pln))


def ike_brokerage_eligibility(year: int, *, dematerialized_security: bool | None,
                              qualifying_hedge: bool | None,
                              broker_offers_on_ike: bool | None) -> Eligibility:
    """Art. 27 facts must be verified for the instrument and account agreement."""
    rules_for(year)
    if broker_offers_on_ike is False or (dematerialized_security is False and
                                         qualifying_hedge is False):
        return Eligibility.INELIGIBLE
    if broker_offers_on_ike is True and (dematerialized_security is True or
                                        qualifying_hedge is True):
        return Eligibility.ELIGIBLE
    return Eligibility.REVIEW


def _years_after(day: date, years: int) -> date:
    year = day.year + years
    return date(year, day.month, min(day.day, monthrange(year, day.month)[1]))


def ike_holder_withdrawal_qualifies(
    requested_on: date, birth_date: date, contributions: Iterable[tuple[date, Decimal]], *,
    retirement_entitled: bool, ppe_transferred_funds_only: bool = False,
) -> bool:
    """Check art. 34 and 46 for a holder's request with verified IKE history.

    For a transfer between IKE providers, use the underlying deposit history.
    The PPE exception applies only to the part transferred from PPE.
    """
    rules_for(requested_on.year)
    if birth_date > requested_on:
        raise ValueError('Birth date is after the withdrawal request')

    if birth_date.year <= 1945:
        years_required = 3
    elif birth_date.year <= 1948:
        years_required = 4
        if requested_on < _years_after(birth_date, 60) and retirement_entitled is not True:
            return False
    else:
        years_required = 5
        if (requested_on < _years_after(birth_date, 60) and
                (retirement_entitled is not True or requested_on < _years_after(birth_date, 55))):
            return False
    if ppe_transferred_funds_only is True:
        return True

    qualifying_years = set()
    total = early = ZERO
    for day, contribution in contributions:
        value = nonnegative_amount(contribution)
        if not birth_date <= day <= requested_on or not value:
            raise ValueError('Invalid dated IKE contribution')
        qualifying_years.add(day.year)
        total += value
        if _years_after(day, years_required) <= requested_on:
            early += value
    return len(qualifying_years) >= years_required or 2 * early > total


def ike_full_return_pit(year: int, account_value_pln: Decimal,
                        remaining_contribution_basis_pln: Decimal) -> Decimal:
    """PIT on a full return, using the provider's basis after previous partial returns."""
    rate = rules_for(year).pit_rate
    income = (nonnegative_amount(account_value_pln) -
              nonnegative_amount(remaining_contribution_basis_pln))
    return whole_pln(whole_pln(max(ZERO, income)) * rate)


def ordinary_disposal_pit(year: int, proceeds_pln: Decimal,
                          deductible_costs_pln: Decimal) -> Decimal:
    """Estimate PIT on annual Art. 30b(1) totals before prior losses and foreign credits."""
    rate = rules_for(year).pit_rate
    income = nonnegative_amount(proceeds_pln) - nonnegative_amount(deductible_costs_pln)
    return whole_pln(whole_pln(max(ZERO, income)) * rate)


@dataclass(frozen=True)
class ForeignDividend:
    foreign_tax_pln: Decimal
    polish_tax_before_credit_pln: Decimal
    foreign_credit_pln: Decimal
    polish_tax_pln: Decimal
    net_pln: Decimal


def ordinary_foreign_dividend(year: int, gross_pln: Decimal, foreign_tax_paid_pln: Decimal,
                              creditable_foreign_tax_pln: Decimal) -> ForeignDividend:
    """Art. 30a research estimate before filing rounding. Use verified treaty inputs."""
    rate = rules_for(year).pit_rate
    gross = nonnegative_amount(gross_pln)
    withheld = nonnegative_amount(foreign_tax_paid_pln)
    creditable = nonnegative_amount(creditable_foreign_tax_pln)
    if not creditable <= withheld <= gross:
        raise ValueError('Inconsistent foreign dividend or credit amounts')
    polish = gross * rate
    credit = min(polish, creditable)
    due = polish - credit
    return ForeignDividend(withheld, polish, credit, due, gross - withheld - due)


def nbp_to_pln(value: Decimal, event_on: date, *, last_business_day: date,
               nbp_rates: Mapping[date, Decimal]) -> Decimal:
    """Use the verified prior business day for the relevant foreign-currency event."""
    amount = nonnegative_amount(value)
    rate_on, rate = prior_rate(event_on, nbp_rates, sorted(nbp_rates))
    if rate_on != last_business_day or not nonnegative_amount(rate):
        raise ValueError('Missing valid NBP rate for the preceding business day')
    return amount * rate
