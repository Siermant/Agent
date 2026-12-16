"""Offline OKI closing valuations and annual averages under art. 23, 24 and 26."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from enum import StrEnum

from .oki_eligibility import AccountForm, EligibilityRegistry, FUND_FORMS, is_https_source
from .oki_tax import AnnualAverages, AssetFacts, AssetKind, AssetTax, Bucket, oki_asset_tax, oki_rules_for
from .tax_rules import ZERO, nbp_to_pln, nonnegative_amount


DAY = timedelta(days=1)
ONE = Decimal(1)
TAX_BUCKETS = (Bucket.SAVINGS, Bucket.INVESTMENT, Bucket.NO_EXEMPTION)


class Basis(StrEnum):
    CASH = 'cash'
    RECEIVABLE = 'receivable'
    TREASURY_SAVINGS = 'treasury_savings'
    LISTED = 'listed'
    SUBSCRIPTION = 'subscription'
    DISCOUNT = 'discount'
    FUND_UNITS = 'fund_units'


@dataclass(frozen=True)
class UnitPrices:
    values: Mapping[date, Decimal]
    no_valuation: frozenset[date] = frozenset()

    def at(self, day: date, *, carry: bool) -> tuple[date, Decimal]:
        # A missing observation on a valuation day is an error, even after a holiday.
        while day in self.no_valuation:
            if not carry or day in self.values or day == date.min:
                raise ValueError(f'Inconsistent valuation calendar for {day}')
            day -= DAY
        if day not in self.values:
            raise ValueError(f'Missing unit valuation for {day}')
        return day, nonnegative_amount(self.values[day])


@dataclass(frozen=True)
class SavingsBond:
    nominal: Decimal
    accrued_capital: UnitPrices

    def at(self, day: date) -> Decimal:
        return nonnegative_amount(self.nominal) + self.accrued_capital.at(day, carry=False)[1]


@dataclass(frozen=True)
class DiscountSecurity:
    purchase_price: Decimal
    nominal: Decimal
    purchased_on: date
    matures_on: date

    def at(self, day: date) -> Decimal:
        price = nonnegative_amount(self.purchase_price)
        nominal = nonnegative_amount(self.nominal)
        if not (price <= nominal and self.purchased_on <= day <= self.matures_on and
                self.purchased_on < self.matures_on):
            raise ValueError('Invalid discount security terms or valuation date')
        term = (self.matures_on - self.purchased_on).days
        elapsed = (day - self.purchased_on).days
        return price + (nominal - price) * elapsed / term


@dataclass(frozen=True)
class Holding:
    position_id: str
    instrument_id: str
    basis: Basis
    quantity: Decimal
    currency: str = 'PLN'
    price: UnitPrices | SavingsBond | DiscountSecurity | Decimal | None = None
    sale_receivable_id: str | None = None

    def unit_value(self, day: date) -> tuple[date, Decimal]:
        match self.basis, self.price:
            case (Basis.CASH | Basis.RECEIVABLE, None):
                return day, ONE
            case (Basis.LISTED | Basis.FUND_UNITS, UnitPrices() as prices):
                return prices.at(day, carry=True)
            case (Basis.SUBSCRIPTION, Decimal() as subscription_price):
                return day, nonnegative_amount(subscription_price)
            case (Basis.TREASURY_SAVINGS, SavingsBond() as bond):
                return day, bond.at(day)
            case (Basis.DISCOUNT, DiscountSecurity() as security):
                return day, security.at(day)
        raise ValueError(f'Invalid valuation input for {self.position_id} ({self.basis})')


@dataclass(frozen=True)
class AccountDay:
    holdings: tuple[Holding, ...] = ()
    deposits: Mapping[str, Decimal] = field(default_factory=dict)
    withdrawals_pln: Decimal = ZERO


@dataclass(frozen=True)
class AccountHistory:
    account_form: AccountForm
    owned_from: date
    owned_through: date  # inclusive
    days: Mapping[date, AccountDay]
    # Verified restriction under art. 23(5) from separate rules or the fund statute.
    fund_exception_source: str | None = None


@dataclass(frozen=True)
class Transfer:
    source: str
    target: str
    position_id: str  # use a separate lot for the transferred units
    instrument_id: str
    quantity: Decimal
    last_source_day: date


@dataclass(frozen=True)
class DailyValues:
    savings_pln: Decimal
    investment_pln: Decimal
    no_exemption_pln: Decimal


@dataclass(frozen=True)
class AccountValuation:
    daily: dict[date, DailyValues]
    adjusted_deposits_pln: Decimal
    annual_averages: AnnualAverages


@dataclass(frozen=True)
class TaxFromValuations:
    accounts: dict[str, AccountValuation]
    tax: AssetTax


def _validate_basis(holding: Holding, form: AccountForm, facts: AssetFacts):
    kind = facts.kind
    if holding.basis in (Basis.CASH, Basis.RECEIVABLE) and facts.pln_denomination is not None:
        if facts.pln_denomination != (holding.currency == 'PLN'):
            raise ValueError(f'Currency conflicts with evidence for {holding.position_id}')
    if form == AccountForm.BANK and kind == AssetKind.BANK_CASH and holding.basis == Basis.CASH:
        return
    if (form in FUND_FORMS and kind == AssetKind.COLLECTIVE_INVESTMENT and
            holding.basis == Basis.FUND_UNITS):
        return
    if form == AccountForm.SECURITIES:
        if kind == AssetKind.BROKER_CASH_OR_RECEIVABLE:
            allowed = (Basis.CASH, Basis.RECEIVABLE)
        elif kind == AssetKind.TREASURY_SAVINGS_BOND:
            allowed = (Basis.TREASURY_SAVINGS,)
        elif kind != AssetKind.BANK_CASH:
            allowed = (Basis.LISTED, Basis.SUBSCRIPTION, Basis.DISCOUNT)
        else:
            allowed = ()
        if holding.basis in allowed:
            return
    raise ValueError(f'Valuation basis conflicts with evidence for {holding.position_id}')


def _index_day(account_day: AccountDay) -> dict[str, Holding]:
    positions = {holding.position_id: holding for holding in account_day.holdings}
    if len(positions) != len(account_day.holdings) or '' in positions:
        raise ValueError('Expected unique nonempty position IDs within each account day')
    return positions


def _coverage(year: int, history: AccountHistory) -> list[date]:
    start = max(history.owned_from, date(year, 1, 1))
    end = min(history.owned_through, date(year, 12, 31))
    if start > end or not isinstance(history.account_form, AccountForm):
        raise ValueError('Invalid OKI ownership dates or account form')
    expected = [start + timedelta(days=index) for index in range((end - start).days + 1)]
    if set(expected) != history.days.keys():
        raise ValueError('Expected one closing snapshot per owned calendar day')
    if history.fund_exception_source is not None and (
            history.account_form not in FUND_FORMS or not is_https_source(history.fund_exception_source)):
        raise ValueError('Art. 23(5) requires an eligible fund form and a source document')
    return expected


def _check_transfers(year: int, positions, transfers: Iterable[Transfer]):
    seen = set()
    for move in transfers:
        if (not all((move.source, move.target, move.position_id, move.instrument_id)) or
                move.source == move.target or not nonnegative_amount(move.quantity)):
            raise ValueError('Invalid OKI transfer')
        oki_rules_for(move.last_source_day.year)
        arrival = move.last_source_day + DAY
        if year not in (move.last_source_day.year, arrival.year):
            raise ValueError('OKI transfer is outside the tax year')
        key = move.position_id, move.last_source_day
        if key in seen:
            raise ValueError(f'Duplicate OKI transfer for {move.position_id}')
        seen.add(key)
        for day, expected, other in ((move.last_source_day, move.source, move.target),
                                     (arrival, move.target, move.source)):
            if day.year != year:
                continue
            holding = positions.get((expected, day), {}).get(move.position_id)
            if (holding is None or holding.instrument_id != move.instrument_id or
                    holding.quantity != move.quantity or holding.basis != Basis.LISTED or
                    holding.sale_receivable_id is not None or
                    move.position_id in positions.get((other, day), {})):
                raise ValueError(f'Inconsistent transfer valuation for {move.position_id} on {day}')


def _value_day(day, form, positions, registry, known_on, convert) -> tuple[DailyValues, set[Bucket]]:
    totals = dict.fromkeys(TAX_BUCKETS, ZERO)
    groups = set()
    for holding in positions.values():
        decision = registry.resolve(holding.instrument_id, form, day, known_on=known_on)
        if decision.bucket not in totals:
            raise ValueError(f'OKI eligibility {decision.bucket} for {holding.instrument_id} on {day}')
        _validate_basis(holding, form, decision.evidence.facts)
        quantity = nonnegative_amount(holding.quantity)
        groups.add(decision.bucket)
        if holding.sale_receivable_id is not None:
            receivable = positions.get(holding.sale_receivable_id)
            if (holding.basis != Basis.LISTED or receivable is None or
                    receivable.basis != Basis.RECEIVABLE or not nonnegative_amount(receivable.quantity)):
                raise ValueError(f'Missing posted sale receivable for {holding.position_id}')
            continue
        priced_on, unit = holding.unit_value(day)
        totals[decision.bucket] += convert(quantity * unit, holding.currency, priced_on)
    return DailyValues(*(totals[bucket] for bucket in TAX_BUCKETS)), groups


def _averages(days: Mapping[date, DailyValues], adjusted: Decimal,
              groups: set[Bucket]) -> AnnualAverages:
    sums = [sum((value.savings_pln for value in days.values()), ZERO),
            sum((value.investment_pln for value in days.values()), ZERO),
            sum((value.no_exemption_pln for value in days.values()), ZERO)]
    total = sum(sums)
    if adjusted:
        if len(groups) == 1:
            sums[TAX_BUCKETS.index(next(iter(groups)))] += adjusted
        elif total:
            # Art. 26(3) allocates deposits in proportion to the annual valuation sums.
            sums = [subtotal + adjusted * subtotal / total for subtotal in sums]
        else:
            raise ValueError('Cannot allocate adjusted OKI deposits without a positive valuation or one verified group')
    return AnnualAverages(*(value / len(days) for value in sums))


def oki_tax_from_daily(
    year: int, histories: Mapping[str, AccountHistory], registry: EligibilityRegistry, *,
    nbp_rates: Mapping[str, Mapping[date, Decimal]] | None = None,
    previous_nbp_days: Mapping[date, date] | None = None,
    transfers: Iterable[Transfer] = (),
    evidence_known_on: date | None = None,
) -> TaxFromValuations:
    """Value all owned accounts of one investor and apply the existing annual tax rules."""
    oki_rules_for(year)
    if not histories or any(not account for account in histories):
        raise ValueError('Expected a complete set of OKI histories by account ID')

    covered_days = {account: _coverage(year, history) for account, history in histories.items()}
    positions = {(account, day): _index_day(history.days[day])
                 for account, history in histories.items() for day in covered_days[account]}
    _check_transfers(year, positions, transfers)
    conversions = {}

    def convert(amount: Decimal, currency: str, day: date) -> Decimal:
        if currency == 'PLN':
            return amount
        key = currency, day
        if key not in conversions:
            if nbp_rates is None or previous_nbp_days is None or day not in previous_nbp_days:
                raise ValueError(f'Missing NBP inputs for {currency} on {day}')
            conversions[key] = nbp_to_pln(ONE, day, last_business_day=previous_nbp_days[day],
                                          nbp_rates=nbp_rates.get(currency, {}))
        return amount * conversions[key]

    accounts = {}
    for account, history in histories.items():
        daily = {}
        adjusted = ZERO
        groups = set()
        for day in covered_days[account]:
            snapshot = history.days[day]
            daily[day], day_groups = _value_day(day, history.account_form, positions[account, day],
                                               registry, evidence_known_on, convert)
            groups.update(day_groups)
            deposits = sum((convert(nonnegative_amount(value), currency, day)
                            for currency, value in snapshot.deposits.items()), ZERO)
            withdrawals = nonnegative_amount(snapshot.withdrawals_pln)
            if history.fund_exception_source is None:
                adjusted += min(deposits, withdrawals)
        accounts[account] = AccountValuation(daily, adjusted, _averages(daily, adjusted, groups))
    tax = oki_asset_tax(year, {account: value.annual_averages for account, value in accounts.items()})
    return TaxFromValuations(accounts, tax)
