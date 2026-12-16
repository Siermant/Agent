"""OKI asset classification and tax on statutory annual averages in PLN."""

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum

from .tax_rules import OkiRules, ZERO, nonnegative_amount, rules_for, whole_pln


class AssetKind(StrEnum):
    BANK_CASH = 'bank_cash'
    BROKER_CASH_OR_RECEIVABLE = 'broker_cash_or_receivable'
    TREASURY_SAVINGS_BOND = 'treasury_savings_bond'
    TREASURY_BILL = 'treasury_bill'
    BOND = 'bond'
    COVERED_BOND = 'covered_bond'
    SHARE_OR_SUBSCRIPTION_RIGHT = 'share_or_subscription_right'
    COLLECTIVE_INVESTMENT = 'collective_investment'
    OTHER = 'other'


class Bucket(StrEnum):
    SAVINGS = 'art_26_1_1'
    INVESTMENT = 'art_26_1_2'
    NO_EXEMPTION = 'no_exemption'
    INELIGIBLE = 'ineligible_for_oki'
    REVIEW = 'requires_verification'


@dataclass(frozen=True)
class AssetFacts:
    kind: AssetKind
    # Verify the legal form, market and permitted currency (art. 2, 12 and 14).
    admitted_to_oki: bool | None = None
    pln_denomination: bool | None = None
    structured: bool | None = None
    # For bonds and covered bonds, use the prospectus or other offering document.
    pln_nominal: bool | None = None
    pln_share_capital: bool | None = None
    services_treasury_savings_bonds: bool | None = None
    retail_collective_priip: bool | None = None
    risk_indicator: int | None = None
    art_26_1_2_fund_type: bool | None = None
    # This is the documented policy minimum, measured using art. 26(4).
    policy_qualified_asset_share: Decimal | None = None


def oki_rules_for(year: int) -> OkiRules:
    rules = rules_for(year).oki
    if rules is None:
        raise ValueError(f'No verified OKI rules for tax year {year}')
    return rules


def _bucket(qualifies: bool | None, eligible_bucket: Bucket) -> Bucket:
    if qualifies is True:
        return eligible_bucket
    if qualifies is False:
        return Bucket.NO_EXEMPTION
    return Bucket.REVIEW


def _fund_bucket(facts: AssetFacts) -> Bucket:
    share = facts.policy_qualified_asset_share
    if share is not None and nonnegative_amount(share) > Decimal(1):
        raise ValueError('Fund policy share must be between zero and one')
    risk = facts.risk_indicator
    if risk is not None and (type(risk) is not int or not 1 <= risk <= 7):
        raise ValueError('PRIIPs risk indicator must be an integer from 1 to 7')
    if share is not None and share < Decimal('0.70'):
        return Bucket.NO_EXEMPTION

    savings_excluded = facts.retail_collective_priip is False or (risk is not None and risk != 1)
    if savings_excluded and facts.art_26_1_2_fund_type is False:
        return Bucket.NO_EXEMPTION
    if share is None:
        return Bucket.REVIEW
    if facts.retail_collective_priip is True and risk == 1:
        return Bucket.SAVINGS
    if savings_excluded:
        return _bucket(facts.art_26_1_2_fund_type, Bucket.INVESTMENT)
    return Bucket.REVIEW


def classify_oki_asset(year: int, facts: AssetFacts) -> Bucket:
    """Use independently verified facts. Ticker, exchange and trading currency are insufficient."""
    oki_rules_for(year)
    if facts.admitted_to_oki is False:
        return Bucket.INELIGIBLE
    if facts.admitted_to_oki is not True:
        return Bucket.REVIEW

    match facts.kind:
        case AssetKind.BANK_CASH:
            if facts.pln_denomination is False or facts.structured is True:
                return Bucket.NO_EXEMPTION
            if facts.pln_denomination is True and facts.structured is False:
                return Bucket.SAVINGS
        case AssetKind.BROKER_CASH_OR_RECEIVABLE:
            if facts.pln_denomination is not True:
                return _bucket(facts.pln_denomination, Bucket.INVESTMENT)
            if facts.services_treasury_savings_bonds is False:
                return Bucket.INVESTMENT
            return _bucket(facts.services_treasury_savings_bonds, Bucket.SAVINGS)
        case AssetKind.TREASURY_SAVINGS_BOND:
            return Bucket.SAVINGS
        case AssetKind.TREASURY_BILL:
            return _bucket(facts.pln_nominal, Bucket.SAVINGS)
        case AssetKind.BOND:
            if facts.pln_nominal is False or facts.structured is True:
                return Bucket.NO_EXEMPTION
            if facts.pln_nominal is True and facts.structured is False:
                return Bucket.INVESTMENT
        case AssetKind.COVERED_BOND:
            return _bucket(facts.pln_nominal, Bucket.INVESTMENT)
        case AssetKind.SHARE_OR_SUBSCRIPTION_RIGHT:
            return _bucket(facts.pln_share_capital, Bucket.INVESTMENT)
        case AssetKind.COLLECTIVE_INVESTMENT:
            return _fund_bucket(facts)
        case AssetKind.OTHER:
            return Bucket.NO_EXEMPTION
    return Bucket.REVIEW


@dataclass(frozen=True)
class AnnualAverages:
    savings_pln: Decimal
    investment_pln: Decimal
    no_exemption_pln: Decimal


@dataclass(frozen=True)
class AssetTax:
    annual_averages: AnnualAverages
    savings_exempt_pln: Decimal
    investment_exempt_pln: Decimal
    taxable_value_pln: Decimal
    tax_pln: Decimal


def oki_asset_tax(year: int, averages_by_account: Mapping[str, AnnualAverages]) -> AssetTax:
    """Use art. 23 and 26 annual averages for all of one investor's OKIs."""
    rules = oki_rules_for(year)
    if not averages_by_account or any(not account for account in averages_by_account):
        raise ValueError('Expected statutory annual averages by account')
    savings = investment = no_exemption = ZERO
    for averages in averages_by_account.values():
        savings += nonnegative_amount(averages.savings_pln)
        investment += nonnegative_amount(averages.investment_pln)
        no_exemption += nonnegative_amount(averages.no_exemption_pln)

    savings_exempt = min(savings, rules.savings_exemption_pln)
    investment_exempt = min(investment, rules.total_exemption_pln - savings_exempt)
    taxable = savings - savings_exempt + investment - investment_exempt + no_exemption
    tax = whole_pln(whole_pln(taxable) * rules.asset_tax_rate)
    return AssetTax(AnnualAverages(savings, investment, no_exemption), savings_exempt,
                    investment_exempt, taxable, tax)
