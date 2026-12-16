"""Dated mBank eMakler IKE offer and costs for paper simulations."""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal as D, ROUND_UP
from enum import StrEnum
from typing import NamedTuple

from .tax_rules import ZERO, ike_contribution_room, nonnegative_amount, rules_for


OFFER_URL = 'https://www.mbank.pl/indywidualny/inwestycje-i-oszczednosci/emerytura/ike-emakler/'
LISTINGS_URL = 'https://www.mdm.pl/bm/g/uOdhuGhZhU6oJPIdXBx5rA'
TARIFF_URL = ('https://pdf.mbank.pl/mbankpl/of/gielda/emakler/'
              'taryfa_oplat_i_prowizji_biura_maklerskiego_mbanku_w_ramach_uslugi_emakler_'
              'obowiazujaca_od_20.03.2026r.pdf')
ETF_EXCLUSIONS_URL = 'https://pdf.mbank.pl/mbankpl/of/gielda/rachunek_mbm/lista_instrumentow_etf.pdf'
FX_URL = 'https://www.mbank.pl/indywidualny/inwestycje-i-oszczednosci/gielda/rynki-zagraniczne/'
BROKER_RULES_URL = ('https://pdf.mbank.pl/mbankpl/of/gielda/emakler/'
                    'regulamin_swiadczenia_uslug_maklerskich_w_ramach_uslugi_emakler.pdf')


class SecurityType(StrEnum):
    ETF = 'etf'
    STOCK = 'stock'
    BOND = 'bond'


class TradeTerms(NamedTuple):
    commission_rate: D
    minimum_commission_pln: D
    fx_rate_per_side: D
    full_spread: D
    slippage_per_side: D


@dataclass(frozen=True)
class PaperTradeCost:
    reference_pln: D
    execution_pln: D
    impact_pln: D
    commission_pln: D
    fx_pln: D

    @property
    def total_pln(self) -> D:
        return self.impact_pln + self.commission_pln + self.fx_pln


def paper_trade_cost(quantity: int, mid_pln: D, side: str, terms: TradeTerms) -> PaperTradeCost:
    """Split the existing IKE research fee model into cash and tax-basis components."""
    fee, minimum, fx, spread, slip = terms
    reference = D(quantity) * mid_pln
    impact = reference * (spread / 2 + slip)
    execution = reference + impact if side == 'buy' else reference - impact
    cent = D('.01')
    return PaperTradeCost(reference, execution, impact.quantize(cent, rounding=ROUND_UP),
                          max(minimum, execution * fee).quantize(cent, rounding=ROUND_UP),
                          (execution * fx).quantize(cent, rounding=ROUND_UP))


@dataclass(frozen=True)
class Listing:
    isin: str
    mic: str
    currency: str
    kind: SecurityType
    etf_zero_commission: bool | None = None


@dataclass(frozen=True)
class Commission:
    rate: D
    minimum_pln: D


@dataclass(frozen=True)
class PaperFunding:
    year: int
    starting_cash_pln: D
    direct_contributions_ytd_pln: D

    def __post_init__(self):
        if not nonnegative_amount(self.starting_cash_pln):
            raise ValueError('Paper simulation requires positive starting cash')
        rules = rules_for(self.year)
        if nonnegative_amount(self.direct_contributions_ytd_pln) > rules.ike_limit_pln:
            raise ValueError('Paper contributions exceed the annual IKE limit')

    def report(self) -> dict:
        return dict(year=self.year, initial_cash_pln=str(self.starting_cash_pln),
                    direct_contributions_ytd_pln=str(self.direct_contributions_ytd_pln),
                    ike_annual_limit_pln=str(rules_for(self.year).ike_limit_pln),
                    ike_contribution_room_pln=str(ike_contribution_room(
                        self.year, self.direct_contributions_ytd_pln)))


@dataclass(frozen=True)
class EmaklerProfile:
    tariff_from: date
    offer_checked_on: date
    listings: tuple[Listing, ...]
    domestic: Commission = Commission(D('.0039'), D('5'))
    domestic_bond: Commission = Commission(D('.0019'), D('5'))
    foreign: Commission = Commission(D('.0029'), D('14'))
    foreign_fx_margin: D = D('.001')
    full_spread: D = D('.002')
    slippage_per_side: D = D('.001')

    def __post_init__(self):
        if self.tariff_from > self.offer_checked_on:
            raise ValueError('Tariff must be effective by the offer verification date')
        keys = {(item.isin, item.mic, item.currency) for item in self.listings}
        if not self.listings or len(keys) != len(self.listings):
            raise ValueError('Expected unique listings in the verified eMakler offer')
        for fee in (self.domestic, self.domestic_bond, self.foreign):
            if nonnegative_amount(fee.rate) >= 1:
                raise ValueError('Commission rate must be a fraction below one')
            nonnegative_amount(fee.minimum_pln)
        execution_impact = (nonnegative_amount(self.full_spread) / 2 +
                            nonnegative_amount(self.slippage_per_side))
        if execution_impact + nonnegative_amount(self.foreign_fx_margin) >= 1:
            raise ValueError('FX and execution assumptions exceed simulated sale proceeds')

    def terms_for(self, isin: str, mic: str, currency: str) -> TradeTerms:
        for item in self.listings:
            if (item.isin, item.mic, item.currency) == (isin, mic, currency):
                break
        else:
            raise ValueError(f'No verified mBank IKE listing for {isin}/{mic}/{currency}')

        if item.kind == SecurityType.ETF:
            if item.etf_zero_commission is None:
                raise ValueError(f'No verified eMakler ETF commission classification for {isin}')
        elif item.kind not in (SecurityType.STOCK, SecurityType.BOND):
            raise ValueError(f'Unsupported eMakler instrument type for {isin}')

        foreign = mic != 'XWAR'
        if item.kind == SecurityType.ETF and item.etf_zero_commission is True:
            commission = Commission(ZERO, ZERO)
        elif foreign:
            commission = self.foreign
        elif item.kind == SecurityType.BOND:
            commission = self.domestic_bond
        else:
            commission = self.domestic
        return TradeTerms(commission.rate, commission.minimum_pln,
                          self.foreign_fx_margin if currency != 'PLN' else ZERO,
                          self.full_spread, self.slippage_per_side)

    def report(self) -> dict:
        return dict(name='mbank_emakler_ike', tariff_effective_from=str(self.tariff_from),
                    offer_verified_on=str(self.offer_checked_on), paper_only=True,
                    historical_offer_claim=False, foreign_custody_fee_pln='0',
                    offer_source=OFFER_URL, listing_source=LISTINGS_URL, tariff_source=TARIFF_URL,
                    etf_exclusions_source=ETF_EXCLUSIONS_URL, fx_source=FX_URL,
                    listings=[dict(isin=item.isin, mic=item.mic, currency=item.currency,
                                   kind=item.kind, etf_zero_commission=item.etf_zero_commission)
                              for item in self.listings])


# These exact listings appear in mBank's 2026-12-16 offer and none is in its
# exclusion PDF. Adding another instrument requires its own verification.
MBANK_EMAKLER = EmaklerProfile(
    tariff_from=date(2026, 3, 20), offer_checked_on=date(2026, 12, 16), listings=(
        Listing('IE00BK5BQT80', 'XETR', 'EUR', SecurityType.ETF, True),
        Listing('IE00B4L5Y983', 'XETR', 'EUR', SecurityType.ETF, True),
        Listing('IE00BKM4GZ66', 'XETR', 'EUR', SecurityType.ETF, True),
        Listing('IE00BDBRDM35', 'XETR', 'EUR', SecurityType.ETF, True),
        Listing('IE00B4K48X80', 'XETR', 'EUR', SecurityType.ETF, True),  # EUNK
        Listing('IE00B3XXRP09', 'XETR', 'EUR', SecurityType.ETF, True),  # VUSA
    ),
)
