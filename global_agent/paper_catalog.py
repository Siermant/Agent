"""Point-in-time instrument evidence for the isolated account comparison."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from enum import StrEnum

from .ike_emakler import BROKER_RULES_URL, ETF_EXCLUSIONS_URL, LISTINGS_URL, MBANK_EMAKLER, TARIFF_URL
from .oki_eligibility import AccountForm, EligibilityEvidence, EligibilityRegistry, is_https_source
from .oki_tax import AssetFacts, AssetKind, Bucket
from .tax_rules import Eligibility, ike_brokerage_eligibility


OKI_ACT = 'https://eli.gov.pl/eli/DU/2026/1098/ogl'
CHECKED = date(2026, 12, 16)
OKI_START = date(2027, 1, 1)
CASH_PLN = 'paper-oki-broker-cash-pln'


class Account(StrEnum):
    ORDINARY = 'ordinary'
    IKE = 'ike'
    OKI_POLAND = 'oki_poland'
    OKI_GLOBAL = 'oki_global'

    @property
    def is_oki(self) -> bool:
        return self in (Account.OKI_POLAND, Account.OKI_GLOBAL)


@dataclass(frozen=True)
class Instrument:
    instrument_id: str
    isin: str
    mic: str
    currency: str
    verified_on: date
    valid_from: date
    valid_until: date | None  # exclusive
    sources: tuple[str, ...]
    ike_dematerialized: bool | None = None
    emakler_ike: bool | None = None
    oki_facts: AssetFacts | None = None

    def __post_init__(self):
        if not (self.instrument_id and len(self.isin) == 12 and len(self.mic) == 4 and
                len(self.currency) == 3 and self.sources and all(map(is_https_source, self.sources))):
            raise ValueError('Instrument requires a listing identity and HTTPS evidence')
        if self.valid_until is not None and self.valid_until <= self.valid_from:
            raise ValueError('Instrument validity interval is empty')


class PaperCatalog:
    def __init__(self, instruments: Iterable[Instrument]):
        self.records = tuple(sorted(instruments, key=lambda row: row.instrument_id))
        self._by_id = {row.instrument_id: row for row in self.records}
        if len(self._by_id) != len(self.records) or len({(i.isin, i.mic, i.currency) for i in self.records}) != len(self.records):
            raise ValueError('Duplicate paper instrument or listing')

        oki_records = []
        for item in self.records:
            if item.oki_facts is None or (item.valid_until is not None and item.valid_until <= OKI_START):
                continue
            oki_records.append(EligibilityEvidence(
                item.instrument_id, AccountForm.SECURITIES, max(item.valid_from, OKI_START),
                item.valid_until, item.verified_on, item.oki_facts, (*item.sources, OKI_ACT),
            ))
        # A scenario assumption for a PLN brokerage cash account that does not service
        # Treasury savings bonds (art. 26(1)(2)(h)). No real account is implied.
        oki_records.append(EligibilityEvidence(
            CASH_PLN, AccountForm.SECURITIES, OKI_START, None, CHECKED,
            AssetFacts(AssetKind.BROKER_CASH_OR_RECEIVABLE, True, pln_denomination=True,
                       services_treasury_savings_bonds=False), (OKI_ACT,),
        ))
        self._oki = EligibilityRegistry(oki_records)

    def lookup(self, instrument_id: str, day: date, *, known_on: date) -> Instrument:
        item = self._by_id.get(instrument_id)
        if (item is None or item.verified_on > known_on or day < item.valid_from or
                (item.valid_until is not None and day >= item.valid_until)):
            raise ValueError(f'No admissible point-in-time listing for {instrument_id} on {day}')
        return item

    def oki_bucket(self, instrument_id: str, day: date, *, known_on: date) -> Bucket:
        decision = self._oki.resolve(instrument_id, AccountForm.SECURITIES, day, known_on=known_on)
        if decision.bucket in (Bucket.REVIEW, Bucket.INELIGIBLE):
            raise ValueError(f'OKI eligibility {decision.bucket} for {instrument_id} on {day}')
        return decision.bucket

    def check_account(self, account: Account, item: Instrument, day: date, *, known_on: date):
        if account == Account.IKE and ike_brokerage_eligibility(
                day.year, dematerialized_security=item.ike_dematerialized, qualifying_hedge=False,
                broker_offers_on_ike=item.emakler_ike) != Eligibility.ELIGIBLE:
            raise ValueError(f'IKE eligibility requires verification for {item.instrument_id}')
        if account.is_oki:
            if account == Account.OKI_POLAND and item.mic != 'XWAR':
                raise ValueError(f'Listing is outside OKI Poland for {item.instrument_id}')
            self.oki_bucket(item.instrument_id, day, known_on=known_on)


def _emakler_etf(symbol: str, isin: str, *issuer_sources: str) -> Instrument:
    MBANK_EMAKLER.terms_for(isin, 'XETR', 'EUR')
    return Instrument(symbol, isin, 'XETR', 'EUR', CHECKED, CHECKED, None,
                      (LISTINGS_URL, BROKER_RULES_URL, TARIFF_URL, ETF_EXCLUSIONS_URL,
                       *issuer_sources), True, True)


DEFAULT_CATALOG = PaperCatalog((
    _emakler_etf('VWCE', 'IE00BK5BQT80'),
    _emakler_etf('EUNL', 'IE00B4L5Y983'),
    _emakler_etf('IS3N', 'IE00BKM4GZ66'),
    _emakler_etf('EUNA', 'IE00BDBRDM35'),
    _emakler_etf('EUNK', 'IE00B4K48X80',
                 'https://www.ishares.com/gls-download/literature/prospectus/ishares-iii-plc-prospectus-en.pdf'),
    _emakler_etf('VUSA', 'IE00B3XXRP09', 'https://fund-docs.vanguard.com/etf-prospectus-en.pdf'),
    Instrument('PKOBP', 'PLPKO0000016', 'XWAR', 'PLN', CHECKED, CHECKED, None, (
        'https://www.gpw.pl/spolka?isin=PLPKO0000016',
        'https://www.pkobp.pl/relacje-inwestorskie/lad-korporacyjny/statut/',
    ), oki_facts=AssetFacts(AssetKind.SHARE_OR_SUBSCRIPTION_RIGHT, True, pln_share_capital=True)),
    Instrument('SAP', 'DE0007164600', 'XETR', 'EUR', CHECKED, CHECKED, None, (
        'https://live.deutsche-boerse.com/equity/sap-se',
        'https://www.sap.com/docs/download/investors/2026/sap-2026-governance-articles-of-incorporation.pdf',
    ), oki_facts=AssetFacts(AssetKind.SHARE_OR_SUBSCRIPTION_RIGHT, True, pln_share_capital=False)),
))
