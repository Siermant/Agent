"""Dated evidence for OKI eligibility, keyed by instrument and account form."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from urllib.parse import urlsplit

from .oki_tax import AssetFacts, Bucket, classify_oki_asset, oki_rules_for


class AccountForm(StrEnum):
    BANK = 'bank'
    SECURITIES = 'securities'
    INSURANCE_FUND = 'insurance_fund'
    INVESTMENT_FUND = 'investment_fund'
    VOLUNTARY_PENSION_FUND = 'voluntary_pension_fund'


FUND_FORMS = frozenset({AccountForm.INSURANCE_FUND, AccountForm.INVESTMENT_FUND,
                        AccountForm.VOLUNTARY_PENSION_FUND})


def is_https_source(url: str) -> bool:
    parsed = urlsplit(url)
    return parsed.scheme == 'https' and bool(parsed.hostname) and parsed.username is None


@dataclass(frozen=True)
class EligibilityEvidence:
    instrument_id: str
    account_form: AccountForm
    valid_from: date
    valid_until: date | None  # exclusive
    verified_on: date
    facts: AssetFacts
    sources: tuple[str, ...]

    def __post_init__(self):
        if not self.instrument_id or not isinstance(self.account_form, AccountForm):
            raise ValueError('Evidence requires a stable instrument ID and an OKI account form')
        if self.valid_until is not None and self.valid_until <= self.valid_from:
            raise ValueError('Evidence validity interval is empty')
        if not self.sources or not all(is_https_source(url) for url in self.sources):
            raise ValueError('Evidence requires HTTPS source documents')


@dataclass(frozen=True)
class EligibilityDecision:
    bucket: Bucket
    evidence: EligibilityEvidence | None = None


class EligibilityRegistry:
    def __init__(self, records: Iterable[EligibilityEvidence]):
        by_instrument = {}
        for record in records:
            by_instrument.setdefault((record.instrument_id, record.account_form), []).append(record)
        self._records = {}
        for key, entries in by_instrument.items():
            entries.sort(key=lambda entry: entry.valid_from)
            for older, newer in zip(entries, entries[1:]):
                if older.valid_until is None or newer.valid_from < older.valid_until:
                    raise ValueError(f'Overlapping OKI evidence for {key[0]} ({key[1]})')
            self._records[key] = tuple(entries)

    def resolve(self, instrument_id: str, account_form: AccountForm, day: date, *,
                known_on: date | None = None) -> EligibilityDecision:
        oki_rules_for(day.year)
        cutoff = known_on if known_on is not None else day
        for record in self._records.get((instrument_id, account_form), ()):
            if (record.valid_from <= day and
                    (record.valid_until is None or day < record.valid_until) and
                    record.verified_on <= cutoff):
                return EligibilityDecision(classify_oki_asset(day.year, record.facts), record)
        return EligibilityDecision(Bucket.REVIEW)
