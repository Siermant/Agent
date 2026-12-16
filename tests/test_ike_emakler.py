from dataclasses import replace
from decimal import Decimal as D
import unittest

from global_agent.ike_emakler import Listing, MBANK_EMAKLER, PaperFunding, SecurityType
from global_agent.ucits_preflight import CATALOG


class EmaklerProfileTests(unittest.TestCase):
    def test_exact_published_listings_and_no_etf_commission(self):
        self.assertEqual(MBANK_EMAKLER.report()['tariff_effective_from'], '2026-03-20')
        self.assertEqual(MBANK_EMAKLER.report()['offer_verified_on'], '2026-12-16')
        for isin, *_ in CATALOG.values():
            with self.subTest(isin=isin):
                terms = MBANK_EMAKLER.terms_for(isin, 'XETR', 'EUR')
                self.assertEqual(terms[:3], (D(0), D(0), D('.001')))
                with self.assertRaisesRegex(ValueError, 'No verified'):
                    MBANK_EMAKLER.terms_for(isin, 'XETR', 'USD')
                with self.assertRaisesRegex(ValueError, 'No verified'):
                    MBANK_EMAKLER.terms_for(isin, 'XLON', 'EUR')

    def test_commission_schedule_with_synthetic_listings(self):
        profile = replace(MBANK_EMAKLER, listings=(
            Listing('example-excluded-domestic', 'XWAR', 'PLN', SecurityType.ETF, False),
            Listing('example-excluded-foreign', 'XETR', 'EUR', SecurityType.ETF, False),
            Listing('example-bond', 'XWAR', 'PLN', SecurityType.BOND),
            Listing('example-stock', 'XNAS', 'USD', SecurityType.STOCK),
            Listing('example-unclassified', 'XETR', 'EUR', SecurityType.ETF),
        ))
        for isin, mic, currency, rate, minimum, fx in (
            ('example-excluded-domestic', 'XWAR', 'PLN', '.0039', '5', '0'),
            ('example-excluded-foreign', 'XETR', 'EUR', '.0029', '14', '.001'),
            ('example-bond', 'XWAR', 'PLN', '.0019', '5', '0'),
            ('example-stock', 'XNAS', 'USD', '.0029', '14', '.001'),
        ):
            with self.subTest(isin=isin):
                self.assertEqual(profile.terms_for(isin, mic, currency)[:3],
                                 (D(rate), D(minimum), D(fx)))
        with self.assertRaisesRegex(ValueError, 'commission classification'):
            profile.terms_for('example-unclassified', 'XETR', 'EUR')

    def test_profile_costs_are_configurable(self):
        changed = replace(MBANK_EMAKLER, foreign_fx_margin=D('.002'), full_spread=D('.003'))
        terms = changed.terms_for(CATALOG['VWCE'][0], 'XETR', 'EUR')
        self.assertEqual(terms.fx_rate_per_side, D('.002'))
        self.assertEqual(terms.full_spread, D('.003'))
        with self.assertRaises(ValueError):
            replace(MBANK_EMAKLER, foreign_fx_margin=D('-0.001'))

    def test_cash_balance_is_independent_of_annual_ike_room(self):
        funding = PaperFunding(2027, D('40000'), D('100'))
        self.assertEqual(funding.report()['initial_cash_pln'], '40000')
        self.assertEqual(funding.report()['ike_contribution_room_pln'], '29999')
        self.assertEqual(PaperFunding(2027, D('1400'), D('30099')).report()[
            'ike_contribution_room_pln'], '0')
        with self.assertRaises(ValueError):
            PaperFunding(2027, D('100'), D('30100'))
