from datetime import date
from decimal import Decimal as D
import unittest

from global_agent.tax_rules import (
    Eligibility, ike_brokerage_eligibility, ike_contribution_room, ike_full_return_pit,
    ike_holder_withdrawal_qualifies, nbp_to_pln, ordinary_disposal_pit,
    ordinary_foreign_dividend, rules_for,
)


class TaxRulesTest(unittest.TestCase):
    def test_verified_years_and_ike_limits(self):
        self.assertEqual(rules_for(2026).ike_limit_pln, D('28260'))
        self.assertIsNone(rules_for(2026).oki)
        self.assertEqual(rules_for(2027).ike_limit_pln, D('30099'))
        self.assertEqual(rules_for(2027).oki.asset_tax_rate, D('0.0085'))
        for year in (2025, 2028, 2027.0):
            with self.subTest(year=year), self.assertRaises(ValueError):
                rules_for(year)

    def test_contribution_room(self):
        self.assertEqual(ike_contribution_room(2027, D('29000.50')), D('1098.50'))
        self.assertEqual(ike_contribution_room(2027, D('30100')), D(0))
        self.assertEqual(ike_contribution_room(2027, D('2000'),
                                              minor_employment_income_pln=D('3500')), D('1500'))
        for amount in (D('-0.01'), D('NaN'), D('Infinity'), 1.0):
            with self.subTest(amount=amount), self.assertRaises(ValueError):
                ike_contribution_room(2027, amount)

    def test_brokerage_eligibility_requires_legal_and_provider_facts(self):
        for security, hedge, offered, expected in (
            (True, False, True, Eligibility.ELIGIBLE),
            (False, True, True, Eligibility.ELIGIBLE),
            (True, False, None, Eligibility.REVIEW),
            (True, False, False, Eligibility.INELIGIBLE),
            (None, False, True, Eligibility.REVIEW),
            (False, False, True, Eligibility.INELIGIBLE),
        ):
            with self.subTest(security=security, hedge=hedge, offered=offered):
                self.assertEqual(ike_brokerage_eligibility(
                    2027, dematerialized_security=security, qualifying_hedge=hedge,
                    broker_offers_on_ike=offered,
                ), expected)

    def test_ike_age_and_distinct_contribution_years(self):
        days = [(date(year, 1, 1), D('100')) for year in (2023, 2024, 2025, 2026, 2027)]
        for request, birth, pension, expected in (
            (date(2027, 6, 1), date(1967, 6, 1), False, True),
            (date(2027, 5, 31), date(1967, 6, 1), False, False),
            (date(2027, 2, 28), date(1972, 2, 29), True, True),
            (date(2027, 2, 28), date(1972, 2, 29), False, False),
            (date(2027, 5, 31), date(1972, 6, 1), True, False),
        ):
            with self.subTest(request=request, birth=birth, pension=pension):
                self.assertEqual(ike_holder_withdrawal_qualifies(
                    request, birth, days, retirement_entitled=pension,
                ), expected)
        self.assertFalse(ike_holder_withdrawal_qualifies(
            date(2027, 6, 1), date(1967, 6, 1), days[1:] + [days[1]], retirement_entitled=False,
        ))

    def test_ike_early_majority_is_strict_and_includes_exact_cutoff(self):
        into_ike = [(date(2022, 6, 1), D('100')), (date(2023, 6, 1), D('100'))]
        birth = date(1960, 1, 1)
        self.assertFalse(ike_holder_withdrawal_qualifies(
            date(2027, 6, 1), birth, into_ike, retirement_entitled=False,
        ))
        into_ike[0] = (date(2022, 6, 1), D('100.01'))
        self.assertFalse(ike_holder_withdrawal_qualifies(
            date(2027, 5, 31), birth, into_ike, retirement_entitled=False,
        ))
        self.assertTrue(ike_holder_withdrawal_qualifies(
            date(2027, 6, 1), birth, into_ike, retirement_entitled=False,
        ))

    def test_ike_transitional_years_and_ppe_exception(self):
        request = date(2027, 7, 1)
        three = [(date(year, 1, 1), D('10')) for year in (2025, 2026, 2027)]
        four = [(date(2024, 1, 1), D('10')), *three]
        self.assertTrue(ike_holder_withdrawal_qualifies(
            request, date(1945, 12, 31), three, retirement_entitled=False,
        ))
        self.assertFalse(ike_holder_withdrawal_qualifies(
            request, date(1946, 1, 1), three, retirement_entitled=False,
        ))
        self.assertTrue(ike_holder_withdrawal_qualifies(
            request, date(1948, 12, 31), four, retirement_entitled=False,
        ))
        self.assertFalse(ike_holder_withdrawal_qualifies(
            request, date(1949, 1, 1), four, retirement_entitled=False,
        ))
        for birth, expected in ((date(1967, 7, 1), True), (date(1967, 7, 2), False)):
            self.assertEqual(ike_holder_withdrawal_qualifies(
                request, birth, [], retirement_entitled=False, ppe_transferred_funds_only=True,
            ), expected)

    def test_ike_rejects_future_contribution_and_zero(self):
        request = date(2027, 7, 1)
        for day, amount in ((date(2027, 7, 2), D('1')), (request, D('0'))):
            with self.subTest(day=day, amount=amount), self.assertRaises(ValueError):
                ike_holder_withdrawal_qualifies(
                    request, date(1960, 1, 1), [(day, amount)], retirement_entitled=False,
                )

    def test_ike_full_return_pit_and_ordinary_realized_gain(self):
        for estimate in (ike_full_return_pit, ordinary_disposal_pit):
            self.assertEqual(estimate(2027, D('1002.49'), D('1000')), D(0))
            self.assertEqual(estimate(2027, D('1002.50'), D('1000')), D(1))
            self.assertEqual(estimate(2027, D('1000'), D('2000')), D(0))
        self.assertEqual(ordinary_disposal_pit(2027, D('1200'), D('1010')), D('36'))

    def test_dividend_distinguishes_tax_paid_credit_and_domestic_cap(self):
        result = ordinary_foreign_dividend(2027, D('100'), D('30'), D('15'))
        self.assertEqual(result.foreign_tax_pln, D('30'))
        self.assertEqual(result.polish_tax_before_credit_pln, D('19'))
        self.assertEqual(result.foreign_credit_pln, D('15'))
        self.assertEqual(result.polish_tax_pln, D('4'))
        self.assertEqual(result.net_pln, D('66'))
        result = ordinary_foreign_dividend(2027, D('100'), D('30'), D('25'))
        self.assertEqual(result.foreign_credit_pln, D('19'))
        self.assertEqual(result.polish_tax_pln, D(0))
        self.assertEqual(result.net_pln, D('70'))
        with self.assertRaises(ValueError):
            ordinary_foreign_dividend(2027, D('100'), D('15'), D('16'))

    def test_fx_uses_the_confirmed_previous_business_day(self):
        friday, monday, tuesday = date(2027, 1, 8), date(2027, 1, 11), date(2027, 1, 12)
        rates = {monday: D('4.29'), friday: D('4.31')}
        self.assertEqual(nbp_to_pln(D('12.10'), monday, last_business_day=friday,
                                    nbp_rates=rates), D('52.1510'))
        self.assertEqual(nbp_to_pln(D('12.10'), tuesday, last_business_day=monday,
                                    nbp_rates=rates), D('51.9090'))
        with self.assertRaises(ValueError):
            nbp_to_pln(D('12.10'), tuesday, last_business_day=monday,
                       nbp_rates={friday: rates[friday]})
