from dataclasses import replace
from datetime import date
from decimal import Decimal as D
import unittest

from global_agent.oki_eligibility import AccountForm, EligibilityEvidence, EligibilityRegistry
from global_agent.oki_tax import AnnualAverages, AssetFacts, AssetKind, Bucket
from global_agent.oki_valuation import (
    AccountDay, AccountHistory, Basis, DailyValues, DiscountSecurity, Holding,
    SavingsBond, Transfer, UnitPrices, oki_tax_from_daily,
)


FRIDAY = date(2027, 1, 8)
SATURDAY = date(2027, 1, 9)
SUNDAY = date(2027, 1, 10)
MONDAY = date(2027, 1, 11)
SOURCE = 'https://example.test/issuer-prospectus'
SECURITIES = AccountForm.SECURITIES


def evidence(instrument, form, facts):
    return EligibilityEvidence(instrument, form, date(2027, 1, 1), None,
                               date(2026, 12, 16), facts, (SOURCE,))


def history(days, form=SECURITIES):
    return AccountHistory(form, min(days), max(days), days)


class EligibilityRegistryTest(unittest.TestCase):
    def test_source_validity_and_point_in_time_lookup(self):
        old = evidence('share', SECURITIES, AssetFacts(
            AssetKind.SHARE_OR_SUBSCRIPTION_RIGHT, True, pln_share_capital=True,
        ))
        new = replace(old, valid_from=SATURDAY, verified_on=MONDAY, facts=replace(
            old.facts, pln_share_capital=False,
        ))
        registry = EligibilityRegistry([new, replace(old, valid_until=SATURDAY)])
        self.assertEqual(registry.resolve('share', SECURITIES, FRIDAY).bucket, Bucket.INVESTMENT)
        self.assertEqual(registry.resolve('share', SECURITIES, SATURDAY).bucket, Bucket.REVIEW)
        decision = registry.resolve('share', SECURITIES, SATURDAY, known_on=MONDAY)
        self.assertEqual(decision.bucket, Bucket.NO_EXEMPTION)
        self.assertEqual(decision.evidence.sources, (SOURCE,))
        self.assertEqual(registry.resolve('share', AccountForm.BANK, FRIDAY).bucket, Bucket.REVIEW)
        self.assertEqual(registry.resolve('other-share', SECURITIES, FRIDAY).bucket, Bucket.REVIEW)

    def test_unverified_source_and_overlapping_records_are_rejected(self):
        record = evidence('share', SECURITIES, AssetFacts(AssetKind.OTHER, True))
        with self.assertRaisesRegex(ValueError, 'source documents'):
            replace(record, sources=())
        with self.assertRaisesRegex(ValueError, 'Overlapping'):
            EligibilityRegistry([record, replace(record, valid_from=SATURDAY)])


class OkiValuationTest(unittest.TestCase):
    def setUp(self):
        self.registry = EligibilityRegistry([
            evidence('share', SECURITIES, AssetFacts(
                AssetKind.SHARE_OR_SUBSCRIPTION_RIGHT, True, pln_share_capital=True,
            )),
            evidence('foreign', SECURITIES, AssetFacts(
                AssetKind.SHARE_OR_SUBSCRIPTION_RIGHT, True, pln_share_capital=False,
            )),
            evidence('pln', SECURITIES, AssetFacts(
                AssetKind.BROKER_CASH_OR_RECEIVABLE, True, pln_denomination=True,
                services_treasury_savings_bonds=False,
            )),
            evidence('bank-pln', AccountForm.BANK, AssetFacts(
                AssetKind.BANK_CASH, True, pln_denomination=True, structured=False,
            )),
            evidence('bill', SECURITIES, AssetFacts(AssetKind.TREASURY_BILL, True, pln_nominal=True)),
            evidence('savings', SECURITIES, AssetFacts(AssetKind.TREASURY_SAVINGS_BOND, True)),
            evidence('fund', AccountForm.INVESTMENT_FUND, AssetFacts(
                AssetKind.COLLECTIVE_INVESTMENT, True, retail_collective_priip=True,
                risk_indicator=1, policy_qualified_asset_share=D('.70'),
            )),
        ])
        self.prices = UnitPrices({FRIDAY: D('100'), MONDAY: D('120')},
                                 frozenset({SATURDAY, SUNDAY}))

    def calculate(self, days, **kwargs):
        return oki_tax_from_daily(2027, {'A': history(days)}, self.registry, **kwargs).accounts['A']

    def test_complete_calendar_and_weekend_price_carry(self):
        holding = Holding('lot', 'share', Basis.LISTED, D('2'), price=self.prices)
        days = {day: AccountDay((holding,)) for day in (FRIDAY, SATURDAY, SUNDAY, MONDAY)}
        result = self.calculate(days)
        self.assertEqual(result.daily[SUNDAY].investment_pln, D('200'))
        self.assertEqual(result.annual_averages, AnnualAverages(D('0'), D('210'), D('0')))
        del days[SATURDAY]
        with self.assertRaisesRegex(ValueError, 'one closing snapshot'):
            self.calculate(days)

    def test_carry_requires_an_explicit_nonvaluation_day_and_a_previous_price(self):
        for prices in (UnitPrices({FRIDAY: D('100')}),
                       UnitPrices({MONDAY: D('120')}, frozenset({SATURDAY, SUNDAY})),
                       UnitPrices({FRIDAY: D('100'), SATURDAY: D('110')}, frozenset({SATURDAY}))):
            with self.subTest(prices=prices), self.assertRaises(ValueError):
                holding = Holding('lot', 'share', Basis.LISTED, D('2'), price=prices)
                self.calculate({SATURDAY: AccountDay((holding,))})

    def test_foreign_price_carry_and_contribution_use_their_own_nbp_dates(self):
        thursday = date(2027, 1, 7)
        holding = Holding('foreign-lot', 'foreign', Basis.LISTED, D('1'), 'EUR', self.prices)
        days = {SATURDAY: AccountDay((holding,), {'EUR': D('50')}, D('300'))}
        rates = {'EUR': {thursday: D('4.0'), FRIDAY: D('4.5')}}
        previous = {FRIDAY: thursday, SATURDAY: FRIDAY}
        result = self.calculate(days, nbp_rates=rates, previous_nbp_days=previous)
        self.assertEqual(result.daily[SATURDAY].no_exemption_pln, D('400'))
        self.assertEqual(result.adjusted_deposits_pln, D('225'))
        self.assertEqual(result.annual_averages.no_exemption_pln, D('625'))
        with self.assertRaisesRegex(ValueError, 'NBP rate'):
            self.calculate(days, nbp_rates={'EUR': {thursday: D('4.0')}}, previous_nbp_days=previous)

    def test_art23_flows_and_proportional_allocation_across_mixed_groups(self):
        bill = Holding('bill-lot', 'bill', Basis.SUBSCRIPTION, D('1'), price=D('20000'))
        cash = Holding('pln-cash', 'pln', Basis.CASH, D('40000'))
        days = {
            FRIDAY: AccountDay((bill, cash), {'PLN': D('700')}, D('300')),
            SATURDAY: AccountDay((bill, cash), {'PLN': D('1000')}, D('600')),
            SUNDAY: AccountDay((bill, cash), {'PLN': D('900')}),
            MONDAY: AccountDay((bill, cash), withdrawals_pln=D('500')),
        }
        result = self.calculate(days)
        self.assertEqual(result.adjusted_deposits_pln, D('900'))
        self.assertEqual(result.annual_averages, AnnualAverages(D('20075'), D('40150'), D(0)))
        with self.assertRaisesRegex(ValueError, 'positive valuation'):
            self.calculate({FRIDAY: AccountDay(deposits={'PLN': D('50')}, withdrawals_pln=D('50'))})

    def test_same_day_flows_on_one_verified_zero_balance_account(self):
        cash = Holding('pln-cash', 'pln', Basis.CASH, D(0))
        result = self.calculate({FRIDAY: AccountDay((cash,), {'PLN': D('100')}, D('100'))})
        self.assertEqual(result.daily[FRIDAY].investment_pln, D(0))
        self.assertEqual(result.annual_averages.investment_pln, D('100'))

    def test_asset_tax_uses_averages_from_all_supplied_accounts(self):
        shares = Holding('shares', 'share', Basis.LISTED, D('800'), price=self.prices)
        cash = Holding('cash', 'bank-pln', Basis.CASH, D('30000'))
        result = oki_tax_from_daily(2027, {
            'broker': history({FRIDAY: AccountDay((shares,)), SATURDAY: AccountDay((shares,))}),
            'bank': history({FRIDAY: AccountDay((cash,))}, AccountForm.BANK),
        }, self.registry)
        self.assertEqual(result.tax.annual_averages, AnnualAverages(D('30000'), D('80000'), D(0)))
        self.assertEqual(result.tax.tax_pln, D('85'))

    def test_fund_exception_and_carry_requires_applicable_form(self):
        position = Holding('units', 'fund', Basis.FUND_UNITS, D('5'), price=self.prices)
        days = {FRIDAY: AccountDay((position,)),
                SATURDAY: AccountDay((position,), {'PLN': D('50')}, D('50'))}
        fund = history(days, AccountForm.INVESTMENT_FUND)
        with_exception = replace(fund, fund_exception_source=SOURCE)
        result = oki_tax_from_daily(2027, {'fund': with_exception}, self.registry)
        self.assertEqual(result.accounts['fund'].annual_averages.savings_pln, D('500'))
        self.assertEqual(result.accounts['fund'].adjusted_deposits_pln, D(0))
        without = oki_tax_from_daily(2027, {'fund': fund}, self.registry)
        self.assertEqual(without.accounts['fund'].annual_averages.savings_pln, D('525'))
        with self.assertRaisesRegex(ValueError, r'23\(5\)'):
            oki_tax_from_daily(2027, {'fund': replace(with_exception, account_form=AccountForm.BANK)},
                               self.registry)

    def test_treasury_savings_and_discount_valuation(self):
        savings = Holding('savings-lot', 'savings', Basis.TREASURY_SAVINGS, D('3'),
                          price=SavingsBond(D('100'), UnitPrices({SATURDAY: D('9')})))
        discount = Holding('bill-lot', 'bill', Basis.DISCOUNT, D('10'),
                           price=DiscountSecurity(D('90'), D('100'), FRIDAY, SUNDAY))
        result = self.calculate({SATURDAY: AccountDay((savings, discount))})
        self.assertEqual(result.daily[SATURDAY], DailyValues(D('1277'), D(0), D(0)))

    def test_sales_receivable_replaces_market_position(self):
        sold = Holding('lot', 'share', Basis.LISTED, D('2'), sale_receivable_id='cash-due')
        due = Holding('cash-due', 'pln', Basis.RECEIVABLE, D('190'))
        result = self.calculate({MONDAY: AccountDay((sold, due))})
        self.assertEqual(result.daily[MONDAY].investment_pln, D('190'))
        with self.assertRaisesRegex(ValueError, 'sale receivable'):
            self.calculate({MONDAY: AccountDay((sold,))})

    def test_transfer_starts_next_day_without_a_deposit_or_double_valuation(self):
        position = Holding('moved-lot', 'share', Basis.LISTED, D('1'), price=self.prices)
        source = history({FRIDAY: AccountDay((position,)), SATURDAY: AccountDay()})
        target = history({FRIDAY: AccountDay(), SATURDAY: AccountDay((position,))})
        transfer = Transfer('source', 'target', 'moved-lot', 'share', D('1'), FRIDAY)
        result = oki_tax_from_daily(2027, {'source': source, 'target': target}, self.registry,
                                    transfers=[transfer])
        self.assertEqual(result.accounts['source'].annual_averages.investment_pln, D('50'))
        self.assertEqual(result.accounts['target'].annual_averages.investment_pln, D('50'))
        self.assertEqual(result.accounts['target'].adjusted_deposits_pln, D(0))
        self.assertEqual(result.tax.annual_averages.investment_pln, D('100'))
        with self.assertRaisesRegex(ValueError, 'Inconsistent transfer'):
            oki_tax_from_daily(2027, {'source': source, 'target': replace(target, days={
                FRIDAY: AccountDay((position,)), SATURDAY: AccountDay((position,)),
            })}, self.registry, transfers=[transfer])

    def test_missing_eligibility_and_inconsistent_asset_valuation_fail_closed(self):
        cash = Holding('cash', 'unknown', Basis.CASH, D('10'))
        with self.assertRaisesRegex(ValueError, 'requires_verification'):
            self.calculate({FRIDAY: AccountDay((cash,))})
        with self.assertRaisesRegex(ValueError, 'basis conflicts'):
            self.calculate({FRIDAY: AccountDay((replace(cash, instrument_id='share'),))})
        with self.assertRaisesRegex(ValueError, 'Currency conflicts'):
            self.calculate({FRIDAY: AccountDay((replace(cash, instrument_id='pln', currency='EUR'),))})
