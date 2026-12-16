from dataclasses import replace
from decimal import Decimal as D
import unittest

from global_agent.oki_tax import (
    AnnualAverages, AssetFacts, AssetKind, Bucket, classify_oki_asset, oki_asset_tax,
)


class OkiTaxTest(unittest.TestCase):
    def test_admission_is_required_before_exemption(self):
        facts = AssetFacts(AssetKind.TREASURY_SAVINGS_BOND)
        self.assertEqual(classify_oki_asset(2027, facts), Bucket.REVIEW)
        self.assertEqual(classify_oki_asset(2027, replace(facts, admitted_to_oki=False)),
                         Bucket.INELIGIBLE)
        self.assertEqual(classify_oki_asset(2027, replace(facts, admitted_to_oki=True)),
                         Bucket.SAVINGS)
        for year in (2026, 2028):
            with self.subTest(year=year), self.assertRaises(ValueError):
                classify_oki_asset(year, facts)

    def test_deposits_and_cash_depend_on_currency_and_account_form(self):
        cash = AssetFacts(AssetKind.BROKER_CASH_OR_RECEIVABLE, True, pln_denomination=True)
        for facts, expected in (
            (cash, Bucket.REVIEW),
            (replace(cash, services_treasury_savings_bonds=True), Bucket.SAVINGS),
            (replace(cash, services_treasury_savings_bonds=False), Bucket.INVESTMENT),
            (replace(cash, pln_denomination=False), Bucket.NO_EXEMPTION),
            (AssetFacts(AssetKind.BANK_CASH, True, pln_denomination=True), Bucket.REVIEW),
            (AssetFacts(AssetKind.BANK_CASH, True, pln_denomination=True, structured=False),
             Bucket.SAVINGS),
            (AssetFacts(AssetKind.BANK_CASH, True, pln_denomination=True, structured=True),
             Bucket.NO_EXEMPTION),
        ):
            with self.subTest(facts=facts):
                self.assertEqual(classify_oki_asset(2027, facts), expected)

    def test_share_capital_and_bond_nominal_are_distinct_from_trading_currency(self):
        bond = AssetFacts(AssetKind.BOND, True, pln_nominal=True)
        for facts, expected in (
            (AssetFacts(AssetKind.SHARE_OR_SUBSCRIPTION_RIGHT, True, pln_denomination=True),
             Bucket.REVIEW),
            (AssetFacts(AssetKind.SHARE_OR_SUBSCRIPTION_RIGHT, True, pln_share_capital=True),
             Bucket.INVESTMENT),
            (AssetFacts(AssetKind.SHARE_OR_SUBSCRIPTION_RIGHT, True, pln_share_capital=False),
             Bucket.NO_EXEMPTION),
            (bond, Bucket.REVIEW),
            (replace(bond, structured=True), Bucket.NO_EXEMPTION),
            (replace(bond, structured=False), Bucket.INVESTMENT),
            (AssetFacts(AssetKind.COVERED_BOND, True, pln_nominal=True), Bucket.INVESTMENT),
            (AssetFacts(AssetKind.TREASURY_BILL, True, pln_nominal=True), Bucket.SAVINGS),
            (AssetFacts(AssetKind.OTHER, True), Bucket.NO_EXEMPTION),
        ):
            with self.subTest(facts=facts):
                self.assertEqual(classify_oki_asset(2027, facts), expected)

    def test_etf_fund_policy_and_risk_gate_both_exemptions(self):
        fund = AssetFacts(AssetKind.COLLECTIVE_INVESTMENT, True, art_26_1_2_fund_type=True,
                          retail_collective_priip=True, risk_indicator=1)
        for facts, expected in (
            (fund, Bucket.REVIEW),
            (replace(fund, policy_qualified_asset_share=D('.6999')), Bucket.NO_EXEMPTION),
            (replace(fund, policy_qualified_asset_share=D('.70')), Bucket.SAVINGS),
            (replace(fund, policy_qualified_asset_share=D('.70'), risk_indicator=2),
             Bucket.INVESTMENT),
            (replace(fund, policy_qualified_asset_share=D('.70'), risk_indicator=None),
             Bucket.REVIEW),
            (replace(fund, policy_qualified_asset_share=D('.70'), risk_indicator=2,
                     art_26_1_2_fund_type=False), Bucket.NO_EXEMPTION),
        ):
            with self.subTest(facts=facts):
                self.assertEqual(classify_oki_asset(2027, facts), expected)
        with self.assertRaises(ValueError):
            classify_oki_asset(2027, replace(fund, policy_qualified_asset_share=D('1.01')))
        with self.assertRaises(ValueError):
            classify_oki_asset(2027, replace(fund, risk_indicator=8))

    def test_savings_have_priority_across_all_accounts(self):
        result = oki_asset_tax(2027, {
            'one': AnnualAverages(D('20000'), D('70000'), D('0')),
            'two': AnnualAverages(D('10000'), D('10000'), D('10000')),
        })
        self.assertEqual(result.annual_averages, AnnualAverages(D('30000'), D('80000'), D('10000')))
        self.assertEqual(result.savings_exempt_pln, D('25000'))
        self.assertEqual(result.investment_exempt_pln, D('75000'))
        self.assertEqual(result.taxable_value_pln, D('20000'))
        self.assertEqual(result.tax_pln, D('170'))

    def test_caps_and_rounding(self):
        for averages, tax in (
            (AnnualAverages(D('25000'), D('75000'), D(0)), D(0)),
            (AnnualAverages(D(0), D('100000'), D(0)), D(0)),
            (AnnualAverages(D('30000'), D(0), D(0)), D('43')),
            (AnnualAverages(D(0), D(0), D('58.49')), D(0)),
            (AnnualAverages(D(0), D(0), D('58.50')), D(1)),
        ):
            with self.subTest(averages=averages):
                self.assertEqual(oki_asset_tax(2027, {'one': averages}).tax_pln, tax)

    def test_unavailable_year_and_missing_or_invalid_averages(self):
        valid = {'one': AnnualAverages(D(0), D(0), D(0))}
        invalid = {'one': AnnualAverages(D(0), D('NaN'), D(0))}
        for year, values in ((2026, valid), (2028, valid), (2027, {}), (2027, invalid)):
            with self.subTest(year=year, values=values), self.assertRaises(ValueError):
                oki_asset_tax(year, values)
