from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal as D
from pathlib import Path
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from global_agent.account_comparison import (
    Bar, Benchmark, Dividend, FXFix, MarketDay, MissingPaperData, Portfolio, compare_accounts,
)
from global_agent.account_paper import STATE_FILE, advance, encode, reference_portfolios
from global_agent.ike_emakler import Commission, Listing, MBANK_EMAKLER, SecurityType, TradeTerms
from global_agent.oki_tax import AssetFacts, AssetKind, Bucket
from global_agent.paper_catalog import DEFAULT_CATALOG, Account, Instrument, PaperCatalog


START = date(2027, 1, 4)
SELECTED = date(2026, 12, 16)
SOURCE = 'https://example.test/verified-paper-fixture'
BENCHMARK = Benchmark('Synthetic PLN total return', SOURCE, D(100))
FREE = TradeTerms(*(D(0) for _ in range(5)))
DOMESTIC = Instrument('PL', 'PLTEST000001', 'XWAR', 'PLN', SELECTED, SELECTED, None,
                      (SOURCE,), True, True,
                      AssetFacts(AssetKind.SHARE_OR_SUBSCRIPTION_RIGHT, True, pln_share_capital=True))
FOREIGN = Instrument('DE', 'DETEST000001', 'XETR', 'EUR', SELECTED, SELECTED, None,
                     (SOURCE,), True, True,
                     AssetFacts(AssetKind.SHARE_OR_SUBSCRIPTION_RIGHT, True, pln_share_capital=False))
CATALOG = PaperCatalog((DOMESTIC, FOREIGN))
FREE_BROKER = replace(MBANK_EMAKLER, domestic=Commission(D(0), D(0)), foreign=Commission(D(0), D(0)),
                      foreign_fx_margin=D(0), full_spread=D(0), slippage_per_side=D(0), listings=(
                          Listing(DOMESTIC.isin, 'XWAR', 'PLN', SecurityType.STOCK),
                          Listing(FOREIGN.isin, 'XETR', 'EUR', SecurityType.STOCK),
                      ))


def portfolio(name, account, symbol='PL', strategy='E', pool=None, costs=FREE):
    return Portfolio(name, account, strategy, ((symbol, D(1)),),
                     None if account == Account.IKE else costs, pool)


def day(index, symbols=('PL',), *, opening='10', closing='10', cash='0', benchmark='100', dividends=()):
    calendar_day = START + timedelta(days=index)
    fix_day = calendar_day - timedelta(days=1)
    while fix_day.weekday() > 4:
        fix_day -= timedelta(days=1)
    return MarketDay(calendar_day, {symbol: Bar(D(opening), D(closing)) for symbol in symbols},
                     frozenset(), {'EUR': FXFix(fix_day, D(4))},
                     D(benchmark), D(cash), dividends, True, prior_nbp_day=fix_day)


def compare(frames, specs, **overrides):
    params = dict(selected_on=SELECTED, emakler=FREE_BROKER)
    params.update(overrides)
    return compare_accounts(frames, specs, CATALOG, BENCHMARK, **params)


class ComparisonTest(unittest.TestCase):
    def test_expanded_catalog_checks_legal_group_and_broker_terms(self):
        for symbol in ('EUNK', 'VUSA'):
            item = DEFAULT_CATALOG.lookup(symbol, START, known_on=SELECTED)
            DEFAULT_CATALOG.check_account(Account.IKE, item, START, known_on=SELECTED)
            self.assertEqual(MBANK_EMAKLER.terms_for(item.isin, item.mic, item.currency).commission_rate, 0)
            with self.assertRaisesRegex(ValueError, 'requires_verification'):
                DEFAULT_CATALOG.check_account(Account.OKI_GLOBAL, item, START, known_on=SELECTED)
        self.assertEqual(DEFAULT_CATALOG.oki_bucket('PKOBP', START, known_on=SELECTED), Bucket.INVESTMENT)
        self.assertEqual(DEFAULT_CATALOG.oki_bucket('SAP', START, known_on=SELECTED), Bucket.NO_EXEMPTION)

    def test_market_requires_known_before_selection_and_complete_observations(self):
        spec = portfolio('taxable', Account.ORDINARY)
        with self.assertRaisesRegex(ValueError, 'point-in-time'):
            compare([day(0)], [spec], selected_on=SELECTED - timedelta(days=1))
        with self.assertRaisesRegex(MissingPaperData, 'session coverage'):
            compare([replace(day(0), bars={})], [spec])
        with self.assertRaisesRegex(MissingPaperData, 'corporate actions'):
            compare([replace(day(0), corporate_actions_complete=False)], [spec])
        with self.assertRaisesRegex(MissingPaperData, 'corporate actions'):
            compare([replace(day(0), unsupported_actions=('split',))], [spec])
        with self.assertRaisesRegex(MissingPaperData, 'prior NBP'):
            compare([replace(day(0, ('DE',)), fx={'EUR': FXFix(START, D(4))})],
                    [portfolio('foreign', Account.ORDINARY, 'DE')])
        with self.assertRaisesRegex(MissingPaperData, 'next calendar date'):
            compare([day(0), day(2)], [spec])

    def test_dividends_accrue_before_open_and_only_settle_on_pay_date(self):
        event = Dividend('synthetic-dividend', 'DE', day(1).day, day(2).day, 'EUR',
                         D(1), D('.15'), D('.15'), SOURCE)
        frames = [day(0, ('DE',), cash='1000'), day(1, ('DE',), dividends=(event,)), day(2, ('DE',))]
        result = compare(frames, [portfolio('ike', Account.IKE, 'DE'),
                                  portfolio('ordinary', Account.ORDINARY, 'DE')])
        ike, ordinary = (result['portfolios'][key] for key in ('ike', 'ordinary'))
        self.assertEqual(ike['history'][1]['net_pln'], D(1085))
        self.assertEqual(ordinary['history'][1]['tax_reserve_pln'], D(0))
        self.assertEqual(ike['foreign_withholding_pln'], D(15))
        self.assertEqual(ike['cash_pln'], D(85))
        self.assertEqual(ike['net_pln'], D(1085))
        self.assertEqual(ordinary['net_pln'], D(1081))
        no_entitlement = compare([day(0, ('DE',)), day(1, ('DE',), cash='1000', dividends=(event,)),
                                  day(2, ('DE',))], [portfolio('ike', Account.IKE, 'DE')])
        self.assertEqual(no_entitlement['portfolios']['ike']['dividends_gross_pln'], D(0))

    def test_foreign_dividend_fx_margin_is_an_economic_cost(self):
        event = Dividend('synthetic-dividend', 'DE', day(1).day, day(1).day, 'EUR',
                         D(1), D('.15'), D('.15'), SOURCE)
        before = compare([day(0, ('DE',), cash='1000')], [portfolio('ike', Account.IKE, 'DE')],
                         emakler=replace(FREE_BROKER, foreign_fx_margin=D('.001')))
        after = compare([day(0, ('DE',), cash='1000'), day(1, ('DE',), dividends=(event,))],
                        [portfolio('ike', Account.IKE, 'DE')],
                        emakler=replace(FREE_BROKER, foreign_fx_margin=D('.001')))
        initial = before['portfolios']['ike']
        settled = after['portfolios']['ike']
        expected = D(initial['positions']['DE']) * D('3.4')
        self.assertEqual(settled['fx_cost_pln'] - initial['fx_cost_pln'], expected * D('.001'))
        self.assertEqual(settled['cash_pln'] - initial['cash_pln'], expected * D('.999'))

    def test_costs_and_benchmark_apply_to_the_same_flow(self):
        terms = TradeTerms(D('.01'), D(0), D('.0025'), D('.002'), D('.001'))
        frames = [day(0, ('DE',), cash='1000', benchmark='102'),
                  day(1, ('DE',), cash='180', benchmark='105', closing='8')]
        result = compare(frames, [portfolio('paid', Account.ORDINARY, 'DE', costs=terms),
                                  portfolio('ike', Account.IKE, 'DE')])
        for row in result['portfolios'].values():
            self.assertEqual([x['contribution_pln'] for x in row['history']], [D('1000'), D('180')])
            self.assertAlmostEqual(row['history'][-1]['benchmark_pln'], (D('1020') + D('180')) * D(105) / D(102))
        paid = result['portfolios']['paid']
        self.assertGreater(paid['commission_pln'], D(0))
        self.assertGreater(paid['fx_cost_pln'], D(0))
        self.assertGreater(paid['turnover'], D(0))
        self.assertGreater(paid['max_drawdown'], D(0))
        self.assertGreater(paid['annualized_volatility'], D(0))

    def test_closed_day_carries_prices_and_does_not_execute(self):
        frames = [day(0, cash='1000'), replace(day(1, cash='100'), bars={}, closed=frozenset({'PL'}))]
        row = compare(frames, [portfolio('poland', Account.OKI_POLAND)])['portfolios']['poland']
        self.assertEqual(row['simulated_fills'], 1)
        self.assertEqual(row['positions'], {'PL': 100})
        self.assertEqual(row['cash_pln'], D(100))
        self.assertEqual(row['net_pln'], D(1100))

    def test_pooled_oki_shares_one_budget_and_exemption(self):
        tape = [day(0, cash='160000')]
        pooled = compare(tape, [portfolio('one', Account.OKI_POLAND, pool='same'),
                                portfolio('two', Account.OKI_GLOBAL, pool='same')])
        pool = pooled['oki_pools']['pooled:same']
        self.assertEqual(pool['investment_exempt_pln'], D(100000))
        self.assertEqual(pool['tax_pln'], D(510))
        self.assertEqual(pool['benchmark_pln'], D(160000))
        self.assertEqual(pool['net_pln'], D(159490))
        self.assertEqual(pooled['portfolios']['one']['history'][0]['contribution_pln'], D(80000))
        self.assertEqual(pooled['portfolios']['two']['history'][0]['tax_reserve_pln'], D(255))
        alternative = compare(tape, [portfolio('one', Account.OKI_POLAND), portfolio('two', Account.OKI_GLOBAL)])
        self.assertEqual(alternative['oki_pools']['portfolio:one']['tax_pln'], D(510))
        self.assertEqual(alternative['portfolios']['two']['history'][0]['contribution_pln'], D(160000))

    def test_ike_limit_rejects_the_whole_comparison_if_equal_flows_cannot_apply(self):
        with self.assertRaisesRegex(ValueError, 'IKE room'):
            compare([day(0, cash='30099'), day(1, cash='0.01')], [portfolio('ike', Account.IKE)])

    def test_strategy_uses_previous_closes_and_tax_applies_after_disposal(self):
        baseline = [day(i, opening=str(10 + i), closing=str(10 + i), cash='1000' if i == 0 else '0')
                    for i in range(20)]
        spec = portfolio('trend', Account.ORDINARY, strategy='A')
        up = compare(baseline + [day(20, opening='30', closing='31')], [spec])['portfolios']['trend']
        down = compare(baseline + [day(20, opening='30', closing='11')], [spec])['portfolios']['trend']
        self.assertEqual(up['positions'], down['positions'])
        self.assertEqual(down['positions'], {'PL': 33})
        self.assertEqual(down['history'][-1]['tax_reserve_pln'], D(0))
        sold = compare(baseline + [day(20, opening='30', closing='11'), day(21, opening='40', closing='40')],
                       [spec])['portfolios']['trend']
        self.assertEqual(sold['positions'], {})
        self.assertEqual(sold['history'][-1]['tax_reserve_pln'], D(63))
        self.assertEqual(sold['net_pln'], D(1267))


class JournalTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.specs = [portfolio('ordinary', Account.ORDINARY), portfolio('oki', Account.OKI_POLAND)]

    def advance(self, inputs, specs=None):
        return advance(self.root, inputs, specs or self.specs, CATALOG, BENCHMARK,
                       selected_on=SELECTED, emakler=FREE_BROKER)

    def test_batch_restart_replay_conflict_and_recovery(self):
        frames = [day(0, cash='900'), day(1), day(2, closing='9')]
        first = self.advance(frames[:1])
        self.assertEqual(self.advance(frames[:1]), first)
        with self.assertRaisesRegex(MissingPaperData, 'session coverage'):
            self.advance([frames[1], replace(frames[2], bars={})])
        self.assertEqual(self.advance([]), first)
        result = self.advance(frames[1:])
        self.assertEqual(result, compare(frames, self.specs))
        self.assertEqual(self.advance([]), result)
        with self.assertRaisesRegex(ValueError, 'Conflicting replay'):
            self.advance([replace(frames[0], contribution_pln=D(901))])
        with self.assertRaisesRegex(ValueError, 'configuration differs'):
            self.advance([], [self.specs[0]])
        self.assertEqual(self.advance([]), result)

    def test_existing_unrelated_db_remains_untouched(self):
        legacy = self.root / 'ledger.sqlite3'
        legacy.write_bytes(b'old-ledger-fixture')
        self.advance([day(0, cash='900')])
        self.assertEqual(legacy.read_bytes(), b'old-ledger-fixture')
        self.assertEqual((self.root / STATE_FILE).stat().st_mode & 0o777, 0o600)

    def test_cli_runs_reference_a_to_e_under_three_account_types_and_ordinary(self):
        config = self.root / 'config.json'
        tape = self.root / 'tape.json'
        config.write_text(encode(dict(selected_on=SELECTED, benchmark=BENCHMARK)))
        refs = ('PKOBP', 'SAP', 'VWCE', 'EUNA')
        tape.write_text(encode([day(0, refs, cash='1000'), day(1, refs, closing='11')]))
        proc = subprocess.run([sys.executable, '-m', 'global_agent.account_paper',
                               '--state-dir', str(self.root / 'paper'),
                               '--configuration', str(config), '--market-days', str(tape)],
                              capture_output=True, text=True, check=True)
        report = json.loads(proc.stdout)
        self.assertTrue(report['paper_only'])
        self.assertEqual(set(report['portfolios']), {spec.name for spec in reference_portfolios()})
        self.assertEqual(len(report['portfolios']), 20)
        self.assertTrue(all(len(item['history']) == 2 for item in report['portfolios'].values()))

    def test_eight_week_paper_tape_restarts_to_exactly_the_full_replay(self):
        refs = ('PKOBP', 'SAP', 'VWCE', 'EUNA')
        tape = []
        for index in range(56):
            price = str(100 + index if index < 37 else 153 - index)
            level = str(100 + index if index < 45 else 185 - index)
            frame = day(index, refs, opening=price, closing=price, benchmark=level,
                        cash='3000' if index % 14 == 0 else '0')
            if frame.day.weekday() > 4:
                frame = replace(frame, bars={}, closed=frozenset(refs),
                                benchmark_close=tape[-1].benchmark_close)
            tape.append(frame)
        specs = reference_portfolios(pooled_oki=True)
        reference = compare_accounts(tape, specs, DEFAULT_CATALOG, BENCHMARK, selected_on=SELECTED)
        for start in range(0, 56, 14):
            result = advance(self.root, tape[start:start + 14], specs, DEFAULT_CATALOG,
                             BENCHMARK, selected_on=SELECTED)
        self.assertEqual(result, reference)
        self.assertEqual(reference['contributions_pln'], D(12000))
        self.assertGreater(reference['benchmark']['max_drawdown'], D(0))
        self.assertGreater(reference['portfolios']['ike:A']['simulated_fills'], 0)
        self.assertEqual(reference['oki_pools']['pooled:E']['benchmark_pln'], reference['benchmark']['value_pln'])
