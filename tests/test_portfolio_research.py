from datetime import date
from decimal import Decimal as D
import unittest

from global_agent.ike_emakler import TradeTerms
from ops.portfolio_research.engine import cash_schedule, replay, summarize
from ops.portfolio_research.run import WarsawRisk

ZERO_TERMS = TradeTerms(*(D(0) for _ in range(5)))


class PortfolioResearchTests(unittest.TestCase):
    def test_deposits_do_not_create_return_or_mask_opening_gap(self):
        start, later = date(2022, 1, 3), date(2022, 2, 1)
        dates = [start, later]
        flows = cash_schedule(dates, D(500))
        prices = {'A': {start: (D(100), D(100)), later: (D(110), D(99))}}
        history = replay(dates, prices, ZERO_TERMS, flows, {'A': D(1)}, 'hold')
        stats = summarize(history, flows, start, later)
        self.assertEqual(stats['contributions_pln'], D(20500))
        self.assertEqual(stats['final_pln'], D(19800 + 4 * 99 + 60))
        factor = D(22000) / D(20000) * stats['final_pln'] / D(22500)
        self.assertEqual(stats['twr'], factor - 1)
        self.assertLess(stats['xirr'], 0)

    def test_unspent_deposits_can_fund_later_whole_share(self):
        dates = [date(2022, m, 3) for m in range(1, 4)]
        flows = cash_schedule(dates, D(500))
        prices = {'A': dict.fromkeys(dates, (D(1000), D(1000)))}
        history = replay(dates, prices, ZERO_TERMS, flows, {'A': D(1)}, 'hold')
        stats = summarize(history, flows, dates[0], dates[-1])
        self.assertEqual([r['fills'] for r in history], [1, 1, 2])
        self.assertEqual(stats['twr'], 0)
        self.assertEqual(stats['days_under_water_max'], 0)
        self.assertAlmostEqual(stats['xirr'], D(0))

    def test_dividend_belongs_to_ex_open_holder_and_settles_without_jump(self):
        days = [date(2022, 1, d) for d in (3, 4, 5)]
        prices = {'A': dict(zip(days, [(D(10), D(10)), (D(9), D(9)), (D(9), D(9))]))}
        history = replay(days, prices, ZERO_TERMS, cash_schedule(days), {'A': D(1)}, 'hold',
                         dividends={days[1]: [('A', days[2], D(1))]})
        self.assertEqual([r['value'] for r in history], [D(20000)] * 3)
        self.assertEqual([r['unit'] for r in history], [D(1)] * 3)

    def test_foreign_dividend_uses_each_sessions_rate_until_payment(self):
        days = [date(2022, 1, d) for d in (3, 4, 5)]
        prices = {'A': dict(zip(days, [(D(10), D(10)), (D(8), D(8)), (D(8), D(8))]))}
        history = replay(days, prices, ZERO_TERMS, cash_schedule(days), {'A': D(1)}, 'hold',
                         dividends={days[1]: [('A', days[2], D(1))]},
                         dividend_fx=dict(zip(days, map(D, (2, 2, 3)))))
        self.assertEqual([r['value'] for r in history], [D(20000), D(20000), D(22000)])

    def test_warsaw_stop_cannot_reenter_after_apparent_recovery(self):
        first, later = date(2022, 1, 1), date(2022, 1, 2)
        names = ('A', 'B', 'C')
        prior = {s: {first: [], later: [D(100)] * 19 + [D(105)]} for s in names}
        policy = WarsawRisk(names, prior)
        self.assertEqual(sum(policy(first, D('.85'), D(1), dict.fromkeys(names, 0)).values()), 0)
        self.assertEqual(sum(policy(later, D(1), D(1), dict.fromkeys(names, 0)).values()), 0)
        self.assertEqual(policy.stop_day, first)

    def test_group_budget_gives_priority_to_already_held_asset(self):
        day = date(2022, 1, 3)
        names = ('A', 'B', 'C', 'D', 'E')
        prior = {s: {day: [D(100)] * 19 + [D(105)]} for s in names}
        groups = dict(A='bank', B='bank', C='retail', D='software', E='broad')
        policy = WarsawRisk(names, prior, groups=groups)
        targets = policy(day, D(1), D(1), dict(A=0, B=1, C=0, D=0, E=0))
        self.assertEqual(targets, dict(A=0, B=D('.2'), C=D('.2'), D=D('.2'), E=0))
