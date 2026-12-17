from dataclasses import replace
from datetime import date
from decimal import Decimal as D
import json
from pathlib import Path
import unittest

from global_agent.account_comparison import Bar, FXFix, MarketDay
from ops.paper_market_data.check import coverage


PLAN = json.loads((Path(__file__).parents[1] / 'ops/paper_market_data/2027-calendar.json').read_text())
BENCHMARK = dict(PLAN['benchmark'], prior_close='100')
JAN_6 = date(2027, 1, 6)
JAN_7 = date(2027, 1, 7)
XETR = frozenset({'EUNA', 'SAP', 'VWCE'})
ALL = XETR | {'PKOBP'}


def synthetic_frames():
    frames = []
    benchmark = D('100')
    for day, fixing, opened in (
        (1, date(2026, 12, 31), ()),
        (2, date(2026, 12, 31), ()),
        (3, date(2026, 12, 31), ()),
        (4, date(2026, 12, 31), ALL),
        (5, date(2027, 1, 4), ALL),
        (6, date(2027, 1, 5), XETR),
    ):
        if 'PKOBP' in opened:
            benchmark += 1
        frames.append(MarketDay(
            date(2027, 1, day), {symbol: Bar(D(10), D(11)) for symbol in opened}, ALL.difference(opened),
            {'EUR': FXFix(fixing, D('4.20'))}, benchmark, D(0), (), True, prior_nbp_day=fixing,
        ))
    return frames


class CoverageTests(unittest.TestCase):
    def test_future_full_year_reports_actual_gaps_and_planned_session_totals(self):
        result = coverage(PLAN, [], None, end=date(2027, 12, 31), as_of=date(2026, 12, 17))
        self.assertEqual(result['status'], 'blocked')
        self.assertFalse(result['benchmark_prior_close'])
        self.assertEqual(result['unfinished_days'], 365)
        self.assertEqual(result['planned_sessions'], {'XETR': 256, 'XWAR': 251})
        self.assertEqual(sum(result['required_bars'].values()), 1019)
        self.assertEqual(result['first_gap']['price:PKOBP'], '2027-01-04')

    def test_synthetic_prefix_includes_venue_specific_holiday(self):
        result = coverage(PLAN, synthetic_frames(), BENCHMARK, end=JAN_6, as_of=JAN_7)
        self.assertEqual(result['status'], 'coverage_complete')
        self.assertEqual(result['planned_sessions'], {'XETR': 3, 'XWAR': 2})
        self.assertEqual(result['covered_days']['prior_eur_days'], 6)

    def test_closed_symbol_cannot_hide_missing_scheduled_price(self):
        frames = synthetic_frames()
        frame = frames[-1]
        frames[-1] = replace(frame, bars={symbol: bar for symbol, bar in frame.bars.items() if symbol != 'SAP'},
                             closed=frame.closed | {'SAP'})
        result = coverage(PLAN, frames, BENCHMARK, end=JAN_6, as_of=JAN_7)
        self.assertEqual(result['status'], 'blocked')
        self.assertEqual(result['first_gap']['price:SAP'], '2027-01-06')
        self.assertEqual(result['covered_days']['session_days'], 5)

    def test_fx_action_and_benchmark_holes_are_reported_together(self):
        frames = synthetic_frames()
        frames[-1] = replace(frames[-1], fx={'EUR': FXFix(JAN_6, D('4.2'))},
                             unsupported_actions=('split',), benchmark_close=D(200))
        result = coverage(PLAN, frames, BENCHMARK, end=JAN_6, as_of=JAN_7)
        self.assertEqual(result['status'], 'blocked')
        for field in ('prior_eur_days', 'corporate_action_days', 'benchmark_days'):
            self.assertEqual(result['first_gap'][field], '2027-01-06')

    def test_benchmark_requires_prior_session_close(self):
        result = coverage(PLAN, synthetic_frames(), dict(BENCHMARK, prior_session='2026-12-31'),
                          end=JAN_6, as_of=JAN_7)
        self.assertEqual(result['status'], 'blocked')
        self.assertFalse(result['benchmark_prior_close'])

    def test_rejects_duplicate_and_unfinished_inputs(self):
        frames = synthetic_frames()
        with self.assertRaisesRegex(ValueError, 'unfinished market day'):
            coverage(PLAN, frames, BENCHMARK, end=JAN_6, as_of=JAN_6)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            coverage(PLAN, frames + [frames[-1]], BENCHMARK, end=JAN_6, as_of=JAN_7)
