from datetime import date, datetime, timedelta, timezone
from decimal import Decimal as D
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from global_agent.account_comparison import Dividend
from global_agent.backtest import WARMUP, run
from global_agent.ike_emakler import TradeTerms
from global_agent.ledger import Ledger
from ops.gpw_replay.run import START, qualify_events, replay
from ops.strategy_research.policy import Policy


class RiskResearchTest(unittest.TestCase):
    def test_control_ledger_matches_default_trade_and_risk_history(self):
        first = date(2021, 1, 1)
        tape = [(first + timedelta(days=i), {'BTC-EUR': (D(100 + i), D(100 + i))})
                for i in range(WARMUP + 10)]
        expected = run(tape, 'crypto', 'BTC-EUR', trace_fills=True)
        control = run(tape, 'crypto', 'BTC-EUR', trace_fills=True, research=Policy('control'))
        self.assertEqual(expected, control)

    def test_flat_peak_stop_and_one_explicit_restart(self):
        day = date(2021, 1, 1)
        now = [datetime(2021, 1, 1, tzinfo=timezone.utc)]
        account = 'B:crypto'
        with TemporaryDirectory() as tmp:
            ledger = Ledger(Path(tmp) / 'risk.db', clock=lambda: now[0])

            def q(price):
                return {'BTC': (D(price), D(price), now[0])}

            ledger.execute(account, 'open', 'BTC', 'buy', 8, q(100), 0, market_open=True, approved=True)
            now[0] += timedelta(days=1)
            ledger.mark(account, q(1000))
            now[0] += timedelta(days=1)
            ledger.execute(account, 'close', 'BTC', 'sell', 8, q(100), 0, market_open=True, approved=True)
            now[0] += timedelta(days=30)

            def observe(policy, days):
                for i in range(days):
                    with ledger.tx() as db:
                        row, positions = ledger._account(db, account)
                        policy.close('B', day + timedelta(i), row, positions,
                                     D(row['cash']), (False, False, True))

            recovery = [D(100)] * 19 + [D(105)]
            control, restart = Policy('control'), Policy('restart')
            observe(control, 31)
            control.before_entries(ledger, account, now[0].date(), recovery)
            self.assertTrue(ledger.mark(account, q(100))['risk_blocked'])
            observe(restart, 29)
            restart.before_entries(ledger, account, now[0].date(), recovery)
            self.assertFalse(restart.restarted)
            observe(restart, 1)
            restart.before_entries(ledger, account, now[0].date(), [D(100)] * 20)
            self.assertFalse(restart.restarted)
            restart.before_entries(ledger, account, now[0].date(), recovery)
            self.assertEqual(restart.restarted['B']['old_peak'], D(27200))
            self.assertEqual(restart.trade_fraction('B'), D('.015'))
            self.assertFalse(ledger.mark(account, q(100))['risk_blocked'])
            self.assertEqual(len(restart.restarted), 1)


class GpwResearchTest(unittest.TestCase):
    def test_reconciles_ex_date_and_pays_on_payment_date(self):
        before = START - timedelta(days=1)
        ex = START + timedelta(days=1)
        pay = ex + timedelta(days=1)
        dates = [before, START, ex, pay]
        stock = {d: (D(10), D(10), D(0)) for d in dates}
        stock[ex] = stock[pay] = (D(8), D(8), D(0))
        action = Dividend(str(ex), 'PKOBP', ex, pay, 'PLN', D(2), D(0), D(0), 'https://example.test')
        with self.assertRaisesRegex(ValueError, 'Unreconciled'):
            qualify_events(dates, stock, {})
        qualify_events(dates, stock, {ex: action})
        terms = TradeTerms(*(D(0) for _ in range(5)))
        passive = replay(dates, stock, {ex: action}, terms)['E']
        self.assertEqual([v for _, v in passive['history']], [D(20000)] * 3)
        self.assertEqual(passive['dividends'], [(START, 0), (ex, 0), (pay, D(4000))])
