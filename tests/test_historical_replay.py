from datetime import date, timedelta
from decimal import Decimal as D
import unittest

from global_agent.backtest import WARMUP, run
from ops.historical_replay.tape import spot_window, timestamp


class HistoricalReplayTests(unittest.TestCase):
    def test_calendar_rejects_gaps_and_duplicates(self):
        day = date(2021, 1, 1)
        candle = dict(timestamp=str(timestamp(day)), open='100', high='110', low='90',
                      close='105', volume='2')
        payload = dict(data=dict(pair='BTC/EUR', ohlc=[candle]))
        self.assertEqual(spot_window('BTC-EUR', day, day, lambda _: payload), {day: (D(100), D(105))})
        with self.assertRaisesRegex(ValueError, 'missing'):
            spot_window('BTC-EUR', day, day + timedelta(days=1), lambda _: payload)
        payload['data']['ohlc'].append(candle.copy())
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            spot_window('BTC-EUR', day, day, lambda _: payload)

    def test_close_cannot_change_same_session_fills(self):
        day = date(2021, 1, 1)
        tape = [(day + timedelta(days=i), {'BTC-EUR': (D(100 + i), D(100 + i))})
                for i in range(WARMUP + 2)]
        base = run(tape, 'crypto', 'BTC-EUR', trace_fills=True)['profiles']
        signal_day, values = tape[WARMUP]
        tape[WARMUP] = (signal_day, {'BTC-EUR': (values['BTC-EUR'][0], D(65))})
        changed = run(tape, 'crypto', 'BTC-EUR', trace_fills=True)['profiles']
        for strategy in 'ABCDE':
            on_signal_day = lambda result: [fill for fill in result[strategy]['fill_history']
                                            if fill['day'] == signal_day.isoformat()]
            self.assertEqual(on_signal_day(base), on_signal_day(changed))
        self.assertTrue(base['A']['fill_history'])
        self.assertNotEqual(base['A']['fill_history'], changed['A']['fill_history'])
