"""Diagnostics and explicit hypotheses for the temporary offline backtest ledger."""
from collections import defaultdict
from contextlib import closing, contextmanager
from datetime import timedelta
from decimal import Decimal as D
from statistics import mean
import sqlite3

from global_agent.backtest import WARMUP
from global_agent.ledger import Ledger


class ResearchLedger(Ledger):
    """Keep transactions and identical valuation logic in disposable memory."""

    @contextmanager
    def tx(self):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            yield self.db
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

    def __init__(self, path, clock, db):
        self.db = db
        super().__init__(path, clock=clock)


class Policy:
    def __init__(self, mode):
        if mode not in ('control', 'low_turnover', 'restart'):
            raise ValueError('Unknown research mode')
        self.mode = mode
        self.days = defaultdict(dict)
        self.rejections = defaultdict(lambda: defaultdict(list))
        self.flat_days = defaultdict(int)
        self.latest_fill = {}
        self.restarted = {}
        self.stopped = set()
        self.stress_stop = set()

    @contextmanager
    def ledger(self, path, clock):
        with closing(sqlite3.connect(':memory:', isolation_level=None)) as db:
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA foreign_keys=ON')
            yield ResearchLedger(path, clock, db)

    def reject(self, profile, day, reason):
        self.rejections[profile][day].append(reason)

    def filled(self, profile, symbol, side, day):
        self.latest_fill[profile, symbol] = day

    def close(self, profile, day, row, positions, equity, blocks):
        cash = D(row['cash'])
        self.days[profile][day] = dict(equity=equity, cash=cash, peak=D(row['peak']),
                                       held=len(positions), blocks=blocks)
        self.flat_days[profile] = self.flat_days[profile] + 1 if not positions and blocks[2] else 0
        if profile in self.restarted and equity <= self.restarted[profile]['cash'] * D('.97'):
            self.stopped.add(profile)
        if any(blocks):
            self.stress_stop.add(profile)
        else:
            self.stress_stop.discard(profile)

    def hold(self, profile, symbol, day, closes, original):
        if profile in self.stopped:
            return False
        if self.mode != 'low_turnover' or profile in self.stress_stop or len(closes) < WARMUP:
            return original
        return original or closes[-1] >= mean(closes[-WARMUP:]) * D('.99')

    def enter(self, profile, symbol, day, closes, fee, spread, slip):
        if profile in self.stopped:
            self.reject(profile, day, 'restart_loss_stop')
            return False
        if self.mode != 'low_turnover':
            return True
        last = self.latest_fill.get((profile, symbol))
        required = 1 + 2 * fee + spread + 2 * slip + D('.005')
        if (day.weekday() != 0 or (last and day - last < timedelta(days=7))
                or closes[-1] <= mean(closes[-WARMUP:]) * required):
            self.reject(profile, day, 'turnover_filter')
            return False
        return True

    def trade_fraction(self, profile):
        return D('.015') if profile in self.restarted else D('.045')

    def entry_exposure(self, profile, default):
        return default

    def before_entries(self, ledger, account, day, benchmark_closes):
        profile, kind = account.split(':')
        if (self.mode != 'restart' or kind != 'crypto' or profile in self.restarted
                or self.flat_days[profile] < 30 or len(benchmark_closes) < WARMUP
                or benchmark_closes[-1] < mean(benchmark_closes[-WARMUP:]) * D('1.02')):
            return
        with ledger.tx() as db:
            row, positions = ledger._account(db, account)
            cash, old_peak = D(row['cash']), D(row['peak'])
            if positions or cash > old_peak * D('.90'):
                return
            # This ledger exists only inside backtest.run's disposable directory.
            db.execute('UPDATE accounts SET peak=? WHERE id=?', (str(cash), account))
            self.restarted[profile] = dict(day=day, cash=cash, old_peak=old_peak)
