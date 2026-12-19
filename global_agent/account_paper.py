"""Append-only local paper comparison journal, separate from the existing ledgers."""

import argparse
from contextlib import closing
from dataclasses import asdict, is_dataclass
from datetime import date
from decimal import Decimal as D
import json
import os
from pathlib import Path
import sqlite3

from .account_comparison import Bar, Benchmark, Dividend, FXFix, MarketDay, Portfolio, compare_accounts
from .ike_emakler import MBANK_EMAKLER, TradeTerms
from .paper_catalog import DEFAULT_CATALOG, Account


STATE_FILE = 'account-comparison-paper.sqlite3'
APPLICATION_ID = 0x47544150
SCHEMA_VERSION = 1
PAPER_COSTS = TradeTerms(D('.0029'), D('5'), D('.0025'), D('.002'), D('.001'))


def reference_portfolios(*, pooled_oki: bool = False) -> tuple[Portfolio, ...]:
    """Illustrative A–E paper configurations. The caller can supply different weights."""
    weights = {
        Account.IKE: (('VWCE', D('.5')), ('EUNA', D('.5'))),
        Account.OKI_POLAND: (('PKOBP', D(1)),),
        Account.OKI_GLOBAL: (('SAP', D(1)),),
        Account.ORDINARY: (('PKOBP', D('.5')), ('SAP', D('.5'))),
    }
    return tuple(Portfolio(f'{account}:{strategy}', account, strategy, positions,
                           None if account == Account.IKE else PAPER_COSTS,
                           strategy if pooled_oki and account.is_oki else None)
                 for account, positions in weights.items() for strategy in 'ABCDE')


def _wire_default(value):
    if isinstance(value, D):
        if not value.is_finite():
            raise ValueError('Nonfinite paper input')
        plain = format(value, 'f')
        return plain.rstrip('0').rstrip('.') if '.' in plain else plain
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if is_dataclass(value):
        return asdict(value)
    raise TypeError(f'Unsupported paper state value {type(value).__name__}')


def encode(value) -> str:
    return json.dumps(value, default=_wire_default, sort_keys=True, separators=(',', ':'), allow_nan=False)


def decode_frame(row: dict) -> MarketDay:
    bars = {symbol: Bar(D(value['opening']), D(value['closing']))
            for symbol, value in row['bars'].items()}
    fx = {currency: FXFix(date.fromisoformat(value['published_on']), D(value['pln_per_unit']))
          for currency, value in row['fx'].items()}
    dividends = tuple(Dividend(
        value['event_id'], value['instrument_id'], date.fromisoformat(value['ex_on']),
        date.fromisoformat(value['paid_on']), value['currency'], D(value['gross_per_unit']),
        D(value['foreign_withholding_per_unit']), D(value['creditable_per_unit']), value['source'],
    ) for value in row['dividends'])
    prior_nbp_day = date.fromisoformat(row['prior_nbp_day']) if row.get('prior_nbp_day') else None
    return MarketDay(date.fromisoformat(row['day']), bars, frozenset(row['closed']), fx,
                     D(row['benchmark_close']), D(row['contribution_pln']), dividends,
                     row['corporate_actions_complete'], tuple(row.get('unsupported_actions', ())), prior_nbp_day)


def _open_state(root: Path) -> sqlite3.Connection:
    target = root / STATE_FILE
    if target.is_symlink():
        raise ValueError('Paper journal must be a regular file in its own directory')
    if not target.exists():
        try:
            fd = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            pass  # concurrent initialization is serialized by SQLite
        else:
            os.close(fd)
    return sqlite3.connect(target, timeout=10)


def _ensure_schema(db: sqlite3.Connection):
    application_id = db.execute('PRAGMA application_id').fetchone()[0]
    if application_id == APPLICATION_ID and db.execute('PRAGMA user_version').fetchone()[0] == SCHEMA_VERSION:
        return
    if application_id != 0 or db.execute('SELECT name FROM sqlite_schema LIMIT 1').fetchone():
        raise ValueError('The given database is not a compatible account paper journal')
    db.execute(f'PRAGMA application_id = {APPLICATION_ID}')
    db.execute(f'PRAGMA user_version = {SCHEMA_VERSION}')
    db.execute('CREATE TABLE settings (id INTEGER PRIMARY KEY CHECK(id=1), payload TEXT NOT NULL)')
    db.execute('CREATE TABLE market_days (day TEXT PRIMARY KEY, payload TEXT NOT NULL) WITHOUT ROWID')


def advance(root: Path, inputs, portfolios, catalog, benchmark: Benchmark, *, selected_on: date,
            emakler=MBANK_EMAKLER, panel_day=None, initial_day=None) -> dict:
    """Commit a common batch to all portfolios or roll back. Restart by replaying the journal."""
    specs = tuple(portfolios)
    # Config is sealed so historical lots, eligibility and pools cannot change on restart.
    config = encode(dict(portfolios=specs, catalog=catalog.records, broker=emakler,
                         benchmark=benchmark, selected_on=selected_on))
    with closing(_open_state(root)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        _ensure_schema(db)
        saved = db.execute('SELECT payload FROM settings WHERE id=1').fetchone()
        if saved is not None and saved[0] != config:
            raise ValueError('Paper journal configuration differs from its original configuration')
        if saved is None:
            db.execute('INSERT INTO settings (id, payload) VALUES (1, ?)', (config,))
        newest = db.execute('SELECT max(day) FROM market_days').fetchone()[0]
        for frame in inputs:
            key = frame.day.isoformat()
            raw = encode(frame)
            previous = db.execute('SELECT payload FROM market_days WHERE day=?', (key,)).fetchone()
            if previous is not None:
                if previous[0] != raw:
                    raise ValueError(f'Conflicting replay for {key}')
                continue
            if newest is not None and key <= newest:
                raise ValueError(f'Paper journal only appends new days after {newest}')
            db.execute('INSERT INTO market_days VALUES (?, ?)', (key, raw))
            newest = key
        if panel_day is not None:
            if initial_day and db.execute('SELECT min(day) FROM market_days').fetchone()[0] != initial_day.isoformat():
                raise ValueError('Missing initial close')
            if newest != panel_day.isoformat():
                raise ValueError('Paper tape does not reach the requested close')
            db.execute('CREATE TABLE IF NOT EXISTS panel_v1 (day TEXT PRIMARY KEY, payload TEXT)')
            cached = db.execute('SELECT payload FROM panel_v1 WHERE day=?', (newest,)).fetchone()
            if cached:
                return json.loads(cached[0])
        tape = (decode_frame(json.loads(row[0])) for row in
                db.execute('SELECT payload FROM market_days ORDER BY day'))
        result = compare_accounts(tape, specs, catalog, benchmark, selected_on=selected_on, emakler=emakler)

        if panel_day is None:
            return result
        from .paper_panel import compact
        payload = encode(compact(result, newest))
        db.execute('DELETE FROM panel_v1')
        db.execute('INSERT INTO panel_v1 VALUES (?, ?)', (newest, payload))
        return json.loads(payload)


def _portfolios(rows: list[dict]) -> tuple[Portfolio, ...]:
    return tuple(Portfolio(row['name'], Account(row['account']), row['strategy'],
                           tuple((symbol, D(weight)) for symbol, weight in sorted(row['weights'].items())),
                           TradeTerms(*(D(cost) for cost in row['costs'])) if row.get('costs') else None,
                           row.get('oki_pool')) for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state-dir', type=Path, required=True)
    parser.add_argument('--configuration', type=Path, required=True, help='JSON strategy and benchmark configuration')
    parser.add_argument('--market-days', type=Path, required=True, help='JSON array of shared market days')
    args = parser.parse_args()
    config = json.loads(args.configuration.read_text(), parse_float=D)
    benchmark = config['benchmark']
    specs = (_portfolios(config['portfolios']) if 'portfolios' in config else
             reference_portfolios(pooled_oki=config.get('pooled_oki', False)))
    args.state_dir.mkdir(parents=True, exist_ok=True)
    frames = json.loads(args.market_days.read_text(), parse_float=D)
    result = advance(args.state_dir, map(decode_frame, frames), specs, DEFAULT_CATALOG,
                     Benchmark(benchmark['name'], benchmark['source'], D(benchmark['prior_close'])),
                     selected_on=date.fromisoformat(config['selected_on']))
    print(encode(result))


if __name__ == '__main__':
    main()
