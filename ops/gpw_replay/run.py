"""Replay qualified PKOBP/WIG sessions with explicit PLN dividend cash flows."""
import argparse
import csv
from datetime import date, timedelta
from decimal import Decimal as D
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from global_agent.account_comparison import (
    Dividend, _State, _affordable_units, _apply_trade, _record_dividends,
)
from global_agent.backtest import WARMUP, signal
from global_agent.ike_emakler import TradeTerms
from ops.historical_replay.run import metrics

SYMBOL = 'PKOBP'
START = date(2021, 1, 1)
WARM_START = date(2020, 12, 1)
ONE_DAY = timedelta(days=1)
LISTINGS = {
    'pkobp': ('events.json', 'PKOBP', 'PLPKO0000016', 'WIG', 'PL9999999995', WARM_START, START),
    'allegro': ('allegro.json', 'ALLEGRO', 'LU2237380790', 'WIG', 'PL9999999995', WARM_START, START),
    'etf': ('etf.json', 'ETFBW20TR', 'PLBTETF00015', 'WIG20TR', 'PL9999999425',
            date(2021, 6, 29), date(2021, 8, 2)),
}


def calendar(start, end):
    from dateutil.easter import easter

    closures = set()
    for year in range(start.year, end.year + 1):
        for month, day in ((1, 1), (1, 6), (5, 1), (5, 3), (8, 15), (11, 1),
                           (11, 11), (12, 24), (12, 25), (12, 26), (12, 31)):
            closures.add(date(year, month, day))
        closures.update(easter(year) + n * ONE_DAY for n in (-2, 1, 60))
    dates = (start + i * ONE_DAY for i in range((end - start).days + 1))
    return [day for day in dates if day.weekday() < 5 and day not in closures]


def load_xls(path, digest, symbol, isin, currency, dates):
    import xlrd

    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f'{symbol}: archive digest differs from the reviewed snapshot')
    sheet = xlrd.open_workbook(file_contents=raw).sheet_by_index(0)
    expected = set(dates)
    data = {}
    for i in range(1, sheet.nrows):
        day, ticker, identity, bus_ccy, opening, high, low, close, change = sheet.row_values(i)[:9]
        day = date.fromisoformat(day)
        if not dates[0] <= day <= dates[-1]:
            continue
        prices = tuple(D(str(n)) for n in (opening, high, low, close))
        opening, high, low, close = prices
        if (day not in expected or day in data or (ticker, identity, bus_ccy) != (symbol, isin, currency)
                or not all(n.is_finite() for n in prices)
                or not 0 < low <= min(opening, close) <= max(opening, close) <= high):
            raise ValueError(f'{symbol}: inconsistent row on {day}')
        data[day] = opening, close, D(str(change)) if currency else None
    if data.keys() != expected:
        raise ValueError(f'{symbol}: missing verified trading sessions')
    return data


def qualify_events(dates, stock, events):
    previous = stock[dates[0]][1]
    for day in dates[1:]:
        _, close, official_pct = stock[day]
        event = events.get(day)
        adjusted = previous - event.gross_per_unit if event else previous
        if adjusted <= 0 or not official_pct.is_finite() or official_pct <= -100:
            raise ValueError(f'Invalid GPW reference-price adjustment on {day}')
        # GPW publishes the percent change rounded to 0.01 percentage points.
        # On an ex-date the reference is also rounded to the quoted price increment.
        implied = close / (1 + official_pct / 100)
        allowance = implied * D('.00006') + (D('.01') if event else D(0))
        if abs(implied - adjusted) > allowance:
            raise ValueError(f'Unreconciled GPW reference-price adjustment on {day}')
        if event and (event.paid_on not in stock or day != event.ex_on):
            raise ValueError(f'Unverified dividend schedule on {day}')
        previous = close


def settle_pln(state, day):
    receivables = D(0)
    for event_id, (event, qty) in list(state.pending.items()):
        amount = qty * event.gross_per_unit
        if event.paid_on <= day:
            state.cash += amount
            state.dividend_gross += amount
            del state.pending[event_id]
        else:
            receivables += amount
    return receivables


def replay(dates, stock, events, terms, *, symbol=SYMBOL, start=START):
    states = {p: _State(cash=D(20000)) for p in 'ABCDE'}
    results = {p: dict(history=[], fill_history=[], exposures=[], dividends=[]) for p in states}
    closes = []
    previous = None
    price_index = None
    for day in dates:
        opening, close, _ = stock[day]
        event = events.get(day)
        if day >= start:
            for profile, state in states.items():
                result = results[profile]
                if event:
                    _record_dividends(state, (event,))  # Entitlement is before ex-date opening fills.
                receivables = sum((e.gross_per_unit * n for e, n in state.pending.values()), D(0))
                position = state.positions.get(symbol)
                if (position and profile != 'E' and not signal(profile, closes, True)):
                    side, qty = 'sell', position.units
                elif not position and (profile == 'E' or signal(profile, closes, False)):
                    # Compact single-equity reference: 90% active allocation and passive E fully invested.
                    allocation = D(1) if profile == 'E' else D('.90')
                    budget = min(state.cash, (state.cash + receivables) * allocation)
                    side, qty = 'buy', _affordable_units(budget, opening, terms)
                else:
                    side, qty = None, 0
                if qty:
                    impact_before = state.market_impact
                    fee_before = state.commission
                    counter = state.fills
                    _apply_trade(state, symbol, qty, side, opening, terms)
                    if state.fills > counter:
                        impact = (state.market_impact - impact_before) / qty
                        fill = opening + impact if side == 'buy' else opening - impact
                        result['fill_history'].append(dict(day=day.isoformat(), price=fill, quantity=qty,
                                                           commission=state.commission - fee_before, mid=opening))
                paid_before = state.dividend_gross
                receivables = settle_pln(state, day)
                position = state.positions.get(symbol)
                invested = position.units * close if position else D(0)
                equity = invested + state.cash + receivables
                result['history'].append((day.isoformat(), equity))
                result['exposures'].append((day, invested / equity))
                result['dividends'].append((day, state.dividend_gross - paid_before))
        gross = event.gross_per_unit if event else 0
        # The causal return series is for signals only. Fills and marks still use raw prices.
        price_index = close if previous is None else price_index * (close + gross) / previous
        closes.append(price_index)
        closes = closes[-WARMUP:]
        previous = close
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instrument', choices=LISTINGS, default='pkobp')
    parser.add_argument('--quotes', type=Path, required=True)
    parser.add_argument('--benchmark', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest, symbol, isin, benchmark, benchmark_isin, warm_start, start = LISTINGS[args.instrument]
    evidence = json.loads(Path(__file__).with_name(manifest).read_text())
    end = date.fromisoformat(evidence['coverage_end'])
    dates = calendar(warm_start, end)
    a = evidence['archive']
    stock = load_xls(args.quotes, a[symbol]['sha256'], symbol, isin, 'PLN', dates)
    wig = load_xls(args.benchmark, a[benchmark]['sha256'], benchmark, benchmark_isin, '', dates)
    events = {}
    for item in evidence['dividends']:
        ex, record, pay = (date.fromisoformat(item[k]) for k in ('ex', 'record', 'pay'))
        if ex in events or dates.index(record) != dates.index(ex) + 1 or pay < record:
            raise ValueError('Dividend dates are inconsistent with the reviewed session calendar')
        events[ex] = Dividend(str(ex), symbol, ex, pay, 'PLN', D(item['pln']), D(0), D(0), evidence['issuer'])
    qualify_events(dates, stock, events)
    base_terms = TradeTerms(D('.0029'), D(5), D(0), D('.002'), D('.001'))
    net, gross, stress = [replay(dates, stock, events, TradeTerms(*(n * k for n in base_terms)),
                                 symbol=symbol, start=start)
                          for k in (1, 0, 2)]
    prior = wig[max(day for day in dates if day < start)][1]
    wid = dict(history=[(day.isoformat(), wig[day][1] / prior * 20000)
                        for day in dates if day >= start], fill_history=[])
    rows = []
    years = [(str(y), max(date(y, 1, 1), start), min(date(y, 12, 31), end)) for y in range(2021, end.year + 1)]
    phases = [('2021–2025', start, date(2025, 12, 31)), ('kalibracja', start, date(2022, 12, 31)),
              ('walidacja', date(2023, 1, 1), date(2023, 12, 31)),
              ('2024–2025', date(2024, 1, 1), date(2025, 12, 31))]
    for label, first, last in phases + years:
        for p in 'ABCDE':
            rows.append(dict(period=label, strategy=p, **metrics(net[p], first, last, sessions_per_year=252),
                             net_double_cost=metrics(stress[p], first, last, sessions_per_year=252)['net_return'],
                             gross_return=metrics(gross[p], first, last, sessions_per_year=252)['net_return'],
                             wig_return=metrics(wid, first, last, sessions_per_year=252)['net_return'],
                             avg_exposure=mean(v for d, v in net[p]['exposures'] if first <= d <= last),
                             dividends_pln=sum(v for d, v in net[p]['dividends'] if first <= d <= last),
                             block_days=0))
    with args.output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
