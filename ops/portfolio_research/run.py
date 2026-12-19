"""Reproduce the GPW long-horizon ETF and multi-instrument research."""
import argparse
import csv
from datetime import date
from decimal import Decimal as D
import json
from pathlib import Path

from global_agent.account_comparison import Dividend
from global_agent.backtest import WARMUP, signal
from global_agent.ike_emakler import TradeTerms
from ops.gpw_replay.run import calendar, load_xls, qualify_events
from ops.portfolio_research.engine import cash_schedule, replay, summarize

LOCAL = Path(__file__).parent
TERMS = TradeTerms(D('.0029'), D(5), D(0), D('.002'), D('.001'))
END = date(2026, 12, 18)
WORLD, USA, BONDS, PL = 'ETFIWDA', 'ETFBSPXPL', 'ETFBTBSP', 'ETFBW20TR'


def article(path):
    return json.loads(path.read_text())


def export(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def periods(days):
    yield 'all', days[0], days[-1]
    for year in range(days[0].year, days[-1].year + 1):
        yield str(year), max(days[0], date(year, 1, 1)), min(days[-1], date(year, 12, 31))


def fund_plans(assets):
    return [(f'{symbol}_passive', {symbol: D(1)}, ('hold',)) for symbol in assets]


def balanced(equity):
    return [(f'{equity}_{weight}', {equity: D(weight), BONDS: 1 - D(weight)},
             ('hold', 'annual', 'quarterly', 'threshold')) for weight in ('.8', '.6')]


def index_reference(dates, prices, flows):
    """Fractional total-return index units funded at the same opening times."""
    units = D(0)
    history = []
    initial = prices[dates[0]][0]
    for day in dates:
        opening, close, _ = prices[day]
        units += flows.get(day, D(0)) / opening
        history.append(dict(day=day, value=units * close, unit=close / initial,
                            fills=0, cost=D(0), turnover=D(0), weights={'index': D(1)}))
    return history


def etf_study(cache):
    evidence = article(LOCAL / 'etf_sources.json')
    if date.fromisoformat(evidence['end']) != END:
        raise ValueError('Unreviewed cutoff')
    prices = {}
    starts = {}
    for symbol, meta in evidence['assets'].items():
        starts[symbol] = date.fromisoformat(meta['start'])
        dates = calendar(starts[symbol], END)
        bars = load_xls(cache / meta['file'], meta['sha256'], symbol, meta['isin'], 'PLN', dates)
        qualify_events(dates, bars, {})
        prices[symbol] = bars
    domestic = evidence['domestic_benchmark']
    domestic_prices = load_xls(cache / domestic['file'], domestic['sha256'], 'WIG20TR',
                               'PL9999999425', '', calendar(min(starts.values()), END))

    rows = []
    cohorts = [
        ('USA_Polska', [USA, PL], fund_plans([USA, PL])),
        ('USA_obligacje', [USA, BONDS, PL], fund_plans([USA, BONDS, PL]) + balanced(USA)),
        ('swiat_obligacje', [WORLD, USA, BONDS, PL], fund_plans([WORLD, USA, BONDS, PL]) + balanced(WORLD)),
    ]
    for cohort, assets, plans in cohorts:
        dates = calendar(max(starts[s] for s in assets), END)
        for funding, monthly, nth_session in [('lump', D(0), 1), ('monthly_first', D(500), 1),
                                               ('monthly_second', D(500), 2)]:
            cash_flows = cash_schedule(dates, monthly, nth_session)
            index = index_reference(dates, domestic_prices, cash_flows)
            index_periods = {label: summarize(index, cash_flows, first, last)
                             for label, first, last in periods(dates)}
            for name, targets, schedules in plans:
                # The cost-free buy-and-hold reference uses identical assets, target deposits and dates.
                reference = replay(dates, prices, TradeTerms(*(D(0) for _ in TERMS)),
                                   cash_flows, targets, 'hold')
                for scale in (1, 2):
                    for schedule in schedules:
                        result = replay(dates, prices, TradeTerms(*(n * scale for n in TERMS)),
                                        cash_flows, targets, schedule)
                        for period, first, last in periods(dates):
                            rows.append(dict(cohort=cohort, portfolio=name, allocation=json.dumps(targets, default=str),
                                             funding=funding, rebalance=schedule, cost_x=scale, period=period,
                                             start=first, end=last, **summarize(result, cash_flows, first, last),
                                             benchmark_twr=summarize(reference, cash_flows, first, last)['twr'],
                                             wig20tr_twr=index_periods[period]['twr'],
                                             wig20tr_final_pln=index_periods[period]['final_pln']))
    return rows


class WarsawRisk:
    """Targets for one bounded model; the stop latches from unitized portfolio marks."""
    def __init__(self, names, prior, *, groups=None):
        self.names = names
        self.prior = prior
        self.groups = groups if groups is not None else {s: s for s in names}
        if self.groups.keys() != set(names):
            raise ValueError('Every listing needs one exposure group')
        self.stop_day = None

    def __call__(self, day, value, peak, positions):
        if value <= peak * D('.85') and self.stop_day is None:
            self.stop_day = day
        targets = dict.fromkeys(self.names, D(0))
        groups = set()
        if self.stop_day is None:
            for symbol in sorted(self.names, key=lambda s: (not positions[s], s)):
                group = self.groups[symbol]
                if group in groups or len(groups) == 3:
                    continue
                if signal('B', self.prior[symbol][day], bool(positions[symbol])):
                    targets[symbol] = D('.20')
                    groups.add(group)
        return targets


def warsaw_study(cache):
    root = LOCAL.parent / 'gpw_replay'
    names = ('PKOBP', 'ALLEGRO', PL)
    dates = calendar(date(2021, 6, 29), END)
    replay_days = calendar(date(2021, 8, 2), END)
    stock, prior, by_ex = {}, {}, {}
    manifests = [('events.json', 'pkobp.xls', names[0], 'PLPKO0000016'),
                 ('allegro.json', 'allegro.xls', names[1], 'LU2237380790'),
                 ('etf.json', 'etfbw20tr.xls', names[2], 'PLBTETF00015')]
    for manifest, file, symbol, isin in manifests:
        evidence = article(root / manifest)
        stock[symbol] = load_xls(cache / file, evidence['archive'][symbol]['sha256'], symbol, isin, 'PLN', dates)
        events = {}
        for row in evidence['dividends']:
            ex, record, pay = (date.fromisoformat(row[k]) for k in ('ex', 'record', 'pay'))
            if ex not in dates:
                continue
            if dates.index(record) != dates.index(ex) + 1 or pay < record or ex in events:
                raise ValueError('Unverified dividend schedule')
            value = D(row['pln'])
            events[ex] = Dividend(str(ex), symbol, ex, pay, 'PLN', value, D(0), D(0), evidence['issuer'])
            by_ex.setdefault(ex, []).append((symbol, pay, value))
        qualify_events(dates, stock[symbol], events)
        price_index = None
        closes = []
        prior[symbol] = {}
        previous = None
        for day in dates:
            prior[symbol][day] = closes.copy()
            close = stock[symbol][day][1]
            event = events.get(day)
            adjusted = close + (event.gross_per_unit if event else 0)
            price_index = close if previous is None else price_index * adjusted / previous
            closes = (closes + [price_index])[-WARMUP:]
            previous = close

    rows = []
    flows = cash_schedule(replay_days)
    for scale in (1, 2):
        terms = TradeTerms(*(v * scale for v in TERMS))
        control = replay(replay_days, stock, terms, flows, dict.fromkeys(names, D('.20')),
                         'hold', dividends=by_ex)
        risk = WarsawRisk(names, prior, groups={'PKOBP': 'banking', 'ALLEGRO': 'retail', PL: 'broad_etf'})
        portfolio = replay(replay_days, stock, terms, flows, dict.fromkeys(names, D('.20')),
                           'active', dividends=by_ex, decision=risk)
        for scenario, history in [('hold_60', control), ('B_60_with_stop', portfolio)]:
            for period, first, last in periods(replay_days):
                stop = risk.stop_day if scenario == 'B_60_with_stop' else None
                rows.append(dict(scenario=scenario, cost_x=scale, period=period, start=first, end=last,
                                 **summarize(history, flows, first, last), stop_day=stop,
                                 blocked_sessions=sum(stop <= d and first <= d <= last for d in replay_days) if stop else 0))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--etf-cache', type=Path, required=True)
    parser.add_argument('--warsaw-cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    export(args.output / 'etf.csv', etf_study(args.etf_cache))
    export(args.output / 'warsaw.csv', warsaw_study(args.warsaw_cache))


if __name__ == '__main__':
    main()
