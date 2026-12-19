"""Fixed Strategy B comparisons on the two previously observed Crypto tapes."""
import argparse
from collections import Counter
import csv
from datetime import date, timedelta
from decimal import Decimal as D
import json
from pathlib import Path
from statistics import mean, stdev

from global_agent.backtest import WARMUP, run
from ops.historical_replay.run import metrics
from ops.historical_replay.tape import PrivateCache, SYMBOLS, load_tape
from ops.strategy_research.policy import Policy
from ops.strategy_research.run import exposure, passive, INITIAL


class Variant(Policy):
    def __init__(self, mode):
        super().__init__('low_turnover')
        self.variant = mode
        self.fraction = D('.03')

    def hold(self, profile, symbol, day, closes, original):
        if self.variant == 'margin' and profile == 'B' and profile not in self.stress_stop:
            return original or closes[-1] >= mean(closes[-WARMUP:]) * D('.98')
        return super().hold(profile, symbol, day, closes, original)

    def enter(self, profile, symbol, day, closes, fee, spread, slip):
        if not super().enter(profile, symbol, day, closes, fee, spread, slip):
            return False
        if profile == 'B':
            if self.variant == 'margin':
                if closes[-1] <= mean(closes[-WARMUP:]) * (1 + 2 * fee + spread + 2 * slip + D('.015')):
                    self.reject(profile, day, 'extra_cost_margin')
                    return False
            else:
                changes = [b / a - 1 for a, b in zip(closes[-20:], closes[-19:])]
                self.fraction = D('.015') if stdev(changes) > D('.03') else D('.03')
        return True

    def trade_fraction(self, profile):
        return self.fraction if profile == 'B' and self.variant == 'risk_budget' else super().trade_fraction(profile)

    def entry_exposure(self, profile, default):
        return min(default, D('.06')) if profile == 'B' and self.variant == 'risk_budget' else default


def closed_trades(fills):
    pending = {}
    for fill in fills:
        amount = fill['price'] * fill['quantity']
        symbol = fill['symbol']
        if fill['side'] == 'buy':
            pending[symbol] = amount + fill['commission']
        else:
            yield fill['day'], amount - fill['commission'] - pending.pop(symbol)


def additional_metrics(profile, first, last, summary):
    previous = INITIAL
    returns = []
    for day, equity in profile['history']:
        if first.isoformat() <= day <= last.isoformat():
            returns.append(equity / previous - 1)
        previous = equity
    semideviation = mean(min(D(0), r) ** 2 for r in returns).sqrt()
    drawdown, cagr = summary['max_drawdown'], summary['cagr']
    return dict(sortino=mean(returns) / semideviation * D(365).sqrt() if semideviation else None,
                calmar=cagr / drawdown if drawdown and cagr is not None else None)


def evaluate(cache, output):
    source_dir = Path(__file__).parents[1]
    config = json.loads((source_dir / 'historical_replay/config.json').read_text())
    first, end = (date.fromisoformat(config[k]) for k in ('start', 'end'))
    periods = [('2021–2025', first, date(2025, 12, 31)),
               ('kalibracja', first, date(2022, 12, 31)),
               ('walidacja', date(2023, 1, 1), date(2023, 12, 31)),
               ('retrospekcja', date(2024, 1, 1), date(2025, 12, 31))]
    periods += [(str(y), date(y, 1, 1), min(end, date(y, 12, 31))) for y in range(2021, end.year + 1)]
    with (source_dir / 'strategy_research/crypto.csv').open() as f:
        matched = next(D(row['avg_exposure']) for row in csv.DictReader(f)
                       if row['period'] == 'kalibracja' and row['mode'] == 'low_turnover' and row['strategy'] == 'B')
    rows = []
    for market, symbols in [('BTC/ETH', SYMBOLS), ('LTC/XRP', ('LTC-EUR', 'XRP-EUR'))]:
        tape = load_tape(first - timedelta(days=WARMUP), end, cache, symbols=symbols)
        for multiplier in (1, 2):
            costs = {k: D(config[k]) * multiplier for k in ('fee', 'spread', 'slippage')}
            scenarios = []
            for name in ('control', 'low_turnover', 'margin', 'risk_budget'):
                policy = Policy(name) if name in ('control', 'low_turnover') else Variant(name)
                profiles = run(tape, 'crypto', symbols[0], research=policy, trace_fills=True, **costs)['profiles']
                for profile in ('ABD' if name == 'low_turnover' else 'B'):
                    days = policy.days[profile]
                    scenarios.append((f'{name}:{profile}', profiles[profile], {d: exposure(v) for d, v in days.items()},
                                      {d for d, v in days.items() if any(v['blocks'])}, policy.rejections[profile]))
            hold, exposures = passive(tape[WARMUP:], matched, **costs)
            scenarios.append(('passive_matched', hold, exposures, set(), {}))
            for name, result, invested, blocks, rejects in scenarios:
                trades = list(closed_trades(result['fill_history'])) if name != 'passive_matched' else []
                for period, start, stop in periods:
                    summary = metrics(result, start, stop)
                    pnl = [v for day, v in trades if start.isoformat() <= day <= stop.isoformat()]
                    winners, losers = [v for v in pnl if v > 0], [v for v in pnl if v < 0]
                    reasons = Counter(r for day, items in rejects.items() if start <= day <= stop for r in items)
                    rows.append(dict(market=market, cost_x=multiplier, scenario=name, period=period,
                                     start=start, end=stop, **summary, **additional_metrics(result, start, stop, summary),
                                     exposure=mean(v for d, v in invested.items() if start <= d <= stop),
                                     block_days=sum(start <= d <= stop for d in blocks), wins=len(winners),
                                     losses=len(losers), mean_win=mean(winners) if winners else None,
                                     mean_loss=mean(losers) if losers else None,
                                     rejected=json.dumps(reasons, sort_keys=True)))
            print(market, multiplier, flush=True)
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'results.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    (output / 'sources.json').write_text(json.dumps(list(cache.sources.values()), indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    evaluate(PrivateCache(args.cache), args.output)


if __name__ == '__main__':
    main()
