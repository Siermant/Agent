"""Reproduce the fixed Crypto research protocol using a private historical cache."""
import argparse
from collections import Counter
import csv
from datetime import date, timedelta
from decimal import Decimal as D, ROUND_DOWN, ROUND_HALF_UP
from pathlib import Path
from statistics import mean

from global_agent.account_paper import encode
from global_agent.backtest import WARMUP, run
from global_agent.ledger import CAPITALS
from ops.historical_replay.run import metrics
from ops.historical_replay.tape import SYMBOLS, PrivateCache, load_tape
from ops.strategy_research.policy import Policy

MODES = ('control', 'low_turnover', 'restart')
INITIAL = CAPITALS['crypto']


def passive(tape, allocation, fee, spread, slippage):
    history, fills, exposures = [], [], {}
    cash = INITIAL
    positions = {}
    for day, values in tape:
        if not positions and allocation:
            for symbol, (opening, _) in sorted(values.items()):
                fill = opening * (1 + spread / 2) * (1 + slippage)
                qty = (allocation * INITIAL / 2 / (fill * (1 + fee))).quantize(D('.000001'), ROUND_DOWN)
                commission = (qty * fill * fee).quantize(D('.01'), ROUND_HALF_UP)
                cash -= qty * fill + commission
                positions[symbol] = qty
                fills.append(dict(day=day.isoformat(), price=fill, quantity=qty,
                                  commission=commission, mid=opening))
        invested = sum((qty * values[symbol][1] * (1 - spread / 2)
                        for symbol, qty in positions.items()), D(0))
        history.append((day.isoformat(), cash + invested))
        exposures[day] = invested / (cash + invested)
    return dict(history=history, fill_history=fills), exposures


def exposure(obs):
    return (obs['equity'] - obs['cash']) / obs['equity']


def evaluate(tape, output, config, *, benchmark='BTC-EUR', allocations=None, forward=False):
    output.mkdir(parents=True, exist_ok=True)
    costs = {key: D(config[key]) for key in ('fee', 'spread', 'slippage')}
    start, end = date.fromisoformat(config['start']), date.fromisoformat(config['end'])
    o = timedelta(days=1)
    phases = [('kalibracja', start, date(2022, 12, 31)),
              ('walidacja', date(2023, 1, 1), date(2023, 12, 31)),
              ('retrospekcja', date(2024, 1, 1), date(2025, 12, 31)),
              ('2021–2025', start, date(2025, 12, 31))]
    phases += [(str(y), date(y, 1, 1), min(end, date(y + 1, 1, 1) - o)) for y in range(2021, end.year + 1)]
    if forward:
        phases = [('forward', start, end)]
    base_symbol = benchmark.split('-')[0]
    duo = '/'.join(symbol.split('-')[0] for symbol in tape[0][1])
    runs, diagnostics = {}, {}
    for mode in MODES:
        for multiplier in (1, 2):
            policy = Policy(mode)
            args = {k: v * multiplier for k, v in costs.items()}
            result = run(tape, 'crypto', benchmark, research=policy, trace_fills=True, **args)
            runs[mode, multiplier] = (result['profiles'], policy)
            label = f'{mode} ×{multiplier}'
            diagnostics[label] = dict(restarts=policy.restarted, risk=result['risk_diagnostics'],
                                      first={}, terminal=result['risk_diagnostics'])
            for p in 'ABCD':
                obs = policy.days[p]
                stopped = [d for d, v in obs.items() if not v['held'] and v['blocks'][2]]
                diagnostics[label]['first'][p] = dict(
                    first_flat_stop=stopped[0] if stopped else None,
                    last_fill=result['profiles'][p]['fill_history'][-1]['day'] if result['profiles'][p]['fill_history'] else None,
                    rejections=dict(Counter(reason for d, reasons in policy.rejections[p].items()
                                            if d.year >= 2023 for reason in reasons)),
                    first_stop_values=obs[stopped[0]] if stopped else None,
                )
            print(label, flush=True)
    (output / 'diagnostics.json').write_text(encode(diagnostics) + '\n')

    rows = []
    baseline, control = runs['control', 1]
    cash, zeros = passive(tape[WARMUP:], D(0), **costs)
    benchmarks = {'cash': (cash, zeros, cash)}
    for p in 'ABCD':
        matched = (allocations[p] if allocations is not None
                   else mean(exposure(v) for d, v in control.days[p].items() if d.year <= 2022))
        ordinary, exposure_series = passive(tape[WARMUP:], matched, **costs)
        expensive, _ = passive(tape[WARMUP:], matched, **{k: v * 2 for k, v in costs.items()})
        benchmarks[f'{duo} {p}'] = (ordinary, exposure_series, expensive)
    for name, first, last in phases:
        btc = metrics(baseline['E'], first, last)['net_return']
        common = dict(period=name, from_date=first, through_date=last,
                      benchmark=base_symbol, benchmark_return=btc)
        for mode in MODES:
            profiles, policy = runs[mode, 1]
            stress, _ = runs[mode, 2]
            for p in 'ABCD':
                obs = [v for d, v in policy.days[p].items() if first <= d <= last]
                rejects = [r for d, r in policy.rejections[p].items() if first <= d <= last]
                rows.append(dict(**common, mode=mode, strategy=p, **metrics(profiles[p], first, last),
                                 net_double_cost=metrics(stress[p], first, last)['net_return'],
                                 avg_exposure=mean(exposure(v) for v in obs),
                                 invested_days=sum(v['held'] > 0 for v in obs),
                                 block_days=sum(any(v['blocks']) for v in obs),
                                 cash_peak_block_days=sum(not v['held'] and v['blocks'][2] for v in obs),
                                 reject_days=len(rejects),
                                 matched_passive=metrics(benchmarks[f'{duo} {p}'][0], first, last)['net_return']))
        for label, (profile, exposed, stress) in benchmarks.items():
            samples = [v for d, v in exposed.items() if first <= d <= last]
            rows.append(dict(**common, mode='benchmark', strategy=label, **metrics(profile, first, last),
                             net_double_cost=metrics(stress, first, last)['net_return'],
                             avg_exposure=mean(samples), invested_days=sum(v > 0 for v in samples),
                             block_days=0, cash_peak_block_days=0, reject_days=0, matched_passive=None))

    with (output / 'crypto.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--independent', action='store_true')
    modes.add_argument('--forward', action='store_true')
    a = parser.parse_args()
    config_path = Path(__file__).parents[1] / 'historical_replay' / 'config.json'
    config = json.loads(config_path.read_text())
    symbols = ('LTC-EUR', 'XRP-EUR') if a.independent else SYMBOLS
    allocations = None
    if a.independent or a.forward:
        with Path(__file__).with_name('crypto.csv').open() as stream:
            allocations = {r['strategy']: D(r['avg_exposure']) for r in csv.DictReader(stream)
                           if r['period'] == 'kalibracja' and r['mode'] == 'control'}
    if a.forward:
        config.update(start='2027-01-01', end='2027-03-31')
    cache = PrivateCache(a.cache)
    tape = load_tape(date.fromisoformat(config['start']) - timedelta(days=WARMUP),
                     date.fromisoformat(config['end']), cache, symbols=symbols)
    evaluate(tape, a.output, config, benchmark=symbols[0], allocations=allocations, forward=a.forward)
    manifest = dict(symbols=symbols, config=config, requests=cache.requests,
                    sources=list(cache.sources.values()))
    (a.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
