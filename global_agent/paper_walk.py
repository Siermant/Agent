"""Expanding-window comparison of continuously maintained reference portfolios."""
from datetime import date
from decimal import Decimal as D
import json
from pathlib import Path
import sys

from .account_comparison import Benchmark, compare_accounts, _Performance
from .account_paper import decode_frame, encode, reference_portfolios
from .backtest import WARMUP
from .paper_catalog import Account, DEFAULT_CATALOG
from .paper_cycle import qualify


def evaluate(frames, benchmark, selected_on, boundaries):
    """Boundaries are first validation dates. The last starts the sealed holdout."""
    days = [f.day for f in frames]
    if (len(boundaries) < 2 or sorted(set(boundaries)) != list(boundaries)
            or not set(boundaries).issubset(days) or frames[0].contribution_pln <= 0):
        raise ValueError('Require funding, validation and a distinct final test')
    specs = reference_portfolios()
    first = days.index(boundaries[0])
    for symbol in {s for spec in specs for s, _ in spec.weights}:
        if sum(symbol in f.bars for f in frames[:first]) <= WARMUP:
            raise ValueError('Not enough training sessions')

    def prefix(stop):
        return compare_accounts(frames[:stop], specs, DEFAULT_CATALOG, benchmark,
                                selected_on=selected_on)['portfolios']

    train = prefix(first)
    folds = []
    for start, stop in zip([days.index(d) for d in boundaries],
                           [days.index(d) for d in boundaries[1:]] + [len(days)], strict=True):
        # Freeze the ranking before calculating any later observations.
        selected = {account: max((k for k in train if train[k]['account'] == account),
                                 key=lambda k: train[k]['time_weighted_net_return'])
                    for account in Account}
        after = prefix(stop)
        metrics = {}
        for name, p in after.items():
            previous = train[name]
            history = p['history']
            perf = _Performance()
            for i in range(start, stop):
                perf.update(history[i]['time_weighted_index'] / history[i-1]['time_weighted_index'] - 1)
            mean = sum(h['equity_pln'] for h in history[start:]) / (stop - start)
            costs = sum(p[k] - previous[k] for k in ('commission_pln', 'fx_cost_pln', 'execution_impact_pln'))
            metrics[name] = dict(net_return=perf.index - 1, max_drawdown=perf.drawdown,
                                 volatility=perf.volatility(), net_pln=p['net_pln'],
                                 turnover=(p['turnover_pln'] - previous['turnover_pln']) / mean,
                                 execution_cost_pln=costs,
                                 withholding_pln=p['foreign_withholding_pln'] - previous['foreign_withholding_pln'])
        folds.append(dict(start=days[start], end=days[stop-1], holdout=stop == len(days),
                          selected=selected, portfolios=metrics,
                          benchmark_return=frames[stop-1].benchmark_close / frames[start-1].benchmark_close - 1))
        train = after
    return dict(mode='offline_backtest', folds=folds, cagr=None,
                limitations=['Single tax year. No multi-year annualization.',
                             'Fixed universe. Historical OKI 2027 would be counterfactual.',
                             'Ranking by trailing net TWR. No portfolio switching or signal retuning.'])


if __name__ == '__main__':
    data = json.loads(Path(sys.argv[1]).read_text(), parse_float=D)
    frames = list(map(decode_frame, data['days']))
    qualify(Path(sys.argv[2]), data, frames)
    b = data['benchmark']
    print(encode(evaluate(frames, Benchmark(b['name'], b['source'], D(b['prior_close'])),
                          date.fromisoformat(data['selected_on']),
                          [date.fromisoformat(d) for d in data['boundaries']])))
