"""Small actual NYSE study using the publicly documented compact IBM demo."""
import argparse
from datetime import date
from decimal import Decimal as D
from hashlib import sha256
import json
from pathlib import Path

from global_agent.backtest import WARMUP
from global_agent.ike_emakler import TradeTerms
from ops.historical_replay.tape import PrivateCache, days_between, qualified_fx
from ops.portfolio_research.engine import cash_schedule, replay, summarize
from ops.portfolio_research.run import LOCAL, TERMS, WarsawRisk, export


def reviewed_tape(root, manifest):
    data = {}
    for kind, source in manifest['sources'].items():
        raw = (root / f'US-IBM-{kind}.json').read_bytes()
        if sha256(raw).hexdigest() != source['sha256']:
            raise ValueError(f'Unreviewed source snapshot for IBM {kind}')
        data[kind] = json.loads(raw)
    overview = data['overview']
    if (overview['Symbol'], overview['Exchange'], overview['Currency']) != ('IBM', 'NYSE', 'USD'):
        raise ValueError('Unexpected listing')
    start, end = (date.fromisoformat(manifest[k]) for k in ('start', 'end'))
    closures = {date.fromisoformat(s) for s in manifest['closed_dates']}
    days = [d for d in days_between(start, end) if d.weekday() < 5 and d not in closures]
    raw = data['raw']
    meta = raw['Meta Data']
    rows = raw['Time Series (Daily)']
    if (meta['2. Symbol'] != 'IBM' or meta['5. Time Zone'] != 'US/Eastern'
            or set(rows) != {d.isoformat() for d in days}):
        raise ValueError('IBM OHLC fails session coverage or metadata checks')
    prices = {}
    for day in days:
        row = rows[str(day)]
        o, h, l, c = (D(row[k]) for k in ('1. open', '2. high', '3. low', '4. close'))
        if not all(v.is_finite() for v in (o, h, l, c)) or not 0 < l <= min(o, c) <= max(o, c) <= h:
            raise ValueError('Invalid IBM OHLC')
        if int(row['5. volume']) <= 0:
            raise ValueError('Missing IBM trading volume')
        prices[day] = (o, c)
    if data['splits']['symbol'] != 'IBM' or data['dividends']['symbol'] != 'IBM':
        raise ValueError('Unexpected corporate action listing')
    if any(start <= date.fromisoformat(split['effective_date']) <= end for split in data['splits']['data']):
        raise ValueError('This replay cannot handle IBM splits')
    dividends = {}
    for event in data['dividends']['data']:
        ex = date.fromisoformat(event['ex_dividend_date'])
        if start <= ex <= end:
            paid = date.fromisoformat(event['payment_date'])
            declared = date.fromisoformat(event['declaration_date'])
            amount = D(event['amount'])
            if ex in dividends or ex not in prices or paid not in prices or not declared < ex <= paid or amount <= 0:
                raise ValueError('Invalid dividend chronology')
            dividends[ex] = [('IBM', paid, amount)]
    if {str(ex): (str(items[0][1]), items[0][2]) for ex, items in dividends.items()} != {
            item['ex']: (item['paid'], D(item['amount'])) for item in manifest['checked_dividends']}:
        raise ValueError('Disagreement between IBM issuer and provider dividend dates')
    return days, prices, dividends


def evaluate(days, raw, dividends, fx):
    prior, closes = {}, []
    previous = index = None
    prices = {d: tuple(n * fx[d] for n in values) for d, values in raw.items()}
    for d in days:
        prior[d] = closes.copy()
        close = prices[d][1]
        gross = sum(item[2] for item in dividends.get(d, [])) * fx[d]
        index = close if previous is None else index * (close + gross) / previous
        closes = (closes + [index])[-WARMUP:]
        previous = close
    sample = days[WARMUP:]
    flows = cash_schedule(sample)
    base = TERMS._replace(fx_rate_per_side=D('.0025'))
    rows = []
    for scale in (1, 2):
        terms = TradeTerms(*(v * scale for v in base))
        for name, allocation, frequency in [('buyhold_100', D(1), 'hold'),
                                             ('buyhold_20', D('.20'), 'hold'), ('B_20', D('.20'), 'active')]:
            targets = {'IBM': allocation}
            control = replay(sample, {'IBM': prices}, TradeTerms(*(D(0) for _ in terms)),
                             flows, targets, 'hold', dividends=dividends, dividend_fx=fx)
            controller = WarsawRisk(('IBM',), {'IBM': prior}) if frequency == 'active' else None
            history = replay(sample, {'IBM': prices}, terms, flows, targets, frequency,
                             dividends=dividends, dividend_fx=fx, decision=controller)
            rows.append(dict(symbol='IBM', mic='XNYS', start=sample[0], end=sample[-1],
                             scenario=name, cost_x=scale, **summarize(history, flows, sample[0], sample[-1]),
                             benchmark_twr=summarize(control, flows, sample[0], sample[-1])['twr'],
                             stop_day=controller.stop_day if controller else None))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--fx-cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((LOCAL / 'ibm_sources.json').read_text())
    days, prices, dividends = reviewed_tape(args.cache, manifest)
    cache = PrivateCache(args.fx_cache)
    dates_fx = qualified_fx(days[0], days[-1], cache, currency='USD')
    rows = evaluate(days, prices, dividends, {d: dates_fx[d][1] for d in days})
    args.output.mkdir(parents=True, exist_ok=True)
    export(args.output / 'ibm.csv', rows)
    (args.output / 'ibm_fx_manifest.json').write_text(json.dumps(list(cache.sources.values()), indent=2) + '\n')


if __name__ == '__main__':
    main()
