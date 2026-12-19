"""Generate aggregate A–E results from separately cached historical data."""
import argparse
import csv
from datetime import date, timedelta
from decimal import Decimal as D
from io import StringIO
import json
from pathlib import Path
from statistics import mean, stdev
import sys

from global_agent.backtest import WARMUP, run
from global_agent.ledger import CAPITALS
from global_agent.paper_nbp import publish
from ops.historical_replay.tape import API_DOCS, NBP_DOCS, SYMBOLS, PrivateCache, load_tape


def metrics(profile, start, end, *, sessions_per_year=365):
    history = [(date.fromisoformat(day), equity) for day, equity in profile['history']]
    previous = [equity for day, equity in history if day < start]
    initial = previous[-1] if previous else CAPITALS['crypto']
    closes = [equity for day, equity in history if start <= day <= end]
    returns = [b / a - 1 for a, b in zip([initial] + closes[:-1], closes, strict=True)]
    peak = initial
    drawdown = D(0)
    for equity in closes:
        peak = max(peak, equity)
        drawdown = max(drawdown, 1 - equity / peak)
    period = (end - start).days + 1
    annualization = D(sessions_per_year).sqrt()
    volatility = stdev(returns) * annualization if len(returns) > 1 else D(0)
    fills = [f for f in profile['fill_history'] if start.isoformat() <= f['day'] <= end.isoformat()]
    final = closes[-1]
    return dict(
        sessions=len(closes), trades=len(fills), final_pln=final, net_return=final / initial - 1,
        cagr=(final / initial) ** (D(365) / period) - 1 if period >= 365 else None,
        max_drawdown=drawdown, volatility=volatility,
        sharpe=mean(returns) * sessions_per_year / volatility if volatility else None,
        turnover=sum(f['mid'] * f['quantity'] for f in fills) / mean(closes),
        execution_cost_pln=sum((abs(f['price'] - f['mid']) * f['quantity'] + f['commission']
                                for f in fills), D(0)),
    )


def study(tape, config):
    start, end, train_end, validation_end, test_end = (
        date.fromisoformat(config[key]) for key in ('start', 'end', 'calibration_end', 'validation_end', 'test_end')
    )
    if not start < train_end < validation_end < test_end <= end:
        raise ValueError('Invalid study boundaries')
    day = timedelta(days=1)
    phases = [('Kalibracja', start, train_end), ('Walidacja', train_end + day, validation_end),
              ('Test OOS', validation_end + day, test_end), ('2021–2025', start, test_end)]
    if end > test_end:
        phases.append(('Dodatkowy', test_end + day, end))
    years = [(str(year), max(start, date(year, 1, 1)), min(end, date(year, 12, 31)))
             for year in range(start.year, end.year + 1)]
    costs = {key: D(config[key]) for key in ('fee', 'spread', 'slippage')}

    def replay(bars, multiplier):
        return run(bars, 'crypto', config['benchmark'], trace_fills=True,
                   **{key: value * multiplier for key, value in costs.items()})['profiles']

    # Seal the ranking in a run that never sees validation or test prices.
    training = replay([bar for bar in tape if bar[0] <= train_end], 1)
    ranking = {p: metrics(training[p], start, train_end)['sharpe'] for p in 'ABCD'}
    chosen = max(ranking, key=lambda p: ranking[p] if ranking[p] is not None else D('-Infinity'))
    net, gross, stress = (replay(tape, scale) for scale in (1, 0, config['stress_multiplier']))
    rows = []
    for label, first, last in phases + years:
        benchmark = metrics(net['E'], first, last)['net_return']
        for p in 'ABCDE':
            rows.append(dict(period=label, start=first, end=last, strategy=p,
                             **metrics(net[p], first, last),
                             gross_return=metrics(gross[p], first, last)['net_return'],
                             stress_return=metrics(stress[p], first, last)['net_return'],
                             benchmark_return=benchmark))
    return rows, chosen


def write_report(folder, rows, chosen):
    def percent(value):
        return '—' if value is None else f'{value * 100:.2f}%'

    csv_buffer = StringIO()
    writer = csv.DictWriter(csv_buffer, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    publish(folder / 'wyniki.csv', csv_buffer.getvalue())
    lines = [
        '# Backtest A–E na BTC/EUR i ETH/EUR', '',
        'Świece spot Bitstamp w UTC przeliczono na PLN ostatnim kursem tabeli A NBP z poprzednich dni.',
        'Wyniki pokazują dwa instrumenty wybrane spośród obecnego uniwersum Crypto. Wybór dostępnych dziś par może zawyżać reprezentatywność.',
        'Każda strategia zaczyna z 20 000 PLN i bez dopłat. E to jeden zakup BTC/EUR i utrzymanie pozycji. A–D mają niższe limity ekspozycji.',
        'BTC i ETH w tym modelu spot nie generują dywidend ani splitów. Staking, airdropy i inne zdarzenia pozostają poza modelem.', '',
        f'Najwyższy Sharpe wśród A–D w próbie 2021–2022 uzyskała **{chosen}**. Parametry wszystkich profili były stałe.',
        'Walidacja obejmuje 2023, test poza próbą 2024–2025, a 2026 stanowi dodatkową obserwację.',
        'Pozycje, gotówka i limity ryzyka przechodzą między okresami. Drawdown i zwrot w każdym wierszu odnoszą się do wartości na początku okresu.', '',
        'Sygnały wykorzystują wyłącznie zamknięte świece do poprzedniego dnia. Symulacja wykonuje je na otwarciu dnia, przy założeniu realizacji bez opóźnienia.',
        'Scenariusz bazowy zakłada 0,25% prowizji na stronę, pełny spread 0,20% i poślizg 0,10% na stronę. Test wrażliwości podwaja te stawki.',
        'Brutto to odrębne uruchomienie przy zerowych kosztach. Koszty mogą zmienić decyzje przez limity ryzyka. Portfele netto i przy podwojonych kosztach wyceniane są po bid.',
        'Koszty w tabeli sumują prowizje i różnicę między ceną realizacji a otwarciem. Obrót to suma wartości kupna i sprzedaży po cenie otwarcia podzielona przez średnią wycenę.',
        'Zmienność i Sharpe korzystają z 365 dni i dziennych zwrotów. Stopa wolna od ryzyka wynosi 0%. CAGR pokazano dla okresów co najmniej 365 dni.',
        'Kwoty są przed podatkiem. Porównanie IKE eMakler, rachunku zwykłego i kontrfaktycznego OKI wymaga kwalifikowanego rynku papierów wartościowych.',
        'Spread, poślizg i kurs PLN to założenia modelu. Rzeczywiste koszty, głębokość rynku i czas wykonania mogą się różnić.', '',
        '| Okres | A–E | Sesje | Transakcje | Wartość PLN | Brutto | Netto | CAGR netto | Max DD | Zmienność | Sharpe | Obrót | Koszty PLN | E netto | Netto ×2 koszt |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for row in rows:
        sharpe = '—' if row['sharpe'] is None else f"{row['sharpe']:.2f}"
        values = [row['period'], row['strategy'], row['sessions'], row['trades'], f"{row['final_pln']:.2f}",
                  *[percent(row[key]) for key in ('gross_return', 'net_return', 'cagr', 'max_drawdown', 'volatility')],
                  sharpe, percent(row['turnover']), f"{row['execution_cost_pln']:.2f}",
                  percent(row['benchmark_return']), percent(row['stress_return'])]
        lines.append('| ' + ' | '.join(map(str, values)) + ' |')
    publish(folder / 'RAPORT.md', '\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    start = date.fromisoformat(config['start']) - timedelta(days=WARMUP)
    end = date.fromisoformat(config['end'])
    cache = PrivateCache(args.cache)
    tape = load_tape(start, end, cache)
    print(f'{len(tape)} sessions, {cache.requests} HTTP requests', flush=True)
    rows, chosen = study(tape, config)
    args.output.mkdir(parents=True, exist_ok=True)
    write_report(args.output, rows, chosen)
    manifest = dict(start=start, end=end, symbols=SYMBOLS, sessions=len(tape), config=config,
                    python=sys.version.split()[0], seed=None,
                    sources=list(cache.sources.values()),
                    usage={API_DOCS: 'Public API. Separate agreement for commercial use. Keep raw candles private.',
                           NBP_DOCS: 'Public Table A rates. Keep source payloads in the private cache.'})
    publish(args.output / 'manifest.json', json.dumps(manifest, default=str, indent=2) + '\n')


if __name__ == '__main__':
    main()
