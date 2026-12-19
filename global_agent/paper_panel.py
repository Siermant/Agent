"""Small read-only comparison snapshot. Never render arbitrary export fields."""
from datetime import date, datetime, timezone
from decimal import Decimal
import json
from pathlib import Path

FILE = 'comparison.json'
LABELS = {'ike': 'IKE', 'oki_poland': 'OKI Polska', 'oki_global': 'OKI Global', 'ordinary': 'Zwykły'}
FIELDS = ('Brutto przed rezerwą', 'Netto', 'Gotówka', 'Benchmark', 'Koszty transakcyjne',
          'Rezerwa podatkowa', 'Zwrot netto', 'Maks. obsunięcie', 'Zmienność roczna', 'Obrót / kapitał')


def compact(result, day):
    rows = {}
    for key, p in result['portfolios'].items():
        mark = p['history'][-1]
        rows[key] = [mark['equity_pln'], p['net_pln'], p['cash_pln'], mark['benchmark_pln'],
                     p['commission_pln'] + p['fx_cost_pln'] + p['execution_impact_pln'],
                     mark['tax_reserve_pln'], p['time_weighted_net_return'], p['max_drawdown'],
                     p['annualized_volatility'], p['turnover']]
    return dict(day=day, rows=rows)


def amount(value, index):
    if value is None and index == 8:
        return '—'
    number = Decimal(str(value))
    if not number.is_finite() or abs(number) > 10**16:
        raise ValueError('Invalid panel amount')
    return f'{number * 100:.2f}%' if index >= 6 else f'{number:.2f} PLN'


def render_comparison(directory):
    if not directory:
        return ''
    try:
        with (Path(directory) / FILE).open('rb') as stream:
            raw = stream.read(65537)
        if len(raw) > 65536:
            raise ValueError('Oversized export')
        data = json.loads(raw)
        day = date.fromisoformat(data['day'])
        age = (datetime.now(timezone.utc).date() - day).days
        if age <= 0:
            raise ValueError('Incomplete close')
        status = 'wyceniono' if age == 1 else 'dane nieaktualne'
        parts = [f'<section><h2>Portfele wirtualne · paper na bieżąco</h2>'
                 f'<p>{status} · {day} · {age} dni od wyceny · bez backtestów</p>']
        for account, label in LABELS.items():
            parts.append(f'<h3>{label}</h3>')
            for strategy in 'ABCDE':
                values = data['rows'][f'{account}:{strategy}']
                formatted = [amount(v, i) for i, v in enumerate(values)]
                parts.append(f'<details><summary>{strategy} · {formatted[1]} · {formatted[6]}</summary>')
                parts.extend(f'<p>{k} — {v}</p>' for k, v in zip(FIELDS, formatted, strict=True))
                parts.append('</details>')
        return ''.join(parts) + '</section>'
    except (OSError, ValueError, KeyError, TypeError, IndexError, ArithmeticError, RecursionError):
        return '<section>Porównanie paper wstrzymane · brak kompletnej wyceny</section>'
