"""Private, cached UTC daily spot data for the historical strategy study."""

from datetime import datetime, time, timedelta, timezone
from hashlib import sha256
import json
import re
from urllib.parse import urlencode
from urllib.request import urlopen

from global_agent.history import DAY, fetch_fx, prior_rate
from global_agent.ledger import positive
from global_agent.paper_nbp import publish


BITSTAMP = 'https://www.bitstamp.net/api/v2/ohlc/'
SYMBOLS = ('BTC-EUR', 'ETH-EUR')
API_DOCS = 'https://www.bitstamp.net/api/'
NBP_DOCS = 'https://api.nbp.pl/'
NBP_ARCHIVE = 'https://static.nbp.pl/dane/kursy/xml/'


class PrivateCache:
    def __init__(self, path):
        self.path = path
        self.path.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.sources = {}
        self.requests = 0

    def request(self, url, *, decode=json.loads):
        path = self.path / (sha256(url.encode()).hexdigest() + '.json')
        source = 'Bitstamp' if url.startswith(BITSTAMP) else 'NBP'
        if path.exists():
            record = json.loads(path.read_text())
        else:
            with urlopen(url, timeout=20) as response:
                raw = response.read(2_000_001)
            self.requests += 1
            if len(raw) > 2_000_000:
                raise ValueError(f'{source}: response exceeds expected size')
            record = dict(url=url, fetched_at=datetime.now(timezone.utc).isoformat(),
                          sha256=sha256(raw).hexdigest(), body=raw.decode('utf-8'))
            decode(record['body'])
            publish(path, json.dumps(record))
        if record['url'] != url or sha256(record['body'].encode()).hexdigest() != record['sha256']:
            raise ValueError('Cache provenance or digest mismatch')
        self.sources[url] = {k: v for k, v in record.items() if k != 'body'}
        return decode(record['body'])


def days_between(start, end):
    return [start + DAY * i for i in range((end - start).days + 1)]


def timestamp(day):
    return int(datetime.combine(day, time(), timezone.utc).timestamp())


def spot_window(symbol, start, end, request):
    pair = symbol.replace('-', '/')
    url = BITSTAMP + symbol.replace('-', '').lower() + '/?' + urlencode(dict(
        step=86400, limit=len(days_between(start, end)), start=timestamp(start),
        end=timestamp(end), exclude_current_candle='true'))
    expected = {timestamp(d): d for d in days_between(start, end)}
    payload = request(url)['data']
    if payload['pair'] != pair:
        raise ValueError(f'Unexpected pair for {symbol}')
    rows = {}
    for row in payload['ohlc']:
        stamp = int(row['timestamp'])
        if stamp not in expected or expected[stamp] in rows:
            raise ValueError(f'{symbol}: duplicate or out-of-range UTC candle')
        opening, high, low, closing = (positive(row[key]) for key in ('open', 'high', 'low', 'close'))
        positive(row['volume'])
        if not low <= min(opening, closing) <= max(opening, closing) <= high:
            raise ValueError(f'{symbol}: inconsistent candle')
        rows[expected[stamp]] = (opening, closing)
    if len(rows) != len(expected):
        raise ValueError(f'{symbol}: {len(expected) - len(rows)} missing candles ({start} to {end})')
    return rows


def load_tape(start, end, cache, *, symbols=SYMBOLS):
    if not start <= end < datetime.now(timezone.utc).date():
        raise ValueError('Use completed UTC dates')
    series = {}
    for symbol in symbols:
        series[symbol] = {}
        cursor = start
        while cursor <= end:
            last = min(end, cursor + timedelta(days=999))
            series[symbol].update(spot_window(symbol, cursor, last, cache.request))
            cursor = last + DAY

    fx_series = qualified_fx(start, end, cache)
    bars = []
    for day in days_between(start, end):
        _, fx = fx_series[day]
        bars.append((day, {symbol: tuple(price * fx for price in series[symbol][day])
                           for symbol in symbols}))
    return bars


def qualified_fx(start, end, cache, *, currency='EUR'):
    numbers = {}

    def table_a(url):
        data = cache.request(url)
        if data['table'] != 'A' or data['code'] != currency:
            raise ValueError(f'Expected NBP {currency} table A')
        for row in data['rates']:
            day = datetime.strptime(row['effectiveDate'], '%Y-%m-%d').date()
            number, table, bank, year = row['no'].split('/')
            if day in numbers or (table, bank, year) != ('A', 'NBP', str(day.year)):
                raise ValueError('Invalid or duplicate NBP table number')
            numbers[day] = int(number)
        return data

    rates = fetch_fx(start, end - DAY, request=table_a, currency=currency)
    ordered = sorted(rates)
    first_fix = start - timedelta(days=10)  # Matches the existing fetch_fx warmup.
    final_fix = end - DAY
    expected = {}
    current_year = datetime.now(timezone.utc).year
    for year in range(first_fix.year, final_fix.year + 1):
        suffix = '' if year == current_year else str(year)
        index = cache.request(f'{NBP_ARCHIVE}dir{suffix}.txt', decode=str)
        for number, stamp in re.findall(r'^a(\d{3})z(\d{6})\r?$', index, re.MULTILINE):
            day = datetime.strptime(stamp, '%y%m%d').date()
            if first_fix <= day <= final_fix:
                expected[day] = int(number)
    if not expected or numbers != expected:
        raise ValueError('NBP table publications do not match the official archive index')
    return {day: prior_rate(day, rates, ordered) for day in days_between(start, end)}
