"""One historical EUR table A request per closed window, shared by all paper accounts."""
from datetime import date, datetime, timezone
from decimal import Decimal
import json
import os
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from .account_comparison import FXFix


def publish(path, text):
    with NamedTemporaryFile('w', encoding='utf8', dir=path.parent, delete=False) as out:
        try:
            out.write(text)
            out.flush()
            os.fsync(out.fileno())
            out.close()
            os.replace(out.name, path)
        finally:
            if os.path.exists(out.name):
                os.unlink(out.name)


def eur_fixes(root, start, end, publication_days):
    """Require an independently supplied complete publication calendar."""
    if not 0 <= (end - start).days < 90 or end >= datetime.now(timezone.utc).date():
        raise ValueError('Expected 1–90 completed calendar days')
    url = f'https://api.nbp.pl/api/exchangerates/rates/a/eur/{start}/{end}/'
    path = root / f'nbp-eur-{start}-{end}.json'
    cached = path.exists()
    if cached:
        record = json.loads(path.read_text())
    else:
        with urlopen(url, timeout=15) as response:
            record = dict(source=url, retrieved=datetime.now(timezone.utc).isoformat(),
                          raw=response.read(100000).decode())
    data = json.loads(record['raw'], parse_float=Decimal)
    if record['source'] != url or data['table'] != 'A' or data['code'] != 'EUR':
        raise ValueError('Unexpected NBP source')
    fixes = {}
    for rate in data['rates']:
        day = date.fromisoformat(rate['effectiveDate'])
        value = Decimal(str(rate['mid']))
        if (not start <= day <= end or day in fixes or not value.is_finite() or value <= 0
                or not rate['no'].endswith(f'/A/NBP/{day.year}')):
            raise ValueError('Invalid NBP publication')
        fixes[day] = FXFix(day, value)
    if not fixes or fixes.keys() != set(publication_days):
        raise ValueError('NBP publication calendar mismatch')
    if not cached:
        publish(path, json.dumps(record))
    return fixes
