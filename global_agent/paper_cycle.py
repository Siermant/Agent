"""One scheduled paper close per invocation on Linux."""
import argparse
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import fcntl
import json
from pathlib import Path

from .account_paper import Benchmark, DEFAULT_CATALOG, advance, decode_frame, encode, reference_portfolios
from .paper_nbp import eur_fixes, publish
from .oki_eligibility import is_https_source
from .paper_panel import FILE


def qualify(root, data, frames):
    evidence = data['evidence']
    for key in ('sessions', 'actions', 'prices', 'benchmark_pln_tr'):
        if not is_https_source(evidence[key]):
            raise ValueError('Missing source')
    if (evidence['price_basis'] != 'raw' or evidence['complete_through'] != frames[-1].day.isoformat()
            or evidence['benchmark_pln_tr'] != data['benchmark']['source']):
        raise ValueError('Unqualified market data')
    start = frames[0].day - timedelta(days=7)
    end = frames[-1].day - timedelta(days=1)
    calendar = sorted(date.fromisoformat(d) for d in data['nbp_days'])
    fixes = eur_fixes(root, start, end, calendar)
    for frame in frames:
        closed = data['closed_calendar'][frame.day.isoformat()]
        prior = max(d for d in calendar if d < frame.day)
        if (frame.closed != frozenset(closed) or frame.prior_nbp_day != prior
                or frame.fx.get('EUR') != fixes[prior]):
            raise ValueError('Calendar or NBP mismatch')


def cycle(root, export, bundle, today):
    expected = today - timedelta(days=1)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.resolve().is_relative_to(export.resolve()):
        raise ValueError('Keep the journal outside the public directory')
    with (root / 'cycle.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            data = json.loads(bundle.read_text(), parse_float=Decimal)
            frames = list(map(decode_frame, data['days']))
            if not frames or frames[-1].day != expected or any(f.day > expected for f in frames):
                raise ValueError('Missing completed UTC day')
            if frames != sorted(frames, key=lambda f: f.day) or len({f.day for f in frames}) != len(frames):
                raise ValueError('Expected ordered distinct closes')
            qualify(root, data, frames)
            b = data['benchmark']
            result = advance(root, frames, reference_portfolios(), DEFAULT_CATALOG,
                             Benchmark(b['name'], b['source'], Decimal(b['prior_close'])),
                             selected_on=date.fromisoformat(data['selected_on']), panel_day=expected,
                             initial_day=date.fromisoformat(data['start']))
            publish(root / f'evidence-{expected}.json', encode(data))
            publish(export / FILE, encode(result))
        except Exception:
            publish(export / FILE, '{}')
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'export', 'bundle'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    cycle(args.root, args.export, args.bundle, datetime.now(timezone.utc).date())
