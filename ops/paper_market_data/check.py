"""Check normalized reference paper inputs against a reviewed session plan, offline."""

import argparse
from datetime import date, datetime, timedelta
from decimal import Decimal
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from global_agent.account_paper import decode_frame, reference_portfolios
from global_agent.oki_eligibility import is_https_source
from global_agent.paper_catalog import DEFAULT_CATALOG


DAY = timedelta(days=1)


def coverage(plan, frames, benchmark, *, end: date, as_of: date) -> dict:
    """Count normalized observations against planned sessions and closures."""
    year = plan['year']
    start = date(year, 1, 1)
    if not start <= end <= date(year, 12, 31):
        raise ValueError('Use the calendar plan year')

    calendar = {
        mic: frozenset(date.fromisoformat(day) for day in row['weekday_closures'])
        for mic, row in plan['venues'].items()
    }
    for mic, holidays in calendar.items():
        if not is_https_source(plan['venues'][mic]['source']) or any(
                holiday.year != year or holiday.weekday() >= 5 for holiday in holidays):
            raise ValueError(f'Invalid weekday closures or source for {mic}')

    symbols = sorted({symbol for spec in reference_portfolios() for symbol, _ in spec.weights})
    known_on = date.fromisoformat(plan['reviewed_on'])
    instruments = {symbol: DEFAULT_CATALOG.lookup(symbol, start, known_on=known_on) for symbol in symbols}
    if set(calendar) != {item.mic for item in instruments.values()}:
        raise ValueError('The session plan must cover every reference venue')

    benchmark_plan = plan['benchmark']
    prior_close_ok = bool(
        benchmark and benchmark.get('source') == benchmark_plan['source']
        and benchmark.get('name') == benchmark_plan['name']
        and benchmark.get('prior_session') == benchmark_plan['prior_session']
        and positive(benchmark.get('prior_close'))
    )
    tape = {}
    for frame in frames:
        if frame.day in tape or not start <= frame.day <= end or frame.day >= as_of:
            raise ValueError(f'Duplicate, out-of-range or unfinished market day: {frame.day}')
        tape[frame.day] = frame

    price_required = dict.fromkeys(symbols, 0)
    price_supplied = dict.fromkeys(symbols, 0)
    scheduled_sessions = dict.fromkeys(calendar, 0)
    counts = dict(session_days=0, prior_eur_days=0, corporate_action_days=0,
                  benchmark_days=0)
    first_gap = {}
    previous_close = Decimal(benchmark['prior_close']) if prior_close_ok else None
    for offset in range((end - start).days + 1):
        day = start + DAY * offset
        open_venues = {mic for mic, closures in calendar.items() if day.weekday() < 5 and day not in closures}
        for mic in open_venues:
            scheduled_sessions[mic] += 1
        opened = {symbol for symbol, item in instruments.items() if item.mic in open_venues}
        frame = tape.get(day)
        for symbol in sorted(opened):
            price_required[symbol] += 1
            bar = frame.bars.get(symbol) if frame else None
            if bar and positive(bar.opening) and positive(bar.closing):
                price_supplied[symbol] += 1
            else:
                first_gap.setdefault(f'price:{symbol}', day.isoformat())

        fix = frame.fx.get('EUR') if frame else None
        checks = {
            'session_days': frame is not None and frame.bars.keys() == opened
            and frame.closed == set(symbols) - opened,
            'prior_eur_days': fix is not None and fix.published_on == frame.prior_nbp_day
            and DAY <= day - fix.published_on <= 7 * DAY and positive(fix.pln_per_unit),
            'corporate_action_days': frame is not None
            and frame.corporate_actions_complete is True and not frame.unsupported_actions,
            'benchmark_days': frame is not None and positive(frame.benchmark_close)
            and (benchmark_plan['mic'] in open_venues or frame.benchmark_close == previous_close),
        }
        for field, covered in checks.items():
            counts[field] += bool(covered)
            if not covered:
                first_gap.setdefault(field, day.isoformat())
        previous_close = frame.benchmark_close if checks['benchmark_days'] else None

    days = (end - start).days + 1
    complete = prior_close_ok and price_supplied == price_required and all(count == days for count in counts.values())
    return dict(
        status='coverage_complete' if complete else 'blocked', start=start.isoformat(), end=end.isoformat(),
        as_of=as_of.isoformat(), calendar_days=days, unfinished_days=max(0, (end - max(start, as_of)).days + 1),
        supplied_days=len(tape), planned_sessions=scheduled_sessions, required_bars=price_required,
        supplied_bars=price_supplied, covered_days=counts, benchmark_prior_close=prior_close_ok, first_gap=first_gap,
    )


def positive(value) -> bool:
    if value is None:
        return False
    amount = Decimal(value)
    return amount.is_finite() and amount > 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--configuration', type=Path)
    parser.add_argument('--market-days', type=Path)
    parser.add_argument('--end', type=date.fromisoformat)
    today = datetime.now(ZoneInfo('Europe/Warsaw')).date()
    parser.add_argument('--as-of', type=date.fromisoformat, default=today)
    args = parser.parse_args()
    if args.as_of > today:
        parser.error('--as-of cannot be a future date')
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    config = (json.loads(args.configuration.read_text(encoding='utf-8'), parse_float=Decimal)
              if args.configuration else {})
    if 'portfolios' in config:
        parser.error('the coverage check uses the reference portfolios')
    frames = (map(decode_frame, json.loads(args.market_days.read_text(encoding='utf-8'), parse_float=Decimal))
              if args.market_days else ())
    result = coverage(plan, frames, config.get('benchmark'), end=args.end or date(plan['year'], 12, 31),
                      as_of=args.as_of)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['status'] == 'coverage_complete' else 1)


if __name__ == '__main__':
    main()
