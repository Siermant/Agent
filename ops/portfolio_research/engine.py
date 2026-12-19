"""Isolated portfolio replay. Orders are whole shares filled at modeled local opens."""
from collections import defaultdict
from decimal import Decimal as D
from statistics import stdev

from global_agent.account_comparison import _affordable_units
from global_agent.ike_emakler import paper_trade_cost


def cash_schedule(days, monthly=D(0), session=1):
    """The initial deposit is common; recurring funding starts the following month."""
    if not days or monthly < 0 or session < 1:
        raise ValueError('Invalid cash schedule')
    candidates = defaultdict(list)
    for day in days:
        candidates[day.year, day.month].append(day)
    flows = {days[0]: D(20000)}
    for _, dates in list(candidates.items())[1:]:
        if monthly and len(dates) >= session:
            flows[dates[session - 1]] = monthly
    return flows


def xirr(flows, final_day, final_value):
    """With positive investor deposits only, solve future value monotonically."""
    if not flows or final_day <= next(iter(flows)) or final_value <= 0:
        return None
    periods = [((final_day - day).days / 365, float(value)) for day, value in flows.items()]
    low, high = -.999999999, 1.

    def future(rate):
        return sum(amount * (1 + rate) ** years for years, amount in periods)

    if future(low) > final_value:
        return None
    while future(high) < final_value and high < 1e8:
        high = high * 2 + 1
    if future(high) < final_value:
        return None
    for _ in range(90):
        mid = (low + high) / 2
        if future(mid) > final_value:
            high = mid
        else:
            low = mid
    return D(str((low + high) / 2))


def replay(days, prices, terms, flows, targets, frequency, *, dividends=None, dividend_fx=None, decision=None):
    """Trade the portfolio at the open and value cash/entitlements daily at the close."""
    if (frequency not in ('hold', 'annual', 'quarterly', 'threshold', 'active')
            or min(targets.values(), default=0) < 0 or sum(targets.values()) > 1
            or days != sorted(set(days)) or not days or days[0] not in flows
            or any(d not in days or v <= 0 for d, v in flows.items())):
        raise ValueError('Invalid portfolio plan')
    shares = dict.fromkeys(targets, 0)
    cash = cost = turnover = D(0)
    receivables = defaultdict(lambda: D(0))
    fills = 0
    nav = D(1)
    peak = D(1)
    observations = []
    previous_targets = None
    for day in days:
        opens = {s: prices[s][day][0] for s in shares}
        for symbol, due, value in (dividends or {}).get(day, []):
            receivables[due] += shares[symbol] * value
        deposits = flows.get(day, D(0))
        fx = dividend_fx[day] if dividend_fx else D(1)
        coupon_fee = terms.fx_rate_per_side if dividend_fx else D(0)
        pending = sum(receivables.values(), D(0)) * fx * (1 - coupon_fee)
        opening = cash + pending + sum(shares[s] * opens[s] for s in shares)
        cash += deposits
        capital = opening + deposits
        if not capital:
            raise ValueError('Missing opening equity')
        last = observations[-1] if observations else None
        desired = decision(day, nav, peak, shares.copy()) if decision else targets
        if desired.keys() != targets.keys() or min(desired.values(), default=0) < 0 or sum(desired.values()) > 1:
            raise ValueError('Target weights exceed cash-funded portfolio')
        mark_weights = last['weights'] if last else {}
        new_period = last is None or (
            frequency == 'annual' and day.year != last['day'].year
            or frequency == 'quarterly' and (day.year, (day.month - 1) // 3) !=
            (last['day'].year, (last['day'].month - 1) // 3)
            or frequency == 'threshold' and any(abs(mark_weights[s] - desired[s]) >= D('.05') for s in shares)
            or frequency == 'active' and desired != previous_targets
        )
        previous_targets = desired
        if new_period or deposits:
            if frequency == 'hold' and last is not None:
                # Allocate deposits only. Existing positions never trigger a sale.
                trade_targets = {s: shares[s] + _affordable_units(cash * desired[s], opens[s], terms) for s in shares}
            else:
                trade_targets = {s: _affordable_units(capital * desired[s], opens[s], terms) for s in shares}
            if new_period and frequency != 'hold':
                for symbol in sorted(shares):
                    qty = shares[symbol] - trade_targets[symbol]
                    if qty <= 0:
                        continue
                    fees = paper_trade_cost(qty, opens[symbol], 'sell', terms)
                    if fees.reference_pln <= fees.total_pln:
                        continue
                    cash += fees.reference_pln - fees.total_pln
                    cost += fees.total_pln
                    turnover += fees.reference_pln
                    shares[symbol] -= qty
                    fills += 1
            # Fund the largest PLN gaps first. All decisions use this session's open.
            for symbol in sorted(shares, key=lambda s: (-(trade_targets[s] - shares[s]) * opens[s], s)):
                qty = min(trade_targets[symbol] - shares[symbol], _affordable_units(cash, opens[symbol], terms))
                if qty <= 0:
                    continue
                fees = paper_trade_cost(qty, opens[symbol], 'buy', terms)
                cash -= fees.reference_pln + fees.total_pln
                cost += fees.total_pln
                turnover += fees.reference_pln
                shares[symbol] += qty
                fills += 1
        gross = receivables.pop(day, D(0)) * fx
        cash += gross * (1 - coupon_fee)
        cost += gross * coupon_fee
        marks = {s: shares[s] * prices[s][day][1] for s in shares}
        close = cash + sum(marks.values()) + sum(receivables.values()) * fx * (1 - coupon_fee)
        # Split the session at the deposit: existing units earn the opening gap;
        # new units participate in the remainder of the session.
        nav *= (opening / last['value'] if last else 1) * close / capital
        peak = max(peak, nav)
        observations.append(dict(day=day, value=close, unit=nav, cost=cost, turnover=turnover,
                                 fills=fills, weights={s: v / close for s, v in marks.items()}))
    return observations


def summarize(history, flows, first, last):
    rows = [r for r in history if first <= r['day'] <= last]
    previous = [r for r in history if r['day'] < first]
    base = previous[-1] if previous else dict(unit=D(1), value=D(0), cost=D(0), fills=0, turnover=D(0))
    opening = base['unit']
    tail = rows[-1]
    units = [opening] + [r['unit'] for r in rows]
    returns = [b / a - 1 for a, b in zip(units, units[1:])]
    peak, drawdown = opening, D(0)
    worst_days = 0
    peak_day = first
    underwater = False
    for row in rows:
        unit = row['unit']
        if unit < peak or underwater:
            worst_days = max(worst_days, (row['day'] - peak_day).days)
        if unit >= peak:
            peak, peak_day = unit, row['day']
        underwater = unit < peak
        drawdown = max(drawdown, 1 - unit / peak)
    fund = {day: cash for day, cash in flows.items() if first <= day <= last}
    deposits = sum(fund.values(), D(0))
    if base['value']:
        fund[first] = fund.get(first, D(0)) + base['value']
    span = (tail['day'] - first).days
    return dict(sessions=len(rows), contributions_pln=deposits, final_pln=tail['value'],
                profit_pln=tail['value'] - base['value'] - deposits,
                twr=tail['unit'] / opening - 1, xirr=xirr(fund, tail['day'], tail['value']),
                cagr=(tail['unit'] / opening) ** (D(365) / span) - 1 if span >= 365 else None,
                max_dd=drawdown, volatility=stdev(returns) * D(252).sqrt() if len(returns) > 1 else None,
                days_under_water_max=worst_days, open_drawdown_days=(tail['day'] - peak_day).days if underwater else 0,
                cost_pln=tail['cost'] - base['cost'], turnover_pln=tail['turnover'] - base['turnover'],
                trades=tail['fills'] - base['fills'],
                mean_exposure=sum(sum(r['weights'].values()) for r in rows) / len(rows))
