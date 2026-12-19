"""Offline daily-bar research. No broker or network access.
CSV prices must already be in PLN, aligned on a verified session calendar.
Signals use prior closes only; fills use the next session open.
"""
import argparse
import csv
import json
import tempfile
from collections import defaultdict
from contextlib import ExitStack
from datetime import date, datetime, time, timezone
from decimal import Decimal, ROUND_DOWN
from pathlib import Path
from statistics import mean
from .ledger import Ledger, CAPITALS, EXPOSURE, positive

D = Decimal
WARMUP = 20


def load_csv(path):
    days = defaultdict(dict)
    with open(path, newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        if not {'date', 'symbol', 'open_pln', 'close_pln'} <= set(reader.fieldnames or ()):
            raise ValueError('Expected date,symbol,open_pln,close_pln')
        for row in reader:
            day = date.fromisoformat(row['date'])
            symbol = row['symbol'].strip()
            if not symbol or symbol in days[day]:
                raise ValueError('Empty symbol or duplicate bar')
            days[day][symbol] = (positive(row['open_pln']), positive(row['close_pln']))
    dates = sorted(days)
    if len(dates) <= WARMUP:
        raise ValueError('Need at least 21 aligned sessions')
    symbols = set(days[dates[0]])
    if any(set(days[d]) != symbols for d in dates):
        raise ValueError('Missing bars: use a common verified session calendar')
    return [(day, days[day]) for day in dates]


def signal(profile, closes, held):
    """Only closed sessions supplied. D is rules-based, not a trained AI."""
    if len(closes) < WARMUP:
        return False
    window = closes[-20:]
    last = window[-1]
    avg = mean(window)
    fast = mean(window[-5:])
    trend = last > avg and fast > avg
    reversal = last < avg * D('.97')
    breakout = last > max(window[:-1])
    momentum = last > window[-6] * D('1.02')
    grid = last < avg * D('.98')
    if held:
        if profile == 'A':
            return last >= avg
        if profile == 'B':
            return avg * D('.95') <= last <= avg * D('1.08') or trend
        if profile == 'C':
            return avg * D('.97') <= last <= avg * D('1.06') and (momentum or last < avg)
        return last >= avg * D('.97') and (trend or last < avg)
    if profile == 'A':
        return trend
    if profile == 'B':
        return trend or reversal or breakout
    if profile == 'C':
        return breakout or momentum or grid
    if profile == 'D':
        return (trend or breakout) if fast > avg else reversal
    raise ValueError('Unknown profile')


def run(bars, kind, benchmark, fee='0.0025', spread='0.002', slippage='0.001', min_fee='0', lot=None, *, spread_by_symbol=None, entry_gate='none', trace_fills=False, research=None):
    """A-E over one aligned market/account type. Costs are user assumptions."""
    if kind not in CAPITALS or benchmark not in bars[0][1]:
        raise ValueError('Invalid account type or benchmark')
    if entry_gate not in ('none','btc_trend') or (entry_gate=='btc_trend' and (kind!='crypto' or benchmark!='BTC-EUR')):
        raise ValueError('Invalid experimental entry gate')
    fee, spread, slip, minimum = map(lambda x: D(str(x)), (fee, spread, slippage, min_fee))
    if any(not x.is_finite() for x in (fee, spread, slip, minimum)) or not (0 <= fee < 1 and 0 <= spread < 1 and 0 <= slip < 1 and minimum >= 0):
        raise ValueError('Invalid cost assumptions')
    symbols = set(bars[0][1])
    if spread_by_symbol is None:
        spreads = {s:spread for s in symbols}
    else:
        if set(spread_by_symbol) != symbols:
            raise ValueError('Spread assumptions must match the complete universe')
        spreads = {s:D(str(v)) for s,v in spread_by_symbol.items()}
        if any(not v.is_finite() or not 0<=v<1 for v in spreads.values()):
            raise ValueError('Invalid per-symbol spread')
    step = positive(lot if lot is not None else ('0.000001' if kind == 'crypto' else '1'))
    def round_qty(q):
        return (q / step).to_integral_value(rounding=ROUND_DOWN) * step
    clock = [None]
    closes = defaultdict(list)
    history = {p: [] for p in 'ABCDE'}
    fills = {p: [] for p in 'ABCDE'}
    blocked = {p: 0 for p in 'ABCDE'}
    diagnostics = {p:{'close_day_block_days':0,'close_week_block_days':0,
                     'close_peak_block_days':0,'close_any_block_days':0,
                     'close_cash_peak_block_days':0,'first_cash_peak_block_day':None,
                     'last_cash_peak_block_day':None,'entry_gate_skip_days':0} for p in 'ABCD'}
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        path = Path(tmp) / 'backtest.db'
        if research is None:
            ledger = Ledger(path, clock=lambda: clock[0])
        else:
            ledger = stack.enter_context(research.ledger(path, clock=lambda: clock[0]))
        def states():
            return {p['account'].split(':')[0]: p for p in ledger.status() if p['account'].endswith(':'+kind)}
        def quotes(values, idx):
            return {s: (v[idx]*(1-spreads[s]/2), v[idx]*(1+spreads[s]/2), clock[0]) for s,v in values.items()}
        def fill(p, sym, side, qty, q, day, mid):
            if qty <= 0:
                if research is not None and p != 'E':
                    research.reject(p, day, 'size')
                return False
            try:
                execution = ledger.execute(p+':'+kind, f'{day}:{sym}:{side}', sym, side, qty, q, fee, slip, minimum, market_open=True, approved=True)
            except ValueError as exc:
                if str(exc) not in ('Risk limit', 'Insufficient cash'):
                    raise
                blocked[p] += 1
                if research is not None and p != 'E':
                    research.reject(p, day, str(exc))
                return False
            if research is not None and p != 'E':
                research.filled(p, sym, side, day)
            if trace_fills:
                # Use the original opening mid to measure spread and slippage.
                fills[p].append(dict(day=day.isoformat(), symbol=sym, side=side,
                                     quantity=qty, price=D(execution['price_pln']),
                                     commission=D(execution['fee_pln']), mid=mid))
            return True
        for index, (day, values) in enumerate(bars):
            if index >= WARMUP:
                clock[0] = datetime.combine(day, time(9), timezone.utc)
                q = quotes(values, 0)
                # These timestamps represent abstract session phases, not actual exchange hours.
                for p, state in states().items():
                    positions = state['positions']
                    if p == 'E':
                        if not state['fills']:
                            ask = q[benchmark][1]*(1+slip)
                            available = D(state['cash_pln'])-minimum-D('.01')
                            qty = round_qty(max(D(0), available)/(ask*(1+fee)))
                            fill(p, benchmark, 'buy', qty, q, day, values[benchmark][0])
                        continue
                    # Sell first, then use cash from completed simulated fills.
                    for sym, qty in sorted(positions.items()):
                        held = signal(p, closes[sym], True)
                        if research is not None:
                            held = research.hold(p, sym, day, closes[sym], held)
                        if not held:
                            fill(p, sym, 'sell', qty, q, day, values[sym][0])
                    if research is not None:
                        research.before_entries(ledger, f'{p}:{kind}', day, closes[benchmark])
                    for sym in sorted(values):
                        current = states()[p]
                        if sym in current['positions'] or not signal(p, closes[sym], False):
                            continue
                        if entry_gate=='btc_trend' and not signal('A',closes[benchmark],False):
                            diagnostics[p]['entry_gate_skip_days']+=1
                            break
                        mark = ledger.mark(p+':'+kind, q)
                        if mark['risk_blocked']:
                            blocked[p] += 1
                            if research is not None:
                                research.reject(p, day, 'risk_at_open')
                            break
                        if research is not None and not research.enter(p, sym, day, closes[sym], fee, spreads[sym], slip):
                            continue
                        equity = D(mark['equity_pln'])
                        cash = D(current['cash_pln'])
                        invested = sum((n*q[s][0] for s,n in current['positions'].items()), D(0))
                        limit = D('.045') if research is None else research.trade_fraction(p)
                        exposure_limit = EXPOSURE[p] if research is None else research.entry_exposure(p, EXPOSURE[p])
                        budget = min(equity*limit, cash-equity*D('.20'), equity*exposure_limit-invested)
                        ask = q[sym][1]*(1+slip)
                        qty = round_qty(max(D(0), budget-minimum-D('.01'))/(ask*(1+fee)))
                        fill(p, sym, 'buy', qty, q, day, values[sym][0])
                clock[0] = datetime.combine(day, time(17), timezone.utc)
                q = quotes(values, 1)
                for p in 'ABCDE':
                    equity = D(ledger.mark(p+':'+kind, q)['equity_pln'])
                    history[p].append((day.isoformat(), equity))
                # Observe committed close valuations without changing the risk model.
                with ledger.tx() as db:
                    for p in 'ABCD':
                        account=p+':'+kind
                        row,pos=ledger._account(db,account)
                        equity=D(history[p][-1][1])
                        day_block=equity<=D(row['day_equity'])*D('.98')
                        week_block=equity<=D(row['week_equity'])*D('.95')
                        peak_block=equity<=D(row['peak'])*D('.90')
                        d=diagnostics[p]
                        d['close_day_block_days']+=int(day_block)
                        d['close_week_block_days']+=int(week_block)
                        d['close_peak_block_days']+=int(peak_block)
                        d['close_any_block_days']+=int(day_block or week_block or peak_block)
                        cash_lock=peak_block and not pos
                        d['close_cash_peak_block_days']+=int(cash_lock)
                        if cash_lock:
                            d['first_cash_peak_block_day']=d['first_cash_peak_block_day'] or day.isoformat()
                            d['last_cash_peak_block_day']=day.isoformat()
                        d['terminal_cash_peak_block']=bool(cash_lock)
                        d['terminal_held_symbols']=len(pos)
                        d['terminal_risk_peak_pln']=str(row['peak'])
                        d['terminal_equity_pln']=str(equity)
                        if research is not None:
                            research.close(p, day, row, pos, equity, (day_block, week_block, peak_block))
            for sym, (_, close) in values.items():
                closes[sym].append(close)
        result = {}
        for p, state in states().items():
            peak = CAPITALS[kind]
            drawdown = D(0)
            for _, equity in history[p]:
                peak = max(peak, equity)
                drawdown = max(drawdown, 1-equity/peak)
            end = history[p][-1][1]
            result[p] = {'equity_pln': str(end), 'return_pct': str((end/CAPITALS[kind]-1)*100), 'max_close_drawdown_pct': str(drawdown*100), 'fills': state['fills'], 'blocked': blocked[p], 'history': history[p]}
            if trace_fills:
                result[p]['fill_history'] = fills[p]
    return {'mode':'offline_backtest', 'account_type':kind, 'benchmark':benchmark, 'warmup_sessions':WARMUP, 'assumptions':{'fee':str(fee),'spread':str(spread) if spread_by_symbol is None else None,'spread_by_symbol':{s:str(v) for s,v in sorted(spreads.items())},'slippage':str(slip),'min_fee':str(minimum),'lot':str(step)}, 'limitations':['PLN input, externally verified aligned sessions and eligibility','No taxes, dividends, corporate actions, intraday stops or liquidity model','D is rules-based; C is not yet a true grid','Benchmark has higher exposure than active profiles; compare risk as well as returns'], 'entry_gate':entry_gate,'risk_diagnostics':diagnostics,'profiles':result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv')
    parser.add_argument('--kind', choices=CAPITALS, required=True)
    parser.add_argument('--benchmark', required=True)
    parser.add_argument('--fee', default='0.0025')
    parser.add_argument('--spread', default='0.002')
    parser.add_argument('--slippage', default='0.001')
    parser.add_argument('--min-fee', default='0')
    parser.add_argument('--lot')
    args = parser.parse_args()
    print(json.dumps(run(load_csv(args.csv), args.kind, args.benchmark, args.fee, args.spread, args.slippage, args.min_fee, args.lot), default=str, indent=2))

if __name__ == '__main__':
    main()
