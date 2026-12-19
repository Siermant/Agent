"""One-calendar-year, offline comparison of isolated paper investment accounts."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal as D
from statistics import stdev

from .backtest import WARMUP, signal
from .ike_emakler import MBANK_EMAKLER, EmaklerProfile, TradeTerms, paper_trade_cost
from .oki_eligibility import is_https_source
from .oki_tax import AnnualAverages, Bucket, oki_asset_tax
from .paper_catalog import CASH_PLN, Account, Instrument, PaperCatalog
from .tax_rules import ZERO, ike_contribution_room, nonnegative_amount, ordinary_disposal_pit, ordinary_foreign_dividend


ONE = D(1)
DAY = timedelta(days=1)
OKI_BUCKETS = (Bucket.SAVINGS, Bucket.INVESTMENT, Bucket.NO_EXEMPTION)


class MissingPaperData(ValueError):
    """The common market input is incomplete, so no accounts can advance."""


def _positive(value: D) -> D:
    if not nonnegative_amount(value):
        raise ValueError('Expected positive paper price, FX or benchmark level')
    return value


@dataclass(frozen=True)
class Bar:
    opening: D
    closing: D


@dataclass(frozen=True)
class FXFix:
    published_on: date
    pln_per_unit: D


@dataclass(frozen=True)
class Dividend:
    event_id: str
    instrument_id: str
    ex_on: date
    paid_on: date
    currency: str
    gross_per_unit: D
    foreign_withholding_per_unit: D
    creditable_per_unit: D
    source: str


@dataclass(frozen=True)
class MarketDay:
    day: date
    bars: Mapping[str, Bar]
    closed: frozenset[str]
    fx: Mapping[str, FXFix]
    benchmark_close: D
    contribution_pln: D
    dividends: tuple[Dividend, ...]
    corporate_actions_complete: bool
    unsupported_actions: tuple[str, ...] = ()
    prior_nbp_day: date | None = None  # verified business day immediately preceding this day


@dataclass(frozen=True)
class Benchmark:
    name: str
    source: str
    prior_close: D  # independent total-return index, already in PLN


@dataclass(frozen=True)
class Portfolio:
    name: str
    account: Account
    strategy: str
    weights: tuple[tuple[str, D], ...]
    # Omit for IKE, whose fee schedule comes from the verified broker profile.
    costs: TradeTerms | None = None
    oki_pool: str | None = None  # named pools represent one taxpayer within a scenario


@dataclass
class _Position:
    units: int = 0
    acquisition_basis: D = ZERO


@dataclass
class _Performance:
    returns: list[D] = field(default_factory=list)
    index: D = ONE
    peak: D = ONE
    drawdown: D = ZERO

    def update(self, daily_return: D):
        self.returns.append(daily_return)
        self.index *= ONE + daily_return
        self.peak = max(self.peak, self.index)
        self.drawdown = max(self.drawdown, ONE - self.index / self.peak)

    def volatility(self) -> D | None:
        return stdev(self.returns) * D(365).sqrt() if len(self.returns) >= 2 else None


@dataclass
class _State:
    cash: D = ZERO
    positions: dict[str, _Position] = field(default_factory=dict)
    pending: dict[str, tuple[Dividend, int]] = field(default_factory=dict)
    proceeds: D = ZERO
    deductible: D = ZERO
    dividend_gross: D = ZERO
    foreign_withholding: D = ZERO
    domestic_dividend_tax: D = ZERO
    commission: D = ZERO
    fx_cost: D = ZERO
    market_impact: D = ZERO
    turnover: D = ZERO
    fills: int = 0
    oki_values: dict[Bucket, D] = field(default_factory=lambda: dict.fromkeys(OKI_BUCKETS, ZERO))
    history: list[dict] = field(default_factory=list)
    performance: _Performance = field(default_factory=_Performance)


def _validate_portfolio(spec: Portfolio):
    weights = dict(spec.weights)
    if (not spec.name or spec.strategy not in tuple('ABCDE') or not isinstance(spec.account, Account) or
            not weights or len(weights) != len(spec.weights) or
            any(not _positive(value) <= ONE for value in weights.values()) or sum(weights.values()) > ONE):
        raise ValueError('Invalid paper portfolio name, strategy or weights')
    if spec.oki_pool is not None and (not spec.oki_pool or not spec.account.is_oki):
        raise ValueError('An exemption pool may only contain OKI portfolios')
    if spec.account == Account.IKE:
        if spec.costs is not None:
            raise ValueError('Use the IKE broker profile for IKE costs')
    else:
        if spec.costs is None or any(nonnegative_amount(value) >= ONE for value in (
                spec.costs.commission_rate, spec.costs.fx_rate_per_side,
                spec.costs.full_spread, spec.costs.slippage_per_side)):
            raise ValueError('Explicit paper trade cost assumptions required')
        nonnegative_amount(spec.costs.minimum_commission_pln)
        if spec.costs.full_spread / 2 + spec.costs.slippage_per_side >= ONE:
            raise ValueError('Paper market impact must be below the full trade value')


def _validate_day(frame: MarketDay, previous: date | None, instruments: dict[str, Instrument],
                  event_ids: set[str]):
    if previous is not None and frame.day != previous + DAY:
        raise MissingPaperData(f'Expected the next calendar date after {previous}')
    _positive(frame.benchmark_close)
    nonnegative_amount(frame.contribution_pln)
    if frame.corporate_actions_complete is not True or frame.unsupported_actions:
        raise MissingPaperData(f'Incomplete or unsupported corporate actions on {frame.day}')
    open_symbols = set(frame.bars)
    if open_symbols & frame.closed or open_symbols | frame.closed != instruments.keys():
        missing = sorted(instruments.keys() - (open_symbols | frame.closed))
        unexpected = sorted((open_symbols | frame.closed) - instruments.keys())
        both = sorted(open_symbols & frame.closed)
        raise MissingPaperData(f'Inconsistent session coverage on {frame.day}: '
                               f'missing={missing}, unexpected={unexpected}, open_and_closed={both}')
    for bar in frame.bars.values():
        _positive(bar.opening)
        _positive(bar.closing)
    currencies = {item.currency for item in instruments.values()}
    for event in frame.dividends:
        gross = _positive(event.gross_per_unit)
        withheld = nonnegative_amount(event.foreign_withholding_per_unit)
        creditable = nonnegative_amount(event.creditable_per_unit)
        if (not event.event_id or event.event_id in event_ids or event.instrument_id not in instruments or
                event.ex_on != frame.day or event.paid_on < event.ex_on or not creditable <= withheld <= gross or
                not is_https_source(event.source)):
            raise MissingPaperData(f'Incomplete, duplicate or inconsistent dividend on {frame.day}')
        event_ids.add(event.event_id)
        currencies.add(event.currency)
    for currency in currencies:
        _rate(frame, currency)


def _rate(frame: MarketDay, currency: str) -> D:
    if currency == 'PLN':
        return ONE
    fx = frame.fx.get(currency)
    if (fx is None or fx.published_on != frame.prior_nbp_day or
            not 1 <= (frame.day - fx.published_on).days <= 7):
        raise MissingPaperData(f'Missing prior NBP rate for {currency} on {frame.day}')
    return _positive(fx.pln_per_unit)


def _record_dividends(state: _State, events: tuple[Dividend, ...]):
    for event in events:
        position = state.positions.get(event.instrument_id)
        if position is not None:
            state.pending[event.event_id] = (event, position.units)


def _settle_dividends(state: _State, account: Account, frame: MarketDay, fx_margin: D) -> D:
    pending_value = ZERO
    for event_id, (event, units) in list(state.pending.items()):
        rate = _rate(frame, event.currency)
        gross = units * event.gross_per_unit * rate
        withheld = units * event.foreign_withholding_per_unit * rate
        conversion = (gross - withheld) * fx_margin if event.currency != 'PLN' else ZERO
        if event.paid_on > frame.day:
            pending_value += gross - withheld - conversion
            continue
        state.dividend_gross += gross
        state.foreign_withholding += withheld
        state.fx_cost += conversion
        state.cash += gross - withheld - conversion
        if account == Account.ORDINARY:
            creditable = units * event.creditable_per_unit * rate
            state.domestic_dividend_tax += ordinary_foreign_dividend(
                frame.day.year, gross, withheld, creditable,
            ).polish_tax_pln
        del state.pending[event_id]
    return pending_value


def _apply_trade(state: _State, symbol: str, units: int, side: str, price: D,
                 terms: TradeTerms):
    trade = paper_trade_cost(units, price, side, terms)
    if side == 'buy':
        cost = trade.reference_pln + trade.total_pln
        if cost > state.cash:
            raise ValueError('Insufficient paper trade cash')
        state.cash -= cost
        position = state.positions.setdefault(symbol, _Position())
        position.units += units
        position.acquisition_basis += trade.execution_pln + trade.commission_pln
    else:
        received = trade.reference_pln - trade.total_pln
        if received <= ZERO:
            return
        position = state.positions.pop(symbol)  # all units of this instrument are disposed
        state.cash += received
        state.proceeds += trade.execution_pln
        state.deductible += position.acquisition_basis + trade.commission_pln
    state.commission += trade.commission_pln
    state.fx_cost += trade.fx_pln
    state.market_impact += trade.impact_pln
    state.turnover += trade.reference_pln
    state.fills += 1


def _affordable_units(budget: D, price: D, terms: TradeTerms) -> int:
    low, high = 0, int(budget / price)
    while low < high:
        middle = (low + high + 1) // 2
        trade = paper_trade_cost(middle, price, 'buy', terms)
        if trade.reference_pln + trade.total_pln <= budget:
            low = middle
        else:
            high = middle - 1
    return low


def _trade(state: _State, spec: Portfolio, opening: dict[str, D], marks: dict[str, D],
           closes: dict[str, list[D]], terms: dict[str, TradeTerms]):
    if spec.strategy != 'E':
        for symbol, position in sorted(state.positions.items()):
            if symbol in opening and not signal(spec.strategy, closes[symbol], True):
                _apply_trade(state, symbol, position.units, 'sell', opening[symbol], terms[symbol])
    opening_marks = marks | opening
    equity = state.cash + sum((pos.units * opening_marks[sym] for sym, pos in state.positions.items()), ZERO)
    for symbol, weight in sorted(spec.weights):
        if symbol not in opening:
            continue
        position = state.positions.get(symbol)
        if spec.strategy != 'E' and (position or not signal(spec.strategy, closes[symbol], False)):
            continue
        price = opening[symbol]
        held = position.units if position else 0
        budget = min(equity * weight - held * price, state.cash)
        units = _affordable_units(max(ZERO, budget), price, terms[symbol])
        if units:
            _apply_trade(state, symbol, units, 'buy', price, terms[symbol])


def _oki_taxes(year: int, groups: dict[tuple, list[str]], states: dict[str, _State], owned_days: int):
    charges = {}
    pools = {}
    for key, names in groups.items():
        averages = {name: AnnualAverages(*(states[name].oki_values[b] / owned_days for b in OKI_BUCKETS))
                    for name in names}
        tax = oki_asset_tax(year, averages)
        # One exemption per group. Allocate the resulting liability by each account's
        # taxable share after applying group exemption fractions. It is an attribution.
        savings = tax.annual_averages.savings_pln
        investing = tax.annual_averages.investment_pln
        taxable_savings = (ONE - tax.savings_exempt_pln / savings) if savings else ZERO
        taxable_investment = (ONE - tax.investment_exempt_pln / investing) if investing else ZERO
        taxable = {name: (value.savings_pln * taxable_savings +
                          value.investment_pln * taxable_investment + value.no_exemption_pln)
                   for name, value in averages.items()}
        eligible = [name for name in names if taxable[name] > ZERO]
        allocations = dict.fromkeys(names, ZERO)
        if tax.tax_pln:
            total = sum(taxable.values())
            for name in eligible[:-1]:
                allocations[name] = tax.tax_pln * taxable[name] / total
            allocations[eligible[-1]] = tax.tax_pln - sum(allocations.values())
        pools[f'{key[0]}:{key[1]}'] = dict(accounts=tuple(names), tax_pln=tax.tax_pln,
                                          savings_exempt_pln=tax.savings_exempt_pln,
                                          investment_exempt_pln=tax.investment_exempt_pln)
        charges.update(allocations)
    return charges, pools


def _record_return(state: _State, day: date, equity: D, contribution: D, tax: D, benchmark_value: D):
    net = equity - tax
    previous_net = state.history[-1]['net_pln'] if state.history else ZERO
    starting = previous_net + contribution
    if starting > ZERO:
        state.performance.update(net / starting - ONE)
    state.history.append(dict(day=day, equity_pln=equity, net_pln=net, tax_reserve_pln=tax,
                              contribution_pln=contribution, benchmark_pln=benchmark_value,
                              time_weighted_index=state.performance.index))


def _allocate_funding(amount: D, specs: tuple[Portfolio, ...], pools: dict[tuple, list[str]]) -> dict[str, D]:
    contributions = dict.fromkeys((spec.name for spec in specs), amount)
    for names in pools.values():
        share = amount / len(names)
        ordered = sorted(names)
        for name in ordered[:-1]:
            contributions[name] = share
        contributions[ordered[-1]] = amount - share * (len(names) - 1)
    return contributions


def compare_accounts(
    frames: Iterable[MarketDay], portfolios: Iterable[Portfolio], catalog: PaperCatalog,
    benchmark: Benchmark, *, selected_on: date, emakler: EmaklerProfile = MBANK_EMAKLER,
) -> dict:
    """Replay identical cash flows and one shared point-in-time market tape in every portfolio."""
    days = tuple(frames)
    specs = tuple(portfolios)
    if not days or not specs or len({spec.name for spec in specs}) != len(specs):
        raise ValueError('Expected dated market data and distinct portfolios')
    year = days[0].day.year
    if selected_on > days[0].day or any(frame.day.year != year for frame in days):
        raise ValueError('Select the universe before the start of one tax-year run')
    if not benchmark.name or not is_https_source(benchmark.source):
        raise ValueError('A sourced independent PLN total-return benchmark is required')

    symbols = {symbol for spec in specs for symbol, _ in spec.weights}
    instruments = {symbol: catalog.lookup(symbol, days[0].day, known_on=selected_on) for symbol in symbols}
    states = {spec.name: _State() for spec in specs}
    terms_by_name = {}
    pools = {}
    for spec in specs:
        _validate_portfolio(spec)
        terms = {}
        for symbol, _ in spec.weights:
            item = instruments[symbol]
            catalog.check_account(spec.account, item, days[0].day, known_on=selected_on)
            if spec.account == Account.IKE:
                if emakler.offer_checked_on > selected_on or emakler.tariff_from > days[0].day:
                    raise ValueError('IKE comparison requires a broker offer and tariff known at selection')
                terms[symbol] = emakler.terms_for(item.isin, item.mic, item.currency)
            else:
                fee = spec.costs
                terms[symbol] = fee if item.currency != 'PLN' else fee._replace(fx_rate_per_side=ZERO)
        terms_by_name[spec.name] = terms
        if spec.account.is_oki:
            key = ('portfolio', spec.name) if spec.oki_pool is None else ('pooled', spec.oki_pool)
            pools.setdefault(key, []).append(spec.name)

    events = set()
    prior_day = None
    benchmark_value = contributions = ZERO
    benchmark_by_portfolio = dict.fromkeys(states, ZERO)
    previous_benchmark = _positive(benchmark.prior_close)
    benchmark_performance = _Performance()
    closes = {symbol: [] for symbol in symbols}
    last_units = {}
    last_pln_values = {}
    previous_marks = {}
    for owned_days, frame in enumerate(days, start=1):
        _validate_day(frame, prior_day, instruments, events)
        for symbol in symbols:
            catalog.lookup(symbol, frame.day, known_on=selected_on)
        contributions += frame.contribution_pln
        if any(spec.account == Account.IKE for spec in specs) and frame.contribution_pln > ike_contribution_room(
                year, contributions - frame.contribution_pln):
            raise ValueError(f'Common contributions exceed IKE room on {frame.day}')
        deposits = _allocate_funding(frame.contribution_pln, specs, pools)
        benchmark_ratio = frame.benchmark_close / previous_benchmark
        if contributions:
            benchmark_performance.update(benchmark_ratio - ONE)
        benchmark_value = (benchmark_value + frame.contribution_pln) * benchmark_ratio
        fx = {symbol: _rate(frame, item.currency) for symbol, item in instruments.items()}
        opening = {symbol: bar.opening * fx[symbol] for symbol, bar in frame.bars.items()}
        values = {}
        for spec in specs:
            state = states[spec.name]
            state.cash += deposits[spec.name]
            _record_dividends(state, frame.dividends)
            _trade(state, spec, opening, previous_marks, closes, terms_by_name[spec.name])
        for symbol, bar in frame.bars.items():
            last_units[symbol] = bar.closing
            last_pln_values[symbol] = bar.closing * fx[symbol]
        previous_marks = {symbol: value * fx[symbol] for symbol, value in last_units.items()}
        for spec in specs:
            state = states[spec.name]
            margin = emakler.foreign_fx_margin if spec.account == Account.IKE else spec.costs.fx_rate_per_side
            pending = _settle_dividends(state, spec.account, frame, margin)
            values[spec.name] = state.cash + pending + sum((p.units * previous_marks[s]
                                                           for s, p in state.positions.items()), ZERO)
            if spec.account.is_oki:
                state.oki_values[catalog.oki_bucket(CASH_PLN, frame.day, known_on=selected_on)] += state.cash
                for symbol, position in state.positions.items():
                    bucket = catalog.oki_bucket(symbol, frame.day, known_on=selected_on)
                    state.oki_values[bucket] += position.units * last_pln_values[symbol]
        oki_charges, oki_pools = _oki_taxes(year, pools, states, owned_days)
        for spec in specs:
            state = states[spec.name]
            tax = oki_charges.get(spec.name, ZERO)
            if spec.account == Account.ORDINARY:
                tax = ordinary_disposal_pit(year, state.proceeds, state.deductible) + state.domestic_dividend_tax
            deposit = deposits[spec.name]
            benchmark_by_portfolio[spec.name] = (benchmark_by_portfolio[spec.name] + deposit) * benchmark_ratio
            _record_return(state, frame.day, values[spec.name], deposit, tax, benchmark_by_portfolio[spec.name])
        for symbol in frame.bars:
            closes[symbol].append(last_pln_values[symbol])
            closes[symbol] = closes[symbol][-WARMUP:]
        prior_day, previous_benchmark = frame.day, frame.benchmark_close

    for pool in oki_pools.values():
        pool['net_pln'] = sum((states[name].history[-1]['net_pln'] for name in pool['accounts']), ZERO)
        pool['benchmark_pln'] = sum((benchmark_by_portfolio[name] for name in pool['accounts']), ZERO)
    return dict(paper_only=True, selected_on=selected_on, contributions_pln=contributions,
                benchmark=dict(name=benchmark.name, source=benchmark.source, value_pln=benchmark_value,
                               time_weighted_return=benchmark_performance.index - ONE,
                               max_drawdown=benchmark_performance.drawdown,
                               annualized_volatility=benchmark_performance.volatility()),
                instrument_evidence={symbol: instruments[symbol] for symbol in sorted(instruments)},
                oki_pools=oki_pools, portfolios={spec.name: _report(
                    spec, states[spec.name], terms_by_name[spec.name], benchmark_performance.index,
                ) for spec in specs},
                limitations=(
                    'Tax reserves model a single calendar year and are not debited from trading cash.',
                    'IKE values are inside the account. Withdrawal PIT and prior-year losses are outside this run.',
                    'Use independently verified point-in-time eligibility, complete sessions, corporate actions and benchmark data.',
                    'The fixed scenario universe is not a reconstruction of historical market membership.',
                ))


def _report(spec: Portfolio, state: _State, terms: dict[str, TradeTerms], benchmark_index: D) -> dict:
    mean_equity = sum(mark['equity_pln'] for mark in state.history) / len(state.history)
    return dict(account=spec.account, strategy=spec.strategy, history=state.history,
                trade_assumptions={symbol: cost._asdict() for symbol, cost in terms.items()},
                positions={symbol: position.units for symbol, position in state.positions.items()},
                cash_pln=state.cash, net_pln=state.history[-1]['net_pln'],
                time_weighted_net_return=state.performance.index - ONE,
                excess_net_return=state.performance.index - benchmark_index,
                max_drawdown=state.performance.drawdown, annualized_volatility=state.performance.volatility(),
                turnover=state.turnover / mean_equity if mean_equity else ZERO,
                turnover_pln=state.turnover, commission_pln=state.commission, fx_cost_pln=state.fx_cost,
                execution_impact_pln=state.market_impact, dividends_gross_pln=state.dividend_gross,
                foreign_withholding_pln=state.foreign_withholding, simulated_fills=state.fills)
