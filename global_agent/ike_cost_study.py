"""Local-only historical IKE basket sensitivity study. Not a trading ledger.

Predefined calendar rebalancing uses raw opening prices as indicative fills.
Optional published broker terms can be applied as a paper scenario.
No account data, execution verification, corporate action accounting or taxes.
The basket research weights are separate from the existing Ledger risk policy.
"""
import argparse,getpass,json,sys,warnings
from datetime import date,datetime,timedelta,timezone
from decimal import Decimal as D,ROUND_DOWN,ROUND_UP
from urllib.error import HTTPError
from .ike_study import sessions,WEIGHTS,CAPITAL,SAFE
from .ucits_preflight import CATALOG,BERLIN,client,listing,bars
from .fx_reference import rates
from .history import prior_rate
from .ike_emakler import MBANK_EMAKLER, PaperFunding
from .ledger import positive

CENT=D('.01')
MODELS=('hold','monthly','quarterly')
ALL_MODELS=MODELS+('threshold_5pp',)
DRIFT_LIMIT=D('.05')
COSTS={'base':(D('.002'),D(5),D('.0025'),D('.002'),D('.001')),
       'stress':(D('.004'),D(10),D('.005'),D('.004'),D('.002'))}
FLAGS=dict(SAFE,reference_baskets_only=False,transaction_costs_included=True,
           rebalancing_simulated=True,whole_units=True,simulated_position=True,
           actual_orders=False,corporate_actions_accounted=False)

def cents(x):return x.quantize(CENT,rounding=ROUND_UP)
def floor(x):return int(x.to_integral_value(rounding=ROUND_DOWN))

def charge(qty,mid,side,model):
    return _charge(qty, mid, side, COSTS[model])

def _charge(qty, mid, side, terms):
    fee,minimum,fx,spread,slip=terms
    gross=D(qty)*mid
    impact=gross*(spread/2+slip)
    notional=gross+impact if side=='buy' else gross-impact
    commission=cents(max(minimum,notional*fee))
    conversion=cents(notional*fx)
    cost=cents(impact)+commission+conversion
    return gross+cost if side=='buy' else gross-cost,cost

def cycle_key(day,mode):
    if mode=='monthly':return day.year,day.month
    if mode=='quarterly':return day.year,(day.month-1)//3
    return None

def allocation_drift(qty,cash,prices,weights):
    equity=cash+sum(qty[s]*prices[s] for s in weights)
    if equity<=0:raise ValueError('Invalid reference equity')
    errors=[abs(qty[s]*prices[s]/equity-w) for s,w in weights.items()]
    errors.append(abs(cash/equity-(1-sum(weights.values()))))
    return max(errors)

def simulate(series,days,weights,mode,model):
    if model not in COSTS:
        raise ValueError('Invalid simulation configuration')
    return _simulate(series, days, weights, mode, dict.fromkeys(weights, COSTS[model]), CAPITAL)

def _simulate(series, days, weights, mode, terms, capital):
    if mode not in ALL_MODELS or not days or days!=sorted(set(days)):
        raise ValueError('Invalid simulation configuration')
    if not weights or not set(weights)<=set(series) or any(not D(0)<w<=1 for w in weights.values()) or sum(weights.values())>1:
        raise ValueError('Invalid basket weights')
    for s in weights:
        if set(series[s])!=set(days):raise ValueError('Incomplete series')
        for d in days:
            for v in series[s][d]:positive(v)
    qty={s:0 for s in weights};cash=capital;peak=capital;dd=D(0)
    fees=turnover=D(0);fills=rebalances=0;previous=None
    for i,day in enumerate(days):
        opening={s:series[s][day][0] for s in weights}
        closing={s:series[s][day][1] for s in weights}
        key=cycle_key(day,mode)
        # Threshold signals use only the previous completed close.
        drift_due=(i>0 and mode=='threshold_5pp' and
                   allocation_drift(qty,cash,{s:series[s][days[i-1]][1] for s in weights},weights)>=DRIFT_LIMIT)
        if i==0 or (mode in ('monthly','quarterly') and key!=previous) or drift_due:
            equity=cash+sum(qty[s]*opening[s] for s in weights)
            reserve=equity*(1-sum(weights.values()))
            targets={s:floor(equity*w/opening[s]) for s,w in weights.items()}
            before=fills
            for s in sorted(weights):
                n=max(0,qty[s]-targets[s])
                if n:
                    proceeds,cost=_charge(n,opening[s],'sell',terms[s])
                    if proceeds<=0:continue
                    cash+=proceeds;qty[s]-=n;fees+=cost;fills+=1;turnover+=n*opening[s]
            for s in sorted(weights,key=lambda x:(-weights[x],x)):
                n=max(0,targets[s]-qty[s])
                budget=max(D(0),cash-reserve)
                # Binary search affordability with minimum and variable charges.
                lo,hi=0,n
                while lo<hi:
                    m=(lo+hi+1)//2
                    if _charge(m,opening[s],'buy',terms[s])[0]<=budget:lo=m
                    else:hi=m-1
                if lo:
                    spent,cost=_charge(lo,opening[s],'buy',terms[s])
                    cash-=spent;qty[s]+=lo;fees+=cost;fills+=1;turnover+=lo*opening[s]
            if i and fills>before:rebalances+=1
        previous=key
        equity=cash+sum(qty[s]*closing[s] for s in weights)
        if cash<0 or equity<=0:raise ValueError('Invalid simulated equity')
        peak=max(peak,equity);dd=max(dd,1-equity/peak)
    return dict(initial_pln=str(capital),value_pln=str(equity),cash_pln=str(cash),
                return_pct=str((equity/capital-1)*100),max_close_drawdown_pct=str(dd*100),
                modeled_cost_pln=str(fees),gross_turnover_pln=str(turnover),
                simulated_fills=fills,actual_fills=0,rebalances=rebalances,
                whole_units_held=qty)

def load_series(request,fx_source,now):
    if now.utcoffset() is None:raise ValueError('Timezone required')
    end=now.astimezone(BERLIN).date()-timedelta(days=1)
    start=max(date(2026,1,1),end-timedelta(days=364))
    days=sessions(start,end)
    if len(days)<61:raise ValueError('Insufficient completed sessions')
    found=listing(request('exchange-symbol-list/XETRA',{'symbols':','.join(CATALOG),'type':'etf'}))
    if found!={s:True for s in CATALOG}:raise ValueError('Incomplete listing identity')
    fx=fx_source('EUR',start-timedelta(days=10),end)
    ordered=sorted(fx);fx_by_day={d:prior_rate(d,fx,ordered) for d in days}
    series={}
    for s in CATALOG:
        raw=request('eod/'+s+'.XETRA',{'from':str(start),'to':str(end),'period':'d','order':'a'})
        validated=bars(raw,start,end)
        if sorted(validated)!=days:raise ValueError('Provider dates differ from official scheduled sessions')
        # Whole units need raw prices. Stop on material adjustment ratio changes
        # rather than silently ignoring a potential split or cash distribution.
        ratios=[adj/c for c,adj in validated.values()]
        if max(ratios)/min(ratios)>D('1.0001'):
            raise ValueError('Potential corporate action; manual reconciliation required')
        opens={date.fromisoformat(r['date']):positive(r['open']) for r in raw}
        series[s]={d:(opens[d]*fx_by_day[d][1],validated[d][0]*fx_by_day[d][1]) for d in days}
    return days,series,fx_by_day[days[-1]][0]

def run(request,fx_source=rates,now=None,*,modes=MODELS,broker_profile=None,funding=None):
    if not modes or len(set(modes))!=len(modes) or not set(modes)<=set(ALL_MODELS):
        raise ValueError('Invalid research modes')
    now=now or datetime.now(timezone.utc)
    scenarios = {name: dict.fromkeys(CATALOG, terms) for name, terms in COSTS.items()}
    capital = CAPITAL
    if broker_profile is not None:
        funding = funding or PaperFunding(now.year, CAPITAL, D(0))
        scenarios['mbank_emakler'] = {
            symbol: broker_profile.terms_for(instrument[0], 'XETR', 'EUR')
            for symbol, instrument in CATALOG.items()
        }
    if funding is not None:
        capital = funding.starting_cash_pln
    days,series,fx_date=load_series(request,fx_source,now)
    recent=[d for d in days if d>=days[-1]-timedelta(days=119)]
    results=[]
    for label,window in [('extended',days),('recent_120_calendar_days',recent)]:
        if len(window)<61:raise ValueError('Insufficient study window')
        data={s:{d:v[d] for d in window} for s,v in series.items()}
        for name,weights in WEIGHTS.items():
            for mode in modes:
                for model, terms in scenarios.items():
                    results.append(dict(window=label,basket=name,rebalance=mode,cost_model=model,
                        first_session=str(window[0]),last_session=str(window[-1]),sessions=len(window),
                        **_simulate(data,window,weights,mode,terms,capital)))
    report = dict(FLAGS,state='ike_cost_study',checked_utc=now.isoformat(),
                historical_not_forward=True,source='eodhd_xetra_daily',
                fx_date=str(fx_date),price_basis='raw_open_and_close_prior_nbp_fx',
                adjustment_ratio_guard_only=True,
                rebalance_modes=list(modes),threshold_drift_absolute_pp='5',
                threshold_signal='prior_completed_close_including_cash',
                cost_assumptions={k:dict(zip(('commission_rate','minimum_commission_pln','fx_rate_per_side','full_spread','slippage_per_side'),map(str,v))) for k,v in COSTS.items()},
                limitations=['Research baskets only; existing ledger limits unchanged',
                             'Opening price and prior NBP rate are indicative not executable',
                             'No tax, interest, deposits, actual broker tariff or liquidity model',
                             'Corporate action guard is not independent verification',
                             'FX conversion assumed on every simulated fill, even if broker holds EUR'],
                results=results)
    if funding is not None:
        report['paper_funding'] = funding.report()
    if broker_profile is not None:
        report['broker_profile'] = broker_profile.report()
        report['broker_trade_assumptions'] = {
            symbol: {name: str(value) for name, value in terms._asdict().items()}
            for symbol, terms in scenarios['mbank_emakler'].items()
        }
        report['limitations'] = [
            'Paper research baskets with comparable starting cash across cost scenarios',
            'Dated broker offer and tariff applied as a scenario over historical prices',
            'Prior NBP reference FX substitutes for execution-time mid-Reuters',
            'The broker scenario models electronic commission and standard FX margin per fill',
            'No taxes, interest, cash flows, optional service fees or liquidity model',
            'Corporate action guard is not independent verification',
        ]
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prompt',action='store_true',required=True)
    p.add_argument('--broker-profile', choices=['mbank-emakler'])
    p.add_argument('--paper-cash-pln')
    p.add_argument('--paper-direct-contributions-pln')
    p.add_argument('--paper-tax-year', type=int)
    p.parse_args()
    if not sys.stdin.isatty():p.error('Interactive terminal required')
    warnings.filterwarnings('error',category=getpass.GetPassWarning)
    try:
        now = datetime.now(timezone.utc)
        profile = MBANK_EMAKLER if a.broker_profile else None
        funding = None
        inputs = (a.paper_tax_year, a.paper_cash_pln, a.paper_direct_contributions_pln)
        if profile or any(value is not None for value in inputs):
            year = a.paper_tax_year if a.paper_tax_year is not None else now.year
            funding = PaperFunding(year, D(a.paper_cash_pln or str(CAPITAL)),
                                   D(a.paper_direct_contributions_pln or '0'))
        r=run(client(getpass.getpass('EODHD DATA API key (hidden): ')), now=now,
              broker_profile=profile,funding=funding)
        print(json.dumps({k:v for k,v in r.items() if k!='results'},allow_nan=False))
        for row in r['results']:print(json.dumps(row,allow_nan=False))
    except Exception as exc:
        error=dict(FLAGS,state='failed',error_type=type(exc).__name__)
        if isinstance(exc,HTTPError):error['http_status']=exc.code
        print(json.dumps(error))
        raise SystemExit(1)
if __name__=='__main__':main()
