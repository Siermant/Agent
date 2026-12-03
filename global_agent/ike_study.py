"""Private local UCITS research; fixed hypothetical reference baskets only.

No ledger, executable orders, credentials on disk, or data publication.
Calendar dates transcribed from official Deutsche Boerse trading calendars.
"""
import argparse,getpass,json,sys,warnings
from datetime import date,datetime,timedelta,timezone
from decimal import Decimal as D
from urllib.error import HTTPError
from .ucits_preflight import CATALOG,FLAGS,BERLIN,client,listing,bars
from .fx_reference import rates
from .history import prior_rate
from .ledger import CAPITALS,EXPOSURE,positive

CALENDAR_SOURCES={
  2026:'https://www.cashmarket.deutsche-boerse.com/resource/blob/4481276/1b643791fcb4d60bdd7f25efad3f4626/data/deutsche-boerse-trading-calendar-2026.pdf',
  2027:'https://www.cashmarket.deutsche-boerse.com/cash-en/trading/trading-calendar-and-trading-hours',
}
HOLIDAYS={date.fromisoformat(d) for d in (
 '2026-01-01','2026-04-03','2026-04-06','2026-05-01','2026-12-24','2026-12-25','2026-12-31',
 '2027-01-01','2027-03-26','2027-03-29','2027-05-01','2027-12-24','2027-12-25','2027-12-26','2027-12-31')}
# Reference baskets, not actual holdings or a change to the Ledger limits.
WEIGHTS={
 'R1':{'VWCE':D('.20'),'EUNA':D('.20')},
 'R2':{'VWCE':D('.40'),'EUNA':D('.20')},
 'R3':{'EUNL':D('.65'),'IS3N':D('.15')},
 'R4':{'VWCE':D('.60'),'EUNA':D('.20')},
 'R5':{'VWCE':D('1')},
}
CAPITAL=CAPITALS['ike']
SAFE=dict(FLAGS,local_only=True,reference_baskets_only=True,
          ledger_limits_changed=False,transaction_costs_included=False,
          scheduled_calendar_dates_checked=True)

def sessions(start,end):
    if not start<=end or (end-start).days>364 or any(y not in CALENDAR_SOURCES for y in range(start.year,end.year+1)):
        raise ValueError('Calendar outside verified date range')
    return [d for i in range((end-start).days+1)
            if (d:=start+timedelta(days=i)).weekday()<5 and d not in HOLIDAYS]

def study(series,days):
    if len(days)<61 or days!=sorted(set(days)) or set(series)!=set(CATALOG) or any(set(v)!=set(days) for v in series.values()):
        raise ValueError('Incomplete aligned reference data')
    for s in series:
        for d in days:positive(series[s][d])
    result=[]
    for name,w in WEIGHTS.items():
        total=sum(w.values())
        if not 0<total<=1:raise ValueError('Invalid reference weights')
        cash=CAPITAL*(1-total)
        base={s:series[s][days[0]] for s in w}
        peak=CAPITAL;max_dd=D(0);history=[]
        for d in days:
            equity=cash+sum(CAPITAL*weight*series[s][d]/base[s] for s,weight in w.items())
            peak=max(peak,equity)
            max_dd=max(max_dd,1-equity/peak)
            history.append(equity)
        last=history[-1]
        result.append(dict(basket=name,initial_pln=str(CAPITAL),cash_reference_pln=str(cash),
                           weights={s:str(v) for s,v in w.items()},
                           return_pct=str((last/CAPITAL-1)*100),
                           value_pln=str(last),max_close_drawdown_pct=str(max_dd*100),
                           actual_fills=0))
    return result

def run(request,fx_source=rates,now=None):
    now=now or datetime.now(timezone.utc)
    if now.utcoffset() is None:raise ValueError('Timezone required')
    end=now.astimezone(BERLIN).date()-timedelta(days=1)
    start=end-timedelta(days=119)
    days=sessions(start,end)
    if len(days)<61:raise ValueError('Insufficient scheduled sessions')
    found=listing(request('exchange-symbol-list/XETRA',{'symbols':','.join(CATALOG),'type':'etf'}))
    if found!={s:True for s in CATALOG}:raise ValueError('Incomplete listing identity')
    fx=fx_source('EUR',start-timedelta(days=10),end)
    fx_days=sorted(fx);fx_by_day={d:prior_rate(d,fx,fx_days) for d in days}
    series={}
    for s in CATALOG:
        data=bars(request('eod/'+s+'.XETRA',{'from':str(start),'to':str(end),'period':'d','order':'a'}),start,end)
        if sorted(data)!=days:raise ValueError('Provider dates differ from official scheduled sessions')
        series[s]={d:data[d][1]*fx_by_day[d][1] for d in days}
    return dict(SAFE,state='historical_reference_study',checked_utc=now.isoformat(),
                source='eodhd_xetra_daily',calendar_sources=CALENDAR_SOURCES,
                calendar_scope='scheduled_session_dates_only',historical_not_forward=True,
                first_session=str(days[0]),last_session=str(days[-1]),sessions=len(days),
                fx_date=str(fx_by_day[days[-1]][0]),model='fixed_initial_weights_buy_and_hold',
                rebalancing_simulated=False,profiles=study(series,days))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prompt',action='store_true',required=True)
    p.parse_args()
    if not sys.stdin.isatty():p.error('Interactive terminal required')
    warnings.filterwarnings('error',category=getpass.GetPassWarning)
    try:
        token=getpass.getpass('EODHD DATA API key (hidden): ')
        result=run(client(token))
        print(json.dumps(result,indent=2,allow_nan=False))
    except Exception as exc:
        error=dict(SAFE,state='failed',error_type=type(exc).__name__)
        if isinstance(exc,HTTPError):error['http_status']=exc.code
        print(json.dumps(error))
        raise SystemExit(1)
if __name__=='__main__':main()
