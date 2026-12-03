"""One-time, read-only qualification of EUR Xetra UCITS research inputs.

EODHD free personal-use data access must be confirmed by the operator.
No orders, account access, portfolio changes, persistent credential or raw
market export. Matching provider dates are not an independent calendar check.
"""
import argparse
import getpass
import json
import re
import sys
import warnings
from datetime import datetime,timedelta,timezone,date
from decimal import Decimal as D
from urllib.parse import urlencode
from urllib.request import Request,build_opener,ProxyHandler
from urllib.error import HTTPError
from zoneinfo import ZoneInfo
from .alpaca_data import NoRedirect
from .fx_reference import rates
from .history import prior_rate
from .ledger import positive,CAPITALS

BERLIN=ZoneInfo('Europe/Berlin')
CATALOG={
    'VWCE':('IE00BK5BQT80','global_equity','https://live.deutsche-boerse.com/en/etf/vanguard-ftse-all-world-ucits-etf-usd-accumulating?mic=XETR'),
    'EUNL':('IE00B4L5Y983','developed_equity','https://live.deutsche-boerse.com/en/etf/ishares-core-msci-world-ucits-etf?currency=EUR'),
    'IS3N':('IE00BKM4GZ66','emerging_equity','https://live.deutsche-boerse.com/en/etf/ishares-core-msci-em-imi-ucits-etf-usd-acc?mic=XETR'),
    'EUNA':('IE00BDBRDM35','global_bonds_eur_hedged','https://live.deutsche-boerse.com/en/etf/ishares-core-global-aggregate-bond-ucits-etf-eur-hedged-acc?mic=XETR'),
}
FLAGS=dict(research_only=True,real_trading=False,eligible_for_orders=False,
           simulated_position=False,broker_ike_eligibility_verified=False,
           kid_verified=False,independent_calendar_verified=False,
           executable_prices_verified=False,total_return_verified=False,
           historical_adjustment_verified=False,data_redistribution_verified=False)

def client(token):
    if not isinstance(token,str) or not re.fullmatch(r'[A-Za-z0-9._-]{8,256}',token):
        raise ValueError('Invalid data credential format')
    opener=build_opener(ProxyHandler({}),NoRedirect())
    def request(path,params):
        if path not in ('exchange-symbol-list/XETRA',*('eod/'+s+'.XETRA' for s in CATALOG)):
            raise ValueError('Unexpected data endpoint')
        if 'api_token' in params:raise ValueError('Unexpected credential parameter')
        url='https://eodhd.com/api/'+path+'?'+urlencode(dict(params,api_token=token,fmt='json'))
        req=Request(url,headers={'Accept':'application/json','User-Agent':'GTA-research'})
        with opener.open(req,timeout=20) as response:
            raw=response.read(2000001)
        if len(raw)>2000000:raise ValueError('Oversized provider response')
        return json.loads(raw,parse_float=D)
    return request

def listing(payload):
    if not isinstance(payload,list) or len(payload)>10000:raise ValueError('Invalid listing response')
    found={}
    for r in payload:
        if not isinstance(r,dict):raise ValueError('Invalid listing row')
        s=r.get('Code')
        if s not in CATALOG:continue
        if s in found:raise ValueError('Duplicate requested listing')
        found[s]=r.get('Isin')==CATALOG[s][0] and r.get('Exchange')=='XETRA' and r.get('Currency')=='EUR' and r.get('Type')=='ETF'
    return found

def bars(payload,start,end):
    if not isinstance(payload,list) or not 61<=len(payload)<=366:
        raise ValueError('Insufficient or invalid daily bars')
    found={}
    for r in payload:
        d=date.fromisoformat(r['date'])
        if not start<=d<=end or d.weekday()>=5 or d in found:
            raise ValueError('Unexpected daily bar date')
        o,h,l,c,adj=(positive(r[k]) for k in ('open','high','low','close','adjusted_close'))
        if not l<=min(o,c)<=max(o,c)<=h:raise ValueError('Invalid OHLC')
        vol=r['volume']
        if type(vol) is not int or not 0<vol<=10**12:raise ValueError('Missing or invalid traded volume')
        found[d]=(c,adj)
    ordered=sorted(found)
    if (ordered[0]-start).days>7 or (end-ordered[-1]).days>5 or any((b-a).days>7 for a,b in zip(ordered,ordered[1:])):
        raise ValueError('Stale or incomplete date coverage')
    return found

def qualify(request,fx_source=rates,now=None):
    now=now or datetime.now(timezone.utc)
    if now.utcoffset() is None:raise ValueError('Timezone required')
    end=now.astimezone(BERLIN).date()-timedelta(days=1)
    start=end-timedelta(days=119)
    found=listing(request('exchange-symbol-list/XETRA',{'symbols':','.join(CATALOG),'type':'etf'}))
    fx=fx_source('EUR',start-timedelta(days=10),end)
    ordered_fx=sorted(fx)
    observed={};rows=[]
    for s,(isin,scope,url) in CATALOG.items():
        row=dict(ticker=s,isin=isin,mic='XETR',currency='EUR',scope=scope,
                 listing_evidence_url=url,state='unavailable')
        rows.append(row)
        if found.get(s) is not True:
            row['reason']='provider_identity_unconfirmed'
            continue
        try:
            values=bars(request('eod/'+s+'.XETRA',{'from':str(start),'to':str(end),'period':'d','order':'a'}),start,end)
            days=sorted(values)
            fx_by_day={d:prior_rate(d,fx,ordered_fx) for d in days}
            # Raw EUR close for reference only; adjusted series for research.
            pln={d:values[d][1]*fx_by_day[d][1] for d in days}
            last=days[-1]
            observed[s]=days
            row.update(state='data_available',sessions=len(days),first_session=str(days[0]),
                       last_session=str(last),fx_date=str(fx_by_day[last][0]),
                       adjusted_pln_return_20_pct=str((pln[last]/pln[days[-21]]-1)*100),
                       adjusted_pln_return_60_pct=str((pln[last]/pln[days[-61]]-1)*100))
        except Exception as exc:
            row.update(reason='history_qualification_failed',error_type=type(exc).__name__)
            if isinstance(exc,HTTPError):row['http_status']=exc.code
    aligned=len(observed)==len(CATALOG) and all(v==next(iter(observed.values())) for v in observed.values())
    return dict(FLAGS,state='aligned_data_available' if aligned else 'incomplete_data',
                checked_utc=now.isoformat(),source='eodhd_xetra_daily',
                provider_dates_aligned=aligned,expected_instruments=len(CATALOG),
                available_count=len(observed),history_start=str(start),history_end=str(end),
                experimental_capital_pln=str(CAPITALS['ike']),references=rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prompt',action='store_true',required=True)
    p.parse_args()
    if not sys.stdin.isatty():p.error('Interactive terminal required')
    warnings.filterwarnings('error',category=getpass.GetPassWarning)
    try:
        token=getpass.getpass('EODHD DATA API key (hidden): ')
        result=qualify(client(token))
        print(json.dumps(result,indent=2,allow_nan=False))
    except Exception as exc:
        error=dict(FLAGS,state='failed',error_type=type(exc).__name__)
        if isinstance(exc,HTTPError):error['http_status']=exc.code
        print(json.dumps(error))
        raise SystemExit(1)
    if result['state']!='aligned_data_available':raise SystemExit(2)

if __name__=='__main__':main()
