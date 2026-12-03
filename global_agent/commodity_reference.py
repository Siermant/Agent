"""Read-only US commodity ETP research, never futures or securities orders."""
import json,os
from datetime import datetime,timedelta,timezone,date
from decimal import Decimal as D
from urllib.parse import quote
from urllib.request import Request,build_opener,ProxyHandler
from urllib.error import HTTPError
from uuid import UUID
from .alpaca_data import NY,NoRedirect,client,history
from .equity_preflight import calendar_client,parse_calendar
from .etf_reference import general_calendar_client,parse_general
from .equity_job import credentials
from .fx_reference import rates
from .history import prior_rate

CATALOG={
 'GLD':('gold','physical_bullion_trust'),
 'SLV':('silver','physical_bullion_trust'),
 'CPER':('copper','futures_based_etp'),
 'USO':('wti_crude_oil','futures_based_etp'),
}
FLAGS=dict(research_only=True,real_trading=False,eligible_for_orders=False,
           simulated_position=False,direct_futures_trading=False,
           leverage_used=False,spot_prices=False,independent_calendar_verified=False,
           total_return_verified=False,execution_costs_included=False,
           broker_eligibility_verified=False,ike_eligibility_verified=False)
EXCHANGES={'ARCA','NYSEARCA','NYSE ARCA'}
ANCHOR=date(2026,11,27)

def asset_client(key,secret):
    if not key or not secret or any(c.isspace() for c in key+secret):
        raise ValueError('Missing credentials')
    opener=build_opener(ProxyHandler({}),NoRedirect())
    def request(symbol):
        if symbol not in CATALOG:raise ValueError('Unknown commodity reference')
        url='https://paper-api.alpaca.markets/v2/assets/'+quote(symbol,safe='')
        req=Request(url,headers={'APCA-API-KEY-ID':key,'APCA-API-SECRET-KEY':secret,
                    'Accept':'application/json','User-Agent':'GTA-research'})
        with opener.open(req,timeout=15) as response:raw=response.read(100001)
        if len(raw)>100000:raise ValueError('Oversized asset response')
        return json.loads(raw)
    return request

def qualify(asset_request,calendar_request,general_request,bar_request,fx_source,now):
    if now.utcoffset() is None:raise ValueError('Timezone required')
    end=now.astimezone(NY).date()-timedelta(days=1)
    start=min(end-timedelta(days=119),ANCHOR)
    if not start<=ANCHOR<=end or (end-start).days>365:
        raise ValueError('Anchor outside bounded history')
    sessions=parse_general(general_request(start,end),start,end,now)
    for mic in ('XNAS','XNYS'):
        if parse_calendar(calendar_request(mic,start,end),mic,start,end,now)!=sessions:
            raise ValueError('Provider calendars disagree')
    days=sorted(sessions)
    if ANCHOR not in sessions:raise ValueError('Anchor not completed')
    fx=fx_source('USD',start-timedelta(days=10),end)
    ordered=sorted(fx);daily_fx={d:prior_rate(d,fx,ordered) for d in days}
    rows=[];identities=set()
    for symbol,(commodity,structure) in CATALOG.items():
        row=dict(ticker=symbol,commodity=commodity,structure=structure,
                 mic='ARCX',currency='USD',state='unavailable')
        rows.append(row)
        try:
            a=asset_request(symbol)
            if a.get('symbol')!=symbol or a.get('class')!='us_equity':
                raise ValueError('Asset identity mismatch')
            ident=UUID(a['id'])
            if ident in identities:raise ValueError('Duplicate asset ID')
            identities.add(ident)
            if a.get('status')!='active' or a.get('exchange') not in EXCHANGES:
                row['reason']='inactive_or_venue_mismatch';continue
            expected={(symbol,d) for d in days}
            raw=history(bar_request,expected,'raw')
            adj=history(bar_request,expected,'split,dividend')
            values={d:adj[symbol,d]*daily_fx[d][1] for d in days}
            last=days[-1];peak=values[days[-61]];dd=D(0)
            for d in days[-61:]:
                peak=max(peak,values[d]);dd=max(dd,1-values[d]/peak)
            row.update(state='qualified_reference',bars=len(days),
                       last_close_usd=str(raw[symbol,last]),fx_date=str(daily_fx[last][0]),
                       return_since_anchor_pln_pct=str((values[last]/values[ANCHOR]-1)*100),
                       return_20_pln_pct=str((values[last]/values[days[-21]]-1)*100),
                       return_60_pln_pct=str((values[last]/values[days[-61]]-1)*100),
                       max_close_drawdown_60_pct=str(dd*100))
        except Exception as exc:
            row.update(reason='qualification_failed',error_type=type(exc).__name__)
            if isinstance(exc,HTTPError):row['http_status']=exc.code
    return dict(FLAGS,state='commodity_reference_review',checked_utc=now.isoformat(),
                source='alpaca_iex_daily',fx_source='nbp_table_a_prior_day',
                calendar_basis='provider_US_v2_matches_XNAS_XNYS_v3',
                arca_calendar_proxy=True,anchor_session=str(ANCHOR),
                last_session=str(days[-1]),sessions=len(days),
                qualified_count=sum(r['state']=='qualified_reference' for r in rows),
                references=rows)

def main():
    try:
        key,secret=credentials(os.environ['CREDENTIALS_DIRECTORY'])
        r=qualify(asset_client(key,secret),calendar_client(key,secret),
                  general_calendar_client(key,secret),client(key,secret),rates,
                  datetime.now(timezone.utc))
        print(json.dumps(r,indent=2,allow_nan=False))
    except Exception as exc:
        error=dict(FLAGS,state='failed',error_type=type(exc).__name__)
        if isinstance(exc,HTTPError):error['http_status']=exc.code
        print(json.dumps(error))
        raise SystemExit(1)
if __name__=='__main__':main()
