"""Read-only US ETF reference series, not positions, orders or IKE eligibility.

NYSE Arca uses the provider's general US trading calendar as a proxy only
after matching both supported exchange calendars. No independent exchange
calendar or total-return verification is claimed.
"""
import argparse,json,os
from datetime import datetime,date,time,timedelta,timezone
from decimal import Decimal as D
from urllib.parse import urlencode
from urllib.request import Request,build_opener,ProxyHandler
from urllib.error import HTTPError
from uuid import UUID
from .alpaca_data import NY,NoRedirect,client,history
from .equity_preflight import calendar_client,parse_calendar
from .equity_expand import asset_client
from .equity_job import credentials
from .fx_reference import rates
from .history import prior_rate

ETFS={'VT':('global_equity','ARCX',{'ARCA','NYSEARCA','NYSE ARCA'}),
      'SPY':('us_large_cap','ARCX',{'ARCA','NYSEARCA','NYSE ARCA'}),
      'QQQ':('nasdaq_100','XNAS',{'NASDAQ'}),
      'TLT':('us_long_treasury','XNAS',{'NASDAQ'})}
FLAGS={'research_only':True,'real_trading':False,'eligible_for_orders':False,
       'simulated_position':False,'ike_eligibility_verified':False,
       'ucits_eligibility_verified':False,'independent_calendar_verified':False,
       'total_return_verified':False,'corporate_actions_accounted':False,
       'execution_costs_included':False}

def general_calendar_client(key,secret):
    if not key or not secret or any(c.isspace() for c in key+secret):
        raise ValueError('Missing credentials')
    opener=build_opener(ProxyHandler({}),NoRedirect())
    def request(start,end):
        url='https://paper-api.alpaca.markets/v2/calendar?'+urlencode({'start':str(start),'end':str(end)})
        req=Request(url,headers={'APCA-API-KEY-ID':key,'APCA-API-SECRET-KEY':secret,
                    'Accept':'application/json','User-Agent':'GTA-research'})
        with opener.open(req,timeout=20) as r:raw=r.read(1000001)
        if len(raw)>1000000:raise ValueError('Oversized calendar')
        return json.loads(raw)
    return request

def parse_general(raw,start,end,now):
    if not isinstance(raw,list):raise ValueError('Invalid general calendar')
    out={}
    for r in raw:
        d=date.fromisoformat(r['date'])
        op,cl=(datetime.combine(d,time.fromisoformat(r[k]),NY).astimezone(timezone.utc) for k in ('open','close'))
        if not start<=d<=end or d in out or not op<cl<=now:
            raise ValueError('Invalid general calendar session')
        out[d]=cl
    if len(out)<61 or (end-max(out)).days>5:raise ValueError('Incomplete general calendar')
    return out

def reference(asset_request,calendar_request,general_request,bar_request,fx_source,now,anchor):
    if now.utcoffset() is None:raise ValueError('Timezone required')
    end=now.astimezone(NY).date()-timedelta(days=1)
    # Preserve the original anchor beyond the rolling indicator window.
    start=min(end-timedelta(days=119),anchor)
    if not start<=anchor<=end or (end-start).days>365:
        raise ValueError('Anchor outside bounded completed history; extension required')
    sessions=parse_general(general_request(start,end),start,end,now)
    for mic in ('XNAS','XNYS'):
        if parse_calendar(calendar_request(mic,start,end),mic,start,end,now)!=sessions:
            raise ValueError('US provider calendars disagree')
    days=sorted(sessions)
    if anchor not in sessions:raise ValueError('Anchor not a completed session')
    fx=fx_source('USD',start-timedelta(days=10),end)
    fx_days=sorted(fx)
    ref_fx={d:prior_rate(d,fx,fx_days) for d in days}
    result=dict(FLAGS,state='reference_review',checked_utc=now.isoformat(),
                source='alpaca_iex_daily',fx_source='nbp_table_a_prior_day',
                calendar_basis='provider_US_v2_matches_XNAS_XNYS_v3',
                arca_calendar_proxy=True,anchor_session=anchor.isoformat(),
                anchor_close_utc=sessions[anchor].isoformat(),last_session=days[-1].isoformat(),
                last_close_utc=sessions[days[-1]].isoformat(),sessions=len(days),
                anchor_method='completed_close_not_execution',references=[])
    identities=set()
    for symbol,(scope,mic,exchanges) in ETFS.items():
        row=dict(ticker=symbol,scope=scope,expected_mic=mic,state='unavailable')
        result['references'].append(row)
        try:
            a=asset_request(symbol)
            if a.get('symbol')!=symbol or a.get('class')!='us_equity':
                raise ValueError('Asset identity mismatch')
            ident=UUID(a['id'])
            if ident in identities:raise ValueError('Duplicate asset ID')
            identities.add(ident)
            exchange=a.get('exchange')
            if a.get('status')!='active' or exchange not in exchanges:
                row['reason']='inactive_or_venue_mismatch'
                # Only expose bounded recognized exchange labels, not arbitrary metadata.
                if exchange in {'ARCA','NYSEARCA','NYSE ARCA','NASDAQ','NYSE','AMEX','BATS'}:
                    row['reported_exchange']=exchange
                continue
            row['reported_exchange']=exchange
            expected={(symbol,d) for d in days}
            raw=history(bar_request,expected,'raw')
            adj=history(bar_request,expected,'split,dividend')
            values={d:adj[symbol,d]*ref_fx[d][1] for d in days}
            last=days[-1];base=values[anchor]
            row.update(state='qualified_reference',bars=len(days),
                       raw_last_close_usd=str(raw[symbol,last]),
                       fx_date=ref_fx[last][0].isoformat(),
                       fx_pln_per_usd=str(ref_fx[last][1]),
                       price_only_usd_return_pct=str((raw[symbol,last]/raw[symbol,anchor]-1)*100),
                       adjusted_pln_return_pct=str((values[last]/base-1)*100),
                       reference_value_pln=str(D(50000)*values[last]/base),
                       adjusted_pln_return_20_pct=str((values[last]/values[days[-21]]-1)*100),
                       adjusted_pln_return_60_pct=str((values[last]/values[days[-61]]-1)*100))
        except Exception as exc:
            row.update(reason='qualification_failed',error_type=type(exc).__name__)
            if isinstance(exc,HTTPError):row['http_status']=exc.code
    result['qualified_count']=sum(r['state']=='qualified_reference' for r in result['references'])
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--anchor',required=True,type=date.fromisoformat)
    a=p.parse_args()
    try:
        key,secret=credentials(os.environ['CREDENTIALS_DIRECTORY'])
        result=reference(asset_client(key,secret),calendar_client(key,secret),
                         general_calendar_client(key,secret),client(key,secret),rates,
                         datetime.now(timezone.utc),a.anchor)
        print(json.dumps(result,indent=2,allow_nan=False))
    except Exception as exc:
        error=dict(FLAGS,state='failed',error_type=type(exc).__name__)
        if isinstance(exc,HTTPError):error['http_status']=exc.code
        print(json.dumps(error))
        raise SystemExit(1)
if __name__=='__main__':main()
